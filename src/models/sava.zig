//! Pure-Zig Inworld SAVA (Streaming Audio VAD + End-of-Turn) inference engine.
//!
//! Architecture (`general.architecture == "sava"`):
//! - Streaming 640-sample (40 ms @ 16 kHz) frames with 240-sample causal audio context
//! - Causal Log-Mel (4 x 400-pt Hann windows, hop 160, `audio.rfft`) + `ln rms` energy
//! - 2-frame causal mixer (`RMSNorm(W * [row_{t-1} | row_t] + b)`)
//! - Trunk blocks: pre-RMSNorm + sliding-window GQA attention (`kernels.fastExp4`) + SwiGLU FFN
//! - Final RMSNorm + VAD readout (`speech_prob`, `lookahead_prob`) + Turn readout (`turn_prob`, `is_complete`)
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("../core/gguf.zig");
const audio = @import("../core/audio.zig");
const kernels = @import("../core/kernels.zig");

pub const Error = error{
    UnsupportedArchitecture,
    InvalidHParams,
    InvalidFrameLength,
    MissingTensor,
    InvalidTensorShape,
    UnsupportedDtype,
    TruncatedTensorData,
    Overflow,
};

pub const SavaHParams = struct {
    frame_samples: usize = 640,
    n_fft: usize = 400,
    hop: usize = 160,
    n_mels: usize = 128,
    hidden: usize = 512,
    ffn: usize = 2048,
    n_layers: usize = 4,
    n_heads: usize = 8,
    n_kv_heads: usize = 4,
    head_dim: usize = 64,
    window: usize = 32,
    rms_eps: f32 = 1e-6,
    n_horizons: usize = 4,
    threshold: f32 = 0.9,

    pub fn nSubframes(self: SavaHParams) usize {
        return self.frame_samples / self.hop;
    }

    pub fn contextSamples(self: SavaHParams) usize {
        return self.n_fft - self.hop;
    }

    pub fn featDim(self: SavaHParams) usize {
        return self.nSubframes() * (self.n_mels + 1);
    }

    pub fn fromGguf(g: *const gguf.GenericGguf) Error!SavaHParams {
        const arch = g.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "sava")) return error.UnsupportedArchitecture;

        const frame_samples: usize = g.getU32("sava.frame_samples", 640);
        const n_fft: usize = g.getU32("sava.n_fft", 400);
        const hop: usize = g.getU32("sava.hop", 160);
        const n_mels: usize = g.getU32("sava.n_mels", 128);
        const hidden: usize = g.getU32("sava.hidden", 512);
        const ffn: usize = g.getU32("sava.ffn", 2048);
        const n_layers: usize = g.getU32("sava.n_layers", 4);
        const n_heads: usize = g.getU32("sava.n_heads", 8);
        const n_kv_heads: usize = g.getU32("sava.n_kv_heads", @intCast(@min(n_heads, 4)));
        const default_head_dim: u32 = if (n_heads > 0) @intCast(hidden / n_heads) else 0;
        const head_dim: usize = g.getU32("sava.head_dim", default_head_dim);
        const window: usize = g.getU32("sava.window", 32);
        const rms_eps: f32 = g.getF32("sava.rms_eps", 1e-6);
        const n_horizons: usize = g.getU32("sava.n_horizons", 4);
        const threshold: f32 = g.getF32("sava.threshold", 0.9);

        if (frame_samples == 0 or n_fft == 0 or hop == 0 or n_fft < hop) return error.InvalidHParams;
        if (frame_samples % hop != 0) return error.InvalidHParams;
        if (n_mels == 0 or hidden == 0 or ffn == 0 or n_layers == 0) return error.InvalidHParams;
        if (n_heads == 0 or n_kv_heads == 0 or n_heads % n_kv_heads != 0) return error.InvalidHParams;
        if (head_dim == 0 or window == 0 or n_horizons == 0) return error.InvalidHParams;
        if (!(rms_eps > 0.0) or !std.math.isFinite(rms_eps)) return error.InvalidHParams;
        if (!std.math.isFinite(threshold)) return error.InvalidHParams;

        return .{
            .frame_samples = frame_samples,
            .n_fft = n_fft,
            .hop = hop,
            .n_mels = n_mels,
            .hidden = hidden,
            .ffn = ffn,
            .n_layers = n_layers,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .window = window,
            .rms_eps = rms_eps,
            .n_horizons = n_horizons,
            .threshold = threshold,
        };
    }
};

pub const StepOutput = struct {
    speech_prob: f32,
    lookahead_prob: f32,
    turn_prob: f32,
    is_complete: bool,
};

const TrunkLayer = struct {
    attn_norm: []f32, // [hidden]
    wq: []f32, // [n_heads * head_dim, hidden]
    wk: []f32, // [n_kv_heads * head_dim, hidden]
    wv: []f32, // [n_kv_heads * head_dim, hidden]
    wo: []f32, // [hidden, n_heads * head_dim]
    ffn_norm: []f32, // [hidden]
    w_gate: []f32, // [ffn, hidden]
    w_up: []f32, // [ffn, hidden]
    w_down: []f32, // [hidden, ffn]

    fn deinit(self: *TrunkLayer, allocator: Allocator) void {
        allocator.free(self.attn_norm);
        allocator.free(self.wq);
        allocator.free(self.wk);
        allocator.free(self.wv);
        allocator.free(self.wo);
        allocator.free(self.ffn_norm);
        allocator.free(self.w_gate);
        allocator.free(self.w_up);
        allocator.free(self.w_down);
    }
};

pub const SavaSession = struct {
    allocator: Allocator,
    hparams: SavaHParams,
    step_count: usize = 0,

    // Persistent streaming state
    audio_ctx: []f32, // [n_fft - hop]
    prev_row: []f32, // [feat_dim]
    k_cache: []f32, // [n_layers * window * n_kv_heads * head_dim]
    v_cache: []f32, // [n_layers * window * n_kv_heads * head_dim]

    // Pre-allocated per-step scratch buffers (0 heap allocations in step())
    pcm_buf: []f32, // [context_samples + frame_samples]
    win_buf: []f32, // [n_fft]
    fft_buf: []audio.Complex, // [n_fft / 2 + 1]
    power_buf: []f32, // [n_fft / 2 + 1]
    cur_row: []f32, // [feat_dim]
    mixer_in: []f32, // [2 * feat_dim]
    hidden_buf: []f32, // [hidden]
    norm_buf: []f32, // [hidden]
    q_buf: []f32, // [n_heads * head_dim]
    k_buf: []f32, // [n_kv_heads * head_dim]
    v_buf: []f32, // [n_kv_heads * head_dim]
    attn_out: []f32, // [n_heads * head_dim]
    proj_buf: []f32, // [hidden]
    scores_buf: []f32, // [window]
    gate_buf: []f32, // [ffn]
    up_buf: []f32, // [ffn]
    turn_logits: []f32, // [n_horizons]

    pub fn init(allocator: Allocator, hp: SavaHParams) Allocator.Error!SavaSession {
        const ctx_len = hp.contextSamples();
        const feat_dim = hp.featDim();
        const q_dim = hp.n_heads * hp.head_dim;
        const kv_dim = hp.n_kv_heads * hp.head_dim;
        const cache_len = hp.n_layers * hp.window * kv_dim;
        const n_bins = hp.n_fft / 2 + 1;

        const audio_ctx = try allocator.alloc(f32, ctx_len);
        errdefer allocator.free(audio_ctx);
        const prev_row = try allocator.alloc(f32, feat_dim);
        errdefer allocator.free(prev_row);
        const k_cache = try allocator.alloc(f32, cache_len);
        errdefer allocator.free(k_cache);
        const v_cache = try allocator.alloc(f32, cache_len);
        errdefer allocator.free(v_cache);

        const pcm_buf = try allocator.alloc(f32, ctx_len + hp.frame_samples);
        errdefer allocator.free(pcm_buf);
        const win_buf = try allocator.alloc(f32, hp.n_fft);
        errdefer allocator.free(win_buf);
        const fft_buf = try allocator.alloc(audio.Complex, n_bins);
        errdefer allocator.free(fft_buf);
        const power_buf = try allocator.alloc(f32, n_bins);
        errdefer allocator.free(power_buf);
        const cur_row = try allocator.alloc(f32, feat_dim);
        errdefer allocator.free(cur_row);
        const mixer_in = try allocator.alloc(f32, 2 * feat_dim);
        errdefer allocator.free(mixer_in);
        const hidden_buf = try allocator.alloc(f32, hp.hidden);
        errdefer allocator.free(hidden_buf);
        const norm_buf = try allocator.alloc(f32, hp.hidden);
        errdefer allocator.free(norm_buf);
        const q_buf = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(attn_out);
        const proj_buf = try allocator.alloc(f32, hp.hidden);
        errdefer allocator.free(proj_buf);
        const scores_buf = try allocator.alloc(f32, hp.window);
        errdefer allocator.free(scores_buf);
        const gate_buf = try allocator.alloc(f32, hp.ffn);
        errdefer allocator.free(gate_buf);
        const up_buf = try allocator.alloc(f32, hp.ffn);
        errdefer allocator.free(up_buf);
        const turn_logits = try allocator.alloc(f32, hp.n_horizons);
        errdefer allocator.free(turn_logits);

        var session = SavaSession{
            .allocator = allocator,
            .hparams = hp,
            .audio_ctx = audio_ctx,
            .prev_row = prev_row,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .pcm_buf = pcm_buf,
            .win_buf = win_buf,
            .fft_buf = fft_buf,
            .power_buf = power_buf,
            .cur_row = cur_row,
            .mixer_in = mixer_in,
            .hidden_buf = hidden_buf,
            .norm_buf = norm_buf,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .proj_buf = proj_buf,
            .scores_buf = scores_buf,
            .gate_buf = gate_buf,
            .up_buf = up_buf,
            .turn_logits = turn_logits,
        };
        session.reset();
        return session;
    }

    pub fn reset(self: *SavaSession) void {
        self.step_count = 0;
        @memset(self.audio_ctx, 0.0);
        @memset(self.prev_row, 0.0);
        @memset(self.k_cache, 0.0);
        @memset(self.v_cache, 0.0);
    }

    pub fn deinit(self: *SavaSession) void {
        self.allocator.free(self.audio_ctx);
        self.allocator.free(self.prev_row);
        self.allocator.free(self.k_cache);
        self.allocator.free(self.v_cache);
        self.allocator.free(self.pcm_buf);
        self.allocator.free(self.win_buf);
        self.allocator.free(self.fft_buf);
        self.allocator.free(self.power_buf);
        self.allocator.free(self.cur_row);
        self.allocator.free(self.mixer_in);
        self.allocator.free(self.hidden_buf);
        self.allocator.free(self.norm_buf);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.k_buf);
        self.allocator.free(self.v_buf);
        self.allocator.free(self.attn_out);
        self.allocator.free(self.proj_buf);
        self.allocator.free(self.scores_buf);
        self.allocator.free(self.gate_buf);
        self.allocator.free(self.up_buf);
        self.allocator.free(self.turn_logits);
    }
};

pub const SavaModel = struct {
    allocator: Allocator,
    hparams: SavaHParams,
    n_threads: usize,

    // Precomputed DSP tables (0 runtime trig in step())
    hann_window: []f32, // [n_fft]
    mel_fb: []f32, // [n_mels * (n_fft / 2 + 1)]

    // 2-frame causal mixer
    mixer_w: []f32, // [hidden, 2 * feat_dim]
    mixer_b: ?[]f32, // [hidden]
    mixer_norm: []f32, // [hidden]

    // Transformer trunk
    layers: []TrunkLayer,
    output_norm: []f32, // [hidden]

    // Readout heads
    vad_w: []f32, // [2, hidden]
    vad_b: ?[]f32, // [2]
    turn_w: []f32, // [n_horizons, hidden]
    turn_b: ?[]f32, // [n_horizons]

    pub fn initFromGguf(
        allocator: Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !SavaModel {
        var g = try gguf.GenericGguf.open(allocator, io, path);
        defer g.deinit();
        return initFromGenericGguf(allocator, io, &g, n_threads);
    }

    pub fn initFromGenericGguf(
        allocator: Allocator,
        io: std.Io,
        g: *const gguf.GenericGguf,
        n_threads: usize,
    ) !SavaModel {
        _ = io;
        const hp = try SavaHParams.fromGguf(g);
        const feat_dim = hp.featDim();
        const q_dim = hp.n_heads * hp.head_dim;
        const kv_dim = hp.n_kv_heads * hp.head_dim;

        // Precompute periodic Hann window and Mel filterbank
        const hann_window = try allocator.alloc(f32, hp.n_fft);
        errdefer allocator.free(hann_window);
        const n_fft_f: f64 = @floatFromInt(hp.n_fft);
        for (0..hp.n_fft) |i| {
            const angle = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / n_fft_f;
            hann_window[i] = @floatCast(0.5 * (1.0 - @cos(angle)));
        }

        const mel_fb = try audio.buildMelFilterbank(
            allocator,
            16000,
            hp.n_fft,
            hp.n_mels,
            0.0,
            8000.0,
            false,
        );
        errdefer allocator.free(mel_fb);

        const mixer_w = try loadTensorF32(allocator, g, "mixer.weight", hp.hidden * 2 * feat_dim);
        errdefer allocator.free(mixer_w);
        const mixer_b = try loadOptionalTensorF32(allocator, g, "mixer.bias", hp.hidden);
        errdefer if (mixer_b) |b| allocator.free(b);
        const mixer_norm = try loadTensorF32(allocator, g, "mixer.norm.weight", hp.hidden);
        errdefer allocator.free(mixer_norm);

        const layers = try allocator.alloc(TrunkLayer, hp.n_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit(allocator);
            allocator.free(layers);
        }

        var name_buf: [128]u8 = undefined;
        for (0..hp.n_layers) |i| {
            const attn_norm = try loadTensorF32(allocator, g, fmtName(&name_buf, "blk.{d}.attn_norm.weight", i), hp.hidden);
            errdefer allocator.free(attn_norm);
            const wq = try loadTensorF32(allocator, g, fmtName(&name_buf, "blk.{d}.attn_q.weight", i), q_dim * hp.hidden);
            errdefer allocator.free(wq);
            const wk = try loadTensorF32(allocator, g, fmtName(&name_buf, "blk.{d}.attn_k.weight", i), kv_dim * hp.hidden);
            errdefer allocator.free(wk);
            const wv = try loadTensorF32(allocator, g, fmtName(&name_buf, "blk.{d}.attn_v.weight", i), kv_dim * hp.hidden);
            errdefer allocator.free(wv);
            const wo = try loadTensorF32(allocator, g, fmtName(&name_buf, "blk.{d}.attn_output.weight", i), hp.hidden * q_dim);
            errdefer allocator.free(wo);
            const ffn_norm = try loadTensorF32(allocator, g, fmtName(&name_buf, "blk.{d}.ffn_norm.weight", i), hp.hidden);
            errdefer allocator.free(ffn_norm);
            const w_gate = try loadTensorF32(allocator, g, fmtName(&name_buf, "blk.{d}.ffn_gate.weight", i), hp.ffn * hp.hidden);
            errdefer allocator.free(w_gate);
            const w_up = try loadTensorF32(allocator, g, fmtName(&name_buf, "blk.{d}.ffn_up.weight", i), hp.ffn * hp.hidden);
            errdefer allocator.free(w_up);
            const w_down = try loadTensorF32(allocator, g, fmtName(&name_buf, "blk.{d}.ffn_down.weight", i), hp.hidden * hp.ffn);
            errdefer allocator.free(w_down);

            layers[i] = .{
                .attn_norm = attn_norm,
                .wq = wq,
                .wk = wk,
                .wv = wv,
                .wo = wo,
                .ffn_norm = ffn_norm,
                .w_gate = w_gate,
                .w_up = w_up,
                .w_down = w_down,
            };
            loaded_layers += 1;
        }

        const output_norm = try loadTensorF32(allocator, g, "output_norm.weight", hp.hidden);
        errdefer allocator.free(output_norm);
        const vad_w = try loadTensorF32(allocator, g, "vad_head.weight", 2 * hp.hidden);
        errdefer allocator.free(vad_w);
        const vad_b = try loadOptionalTensorF32(allocator, g, "vad_head.bias", 2);
        errdefer if (vad_b) |b| allocator.free(b);
        const turn_w = try loadTensorF32(allocator, g, "turn_head.weight", hp.n_horizons * hp.hidden);
        errdefer allocator.free(turn_w);
        const turn_b = try loadOptionalTensorF32(allocator, g, "turn_head.bias", hp.n_horizons);
        errdefer if (turn_b) |b| allocator.free(b);

        return .{
            .allocator = allocator,
            .hparams = hp,
            .n_threads = @max(1, n_threads),
            .hann_window = hann_window,
            .mel_fb = mel_fb,
            .mixer_w = mixer_w,
            .mixer_b = mixer_b,
            .mixer_norm = mixer_norm,
            .layers = layers,
            .output_norm = output_norm,
            .vad_w = vad_w,
            .vad_b = vad_b,
            .turn_w = turn_w,
            .turn_b = turn_b,
        };
    }

    pub fn deinit(self: *SavaModel) void {
        self.allocator.free(self.hann_window);
        self.allocator.free(self.mel_fb);
        self.allocator.free(self.mixer_w);
        if (self.mixer_b) |b| self.allocator.free(b);
        self.allocator.free(self.mixer_norm);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.output_norm);
        self.allocator.free(self.vad_w);
        if (self.vad_b) |b| self.allocator.free(b);
        self.allocator.free(self.turn_w);
        if (self.turn_b) |b| self.allocator.free(b);
    }

    pub fn initSession(self: *const SavaModel, allocator: Allocator) Allocator.Error!SavaSession {
        return SavaSession.init(allocator, self.hparams);
    }

    /// Process a single streaming 640-sample (40 ms) PCM frame at 16 kHz.
    pub fn step(self: *const SavaModel, session: *SavaSession, pcm_640: []const f32) !StepOutput {
        const hp = self.hparams;
        if (pcm_640.len != hp.frame_samples) return error.InvalidFrameLength;

        const ctx_len = hp.contextSamples();
        const n_subframes = hp.nSubframes();
        const n_bins = hp.n_fft / 2 + 1;
        const feat_dim = hp.featDim();

        // 1. Causal audio framing: [audio_ctx (240) | pcm_640 (640)] -> 880 samples
        @memcpy(session.pcm_buf[0..ctx_len], session.audio_ctx);
        @memcpy(session.pcm_buf[ctx_len .. ctx_len + hp.frame_samples], pcm_640);
        // Save last ctx_len samples for the next step
        @memcpy(session.audio_ctx, session.pcm_buf[hp.frame_samples .. hp.frame_samples + ctx_len]);

        // 2. Causal Log-Mel (4 Hann windows of 400 ending on each 160 hop) + ln(rms) energy
        const inv_n_fft: f32 = 1.0 / @as(f32, @floatFromInt(hp.n_fft));
        for (0..n_subframes) |f| {
            const start = f * hp.hop;
            const frame = session.pcm_buf[start .. start + hp.n_fft];

            var sum_sq: f32 = 0.0;
            for (0..hp.n_fft) |i| {
                const s = frame[i];
                sum_sq += s * s;
                session.win_buf[i] = s * self.hann_window[i];
            }

            try audio.rfft(session.win_buf, session.fft_buf);

            for (0..n_bins) |k| {
                const c = session.fft_buf[k];
                session.power_buf[k] = c.re * c.re + c.im * c.im;
            }

            const row_base = f * (hp.n_mels + 1);
            for (0..hp.n_mels) |m| {
                const fb_row = self.mel_fb[m * n_bins .. (m + 1) * n_bins];
                const mel_e = dotF32(fb_row, session.power_buf);
                session.cur_row[row_base + m] = @log(@max(mel_e, 1e-10));
            }
            const rms_sq = sum_sq * inv_n_fft;
            session.cur_row[row_base + hp.n_mels] = 0.5 * @log(@max(rms_sq, 1e-12));
        }

        // 3. 2-frame causal mixer: RMSNorm(W * [prev_row | cur_row] + b)
        @memcpy(session.mixer_in[0..feat_dim], session.prev_row);
        @memcpy(session.mixer_in[feat_dim .. 2 * feat_dim], session.cur_row);
        @memcpy(session.prev_row, session.cur_row);

        matVecF32(self.mixer_w, session.mixer_in, session.proj_buf, hp.hidden, 2 * feat_dim);
        if (self.mixer_b) |b| kernels.addBiasInPlace(session.proj_buf, b);
        kernels.rmsNorm(session.proj_buf, session.hidden_buf, self.mixer_norm.ptr, hp.rms_eps);

        // 4. Trunk blocks: pre-RMSNorm + sliding-window GQA + SwiGLU FFN
        const q_dim = hp.n_heads * hp.head_dim;
        const kv_dim = hp.n_kv_heads * hp.head_dim;
        const heads_per_kv = hp.n_heads / hp.n_kv_heads;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hp.head_dim)));
        const write_slot = session.step_count % hp.window;
        const win_len = @min(session.step_count + 1, hp.window);

        for (self.layers, 0..) |*layer, li| {
            // 4a. Pre-RMSNorm + Q/K/V projections
            kernels.rmsNorm(session.hidden_buf, session.norm_buf, layer.attn_norm.ptr, hp.rms_eps);
            matVecF32(layer.wq, session.norm_buf, session.q_buf, q_dim, hp.hidden);
            matVecF32(layer.wk, session.norm_buf, session.k_buf, kv_dim, hp.hidden);
            matVecF32(layer.wv, session.norm_buf, session.v_buf, kv_dim, hp.hidden);

            // Store K, V into sliding-window ring buffer
            const layer_cache_base = li * hp.window * kv_dim;
            const slot_base = layer_cache_base + write_slot * kv_dim;
            @memcpy(session.k_cache[slot_base .. slot_base + kv_dim], session.k_buf);
            @memcpy(session.v_cache[slot_base .. slot_base + kv_dim], session.v_buf);

            // Sliding-window GQA attention using kernels.fastExp4
            for (0..hp.n_heads) |h| {
                const kv_h = h / heads_per_kv;
                const q_head = session.q_buf[h * hp.head_dim .. (h + 1) * hp.head_dim];

                var max_score: f32 = -std.math.inf(f32);
                for (0..win_len) |t| {
                    const k_off = layer_cache_base + t * kv_dim + kv_h * hp.head_dim;
                    const k_head = session.k_cache[k_off .. k_off + hp.head_dim];
                    const s = dotF32(q_head, k_head) * attn_scale;
                    session.scores_buf[t] = s;
                    if (s > max_score) max_score = s;
                }

                softmaxFastExp4(session.scores_buf[0..win_len], max_score);

                const out_head = session.attn_out[h * hp.head_dim .. (h + 1) * hp.head_dim];
                @memset(out_head, 0.0);
                for (0..win_len) |t| {
                    const p = session.scores_buf[t];
                    const v_off = layer_cache_base + t * kv_dim + kv_h * hp.head_dim;
                    const v_head = session.v_cache[v_off .. v_off + hp.head_dim];
                    axpyF32(out_head, v_head, p);
                }
            }

            // Output projection + residual
            matVecF32(layer.wo, session.attn_out, session.proj_buf, hp.hidden, q_dim);
            addInPlaceF32(session.hidden_buf, session.proj_buf);

            // 4b. Pre-RMSNorm + SwiGLU FFN + residual
            kernels.rmsNorm(session.hidden_buf, session.norm_buf, layer.ffn_norm.ptr, hp.rms_eps);
            matVecF32(layer.w_gate, session.norm_buf, session.gate_buf, hp.ffn, hp.hidden);
            matVecF32(layer.w_up, session.norm_buf, session.up_buf, hp.ffn, hp.hidden);
            kernels.siluInPlace(session.gate_buf);
            mulInPlaceF32(session.gate_buf, session.up_buf);
            matVecF32(layer.w_down, session.gate_buf, session.proj_buf, hp.hidden, hp.ffn);
            addInPlaceF32(session.hidden_buf, session.proj_buf);
        }

        // 5. Final RMSNorm
        kernels.rmsNorm(session.hidden_buf, session.norm_buf, self.output_norm.ptr, hp.rms_eps);

        // 6. VAD readout -> sigmoid
        var vad_logits: [2]f32 = undefined;
        matVecF32(self.vad_w, session.norm_buf, &vad_logits, 2, hp.hidden);
        if (self.vad_b) |b| kernels.addBiasInPlace(&vad_logits, b);
        const speech_prob = sigmoidScalar(vad_logits[0]);
        const lookahead_prob = sigmoidScalar(vad_logits[1]);

        // 7. Turn readout -> sigmoid
        matVecF32(self.turn_w, session.norm_buf, session.turn_logits, hp.n_horizons, hp.hidden);
        if (self.turn_b) |b| kernels.addBiasInPlace(session.turn_logits, b);
        const turn_prob = sigmoidScalar(session.turn_logits[0]);

        session.step_count += 1;

        return .{
            .speech_prob = speech_prob,
            .lookahead_prob = lookahead_prob,
            .turn_prob = turn_prob,
            .is_complete = turn_prob >= hp.threshold,
        };
    }

    /// Stream an entire 16 kHz PCM buffer in `frame_samples` (640) chunks and return the final step output.
    pub fn predict(self: *const SavaModel, allocator: Allocator, pcm_16k: []const f32) !StepOutput {
        var session = try self.initSession(allocator);
        defer session.deinit();

        const frame_len = self.hparams.frame_samples;
        const pad_frame = try allocator.alloc(f32, frame_len);
        defer allocator.free(pad_frame);

        if (pcm_16k.len == 0) {
            @memset(pad_frame, 0.0);
            return self.step(&session, pad_frame);
        }

        var out: StepOutput = undefined;
        var pos: usize = 0;
        while (pos < pcm_16k.len) {
            const rem = pcm_16k.len - pos;
            if (rem >= frame_len) {
                out = try self.step(&session, pcm_16k[pos .. pos + frame_len]);
                pos += frame_len;
            } else {
                @memcpy(pad_frame[0..rem], pcm_16k[pos..]);
                @memset(pad_frame[rem..], 0.0);
                out = try self.step(&session, pad_frame);
                pos = pcm_16k.len;
            }
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// SIMD-friendly F32 Math Helpers
// ---------------------------------------------------------------------------

inline fn sigmoidScalar(x: f32) f32 {
    const v: @Vector(4, f32) = .{ -x, 0.0, 0.0, 0.0 };
    const e: [4]f32 = kernels.fastExp4(v);
    return 1.0 / (1.0 + e[0]);
}

fn softmaxFastExp4(scores: []f32, max_val: f32) void {
    const V4 = @Vector(4, f32);
    const max_v: V4 = @splat(max_val);
    var sum_v: V4 = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= scores.len) : (i += 4) {
        const v: V4 = scores[i..][0..4].*;
        const e = kernels.fastExp4(v - max_v);
        scores[i..][0..4].* = e;
        sum_v += e;
    }
    var sum: f32 = @reduce(.Add, sum_v);
    if (i < scores.len) {
        var tail: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        const rem = scores.len - i;
        for (0..rem) |j| tail[j] = scores[i + j] - max_val;
        const e: [4]f32 = kernels.fastExp4(tail);
        for (0..rem) |j| {
            scores[i + j] = e[j];
            sum += e[j];
        }
    }
    const inv_sum: f32 = if (sum > 0.0) 1.0 / sum else 0.0;
    const inv_v: V4 = @splat(inv_sum);
    i = 0;
    while (i + 4 <= scores.len) : (i += 4) {
        const v: V4 = scores[i..][0..4].*;
        scores[i..][0..4].* = v * inv_v;
    }
    while (i < scores.len) : (i += 1) {
        scores[i] *= inv_sum;
    }
}

inline fn dotF32(a: []const f32, b: []const f32) f32 {
    const V4 = @Vector(4, f32);
    var acc0: V4 = @splat(0.0);
    var acc1: V4 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const a0: V4 = a[i..][0..4].*;
        const b0: V4 = b[i..][0..4].*;
        const a1: V4 = a[i + 4 ..][0..4].*;
        const b1: V4 = b[i + 4 ..][0..4].*;
        acc0 = @mulAdd(V4, a0, b0, acc0);
        acc1 = @mulAdd(V4, a1, b1, acc1);
    }
    while (i + 4 <= a.len) : (i += 4) {
        const a0: V4 = a[i..][0..4].*;
        const b0: V4 = b[i..][0..4].*;
        acc0 = @mulAdd(V4, a0, b0, acc0);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

fn matVecF32(w: []const f32, x: []const f32, y: []f32, rows: usize, cols: usize) void {
    for (0..rows) |r| {
        const row = w[r * cols .. (r + 1) * cols];
        y[r] = dotF32(row, x);
    }
}

inline fn axpyF32(dst: []f32, src: []const f32, alpha: f32) void {
    const V4 = @Vector(4, f32);
    const av: V4 = @splat(alpha);
    var i: usize = 0;
    while (i + 4 <= dst.len) : (i += 4) {
        const d: V4 = dst[i..][0..4].*;
        const s: V4 = src[i..][0..4].*;
        dst[i..][0..4].* = @mulAdd(V4, s, av, d);
    }
    while (i < dst.len) : (i += 1) {
        dst[i] += src[i] * alpha;
    }
}

inline fn addInPlaceF32(dst: []f32, src: []const f32) void {
    const V4 = @Vector(4, f32);
    var i: usize = 0;
    while (i + 4 <= dst.len) : (i += 4) {
        const d: V4 = dst[i..][0..4].*;
        const s: V4 = src[i..][0..4].*;
        dst[i..][0..4].* = d + s;
    }
    while (i < dst.len) : (i += 1) {
        dst[i] += src[i];
    }
}

inline fn mulInPlaceF32(dst: []f32, src: []const f32) void {
    const V4 = @Vector(4, f32);
    var i: usize = 0;
    while (i + 4 <= dst.len) : (i += 4) {
        const d: V4 = dst[i..][0..4].*;
        const s: V4 = src[i..][0..4].*;
        dst[i..][0..4].* = d * s;
    }
    while (i < dst.len) : (i += 1) {
        dst[i] *= src[i];
    }
}

// ---------------------------------------------------------------------------
// GGUF Tensor Loading Helpers
// ---------------------------------------------------------------------------

fn fmtName(buf: []u8, comptime fmt: []const u8, idx: usize) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
}

fn loadTensorF32(allocator: Allocator, g: *const gguf.GenericGguf, name: []const u8, expected_elems: usize) ![]f32 {
    const tv = g.getTensor(name) orelse return error.MissingTensor;
    const ne = try tv.numElements();
    if (ne != expected_elems) return error.InvalidTensorShape;
    return tv.copyToF32(allocator);
}

fn loadOptionalTensorF32(allocator: Allocator, g: *const gguf.GenericGguf, name: []const u8, expected_elems: usize) !?[]f32 {
    const tv = g.getTensor(name) orelse return null;
    const ne = try tv.numElements();
    if (ne != expected_elems) return error.InvalidTensorShape;
    return try tv.copyToF32(allocator);
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

const TestGgufBuilder = struct {
    allocator: Allocator,
    kv_buf: std.ArrayListUnmanaged(u8) = .empty,
    kv_count: u64 = 0,
    tensor_info_buf: std.ArrayListUnmanaged(u8) = .empty,
    tensor_data_buf: std.ArrayListUnmanaged(u8) = .empty,
    tensor_count: u64 = 0,

    fn deinit(self: *TestGgufBuilder) void {
        self.kv_buf.deinit(self.allocator);
        self.tensor_info_buf.deinit(self.allocator);
        self.tensor_data_buf.deinit(self.allocator);
    }

    fn appendInt(list: *std.ArrayListUnmanaged(u8), allocator: Allocator, comptime T: type, val: T) !void {
        var bytes: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &bytes, val, .little);
        try list.appendSlice(allocator, &bytes);
    }

    fn appendStr(list: *std.ArrayListUnmanaged(u8), allocator: Allocator, s: []const u8) !void {
        try appendInt(list, allocator, u64, @intCast(s.len));
        try list.appendSlice(allocator, s);
    }

    fn addString(self: *TestGgufBuilder, key: []const u8, val: []const u8) !void {
        try appendStr(&self.kv_buf, self.allocator, key);
        try appendInt(&self.kv_buf, self.allocator, u32, 8); // GGUF_TYPE_STRING
        try appendStr(&self.kv_buf, self.allocator, val);
        self.kv_count += 1;
    }

    fn addU32(self: *TestGgufBuilder, key: []const u8, val: u32) !void {
        try appendStr(&self.kv_buf, self.allocator, key);
        try appendInt(&self.kv_buf, self.allocator, u32, 4); // GGUF_TYPE_UINT32
        try appendInt(&self.kv_buf, self.allocator, u32, val);
        self.kv_count += 1;
    }

    fn addF32(self: *TestGgufBuilder, key: []const u8, val: f32) !void {
        try appendStr(&self.kv_buf, self.allocator, key);
        try appendInt(&self.kv_buf, self.allocator, u32, 6); // GGUF_TYPE_FLOAT32
        try appendInt(&self.kv_buf, self.allocator, u32, @bitCast(val));
        self.kv_count += 1;
    }

    fn addTensorF32(self: *TestGgufBuilder, name: []const u8, dims: []const u64, seed: u32, fill_one: bool) !void {
        // Align tensor_data_buf to 32 bytes
        const rem = self.tensor_data_buf.items.len % 32;
        if (rem != 0) {
            try self.tensor_data_buf.appendNTimes(self.allocator, 0, 32 - rem);
        }
        const offset: u64 = @intCast(self.tensor_data_buf.items.len);

        try appendStr(&self.tensor_info_buf, self.allocator, name);
        try appendInt(&self.tensor_info_buf, self.allocator, u32, @intCast(dims.len));
        var ne: usize = 1;
        for (dims) |d| {
            try appendInt(&self.tensor_info_buf, self.allocator, u64, d);
            ne *= @intCast(d);
        }
        try appendInt(&self.tensor_info_buf, self.allocator, u32, 0); // GGML_TYPE_F32
        try appendInt(&self.tensor_info_buf, self.allocator, u64, offset);

        var state: u32 = seed ^ 0x9e3779b9;
        for (0..ne) |_| {
            const val: f32 = if (fill_one) 1.0 else blk: {
                state = state *% 1664525 +% 1013904223;
                const u: f32 = @floatFromInt(state >> 8);
                break :blk (u / 16777216.0 - 0.5) * 0.1;
            };
            try appendInt(&self.tensor_data_buf, self.allocator, u32, @bitCast(val));
        }
        self.tensor_count += 1;
    }

    fn finish(self: *TestGgufBuilder) ![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "GGUF");
        try appendInt(&out, self.allocator, u32, 3); // version 3
        try appendInt(&out, self.allocator, u64, self.tensor_count);
        try appendInt(&out, self.allocator, u64, self.kv_count);
        try out.appendSlice(self.allocator, self.kv_buf.items);
        try out.appendSlice(self.allocator, self.tensor_info_buf.items);

        const rem = out.items.len % 32;
        if (rem != 0) {
            try out.appendNTimes(self.allocator, 0, 32 - rem);
        }
        try out.appendSlice(self.allocator, self.tensor_data_buf.items);
        return out.toOwnedSlice(self.allocator);
    }
};

test "SavaHParams rejects unsupported architecture" {
    const allocator = std.testing.allocator;
    var b = TestGgufBuilder{ .allocator = allocator };
    defer b.deinit();

    try b.addString("general.architecture", "whisper");
    const bytes = try b.finish();
    defer allocator.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(allocator, bytes);
    defer g.deinit();

    try std.testing.expectError(error.UnsupportedArchitecture, SavaHParams.fromGguf(&g));
}

test "SavaModel synthetic tiny GGUF v3 streaming multi-step end-to-end" {
    const allocator = std.testing.allocator;
    var b = TestGgufBuilder{ .allocator = allocator };
    defer b.deinit();

    const frame_samples: u32 = 640;
    const n_fft: u32 = 400;
    const hop: u32 = 160;
    const n_mels: u32 = 8;
    const hidden: u32 = 16;
    const ffn: u32 = 32;
    const n_layers: u32 = 2;
    const n_heads: u32 = 4;
    const n_kv_heads: u32 = 2;
    const head_dim: u32 = 4;
    const window: u32 = 4;
    const n_horizons: u32 = 4;
    const threshold: f32 = 0.5;

    try b.addString("general.architecture", "sava");
    try b.addU32("sava.frame_samples", frame_samples);
    try b.addU32("sava.n_fft", n_fft);
    try b.addU32("sava.hop", hop);
    try b.addU32("sava.n_mels", n_mels);
    try b.addU32("sava.hidden", hidden);
    try b.addU32("sava.ffn", ffn);
    try b.addU32("sava.n_layers", n_layers);
    try b.addU32("sava.n_heads", n_heads);
    try b.addU32("sava.n_kv_heads", n_kv_heads);
    try b.addU32("sava.head_dim", head_dim);
    try b.addU32("sava.window", window);
    try b.addF32("sava.rms_eps", 1e-6);
    try b.addU32("sava.n_horizons", n_horizons);
    try b.addF32("sava.threshold", threshold);

    const n_subframes: u64 = frame_samples / hop;
    const feat_dim: u64 = n_subframes * (n_mels + 1);
    const q_dim: u64 = n_heads * head_dim;
    const kv_dim: u64 = n_kv_heads * head_dim;

    try b.addTensorF32("mixer.weight", &.{ 2 * feat_dim, hidden }, 1, false);
    try b.addTensorF32("mixer.bias", &.{hidden}, 2, false);
    try b.addTensorF32("mixer.norm.weight", &.{hidden}, 3, true);

    var name_buf: [128]u8 = undefined;
    for (0..n_layers) |li| {
        const seed_base: u32 = @intCast(100 + li * 20);
        try b.addTensorF32(fmtName(&name_buf, "blk.{d}.attn_norm.weight", li), &.{hidden}, seed_base + 1, true);
        try b.addTensorF32(fmtName(&name_buf, "blk.{d}.attn_q.weight", li), &.{ hidden, q_dim }, seed_base + 2, false);
        try b.addTensorF32(fmtName(&name_buf, "blk.{d}.attn_k.weight", li), &.{ hidden, kv_dim }, seed_base + 3, false);
        try b.addTensorF32(fmtName(&name_buf, "blk.{d}.attn_v.weight", li), &.{ hidden, kv_dim }, seed_base + 4, false);
        try b.addTensorF32(fmtName(&name_buf, "blk.{d}.attn_output.weight", li), &.{ q_dim, hidden }, seed_base + 5, false);
        try b.addTensorF32(fmtName(&name_buf, "blk.{d}.ffn_norm.weight", li), &.{hidden}, seed_base + 6, true);
        try b.addTensorF32(fmtName(&name_buf, "blk.{d}.ffn_gate.weight", li), &.{ hidden, ffn }, seed_base + 7, false);
        try b.addTensorF32(fmtName(&name_buf, "blk.{d}.ffn_up.weight", li), &.{ hidden, ffn }, seed_base + 8, false);
        try b.addTensorF32(fmtName(&name_buf, "blk.{d}.ffn_down.weight", li), &.{ ffn, hidden }, seed_base + 9, false);
    }

    try b.addTensorF32("output_norm.weight", &.{hidden}, 500, true);
    try b.addTensorF32("vad_head.weight", &.{ hidden, 2 }, 501, false);
    try b.addTensorF32("vad_head.bias", &.{2}, 502, false);
    try b.addTensorF32("turn_head.weight", &.{ hidden, n_horizons }, 503, false);
    try b.addTensorF32("turn_head.bias", &.{n_horizons}, 504, false);

    const bytes = try b.finish();
    defer allocator.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(allocator, bytes);
    defer g.deinit();

    var model = try SavaModel.initFromGenericGguf(allocator, std.testing.io, &g, 1);
    defer model.deinit();

    // Streaming multi-step test (6 steps > window=4 to exercise ring-buffer wrap-around)
    var session = try model.initSession(allocator);
    defer session.deinit();

    var frame: [640]f32 = undefined;
    for (0..6) |step_idx| {
        for (0..640) |i| {
            const t = @as(f32, @floatFromInt(step_idx * 640 + i)) / 16000.0;
            frame[i] = 0.25 * @sin(2.0 * std.math.pi * 440.0 * t);
        }
        const out = try model.step(&session, &frame);
        try std.testing.expect(std.math.isFinite(out.speech_prob));
        try std.testing.expect(std.math.isFinite(out.lookahead_prob));
        try std.testing.expect(std.math.isFinite(out.turn_prob));
        try std.testing.expect(out.speech_prob >= 0.0 and out.speech_prob <= 1.0);
        try std.testing.expect(out.lookahead_prob >= 0.0 and out.lookahead_prob <= 1.0);
        try std.testing.expect(out.turn_prob >= 0.0 and out.turn_prob <= 1.0);
        try std.testing.expectEqual(out.turn_prob >= threshold, out.is_complete);
    }
    try std.testing.expectEqual(@as(usize, 6), session.step_count);

    // Reject wrong frame length
    try std.testing.expectError(error.InvalidFrameLength, model.step(&session, frame[0..320]));

    // End-to-end predict() with multi-frame + partial trailing frame
    var pcm: [640 * 2 + 100]f32 = undefined;
    for (&pcm, 0..) |*s, i| {
        const t = @as(f32, @floatFromInt(i)) / 16000.0;
        s.* = 0.2 * @sin(2.0 * std.math.pi * 220.0 * t);
    }
    const pred = try model.predict(allocator, &pcm);
    try std.testing.expect(pred.speech_prob >= 0.0 and pred.speech_prob <= 1.0);
    try std.testing.expect(pred.lookahead_prob >= 0.0 and pred.lookahead_prob <= 1.0);
    try std.testing.expect(pred.turn_prob >= 0.0 and pred.turn_prob <= 1.0);
    try std.testing.expectEqual(pred.turn_prob >= threshold, pred.is_complete);
}
