//! Pure-Zig Inworld SAVA (Streaming Audio VAD + End-of-Turn) inference engine.
//!
//! Architecture (`general.architecture == "sava"`):
//! - Streaming 640-sample (40 ms @ 16 kHz) frames with 240-sample causal audio context
//! - Causal Log-Mel (4 x 400-pt Hann windows, hop 160, `audio.rfft`) + frame `ln(rms)` energy
//! - 2-frame causal mixer (`RMSNorm(W * [row_{t-1} | row_t])`)
//! - Hybrid trunk: Mamba-2 SSM blocks + Sliding-Window GQA Attention (RoPE + QK-Norm + XSA) + SwiGLU MLP
//! - Final trunk RMSNorm + VAD branch (SWA + MLP + on-time & lookahead readouts)
//!   + Turn branch (previous speech prob embedding + SWA + MLP + multi-horizon turn readout)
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

pub const AttnHParams = struct {
    n_heads: usize = 8,
    n_kv_heads: usize = 2,
    head_dim: usize = 64,
    window: usize = 512,
    xsa: bool = true,
    xsa_alpha: f32 = 1.0,
};

pub const SavaHParams = struct {
    sample_rate: usize = 16000,
    frame_samples: usize = 640,
    context_samples: usize = 240,
    n_fft: usize = 400,
    hop: usize = 160,
    n_mels: usize = 128,
    mel_floor: f32 = 1e-10,
    log_energy_floor: f32 = 1e-5,

    hidden: usize = 512,
    ffn: usize = 2048,
    rms_eps: f32 = 1e-6,
    n_layers: usize = 4,

    // Mamba-2 SSM parameters
    ssm_expand: usize = 2,
    ssm_head_dim: usize = 64,
    ssm_state: usize = 128,
    ssm_groups: usize = 1,
    ssm_conv_kernel: usize = 4,

    // Attention parameters
    attn: AttnHParams = .{},
    vad_hidden: usize = 512,
    vad_ffn: usize = 1536,
    vad_attn: AttnHParams = .{},
    turn_hidden: usize = 512,
    turn_ffn: usize = 1536,
    turn_attn: AttnHParams = .{},

    vad_embed: usize = 64,
    n_horizons: usize = 4,
    threshold: f32 = 0.9,

    pub fn nSubframes(self: SavaHParams) usize {
        return self.frame_samples / self.hop;
    }

    pub fn featDim(self: SavaHParams) usize {
        return self.nSubframes() * self.n_mels + 1;
    }

    pub fn ssmInner(self: SavaHParams) usize {
        return self.hidden * self.ssm_expand;
    }

    pub fn ssmHeads(self: SavaHParams) usize {
        return self.ssmInner() / self.ssm_head_dim;
    }

    pub fn ssmConvDim(self: SavaHParams) usize {
        return self.ssmInner() + 2 * self.ssm_groups * self.ssm_state;
    }

    pub fn fromGguf(g: *const gguf.GenericGguf) Error!SavaHParams {
        const arch = g.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "sava")) return error.UnsupportedArchitecture;

        const sample_rate: usize = g.getU32("stt.frontend.sample_rate", 16000);
        const frame_samples: usize = g.getU32("stt.sava.frame_samples", 640);
        const n_fft: usize = g.getU32("stt.frontend.n_fft", 400);
        const hop: usize = g.getU32("stt.frontend.hop_length", 160);
        const context_samples: usize = g.getU32("stt.sava.context_samples", @intCast(n_fft -| hop));
        const n_mels: usize = g.getU32("stt.frontend.num_mels", 128);
        const mel_floor: f32 = g.getF32("stt.sava.mel_floor", 1e-10);
        const log_energy_floor: f32 = g.getF32("stt.sava.log_energy_floor", 1e-5);

        const hidden: usize = g.getU32("stt.sava.hidden_size", 512);
        const ffn: usize = g.getU32("stt.sava.ffn_size", 2048);
        const rms_eps: f32 = g.getF32("stt.sava.rms_eps", 1e-6);

        // Count trunk layers directly from tensors
        var n_layers: usize = 0;
        var name_buf: [128]u8 = undefined;
        while (true) : (n_layers += 1) {
            const has_ssm = g.getTensor(fmtName(&name_buf, "trunk.{d}.ssm.in.weight", n_layers)) != null;
            const has_attn = g.getTensor(fmtName(&name_buf, "trunk.{d}.attn.qkv.weight", n_layers)) != null;
            if (!has_ssm and !has_attn) break;
        }
        if (n_layers == 0) return error.InvalidHParams;

        const ssm_expand: usize = g.getU32("stt.sava.mamba.expand", 2);
        const ssm_head_dim: usize = g.getU32("stt.sava.mamba.head_dim", 64);
        const ssm_state: usize = g.getU32("stt.sava.mamba.state_size", 128);
        const ssm_groups: usize = g.getU32("stt.sava.mamba.num_groups", 1);
        const ssm_conv_kernel: usize = g.getU32("stt.sava.mamba.conv_kernel", 4);

        const attn = AttnHParams{
            .n_heads = g.getU32("stt.sava.attention.num_heads", 8),
            .n_kv_heads = g.getU32("stt.sava.attention.num_kv_heads", 2),
            .head_dim = g.getU32("stt.sava.attention.head_dim", 64),
            .window = g.getU32("stt.sava.attention.sliding_window", 512),
            .xsa = getMetaBool(g, "stt.sava.attention.xsa", true),
            .xsa_alpha = g.getF32("stt.sava.attention.xsa_alpha", 1.0),
        };

        const vad_hidden: usize = g.getU32("stt.sava.vad_branch.hidden_size", @intCast(hidden));
        const vad_ffn: usize = g.getU32("stt.sava.vad_branch.ffn_size", 1536);
        const vad_attn = AttnHParams{
            .n_heads = g.getU32("stt.sava.vad_branch.attention.num_heads", @intCast(attn.n_heads)),
            .n_kv_heads = g.getU32("stt.sava.vad_branch.attention.num_kv_heads", @intCast(attn.n_kv_heads)),
            .head_dim = g.getU32("stt.sava.vad_branch.attention.head_dim", @intCast(attn.head_dim)),
            .window = g.getU32("stt.sava.vad_branch.attention.sliding_window", @intCast(attn.window)),
            .xsa = getMetaBool(g, "stt.sava.vad_branch.attention.xsa", attn.xsa),
            .xsa_alpha = g.getF32("stt.sava.vad_branch.attention.xsa_alpha", attn.xsa_alpha),
        };

        const turn_hidden: usize = g.getU32("stt.sava.turn_branch.hidden_size", @intCast(hidden));
        const turn_ffn: usize = g.getU32("stt.sava.turn_branch.ffn_size", 1536);
        const turn_attn = AttnHParams{
            .n_heads = g.getU32("stt.sava.turn_branch.attention.num_heads", @intCast(attn.n_heads)),
            .n_kv_heads = g.getU32("stt.sava.turn_branch.attention.num_kv_heads", @intCast(attn.n_kv_heads)),
            .head_dim = g.getU32("stt.sava.turn_branch.attention.head_dim", @intCast(attn.head_dim)),
            .window = g.getU32("stt.sava.turn_branch.attention.sliding_window", @intCast(attn.window)),
            .xsa = getMetaBool(g, "stt.sava.turn_branch.attention.xsa", attn.xsa),
            .xsa_alpha = g.getF32("stt.sava.turn_branch.attention.xsa_alpha", attn.xsa_alpha),
        };

        const vad_embed: usize = g.getU32("stt.sava.vad_embed_size", 64);
        const n_horizons: usize = if (g.getTensor("head.turn.readout.bias")) |tv|
            std.math.cast(usize, tv.dims[0]) orelse return error.InvalidHParams
        else
            4;
        const threshold: f32 = g.getF32("stt.sava.threshold", 0.9);

        if (sample_rate == 0 or frame_samples == 0 or n_fft == 0 or hop == 0 or n_fft < hop) return error.InvalidHParams;
        if (frame_samples % hop != 0 or context_samples != n_fft - hop) return error.InvalidHParams;
        if (n_mels == 0 or hidden == 0 or ffn == 0 or vad_hidden == 0 or vad_ffn == 0 or turn_hidden == 0 or turn_ffn == 0) return error.InvalidHParams;
        if (ssm_expand == 0 or ssm_head_dim == 0 or ssm_state == 0 or ssm_groups == 0 or ssm_conv_kernel < 2) return error.InvalidHParams;
        if ((hidden * ssm_expand) % ssm_head_dim != 0) return error.InvalidHParams;
        if (((hidden * ssm_expand) / ssm_head_dim) % ssm_groups != 0) return error.InvalidHParams;
        for ([_]AttnHParams{ attn, vad_attn, turn_attn }) |a| {
            if (a.n_heads == 0 or a.n_kv_heads == 0 or a.n_heads % a.n_kv_heads != 0) return error.InvalidHParams;
            if (a.head_dim == 0 or a.head_dim % 2 != 0 or a.window == 0) return error.InvalidHParams;
        }
        if (vad_embed == 0 or n_horizons == 0) return error.InvalidHParams;
        if (!(rms_eps > 0.0) or !std.math.isFinite(rms_eps)) return error.InvalidHParams;
        if (!std.math.isFinite(threshold)) return error.InvalidHParams;

        return .{
            .sample_rate = sample_rate,
            .frame_samples = frame_samples,
            .context_samples = context_samples,
            .n_fft = n_fft,
            .hop = hop,
            .n_mels = n_mels,
            .mel_floor = mel_floor,
            .log_energy_floor = log_energy_floor,
            .hidden = hidden,
            .ffn = ffn,
            .rms_eps = rms_eps,
            .n_layers = n_layers,
            .ssm_expand = ssm_expand,
            .ssm_head_dim = ssm_head_dim,
            .ssm_state = ssm_state,
            .ssm_groups = ssm_groups,
            .ssm_conv_kernel = ssm_conv_kernel,
            .attn = attn,
            .vad_hidden = vad_hidden,
            .vad_ffn = vad_ffn,
            .vad_attn = vad_attn,
            .turn_hidden = turn_hidden,
            .turn_ffn = turn_ffn,
            .turn_attn = turn_attn,
            .vad_embed = vad_embed,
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

const MlpWeights = struct {
    norm: []f32, // [hidden]
    gate: []f32, // [ffn, hidden]
    up: []f32, // [ffn, hidden]
    down: []f32, // [hidden, ffn]

    fn deinit(self: *MlpWeights, allocator: Allocator) void {
        allocator.free(self.norm);
        allocator.free(self.gate);
        allocator.free(self.up);
        allocator.free(self.down);
    }
};

const SsmWeights = struct {
    norm: []f32, // [hidden]
    in_proj: []f32, // [inner + cdim + heads, hidden]
    conv_w: []f32, // [cdim, conv_kernel]
    conv_b: []f32, // [cdim]
    dt_b: []f32, // [heads]
    a: []f32, // [heads]
    d: []f32, // [heads]
    norm_gated: []f32, // [inner]
    out_proj: []f32, // [hidden, inner]

    fn deinit(self: *SsmWeights, allocator: Allocator) void {
        allocator.free(self.norm);
        allocator.free(self.in_proj);
        allocator.free(self.conv_w);
        allocator.free(self.conv_b);
        allocator.free(self.dt_b);
        allocator.free(self.a);
        allocator.free(self.d);
        allocator.free(self.norm_gated);
        allocator.free(self.out_proj);
    }
};

const AttnWeights = struct {
    norm: []f32, // [hidden]
    qkv: []f32, // [(n_heads + 2*n_kv_heads)*head_dim, hidden]
    q_norm: []f32, // [head_dim]
    k_norm: []f32, // [head_dim]
    out_proj: []f32, // [hidden, n_heads*head_dim]

    fn deinit(self: *AttnWeights, allocator: Allocator) void {
        allocator.free(self.norm);
        allocator.free(self.qkv);
        allocator.free(self.q_norm);
        allocator.free(self.k_norm);
        allocator.free(self.out_proj);
    }
};

const TrunkLayer = struct {
    mix: union(enum) {
        ssm: SsmWeights,
        attn: AttnWeights,
    },
    mlp: MlpWeights,

    fn deinit(self: *TrunkLayer, allocator: Allocator) void {
        switch (self.mix) {
            .ssm => |*s| s.deinit(allocator),
            .attn => |*a| a.deinit(allocator),
        }
        self.mlp.deinit(allocator);
    }
};

const SsmState = struct {
    conv: []f32, // [cdim * (conv_kernel - 1)]
    ssm: []f32, // [heads * head_dim * state_size]

    fn init(allocator: Allocator, hp: SavaHParams) Allocator.Error!SsmState {
        const conv = try allocator.alloc(f32, hp.ssmConvDim() * (hp.ssm_conv_kernel - 1));
        errdefer allocator.free(conv);
        const ssm = try allocator.alloc(f32, hp.ssmHeads() * hp.ssm_head_dim * hp.ssm_state);
        errdefer allocator.free(ssm);
        return .{ .conv = conv, .ssm = ssm };
    }

    fn reset(self: *SsmState) void {
        @memset(self.conv, 0.0);
        @memset(self.ssm, 0.0);
    }

    fn deinit(self: *SsmState, allocator: Allocator) void {
        allocator.free(self.conv);
        allocator.free(self.ssm);
    }
};

const AttnState = struct {
    k_ring: []f32, // [window * n_kv_heads * head_dim]
    v_ring: []f32, // [window * n_kv_heads * head_dim]

    fn init(allocator: Allocator, a: AttnHParams) Allocator.Error!AttnState {
        const len = a.window * a.n_kv_heads * a.head_dim;
        const k_ring = try allocator.alloc(f32, len);
        errdefer allocator.free(k_ring);
        const v_ring = try allocator.alloc(f32, len);
        errdefer allocator.free(v_ring);
        return .{ .k_ring = k_ring, .v_ring = v_ring };
    }

    fn reset(self: *AttnState) void {
        @memset(self.k_ring, 0.0);
        @memset(self.v_ring, 0.0);
    }

    fn deinit(self: *AttnState, allocator: Allocator) void {
        allocator.free(self.k_ring);
        allocator.free(self.v_ring);
    }
};

pub const SavaSession = struct {
    allocator: Allocator,
    hparams: SavaHParams,
    step_count: usize = 0,

    // Persistent streaming state
    audio_ctx: []f32, // [context_samples]
    prev_row: []f32, // [feat_dim]
    prev_speech: f32 = 0.0,
    ssm_states: []SsmState,
    attn_states: []AttnState, // trunk attn layers + vad_attn + turn_attn

    // Pre-allocated per-step scratch buffers (0 heap allocations in step())
    pcm_buf: []f32, // [context_samples + frame_samples]
    win_buf: []f32, // [n_fft]
    fft_buf: []audio.Complex, // [n_fft / 2 + 1]
    power_buf: []f32, // [n_fft / 2 + 1]
    cur_row: []f32, // [feat_dim]
    mixer_in: []f32, // [2 * feat_dim]

    hidden_buf: []f32, // [max_hidden]
    norm_buf: []f32, // [max_hidden]
    proj_buf: []f32, // [max_hidden]
    hn_buf: []f32, // [hidden]
    branch_buf: []f32, // [max_hidden]
    turn_in_buf: []f32, // [hidden + vad_embed]

    // SSM scratch
    ssm_u: []f32, // [inner + cdim + heads]
    ssm_c: []f32, // [cdim]
    ssm_y: []f32, // [inner]

    // Attention scratch
    rope_cos: []f32, // [max_head_dim / 2]
    rope_sin: []f32, // [max_head_dim / 2]
    qkv_buf: []f32, // [max (n_heads + 2*n_kv_heads) * head_dim]
    attn_out: []f32, // [max n_heads * head_dim]
    scores_buf: []f32, // [max_window]

    // MLP scratch
    gate_buf: []f32, // [max_ffn]
    up_buf: []f32, // [max_ffn]

    // Turn readout scratch
    turn_logits: []f32, // [n_horizons]

    pub fn init(allocator: Allocator, hp: SavaHParams, n_ssm: usize, attn_cfgs: []const AttnHParams) Allocator.Error!SavaSession {
        const feat_dim = hp.featDim();
        const n_bins = hp.n_fft / 2 + 1;
        const max_hidden = @max(hp.hidden, @max(hp.vad_hidden, hp.turn_hidden));
        const max_ffn = @max(hp.ffn, @max(hp.vad_ffn, hp.turn_ffn));

        var max_qkv: usize = 0;
        var max_q: usize = 0;
        var max_win: usize = 0;
        var max_hd: usize = 0;
        for (attn_cfgs) |a| {
            max_qkv = @max(max_qkv, (a.n_heads + 2 * a.n_kv_heads) * a.head_dim);
            max_q = @max(max_q, a.n_heads * a.head_dim);
            max_win = @max(max_win, a.window);
            max_hd = @max(max_hd, a.head_dim);
        }

        const audio_ctx = try allocator.alloc(f32, hp.context_samples);
        errdefer allocator.free(audio_ctx);
        const prev_row = try allocator.alloc(f32, feat_dim);
        errdefer allocator.free(prev_row);

        const ssm_states = try allocator.alloc(SsmState, n_ssm);
        var ssm_init: usize = 0;
        errdefer {
            for (ssm_states[0..ssm_init]) |*s| s.deinit(allocator);
            allocator.free(ssm_states);
        }
        for (0..n_ssm) |i| {
            ssm_states[i] = try SsmState.init(allocator, hp);
            ssm_init += 1;
        }

        const attn_states = try allocator.alloc(AttnState, attn_cfgs.len);
        var attn_init: usize = 0;
        errdefer {
            for (attn_states[0..attn_init]) |*s| s.deinit(allocator);
            allocator.free(attn_states);
        }
        for (attn_cfgs, 0..) |cfg, i| {
            attn_states[i] = try AttnState.init(allocator, cfg);
            attn_init += 1;
        }

        const pcm_buf = try allocator.alloc(f32, hp.context_samples + hp.frame_samples);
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

        const hidden_buf = try allocator.alloc(f32, max_hidden);
        errdefer allocator.free(hidden_buf);
        const norm_buf = try allocator.alloc(f32, max_hidden);
        errdefer allocator.free(norm_buf);
        const proj_buf = try allocator.alloc(f32, max_hidden);
        errdefer allocator.free(proj_buf);
        const hn_buf = try allocator.alloc(f32, hp.hidden);
        errdefer allocator.free(hn_buf);
        const branch_buf = try allocator.alloc(f32, max_hidden);
        errdefer allocator.free(branch_buf);
        const turn_in_buf = try allocator.alloc(f32, hp.hidden + hp.vad_embed);
        errdefer allocator.free(turn_in_buf);

        const ssm_u = try allocator.alloc(f32, hp.ssmInner() + hp.ssmConvDim() + hp.ssmHeads());
        errdefer allocator.free(ssm_u);
        const ssm_c = try allocator.alloc(f32, hp.ssmConvDim());
        errdefer allocator.free(ssm_c);
        const ssm_y = try allocator.alloc(f32, hp.ssmInner());
        errdefer allocator.free(ssm_y);

        const rope_cos = try allocator.alloc(f32, max_hd / 2);
        errdefer allocator.free(rope_cos);
        const rope_sin = try allocator.alloc(f32, max_hd / 2);
        errdefer allocator.free(rope_sin);
        const qkv_buf = try allocator.alloc(f32, max_qkv);
        errdefer allocator.free(qkv_buf);
        const attn_out = try allocator.alloc(f32, max_q);
        errdefer allocator.free(attn_out);
        const scores_buf = try allocator.alloc(f32, max_win);
        errdefer allocator.free(scores_buf);

        const gate_buf = try allocator.alloc(f32, max_ffn);
        errdefer allocator.free(gate_buf);
        const up_buf = try allocator.alloc(f32, max_ffn);
        errdefer allocator.free(up_buf);
        const turn_logits = try allocator.alloc(f32, hp.n_horizons);
        errdefer allocator.free(turn_logits);

        var session = SavaSession{
            .allocator = allocator,
            .hparams = hp,
            .audio_ctx = audio_ctx,
            .prev_row = prev_row,
            .ssm_states = ssm_states,
            .attn_states = attn_states,
            .pcm_buf = pcm_buf,
            .win_buf = win_buf,
            .fft_buf = fft_buf,
            .power_buf = power_buf,
            .cur_row = cur_row,
            .mixer_in = mixer_in,
            .hidden_buf = hidden_buf,
            .norm_buf = norm_buf,
            .proj_buf = proj_buf,
            .hn_buf = hn_buf,
            .branch_buf = branch_buf,
            .turn_in_buf = turn_in_buf,
            .ssm_u = ssm_u,
            .ssm_c = ssm_c,
            .ssm_y = ssm_y,
            .rope_cos = rope_cos,
            .rope_sin = rope_sin,
            .qkv_buf = qkv_buf,
            .attn_out = attn_out,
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
        self.prev_speech = 0.0;
        @memset(self.audio_ctx, 0.0);
        @memset(self.prev_row, 0.0);
        for (self.ssm_states) |*s| s.reset();
        for (self.attn_states) |*a| a.reset();
    }

    pub fn deinit(self: *SavaSession) void {
        self.allocator.free(self.audio_ctx);
        self.allocator.free(self.prev_row);
        for (self.ssm_states) |*s| s.deinit(self.allocator);
        self.allocator.free(self.ssm_states);
        for (self.attn_states) |*a| a.deinit(self.allocator);
        self.allocator.free(self.attn_states);
        self.allocator.free(self.pcm_buf);
        self.allocator.free(self.win_buf);
        self.allocator.free(self.fft_buf);
        self.allocator.free(self.power_buf);
        self.allocator.free(self.cur_row);
        self.allocator.free(self.mixer_in);
        self.allocator.free(self.hidden_buf);
        self.allocator.free(self.norm_buf);
        self.allocator.free(self.proj_buf);
        self.allocator.free(self.hn_buf);
        self.allocator.free(self.branch_buf);
        self.allocator.free(self.turn_in_buf);
        self.allocator.free(self.ssm_u);
        self.allocator.free(self.ssm_c);
        self.allocator.free(self.ssm_y);
        self.allocator.free(self.rope_cos);
        self.allocator.free(self.rope_sin);
        self.allocator.free(self.qkv_buf);
        self.allocator.free(self.attn_out);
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
    n_ssm_layers: usize,
    attn_cfgs: []AttnHParams,

    // Precomputed DSP & RoPE tables
    hann_window: []f32, // [n_fft]
    mel_fb: []f32, // [n_mels * (n_fft / 2 + 1)]
    rope_freqs: []f32, // [head_dim / 2]

    // 2-frame causal mixer
    mixer_proj: []f32, // [hidden, 2 * feat_dim]
    mixer_norm_out: []f32, // [hidden]

    // Hybrid trunk (Mamba-2 SSM + SWA Attention)
    layers: []TrunkLayer,
    trunk_norm_out: []f32, // [hidden]

    // VAD branch
    vad_norm_in: []f32, // [hidden]
    vad_down: []f32, // [vad_hidden, hidden]
    vad_attn: AttnWeights,
    vad_mlp: MlpWeights,
    vad_norm_out: []f32, // [vad_hidden]
    vad_ro_w: []f32, // [vad_hidden]
    vad_ro_b: f32,
    vad_la_w: []f32, // [vad_hidden]
    vad_la_b: f32,

    // Turn branch
    turn_norm_in: []f32, // [hidden]
    turn_emb_w: []f32, // [vad_embed]
    turn_emb_b: []f32, // [vad_embed]
    turn_down: []f32, // [turn_hidden, hidden + vad_embed]
    turn_attn: AttnWeights,
    turn_mlp: MlpWeights,
    turn_norm_out: []f32, // [turn_hidden]
    turn_ro_w: []f32, // [n_horizons, turn_hidden]
    turn_ro_b: []f32, // [n_horizons]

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
        const n_bins = hp.n_fft / 2 + 1;

        // Precompute periodic Hann window
        const hann_window = try allocator.alloc(f32, hp.n_fft);
        errdefer allocator.free(hann_window);
        const n_fft_f: f64 = @floatFromInt(hp.n_fft);
        for (0..hp.n_fft) |i| {
            const angle = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / n_fft_f;
            hann_window[i] = @floatCast(0.5 * (1.0 - @cos(angle)));
        }

        // Load Mel filterbank from GGUF if present, else compute
        const mel_fb = if (g.getTensor("frontend.mel_filterbank")) |_|
            try loadTensorF32(allocator, g, "frontend.mel_filterbank", hp.n_mels * n_bins)
        else
            try audio.buildMelFilterbank(allocator, @intCast(hp.sample_rate), hp.n_fft, hp.n_mels, 0.0, @as(f32, @floatFromInt(hp.sample_rate)) * 0.5, false);
        errdefer allocator.free(mel_fb);

        const rope_freqs = try loadTensorF32(allocator, g, "rope.freqs", hp.attn.head_dim / 2);
        errdefer allocator.free(rope_freqs);

        const mixer_proj = try loadTensorF32(allocator, g, "mixer.proj.weight", hp.hidden * 2 * feat_dim);
        errdefer allocator.free(mixer_proj);
        const mixer_norm_out = try loadTensorF32(allocator, g, "mixer.norm_out.weight", hp.hidden);
        errdefer allocator.free(mixer_norm_out);

        const layers = try allocator.alloc(TrunkLayer, hp.n_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit(allocator);
            allocator.free(layers);
        }

        var n_ssm_layers: usize = 0;
        var attn_cfgs_list: std.ArrayListUnmanaged(AttnHParams) = .empty;
        errdefer attn_cfgs_list.deinit(allocator);

        var name_buf: [128]u8 = undefined;
        const inner = hp.ssmInner();
        const cdim = hp.ssmConvDim();
        const ssm_heads = hp.ssmHeads();

        for (0..hp.n_layers) |i| {
            const is_ssm = g.getTensor(fmtName(&name_buf, "trunk.{d}.ssm.in.weight", i)) != null;
            if (is_ssm) {
                n_ssm_layers += 1;
                const norm = try loadTensorF32(allocator, g, fmtName(&name_buf, "trunk.{d}.norm_mix.weight", i), hp.hidden);
                errdefer allocator.free(norm);
                const in_proj = try loadTensorF32(allocator, g, fmtName(&name_buf, "trunk.{d}.ssm.in.weight", i), (inner + cdim + ssm_heads) * hp.hidden);
                errdefer allocator.free(in_proj);
                const conv_w = try loadTensorF32(allocator, g, fmtName(&name_buf, "trunk.{d}.ssm.conv1d.weight", i), cdim * hp.ssm_conv_kernel);
                errdefer allocator.free(conv_w);
                const conv_b = try loadTensorF32(allocator, g, fmtName(&name_buf, "trunk.{d}.ssm.conv1d.bias", i), cdim);
                errdefer allocator.free(conv_b);
                const dt_b = try loadTensorF32(allocator, g, fmtName(&name_buf, "trunk.{d}.ssm.dt.bias", i), ssm_heads);
                errdefer allocator.free(dt_b);
                const a = try loadTensorF32(allocator, g, fmtName(&name_buf, "trunk.{d}.ssm.a", i), ssm_heads);
                errdefer allocator.free(a);
                const d = try loadTensorF32(allocator, g, fmtName(&name_buf, "trunk.{d}.ssm.d", i), ssm_heads);
                errdefer allocator.free(d);
                const norm_gated = try loadTensorF32(allocator, g, fmtName(&name_buf, "trunk.{d}.ssm.norm_gated.weight", i), inner);
                errdefer allocator.free(norm_gated);
                const out_proj = try loadTensorF32(allocator, g, fmtName(&name_buf, "trunk.{d}.ssm.out.weight", i), hp.hidden * inner);
                errdefer allocator.free(out_proj);

                var mlp = try loadMlp(allocator, g, fmtName(&name_buf, "trunk.{d}", i), hp.hidden, hp.ffn);
                errdefer mlp.deinit(allocator);

                layers[i] = .{
                    .mix = .{ .ssm = .{
                        .norm = norm,
                        .in_proj = in_proj,
                        .conv_w = conv_w,
                        .conv_b = conv_b,
                        .dt_b = dt_b,
                        .a = a,
                        .d = d,
                        .norm_gated = norm_gated,
                        .out_proj = out_proj,
                    } },
                    .mlp = mlp,
                };
            } else {
                try attn_cfgs_list.append(allocator, hp.attn);
                var attn_w = try loadAttn(allocator, g, fmtName(&name_buf, "trunk.{d}", i), hp.hidden, hp.attn);
                errdefer attn_w.deinit(allocator);
                var mlp = try loadMlp(allocator, g, fmtName(&name_buf, "trunk.{d}", i), hp.hidden, hp.ffn);
                errdefer mlp.deinit(allocator);
                layers[i] = .{
                    .mix = .{ .attn = attn_w },
                    .mlp = mlp,
                };
            }
            loaded_layers += 1;
        }

        try attn_cfgs_list.append(allocator, hp.vad_attn);
        try attn_cfgs_list.append(allocator, hp.turn_attn);
        const attn_cfgs = try attn_cfgs_list.toOwnedSlice(allocator);
        errdefer allocator.free(attn_cfgs);

        const trunk_norm_out = try loadTensorF32(allocator, g, "trunk.norm_out.weight", hp.hidden);
        errdefer allocator.free(trunk_norm_out);

        // VAD branch
        const vad_norm_in = try loadTensorF32(allocator, g, "head.vad.norm_in.weight", hp.hidden);
        errdefer allocator.free(vad_norm_in);
        const vad_down = try loadTensorF32(allocator, g, "head.vad.down.weight", hp.vad_hidden * hp.hidden);
        errdefer allocator.free(vad_down);
        var vad_attn = try loadAttn(allocator, g, "head.vad.blk", hp.vad_hidden, hp.vad_attn);
        errdefer vad_attn.deinit(allocator);
        var vad_mlp = try loadMlp(allocator, g, "head.vad.blk", hp.vad_hidden, hp.vad_ffn);
        errdefer vad_mlp.deinit(allocator);
        const vad_norm_out = try loadTensorF32(allocator, g, "head.vad.norm_out.weight", hp.vad_hidden);
        errdefer allocator.free(vad_norm_out);
        const vad_ro_w = try loadTensorF32(allocator, g, "head.vad.readout.weight", hp.vad_hidden);
        errdefer allocator.free(vad_ro_w);
        const vad_ro_b_slice = try loadTensorF32(allocator, g, "head.vad.readout.bias", 1);
        const vad_ro_b = vad_ro_b_slice[0];
        allocator.free(vad_ro_b_slice);
        const vad_la_w = try loadTensorF32(allocator, g, "head.vad.readout_la.weight", hp.vad_hidden);
        errdefer allocator.free(vad_la_w);
        const vad_la_b_slice = try loadTensorF32(allocator, g, "head.vad.readout_la.bias", 1);
        const vad_la_b = vad_la_b_slice[0];
        allocator.free(vad_la_b_slice);

        // Turn branch
        const turn_norm_in = try loadTensorF32(allocator, g, "head.turn.norm_in.weight", hp.hidden);
        errdefer allocator.free(turn_norm_in);
        const turn_emb_w = try loadTensorF32(allocator, g, "head.turn.speech_embed.weight", hp.vad_embed);
        errdefer allocator.free(turn_emb_w);
        const turn_emb_b = try loadTensorF32(allocator, g, "head.turn.speech_embed.bias", hp.vad_embed);
        errdefer allocator.free(turn_emb_b);
        const turn_down = try loadTensorF32(allocator, g, "head.turn.down.weight", hp.turn_hidden * (hp.hidden + hp.vad_embed));
        errdefer allocator.free(turn_down);
        var turn_attn = try loadAttn(allocator, g, "head.turn.blk", hp.turn_hidden, hp.turn_attn);
        errdefer turn_attn.deinit(allocator);
        var turn_mlp = try loadMlp(allocator, g, "head.turn.blk", hp.turn_hidden, hp.turn_ffn);
        errdefer turn_mlp.deinit(allocator);
        const turn_norm_out = try loadTensorF32(allocator, g, "head.turn.norm_out.weight", hp.turn_hidden);
        errdefer allocator.free(turn_norm_out);
        const turn_ro_w = try loadTensorF32(allocator, g, "head.turn.readout.weight", hp.n_horizons * hp.turn_hidden);
        errdefer allocator.free(turn_ro_w);
        const turn_ro_b = try loadTensorF32(allocator, g, "head.turn.readout.bias", hp.n_horizons);
        errdefer allocator.free(turn_ro_b);

        return .{
            .allocator = allocator,
            .hparams = hp,
            .n_threads = @max(1, n_threads),
            .n_ssm_layers = n_ssm_layers,
            .attn_cfgs = attn_cfgs,
            .hann_window = hann_window,
            .mel_fb = mel_fb,
            .rope_freqs = rope_freqs,
            .mixer_proj = mixer_proj,
            .mixer_norm_out = mixer_norm_out,
            .layers = layers,
            .trunk_norm_out = trunk_norm_out,
            .vad_norm_in = vad_norm_in,
            .vad_down = vad_down,
            .vad_attn = vad_attn,
            .vad_mlp = vad_mlp,
            .vad_norm_out = vad_norm_out,
            .vad_ro_w = vad_ro_w,
            .vad_ro_b = vad_ro_b,
            .vad_la_w = vad_la_w,
            .vad_la_b = vad_la_b,
            .turn_norm_in = turn_norm_in,
            .turn_emb_w = turn_emb_w,
            .turn_emb_b = turn_emb_b,
            .turn_down = turn_down,
            .turn_attn = turn_attn,
            .turn_mlp = turn_mlp,
            .turn_norm_out = turn_norm_out,
            .turn_ro_w = turn_ro_w,
            .turn_ro_b = turn_ro_b,
        };
    }

    pub fn deinit(self: *SavaModel) void {
        self.allocator.free(self.attn_cfgs);
        self.allocator.free(self.hann_window);
        self.allocator.free(self.mel_fb);
        self.allocator.free(self.rope_freqs);
        self.allocator.free(self.mixer_proj);
        self.allocator.free(self.mixer_norm_out);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.trunk_norm_out);

        self.allocator.free(self.vad_norm_in);
        self.allocator.free(self.vad_down);
        self.vad_attn.deinit(self.allocator);
        self.vad_mlp.deinit(self.allocator);
        self.allocator.free(self.vad_norm_out);
        self.allocator.free(self.vad_ro_w);
        self.allocator.free(self.vad_la_w);

        self.allocator.free(self.turn_norm_in);
        self.allocator.free(self.turn_emb_w);
        self.allocator.free(self.turn_emb_b);
        self.allocator.free(self.turn_down);
        self.turn_attn.deinit(self.allocator);
        self.turn_mlp.deinit(self.allocator);
        self.allocator.free(self.turn_norm_out);
        self.allocator.free(self.turn_ro_w);
        self.allocator.free(self.turn_ro_b);
    }

    pub fn initSession(self: *const SavaModel, allocator: Allocator) Allocator.Error!SavaSession {
        return SavaSession.init(allocator, self.hparams, self.n_ssm_layers, self.attn_cfgs);
    }

    /// Process a single streaming 640-sample (40 ms) PCM frame at 16 kHz.
    pub fn step(self: *const SavaModel, session: *SavaSession, pcm_640: []const f32) !StepOutput {
        const hp = self.hparams;
        if (pcm_640.len != hp.frame_samples) return error.InvalidFrameLength;

        const ctx_len = hp.context_samples;
        const n_subframes = hp.nSubframes();
        const n_bins = hp.n_fft / 2 + 1;
        const feat_dim = hp.featDim();

        // 1. Causal audio framing: [audio_ctx (240) | pcm_640 (640)] -> 880 samples
        @memcpy(session.pcm_buf[0..ctx_len], session.audio_ctx);
        @memcpy(session.pcm_buf[ctx_len .. ctx_len + hp.frame_samples], pcm_640);
        @memcpy(session.audio_ctx, session.pcm_buf[hp.frame_samples .. hp.frame_samples + ctx_len]);

        // 2. Causal Log-Mel (4 Hann windows of 400, hop 160) + single frame ln(rms) energy
        for (0..n_subframes) |f| {
            const start = f * hp.hop;
            const frame = session.pcm_buf[start .. start + hp.n_fft];
            for (0..hp.n_fft) |i| {
                session.win_buf[i] = frame[i] * self.hann_window[i];
            }
            try audio.rfft(session.win_buf, session.fft_buf);
            for (0..n_bins) |k| {
                const c = session.fft_buf[k];
                session.power_buf[k] = c.re * c.re + c.im * c.im;
            }
            const out_base = f * hp.n_mels;
            for (0..hp.n_mels) |m| {
                const fb_row = self.mel_fb[m * n_bins .. (m + 1) * n_bins];
                const mel_e = @max(dotF32(fb_row, session.power_buf), hp.mel_floor);
                session.cur_row[out_base + m] = (@log10(mel_e) + 4.0) * 0.25;
            }
        }
        var sum_sq: f64 = 0.0;
        for (pcm_640) |s| {
            const sd: f64 = s;
            sum_sq += sd * sd;
        }
        const rms_val: f32 = @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(hp.frame_samples))));
        session.cur_row[n_subframes * hp.n_mels] = @log(@max(rms_val, hp.log_energy_floor));

        // 3. 2-frame causal mixer: RMSNorm(W * [prev_row | cur_row])
        @memcpy(session.mixer_in[0..feat_dim], session.prev_row);
        @memcpy(session.mixer_in[feat_dim .. 2 * feat_dim], session.cur_row);
        @memcpy(session.prev_row, session.cur_row);

        const x = session.hidden_buf[0..hp.hidden];
        matVecF32(self.mixer_proj, session.mixer_in, session.proj_buf[0..hp.hidden], hp.hidden, 2 * feat_dim);
        kernels.rmsNorm(session.proj_buf[0..hp.hidden], x, self.mixer_norm_out.ptr, hp.rms_eps);

        // Precompute RoPE cos/sin for current step position
        const pos = session.step_count;
        const pos_f: f64 = @floatFromInt(pos);
        for (self.rope_freqs, 0..) |freq, i| {
            const ang = pos_f * @as(f64, freq);
            session.rope_cos[i] = @floatCast(@cos(ang));
            session.rope_sin[i] = @floatCast(@sin(ang));
        }

        // 4. Hybrid Trunk: Mamba-2 SSM + SWA Attention + SwiGLU MLP
        var ssm_idx: usize = 0;
        var attn_idx: usize = 0;
        for (self.layers) |*layer| {
            switch (layer.mix) {
                .ssm => |*w| {
                    runSsmSublayer(x, w, &session.ssm_states[ssm_idx], session, hp);
                    ssm_idx += 1;
                },
                .attn => |*w| {
                    runAttnSublayer(x, w, &session.attn_states[attn_idx], session, hp.attn, hp.rms_eps);
                    attn_idx += 1;
                },
            }
            runMlpSublayer(x, &layer.mlp, session, hp.hidden, hp.ffn, hp.rms_eps);
        }

        // 5. Final Trunk RMSNorm -> hn
        kernels.rmsNorm(x, session.hn_buf, self.trunk_norm_out.ptr, hp.rms_eps);

        // 6. VAD branch
        const v = session.branch_buf[0..hp.vad_hidden];
        kernels.rmsNorm(session.hn_buf, session.norm_buf[0..hp.hidden], self.vad_norm_in.ptr, hp.rms_eps);
        matVecF32(self.vad_down, session.norm_buf[0..hp.hidden], v, hp.vad_hidden, hp.hidden);
        runAttnSublayer(v, &self.vad_attn, &session.attn_states[attn_idx], session, hp.vad_attn, hp.rms_eps);
        attn_idx += 1;
        runMlpSublayer(v, &self.vad_mlp, session, hp.vad_hidden, hp.vad_ffn, hp.rms_eps);
        kernels.rmsNorm(v, session.norm_buf[0..hp.vad_hidden], self.vad_norm_out.ptr, hp.rms_eps);

        const logit = dotF32(self.vad_ro_w, session.norm_buf[0..hp.vad_hidden]) + self.vad_ro_b;
        const logit_la = dotF32(self.vad_la_w, session.norm_buf[0..hp.vad_hidden]) + self.vad_la_b;
        const speech_prob = sigmoidScalar(logit);
        const lookahead_prob = sigmoidScalar(logit_la);

        // 7. Turn branch (uses previous step's speech_prob)
        const speech_in = session.prev_speech;
        session.prev_speech = speech_prob;

        kernels.rmsNorm(session.hn_buf, session.turn_in_buf[0..hp.hidden], self.turn_norm_in.ptr, hp.rms_eps);
        for (0..hp.vad_embed) |i| {
            session.turn_in_buf[hp.hidden + i] = self.turn_emb_w[i] * speech_in + self.turn_emb_b[i];
        }
        const tt = session.branch_buf[0..hp.turn_hidden];
        matVecF32(self.turn_down, session.turn_in_buf, tt, hp.turn_hidden, hp.hidden + hp.vad_embed);
        runAttnSublayer(tt, &self.turn_attn, &session.attn_states[attn_idx], session, hp.turn_attn, hp.rms_eps);
        runMlpSublayer(tt, &self.turn_mlp, session, hp.turn_hidden, hp.turn_ffn, hp.rms_eps);
        kernels.rmsNorm(tt, session.norm_buf[0..hp.turn_hidden], self.turn_norm_out.ptr, hp.rms_eps);

        matVecF32(self.turn_ro_w, session.norm_buf[0..hp.turn_hidden], session.turn_logits, hp.n_horizons, hp.turn_hidden);
        kernels.addBiasInPlace(session.turn_logits, self.turn_ro_b);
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
// Sublayer Implementations (Mamba-2 SSM, SWA+RoPE+XSA Attention, SwiGLU MLP)
// ---------------------------------------------------------------------------

fn runSsmSublayer(x: []f32, w: *const SsmWeights, state: *SsmState, session: *SavaSession, hp: SavaHParams) void {
    const inner = hp.ssmInner();
    const cdim = hp.ssmConvDim();
    const heads = hp.ssmHeads();
    const hd = hp.ssm_head_dim;
    const N = hp.ssm_state;
    const G = hp.ssm_groups;
    const K = hp.ssm_conv_kernel;
    const K_m1 = K - 1;

    const norm_x = session.norm_buf[0..hp.hidden];
    kernels.rmsNorm(x, norm_x, w.norm.ptr, hp.rms_eps);
    matVecF32(w.in_proj, norm_x, session.ssm_u, inner + cdim + heads, hp.hidden);

    const z = session.ssm_u[0..inner];
    const xbc = session.ssm_u[inner .. inner + cdim];
    const dt_raw = session.ssm_u[inner + cdim .. inner + cdim + heads];

    // Causal depthwise Conv1D over [conv_state (K-1) | xbc] + bias + SiLU
    for (0..cdim) |c| {
        const st = state.conv[c * K_m1 .. (c + 1) * K_m1];
        const cw = w.conv_w[c * K .. (c + 1) * K];
        var acc: f32 = w.conv_b[c];
        for (0..K_m1) |k| {
            acc += st[k] * cw[k];
        }
        acc += xbc[c] * cw[K_m1];

        // Shift conv state left and append xbc[c]
        for (0..K_m1 - 1) |k| {
            st[k] = st[k + 1];
        }
        st[K_m1 - 1] = xbc[c];

        session.ssm_c[c] = siluScalar(acc);
    }

    const xs = session.ssm_c[0..inner];
    const B = session.ssm_c[inner .. inner + G * N];
    const C = session.ssm_c[inner + G * N .. inner + 2 * G * N];
    const heads_per_group = heads / G;

    // Mamba-2 SSM single-step scan (SIMD vectorized over state_size N)
    const V4 = @Vector(4, f32);
    for (0..heads) |h| {
        const dt = softplusScalar(dt_raw[h] + w.dt_b[h]);
        const dA: f32 = @exp(dt * w.a[h]);
        const dA_v: V4 = @splat(dA);
        const g_idx = h / heads_per_group;
        const B_g = B[g_idx * N .. (g_idx + 1) * N];
        const C_g = C[g_idx * N .. (g_idx + 1) * N];
        const d_h = w.d[h];

        for (0..hd) |p| {
            const x_val = xs[h * hd + p];
            const dtx: f32 = dt * x_val;
            const dtx_v: V4 = @splat(dtx);
            const s_row = state.ssm[(h * hd + p) * N .. (h * hd + p + 1) * N];

            var y_acc: V4 = @splat(0.0);
            var n: usize = 0;
            while (n + 4 <= N) : (n += 4) {
                const sv: V4 = s_row[n..][0..4].*;
                const bv: V4 = B_g[n..][0..4].*;
                const cv: V4 = C_g[n..][0..4].*;
                const next_s = @mulAdd(V4, sv, dA_v, dtx_v * bv);
                s_row[n..][0..4].* = next_s;
                y_acc = @mulAdd(V4, next_s, cv, y_acc);
            }
            var y_val: f32 = @reduce(.Add, y_acc);
            while (n < N) : (n += 1) {
                const next_s = s_row[n] * dA + dtx * B_g[n];
                s_row[n] = next_s;
                y_val += next_s * C_g[n];
            }
            session.ssm_y[h * hd + p] = y_val + x_val * d_h;
        }
    }

    // Gated RMSNorm: yg = RMSNorm_grouped(y * SiLU(z)) * norm_gated
    for (0..inner) |i| {
        session.ssm_y[i] *= siluScalar(z[i]);
    }
    const group_size = inner / G;
    for (0..G) |g_idx| {
        const slice = session.ssm_y[g_idx * group_size .. (g_idx + 1) * group_size];
        const w_slice = w.norm_gated[g_idx * group_size .. (g_idx + 1) * group_size];
        kernels.rmsNorm(slice, slice, w_slice.ptr, hp.rms_eps);
    }

    // Output projection + residual
    matVecF32(w.out_proj, session.ssm_y, session.proj_buf[0..hp.hidden], hp.hidden, inner);
    addInPlaceF32(x, session.proj_buf[0..hp.hidden]);
}

fn runAttnSublayer(
    x: []f32,
    w: *const AttnWeights,
    state: *AttnState,
    session: *SavaSession,
    a: AttnHParams,
    rms_eps: f32,
) void {
    const dim = x.len;
    const hd = a.head_dim;
    const H = a.n_heads;
    const KV = a.n_kv_heads;
    const q_dim = H * hd;
    const kv_dim = KV * hd;
    const qkv_dim = q_dim + 2 * kv_dim;
    const heads_per_kv = H / KV;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const norm_x = session.norm_buf[0..dim];
    kernels.rmsNorm(x, norm_x, w.norm.ptr, rms_eps);
    matVecF32(w.qkv, norm_x, session.qkv_buf[0..qkv_dim], qkv_dim, dim);

    const q = session.qkv_buf[0..q_dim];
    const k = session.qkv_buf[q_dim .. q_dim + kv_dim];
    const v = session.qkv_buf[q_dim + kv_dim .. qkv_dim];

    // Per-head QK-Norm + rotate-half RoPE
    const cs = session.rope_cos[0 .. hd / 2];
    const sn = session.rope_sin[0 .. hd / 2];
    for (0..H) |h| {
        const qh = q[h * hd .. (h + 1) * hd];
        kernels.rmsNorm(qh, qh, w.q_norm.ptr, rms_eps);
        applyRopeHalf(qh, cs, sn);
    }
    for (0..KV) |kv_h| {
        const kh = k[kv_h * hd .. (kv_h + 1) * hd];
        kernels.rmsNorm(kh, kh, w.k_norm.ptr, rms_eps);
        applyRopeHalf(kh, cs, sn);
    }

    // Write K, V to ring buffer
    const write_slot = session.step_count % a.window;
    const win_len = @min(session.step_count + 1, a.window);
    const slot_base = write_slot * kv_dim;
    @memcpy(state.k_ring[slot_base .. slot_base + kv_dim], k);
    @memcpy(state.v_ring[slot_base .. slot_base + kv_dim], v);

    // Sliding-window GQA attention
    const out = session.attn_out[0..q_dim];
    for (0..H) |h| {
        const kv_h = h / heads_per_kv;
        const q_head = q[h * hd .. (h + 1) * hd];

        var max_score: f32 = -std.math.inf(f32);
        for (0..win_len) |t| {
            const k_off = t * kv_dim + kv_h * hd;
            const k_head = state.k_ring[k_off .. k_off + hd];
            const s = dotF32(q_head, k_head) * attn_scale;
            session.scores_buf[t] = s;
            if (s > max_score) max_score = s;
        }

        softmaxFastExp4(session.scores_buf[0..win_len], max_score);

        const out_head = out[h * hd .. (h + 1) * hd];
        @memset(out_head, 0.0);
        for (0..win_len) |t| {
            const p = session.scores_buf[t];
            const v_off = t * kv_dim + kv_h * hd;
            const v_head = state.v_ring[v_off .. v_off + hd];
            axpyF32(out_head, v_head, p);
        }

        // Exclusive Self-Attention (XSA): remove alpha * proj_{v}(O)
        if (a.xsa) {
            const v_cur = v[kv_h * hd .. (kv_h + 1) * hd];
            const dot_ov = dotF32(out_head, v_cur);
            const nrm_v = @max(dotF32(v_cur, v_cur), 1e-12);
            const coef = (dot_ov / nrm_v) * a.xsa_alpha;
            axpyF32(out_head, v_cur, -coef);
        }
    }

    // Output projection + residual
    matVecF32(w.out_proj, out, session.proj_buf[0..dim], dim, q_dim);
    addInPlaceF32(x, session.proj_buf[0..dim]);
}

fn runMlpSublayer(
    x: []f32,
    w: *const MlpWeights,
    session: *SavaSession,
    dim: usize,
    ffn: usize,
    rms_eps: f32,
) void {
    const norm_x = session.norm_buf[0..dim];
    const gate = session.gate_buf[0..ffn];
    const up = session.up_buf[0..ffn];
    const proj = session.proj_buf[0..dim];

    kernels.rmsNorm(x, norm_x, w.norm.ptr, rms_eps);
    matVecF32(w.gate, norm_x, gate, ffn, dim);
    matVecF32(w.up, norm_x, up, ffn, dim);
    kernels.siluInPlace(gate);
    mulInPlaceF32(gate, up);
    matVecF32(w.down, gate, proj, dim, ffn);
    addInPlaceF32(x, proj);
}

// ---------------------------------------------------------------------------
// SIMD-friendly F32 Math Helpers
// ---------------------------------------------------------------------------

inline fn applyRopeHalf(head: []f32, cs: []const f32, sn: []const f32) void {
    const half = head.len / 2;
    for (0..half) |i| {
        const x1 = head[i];
        const x2 = head[i + half];
        const c = cs[i];
        const s = sn[i];
        head[i] = x1 * c - x2 * s;
        head[i + half] = x2 * c + x1 * s;
    }
}

inline fn sigmoidScalar(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn siluScalar(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn softplusScalar(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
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
// GGUF Tensor & Metadata Loading Helpers
// ---------------------------------------------------------------------------

fn getMetaBool(g: *const gguf.GenericGguf, key: []const u8, default: bool) bool {
    if (g.metadata.get(key)) |v| {
        return switch (v) {
            .bool => |b| b,
            else => default,
        };
    }
    return default;
}

fn fmtName(buf: []u8, comptime fmt: []const u8, idx: usize) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
}

fn fmtSub(buf: []u8, prefix: []const u8, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ prefix, suffix }) catch unreachable;
}

fn loadTensorF32(allocator: Allocator, g: *const gguf.GenericGguf, name: []const u8, expected_elems: usize) ![]f32 {
    const tv = g.getTensor(name) orelse return error.MissingTensor;
    const ne = try tv.numElements();
    if (ne != expected_elems) return error.InvalidTensorShape;
    if (tv.dtype == .q8_0) {
        if (ne % 32 != 0) return error.InvalidTensorShape;
        const n_blocks = ne / 32;
        const nbytes = try std.math.mul(usize, n_blocks, @sizeOf(gguf.BlockQ8_0));
        if (tv.data.len < nbytes) return error.TruncatedTensorData;
        const out = try allocator.alloc(f32, ne);
        const blocks: [*]align(1) const gguf.BlockQ8_0 = @ptrCast(tv.data.ptr);
        for (0..n_blocks) |b| {
            const blk = blocks[b];
            const scale: f32 = @floatCast(blk.d);
            const dst = out[b * 32 .. (b + 1) * 32];
            for (0..32) |j| {
                dst[j] = scale * @as(f32, @floatFromInt(blk.qs[j]));
            }
        }
        return out;
    }
    return tv.copyToF32(allocator);
}

fn loadMlp(allocator: Allocator, g: *const gguf.GenericGguf, prefix: []const u8, dim: usize, ffn: usize) !MlpWeights {
    var buf: [128]u8 = undefined;
    const norm = try loadTensorF32(allocator, g, fmtSub(&buf, prefix, "norm_mlp.weight"), dim);
    errdefer allocator.free(norm);
    const gate = try loadTensorF32(allocator, g, fmtSub(&buf, prefix, "mlp.gate.weight"), ffn * dim);
    errdefer allocator.free(gate);
    const up = try loadTensorF32(allocator, g, fmtSub(&buf, prefix, "mlp.up.weight"), ffn * dim);
    errdefer allocator.free(up);
    const down = try loadTensorF32(allocator, g, fmtSub(&buf, prefix, "mlp.down.weight"), dim * ffn);
    errdefer allocator.free(down);
    return .{ .norm = norm, .gate = gate, .up = up, .down = down };
}

fn loadAttn(allocator: Allocator, g: *const gguf.GenericGguf, prefix: []const u8, dim: usize, a: AttnHParams) !AttnWeights {
    var buf: [128]u8 = undefined;
    const q_dim = a.n_heads * a.head_dim;
    const kv_dim = a.n_kv_heads * a.head_dim;
    const qkv_dim = q_dim + 2 * kv_dim;

    const norm = try loadTensorF32(allocator, g, fmtSub(&buf, prefix, "norm_attn.weight"), dim);
    errdefer allocator.free(norm);
    const qkv = try loadTensorF32(allocator, g, fmtSub(&buf, prefix, "attn.qkv.weight"), qkv_dim * dim);
    errdefer allocator.free(qkv);
    const q_norm = try loadTensorF32(allocator, g, fmtSub(&buf, prefix, "attn.q_norm.weight"), a.head_dim);
    errdefer allocator.free(q_norm);
    const k_norm = try loadTensorF32(allocator, g, fmtSub(&buf, prefix, "attn.k_norm.weight"), a.head_dim);
    errdefer allocator.free(k_norm);
    const out_proj = try loadTensorF32(allocator, g, fmtSub(&buf, prefix, "attn.out.weight"), dim * q_dim);
    errdefer allocator.free(out_proj);

    return .{ .norm = norm, .qkv = qkv, .q_norm = q_norm, .k_norm = k_norm, .out_proj = out_proj };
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

    fn addBool(self: *TestGgufBuilder, key: []const u8, val: bool) !void {
        try appendStr(&self.kv_buf, self.allocator, key);
        try appendInt(&self.kv_buf, self.allocator, u32, 7); // GGUF_TYPE_BOOL
        try appendInt(&self.kv_buf, self.allocator, u8, if (val) 1 else 0);
        self.kv_count += 1;
    }

    fn addTensorF32(self: *TestGgufBuilder, name: []const u8, dims: []const u64, seed: u32, fill_val: ?f32) !void {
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
            const val: f32 = if (fill_val) |fv| fv else blk: {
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
        try appendInt(&out, self.allocator, u32, 3);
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

test "SavaModel synthetic canonical GGUF v3 Mamba-2 + SWA streaming end-to-end" {
    const allocator = std.testing.allocator;
    var b = TestGgufBuilder{ .allocator = allocator };
    defer b.deinit();

    const frame_samples: u32 = 640;
    const n_fft: u32 = 400;
    const hop: u32 = 160;
    const n_mels: u32 = 8;
    const hidden: u32 = 16;
    const ffn: u32 = 32;
    const head_ffn: u32 = 24;
    const ssm_expand: u32 = 2;
    const ssm_head_dim: u32 = 8;
    const ssm_state: u32 = 8;
    const ssm_groups: u32 = 1;
    const ssm_conv_kernel: u32 = 4;
    const n_heads: u32 = 4;
    const n_kv_heads: u32 = 2;
    const head_dim: u32 = 4;
    const window: u32 = 4;
    const vad_embed: u32 = 8;
    const n_horizons: u32 = 4;
    const threshold: f32 = 0.5;

    try b.addString("general.architecture", "sava");
    try b.addU32("stt.frontend.sample_rate", 16000);
    try b.addU32("stt.frontend.n_fft", n_fft);
    try b.addU32("stt.frontend.hop_length", hop);
    try b.addU32("stt.frontend.num_mels", n_mels);
    try b.addU32("stt.sava.frame_samples", frame_samples);
    try b.addU32("stt.sava.context_samples", n_fft - hop);
    try b.addU32("stt.sava.hidden_size", hidden);
    try b.addU32("stt.sava.ffn_size", ffn);
    try b.addF32("stt.sava.rms_eps", 1e-6);
    try b.addU32("stt.sava.mamba.expand", ssm_expand);
    try b.addU32("stt.sava.mamba.head_dim", ssm_head_dim);
    try b.addU32("stt.sava.mamba.state_size", ssm_state);
    try b.addU32("stt.sava.mamba.num_groups", ssm_groups);
    try b.addU32("stt.sava.mamba.conv_kernel", ssm_conv_kernel);
    try b.addU32("stt.sava.attention.num_heads", n_heads);
    try b.addU32("stt.sava.attention.num_kv_heads", n_kv_heads);
    try b.addU32("stt.sava.attention.head_dim", head_dim);
    try b.addU32("stt.sava.attention.sliding_window", window);
    try b.addBool("stt.sava.attention.xsa", true);
    try b.addF32("stt.sava.attention.xsa_alpha", 1.0);
    try b.addU32("stt.sava.vad_branch.hidden_size", hidden);
    try b.addU32("stt.sava.vad_branch.ffn_size", head_ffn);
    try b.addU32("stt.sava.turn_branch.hidden_size", hidden);
    try b.addU32("stt.sava.turn_branch.ffn_size", head_ffn);
    try b.addU32("stt.sava.vad_embed_size", vad_embed);
    try b.addF32("stt.sava.threshold", threshold);

    const n_bins: u64 = n_fft / 2 + 1;
    const feat_dim: u64 = (frame_samples / hop) * n_mels + 1;
    const inner: u64 = hidden * ssm_expand;
    const ssm_heads: u64 = inner / ssm_head_dim;
    const cdim: u64 = inner + 2 * ssm_groups * ssm_state;
    const q_dim: u64 = n_heads * head_dim;
    const qkv_dim: u64 = (n_heads + 2 * n_kv_heads) * head_dim;

    try b.addTensorF32("frontend.mel_filterbank", &.{ n_bins, n_mels }, 1, 0.01);
    try b.addTensorF32("rope.freqs", &.{head_dim / 2}, 2, 0.1);
    try b.addTensorF32("mixer.proj.weight", &.{ 2 * feat_dim, hidden }, 3, null);
    try b.addTensorF32("mixer.norm_out.weight", &.{hidden}, 4, 1.0);

    // trunk.0: Mamba-2 SSM
    try b.addTensorF32("trunk.0.norm_mix.weight", &.{hidden}, 10, 1.0);
    try b.addTensorF32("trunk.0.ssm.in.weight", &.{ hidden, inner + cdim + ssm_heads }, 11, null);
    try b.addTensorF32("trunk.0.ssm.conv1d.weight", &.{ ssm_conv_kernel, cdim }, 12, null);
    try b.addTensorF32("trunk.0.ssm.conv1d.bias", &.{cdim}, 13, 0.0);
    try b.addTensorF32("trunk.0.ssm.dt.bias", &.{ssm_heads}, 14, -1.0);
    try b.addTensorF32("trunk.0.ssm.a", &.{ 1, ssm_heads }, 15, -1.0);
    try b.addTensorF32("trunk.0.ssm.d", &.{ssm_heads}, 16, 1.0);
    try b.addTensorF32("trunk.0.ssm.norm_gated.weight", &.{inner}, 17, 1.0);
    try b.addTensorF32("trunk.0.ssm.out.weight", &.{ inner, hidden }, 18, null);
    try b.addTensorF32("trunk.0.norm_mlp.weight", &.{hidden}, 19, 1.0);
    try b.addTensorF32("trunk.0.mlp.gate.weight", &.{ hidden, ffn }, 20, null);
    try b.addTensorF32("trunk.0.mlp.up.weight", &.{ hidden, ffn }, 21, null);
    try b.addTensorF32("trunk.0.mlp.down.weight", &.{ ffn, hidden }, 22, null);

    // trunk.1: SWA Attention
    try b.addTensorF32("trunk.1.norm_attn.weight", &.{hidden}, 30, 1.0);
    try b.addTensorF32("trunk.1.attn.qkv.weight", &.{ hidden, qkv_dim }, 31, null);
    try b.addTensorF32("trunk.1.attn.q_norm.weight", &.{head_dim}, 32, 1.0);
    try b.addTensorF32("trunk.1.attn.k_norm.weight", &.{head_dim}, 33, 1.0);
    try b.addTensorF32("trunk.1.attn.out.weight", &.{ q_dim, hidden }, 34, null);
    try b.addTensorF32("trunk.1.norm_mlp.weight", &.{hidden}, 35, 1.0);
    try b.addTensorF32("trunk.1.mlp.gate.weight", &.{ hidden, ffn }, 36, null);
    try b.addTensorF32("trunk.1.mlp.up.weight", &.{ hidden, ffn }, 37, null);
    try b.addTensorF32("trunk.1.mlp.down.weight", &.{ ffn, hidden }, 38, null);

    try b.addTensorF32("trunk.norm_out.weight", &.{hidden}, 40, 1.0);

    // VAD head
    try b.addTensorF32("head.vad.norm_in.weight", &.{hidden}, 50, 1.0);
    try b.addTensorF32("head.vad.down.weight", &.{ hidden, hidden }, 51, null);
    try b.addTensorF32("head.vad.blk.norm_attn.weight", &.{hidden}, 52, 1.0);
    try b.addTensorF32("head.vad.blk.attn.qkv.weight", &.{ hidden, qkv_dim }, 53, null);
    try b.addTensorF32("head.vad.blk.attn.q_norm.weight", &.{head_dim}, 54, 1.0);
    try b.addTensorF32("head.vad.blk.attn.k_norm.weight", &.{head_dim}, 55, 1.0);
    try b.addTensorF32("head.vad.blk.attn.out.weight", &.{ q_dim, hidden }, 56, null);
    try b.addTensorF32("head.vad.blk.norm_mlp.weight", &.{hidden}, 57, 1.0);
    try b.addTensorF32("head.vad.blk.mlp.gate.weight", &.{ hidden, head_ffn }, 58, null);
    try b.addTensorF32("head.vad.blk.mlp.up.weight", &.{ hidden, head_ffn }, 59, null);
    try b.addTensorF32("head.vad.blk.mlp.down.weight", &.{ head_ffn, hidden }, 60, null);
    try b.addTensorF32("head.vad.norm_out.weight", &.{hidden}, 61, 1.0);
    try b.addTensorF32("head.vad.readout.weight", &.{hidden}, 62, null);
    try b.addTensorF32("head.vad.readout.bias", &.{1}, 63, 0.0);
    try b.addTensorF32("head.vad.readout_la.weight", &.{hidden}, 64, null);
    try b.addTensorF32("head.vad.readout_la.bias", &.{1}, 65, 0.0);

    // Turn head
    try b.addTensorF32("head.turn.norm_in.weight", &.{hidden}, 70, 1.0);
    try b.addTensorF32("head.turn.speech_embed.weight", &.{vad_embed}, 71, null);
    try b.addTensorF32("head.turn.speech_embed.bias", &.{vad_embed}, 72, 0.0);
    try b.addTensorF32("head.turn.down.weight", &.{ hidden + vad_embed, hidden }, 73, null);
    try b.addTensorF32("head.turn.blk.norm_attn.weight", &.{hidden}, 74, 1.0);
    try b.addTensorF32("head.turn.blk.attn.qkv.weight", &.{ hidden, qkv_dim }, 75, null);
    try b.addTensorF32("head.turn.blk.attn.q_norm.weight", &.{head_dim}, 76, 1.0);
    try b.addTensorF32("head.turn.blk.attn.k_norm.weight", &.{head_dim}, 77, 1.0);
    try b.addTensorF32("head.turn.blk.attn.out.weight", &.{ q_dim, hidden }, 78, null);
    try b.addTensorF32("head.turn.blk.norm_mlp.weight", &.{hidden}, 79, 1.0);
    try b.addTensorF32("head.turn.blk.mlp.gate.weight", &.{ hidden, head_ffn }, 80, null);
    try b.addTensorF32("head.turn.blk.mlp.up.weight", &.{ hidden, head_ffn }, 81, null);
    try b.addTensorF32("head.turn.blk.mlp.down.weight", &.{ head_ffn, hidden }, 82, null);
    try b.addTensorF32("head.turn.norm_out.weight", &.{hidden}, 83, 1.0);
    try b.addTensorF32("head.turn.readout.weight", &.{ hidden, n_horizons }, 84, null);
    try b.addTensorF32("head.turn.readout.bias", &.{n_horizons}, 85, 0.0);

    const bytes = try b.finish();
    defer allocator.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(allocator, bytes);
    defer g.deinit();

    var model = try SavaModel.initFromGenericGguf(allocator, std.testing.io, &g, 1);
    defer model.deinit();

    // Streaming multi-step test (6 steps > window=4 to exercise ring-buffer wrap-around + SSM state)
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
