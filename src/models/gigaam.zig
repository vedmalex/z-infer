//! Pure-Zig GigaAM v3/v4 E2E-RNN-T / CTC inference model (GGUF v3).
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const audio = @import("../core/audio.zig");
const kernels = @import("../core/kernels.zig");
const conformer = @import("../core/conformer.zig");

const WeightMatrix = conformer.WeightMatrix;
const ConformerConfig = conformer.ConformerConfig;
const ConformerBlockWeights = conformer.ConformerBlockWeights;
const RopeTable = conformer.RopeTable;
const ConformerScratch = conformer.ConformerScratch;

// ============================================================================
// 1. HeadKind, EncoderKind & GigaamHParams
// ============================================================================

pub const HeadKind = enum {
    rnnt,
    ctc,
};

pub const EncoderKind = enum {
    conformer,
    zapformer,
};

pub const max_zap_stages = 8;
pub const max_zap_stage_layers = 32;

pub const ZapformerStageConfig = struct {
    n_layers: u32 = 0,
    dim: u32 = 0,
    n_heads: u32 = 0,
    qdim: u32 = 0,
    vdim: u32 = 0,
    ff_mult: u32 = 4,
    conv_kernel: u32 = 0,
    downsampling: u32 = 1,
    input_scale: f32 = 1.0,
    residual_scales: [max_zap_stage_layers + 1]f32 = @splat(0.0),
};

pub const GigaamHParams = struct {
    // Encoder
    encoder_kind: EncoderKind = .conformer,
    n_layers: u32 = 16,
    d_model: u32 = 768,
    n_heads: u32 = 16,
    d_ff: u32 = 3072,
    conv_kernel: u32 = 5,
    feat_in: u32 = 64,
    subs_kernel_size: u32 = 5,

    // Zapformer-specific
    zap_causal_frontend: bool = true,
    zap_frontend_channels: [3]u32 = .{ 16, 32, 64 },
    zap_n_stages: u32 = 0,
    zap_stages: [max_zap_stages]ZapformerStageConfig = @splat(.{}),
    zap_max_downsampling: u32 = 1,
    zap_rope_base: f32 = 10000.0,
    zap_out_norm_scale: f32 = 1.0,
    zap_out_norm_eps: f32 = 1e-6,

    // Head
    head_kind: HeadKind = .rnnt,
    blank_token_id: ?u32 = null,

    // RNN-T predictor & joint
    pred_hidden: u32 = 320,
    pred_n_layers: u32 = 1,
    pred_vocab: u32 = 257,
    joint_hidden: u32 = 320,
    joint_n_classes: u32 = 257,
    rnnt_max_symbols: u32 = 10,

    // CTC
    ctc_n_classes: u32 = 257,

    // Frontend
    n_mels: u32 = 64,
    n_fft: u32 = 320,
    win_length: u32 = 320,
    hop_length: u32 = 160,

    fn getU32Alt(g: *const gguf.GenericGguf, k1: []const u8, k2: []const u8, default_val: u32) u32 {
        if (g.metadata.get(k1)) |v| {
            return switch (v) {
                .u32 => |x| x,
                .i32 => |x| if (x >= 0) @intCast(x) else default_val,
                .u64 => |x| std.math.cast(u32, x) orelse default_val,
                else => default_val,
            };
        }
        return g.getU32(k2, default_val);
    }

    fn getF32Alt(g: *const gguf.GenericGguf, k1: []const u8, k2: []const u8, default_val: f32) f32 {
        if (g.metadata.get(k1)) |v| {
            return switch (v) {
                .f32 => |x| x,
                else => default_val,
            };
        }
        return g.getF32(k2, default_val);
    }

    fn getBoolAlt(g: *const gguf.GenericGguf, k1: []const u8, default_val: bool) bool {
        if (g.metadata.get(k1)) |v| {
            return switch (v) {
                .bool => |x| x,
                else => default_val,
            };
        }
        return default_val;
    }

    pub fn fromGguf(g: *const gguf.GenericGguf) !GigaamHParams {
        if (g.getString("general.architecture")) |arch| {
            if (!std.mem.eql(u8, arch, "gigaam")) {
                return error.UnsupportedArchitecture;
            }
        }

        const encoder_kind: EncoderKind = blk: {
            const ek = g.getString("stt.gigaam.encoder.type") orelse g.getString("gigaam.encoder.type");
            if (ek) |s| {
                if (std.mem.eql(u8, s, "zapformer")) break :blk .zapformer;
                if (std.mem.eql(u8, s, "conformer")) break :blk .conformer;
                return error.UnsupportedArchitecture;
            }
            break :blk .conformer;
        };

        const head_kind: HeadKind = blk: {
            const hk = g.getString("stt.gigaam.head_kind") orelse g.getString("gigaam.head_kind");
            if (hk) |s| {
                if (std.mem.eql(u8, s, "rnnt")) break :blk .rnnt;
                if (std.mem.eql(u8, s, "ctc")) break :blk .ctc;
                return error.UnsupportedHeadKind;
            }
            break :blk .rnnt;
        };

        var hp = GigaamHParams{
            .encoder_kind = encoder_kind,
            .n_layers = getU32Alt(g, "stt.gigaam.encoder.n_layers", "gigaam.encoder.n_layers", 16),
            .d_model = getU32Alt(g, "stt.gigaam.encoder.d_model", "gigaam.encoder.d_model", 768),
            .n_heads = getU32Alt(g, "stt.gigaam.encoder.n_heads", "gigaam.encoder.n_heads", 16),
            .d_ff = getU32Alt(g, "stt.gigaam.encoder.d_ff", "gigaam.encoder.d_ff", 3072),
            .conv_kernel = getU32Alt(g, "stt.gigaam.encoder.conv_kernel", "gigaam.encoder.conv_kernel", 5),
            .feat_in = getU32Alt(g, "stt.gigaam.encoder.feat_in", "gigaam.encoder.feat_in", 64),
            .subs_kernel_size = getU32Alt(g, "stt.gigaam.encoder.subs_kernel_size", "gigaam.encoder.subs_kernel_size", 5),
            .zap_causal_frontend = getBoolAlt(g, "stt.gigaam.encoder.causal_frontend", true),
            .zap_rope_base = getF32Alt(g, "stt.gigaam.encoder.rope_base", "gigaam.encoder.rope_base", 10000.0),
            .zap_out_norm_scale = getF32Alt(g, "stt.gigaam.encoder.out_norm.scale", "gigaam.encoder.out_norm.scale", 1.0),
            .zap_out_norm_eps = getF32Alt(g, "stt.gigaam.encoder.out_norm.eps", "gigaam.encoder.out_norm.eps", 1e-6),
            .head_kind = head_kind,
            .blank_token_id = if (g.metadata.get("tokenizer.ggml.blank_token_id")) |_| getU32Alt(g, "tokenizer.ggml.blank_token_id", "tokenizer.ggml.blank_token_id", 0) else null,
            .pred_hidden = getU32Alt(g, "stt.gigaam.predictor.hidden", "gigaam.predictor.hidden", 320),
            .pred_n_layers = getU32Alt(g, "stt.gigaam.predictor.n_layers", "gigaam.predictor.n_layers", 1),
            .pred_vocab = getU32Alt(g, "stt.gigaam.predictor.vocab", "gigaam.predictor.vocab", 257),
            .joint_hidden = getU32Alt(g, "stt.gigaam.joint.hidden", "gigaam.joint.hidden", 320),
            .joint_n_classes = getU32Alt(g, "stt.gigaam.joint.num_classes", "gigaam.joint.n_classes", 257),
            .rnnt_max_symbols = getU32Alt(g, "stt.gigaam.rnnt.max_symbols", "gigaam.rnnt.max_symbols", 10),
            .ctc_n_classes = getU32Alt(g, "stt.gigaam.ctc.num_classes", "gigaam.ctc.n_classes", 257),
            .n_mels = getU32Alt(g, "stt.frontend.num_mels", "gigaam.frontend.n_mels", 64),
            .n_fft = getU32Alt(g, "stt.frontend.n_fft", "gigaam.frontend.n_fft", 320),
            .win_length = getU32Alt(g, "stt.frontend.win_length", "gigaam.frontend.win_length", 320),
            .hop_length = getU32Alt(g, "stt.frontend.hop_length", "gigaam.frontend.hop_length", 160),
        };

        if (encoder_kind == .zapformer) {
            var fe_ch: [3]i32 = .{ 16, 32, 64 };
            if (readGgufI32Array(g.bytes, "stt.gigaam.encoder.frontend_channels", &fe_ch) == 3) {
                for (0..3) |i| hp.zap_frontend_channels[i] = @intCast(fe_ch[i]);
            }

            var stage_layers: [max_zap_stages]i32 = @splat(0);
            var stage_dims: [max_zap_stages]i32 = @splat(0);
            var stage_heads: [max_zap_stages]i32 = @splat(0);
            var stage_qdim: [max_zap_stages]i32 = @splat(0);
            var stage_vdim: [max_zap_stages]i32 = @splat(0);
            var stage_ff_mult: [max_zap_stages]i32 = @splat(4);
            var stage_conv_k: [max_zap_stages]i32 = @splat(0);
            var stage_ds: [max_zap_stages]i32 = @splat(1);
            var stage_in_scales: [max_zap_stages]f32 = @splat(1.0);

            const n_stages = readGgufI32Array(g.bytes, "stt.gigaam.encoder.stage_layers", &stage_layers);
            if (n_stages == 0 or n_stages > max_zap_stages) return error.InvalidHParams;
            _ = readGgufI32Array(g.bytes, "stt.gigaam.encoder.stage_dims", &stage_dims);
            _ = readGgufI32Array(g.bytes, "stt.gigaam.encoder.stage_heads", &stage_heads);
            _ = readGgufI32Array(g.bytes, "stt.gigaam.encoder.stage_qdim", &stage_qdim);
            _ = readGgufI32Array(g.bytes, "stt.gigaam.encoder.stage_vdim", &stage_vdim);
            _ = readGgufI32Array(g.bytes, "stt.gigaam.encoder.stage_ff_mult", &stage_ff_mult);
            _ = readGgufI32Array(g.bytes, "stt.gigaam.encoder.stage_conv_kernel", &stage_conv_k);
            _ = readGgufI32Array(g.bytes, "stt.gigaam.encoder.stage_downsampling", &stage_ds);
            _ = readGgufF32Array(g.bytes, "stt.gigaam.encoder.stage_input_scales", &stage_in_scales);

            hp.zap_n_stages = @intCast(n_stages);
            var max_ds: u32 = 1;
            var key_buf: [64]u8 = undefined;
            for (0..n_stages) |s| {
                if (stage_layers[s] <= 0 or stage_layers[s] > max_zap_stage_layers) return error.InvalidHParams;
                if (stage_dims[s] <= 0 or stage_heads[s] <= 0 or stage_qdim[s] <= 0 or stage_vdim[s] <= 0 or stage_ds[s] <= 0) {
                    return error.InvalidHParams;
                }
                const ds: u32 = @intCast(stage_ds[s]);
                if (ds > max_ds) max_ds = ds;
                hp.zap_stages[s] = .{
                    .n_layers = @intCast(stage_layers[s]),
                    .dim = @intCast(stage_dims[s]),
                    .n_heads = @intCast(stage_heads[s]),
                    .qdim = @intCast(stage_qdim[s]),
                    .vdim = @intCast(stage_vdim[s]),
                    .ff_mult = @intCast(stage_ff_mult[s]),
                    .conv_kernel = @intCast(stage_conv_k[s]),
                    .downsampling = ds,
                    .input_scale = stage_in_scales[s],
                };
                const rkey = std.fmt.bufPrint(&key_buf, "stt.gigaam.encoder.stage_{d}.residual_scales", .{s}) catch unreachable;
                _ = readGgufF32Array(g.bytes, rkey, &hp.zap_stages[s].residual_scales);
            }
            hp.zap_max_downsampling = max_ds;
        } else {
            if (hp.d_model == 0 or hp.n_heads == 0 or hp.d_model % hp.n_heads != 0) {
                return error.InvalidHParams;
            }
            if ((hp.d_model / hp.n_heads) % 2 != 0) {
                return error.InvalidHParams;
            }
            if (hp.subs_kernel_size == 0 or hp.conv_kernel == 0) {
                return error.InvalidHParams;
            }
        }

        if (hp.n_fft == 0 or hp.win_length == 0 or hp.win_length > hp.n_fft or hp.hop_length == 0 or hp.n_mels == 0) {
            return error.InvalidHParams;
        }
        if (hp.head_kind == .rnnt and (hp.joint_n_classes == 0 or hp.pred_vocab == 0 or hp.pred_hidden == 0 or hp.joint_hidden == 0)) {
            return error.InvalidHParams;
        }
        if (hp.head_kind == .ctc and hp.ctc_n_classes == 0) {
            return error.InvalidHParams;
        }

        return hp;
    }
};

// ============================================================================
// 2. GigaAM Frontend (n_fft=320, win_len=320, hop_len=160, 64-mel, sparse)
// ============================================================================

pub const MelSpan = struct {
    start: usize,
    end: usize,
};

pub const GigaamLogMel = struct {
    /// Time-major `[n_frames, n_mels]`
    data: []f32,
    n_frames: usize,
    n_mels: usize,

    pub fn deinit(self: *GigaamLogMel, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        self.data = &.{};
        self.n_frames = 0;
    }
};

/// Compute GigaAM Log-Mel spectrogram:
/// `preemph = 0.0`, `center = false`, `power = 2`, `ln(clamp(x, 1e-9, 1e9))`.
/// Uses `audio.rfft` (hits comptime `rfft320` for `n_fft == 320`, 0 runtime `@sin`/`@cos`)
/// and sparse non-zero mel filterbank spans.
/// Output layout: time-major `[n_frames, n_mels]`.
pub fn computeGigaamLogMel(
    allocator: std.mem.Allocator,
    pcm_16k: []const f32,
    mel_fb: []const f32, // [n_mels, n_fft/2 + 1]
    window: []const f32, // [win_len]
    n_mels: usize,
    n_fft: usize,
    win_len: usize,
    hop_len: usize,
) !GigaamLogMel {
    const n_bins = n_fft / 2 + 1;
    std.debug.assert(mel_fb.len == n_mels * n_bins);
    std.debug.assert(window.len == win_len);
    std.debug.assert(win_len <= n_fft and hop_len > 0);

    if (pcm_16k.len < win_len) {
        return .{
            .data = try allocator.alloc(f32, 0),
            .n_frames = 0,
            .n_mels = n_mels,
        };
    }

    const n_frames = (pcm_16k.len - win_len) / hop_len + 1;
    const out = try allocator.alloc(f32, try std.math.mul(usize, n_frames, n_mels));
    errdefer allocator.free(out);

    // Precompute sparse non-zero [start, end) bin spans for each mel filter
    const spans = try allocator.alloc(MelSpan, n_mels);
    defer allocator.free(spans);
    for (0..n_mels) |m| {
        const row = mel_fb[m * n_bins ..][0..n_bins];
        var s: usize = 0;
        while (s < n_bins and row[s] == 0.0) : (s += 1) {}
        var e: usize = n_bins;
        while (e > s and row[e - 1] == 0.0) : (e -= 1) {}
        spans[m] = .{ .start = s, .end = e };
    }

    // Stack fast-path for standard n_fft <= 512, heap fallback otherwise
    var stack_frame: [512]f32 = undefined;
    var stack_spec: [257]audio.Complex = undefined;
    var stack_pow: [257]f32 = undefined;

    const heap_frame: ?[]f32 = if (n_fft > 512) try allocator.alloc(f32, n_fft) else null;
    defer if (heap_frame) |b| allocator.free(b);
    const heap_spec: ?[]audio.Complex = if (n_bins > 257) try allocator.alloc(audio.Complex, n_bins) else null;
    defer if (heap_spec) |b| allocator.free(b);
    const heap_pow: ?[]f32 = if (n_bins > 257) try allocator.alloc(f32, n_bins) else null;
    defer if (heap_pow) |b| allocator.free(b);

    const frame_buf: []f32 = if (heap_frame) |b| b else stack_frame[0..n_fft];
    const spec_buf: []audio.Complex = if (heap_spec) |b| b else stack_spec[0..n_bins];
    const pow_buf: []f32 = if (heap_pow) |b| b else stack_pow[0..n_bins];

    const V8 = @Vector(8, f32);
    const clamp_lo: f32 = 1e-9;
    const clamp_hi: f32 = 1e9;

    for (0..n_frames) |f| {
        const start = f * hop_len;
        const src = pcm_16k[start .. start + win_len];

        // Windowing with @Vector(8, f32)
        var i: usize = 0;
        while (i + 7 < win_len) : (i += 8) {
            const sv: V8 = src[i..][0..8].*;
            const wv: V8 = window[i..][0..8].*;
            frame_buf[i..][0..8].* = sv * wv;
        }
        while (i < win_len) : (i += 1) {
            frame_buf[i] = src[i] * window[i];
        }
        if (win_len < n_fft) {
            @memset(frame_buf[win_len..n_fft], 0.0);
        }

        // RFFT (hits comptime rfft320 for n_fft == 320)
        try audio.rfft(frame_buf, spec_buf);

        // Power spectrum: |X[k]|^2
        for (0..n_bins) |k| {
            const c = spec_buf[k];
            pow_buf[k] = c.re * c.re + c.im * c.im;
        }

        // Sparse Mel projection + ln(clamp(x, 1e-9, 1e9))
        const out_row = out[f * n_mels ..][0..n_mels];
        for (0..n_mels) |m| {
            const sp = spans[m];
            var acc: f32 = 0.0;
            if (sp.start < sp.end) {
                const w_row = mel_fb[m * n_bins + sp.start .. m * n_bins + sp.end];
                const p_row = pow_buf[sp.start..sp.end];
                acc = kernels.dotF32(w_row, p_row);
            }
            out_row[m] = @log(std.math.clamp(acc, clamp_lo, clamp_hi));
        }
    }

    return .{
        .data = out,
        .n_frames = n_frames,
        .n_mels = n_mels,
    };
}

// ============================================================================
// 3. Pre-Encode Subsampling Conv1d (stride=2, pad=k/2, ReLU, @Vector(8, f32))
// ============================================================================

/// Repack Conv1d weight from `[out_ch, in_ch, k]` to `[out_ch, k, in_ch]`
/// so the inner dot product over `in_ch` is contiguous for `@Vector(8, f32)`.
fn repackConv1dWeight(
    allocator: std.mem.Allocator,
    src: []const f32,
    out_ch: usize,
    in_ch: usize,
    k: usize,
) ![]f32 {
    std.debug.assert(src.len == out_ch * in_ch * k);
    const dst = try allocator.alloc(f32, src.len);
    for (0..out_ch) |oc| {
        for (0..in_ch) |ic| {
            for (0..k) |ki| {
                dst[(oc * k + ki) * in_ch + ic] = src[(oc * in_ch + ic) * k + ki];
            }
        }
    }
    return dst;
}

/// Time-major `Conv1d(k, stride=2, pad=k/2)` + bias + `ReLU`.
/// `input`: `[t_in, in_ch]`, `w_packed`: `[out_ch, k, in_ch]`, `bias`: `[out_ch]`.
/// Returns `[t_out, out_ch]` where `t_out = (t_in + 2*(k/2) - k) / 2 + 1`.
pub fn subsamplingConv1d(
    allocator: std.mem.Allocator,
    input: []const f32,
    t_in: usize,
    in_ch: usize,
    w_packed: []const f32,
    bias: []const f32,
    out_ch: usize,
    k: usize,
) !struct { data: []f32, t_out: usize } {
    const pad: usize = k / 2;
    if (t_in == 0 or t_in + 2 * pad < k) {
        return .{ .data = try allocator.alloc(f32, 0), .t_out = 0 };
    }
    const t_out = (t_in + 2 * pad - k) / 2 + 1;
    const out = try allocator.alloc(f32, try std.math.mul(usize, t_out, out_ch));
    errdefer allocator.free(out);

    const pad_i: isize = @intCast(pad);
    const t_in_i: isize = @intCast(t_in);
    const V8 = @Vector(8, f32);

    for (0..t_out) |to| {
        const out_row = out[to * out_ch ..][0..out_ch];
        const t_base: isize = @as(isize, @intCast(to * 2)) - pad_i;

        for (0..out_ch) |oc| {
            var acc: f32 = bias[oc];
            for (0..k) |ki| {
                const ti_s = t_base + @as(isize, @intCast(ki));
                if (ti_s >= 0 and ti_s < t_in_i) {
                    const ti: usize = @intCast(ti_s);
                    const x_row = input[ti * in_ch ..][0..in_ch];
                    const w_row = w_packed[(oc * k + ki) * in_ch ..][0..in_ch];

                    var v_acc: V8 = @splat(0.0);
                    var c: usize = 0;
                    while (c + 7 < in_ch) : (c += 8) {
                        const xv: V8 = x_row[c..][0..8].*;
                        const wv: V8 = w_row[c..][0..8].*;
                        v_acc = @mulAdd(V8, xv, wv, v_acc);
                    }
                    acc += @reduce(.Add, v_acc);
                    while (c < in_ch) : (c += 1) {
                        acc = @mulAdd(f32, x_row[c], w_row[c], acc);
                    }
                }
            }
            out_row[oc] = @max(@as(f32, 0.0), acc);
        }
    }

    return .{ .data = out, .t_out = t_out };
}

// ============================================================================
// 4. GigaamModel, TranscribeOptions, TranscribeResult, Detokenizer
// ============================================================================

pub const TranscribeOptions = struct {
    max_chunk_secs: f32 = 25.0,
};

pub const TranscribeResult = struct {
    text: []u8,
    tokens: []u32,
    frames: []u32,

    pub fn deinit(self: *TranscribeResult, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.tokens);
        allocator.free(self.frames);
        self.text = &.{};
        self.tokens = &.{};
        self.frames = &.{};
    }
};

/// Detokenize SentencePiece tokens: concatenate `vocab[id]`, replace `▁` (`\xe2\x96\x81`)
/// with ASCII space `' '`, and trim leading/trailing spaces.
pub fn detokenizeSentencePiece(
    allocator: std.mem.Allocator,
    tokens: []const u32,
    vocab: []const []const u8,
) ![]u8 {
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(allocator);

    for (tokens) |tid| {
        if (tid < vocab.len) {
            const piece = vocab[tid];
            var i: usize = 0;
            while (i < piece.len) {
                if (i + 2 < piece.len and piece[i] == 0xe2 and piece[i + 1] == 0x96 and piece[i + 2] == 0x81) {
                    try raw.append(allocator, ' ');
                    i += 3;
                } else {
                    try raw.append(allocator, piece[i]);
                    i += 1;
                }
            }
        }
    }

    const trimmed = std.mem.trim(u8, raw.items, " ");
    return try allocator.dupe(u8, trimmed);
}

const HeadWeights = union(HeadKind) {
    rnnt: struct {
        weights: conformer.RnntWeights,
        lstm_layers: []conformer.LstmLayerWeights,
    },
    ctc: conformer.CtcWeights,
};

const ZapformerFrontendWeights = struct {
    conv0_w: []const f32, // [c0, 1, 3, 3]
    conv0_b: []const f32, // [c0]
    conv1_w: []const f32, // [c1, c0, 3, 3]
    conv1_b: []const f32, // [c1]
    conv2_w: []const f32, // [c2, c1, 3, 3]
    conv2_b: []const f32, // [c2]
    cn_dw_w: []const f32, // [c2, 3, 3]
    cn_dw_b: []const f32, // [c2]
    cn_pw1_w: []const f32, // [c2_mid, c2]
    cn_pw1_b: []const f32, // [c2_mid]
    cn_pw2_w: []const f32, // [c2, c2_mid]
    cn_pw2_b: []const f32, // [c2]
    cn_mid_ch: usize,
    out_w: WeightMatrix, // [d_model, c2 * W_out]
    out_b: []const f32, // [d_model]
};

const ZapformerLayerWeights = struct {
    ff1_in_w: WeightMatrix,
    ff1_in_b: []const f32,
    ff1_out_w: WeightMatrix,
    ff1_out_b: []const f32,

    attn_in_norm_w: []const f32,
    attn_qk_in_w: WeightMatrix,
    attn_qk_in_b: []const f32,
    attn_vg_in_w: WeightMatrix,
    attn_vg_in_b: []const f32,
    attn_out_w: WeightMatrix,
    attn_out_b: []const f32,

    // Optional conv + ff2 (present when stage.conv_kernel > 0)
    conv_in_w: ?WeightMatrix = null,
    conv_in_b: ?[]const f32 = null,
    conv_dw_w: ?[]const f32 = null,
    conv_dw_b: ?[]const f32 = null,
    conv_weighted_mean_w: ?[]const f32 = null,
    conv_out_w: ?WeightMatrix = null,
    conv_out_b: ?[]const f32 = null,

    ff2_in_w: ?WeightMatrix = null,
    ff2_in_b: ?[]const f32 = null,
    ff2_out_w: ?WeightMatrix = null,
    ff2_out_b: ?[]const f32 = null,

    out_norm_w: []const f32,
};

const ZapformerStageWeights = struct {
    proj_w: WeightMatrix,
    proj_out_w: WeightMatrix,
    layers: []ZapformerLayerWeights,
};

const EncoderWeights = union(EncoderKind) {
    conformer: struct {
        conv0_w: []f32,
        conv0_b: []const f32,
        conv2_w: []f32,
        conv2_b: []const f32,
        layers: []ConformerBlockWeights,
    },
    zapformer: struct {
        frontend: ZapformerFrontendWeights,
        stages: []ZapformerStageWeights,
    },
};

pub const GigaamModel = struct {
    allocator: std.mem.Allocator,
    owned_gguf: ?gguf.GenericGguf = null,
    hparams: GigaamHParams,
    vocab_tokens: []const []const u8,

    // Frontend baked tensors (f32 copies owned by f32_allocs)
    mel_fb: []const f32,
    window: []const f32,

    // Encoder (Conformer or Zapformer)
    encoder: EncoderWeights,

    // Decoder head (RNN-T or CTC)
    head: HeadWeights,

    // All f32 slices allocated during load (norms, biases, dw_conv, embeddings, frontend)
    f32_allocs: std.ArrayList([]f32),

    // ThreadPool (optional when n_threads > 1)
    pool: ?*kernels.ThreadPool = null,

    pub fn initFromGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !GigaamModel {
        var g = try gguf.GenericGguf.open(allocator, io, path);
        errdefer g.deinit();

        var model = try initFromGenericGguf(allocator, io, &g, n_threads);
        model.owned_gguf = g;
        // Re-point vocab_tokens to the owned_gguf slice (stable heap buffer)
        model.vocab_tokens = model.owned_gguf.?.tokens;
        return model;
    }

    pub fn initFromGenericGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        g: *const gguf.GenericGguf,
        n_threads: usize,
    ) !GigaamModel {
        const hp = try GigaamHParams.fromGguf(g);

        var f32_allocs: std.ArrayList([]f32) = .empty;
        errdefer {
            for (f32_allocs.items) |buf| allocator.free(buf);
            f32_allocs.deinit(allocator);
        }

        const n_mels: usize = hp.n_mels;
        const n_fft: usize = hp.n_fft;
        const win_len: usize = hp.win_length;
        const n_bins: usize = n_fft / 2 + 1;
        const d_model: usize = hp.d_model;

        // Frontend tensors
        const mel_fb = try loadF32Alloc(allocator, g, &f32_allocs, "frontend.mel_filterbank", n_mels * n_bins);
        const window = try loadF32Alloc(allocator, g, &f32_allocs, "frontend.window", win_len);

        var name_buf: [128]u8 = undefined;

        const encoder: EncoderWeights = switch (hp.encoder_kind) {
            .conformer => blk: {
                const d_ff: usize = hp.d_ff;
                const conv_k: usize = hp.conv_kernel;
                const subs_k: usize = hp.subs_kernel_size;

                const conv0_raw = try dequantTensorToF32(allocator, try g.requireTensor("pre_encode.conv0.weight"));
                defer allocator.free(conv0_raw);
                if (conv0_raw.len != d_model * n_mels * subs_k) return error.InvalidShape;
                const conv0_w = try repackConv1dWeight(allocator, conv0_raw, d_model, n_mels, subs_k);
                errdefer allocator.free(conv0_w);
                const conv0_b = try loadF32Alloc(allocator, g, &f32_allocs, "pre_encode.conv0.bias", d_model);

                const conv2_raw = try dequantTensorToF32(allocator, try g.requireTensor("pre_encode.conv2.weight"));
                defer allocator.free(conv2_raw);
                if (conv2_raw.len != d_model * d_model * subs_k) return error.InvalidShape;
                const conv2_w = try repackConv1dWeight(allocator, conv2_raw, d_model, d_model, subs_k);
                errdefer allocator.free(conv2_w);
                const conv2_b = try loadF32Alloc(allocator, g, &f32_allocs, "pre_encode.conv2.bias", d_model);

                const layers = try allocator.alloc(ConformerBlockWeights, hp.n_layers);
                errdefer allocator.free(layers);

                for (0..hp.n_layers) |li| {
                    layers[li] = .{
                        .norm_ff1_w = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_ff1.weight", d_model),
                        .norm_ff1_b = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_ff1.bias", d_model),
                        .ff1_lin1_w = try loadLayerMat(g, &name_buf, li, "ff1.lin1.weight", d_ff, d_model),
                        .ff1_lin1_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "ff1.lin1.bias", d_ff),
                        .ff1_lin2_w = try loadLayerMat(g, &name_buf, li, "ff1.lin2.weight", d_model, d_ff),
                        .ff1_lin2_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "ff1.lin2.bias", d_model),

                        .norm_attn_w = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_attn.weight", d_model),
                        .norm_attn_b = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_attn.bias", d_model),
                        .attn_q_w = try loadLayerMat(g, &name_buf, li, "attn.q.weight", d_model, d_model),
                        .attn_q_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "attn.q.bias", d_model),
                        .attn_k_w = try loadLayerMat(g, &name_buf, li, "attn.k.weight", d_model, d_model),
                        .attn_k_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "attn.k.bias", d_model),
                        .attn_v_w = try loadLayerMat(g, &name_buf, li, "attn.v.weight", d_model, d_model),
                        .attn_v_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "attn.v.bias", d_model),
                        .attn_out_w = try loadLayerMat(g, &name_buf, li, "attn.out.weight", d_model, d_model),
                        .attn_out_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "attn.out.bias", d_model),

                        .norm_conv_w = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_conv.weight", d_model),
                        .norm_conv_b = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_conv.bias", d_model),
                        .conv_pw1_w = try loadLayerMat(g, &name_buf, li, "conv.pw1.weight", 2 * d_model, d_model),
                        .conv_pw1_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "conv.pw1.bias", 2 * d_model),
                        .conv_dw_w = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "conv.dw.weight", d_model * conv_k),
                        .conv_dw_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "conv.dw.bias", d_model),
                        .conv_ln_w = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "conv.ln.weight", d_model),
                        .conv_ln_b = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "conv.ln.bias", d_model),
                        .conv_pw2_w = try loadLayerMat(g, &name_buf, li, "conv.pw2.weight", d_model, d_model),
                        .conv_pw2_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "conv.pw2.bias", d_model),

                        .norm_ff2_w = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_ff2.weight", d_model),
                        .norm_ff2_b = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_ff2.bias", d_model),
                        .ff2_lin1_w = try loadLayerMat(g, &name_buf, li, "ff2.lin1.weight", d_ff, d_model),
                        .ff2_lin1_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "ff2.lin1.bias", d_ff),
                        .ff2_lin2_w = try loadLayerMat(g, &name_buf, li, "ff2.lin2.weight", d_model, d_ff),
                        .ff2_lin2_b = try loadLayerOptF32(allocator, g, &f32_allocs, &name_buf, li, "ff2.lin2.bias", d_model),

                        .norm_out_w = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_out.weight", d_model),
                        .norm_out_b = try loadLayerF32(allocator, g, &f32_allocs, &name_buf, li, "norm_out.bias", d_model),
                    };
                }

                break :blk .{ .conformer = .{
                    .conv0_w = conv0_w,
                    .conv0_b = conv0_b,
                    .conv2_w = conv2_w,
                    .conv2_b = conv2_b,
                    .layers = layers,
                } };
            },
            .zapformer => blk: {
                const c0: usize = hp.zap_frontend_channels[0];
                const c1: usize = hp.zap_frontend_channels[1];
                const c2: usize = hp.zap_frontend_channels[2];
                const w1 = (n_mels - 3) / 2 + 1;
                const w2 = (w1 - 3) / 2 + 1;
                const flat_dim = c2 * w2;

                const pw1_tv = try g.requireTensor("enc.frontend.convnext.conv.pw1.weight");
                const cn_mid_ch: usize = @intCast(pw1_tv.dims[3]);

                const fe = ZapformerFrontendWeights{
                    .conv0_w = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.conv.0.weight", c0 * 1 * 3 * 3),
                    .conv0_b = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.conv.0.bias", c0),
                    .conv1_w = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.conv.1.weight", c1 * c0 * 3 * 3),
                    .conv1_b = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.conv.1.bias", c1),
                    .conv2_w = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.conv.2.weight", c2 * c1 * 3 * 3),
                    .conv2_b = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.conv.2.bias", c2),
                    .cn_dw_w = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.convnext.conv.dw.weight", c2 * 3 * 3),
                    .cn_dw_b = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.convnext.conv.dw.bias", c2),
                    .cn_pw1_w = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.convnext.conv.pw1.weight", cn_mid_ch * c2),
                    .cn_pw1_b = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.convnext.conv.pw1.bias", cn_mid_ch),
                    .cn_pw2_w = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.convnext.conv.pw2.weight", c2 * cn_mid_ch),
                    .cn_pw2_b = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.convnext.conv.pw2.bias", c2),
                    .cn_mid_ch = cn_mid_ch,
                    .out_w = try WeightMatrix.fromTensorView(try g.requireTensor("enc.frontend.out.weight"), d_model, flat_dim),
                    .out_b = try loadF32Alloc(allocator, g, &f32_allocs, "enc.frontend.out.bias", d_model),
                };

                const stages = try allocator.alloc(ZapformerStageWeights, hp.zap_n_stages);
                var loaded_stages: usize = 0;
                errdefer {
                    for (stages[0..loaded_stages]) |st| allocator.free(st.layers);
                    allocator.free(stages);
                }

                for (0..hp.zap_n_stages) |s| {
                    const scfg = hp.zap_stages[s];
                    const dim: usize = scfg.dim;
                    const ds: usize = scfg.downsampling;
                    const in_dim: usize = d_model * ds;
                    const ff_dim: usize = dim * scfg.ff_mult;
                    const dq: usize = @as(usize, scfg.n_heads) * scfg.qdim;
                    const dv: usize = @as(usize, scfg.n_heads) * scfg.vdim;

                    const proj_name = std.fmt.bufPrint(&name_buf, "enc.stages.{d}.proj.weight", .{s}) catch unreachable;
                    const proj_w = try WeightMatrix.fromTensorView(try g.requireTensor(proj_name), dim, in_dim);
                    const proj_out_name = std.fmt.bufPrint(&name_buf, "enc.stages.{d}.proj_out.weight", .{s}) catch unreachable;
                    const proj_out_w = try WeightMatrix.fromTensorView(try g.requireTensor(proj_out_name), in_dim, dim);

                    const layers = try allocator.alloc(ZapformerLayerWeights, scfg.n_layers);
                    errdefer allocator.free(layers);

                    for (0..scfg.n_layers) |l| {
                        var lw = ZapformerLayerWeights{
                            .ff1_in_w = try loadZapLayerMat(g, &name_buf, s, l, "ff1.in.weight", ff_dim, dim),
                            .ff1_in_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "ff1.in.bias", ff_dim),
                            .ff1_out_w = try loadZapLayerMat(g, &name_buf, s, l, "ff1.out.weight", dim, ff_dim),
                            .ff1_out_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "ff1.out.bias", dim),

                            .attn_in_norm_w = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "attn.in_norm.weight", dim),
                            .attn_qk_in_w = try loadZapLayerMat(g, &name_buf, s, l, "attn.qk_in.weight", 2 * dq, dim),
                            .attn_qk_in_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "attn.qk_in.bias", 2 * dq),
                            .attn_vg_in_w = try loadZapLayerMat(g, &name_buf, s, l, "attn.vg_in.weight", 3 * dv, dim),
                            .attn_vg_in_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "attn.vg_in.bias", 3 * dv),
                            .attn_out_w = try loadZapLayerMat(g, &name_buf, s, l, "attn.out.weight", dim, dv),
                            .attn_out_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "attn.out.bias", dim),

                            .out_norm_w = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "out_norm.weight", dim),
                        };

                        if (scfg.conv_kernel > 0) {
                            lw.conv_in_w = try loadZapLayerMat(g, &name_buf, s, l, "conv_in.weight", 2 * dim, dim);
                            lw.conv_in_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "conv_in.bias", 2 * dim);
                            lw.conv_dw_w = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "conv.dw.weight", dim * scfg.conv_kernel);
                            lw.conv_dw_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "conv.dw.bias", dim);
                            lw.conv_weighted_mean_w = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "conv.weighted_mean.weight", dim);
                            lw.conv_out_w = try loadZapLayerMat(g, &name_buf, s, l, "conv_out.weight", dim, dim);
                            lw.conv_out_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "conv_out.bias", dim);

                            lw.ff2_in_w = try loadZapLayerMat(g, &name_buf, s, l, "ff2.in.weight", ff_dim, dim);
                            lw.ff2_in_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "ff2.in.bias", ff_dim);
                            lw.ff2_out_w = try loadZapLayerMat(g, &name_buf, s, l, "ff2.out.weight", dim, ff_dim);
                            lw.ff2_out_b = try loadZapLayerF32(allocator, g, &f32_allocs, &name_buf, s, l, "ff2.out.bias", dim);
                        }

                        layers[l] = lw;
                    }

                    stages[s] = .{
                        .proj_w = proj_w,
                        .proj_out_w = proj_out_w,
                        .layers = layers,
                    };
                    loaded_stages += 1;
                }

                break :blk .{ .zapformer = .{
                    .frontend = fe,
                    .stages = stages,
                } };
            },
        };
        errdefer switch (encoder) {
            .conformer => |c| {
                allocator.free(c.layers);
                allocator.free(c.conv0_w);
                allocator.free(c.conv2_w);
            },
            .zapformer => |z| {
                for (z.stages) |st| allocator.free(st.layers);
                allocator.free(z.stages);
            },
        };

        // Decoder head weights
        const head: HeadWeights = switch (hp.head_kind) {
            .rnnt => blk: {
                const pred_h: usize = hp.pred_hidden;
                const pred_v: usize = hp.pred_vocab;
                const joint_h: usize = hp.joint_hidden;
                const joint_c: usize = hp.joint_n_classes;

                const embed_tv = g.getTensor("pred.embed.weight") orelse try g.requireTensor("pred.embed");
                const pred_embed = try dequantTensorToF32(allocator, embed_tv);
                errdefer allocator.free(pred_embed);
                if (pred_embed.len != pred_v * pred_h) return error.InvalidShape;
                try f32_allocs.append(allocator, pred_embed);

                const lstm_layers = try allocator.alloc(conformer.LstmLayerWeights, hp.pred_n_layers);
                errdefer allocator.free(lstm_layers);

                for (0..hp.pred_n_layers) |l| {
                    const n_wx = std.fmt.bufPrint(&name_buf, "pred.lstm.{d}.Wx", .{l}) catch unreachable;
                    const tv_ih = g.getTensor(n_wx) orelse blk_ih: {
                        const n_ih = std.fmt.bufPrint(&name_buf, "pred.lstm.{d}.w_ih", .{l}) catch unreachable;
                        break :blk_ih try g.requireTensor(n_ih);
                    };
                    const w_ih = try WeightMatrix.fromTensorView(tv_ih, 4 * pred_h, pred_h);

                    const n_wh = std.fmt.bufPrint(&name_buf, "pred.lstm.{d}.Wh", .{l}) catch unreachable;
                    const tv_hh = g.getTensor(n_wh) orelse blk_hh: {
                        const n_hh = std.fmt.bufPrint(&name_buf, "pred.lstm.{d}.w_hh", .{l}) catch unreachable;
                        break :blk_hh try g.requireTensor(n_hh);
                    };
                    const w_hh = try WeightMatrix.fromTensorView(tv_hh, 4 * pred_h, pred_h);

                    const n_bias = std.fmt.bufPrint(&name_buf, "pred.lstm.{d}.bias", .{l}) catch unreachable;
                    const b = if (g.getTensor(n_bias)) |_|
                        try loadF32Alloc(allocator, g, &f32_allocs, n_bias, 4 * pred_h)
                    else blk_b: {
                        const n_b = std.fmt.bufPrint(&name_buf, "pred.lstm.{d}.b", .{l}) catch unreachable;
                        break :blk_b try loadF32Alloc(allocator, g, &f32_allocs, n_b, 4 * pred_h);
                    };
                    lstm_layers[l] = .{ .w_ih = w_ih, .w_hh = w_hh, .b = b };
                }

                const joint_enc_w = try WeightMatrix.fromTensorView(try g.requireTensor("joint.enc.weight"), joint_h, d_model);
                const joint_enc_b = try loadOptF32Alloc(allocator, g, &f32_allocs, "joint.enc.bias", joint_h);
                const joint_pred_w = try WeightMatrix.fromTensorView(try g.requireTensor("joint.pred.weight"), joint_h, pred_h);
                const joint_pred_b = try loadOptF32Alloc(allocator, g, &f32_allocs, "joint.pred.bias", joint_h);
                const joint_out_w = try WeightMatrix.fromTensorView(try g.requireTensor("joint.out.weight"), joint_c, joint_h);
                const joint_out_b = try loadOptF32Alloc(allocator, g, &f32_allocs, "joint.out.bias", joint_c);

                const blank_id: u32 = hp.blank_token_id orelse @intCast(joint_c - 1);

                break :blk .{ .rnnt = .{
                    .lstm_layers = lstm_layers,
                    .weights = .{
                        .pred_embed = pred_embed,
                        .pred_vocab = pred_v,
                        .pred_hidden = pred_h,
                        .lstm_layers = lstm_layers,
                        .joint_enc_w = joint_enc_w,
                        .joint_enc_b = joint_enc_b,
                        .joint_pred_w = joint_pred_w,
                        .joint_pred_b = joint_pred_b,
                        .joint_out_w = joint_out_w,
                        .joint_out_b = joint_out_b,
                        .blank_id = blank_id,
                        .max_symbols_per_step = hp.rnnt_max_symbols,
                    },
                } };
            },
            .ctc => blk: {
                const ctc_c: usize = hp.ctc_n_classes;
                const ctc_w = try WeightMatrix.fromTensorView(try g.requireTensor("ctc.weight"), ctc_c, d_model);
                const ctc_b = try loadOptF32Alloc(allocator, g, &f32_allocs, "ctc.bias", ctc_c);
                const blank_id: u32 = hp.blank_token_id orelse @intCast(ctc_c - 1);
                break :blk .{ .ctc = .{
                    .w = ctc_w,
                    .b = ctc_b,
                    .blank_id = blank_id,
                } };
            },
        };
        errdefer switch (head) {
            .rnnt => |r| allocator.free(r.lstm_layers),
            .ctc => {},
        };

        var pool: ?*kernels.ThreadPool = null;
        if (n_threads > 1) {
            const p = try allocator.create(kernels.ThreadPool);
            errdefer allocator.destroy(p);
            try p.init(io, n_threads);
            pool = p;
        }

        return .{
            .allocator = allocator,
            .owned_gguf = null,
            .hparams = hp,
            .vocab_tokens = g.tokens,
            .mel_fb = mel_fb,
            .window = window,
            .encoder = encoder,
            .head = head,
            .f32_allocs = f32_allocs,
            .pool = pool,
        };
    }

    pub fn deinit(self: *GigaamModel) void {
        if (self.pool) |p| {
            p.deinit();
            self.allocator.destroy(p);
            self.pool = null;
        }
        switch (self.head) {
            .rnnt => |r| self.allocator.free(r.lstm_layers),
            .ctc => {},
        }
        switch (self.encoder) {
            .conformer => |c| {
                self.allocator.free(c.layers);
                self.allocator.free(c.conv0_w);
                self.allocator.free(c.conv2_w);
            },
            .zapformer => |z| {
                for (z.stages) |st| self.allocator.free(st.layers);
                self.allocator.free(z.stages);
            },
        }
        for (self.f32_allocs.items) |buf| {
            self.allocator.free(buf);
        }
        self.f32_allocs.deinit(self.allocator);
        if (self.owned_gguf) |*g| {
            g.deinit();
            self.owned_gguf = null;
        }
    }

    /// Transcribe 16 kHz mono f32 audio with long-form chunking (`max_chunk_secs`, default 25 s).
    pub fn transcribe(
        self: *GigaamModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        opts: TranscribeOptions,
    ) !TranscribeResult {
        const chunk_samples: usize = blk: {
            const secs = if (opts.max_chunk_secs > 0.0) opts.max_chunk_secs else 25.0;
            const s: usize = @intFromFloat(@round(secs * 16000.0));
            break :blk @max(s, @as(usize, self.hparams.win_length));
        };

        var all_tokens: std.ArrayList(u32) = .empty;
        errdefer all_tokens.deinit(allocator);
        var all_frames: std.ArrayList(u32) = .empty;
        errdefer all_frames.deinit(allocator);

        var frame_offset: u32 = 0;
        var pos: usize = 0;

        while (pos < pcm_16k.len) {
            const end = @min(pos + chunk_samples, pcm_16k.len);
            const chunk = pcm_16k[pos..end];
            pos = end;

            var mel = try computeGigaamLogMel(
                allocator,
                chunk,
                self.mel_fb,
                self.window,
                self.hparams.n_mels,
                self.hparams.n_fft,
                self.hparams.win_length,
                self.hparams.hop_length,
            );
            defer mel.deinit(allocator);
            if (mel.n_frames == 0) continue;

            const EncOut = struct { data: []f32, t_enc: usize };
            const enc_out: EncOut = switch (self.encoder) {
                .conformer => |*c| blk: {
                    // Pre-encode: 2x Conv1d(k=subs_kernel_size, stride=2, pad=k/2) + ReLU
                    const sub0 = try subsamplingConv1d(
                        allocator,
                        mel.data,
                        mel.n_frames,
                        self.hparams.n_mels,
                        c.conv0_w,
                        c.conv0_b,
                        self.hparams.d_model,
                        self.hparams.subs_kernel_size,
                    );
                    defer allocator.free(sub0.data);
                    if (sub0.t_out == 0) continue;

                    const sub2 = try subsamplingConv1d(
                        allocator,
                        sub0.data,
                        sub0.t_out,
                        self.hparams.d_model,
                        c.conv2_w,
                        c.conv2_b,
                        self.hparams.d_model,
                        self.hparams.subs_kernel_size,
                    );
                    errdefer allocator.free(sub2.data);
                    if (sub2.t_out == 0) {
                        allocator.free(sub2.data);
                        continue;
                    }

                    const t_enc = sub2.t_out;
                    const cfg = ConformerConfig{
                        .d_model = self.hparams.d_model,
                        .n_heads = self.hparams.n_heads,
                        .d_ff = self.hparams.d_ff,
                        .conv_kernel = self.hparams.conv_kernel,
                    };

                    var rope = try RopeTable.init(allocator, t_enc, cfg.headDim(), cfg.rope_base);
                    defer rope.deinit(allocator);
                    var scratch = try ConformerScratch.init(allocator, t_enc, cfg);
                    defer scratch.deinit(allocator);

                    for (c.layers) |*layer_w| {
                        conformer.forwardConformerBlock(sub2.data, t_enc, cfg, layer_w, &rope, &scratch, self.pool);
                    }
                    break :blk .{ .data = sub2.data, .t_enc = t_enc };
                },
                .zapformer => |*z| blk: {
                    const out = try forwardZapformerEncoder(allocator, mel.data, mel.n_frames, self.hparams, z.frontend, z.stages, self.pool);
                    if (out.t_enc == 0) {
                        allocator.free(out.data);
                        continue;
                    }
                    break :blk .{ .data = out.data, .t_enc = out.t_enc };
                },
            };
            defer allocator.free(enc_out.data);

            var dec = switch (self.head) {
                .rnnt => |*r| try conformer.decodeRnntGreedy(allocator, enc_out.data, enc_out.t_enc, self.hparams.d_model, &r.weights),
                .ctc => |*c| try conformer.decodeCtcGreedy(allocator, enc_out.data, enc_out.t_enc, self.hparams.d_model, c),
            };
            defer dec.deinit(allocator);

            try all_tokens.appendSlice(allocator, dec.tokens);
            for (dec.frames) |fr| {
                try all_frames.append(allocator, fr + frame_offset);
            }
            frame_offset += @intCast(enc_out.t_enc);
        }

        const text = try detokenizeSentencePiece(allocator, all_tokens.items, self.vocab_tokens);
        errdefer allocator.free(text);

        return .{
            .text = text,
            .tokens = try all_tokens.toOwnedSlice(allocator),
            .frames = try all_frames.toOwnedSlice(allocator),
        };
    }
};

// ============================================================================
// 5. Zapformer Forward Pass & Tensor / GGUF Array Loading Helpers
// ============================================================================

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// Conv2d on `[C_in, H_in, W_in]` -> `[C_out, H_out, W_out]` with weight `[C_out, C_in, KH, KW]` (KH=KW=3).
fn zapConv2d3x3(
    allocator: std.mem.Allocator,
    input: []const f32,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    weight: []const f32,
    bias: []const f32,
    c_out: usize,
    stride_h: usize,
    stride_w: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    apply_silu: bool,
) !struct { data: []f32, h_out: usize, w_out: usize } {
    if (h_in + pad_top + pad_bottom < 3 or w_in + pad_left + pad_right < 3) {
        return .{ .data = try allocator.alloc(f32, 0), .h_out = 0, .w_out = 0 };
    }
    const h_out = (h_in + pad_top + pad_bottom - 3) / stride_h + 1;
    const w_out = (w_in + pad_left + pad_right - 3) / stride_w + 1;
    const out = try allocator.alloc(f32, c_out * h_out * w_out);
    errdefer allocator.free(out);

    const h_in_i: isize = @intCast(h_in);
    const w_in_i: isize = @intCast(w_in);
    const pt_i: isize = @intCast(pad_top);
    const pl_i: isize = @intCast(pad_left);

    for (0..c_out) |oc| {
        const b = bias[oc];
        for (0..h_out) |oh| {
            const ih_base: isize = @as(isize, @intCast(oh * stride_h)) - pt_i;
            for (0..w_out) |ow| {
                const iw_base: isize = @as(isize, @intCast(ow * stride_w)) - pl_i;
                var acc: f32 = b;
                for (0..c_in) |ic| {
                    const w_off = (oc * c_in + ic) * 9;
                    const x_ch = ic * h_in * w_in;
                    for (0..3) |kh| {
                        const ih = ih_base + @as(isize, @intCast(kh));
                        if (ih < 0 or ih >= h_in_i) continue;
                        const x_row = x_ch + @as(usize, @intCast(ih)) * w_in;
                        const wk_row = w_off + kh * 3;
                        for (0..3) |kw| {
                            const iw = iw_base + @as(isize, @intCast(kw));
                            if (iw < 0 or iw >= w_in_i) continue;
                            acc = @mulAdd(f32, input[x_row + @as(usize, @intCast(iw))], weight[wk_row + kw], acc);
                        }
                    }
                }
                out[(oc * h_out + oh) * w_out + ow] = if (apply_silu) silu(acc) else acc;
            }
        }
    }
    return .{ .data = out, .h_out = h_out, .w_out = w_out };
}

fn zapRmsNormRows(dst: []f32, src: []const f32, weight: []const f32, n_rows: usize, dim: usize, eps: f32) void {
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(dim));
    const V8 = @Vector(8, f32);
    for (0..n_rows) |t| {
        const s = src[t * dim ..][0..dim];
        const d = dst[t * dim ..][0..dim];
        var v_sum: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 7 < dim) : (i += 8) {
            const xv: V8 = s[i..][0..8].*;
            v_sum = @mulAdd(V8, xv, xv, v_sum);
        }
        var ss: f32 = @reduce(.Add, v_sum);
        while (i < dim) : (i += 1) ss = @mulAdd(f32, s[i], s[i], ss);
        const inv_rms: f32 = 1.0 / @sqrt(ss * inv_d + eps);
        const v_inv: V8 = @splat(inv_rms);
        i = 0;
        while (i + 7 < dim) : (i += 8) {
            const xv: V8 = s[i..][0..8].*;
            const wv: V8 = weight[i..][0..8].*;
            d[i..][0..8].* = xv * v_inv * wv;
        }
        while (i < dim) : (i += 1) d[i] = s[i] * inv_rms * weight[i];
    }
}

fn zapMatMul(
    allocator: std.mem.Allocator,
    w: WeightMatrix,
    pool: ?*kernels.ThreadPool,
    y_out: []f32,
    x_mat: []const f32,
    n_tokens: usize,
    bias: ?[]const f32,
) !void {
    if (w.needsPacked() and n_tokens >= 4) {
        const n_blocks = w.in_dim / 32;
        const n_groups = (n_tokens + 3) / 4;
        const packed_act = try allocator.alloc(kernels.PackedAct4, n_groups * n_blocks);
        defer allocator.free(packed_act);
        kernels.quantizeMatrixPacked4(x_mat.ptr, packed_act.ptr, n_tokens, w.in_dim);
        w.matMul(pool, y_out, x_mat, packed_act, n_tokens, bias);
    } else {
        w.matMul(pool, y_out, x_mat, null, n_tokens, bias);
    }
}

fn applyZapRopeInterleaved(
    qk: []f32,
    t_len: usize,
    n_heads: usize,
    qdim: usize,
    cos_tab: []const f32,
    sin_tab: []const f32,
) void {
    const half = qdim / 2;
    const stride_t = 2 * n_heads * qdim;
    for (0..t_len) |t| {
        const c_row = cos_tab[t * half ..][0..half];
        const s_row = sin_tab[t * half ..][0..half];
        const row = qk[t * stride_t ..][0..stride_t];
        for (0..2 * n_heads) |h| {
            const head = row[h * qdim ..][0..qdim];
            for (0..half) |i| {
                const x0 = head[2 * i];
                const x1 = head[2 * i + 1];
                const c = c_row[i];
                const s = s_row[i];
                head[2 * i] = x0 * c - x1 * s;
                head[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

fn forwardZapformerEncoder(
    allocator: std.mem.Allocator,
    mel_data: []const f32,
    t_mel: usize,
    hp: GigaamHParams,
    fe: ZapformerFrontendWeights,
    stages: []const ZapformerStageWeights,
    pool: ?*kernels.ThreadPool,
) !struct { data: []f32, t_enc: usize } {
    const n_mels: usize = hp.n_mels;
    const d_model: usize = hp.d_model;
    const c0: usize = hp.zap_frontend_channels[0];
    const c1: usize = hp.zap_frontend_channels[1];
    const c2: usize = hp.zap_frontend_channels[2];

    // 1. Frontend: 3x Conv2d + ConvNeXt + Linear -> [t_enc, d_model]
    const conv0 = try zapConv2d3x3(
        allocator,
        mel_data,
        1,
        t_mel,
        n_mels,
        fe.conv0_w,
        fe.conv0_b,
        c0,
        1,
        1,
        if (hp.zap_causal_frontend) 2 else 1,
        if (hp.zap_causal_frontend) 0 else 1,
        1,
        1,
        true,
    );
    defer allocator.free(conv0.data);
    if (conv0.h_out == 0 or conv0.w_out == 0) return .{ .data = try allocator.alloc(f32, 0), .t_enc = 0 };

    const conv1 = try zapConv2d3x3(
        allocator,
        conv0.data,
        c0,
        conv0.h_out,
        conv0.w_out,
        fe.conv1_w,
        fe.conv1_b,
        c1,
        2,
        2,
        1,
        1,
        0,
        0,
        true,
    );
    defer allocator.free(conv1.data);
    if (conv1.h_out == 0 or conv1.w_out == 0) return .{ .data = try allocator.alloc(f32, 0), .t_enc = 0 };

    const conv2 = try zapConv2d3x3(
        allocator,
        conv1.data,
        c1,
        conv1.h_out,
        conv1.w_out,
        fe.conv2_w,
        fe.conv2_b,
        c2,
        2,
        2,
        1,
        1,
        0,
        0,
        true,
    );
    defer allocator.free(conv2.data);
    if (conv2.h_out == 0 or conv2.w_out == 0) return .{ .data = try allocator.alloc(f32, 0), .t_enc = 0 };

    const t_orig = conv2.h_out;
    const w_out = conv2.w_out;

    // ConvNeXt: dw 3x3 + pw1 1x1 + SiLU + pw2 1x1 + residual
    const dw_out = try allocator.alloc(f32, c2 * t_orig * w_out);
    defer allocator.free(dw_out);
    {
        const pt_i: isize = if (hp.zap_causal_frontend) 2 else 1;
        const h_i: isize = @intCast(t_orig);
        const w_i: isize = @intCast(w_out);
        for (0..c2) |c| {
            const b = fe.cn_dw_b[c];
            const w_off = c * 9;
            const ch_off = c * t_orig * w_out;
            for (0..t_orig) |oh| {
                const ih_base: isize = @as(isize, @intCast(oh)) - pt_i;
                for (0..w_out) |ow| {
                    const iw_base: isize = @as(isize, @intCast(ow)) - 1;
                    var acc: f32 = b;
                    for (0..3) |kh| {
                        const ih = ih_base + @as(isize, @intCast(kh));
                        if (ih < 0 or ih >= h_i) continue;
                        const row_off = ch_off + @as(usize, @intCast(ih)) * w_out;
                        for (0..3) |kw| {
                            const iw = iw_base + @as(isize, @intCast(kw));
                            if (iw < 0 or iw >= w_i) continue;
                            acc = @mulAdd(f32, conv2.data[row_off + @as(usize, @intCast(iw))], fe.cn_dw_w[w_off + kh * 3 + kw], acc);
                        }
                    }
                    dw_out[ch_off + oh * w_out + ow] = acc;
                }
            }
        }
    }

    // Flatten [c2, t_orig, w_out] -> [t_orig, c2 * w_out] after pw1+silu+pw2+res
    const flat_dim = c2 * w_out;
    const flat = try allocator.alloc(f32, t_orig * flat_dim);
    defer allocator.free(flat);
    const cn_mid = fe.cn_mid_ch;
    const mid_buf = try allocator.alloc(f32, cn_mid);
    defer allocator.free(mid_buf);
    const pix_in = try allocator.alloc(f32, c2);
    defer allocator.free(pix_in);

    for (0..t_orig) |oh| {
        for (0..w_out) |ow| {
            for (0..c2) |c| pix_in[c] = dw_out[(c * t_orig + oh) * w_out + ow];
            for (0..cn_mid) |m| {
                const w_row = fe.cn_pw1_w[m * c2 ..][0..c2];
                mid_buf[m] = silu(fe.cn_pw1_b[m] + kernels.dotF32(w_row, pix_in));
            }
            for (0..c2) |c| {
                const w_row = fe.cn_pw2_w[c * cn_mid ..][0..cn_mid];
                const y_val = fe.cn_pw2_b[c] + kernels.dotF32(w_row, mid_buf);
                flat[oh * flat_dim + c * w_out + ow] = conv2.data[(c * t_orig + oh) * w_out + ow] + y_val;
            }
        }
    }

    const max_ds: usize = hp.zap_max_downsampling;
    const pad_t: usize = if (t_orig % max_ds == 0) 0 else (max_ds - (t_orig % max_ds));
    const t_pad: usize = t_orig + pad_t;

    const x_main = try allocator.alloc(f32, t_pad * d_model);
    errdefer allocator.free(x_main);
    @memset(x_main, 0.0);
    try zapMatMul(allocator, fe.out_w, pool, x_main[0 .. t_orig * d_model], flat, t_orig, fe.out_b);

    // Precompute interleaved RoPE cos/sin tables for 0..t_pad (qdim is shared across stages)
    const rope_qdim: usize = hp.zap_stages[0].qdim;
    const half_qdim: usize = rope_qdim / 2;
    const cos_tab = try allocator.alloc(f32, t_pad * half_qdim);
    defer allocator.free(cos_tab);
    const sin_tab = try allocator.alloc(f32, t_pad * half_qdim);
    defer allocator.free(sin_tab);
    for (0..half_qdim) |i| {
        const inv_freq: f32 = 1.0 / std.math.pow(f32, hp.zap_rope_base, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rope_qdim)));
        for (0..t_pad) |t| {
            const angle = @as(f32, @floatFromInt(t)) * inv_freq;
            cos_tab[t * half_qdim + i] = @floatCast(@as(f16, @floatCast(@cos(angle))));
            sin_tab[t * half_qdim + i] = @floatCast(@as(f16, @floatCast(@sin(angle))));
        }
    }

    // 2. Stages
    for (0..hp.zap_n_stages) |s| {
        const scfg = hp.zap_stages[s];
        const sw = stages[s];
        const ds: usize = scfg.downsampling;
        const t_s: usize = t_pad / ds;
        const in_dim: usize = d_model * ds;
        const dim: usize = scfg.dim;
        const ff_dim: usize = dim * scfg.ff_mult;
        const n_heads: usize = scfg.n_heads;
        const qdim: usize = scfg.qdim;
        const vdim: usize = scfg.vdim;
        const dq: usize = n_heads * qdim;
        const dv: usize = n_heads * vdim;
        const t_valid: usize = if (ds == 1) t_orig else t_s;

        if (ds > 1 and pad_t > 0) {
            @memset(x_main[t_orig * d_model .. t_pad * d_model], 0.0);
        }

        const stack_res = try allocator.dupe(f32, x_main);
        defer allocator.free(stack_res);

        const x_s = try allocator.alloc(f32, t_s * dim);
        defer allocator.free(x_s);
        try zapMatMul(allocator, sw.proj_w, pool, x_s, x_main, t_s, null);

        const bypass = try allocator.alloc(f32, t_s * dim);
        defer allocator.free(bypass);
        const r0 = scfg.residual_scales[0];
        const in_sc = scfg.input_scale;
        for (0..t_s * dim) |i| {
            const v = x_s[i];
            bypass[i] = v * r0;
            x_s[i] = v * in_sc;
        }

        // Reusable per-stage scratch buffers
        const res_buf = try allocator.alloc(f32, t_s * dim);
        defer allocator.free(res_buf);
        const ff_buf = try allocator.alloc(f32, t_s * ff_dim);
        defer allocator.free(ff_buf);
        const tmp_d = try allocator.alloc(f32, t_s * dim);
        defer allocator.free(tmp_d);
        const qk_buf = try allocator.alloc(f32, t_s * 2 * dq);
        defer allocator.free(qk_buf);
        const vg_buf = try allocator.alloc(f32, t_s * 3 * dv);
        defer allocator.free(vg_buf);
        const attn_v = try allocator.alloc(f32, t_s * dv);
        defer allocator.free(attn_v);
        const attn_o = try allocator.alloc(f32, t_s * dv);
        defer allocator.free(attn_o);
        const scores = try allocator.alloc(f32, t_s);
        defer allocator.free(scores);

        const conv_buf: ?[]f32 = if (scfg.conv_kernel > 0) try allocator.alloc(f32, t_s * 2 * dim) else null;
        defer if (conv_buf) |b| allocator.free(b);
        const conv_mean: ?[]f32 = if (scfg.conv_kernel > 0) try allocator.alloc(f32, dim) else null;
        defer if (conv_mean) |b| allocator.free(b);

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(qdim)));

        for (0..scfg.n_layers) |l| {
            const lw = sw.layers[l];
            @memcpy(res_buf, x_s);

            // FF1: x += ff1.out(silu(ff1.in(x)))
            try zapMatMul(allocator, lw.ff1_in_w, pool, ff_buf, x_s, t_s, lw.ff1_in_b);
            for (ff_buf) |*v| v.* = silu(v.*);
            try zapMatMul(allocator, lw.ff1_out_w, pool, tmp_d, ff_buf, t_s, lw.ff1_out_b);
            for (x_s, tmp_d) |*dst, d| dst.* += d;

            // Attn: qk from res_buf (pre-FF1), vg from x_s (post-FF1)
            zapRmsNormRows(tmp_d, res_buf, lw.attn_in_norm_w, t_s, dim, 1e-6);
            try zapMatMul(allocator, lw.attn_qk_in_w, pool, qk_buf, tmp_d, t_s, lw.attn_qk_in_b);
            applyZapRopeInterleaved(qk_buf, t_s, n_heads, qdim, cos_tab, sin_tab);

            try zapMatMul(allocator, lw.attn_vg_in_w, pool, vg_buf, x_s, t_s, lw.attn_vg_in_b);
            for (0..t_s) |t| {
                const vg_row = vg_buf[t * 3 * dv ..][0 .. 3 * dv];
                const v_row = attn_v[t * dv ..][0..dv];
                for (0..dv) |j| {
                    v_row[j] = vg_row[j] * sigmoid(vg_row[dv + j]);
                }
            }

            // Multi-head SDPA
            for (0..n_heads) |h| {
                for (0..t_s) |tq| {
                    const q_vec = qk_buf[tq * 2 * dq + h * qdim ..][0..qdim];
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..t_valid) |tk| {
                        const k_vec = qk_buf[tk * 2 * dq + dq + h * qdim ..][0..qdim];
                        const sc = kernels.dotF32(q_vec, k_vec) * attn_scale;
                        scores[tk] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    var sum_exp: f32 = 0.0;
                    for (0..t_valid) |tk| {
                        const e = @exp(scores[tk] - max_s);
                        scores[tk] = e;
                        sum_exp += e;
                    }
                    const inv_sum = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
                    const o_vec = attn_o[tq * dv + h * vdim ..][0..vdim];
                    @memset(o_vec, 0.0);
                    for (0..t_valid) |tk| {
                        const p = scores[tk] * inv_sum;
                        const v_vec = attn_v[tk * dv + h * vdim ..][0..vdim];
                        for (0..vdim) |j| o_vec[j] = @mulAdd(f32, p, v_vec[j], o_vec[j]);
                    }
                }
            }

            // Gate output and project
            for (0..t_s) |t| {
                const g_out = vg_buf[t * 3 * dv + 2 * dv ..][0..dv];
                const o_row = attn_o[t * dv ..][0..dv];
                for (0..dv) |j| o_row[j] *= sigmoid(g_out[j]);
            }
            try zapMatMul(allocator, lw.attn_out_w, pool, tmp_d, attn_o, t_s, lw.attn_out_b);
            for (x_s, tmp_d) |*dst, d| dst.* += d;

            // Optional Conv + FF2
            if (scfg.conv_kernel > 0) {
                const k: usize = scfg.conv_kernel;
                const half_k: isize = @intCast((k - 1) / 2);
                const cg = conv_buf.?;
                const mean = conv_mean.?;

                try zapMatMul(allocator, lw.conv_in_w.?, pool, cg, x_s, t_s, lw.conv_in_b.?);
                if (t_valid < t_s) {
                    for (t_valid..t_s) |t| @memset(cg[t * 2 * dim .. t * 2 * dim + dim], 0.0);
                }

                @memset(mean, 0.0);
                for (0..t_valid) |t| {
                    const cx = cg[t * 2 * dim ..][0..dim];
                    for (0..dim) |d| mean[d] += cx[d];
                }
                const inv_tv: f32 = 1.0 / @as(f32, @floatFromInt(@max(t_valid, 1)));
                const wm = lw.conv_weighted_mean_w.?;
                for (0..dim) |d| mean[d] = (mean[d] * inv_tv) * wm[d];

                const dw_w = lw.conv_dw_w.?;
                const dw_b = lw.conv_dw_b.?;
                const t_s_i: isize = @intCast(t_s);
                for (0..t_s) |t| {
                    const out_row = tmp_d[t * dim ..][0..dim];
                    const gate_row = cg[t * 2 * dim + dim ..][0..dim];
                    for (0..dim) |d| {
                        var acc: f32 = dw_b[d] + mean[d];
                        const w_off = d * k;
                        for (0..k) |ki| {
                            const ti = @as(isize, @intCast(t)) + @as(isize, @intCast(ki)) - half_k;
                            if (ti >= 0 and ti < t_s_i) {
                                acc = @mulAdd(f32, cg[@as(usize, @intCast(ti)) * 2 * dim + d], dw_w[w_off + ki], acc);
                            }
                        }
                        out_row[d] = silu(acc * sigmoid(gate_row[d]));
                    }
                }
                try zapMatMul(allocator, lw.conv_out_w.?, pool, ff_buf[0 .. t_s * dim], tmp_d, t_s, lw.conv_out_b.?);
                for (x_s, ff_buf[0 .. t_s * dim]) |*dst, d| dst.* += d;

                // FF2
                try zapMatMul(allocator, lw.ff2_in_w.?, pool, ff_buf, x_s, t_s, lw.ff2_in_b.?);
                for (ff_buf) |*v| v.* = silu(v.*);
                try zapMatMul(allocator, lw.ff2_out_w.?, pool, tmp_d, ff_buf, t_s, lw.ff2_out_b.?);
                for (x_s, tmp_d) |*dst, d| dst.* += d;
            }

            // Blended residual + RMSNorm
            for (0..t_s * dim) |i| {
                tmp_d[i] = res_buf[i] + 0.25 * (x_s[i] - res_buf[i]);
            }
            zapRmsNormRows(x_s, tmp_d, lw.out_norm_w, t_s, dim, 1e-6);

            const rs = scfg.residual_scales[l + 1];
            for (0..t_s * dim) |i| {
                bypass[i] = @mulAdd(f32, x_s[i], rs, bypass[i]);
            }
        }

        // Stage output projection + stack residual
        try zapMatMul(allocator, sw.proj_out_w, pool, x_main[0 .. t_s * in_dim], bypass, t_s, null);
        for (0..t_s * in_dim) |i| x_main[i] += stack_res[i];
    }

    // 3. Trim to t_orig and apply final RMSNorm with scalar scale & eps^2
    const out = try allocator.alloc(f32, t_orig * d_model);
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(d_model));
    const eps2: f32 = hp.zap_out_norm_eps * hp.zap_out_norm_eps;
    const scale: f32 = hp.zap_out_norm_scale;
    for (0..t_orig) |t| {
        const src = x_main[t * d_model ..][0..d_model];
        const dst = out[t * d_model ..][0..d_model];
        var ss: f32 = 0.0;
        for (src) |v| ss = @mulAdd(f32, v, v, ss);
        const mult = scale / @sqrt(ss * inv_d + eps2);
        for (dst, src) |*d, s| d.* = s * mult;
    }
    allocator.free(x_main);

    return .{ .data = out, .t_enc = t_orig };
}

fn dequantTensorToF32(allocator: std.mem.Allocator, tv: gguf.TensorView) ![]f32 {
    switch (tv.dtype) {
        .f32, .f16 => return tv.copyToF32(allocator),
        .q8_0 => {
            const ne = try tv.numElements();
            if (ne % 32 != 0) return error.InvalidShape;
            const n_blocks = ne / 32;
            const out = try allocator.alloc(f32, ne);
            const blocks = tv.asQ8_0Ptr();
            for (0..n_blocks) |b| {
                const d: f32 = @floatCast(blocks[b].d);
                for (0..32) |j| {
                    out[b * 32 + j] = d * @as(f32, @floatFromInt(blocks[b].qs[j]));
                }
            }
            return out;
        },
        else => return error.UnsupportedDtype,
    }
}

fn readGgufI32Array(bytes: []const u8, target_key: []const u8, out: []i32) usize {
    return readGgufNumericArray(i32, 5, bytes, target_key, out);
}

fn readGgufF32Array(bytes: []const u8, target_key: []const u8, out: []f32) usize {
    return readGgufNumericArray(f32, 6, bytes, target_key, out);
}

fn readGgufNumericArray(comptime T: type, comptime expected_et: u32, bytes: []const u8, target_key: []const u8, out: []T) usize {
    if (bytes.len < 24) return 0;
    var pos: usize = 16; // skip magic(4), version(4), n_tensors(8)
    const n_kv = std.mem.readInt(u64, bytes[pos..][0..8], .little);
    pos += 8;

    var i: u64 = 0;
    while (i < n_kv) : (i += 1) {
        if (pos + 8 > bytes.len) return 0;
        const klen: usize = @intCast(std.mem.readInt(u64, bytes[pos..][0..8], .little));
        pos += 8;
        if (pos + klen + 4 > bytes.len) return 0;
        const key = bytes[pos .. pos + klen];
        pos += klen;
        const vtype = std.mem.readInt(u32, bytes[pos..][0..4], .little);
        pos += 4;

        if (vtype == 9 and std.mem.eql(u8, key, target_key)) {
            if (pos + 12 > bytes.len) return 0;
            const et = std.mem.readInt(u32, bytes[pos..][0..4], .little);
            const len: usize = @intCast(std.mem.readInt(u64, bytes[pos + 4 ..][0..8], .little));
            pos += 12;
            if (et != expected_et) return 0;
            const n = @min(len, out.len);
            if (pos + n * 4 > bytes.len) return 0;
            for (0..n) |j| {
                const bits = std.mem.readInt(u32, bytes[pos + j * 4 ..][0..4], .little);
                out[j] = @bitCast(bits);
            }
            return n;
        }
        pos = skipGgufVal(bytes, pos, vtype) orelse return 0;
    }
    return 0;
}

fn skipGgufVal(bytes: []const u8, start: usize, vtype: u32) ?usize {
    var pos = start;
    switch (vtype) {
        0, 1, 7 => pos += 1,
        2, 3 => pos += 2,
        4, 5, 6 => pos += 4,
        10, 11, 12 => pos += 8,
        8 => {
            if (pos + 8 > bytes.len) return null;
            const l: usize = @intCast(std.mem.readInt(u64, bytes[pos..][0..8], .little));
            pos += 8 + l;
        },
        9 => {
            if (pos + 12 > bytes.len) return null;
            const et = std.mem.readInt(u32, bytes[pos..][0..4], .little);
            const len = std.mem.readInt(u64, bytes[pos + 4 ..][0..8], .little);
            pos += 12;
            const fixed: usize = switch (et) {
                0, 1, 7 => 1,
                2, 3 => 2,
                4, 5, 6 => 4,
                10, 11, 12 => 8,
                else => 0,
            };
            if (fixed > 0) {
                pos += @as(usize, @intCast(len)) * fixed;
            } else {
                var j: u64 = 0;
                while (j < len) : (j += 1) {
                    pos = skipGgufVal(bytes, pos, et) orelse return null;
                }
            }
        },
        else => return null,
    }
    return if (pos <= bytes.len) pos else null;
}

fn loadZapLayerF32(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    list: *std.ArrayList([]f32),
    buf: []u8,
    stage_idx: usize,
    layer_idx: usize,
    suffix: []const u8,
    expected_len: usize,
) ![]const f32 {
    const name = std.fmt.bufPrint(buf, "enc.stages.{d}.layers.{d}.{s}", .{ stage_idx, layer_idx, suffix }) catch unreachable;
    return loadF32Alloc(allocator, g, list, name, expected_len);
}

fn loadZapLayerMat(
    g: *const gguf.GenericGguf,
    buf: []u8,
    stage_idx: usize,
    layer_idx: usize,
    suffix: []const u8,
    out_dim: usize,
    in_dim: usize,
) !WeightMatrix {
    const name = std.fmt.bufPrint(buf, "enc.stages.{d}.layers.{d}.{s}", .{ stage_idx, layer_idx, suffix }) catch unreachable;
    const tv = try g.requireTensor(name);
    return WeightMatrix.fromTensorView(tv, out_dim, in_dim);
}

fn loadF32Alloc(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    list: *std.ArrayList([]f32),
    name: []const u8,
    expected_len: usize,
) ![]const f32 {
    const tv = try g.requireTensor(name);
    const buf = try dequantTensorToF32(allocator, tv);
    errdefer allocator.free(buf);
    if (buf.len != expected_len) return error.InvalidShape;
    try list.append(allocator, buf);
    return buf;
}

fn loadOptF32Alloc(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    list: *std.ArrayList([]f32),
    name: []const u8,
    expected_len: usize,
) !?[]const f32 {
    const tv = g.getTensor(name) orelse return null;
    const buf = try dequantTensorToF32(allocator, tv);
    errdefer allocator.free(buf);
    if (buf.len != expected_len) return error.InvalidShape;
    try list.append(allocator, buf);
    return buf;
}

fn loadLayerF32(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    list: *std.ArrayList([]f32),
    buf: []u8,
    layer_idx: usize,
    suffix: []const u8,
    expected_len: usize,
) ![]const f32 {
    const name = std.fmt.bufPrint(buf, "enc.layers.{d}.{s}", .{ layer_idx, suffix }) catch unreachable;
    return loadF32Alloc(allocator, g, list, name, expected_len);
}

fn loadLayerOptF32(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    list: *std.ArrayList([]f32),
    buf: []u8,
    layer_idx: usize,
    suffix: []const u8,
    expected_len: usize,
) !?[]const f32 {
    const name = std.fmt.bufPrint(buf, "enc.layers.{d}.{s}", .{ layer_idx, suffix }) catch unreachable;
    return loadOptF32Alloc(allocator, g, list, name, expected_len);
}

fn loadLayerMat(
    g: *const gguf.GenericGguf,
    buf: []u8,
    layer_idx: usize,
    suffix: []const u8,
    out_dim: usize,
    in_dim: usize,
) !WeightMatrix {
    const name = std.fmt.bufPrint(buf, "enc.layers.{d}.{s}", .{ layer_idx, suffix }) catch unreachable;
    const tv = try g.requireTensor(name);
    return WeightMatrix.fromTensorView(tv, out_dim, in_dim);
}

// ============================================================================
// 6. Unit Tests (Synthetic Tiny GigaAM GGUF v3: RNN-T, CTC, Determinism)
// ============================================================================

const TestGgufBuilder = struct {
    allocator: std.mem.Allocator,
    kv_buf: std.ArrayList(u8) = .empty,
    kv_count: u64 = 0,
    tensors: std.ArrayList(TensorEntry) = .empty,
    data_buf: std.ArrayList(u8) = .empty,

    const TensorEntry = struct {
        name: []const u8,
        dims: [4]u64,
        n_dims: u32,
        offset: u64,
    };

    fn deinit(self: *TestGgufBuilder) void {
        self.kv_buf.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.data_buf.deinit(self.allocator);
    }

    fn writeStr(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
        var len_bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_bytes, s.len, .little);
        try buf.appendSlice(allocator, &len_bytes);
        try buf.appendSlice(allocator, s);
    }

    fn writeU32(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u32) !void {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, v, .little);
        try buf.appendSlice(allocator, &b);
    }

    fn writeU64(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u64) !void {
        var b: [8]u8 = undefined;
        std.mem.writeInt(u64, &b, v, .little);
        try buf.appendSlice(allocator, &b);
    }

    fn addKvU32(self: *TestGgufBuilder, key: []const u8, val: u32) !void {
        try writeStr(&self.kv_buf, self.allocator, key);
        try writeU32(&self.kv_buf, self.allocator, 4); // u32
        try writeU32(&self.kv_buf, self.allocator, val);
        self.kv_count += 1;
    }

    fn addKvString(self: *TestGgufBuilder, key: []const u8, val: []const u8) !void {
        try writeStr(&self.kv_buf, self.allocator, key);
        try writeU32(&self.kv_buf, self.allocator, 8); // string
        try writeStr(&self.kv_buf, self.allocator, val);
        self.kv_count += 1;
    }

    fn addKvStringArray(self: *TestGgufBuilder, key: []const u8, items: []const []const u8) !void {
        try writeStr(&self.kv_buf, self.allocator, key);
        try writeU32(&self.kv_buf, self.allocator, 9); // array
        try writeU32(&self.kv_buf, self.allocator, 8); // elem type = string
        try writeU64(&self.kv_buf, self.allocator, items.len);
        for (items) |s| {
            try writeStr(&self.kv_buf, self.allocator, s);
        }
        self.kv_count += 1;
    }

    fn addF32Tensor(self: *TestGgufBuilder, name: []const u8, dims: []const u64, values: []const f32) !void {
        // Align data_buf to 32 bytes
        while (self.data_buf.items.len % 32 != 0) {
            try self.data_buf.append(self.allocator, 0);
        }
        const off: u64 = self.data_buf.items.len;
        const raw_bytes = std.mem.sliceAsBytes(values);
        try self.data_buf.appendSlice(self.allocator, raw_bytes);

        var d4: [4]u64 = .{ 1, 1, 1, 1 };
        for (dims, 0..) |d, i| d4[i] = d;
        try self.tensors.append(self.allocator, .{
            .name = name,
            .dims = d4,
            .n_dims = @intCast(dims.len),
            .offset = off,
        });
    }

    fn finish(self: *TestGgufBuilder) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "GGUF");
        try writeU32(&out, self.allocator, 3); // v3
        try writeU64(&out, self.allocator, self.tensors.items.len);
        try writeU64(&out, self.allocator, self.kv_count);
        try out.appendSlice(self.allocator, self.kv_buf.items);

        for (self.tensors.items) |t| {
            try writeStr(&out, self.allocator, t.name);
            try writeU32(&out, self.allocator, t.n_dims);
            for (0..t.n_dims) |i| {
                try writeU64(&out, self.allocator, t.dims[i]);
            }
            try writeU32(&out, self.allocator, 0); // GgmlType.f32
            try writeU64(&out, self.allocator, t.offset);
        }

        while (out.items.len % 32 != 0) {
            try out.append(self.allocator, 0);
        }
        try out.appendSlice(self.allocator, self.data_buf.items);
        return try out.toOwnedSlice(self.allocator);
    }
};

fn buildSyntheticGigaamGguf(
    allocator: std.mem.Allocator,
    head_kind: HeadKind,
    arch: []const u8,
) ![]u8 {
    var b = TestGgufBuilder{ .allocator = allocator };
    defer b.deinit();

    const d_model: u32 = 16;
    const n_layers: u32 = 1;
    const n_heads: u32 = 2;
    const d_ff: u32 = 32;
    const conv_k: u32 = 3;
    const subs_k: u32 = 5;
    const n_mels: u32 = 8;
    const n_fft: u32 = 320;
    const n_bins: usize = n_fft / 2 + 1;
    const pred_h: u32 = 16;
    const joint_h: u32 = 16;
    const vocab: u32 = 9; // 8 tokens + blank(8)
    const n_classes: u32 = 9;

    try b.addKvString("general.architecture", arch);
    try b.addKvU32("gigaam.encoder.n_layers", n_layers);
    try b.addKvU32("gigaam.encoder.d_model", d_model);
    try b.addKvU32("gigaam.encoder.n_heads", n_heads);
    try b.addKvU32("gigaam.encoder.d_ff", d_ff);
    try b.addKvU32("gigaam.encoder.conv_kernel", conv_k);
    try b.addKvU32("gigaam.encoder.feat_in", n_mels);
    try b.addKvU32("gigaam.encoder.subs_kernel_size", subs_k);
    try b.addKvString("gigaam.head_kind", if (head_kind == .rnnt) "rnnt" else "ctc");
    try b.addKvU32("gigaam.predictor.hidden", pred_h);
    try b.addKvU32("gigaam.predictor.n_layers", 1);
    try b.addKvU32("gigaam.predictor.vocab", vocab);
    try b.addKvU32("gigaam.joint.hidden", joint_h);
    try b.addKvU32("gigaam.joint.n_classes", n_classes);
    try b.addKvU32("gigaam.rnnt.max_symbols", 4);
    try b.addKvU32("gigaam.ctc.n_classes", n_classes);
    try b.addKvU32("gigaam.frontend.n_mels", n_mels);
    try b.addKvU32("gigaam.frontend.n_fft", n_fft);
    try b.addKvU32("gigaam.frontend.win_length", n_fft);
    try b.addKvU32("gigaam.frontend.hop_length", 160);

    const sp_tokens = [_][]const u8{
        "\xe2\x96\x81при",
        "вет",
        "\xe2\x96\x81мир",
        "а",
        "б",
        "в",
        "г",
        "д",
        "<blk>",
    };
    try b.addKvStringArray("tokenizer.ggml.tokens", &sp_tokens);

    // Frontend mel filterbank [8, 161] & Hann window [320]
    const mel_fb = try allocator.alloc(f32, n_mels * n_bins);
    defer allocator.free(mel_fb);
    @memset(mel_fb, 0.0);
    for (0..n_mels) |m| {
        const bin_start = m * 16 + 1;
        for (0..16) |k| {
            mel_fb[m * n_bins + bin_start + k] = 0.0625;
        }
    }
    try b.addF32Tensor("frontend.mel_filterbank", &.{ n_bins, n_mels }, mel_fb);

    const win = try allocator.alloc(f32, n_fft);
    defer allocator.free(win);
    for (0..n_fft) |i| {
        const x = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_fft));
        win[i] = @floatCast(0.5 * (1.0 - @cos(x)));
    }
    try b.addF32Tensor("frontend.window", &.{n_fft}, win);

    // Helper buffers
    const ones_d = try allocator.alloc(f32, d_model);
    defer allocator.free(ones_d);
    @memset(ones_d, 1.0);
    const zeros_d = try allocator.alloc(f32, d_model);
    defer allocator.free(zeros_d);
    @memset(zeros_d, 0.0);

    // Pre-encode Conv1d
    const c0_w = try allocator.alloc(f32, d_model * n_mels * subs_k);
    defer allocator.free(c0_w);
    for (c0_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.15;
    try b.addF32Tensor("pre_encode.conv0.weight", &.{ subs_k, n_mels, d_model }, c0_w);
    try b.addF32Tensor("pre_encode.conv0.bias", &.{d_model}, zeros_d);

    const c2_w = try allocator.alloc(f32, d_model * d_model * subs_k);
    defer allocator.free(c2_w);
    for (c2_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.17) * 0.12;
    try b.addF32Tensor("pre_encode.conv2.weight", &.{ subs_k, d_model, d_model }, c2_w);
    try b.addF32Tensor("pre_encode.conv2.bias", &.{d_model}, zeros_d);

    // Conformer layer 0
    const w_fd = try allocator.alloc(f32, d_ff * d_model);
    defer allocator.free(w_fd);
    for (w_fd, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.11) * 0.1;

    const w_df = try allocator.alloc(f32, d_model * d_ff);
    defer allocator.free(w_df);
    for (w_df, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.19) * 0.1;

    const w_dd = try allocator.alloc(f32, d_model * d_model);
    defer allocator.free(w_dd);
    for (w_dd, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.23) * 0.1;

    const w_2dd = try allocator.alloc(f32, 2 * d_model * d_model);
    defer allocator.free(w_2dd);
    for (w_2dd, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.09) * 0.1;

    const w_dw = try allocator.alloc(f32, d_model * conv_k);
    defer allocator.free(w_dw);
    for (w_dw, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.31) * 0.2;

    try b.addF32Tensor("enc.layers.0.norm_ff1.weight", &.{d_model}, ones_d);
    try b.addF32Tensor("enc.layers.0.norm_ff1.bias", &.{d_model}, zeros_d);
    try b.addF32Tensor("enc.layers.0.ff1.lin1.weight", &.{ d_model, d_ff }, w_fd);
    try b.addF32Tensor("enc.layers.0.ff1.lin2.weight", &.{ d_ff, d_model }, w_df);

    try b.addF32Tensor("enc.layers.0.norm_attn.weight", &.{d_model}, ones_d);
    try b.addF32Tensor("enc.layers.0.norm_attn.bias", &.{d_model}, zeros_d);
    try b.addF32Tensor("enc.layers.0.attn.q.weight", &.{ d_model, d_model }, w_dd);
    try b.addF32Tensor("enc.layers.0.attn.k.weight", &.{ d_model, d_model }, w_dd);
    try b.addF32Tensor("enc.layers.0.attn.v.weight", &.{ d_model, d_model }, w_dd);
    try b.addF32Tensor("enc.layers.0.attn.out.weight", &.{ d_model, d_model }, w_dd);

    try b.addF32Tensor("enc.layers.0.norm_conv.weight", &.{d_model}, ones_d);
    try b.addF32Tensor("enc.layers.0.norm_conv.bias", &.{d_model}, zeros_d);
    try b.addF32Tensor("enc.layers.0.conv.pw1.weight", &.{ d_model, 2 * d_model }, w_2dd);
    try b.addF32Tensor("enc.layers.0.conv.dw.weight", &.{ conv_k, d_model }, w_dw);
    try b.addF32Tensor("enc.layers.0.conv.ln.weight", &.{d_model}, ones_d);
    try b.addF32Tensor("enc.layers.0.conv.ln.bias", &.{d_model}, zeros_d);
    try b.addF32Tensor("enc.layers.0.conv.pw2.weight", &.{ d_model, d_model }, w_dd);

    try b.addF32Tensor("enc.layers.0.norm_ff2.weight", &.{d_model}, ones_d);
    try b.addF32Tensor("enc.layers.0.norm_ff2.bias", &.{d_model}, zeros_d);
    try b.addF32Tensor("enc.layers.0.ff2.lin1.weight", &.{ d_model, d_ff }, w_fd);
    try b.addF32Tensor("enc.layers.0.ff2.lin2.weight", &.{ d_ff, d_model }, w_df);

    try b.addF32Tensor("enc.layers.0.norm_out.weight", &.{d_model}, ones_d);
    try b.addF32Tensor("enc.layers.0.norm_out.bias", &.{d_model}, zeros_d);

    if (head_kind == .rnnt) {
        const pred_embed = try allocator.alloc(f32, vocab * pred_h);
        defer allocator.free(pred_embed);
        for (pred_embed, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.17) * 0.2;
        try b.addF32Tensor("pred.embed", &.{ pred_h, vocab }, pred_embed);

        const lstm_w = try allocator.alloc(f32, 4 * pred_h * pred_h);
        defer allocator.free(lstm_w);
        for (lstm_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.13) * 0.1;
        try b.addF32Tensor("pred.lstm.0.w_ih", &.{ pred_h, 4 * pred_h }, lstm_w);
        try b.addF32Tensor("pred.lstm.0.w_hh", &.{ pred_h, 4 * pred_h }, lstm_w);

        const lstm_b = try allocator.alloc(f32, 4 * pred_h);
        defer allocator.free(lstm_b);
        @memset(lstm_b, 0.0);
        try b.addF32Tensor("pred.lstm.0.b", &.{4 * pred_h}, lstm_b);

        try b.addF32Tensor("joint.enc.weight", &.{ d_model, joint_h }, w_dd);
        try b.addF32Tensor("joint.pred.weight", &.{ pred_h, joint_h }, w_dd);

        const joint_out_w = try allocator.alloc(f32, n_classes * joint_h);
        defer allocator.free(joint_out_w);
        for (joint_out_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.29) * 0.3;
        try b.addF32Tensor("joint.out.weight", &.{ joint_h, n_classes }, joint_out_w);

        // Bias class 0 slightly positive so at least one non-blank token is emitted
        const joint_out_b = [_]f32{ 0.4, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05 };
        try b.addF32Tensor("joint.out.bias", &.{n_classes}, &joint_out_b);
    } else {
        const ctc_w = try allocator.alloc(f32, n_classes * d_model);
        defer allocator.free(ctc_w);
        for (ctc_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.27) * 0.3;
        try b.addF32Tensor("ctc.weight", &.{ d_model, n_classes }, ctc_w);

        const ctc_b = [_]f32{ 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05 };
        try b.addF32Tensor("ctc.bias", &.{n_classes}, &ctc_b);
    }

    return try b.finish();
}

test "GigaamHParams rejects non-gigaam general.architecture" {
    const allocator = std.testing.allocator;
    const raw = try buildSyntheticGigaamGguf(allocator, .rnnt, "whisper");
    defer allocator.free(raw);

    var g = try gguf.GenericGguf.initFromBytes(allocator, raw);
    defer g.deinit();

    try std.testing.expectError(error.UnsupportedArchitecture, GigaamHParams.fromGguf(&g));
}

test "GigaamModel synthetic tiny RNN-T end-to-end and bitwise 1-thread == 4-thread determinism" {
    const allocator = std.testing.allocator;
    const raw = try buildSyntheticGigaamGguf(allocator, .rnnt, "gigaam");
    defer allocator.free(raw);

    var g = try gguf.GenericGguf.initFromBytes(allocator, raw);
    defer g.deinit();

    // 0.25s of synthetic 16 kHz audio (4000 samples -> 24 mel frames -> 6 encoder frames)
    const pcm = try allocator.alloc(f32, 4000);
    defer allocator.free(pcm);
    for (pcm, 0..) |*s, i| {
        const t = @as(f32, @floatFromInt(i)) / 16000.0;
        s.* = 0.4 * @sin(2.0 * std.math.pi * 440.0 * t) + 0.2 * @cos(2.0 * std.math.pi * 880.0 * t);
    }

    var m1 = try GigaamModel.initFromGenericGguf(allocator, std.testing.io, &g, 1);
    defer m1.deinit();
    var res1 = try m1.transcribe(allocator, pcm, .{});
    defer res1.deinit(allocator);

    try std.testing.expect(res1.tokens.len > 0);
    try std.testing.expectEqual(res1.tokens.len, res1.frames.len);
    for (res1.tokens) |tid| {
        try std.testing.expect(tid < 8);
    }

    var m4 = try GigaamModel.initFromGenericGguf(allocator, std.testing.io, &g, 4);
    defer m4.deinit();
    var res4 = try m4.transcribe(allocator, pcm, .{});
    defer res4.deinit(allocator);

    try std.testing.expectEqualSlices(u32, res1.tokens, res4.tokens);
    try std.testing.expectEqualSlices(u32, res1.frames, res4.frames);
    try std.testing.expectEqualStrings(res1.text, res4.text);
}

test "GigaamModel synthetic tiny CTC end-to-end and bitwise 1-thread == 4-thread determinism" {
    const allocator = std.testing.allocator;
    const raw = try buildSyntheticGigaamGguf(allocator, .ctc, "gigaam");
    defer allocator.free(raw);

    var g = try gguf.GenericGguf.initFromBytes(allocator, raw);
    defer g.deinit();

    const pcm = try allocator.alloc(f32, 4000);
    defer allocator.free(pcm);
    for (pcm, 0..) |*s, i| {
        const t = @as(f32, @floatFromInt(i)) / 16000.0;
        s.* = 0.5 * @sin(2.0 * std.math.pi * 330.0 * t);
    }

    var m1 = try GigaamModel.initFromGenericGguf(allocator, std.testing.io, &g, 1);
    defer m1.deinit();
    var res1 = try m1.transcribe(allocator, pcm, .{});
    defer res1.deinit(allocator);

    try std.testing.expect(res1.tokens.len > 0);
    try std.testing.expectEqual(res1.tokens.len, res1.frames.len);
    for (res1.tokens) |tid| {
        try std.testing.expect(tid < 8);
    }

    var m4 = try GigaamModel.initFromGenericGguf(allocator, std.testing.io, &g, 4);
    defer m4.deinit();
    var res4 = try m4.transcribe(allocator, pcm, .{});
    defer res4.deinit(allocator);

    try std.testing.expectEqualSlices(u32, res1.tokens, res4.tokens);
    try std.testing.expectEqualSlices(u32, res1.frames, res4.frames);
    try std.testing.expectEqualStrings(res1.text, res4.text);
}
