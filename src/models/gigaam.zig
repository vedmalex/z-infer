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
// 1. HeadKind & GigaamHParams
// ============================================================================

pub const HeadKind = enum {
    rnnt,
    ctc,
};

pub const GigaamHParams = struct {
    // Encoder
    n_layers: u32 = 16,
    d_model: u32 = 768,
    n_heads: u32 = 16,
    d_ff: u32 = 3072,
    conv_kernel: u32 = 5,
    feat_in: u32 = 64,
    subs_kernel_size: u32 = 5,

    // Head
    head_kind: HeadKind = .rnnt,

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

    pub fn fromGguf(g: *const gguf.GenericGguf) !GigaamHParams {
        if (g.getString("general.architecture")) |arch| {
            if (!std.mem.eql(u8, arch, "gigaam")) {
                return error.UnsupportedArchitecture;
            }
        }

        const head_kind: HeadKind = blk: {
            if (g.getString("gigaam.head_kind")) |hk| {
                if (std.mem.eql(u8, hk, "rnnt")) break :blk .rnnt;
                if (std.mem.eql(u8, hk, "ctc")) break :blk .ctc;
                return error.UnsupportedHeadKind;
            }
            break :blk .rnnt;
        };

        const hp = GigaamHParams{
            .n_layers = g.getU32("gigaam.encoder.n_layers", 16),
            .d_model = g.getU32("gigaam.encoder.d_model", 768),
            .n_heads = g.getU32("gigaam.encoder.n_heads", 16),
            .d_ff = g.getU32("gigaam.encoder.d_ff", 3072),
            .conv_kernel = g.getU32("gigaam.encoder.conv_kernel", 5),
            .feat_in = g.getU32("gigaam.encoder.feat_in", 64),
            .subs_kernel_size = g.getU32("gigaam.encoder.subs_kernel_size", 5),
            .head_kind = head_kind,
            .pred_hidden = g.getU32("gigaam.predictor.hidden", 320),
            .pred_n_layers = g.getU32("gigaam.predictor.n_layers", 1),
            .pred_vocab = g.getU32("gigaam.predictor.vocab", 257),
            .joint_hidden = g.getU32("gigaam.joint.hidden", 320),
            .joint_n_classes = g.getU32("gigaam.joint.n_classes", 257),
            .rnnt_max_symbols = g.getU32("gigaam.rnnt.max_symbols", 10),
            .ctc_n_classes = g.getU32("gigaam.ctc.n_classes", 257),
            .n_mels = g.getU32("gigaam.frontend.n_mels", 64),
            .n_fft = g.getU32("gigaam.frontend.n_fft", 320),
            .win_length = g.getU32("gigaam.frontend.win_length", 320),
            .hop_length = g.getU32("gigaam.frontend.hop_length", 160),
        };

        if (hp.d_model == 0 or hp.n_heads == 0 or hp.d_model % hp.n_heads != 0) {
            return error.InvalidHParams;
        }
        if ((hp.d_model / hp.n_heads) % 2 != 0) {
            return error.InvalidHParams;
        }
        if (hp.n_fft == 0 or hp.win_length == 0 or hp.win_length > hp.n_fft or hp.hop_length == 0 or hp.n_mels == 0) {
            return error.InvalidHParams;
        }
        if (hp.subs_kernel_size == 0 or hp.conv_kernel == 0) {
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

pub const GigaamModel = struct {
    allocator: std.mem.Allocator,
    owned_gguf: ?gguf.GenericGguf = null,
    hparams: GigaamHParams,
    vocab_tokens: []const []const u8,

    // Frontend baked tensors (f32 copies owned by f32_allocs)
    mel_fb: []const f32,
    window: []const f32,

    // Pre-encode repacked Conv1d weights & biases
    conv0_w: []f32,
    conv0_b: []const f32,
    conv2_w: []f32,
    conv2_b: []const f32,

    // Conformer layers
    layers: []ConformerBlockWeights,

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
        const d_ff: usize = hp.d_ff;
        const conv_k: usize = hp.conv_kernel;
        const subs_k: usize = hp.subs_kernel_size;

        // Frontend tensors
        const mel_fb = try loadF32Alloc(allocator, g, &f32_allocs, "frontend.mel_filterbank", n_mels * n_bins);
        const window = try loadF32Alloc(allocator, g, &f32_allocs, "frontend.window", win_len);

        // Pre-encode Conv1d weights & biases
        const conv0_raw = try (try g.requireTensor("pre_encode.conv0.weight")).copyToF32(allocator);
        defer allocator.free(conv0_raw);
        if (conv0_raw.len != d_model * n_mels * subs_k) return error.InvalidShape;
        const conv0_w = try repackConv1dWeight(allocator, conv0_raw, d_model, n_mels, subs_k);
        errdefer allocator.free(conv0_w);
        const conv0_b = try loadF32Alloc(allocator, g, &f32_allocs, "pre_encode.conv0.bias", d_model);

        const conv2_raw = try (try g.requireTensor("pre_encode.conv2.weight")).copyToF32(allocator);
        defer allocator.free(conv2_raw);
        if (conv2_raw.len != d_model * d_model * subs_k) return error.InvalidShape;
        const conv2_w = try repackConv1dWeight(allocator, conv2_raw, d_model, d_model, subs_k);
        errdefer allocator.free(conv2_w);
        const conv2_b = try loadF32Alloc(allocator, g, &f32_allocs, "pre_encode.conv2.bias", d_model);

        // Conformer encoder layers
        const layers = try allocator.alloc(ConformerBlockWeights, hp.n_layers);
        errdefer allocator.free(layers);

        var name_buf: [128]u8 = undefined;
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

        // Decoder head weights
        const head: HeadWeights = switch (hp.head_kind) {
            .rnnt => blk: {
                const pred_h: usize = hp.pred_hidden;
                const pred_v: usize = hp.pred_vocab;
                const joint_h: usize = hp.joint_hidden;
                const joint_c: usize = hp.joint_n_classes;

                const pred_embed = try loadF32Alloc(allocator, g, &f32_allocs, "pred.embed", pred_v * pred_h);
                const lstm_layers = try allocator.alloc(conformer.LstmLayerWeights, hp.pred_n_layers);
                errdefer allocator.free(lstm_layers);

                for (0..hp.pred_n_layers) |l| {
                    const n_ih = std.fmt.bufPrint(&name_buf, "pred.lstm.{d}.w_ih", .{l}) catch unreachable;
                    const w_ih = try WeightMatrix.fromTensorView(try g.requireTensor(n_ih), 4 * pred_h, pred_h);
                    const n_hh = std.fmt.bufPrint(&name_buf, "pred.lstm.{d}.w_hh", .{l}) catch unreachable;
                    const w_hh = try WeightMatrix.fromTensorView(try g.requireTensor(n_hh), 4 * pred_h, pred_h);
                    const n_b = std.fmt.bufPrint(&name_buf, "pred.lstm.{d}.b", .{l}) catch unreachable;
                    const b = try loadF32Alloc(allocator, g, &f32_allocs, n_b, 4 * pred_h);
                    lstm_layers[l] = .{ .w_ih = w_ih, .w_hh = w_hh, .b = b };
                }

                const joint_enc_w = try WeightMatrix.fromTensorView(try g.requireTensor("joint.enc.weight"), joint_h, d_model);
                const joint_enc_b = try loadOptF32Alloc(allocator, g, &f32_allocs, "joint.enc.bias", joint_h);
                const joint_pred_w = try WeightMatrix.fromTensorView(try g.requireTensor("joint.pred.weight"), joint_h, pred_h);
                const joint_pred_b = try loadOptF32Alloc(allocator, g, &f32_allocs, "joint.pred.bias", joint_h);
                const joint_out_w = try WeightMatrix.fromTensorView(try g.requireTensor("joint.out.weight"), joint_c, joint_h);
                const joint_out_b = try loadOptF32Alloc(allocator, g, &f32_allocs, "joint.out.bias", joint_c);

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
                        .blank_id = @intCast(joint_c - 1),
                        .max_symbols_per_step = hp.rnnt_max_symbols,
                    },
                } };
            },
            .ctc => blk: {
                const ctc_c: usize = hp.ctc_n_classes;
                const ctc_w = try WeightMatrix.fromTensorView(try g.requireTensor("ctc.weight"), ctc_c, d_model);
                const ctc_b = try loadOptF32Alloc(allocator, g, &f32_allocs, "ctc.bias", ctc_c);
                break :blk .{ .ctc = .{
                    .w = ctc_w,
                    .b = ctc_b,
                    .blank_id = @intCast(ctc_c - 1),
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
            .conv0_w = conv0_w,
            .conv0_b = conv0_b,
            .conv2_w = conv2_w,
            .conv2_b = conv2_b,
            .layers = layers,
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
        self.allocator.free(self.layers);
        self.allocator.free(self.conv0_w);
        self.allocator.free(self.conv2_w);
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

            // Pre-encode: 2x Conv1d(k=subs_kernel_size, stride=2, pad=k/2) + ReLU
            const sub0 = try subsamplingConv1d(
                allocator,
                mel.data,
                mel.n_frames,
                self.hparams.n_mels,
                self.conv0_w,
                self.conv0_b,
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
                self.conv2_w,
                self.conv2_b,
                self.hparams.d_model,
                self.hparams.subs_kernel_size,
            );
            defer allocator.free(sub2.data);
            if (sub2.t_out == 0) continue;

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

            for (self.layers) |*layer_w| {
                conformer.forwardConformerBlock(sub2.data, t_enc, cfg, layer_w, &rope, &scratch, self.pool);
            }

            var dec = switch (self.head) {
                .rnnt => |*r| try conformer.decodeRnntGreedy(allocator, sub2.data, t_enc, self.hparams.d_model, &r.weights),
                .ctc => |*c| try conformer.decodeCtcGreedy(allocator, sub2.data, t_enc, self.hparams.d_model, c),
            };
            defer dec.deinit(allocator);

            try all_tokens.appendSlice(allocator, dec.tokens);
            for (dec.frames) |fr| {
                try all_frames.append(allocator, fr + frame_offset);
            }
            frame_offset += @intCast(t_enc);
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
// 5. Tensor Loading Helpers
// ============================================================================

fn loadF32Alloc(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    list: *std.ArrayList([]f32),
    name: []const u8,
    expected_len: usize,
) ![]const f32 {
    const tv = try g.requireTensor(name);
    const buf = try tv.copyToF32(allocator);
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
    const buf = try tv.copyToF32(allocator);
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
