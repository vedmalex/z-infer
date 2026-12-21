//! Pure-Zig Smart Turn v3.2 End-of-Turn detection model (GGUF v3).
//!
//! Architecture (`general.architecture == "smart_turn"`):
//! - Input: 16 kHz mono PCM, left-zero-padded (or tail-cropped) to `max_audio_samples`
//!   (default 128000 = 8s) with zero-mean unit-variance waveform normalization.
//! - Frontend: Whisper Log-Mel (`n_fft=400`, `hop=160`, Slaney mel, log10 + clamp + scale).
//! - Encoder: Conv1d(k=3,s=1,GELU) + Conv1d(k=3,s=2,GELU) + positional embedding +
//!   `enc_n_layers` bidirectional Pre-LN Transformer blocks (`conformer.WeightMatrix`,
//!   `kernels.fastExp4` online softmax, `kernels.layerNorm`, `kernels.geluExactInPlace`) + `ln_post`.
//! - Attention Pooling: `pool.0` (`d_model -> pool_hidden`) + `tanh` -> `pool.2` (`pool_hidden -> 1`)
//!   -> `softmax` over time -> weighted sum `[d_model]`.
//! - Classifier Head: `cls.0` (`d_model -> cls_hidden0`) -> `cls.1` (`LayerNorm`) -> `GELU` ->
//!   `cls.4` (`cls_hidden0 -> cls_hidden1`) -> `GELU` -> `cls.6` (`cls_hidden1 -> 1`) -> `sigmoid`.
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const audio = @import("../core/audio.zig");
const kernels = @import("../core/kernels.zig");
const conformer = @import("../core/conformer.zig");

const WeightMatrix = conformer.WeightMatrix;
const PackedAct4 = kernels.PackedAct4;

// ============================================================================
// 1. Public Types & HParams
// ============================================================================

pub const TurnResult = struct {
    probability: f32,
    is_complete: bool,
};

pub const SmartTurnHParams = struct {
    max_audio_samples: u32 = 128000,
    threshold: f32 = 0.5,
    waveform_normalize: bool = true,
    waveform_normalize_eps: f32 = 1e-7,
    n_mels: u32 = 80,
    enc_n_layers: u32 = 4,
    enc_d_model: u32 = 384,
    enc_n_heads: u32 = 6,
    enc_ffn_dim: u32 = 1536,
    pool_hidden: u32 = 256,
    cls_hidden0: u32 = 256,
    cls_hidden1: u32 = 64,
    ln_eps: f32 = 1e-5,

    pub fn fromGguf(g: *const gguf.GenericGguf) !SmartTurnHParams {
        const arch = g.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "smart_turn")) {
            return error.UnsupportedArchitecture;
        }

        const wf_norm: bool = if (g.metadata.get("stt.smart_turn.waveform_normalize")) |mv| switch (mv) {
            .bool => |b| b,
            .u32 => |v| v != 0,
            .i32 => |v| v != 0,
            else => true,
        } else true;

        const pool_hidden: u32 = if (g.getTensor("head.pool.0.weight")) |tv|
            if (tv.n_dims >= 2) @intCast(tv.dims[1]) else 256
        else
            256;
        const cls_hidden0: u32 = if (g.getTensor("head.cls.0.weight")) |tv|
            if (tv.n_dims >= 2) @intCast(tv.dims[1]) else 256
        else
            256;
        const cls_hidden1: u32 = if (g.getTensor("head.cls.4.weight")) |tv|
            if (tv.n_dims >= 2) @intCast(tv.dims[1]) else 64
        else
            64;

        const hp = SmartTurnHParams{
            .max_audio_samples = g.getU32("stt.smart_turn.max_audio_samples", 128000),
            .threshold = g.getF32("stt.smart_turn.threshold", 0.5),
            .waveform_normalize = wf_norm,
            .waveform_normalize_eps = g.getF32("stt.smart_turn.waveform_normalize_eps", 1e-7),
            .n_mels = g.getU32("stt.smart_turn.encoder.num_mel_bins", g.getU32("stt.frontend.num_mels", 80)),
            .enc_n_layers = g.getU32("stt.smart_turn.encoder.n_layers", 4),
            .enc_d_model = g.getU32("stt.smart_turn.encoder.d_model", 384),
            .enc_n_heads = g.getU32("stt.smart_turn.encoder.n_heads", 6),
            .enc_ffn_dim = g.getU32("stt.smart_turn.encoder.ffn_dim", 1536),
            .pool_hidden = pool_hidden,
            .cls_hidden0 = cls_hidden0,
            .cls_hidden1 = cls_hidden1,
            .ln_eps = g.getF32("stt.smart_turn.ln_eps", 1e-5),
        };

        if (hp.max_audio_samples < 320 or hp.n_mels == 0) return error.InvalidHParams;
        if (hp.enc_d_model == 0 or hp.enc_n_heads == 0 or hp.enc_d_model % hp.enc_n_heads != 0) {
            return error.InvalidHParams;
        }
        if (hp.enc_ffn_dim == 0 or hp.pool_hidden == 0 or hp.cls_hidden0 == 0 or hp.cls_hidden1 == 0) {
            return error.InvalidHParams;
        }
        if (!(hp.ln_eps > 0.0) or !(hp.waveform_normalize_eps > 0.0)) return error.InvalidHParams;

        return hp;
    }
};

// ============================================================================
// 2. Local Kernels (Conv1d+GELU, Online Softmax Attention, Tanh, Sigmoid)
// ============================================================================

/// 1D convolution over frame-major `[T_in, C_in]` -> `[T_out, C_out]` with `k=3`, `pad=1`,
/// `stride` in `{1, 2}`, weight layout `[C_out, C_in, 3]`, optional bias `[C_out]`, and fused GELU.
fn conv1dK3Gelu(
    out: []f32,
    in: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    t_in: usize,
    c_in: usize,
    c_out: usize,
    stride: usize,
) void {
    std.debug.assert(stride == 1 or stride == 2);
    const t_out = (t_in + 2 - 3) / stride + 1;
    std.debug.assert(out.len >= t_out * c_out);
    std.debug.assert(in.len >= t_in * c_in);
    std.debug.assert(weight.len >= c_out * c_in * 3);

    for (0..t_out) |to| {
        const out_row = out[to * c_out ..][0..c_out];
        const center: isize = @intCast(to * stride);

        for (0..c_out) |oc| {
            var acc: f32 = if (bias) |b| b[oc] else 0.0;
            const w_oc = weight[oc * c_in * 3 ..][0 .. c_in * 3];

            inline for (0..3) |k| {
                const ti_s = center + @as(isize, @intCast(k)) - 1;
                if (ti_s >= 0 and ti_s < @as(isize, @intCast(t_in))) {
                    const ti: usize = @intCast(ti_s);
                    const in_row = in[ti * c_in ..][0..c_in];
                    var ic: usize = 0;
                    while (ic + 3 < c_in) : (ic += 4) {
                        acc += in_row[ic] * w_oc[ic * 3 + k] +
                            in_row[ic + 1] * w_oc[(ic + 1) * 3 + k] +
                            in_row[ic + 2] * w_oc[(ic + 2) * 3 + k] +
                            in_row[ic + 3] * w_oc[(ic + 3) * 3 + k];
                    }
                    while (ic < c_in) : (ic += 1) {
                        acc += in_row[ic] * w_oc[ic * 3 + k];
                    }
                }
            }
            out_row[oc] = acc;
        }
    }

    kernels.geluExactInPlace(out[0 .. t_out * c_out]);
}

/// Bidirectional multi-head self-attention with online softmax (`kernels.fastExp4`).
/// `q`, `k`, `v`, `out` are frame-major `[T, d_model]`.
fn bidirectionalMhsa(
    allocator: std.mem.Allocator,
    out: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) !void {
    const d_model = n_heads * head_dim;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    // Transpose K and V to head-major `[n_heads, seq_len, head_dim]` for contiguous inner loops.
    const k_hm = try allocator.alloc(f32, n_heads * seq_len * head_dim);
    defer allocator.free(k_hm);
    const v_hm = try allocator.alloc(f32, n_heads * seq_len * head_dim);
    defer allocator.free(v_hm);

    for (0..seq_len) |t| {
        const k_src = k[t * d_model ..][0..d_model];
        const v_src = v[t * d_model ..][0..d_model];
        for (0..n_heads) |h| {
            const dst_off = (h * seq_len + t) * head_dim;
            @memcpy(k_hm[dst_off..][0..head_dim], k_src[h * head_dim ..][0..head_dim]);
            @memcpy(v_hm[dst_off..][0..head_dim], v_src[h * head_dim ..][0..head_dim]);
        }
    }

    const V4 = @Vector(4, f32);
    const acc_buf = try allocator.alloc(f32, head_dim);
    defer allocator.free(acc_buf);

    for (0..n_heads) |h| {
        const k_head = k_hm[h * seq_len * head_dim ..][0 .. seq_len * head_dim];
        const v_head = v_hm[h * seq_len * head_dim ..][0 .. seq_len * head_dim];

        for (0..seq_len) |tq| {
            const q_vec = q[tq * d_model + h * head_dim ..][0..head_dim];
            @memset(acc_buf, 0.0);
            var m: f32 = -std.math.inf(f32);
            var l: f32 = 0.0;

            var tk: usize = 0;
            while (tk + 3 < seq_len) : (tk += 4) {
                var scores_arr: [4]f32 = undefined;
                inline for (0..4) |j| {
                    const k_vec = k_head[(tk + j) * head_dim ..][0..head_dim];
                    scores_arr[j] = dotF32(q_vec, k_vec) * scale;
                }
                const scores: V4 = scores_arr;
                const block_max = @reduce(.Max, scores);
                const new_m = @max(m, block_max);
                const w_vec = kernels.fastExp4(scores - @as(V4, @splat(new_m)));
                const w_arr: [4]f32 = w_vec;

                if (new_m > m) {
                    const alpha: f32 = if (std.math.isInf(m)) 0.0 else kernels.fastExp4(@as(V4, @splat(m - new_m)))[0];
                    l *= alpha;
                    for (acc_buf) |*a| a.* *= alpha;
                    m = new_m;
                }

                l += w_arr[0] + w_arr[1] + w_arr[2] + w_arr[3];
                inline for (0..4) |j| {
                    const w = w_arr[j];
                    const v_vec = v_head[(tk + j) * head_dim ..][0..head_dim];
                    axpyF32(acc_buf, v_vec, w);
                }
            }

            while (tk < seq_len) : (tk += 1) {
                const k_vec = k_head[tk * head_dim ..][0..head_dim];
                const score = dotF32(q_vec, k_vec) * scale;
                if (score > m) {
                    const alpha: f32 = if (std.math.isInf(m)) 0.0 else kernels.fastExp4(@as(V4, @splat(m - score)))[0];
                    l = l * alpha + 1.0;
                    for (acc_buf) |*a| a.* *= alpha;
                    m = score;
                    const v_vec = v_head[tk * head_dim ..][0..head_dim];
                    axpyF32(acc_buf, v_vec, 1.0);
                } else {
                    const w: f32 = kernels.fastExp4(@as(V4, @splat(score - m)))[0];
                    l += w;
                    const v_vec = v_head[tk * head_dim ..][0..head_dim];
                    axpyF32(acc_buf, v_vec, w);
                }
            }

            const inv_l: f32 = if (l > 0.0) 1.0 / l else 0.0;
            const out_slice = out[tq * d_model + h * head_dim ..][0..head_dim];
            for (0..head_dim) |d| {
                out_slice[d] = acc_buf[d] * inv_l;
            }
        }
    }
}

inline fn dotF32(a: []const f32, b: []const f32) f32 {
    const V4 = @Vector(4, f32);
    var acc: V4 = @splat(0.0);
    var i: usize = 0;
    while (i + 3 < a.len) : (i += 4) {
        const va: V4 = a[i..][0..4].*;
        const vb: V4 = b[i..][0..4].*;
        acc += va * vb;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline fn axpyF32(dst: []f32, src: []const f32, scale: f32) void {
    const V4 = @Vector(4, f32);
    const sv: V4 = @splat(scale);
    var i: usize = 0;
    while (i + 3 < dst.len) : (i += 4) {
        const vd: V4 = dst[i..][0..4].*;
        const vs: V4 = src[i..][0..4].*;
        dst[i..][0..4].* = vd + vs * sv;
    }
    while (i < dst.len) : (i += 1) {
        dst[i] += src[i] * scale;
    }
}

fn matMulHelper(
    allocator: std.mem.Allocator,
    w: WeightMatrix,
    pool: ?*kernels.ThreadPool,
    y_out: []f32,
    x_mat: []const f32,
    n_tokens: usize,
    bias: ?[]const f32,
) !void {
    if (w.needsPacked()) {
        const n_blocks_per_row = w.in_dim / 32;
        const n_token_groups = (n_tokens + 3) / 4;
        const packed_buf = try allocator.alloc(PackedAct4, n_token_groups * n_blocks_per_row);
        defer allocator.free(packed_buf);
        kernels.quantizeMatrixPacked4(x_mat.ptr, packed_buf.ptr, n_tokens, w.in_dim);
        w.matMul(pool, y_out, x_mat, packed_buf, n_tokens, bias);
    } else {
        w.matMul(pool, y_out, x_mat, null, n_tokens, bias);
    }
}

// ============================================================================
// 3. Model Weights & SmartTurnModel
// ============================================================================

const EncoderLayer = struct {
    attn_ln_w: []f32,
    attn_ln_b: []f32,
    attn_q: WeightMatrix,
    attn_q_b: ?[]f32,
    attn_k: WeightMatrix,
    attn_k_b: ?[]f32,
    attn_v: WeightMatrix,
    attn_v_b: ?[]f32,
    attn_out: WeightMatrix,
    attn_out_b: ?[]f32,
    ffn_ln_w: []f32,
    ffn_ln_b: []f32,
    ffn_up: WeightMatrix,
    ffn_up_b: ?[]f32,
    ffn_down: WeightMatrix,
    ffn_down_b: ?[]f32,

    fn deinit(self: *EncoderLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.attn_ln_w);
        allocator.free(self.attn_ln_b);
        if (self.attn_q_b) |b| allocator.free(b);
        if (self.attn_k_b) |b| allocator.free(b);
        if (self.attn_v_b) |b| allocator.free(b);
        if (self.attn_out_b) |b| allocator.free(b);
        allocator.free(self.ffn_ln_w);
        allocator.free(self.ffn_ln_b);
        if (self.ffn_up_b) |b| allocator.free(b);
        if (self.ffn_down_b) |b| allocator.free(b);
    }
};

pub const SmartTurnModel = struct {
    allocator: std.mem.Allocator,
    hp: SmartTurnHParams,
    owned_gguf: ?gguf.GenericGguf = null,
    pool: ?*kernels.ThreadPool = null,

    // Stem
    conv1_w: []f32,
    conv1_b: ?[]f32,
    conv2_w: []f32,
    conv2_b: ?[]f32,
    pos_emb: []f32,
    max_pos: usize,

    // Encoder blocks
    layers: []EncoderLayer,
    ln_post_w: []f32,
    ln_post_b: []f32,

    // Attention pooling head
    pool0_w: WeightMatrix,
    pool0_b: ?[]f32,
    pool2_w: WeightMatrix,
    pool2_b: ?[]f32,

    // Classifier head
    cls0_w: WeightMatrix,
    cls0_b: ?[]f32,
    cls1_w: []f32,
    cls1_b: []f32,
    cls4_w: WeightMatrix,
    cls4_b: ?[]f32,
    cls6_w: WeightMatrix,
    cls6_b: ?[]f32,

    pub fn initFromGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !SmartTurnModel {
        var g = try gguf.GenericGguf.open(allocator, io, path);
        errdefer g.deinit();

        var model = try initFromGenericGguf(allocator, io, &g, n_threads);
        model.owned_gguf = g;
        return model;
    }

    pub fn initFromGenericGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        g: *const gguf.GenericGguf,
        n_threads: usize,
    ) !SmartTurnModel {
        const hp = try SmartTurnHParams.fromGguf(g);
        const d_model: usize = hp.enc_d_model;
        const ffn_dim: usize = hp.enc_ffn_dim;
        const n_mels: usize = hp.n_mels;
        const pool_h: usize = hp.pool_hidden;
        const cls0_h: usize = hp.cls_hidden0;
        const cls1_h: usize = hp.cls_hidden1;

        var pool_ptr: ?*kernels.ThreadPool = null;
        if (n_threads > 1) {
            const p = try allocator.create(kernels.ThreadPool);
            errdefer allocator.destroy(p);
            try p.init(io, n_threads);
            pool_ptr = p;
        }
        errdefer if (pool_ptr) |p| {
            p.deinit();
            allocator.destroy(p);
        };

        // Stem
        const conv1_w = try requireF32(allocator, g, "enc.conv.0.weight", d_model * n_mels * 3);
        errdefer allocator.free(conv1_w);
        const conv1_b = try optionalF32(allocator, g, "enc.conv.0.bias", d_model);
        errdefer if (conv1_b) |b| allocator.free(b);

        const conv2_w = try requireF32(allocator, g, "enc.conv.1.weight", d_model * d_model * 3);
        errdefer allocator.free(conv2_w);
        const conv2_b = try optionalF32(allocator, g, "enc.conv.1.bias", d_model);
        errdefer if (conv2_b) |b| allocator.free(b);

        const pos_tv = try g.requireTensor("enc.pos_emb.weight");
        const pos_emb = try pos_tv.copyToF32(allocator);
        errdefer allocator.free(pos_emb);
        if (pos_emb.len == 0 or pos_emb.len % d_model != 0) return error.InvalidTensorShape;
        const max_pos = pos_emb.len / d_model;

        // Encoder layers
        const layers = try allocator.alloc(EncoderLayer, hp.enc_n_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (0..loaded_layers) |i| layers[i].deinit(allocator);
            allocator.free(layers);
        }

        var name_buf: [128]u8 = undefined;
        for (0..hp.enc_n_layers) |i| {
            const attn_ln_w = try requireF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.norm_attn.weight", .{i}, d_model);
            errdefer allocator.free(attn_ln_w);
            const attn_ln_b = try requireF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.norm_attn.bias", .{i}, d_model);
            errdefer allocator.free(attn_ln_b);

            const attn_q = try requireMatrixFmt(g, &name_buf, "enc.blocks.{d}.attn.q.weight", .{i}, d_model, d_model);
            const attn_q_b = try optionalF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.attn.q.bias", .{i}, d_model);
            errdefer if (attn_q_b) |b| allocator.free(b);

            const attn_k = try requireMatrixFmt(g, &name_buf, "enc.blocks.{d}.attn.k.weight", .{i}, d_model, d_model);
            const attn_k_b = try optionalF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.attn.k.bias", .{i}, d_model);
            errdefer if (attn_k_b) |b| allocator.free(b);

            const attn_v = try requireMatrixFmt(g, &name_buf, "enc.blocks.{d}.attn.v.weight", .{i}, d_model, d_model);
            const attn_v_b = try optionalF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.attn.v.bias", .{i}, d_model);
            errdefer if (attn_v_b) |b| allocator.free(b);

            const attn_out = try requireMatrixFmt(g, &name_buf, "enc.blocks.{d}.attn.out.weight", .{i}, d_model, d_model);
            const attn_out_b = try optionalF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.attn.out.bias", .{i}, d_model);
            errdefer if (attn_out_b) |b| allocator.free(b);

            const ffn_ln_w = try requireF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.norm_ffn.weight", .{i}, d_model);
            errdefer allocator.free(ffn_ln_w);
            const ffn_ln_b = try requireF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.norm_ffn.bias", .{i}, d_model);
            errdefer allocator.free(ffn_ln_b);

            const ffn_up = try requireMatrixFmt(g, &name_buf, "enc.blocks.{d}.ffn.fc1.weight", .{i}, ffn_dim, d_model);
            const ffn_up_b = try optionalF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.ffn.fc1.bias", .{i}, ffn_dim);
            errdefer if (ffn_up_b) |b| allocator.free(b);

            const ffn_down = try requireMatrixFmt(g, &name_buf, "enc.blocks.{d}.ffn.fc2.weight", .{i}, d_model, ffn_dim);
            const ffn_down_b = try optionalF32Fmt(allocator, g, &name_buf, "enc.blocks.{d}.ffn.fc2.bias", .{i}, d_model);
            errdefer if (ffn_down_b) |b| allocator.free(b);

            layers[i] = .{
                .attn_ln_w = attn_ln_w,
                .attn_ln_b = attn_ln_b,
                .attn_q = attn_q,
                .attn_q_b = attn_q_b,
                .attn_k = attn_k,
                .attn_k_b = attn_k_b,
                .attn_v = attn_v,
                .attn_v_b = attn_v_b,
                .attn_out = attn_out,
                .attn_out_b = attn_out_b,
                .ffn_ln_w = ffn_ln_w,
                .ffn_ln_b = ffn_ln_b,
                .ffn_up = ffn_up,
                .ffn_up_b = ffn_up_b,
                .ffn_down = ffn_down,
                .ffn_down_b = ffn_down_b,
            };
            loaded_layers += 1;
        }

        const ln_post_w = try requireF32(allocator, g, "enc.final_norm.weight", d_model);
        errdefer allocator.free(ln_post_w);
        const ln_post_b = try requireF32(allocator, g, "enc.final_norm.bias", d_model);
        errdefer allocator.free(ln_post_b);

        // Attention pooling head
        const pool0_w = try requireMatrix(g, "head.pool.0.weight", pool_h, d_model);
        const pool0_b = try optionalF32(allocator, g, "head.pool.0.bias", pool_h);
        errdefer if (pool0_b) |b| allocator.free(b);

        const pool2_w = try requireMatrix(g, "head.pool.2.weight", 1, pool_h);
        const pool2_b = try optionalF32(allocator, g, "head.pool.2.bias", 1);
        errdefer if (pool2_b) |b| allocator.free(b);

        // Classifier head
        const cls0_w = try requireMatrix(g, "head.cls.0.weight", cls0_h, d_model);
        const cls0_b = try optionalF32(allocator, g, "head.cls.0.bias", cls0_h);
        errdefer if (cls0_b) |b| allocator.free(b);

        const cls1_w = try requireF32(allocator, g, "head.cls.1.weight", cls0_h);
        errdefer allocator.free(cls1_w);
        const cls1_b = try requireF32(allocator, g, "head.cls.1.bias", cls0_h);
        errdefer allocator.free(cls1_b);

        const cls4_w = try requireMatrix(g, "head.cls.4.weight", cls1_h, cls0_h);
        const cls4_b = try optionalF32(allocator, g, "head.cls.4.bias", cls1_h);
        errdefer if (cls4_b) |b| allocator.free(b);

        const cls6_w = try requireMatrix(g, "head.cls.6.weight", 1, cls1_h);
        const cls6_b = try optionalF32(allocator, g, "head.cls.6.bias", 1);
        errdefer if (cls6_b) |b| allocator.free(b);

        return .{
            .allocator = allocator,
            .hp = hp,
            .owned_gguf = null,
            .pool = pool_ptr,
            .conv1_w = conv1_w,
            .conv1_b = conv1_b,
            .conv2_w = conv2_w,
            .conv2_b = conv2_b,
            .pos_emb = pos_emb,
            .max_pos = max_pos,
            .layers = layers,
            .ln_post_w = ln_post_w,
            .ln_post_b = ln_post_b,
            .pool0_w = pool0_w,
            .pool0_b = pool0_b,
            .pool2_w = pool2_w,
            .pool2_b = pool2_b,
            .cls0_w = cls0_w,
            .cls0_b = cls0_b,
            .cls1_w = cls1_w,
            .cls1_b = cls1_b,
            .cls4_w = cls4_w,
            .cls4_b = cls4_b,
            .cls6_w = cls6_w,
            .cls6_b = cls6_b,
        };
    }

    pub fn deinit(self: *SmartTurnModel) void {
        const allocator = self.allocator;
        allocator.free(self.conv1_w);
        if (self.conv1_b) |b| allocator.free(b);
        allocator.free(self.conv2_w);
        if (self.conv2_b) |b| allocator.free(b);
        allocator.free(self.pos_emb);

        for (self.layers) |*layer| layer.deinit(allocator);
        allocator.free(self.layers);
        allocator.free(self.ln_post_w);
        allocator.free(self.ln_post_b);

        if (self.pool0_b) |b| allocator.free(b);
        if (self.pool2_b) |b| allocator.free(b);
        if (self.cls0_b) |b| allocator.free(b);
        allocator.free(self.cls1_w);
        allocator.free(self.cls1_b);
        if (self.cls4_b) |b| allocator.free(b);
        if (self.cls6_b) |b| allocator.free(b);

        if (self.pool) |p| {
            p.deinit();
            allocator.destroy(p);
            self.pool = null;
        }
        if (self.owned_gguf) |*g| {
            g.deinit();
            self.owned_gguf = null;
        }
    }

    /// Predict end-of-turn probability from 16 kHz mono PCM samples.
    pub fn predict(self: *const SmartTurnModel, allocator: std.mem.Allocator, pcm_16k: []const f32) !TurnResult {
        const max_samples: usize = self.hp.max_audio_samples;
        const d_model: usize = self.hp.enc_d_model;
        const n_heads: usize = self.hp.enc_n_heads;
        const head_dim: usize = d_model / n_heads;
        const ffn_dim: usize = self.hp.enc_ffn_dim;
        const n_mels: usize = self.hp.n_mels;

        // 1. Left-zero-pad or tail-crop to `max_audio_samples` + optional waveform normalization.
        const wave = try allocator.alloc(f32, max_samples);
        defer allocator.free(wave);

        if (pcm_16k.len >= max_samples) {
            @memcpy(wave, pcm_16k[pcm_16k.len - max_samples ..]);
        } else {
            const pad_len = max_samples - pcm_16k.len;
            @memset(wave[0..pad_len], 0.0);
            @memcpy(wave[pad_len..], pcm_16k);
        }

        if (self.hp.waveform_normalize) {
            var sum: f64 = 0.0;
            for (wave) |s| sum += @as(f64, s);
            const mean: f64 = sum / @as(f64, @floatFromInt(max_samples));
            var var_sum: f64 = 0.0;
            for (wave) |s| {
                const diff = @as(f64, s) - mean;
                var_sum += diff * diff;
            }
            const inv_std: f64 = 1.0 / @sqrt(var_sum / @as(f64, @floatFromInt(max_samples)) + @as(f64, self.hp.waveform_normalize_eps));
            for (wave) |*s| {
                s.* = @floatCast((@as(f64, s.*) - mean) * inv_std);
            }
        }

        // 2. Whisper Log-Mel spectrogram (`n_fft=400`, `hop=160`, log10 + clamp + scale).
        var mel_cfg = audio.MelConfig.whisper80();
        mel_cfg.n_mels = n_mels;
        var mel = try audio.computeLogMel(allocator, wave, mel_cfg);
        defer mel.deinit(allocator);

        const n_frames: usize = @min(mel.n_frames, max_samples / 160);
        if (n_frames < 2) return error.AudioTooShort;

        const inv_ln10: f32 = 1.0 / @log(10.0);
        const mel_slice = mel.data[0 .. n_frames * n_mels];
        var global_max: f32 = -std.math.inf(f32);
        for (mel_slice) |*v| {
            const l10 = v.* * inv_ln10;
            v.* = l10;
            if (l10 > global_max) global_max = l10;
        }
        const floor_val = global_max - 8.0;
        for (mel_slice) |*v| {
            const clamped = @max(v.*, floor_val);
            v.* = (clamped + 4.0) * 0.25;
        }

        // 3. Conv1d stem: Conv1d(k=3, s=1, GELU) -> Conv1d(k=3, s=2, GELU) + pos_emb.
        const c1_out = try allocator.alloc(f32, n_frames * d_model);
        defer allocator.free(c1_out);
        conv1dK3Gelu(c1_out, mel_slice, self.conv1_w, self.conv1_b, n_frames, n_mels, d_model, 1);

        const seq_len: usize = (n_frames + 2 - 3) / 2 + 1;
        if (seq_len > self.max_pos) return error.SequenceTooLong;

        const x = try allocator.alloc(f32, seq_len * d_model);
        defer allocator.free(x);
        conv1dK3Gelu(x, c1_out, self.conv2_w, self.conv2_b, n_frames, d_model, d_model, 2);

        for (0 .. seq_len * d_model) |idx| {
            x[idx] += self.pos_emb[idx];
        }

        // 4. Bidirectional Pre-LN Transformer encoder layers.
        const ln_buf = try allocator.alloc(f32, seq_len * d_model);
        defer allocator.free(ln_buf);
        const q_buf = try allocator.alloc(f32, seq_len * d_model);
        defer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, seq_len * d_model);
        defer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, seq_len * d_model);
        defer allocator.free(v_buf);
        const attn_ctx = try allocator.alloc(f32, seq_len * d_model);
        defer allocator.free(attn_ctx);
        const ffn_buf = try allocator.alloc(f32, seq_len * ffn_dim);
        defer allocator.free(ffn_buf);

        for (self.layers) |layer| {
            // Self-attention sub-block
            for (0..seq_len) |t| {
                kernels.layerNorm(
                    ln_buf[t * d_model ..][0..d_model],
                    x[t * d_model ..][0..d_model],
                    layer.attn_ln_w,
                    layer.attn_ln_b,
                    self.hp.ln_eps,
                );
            }
            try matMulHelper(allocator, layer.attn_q, self.pool, q_buf, ln_buf, seq_len, layer.attn_q_b);
            try matMulHelper(allocator, layer.attn_k, self.pool, k_buf, ln_buf, seq_len, layer.attn_k_b);
            try matMulHelper(allocator, layer.attn_v, self.pool, v_buf, ln_buf, seq_len, layer.attn_v_b);

            try bidirectionalMhsa(allocator, attn_ctx, q_buf, k_buf, v_buf, seq_len, n_heads, head_dim);
            try matMulHelper(allocator, layer.attn_out, self.pool, q_buf, attn_ctx, seq_len, layer.attn_out_b);
            for (0 .. seq_len * d_model) |idx| x[idx] += q_buf[idx];

            // FFN sub-block
            for (0..seq_len) |t| {
                kernels.layerNorm(
                    ln_buf[t * d_model ..][0..d_model],
                    x[t * d_model ..][0..d_model],
                    layer.ffn_ln_w,
                    layer.ffn_ln_b,
                    self.hp.ln_eps,
                );
            }
            try matMulHelper(allocator, layer.ffn_up, self.pool, ffn_buf, ln_buf, seq_len, layer.ffn_up_b);
            kernels.geluExactInPlace(ffn_buf);
            try matMulHelper(allocator, layer.ffn_down, self.pool, q_buf, ffn_buf, seq_len, layer.ffn_down_b);
            for (0 .. seq_len * d_model) |idx| x[idx] += q_buf[idx];
        }

        // 5. Encoder final LayerNorm (`ln_post`).
        for (0..seq_len) |t| {
            kernels.layerNorm(
                ln_buf[t * d_model ..][0..d_model],
                x[t * d_model ..][0..d_model],
                self.ln_post_w,
                self.ln_post_b,
                self.hp.ln_eps,
            );
        }

        // 6. Attention Pooling Head: pool0 -> tanh -> pool2 -> softmax -> weighted sum [d_model].
        const pool_h: usize = self.hp.pool_hidden;
        const pool_mid = try allocator.alloc(f32, seq_len * pool_h);
        defer allocator.free(pool_mid);
        try matMulHelper(allocator, self.pool0_w, self.pool, pool_mid, ln_buf, seq_len, self.pool0_b);
        for (pool_mid) |*v| v.* = std.math.tanh(v.*);

        const pool_scores = try allocator.alloc(f32, seq_len);
        defer allocator.free(pool_scores);
        try matMulHelper(allocator, self.pool2_w, self.pool, pool_scores, pool_mid, seq_len, self.pool2_b);
        kernels.softmaxInPlace(pool_scores);

        const pooled = try allocator.alloc(f32, d_model);
        defer allocator.free(pooled);
        @memset(pooled, 0.0);
        for (0..seq_len) |t| {
            const w = pool_scores[t];
            axpyF32(pooled, ln_buf[t * d_model ..][0..d_model], w);
        }

        // 7. Classifier Head: cls0 -> cls1(LN) -> GELU -> cls4 -> GELU -> cls6 -> sigmoid.
        const cls0_h: usize = self.hp.cls_hidden0;
        const cls1_h: usize = self.hp.cls_hidden1;

        const h0 = try allocator.alloc(f32, cls0_h);
        defer allocator.free(h0);
        const h0_ln = try allocator.alloc(f32, cls0_h);
        defer allocator.free(h0_ln);
        try matMulHelper(allocator, self.cls0_w, self.pool, h0, pooled, 1, self.cls0_b);
        kernels.layerNorm(h0_ln, h0, self.cls1_w, self.cls1_b, self.hp.ln_eps);
        kernels.geluExactInPlace(h0_ln);

        const h1 = try allocator.alloc(f32, cls1_h);
        defer allocator.free(h1);
        try matMulHelper(allocator, self.cls4_w, self.pool, h1, h0_ln, 1, self.cls4_b);
        kernels.geluExactInPlace(h1);

        var logit: [1]f32 = .{0.0};
        try matMulHelper(allocator, self.cls6_w, self.pool, &logit, h1, 1, self.cls6_b);
        kernels.sigmoidInPlace(&logit);

        const prob = logit[0];
        return .{
            .probability = prob,
            .is_complete = prob >= self.hp.threshold,
        };
    }
};

// ============================================================================
// 4. Tensor Loading Helpers
// ============================================================================

fn requireF32(allocator: std.mem.Allocator, g: *const gguf.GenericGguf, name: []const u8, expected_len: usize) ![]f32 {
    const tv = try g.requireTensor(name);
    const buf = try tv.copyToF32(allocator);
    errdefer allocator.free(buf);
    if (buf.len != expected_len) return error.InvalidTensorShape;
    return buf;
}

fn optionalF32(allocator: std.mem.Allocator, g: *const gguf.GenericGguf, name: []const u8, expected_len: usize) !?[]f32 {
    const tv = g.getTensor(name) orelse return null;
    const buf = try tv.copyToF32(allocator);
    errdefer allocator.free(buf);
    if (buf.len != expected_len) return error.InvalidTensorShape;
    return buf;
}

fn requireF32Fmt(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    buf: []u8,
    comptime fmt: []const u8,
    args: anytype,
    expected_len: usize,
) ![]f32 {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return requireF32(allocator, g, name, expected_len);
}

fn optionalF32Fmt(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    buf: []u8,
    comptime fmt: []const u8,
    args: anytype,
    expected_len: usize,
) !?[]f32 {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return optionalF32(allocator, g, name, expected_len);
}

fn requireMatrix(g: *const gguf.GenericGguf, name: []const u8, out_dim: usize, in_dim: usize) !WeightMatrix {
    const tv = try g.requireTensor(name);
    return WeightMatrix.fromTensorView(tv, out_dim, in_dim);
}

fn requireMatrixFmt(
    g: *const gguf.GenericGguf,
    buf: []u8,
    comptime fmt: []const u8,
    args: anytype,
    out_dim: usize,
    in_dim: usize,
) !WeightMatrix {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return requireMatrix(g, name, out_dim, in_dim);
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

const SyntheticGgufBuilder = struct {
    allocator: std.mem.Allocator,
    kvs: std.ArrayList(KvEntry) = .empty,
    tensors: std.ArrayList(TensorEntry) = .empty,

    const KvVal = union(enum) {
        u32: u32,
        f32: f32,
        bool: bool,
        string: []const u8,
    };

    const KvEntry = struct {
        key: []const u8,
        val: KvVal,
    };

    const TensorEntry = struct {
        name: []const u8,
        dims: []const u64,
        data: []const f32,
    };

    fn deinit(self: *SyntheticGgufBuilder) void {
        for (self.tensors.items) |t| {
            self.allocator.free(t.name);
            self.allocator.free(t.dims);
            self.allocator.free(t.data);
        }
        self.tensors.deinit(self.allocator);
        self.kvs.deinit(self.allocator);
    }

    fn addKv(self: *SyntheticGgufBuilder, key: []const u8, val: KvVal) !void {
        try self.kvs.append(self.allocator, .{ .key = key, .val = val });
    }

    fn addTensorF32(self: *SyntheticGgufBuilder, name: []const u8, dims: []const u64, fill: f32) !void {
        var ne: usize = 1;
        for (dims) |d| ne *= @intCast(d);
        const name_dup = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(name_dup);
        const dims_dup = try self.allocator.dupe(u64, dims);
        errdefer self.allocator.free(dims_dup);
        const data = try self.allocator.alloc(f32, ne);
        errdefer self.allocator.free(data);
        for (data, 0..) |*v, idx| {
            const sign: f32 = if (idx % 2 == 0) 1.0 else -1.0;
            v.* = fill * sign;
        }
        try self.tensors.append(self.allocator, .{ .name = name_dup, .dims = dims_dup, .data = data });
    }

    fn build(self: *const SyntheticGgufBuilder) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        // Header: magic "GGUF", version 3, tensor_count, kv_count
        try out.appendSlice(self.allocator, "GGUF");
        try appendInt(&out, self.allocator, u32, 3);
        try appendInt(&out, self.allocator, u64, self.tensors.items.len);
        try appendInt(&out, self.allocator, u64, self.kvs.items.len);

        // KV pairs
        for (self.kvs.items) |kv| {
            try appendStr(&out, self.allocator, kv.key);
            switch (kv.val) {
                .u32 => |v| {
                    try appendInt(&out, self.allocator, u32, 4); // GGUF_TYPE_UINT32
                    try appendInt(&out, self.allocator, u32, v);
                },
                .f32 => |v| {
                    try appendInt(&out, self.allocator, u32, 6); // GGUF_TYPE_FLOAT32
                    try appendInt(&out, self.allocator, u32, @bitCast(v));
                },
                .bool => |v| {
                    try appendInt(&out, self.allocator, u32, 7); // GGUF_TYPE_BOOL
                    try out.append(self.allocator, if (v) 1 else 0);
                },
                .string => |s| {
                    try appendInt(&out, self.allocator, u32, 8); // GGUF_TYPE_STRING
                    try appendStr(&out, self.allocator, s);
                },
            }
        }

        // Tensor infos
        var cur_offset: u64 = 0;
        for (self.tensors.items) |t| {
            try appendStr(&out, self.allocator, t.name);
            try appendInt(&out, self.allocator, u32, @intCast(t.dims.len));
            for (t.dims) |d| try appendInt(&out, self.allocator, u64, d);
            try appendInt(&out, self.allocator, u32, 0); // GGML_TYPE_F32
            try appendInt(&out, self.allocator, u64, cur_offset);
            const nbytes: u64 = @intCast(t.data.len * 4);
            cur_offset = std.mem.alignForward(u64, cur_offset + nbytes, 32);
        }

        // Align to 32 bytes before tensor data
        while (out.items.len % 32 != 0) try out.append(self.allocator, 0);

        // Tensor data
        for (self.tensors.items) |t| {
            const bytes = std.mem.sliceAsBytes(t.data);
            try out.appendSlice(self.allocator, bytes);
            while (out.items.len % 32 != 0) try out.append(self.allocator, 0);
        }

        return out.toOwnedSlice(self.allocator);
    }

    fn appendInt(list: *std.ArrayList(u8), allocator: std.mem.Allocator, comptime T: type, val: T) !void {
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, val, .little);
        try list.appendSlice(allocator, &buf);
    }

    fn appendStr(list: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
        try appendInt(list, allocator, u64, s.len);
        try list.appendSlice(allocator, s);
    }
};

test "SmartTurnHParams rejects unsupported architecture" {
    const allocator = std.testing.allocator;
    var b = SyntheticGgufBuilder{ .allocator = allocator };
    defer b.deinit();
    try b.addKv("general.architecture", .{ .string = "whisper" });
    const bytes = try b.build();
    defer allocator.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(allocator, bytes);
    defer g.deinit();

    try std.testing.expectError(error.UnsupportedArchitecture, SmartTurnHParams.fromGguf(&g));
}

test "SmartTurnModel synthetic tiny GGUF v3 end-to-end" {
    const allocator = std.testing.allocator;

    const max_samples: u32 = 1600; // 0.1s -> 10 mel frames -> 5 encoder frames
    const n_mels: u32 = 8;
    const d_model: u32 = 8;
    const n_heads: u32 = 2;
    const ffn_dim: u32 = 16;
    const pool_h: u32 = 8;
    const cls0_h: u32 = 8;
    const cls1_h: u32 = 4;
    const max_pos: u64 = 16;

    var b = SyntheticGgufBuilder{ .allocator = allocator };
    defer b.deinit();

    try b.addKv("general.architecture", .{ .string = "smart_turn" });
    try b.addKv("stt.smart_turn.max_audio_samples", .{ .u32 = max_samples });
    try b.addKv("stt.smart_turn.threshold", .{ .f32 = 0.5 });
    try b.addKv("stt.smart_turn.waveform_normalize", .{ .bool = true });
    try b.addKv("stt.smart_turn.waveform_normalize_eps", .{ .f32 = 1e-7 });
    try b.addKv("stt.smart_turn.encoder.num_mel_bins", .{ .u32 = n_mels });
    try b.addKv("stt.smart_turn.encoder.n_layers", .{ .u32 = 1 });
    try b.addKv("stt.smart_turn.encoder.d_model", .{ .u32 = d_model });
    try b.addKv("stt.smart_turn.encoder.n_heads", .{ .u32 = n_heads });
    try b.addKv("stt.smart_turn.encoder.ffn_dim", .{ .u32 = ffn_dim });

    // Stem
    try b.addTensorF32("enc.conv.0.weight", &.{ 3, n_mels, d_model }, 0.05);
    try b.addTensorF32("enc.conv.0.bias", &.{d_model}, 0.01);
    try b.addTensorF32("enc.conv.1.weight", &.{ 3, d_model, d_model }, 0.05);
    try b.addTensorF32("enc.conv.1.bias", &.{d_model}, 0.01);
    try b.addTensorF32("enc.pos_emb.weight", &.{ d_model, max_pos }, 0.02);

    // Layer 0
    try b.addTensorF32("enc.blocks.0.norm_attn.weight", &.{d_model}, 1.0);
    try b.addTensorF32("enc.blocks.0.norm_attn.bias", &.{d_model}, 0.0);
    try b.addTensorF32("enc.blocks.0.attn.q.weight", &.{ d_model, d_model }, 0.05);
    try b.addTensorF32("enc.blocks.0.attn.q.bias", &.{d_model}, 0.01);
    try b.addTensorF32("enc.blocks.0.attn.k.weight", &.{ d_model, d_model }, 0.05);
    try b.addTensorF32("enc.blocks.0.attn.v.weight", &.{ d_model, d_model }, 0.05);
    try b.addTensorF32("enc.blocks.0.attn.v.bias", &.{d_model}, 0.01);
    try b.addTensorF32("enc.blocks.0.attn.out.weight", &.{ d_model, d_model }, 0.05);
    try b.addTensorF32("enc.blocks.0.attn.out.bias", &.{d_model}, 0.01);
    try b.addTensorF32("enc.blocks.0.norm_ffn.weight", &.{d_model}, 1.0);
    try b.addTensorF32("enc.blocks.0.norm_ffn.bias", &.{d_model}, 0.0);
    try b.addTensorF32("enc.blocks.0.ffn.fc1.weight", &.{ d_model, ffn_dim }, 0.05);
    try b.addTensorF32("enc.blocks.0.ffn.fc1.bias", &.{ffn_dim}, 0.01);
    try b.addTensorF32("enc.blocks.0.ffn.fc2.weight", &.{ ffn_dim, d_model }, 0.05);
    try b.addTensorF32("enc.blocks.0.ffn.fc2.bias", &.{d_model}, 0.01);

    // Final LN
    try b.addTensorF32("enc.final_norm.weight", &.{d_model}, 1.0);
    try b.addTensorF32("enc.final_norm.bias", &.{d_model}, 0.0);

    // Pooling head
    try b.addTensorF32("head.pool.0.weight", &.{ d_model, pool_h }, 0.05);
    try b.addTensorF32("head.pool.0.bias", &.{pool_h}, 0.01);
    try b.addTensorF32("head.pool.2.weight", &.{pool_h}, 0.05);
    try b.addTensorF32("head.pool.2.bias", &.{1}, 0.0);

    // Classifier head
    try b.addTensorF32("head.cls.0.weight", &.{ d_model, cls0_h }, 0.05);
    try b.addTensorF32("head.cls.0.bias", &.{cls0_h}, 0.01);
    try b.addTensorF32("head.cls.1.weight", &.{cls0_h}, 1.0);
    try b.addTensorF32("head.cls.1.bias", &.{cls0_h}, 0.0);
    try b.addTensorF32("head.cls.4.weight", &.{ cls0_h, cls1_h }, 0.05);
    try b.addTensorF32("head.cls.4.bias", &.{cls1_h}, 0.01);
    try b.addTensorF32("head.cls.6.weight", &.{cls1_h}, 0.05);
    try b.addTensorF32("head.cls.6.bias", &.{1}, 0.1);

    const bytes = try b.build();
    defer allocator.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(allocator, bytes);
    defer g.deinit();

    var model = try SmartTurnModel.initFromGenericGguf(allocator, std.testing.io, &g, 1);
    defer model.deinit();

    // Synthetic 440 Hz sine wave (shorter than max_samples to exercise left-zero-padding)
    var pcm: [800]f32 = undefined;
    for (&pcm, 0..) |*s, i| {
        s.* = 0.5 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    }

    const res = try model.predict(allocator, &pcm);
    try std.testing.expect(!std.math.isNan(res.probability));
    try std.testing.expect(res.probability >= 0.0 and res.probability <= 1.0);
    try std.testing.expectEqual(res.probability >= 0.5, res.is_complete);
}
