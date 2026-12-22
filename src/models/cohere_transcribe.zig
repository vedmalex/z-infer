//! Pure-Zig Cohere Transcribe 2.0 / 2.0-nano inference model (GGUF v3).
//!
//! Architecture:
//! - Frontend: 16 kHz Log-Mel spectrogram (`audio.computeLogMel`, frame-major `[T, F]`).
//! - Pre-Encode: `conv0` + `(sub_n_stages - 1)` depthwise-separable Conv2d + ReLU + linear `pre_encode.out`.
//! - Encoder: `enc_n_layers` Conformer blocks (Pre-RMSNorm, Macaron SwiGLU FF1, NEOX RoPE MHSA,
//!   Conv module with GLU + DWConv1d + RMSNorm + SiLU, Macaron SwiGLU FF2) + `enc.final_norm`.
//! - Decoder: `dec_n_layers` Transformer blocks (Pre-RMSNorm, GQA Self-Attn with NEOX RoPE & KV-Cache,
//!   GQA Cross-Attn with once-per-chunk precomputed K/V, SwiGLU FFN) + `dec.final_norm` + `lm_head`.
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const audio = @import("../core/audio.zig");
const kernels = @import("../core/kernels.zig");
const conformer = @import("../core/conformer.zig");
const metal_gguf = @import("../core/metal_gguf.zig");

const WeightMatrix = conformer.WeightMatrix;
const RopeTable = conformer.RopeTable;
const PackedAct4 = kernels.PackedAct4;

// ============================================================================
// 1. CohereV2HParams
// ============================================================================

pub const CohereV2HParams = struct {
    // Encoder
    enc_n_layers: u32 = 24,
    enc_d_model: u32 = 768,
    enc_n_heads: u32 = 8,
    enc_head_dim: u32 = 96,
    enc_d_ff: u32 = 2304,
    enc_ffn_scale: f32 = 0.5,
    enc_rms_eps: f32 = 1e-5,
    enc_rope_theta: f32 = 10000.0,
    enc_conv_kernel: u32 = 9,
    enc_conv_bn_eps: f32 = 1e-5,
    sub_channels: u32 = 256,
    sub_kernel: u32 = 3,
    sub_stride: u32 = 2,
    sub_n_stages: u32 = 3,
    sub_act_silu: bool = true,
    n_mels: u32 = 128,

    // Decoder
    dec_n_layers: u32 = 4,
    dec_d_model: u32 = 1024,
    dec_n_heads: u32 = 8,
    dec_n_kv_heads: u32 = 4,
    dec_cross_n_heads: u32 = 8,
    dec_head_dim: u32 = 128,
    dec_d_ff: u32 = 3072,
    dec_rms_eps: f32 = 1e-5,
    dec_rope_theta: f32 = 10000.0,
    dec_max_pos: u32 = 4096,
    vocab_size: u32 = 16384,
    decoder_start_token_id: u32 = 13764,
    gen_max_length: u32 = 512,
    eos_id: u32 = 3,
    chunk_max_audio_clip_s: f32 = 35.0,
    auto_language_token_id: u32 = 0,

    pub fn fromGguf(g: *const gguf.GenericGguf) !CohereV2HParams {
        const arch = g.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "cohere_v2")) {
            return error.UnsupportedArchitecture;
        }

        const enc_d_model = g.getU32("stt.cohere_v2.encoder.d_model", 768);
        const enc_n_heads = g.getU32("stt.cohere_v2.encoder.n_heads", 8);
        const default_enc_hd = if (enc_n_heads > 0) enc_d_model / enc_n_heads else 0;

        const dec_d_model = g.getU32("stt.cohere_v2.decoder.d_model", 1024);
        const dec_n_heads = g.getU32("stt.cohere_v2.decoder.n_heads", 8);
        const default_dec_hd = if (dec_n_heads > 0) dec_d_model / dec_n_heads else 0;

        const sub_stride = g.getU32("stt.cohere_v2.encoder.subsampling_stride", 2);
        const sub_factor = g.getU32("stt.cohere_v2.encoder.subsampling_factor", 8);
        var sub_n_stages: u32 = 0;
        if (sub_stride > 1 and sub_factor >= sub_stride) {
            var rem = sub_factor;
            while (rem > 1) : (rem /= sub_stride) {
                sub_n_stages += 1;
            }
        }
        const sub_act = g.getString("stt.cohere_v2.encoder.subsampling_act") orelse "silu";
        const n_mels = g.getU32("stt.cohere_v2.encoder.num_mel_bins", g.getU32("stt.frontend.num_mels", 128));

        const hp = CohereV2HParams{
            .enc_n_layers = g.getU32("stt.cohere_v2.encoder.n_layers", 24),
            .enc_d_model = enc_d_model,
            .enc_n_heads = enc_n_heads,
            .enc_head_dim = g.getU32("stt.cohere_v2.encoder.head_dim", default_enc_hd),
            .enc_d_ff = g.getU32("stt.cohere_v2.encoder.d_ff", 2304),
            .enc_ffn_scale = g.getF32("stt.cohere_v2.encoder.ffn_residual_scale", 0.5),
            .enc_rms_eps = g.getF32("stt.cohere_v2.encoder.rms_norm_eps", 1e-5),
            .enc_rope_theta = g.getF32("stt.cohere_v2.encoder.rope_theta", 10000.0),
            .enc_conv_kernel = g.getU32("stt.cohere_v2.encoder.conv_kernel", 9),
            .enc_conv_bn_eps = g.getF32("stt.cohere_v2.encoder.conv_bn_eps", 1e-5),
            .sub_channels = g.getU32("stt.cohere_v2.encoder.subsampling_channels", 256),
            .sub_kernel = g.getU32("stt.cohere_v2.encoder.subsampling_kernel", 3),
            .sub_stride = sub_stride,
            .sub_n_stages = sub_n_stages,
            .sub_act_silu = std.mem.eql(u8, sub_act, "silu"),
            .n_mels = n_mels,
            .dec_n_layers = g.getU32("stt.cohere_v2.decoder.n_layers", 4),
            .dec_d_model = dec_d_model,
            .dec_n_heads = dec_n_heads,
            .dec_n_kv_heads = g.getU32("stt.cohere_v2.decoder.n_kv_heads", dec_n_heads),
            .dec_cross_n_heads = g.getU32("stt.cohere_v2.decoder.cross_n_heads", dec_n_heads),
            .dec_head_dim = g.getU32("stt.cohere_v2.decoder.head_dim", default_dec_hd),
            .dec_d_ff = g.getU32("stt.cohere_v2.decoder.d_ff", 3072),
            .dec_rms_eps = g.getF32("stt.cohere_v2.decoder.rms_norm_eps", 1e-5),
            .dec_rope_theta = g.getF32("stt.cohere_v2.decoder.rope_theta", 10000.0),
            .dec_max_pos = g.getU32("stt.cohere_v2.decoder.max_position_embeddings", 4096),
            .vocab_size = g.getU32("stt.cohere_v2.decoder.vocab_size", 16384),
            .decoder_start_token_id = g.getU32("stt.cohere_v2.decoder_start_token_id", 13764),
            .gen_max_length = g.getU32("stt.cohere_v2.generation.max_length", 512),
            .eos_id = g.getU32("tokenizer.ggml.eos_token_id", 3),
            .chunk_max_audio_clip_s = g.getF32("stt.cohere_v2.chunk.max_audio_clip_s", 35.0),
            .auto_language_token_id = g.getU32("stt.cohere_v2.prompt.auto_language_token_id", 0),
        };

        if (hp.enc_d_model == 0 or hp.enc_n_heads == 0 or hp.enc_head_dim == 0) return error.InvalidHParams;
        if (hp.enc_head_dim % 2 != 0 or hp.enc_n_heads * hp.enc_head_dim != hp.enc_d_model) return error.InvalidHParams;
        if (hp.enc_d_ff == 0 or hp.enc_conv_kernel == 0) return error.InvalidHParams;
        if (hp.sub_channels == 0 or hp.sub_kernel == 0 or hp.sub_stride == 0 or hp.sub_n_stages == 0 or hp.n_mels == 0) return error.InvalidHParams;

        if (hp.dec_d_model == 0 or hp.dec_n_heads == 0 or hp.dec_n_kv_heads == 0 or hp.dec_cross_n_heads == 0 or hp.dec_head_dim == 0) return error.InvalidHParams;
        if (hp.dec_head_dim % 2 != 0 or hp.dec_n_heads * hp.dec_head_dim != hp.dec_d_model) return error.InvalidHParams;
        if (hp.dec_n_heads % hp.dec_n_kv_heads != 0 or hp.dec_n_heads % hp.dec_cross_n_heads != 0) return error.InvalidHParams;
        if (hp.dec_d_ff == 0 or hp.dec_max_pos == 0 or hp.vocab_size == 0 or hp.gen_max_length == 0) return error.InvalidHParams;
        if (hp.decoder_start_token_id >= hp.vocab_size) return error.InvalidHParams;
        if (!(hp.chunk_max_audio_clip_s > 0.0)) return error.InvalidHParams;

        return hp;
    }

    pub fn subsampledDim(self: CohereV2HParams, in_dim: usize) usize {
        var d = in_dim;
        const pad = self.sub_kernel / 2;
        for (0..self.sub_n_stages) |_| {
            if (d + 2 * pad < self.sub_kernel) return 0;
            d = (d + 2 * pad - self.sub_kernel) / self.sub_stride + 1;
        }
        return d;
    }

    pub fn effectiveMaxSeq(self: CohereV2HParams) usize {
        const gen_plus_prompt: usize = @as(usize, self.gen_max_length) + 1;
        return @min(@as(usize, self.dec_max_pos), gen_plus_prompt);
    }
};

// ============================================================================
// 2. Local Kernels (ReLU, DWConv2d+ReLU, GLU, DWConv1d, SwiGLU, Attention)
// ============================================================================

pub fn reluInPlace(x: []f32) void {
    const V8 = @Vector(8, f32);
    const zero_v: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 7 < x.len) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        x[i..][0..8].* = @max(v, zero_v);
    }
    while (i < x.len) : (i += 1) {
        if (x[i] < 0.0) x[i] = 0.0;
    }
}

/// Depthwise 2D convolution over CHW `[C, H, W]` with `[C, k_h, k_w]` weights
/// and optional per-channel bias `[C]` (no fused activation).
pub fn depthwiseConv2d(
    out: []f32,
    in: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    channels: usize,
    in_h: usize,
    in_w: usize,
    k_h: usize,
    k_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) void {
    depthwiseConv2dRange(out, in, weight, bias, in_h, in_w, k_h, k_w, stride_h, stride_w, pad_h, pad_w, 0, channels);
}

fn depthwiseConv2dRange(
    out: []f32,
    in: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    in_h: usize,
    in_w: usize,
    k_h: usize,
    k_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    c_start: usize,
    c_end: usize,
) void {
    std.debug.assert(stride_h > 0 and stride_w > 0);
    std.debug.assert(in_h + 2 * pad_h >= k_h);
    std.debug.assert(in_w + 2 * pad_w >= k_w);

    const out_h = (in_h + 2 * pad_h - k_h) / stride_h + 1;
    const out_w = (in_w + 2 * pad_w - k_w) / stride_w + 1;
    const in_plane_size = in_h * in_w;
    const out_plane_size = out_h * out_w;
    const k_size = k_h * k_w;

    for (c_start..c_end) |c| {
        const in_plane = in[c * in_plane_size .. (c + 1) * in_plane_size];
        const out_plane = out[c * out_plane_size .. (c + 1) * out_plane_size];
        const w_c = weight[c * k_size .. (c + 1) * k_size];
        const b_val: f32 = if (bias) |b| b[c] else 0.0;

        for (0..out_h) |oh| {
            const ih_base: isize = @as(isize, @intCast(oh * stride_h)) - @as(isize, @intCast(pad_h));
            const out_row = out_plane[oh * out_w .. (oh + 1) * out_w];
            for (0..out_w) |ow| {
                const iw_base: isize = @as(isize, @intCast(ow * stride_w)) - @as(isize, @intCast(pad_w));
                var acc: f32 = b_val;
                for (0..k_h) |kh| {
                    const ih_s = ih_base + @as(isize, @intCast(kh));
                    if (ih_s < 0 or ih_s >= @as(isize, @intCast(in_h))) continue;
                    const ih: usize = @intCast(ih_s);
                    const in_row = in_plane[ih * in_w .. (ih + 1) * in_w];
                    for (0..k_w) |kw| {
                        const iw_s = iw_base + @as(isize, @intCast(kw));
                        if (iw_s < 0 or iw_s >= @as(isize, @intCast(in_w))) continue;
                        const iw: usize = @intCast(iw_s);
                        acc = @mulAdd(f32, in_row[iw], w_c[kh * k_w + kw], acc);
                    }
                }
                out_row[ow] = acc;
            }
        }
    }
}

fn depthwiseConv2dParallel(
    pool: ?*kernels.ThreadPool,
    out: []f32,
    in: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    channels: usize,
    in_h: usize,
    in_w: usize,
    k_h: usize,
    k_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) void {
    const tile: usize = 16;
    if (pool) |p| {
        if (p.n_workers > 0 and channels > tile) {
            const Ctx = struct {
                out: []f32,
                in: []const f32,
                weight: []const f32,
                bias: ?[]const f32,
                channels: usize,
                in_h: usize,
                in_w: usize,
                k_h: usize,
                k_w: usize,
                stride_h: usize,
                stride_w: usize,
                pad_h: usize,
                pad_w: usize,
                next_c: std.atomic.Value(usize),
            };
            const worker = struct {
                fn run(raw: *const anyopaque, _: usize, _: usize) void {
                    const c: *Ctx = @ptrCast(@alignCast(@constCast(raw)));
                    while (true) {
                        const c0 = c.next_c.fetchAdd(tile, .monotonic);
                        if (c0 >= c.channels) break;
                        const c1 = @min(c0 + tile, c.channels);
                        depthwiseConv2dRange(c.out, c.in, c.weight, c.bias, c.in_h, c.in_w, c.k_h, c.k_w, c.stride_h, c.stride_w, c.pad_h, c.pad_w, c0, c1);
                    }
                }
            }.run;
            var ctx = Ctx{
                .out = out,
                .in = in,
                .weight = weight,
                .bias = bias,
                .channels = channels,
                .in_h = in_h,
                .in_w = in_w,
                .k_h = k_h,
                .k_w = k_w,
                .stride_h = stride_h,
                .stride_w = stride_w,
                .pad_h = pad_h,
                .pad_w = pad_w,
                .next_c = .init(0),
            };
            p.dispatch(worker, @ptrCast(&ctx));
            return;
        }
    }
    depthwiseConv2dRange(out, in, weight, bias, in_h, in_w, k_h, k_w, stride_h, stride_w, pad_h, pad_w, 0, channels);
}

fn affineNormRows(
    dst: []f32,
    src: []const f32,
    t_len: usize,
    d_model: usize,
    scale: []const f32,
    shift: []const f32,
) void {
    const V8 = @Vector(8, f32);
    for (0..t_len) |t| {
        const s_row = src[t * d_model ..][0..d_model];
        const d_row = dst[t * d_model ..][0..d_model];
        var i: usize = 0;
        while (i + 7 < d_model) : (i += 8) {
            const xv: V8 = s_row[i..][0..8].*;
            const sv: V8 = scale[i..][0..8].*;
            const bv: V8 = shift[i..][0..8].*;
            d_row[i..][0..8].* = @mulAdd(V8, xv, sv, bv);
        }
        while (i < d_model) : (i += 1) {
            d_row[i] = @mulAdd(f32, s_row[i], scale[i], shift[i]);
        }
    }
}

fn rmsNormRows(
    dst: []f32,
    src: []const f32,
    t_len: usize,
    d_model: usize,
    weight: []const f32,
    eps: f32,
) void {
    for (0..t_len) |t| {
        const off = t * d_model;
        kernels.rmsNorm(src[off .. off + d_model], dst[off .. off + d_model], weight.ptr, eps);
    }
}

fn swigluInPlace(gate: []f32, up: []const f32) void {
    std.debug.assert(gate.len == up.len);
    kernels.siluInPlace(gate);
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 7 < gate.len) : (i += 8) {
        const g: V8 = gate[i..][0..8].*;
        const u: V8 = up[i..][0..8].*;
        gate[i..][0..8].* = g * u;
    }
    while (i < gate.len) : (i += 1) {
        gate[i] *= up[i];
    }
}

fn gluFastExp(dst: []f32, src: []const f32, t_len: usize, d_model: usize) void {
    const V4 = @Vector(4, f32);
    const ones: V4 = @splat(1.0);
    for (0..t_len) |t| {
        const a = src[t * 2 * d_model ..][0..d_model];
        const b = src[t * 2 * d_model + d_model ..][0..d_model];
        const out = dst[t * d_model ..][0..d_model];
        var i: usize = 0;
        while (i + 4 <= d_model) : (i += 4) {
            const av: V4 = a[i..][0..4].*;
            const bv: V4 = b[i..][0..4].*;
            out[i..][0..4].* = av / (ones + kernels.fastExp4(-bv));
        }
        if (i < d_model) {
            var a_tail: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
            var b_tail: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
            const rem = d_model - i;
            for (0..rem) |k| {
                a_tail[k] = a[i + k];
                b_tail[k] = b[i + k];
            }
            const res: [4]f32 = @as(V4, a_tail) / (ones + kernels.fastExp4(-@as(V4, b_tail)));
            for (0..rem) |k| out[i + k] = res[k];
        }
    }
}

fn depthwiseConv1d(
    dst: []f32,
    src: []const f32,
    t_len: usize,
    d_model: usize,
    kernel_w: []const f32,
    bias: ?[]const f32,
    conv_kernel: usize,
) void {
    const pad: isize = @intCast(conv_kernel / 2);
    const t_len_i: isize = @intCast(t_len);
    for (0..t_len) |t| {
        const out_row = dst[t * d_model ..][0..d_model];
        if (bias) |b| {
            @memcpy(out_row, b);
        } else {
            @memset(out_row, 0.0);
        }
        const ti_base: isize = @as(isize, @intCast(t)) - pad;
        for (0..conv_kernel) |ki| {
            const ti_s = ti_base + @as(isize, @intCast(ki));
            if (ti_s >= 0 and ti_s < t_len_i) {
                const ti: usize = @intCast(ti_s);
                const in_row = src[ti * d_model ..][0..d_model];
                for (0..d_model) |c| {
                    out_row[c] = @mulAdd(f32, in_row[c], kernel_w[c * conv_kernel + ki], out_row[c]);
                }
            }
        }
    }
}

fn attentionHeadOnlineSoftmax(
    q_h: []const f32,
    k_h: []const f32,
    v_h: []const f32,
    out_h: []f32,
    t_len: usize,
    head_dim: usize,
    scale: f32,
) void {
    const V4 = @Vector(4, f32);
    const V8 = @Vector(8, f32);
    const neg_inf = -std.math.inf(f32);

    for (0..t_len) |tq| {
        const q_vec = q_h[tq * head_dim ..][0..head_dim];
        const out_vec = out_h[tq * head_dim ..][0..head_dim];
        @memset(out_vec, 0.0);

        var m: f32 = neg_inf;
        var l: f32 = 0.0;

        var tk: usize = 0;
        while (tk < t_len) : (tk += 4) {
            var s_arr: [4]f32 = .{ neg_inf, neg_inf, neg_inf, neg_inf };
            inline for (0..4) |lane| {
                if (tk + lane < t_len) {
                    const k_vec = k_h[(tk + lane) * head_dim ..][0..head_dim];
                    s_arr[lane] = kernels.dotF32(q_vec, k_vec) * scale;
                }
            }
            const chunk_max = @max(@max(s_arr[0], s_arr[1]), @max(s_arr[2], s_arr[3]));
            const m_new = @max(m, chunk_max);

            const alpha: f32 = if (m > neg_inf)
                kernels.fastExp4(.{ m - m_new, 0.0, 0.0, 0.0 })[0]
            else
                0.0;

            const s_v: V4 = s_arr;
            const m_v: V4 = @splat(m_new);
            var p_arr: [4]f32 = kernels.fastExp4(s_v - m_v);
            inline for (0..4) |lane| {
                if (tk + lane >= t_len) p_arr[lane] = 0.0;
            }

            if (alpha != 1.0) {
                const av: V8 = @splat(alpha);
                var d: usize = 0;
                while (d + 7 < head_dim) : (d += 8) {
                    const ov: V8 = out_vec[d..][0..8].*;
                    out_vec[d..][0..8].* = ov * av;
                }
                while (d < head_dim) : (d += 1) {
                    out_vec[d] *= alpha;
                }
            }

            l = l * alpha + (p_arr[0] + p_arr[1] + p_arr[2] + p_arr[3]);
            inline for (0..4) |lane| {
                if (tk + lane < t_len) {
                    const v_vec = v_h[(tk + lane) * head_dim ..][0..head_dim];
                    kernels.axpyF32(out_vec, v_vec, p_arr[lane]);
                }
            }
            m = m_new;
        }

        const inv_l: f32 = if (l > 0.0) 1.0 / l else 0.0;
        const iv: V8 = @splat(inv_l);
        var d: usize = 0;
        while (d + 7 < head_dim) : (d += 8) {
            const ov: V8 = out_vec[d..][0..8].*;
            out_vec[d..][0..8].* = ov * iv;
        }
        while (d < head_dim) : (d += 1) {
            out_vec[d] *= inv_l;
        }
    }
}

/// Single-query online softmax attention over `[kv_len, head_dim]` K/V cache (0 allocations).
fn singleQueryOnlineSoftmax(
    q_vec: []const f32,
    k_cache_h: []const f32,
    v_cache_h: []const f32,
    out_vec: []f32,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
) void {
    const V4 = @Vector(4, f32);
    const V8 = @Vector(8, f32);
    const neg_inf = -std.math.inf(f32);

    @memset(out_vec, 0.0);
    if (kv_len == 0) return;

    var m: f32 = neg_inf;
    var l: f32 = 0.0;

    var tk: usize = 0;
    while (tk < kv_len) : (tk += 4) {
        var s_arr: [4]f32 = .{ neg_inf, neg_inf, neg_inf, neg_inf };
        inline for (0..4) |lane| {
            if (tk + lane < kv_len) {
                const k_vec = k_cache_h[(tk + lane) * head_dim ..][0..head_dim];
                s_arr[lane] = kernels.dotF32(q_vec, k_vec) * scale;
            }
        }
        const chunk_max = @max(@max(s_arr[0], s_arr[1]), @max(s_arr[2], s_arr[3]));
        const m_new = @max(m, chunk_max);

        const alpha: f32 = if (m > neg_inf)
            kernels.fastExp4(.{ m - m_new, 0.0, 0.0, 0.0 })[0]
        else
            0.0;

        const s_v: V4 = s_arr;
        const m_v: V4 = @splat(m_new);
        var p_arr: [4]f32 = kernels.fastExp4(s_v - m_v);
        inline for (0..4) |lane| {
            if (tk + lane >= kv_len) p_arr[lane] = 0.0;
        }

        if (alpha != 1.0) {
            const av: V8 = @splat(alpha);
            var d: usize = 0;
            while (d + 7 < head_dim) : (d += 8) {
                const ov: V8 = out_vec[d..][0..8].*;
                out_vec[d..][0..8].* = ov * av;
            }
            while (d < head_dim) : (d += 1) {
                out_vec[d] *= alpha;
            }
        }

        l = l * alpha + (p_arr[0] + p_arr[1] + p_arr[2] + p_arr[3]);
        inline for (0..4) |lane| {
            if (tk + lane < kv_len) {
                const v_vec = v_cache_h[(tk + lane) * head_dim ..][0..head_dim];
                kernels.axpyF32(out_vec, v_vec, p_arr[lane]);
            }
        }
        m = m_new;
    }

    const inv_l: f32 = if (l > 0.0) 1.0 / l else 0.0;
    const iv: V8 = @splat(inv_l);
    var d: usize = 0;
    while (d + 7 < head_dim) : (d += 8) {
        const ov: V8 = out_vec[d..][0..8].*;
        out_vec[d..][0..8].* = ov * iv;
    }
    while (d < head_dim) : (d += 1) {
        out_vec[d] *= inv_l;
    }
}

const EncAttnCtx = struct {
    q_hm: []const f32,
    k_hm: []const f32,
    v_hm: []const f32,
    out_hm: []f32,
    t_len: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
    next_head: std.atomic.Value(usize),
};

fn encAttnWorker(raw_ctx: *const anyopaque, _: usize, _: usize) void {
    const ctx: *EncAttnCtx = @ptrCast(@alignCast(@constCast(raw_ctx)));
    const head_stride = ctx.t_len * ctx.head_dim;
    while (true) {
        const h = ctx.next_head.fetchAdd(1, .monotonic);
        if (h >= ctx.n_heads) break;
        const off = h * head_stride;
        attentionHeadOnlineSoftmax(
            ctx.q_hm[off .. off + head_stride],
            ctx.k_hm[off .. off + head_stride],
            ctx.v_hm[off .. off + head_stride],
            ctx.out_hm[off .. off + head_stride],
            ctx.t_len,
            ctx.head_dim,
            ctx.scale,
        );
    }
}

/// Deterministic argmax (strict `>`, so ties always pick the lowest index).
fn argmaxDeterministic(logits: []const f32) u32 {
    std.debug.assert(logits.len > 0);
    var best_idx: usize = 0;
    var best_val: f32 = logits[0];
    for (logits[1..], 1..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

// ============================================================================
// 3. Weights Structures
// ============================================================================

const DwSepStageWeights = struct {
    dw_w: []f32, // [C, k, k]
    dw_b: ?[]f32, // [C]
    pw_w: []f32, // [C, C, 1, 1]
    pw_b: ?[]f32, // [C]

    fn deinit(self: *DwSepStageWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.dw_w);
        if (self.dw_b) |b| allocator.free(b);
        allocator.free(self.pw_w);
        if (self.pw_b) |b| allocator.free(b);
    }
};

const PreEncodeWeights = struct {
    conv0_w: []f32, // [C, 1, k, k]
    conv0_b: ?[]f32, // [C]
    stages: []DwSepStageWeights,
    out_w: WeightMatrix, // [enc_d_model, C * F']
    out_b: ?[]f32, // [enc_d_model]

    fn deinit(self: *PreEncodeWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.conv0_w);
        if (self.conv0_b) |b| allocator.free(b);
        for (self.stages) |*s| s.deinit(allocator);
        allocator.free(self.stages);
        if (self.out_b) |b| allocator.free(b);
    }
};

const EncLayerWeights = struct {
    ff1_norm: []f32,
    ff1_gate: WeightMatrix,
    ff1_gate_b: ?[]f32,
    ff1_up: WeightMatrix,
    ff1_up_b: ?[]f32,
    ff1_down: WeightMatrix,
    ff1_down_b: ?[]f32,

    attn_norm: []f32,
    attn_q: WeightMatrix,
    attn_k: WeightMatrix,
    attn_v: WeightMatrix,
    attn_out: WeightMatrix,
    attn_out_b: ?[]f32,
    attn_q_norm: ?[]f32,
    attn_k_norm: ?[]f32,

    conv_norm: []f32,
    conv_pw1: WeightMatrix,
    conv_pw1_b: ?[]f32,
    conv_dw_w: []f32,
    conv_dw_b: ?[]f32,
    conv_bn_scale: []f32,
    conv_bn_shift: []f32,
    conv_pw2: WeightMatrix,
    conv_pw2_b: ?[]f32,

    ff2_norm: []f32,
    ff2_gate: WeightMatrix,
    ff2_gate_b: ?[]f32,
    ff2_up: WeightMatrix,
    ff2_up_b: ?[]f32,
    ff2_down: WeightMatrix,
    ff2_down_b: ?[]f32,

    fn deinit(self: *EncLayerWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.ff1_norm);
        if (self.ff1_gate_b) |b| allocator.free(b);
        if (self.ff1_up_b) |b| allocator.free(b);
        if (self.ff1_down_b) |b| allocator.free(b);
        allocator.free(self.attn_norm);
        if (self.attn_out_b) |b| allocator.free(b);
        if (self.attn_q_norm) |b| allocator.free(b);
        if (self.attn_k_norm) |b| allocator.free(b);
        allocator.free(self.conv_norm);
        if (self.conv_pw1_b) |b| allocator.free(b);
        allocator.free(self.conv_dw_w);
        if (self.conv_dw_b) |b| allocator.free(b);
        allocator.free(self.conv_bn_scale);
        allocator.free(self.conv_bn_shift);
        if (self.conv_pw2_b) |b| allocator.free(b);
        allocator.free(self.ff2_norm);
        if (self.ff2_gate_b) |b| allocator.free(b);
        if (self.ff2_up_b) |b| allocator.free(b);
        if (self.ff2_down_b) |b| allocator.free(b);
    }
};

const DecLayerWeights = struct {
    attn_norm: []f32,
    attn_q: WeightMatrix,
    attn_k: WeightMatrix,
    attn_v: WeightMatrix,
    attn_out: WeightMatrix,
    self_q_norm: ?[]f32,
    self_k_norm: ?[]f32,

    cross_norm: []f32,
    cross_q: WeightMatrix,
    cross_k: WeightMatrix,
    cross_v: WeightMatrix,
    cross_out: WeightMatrix,
    cross_q_norm: ?[]f32,
    cross_k_norm: ?[]f32,

    ffn_norm: []f32,
    ffn_gate: WeightMatrix,
    ffn_up: WeightMatrix,
    ffn_down: WeightMatrix,

    fn deinit(self: *DecLayerWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.attn_norm);
        if (self.self_q_norm) |b| allocator.free(b);
        if (self.self_k_norm) |b| allocator.free(b);
        allocator.free(self.cross_norm);
        if (self.cross_q_norm) |b| allocator.free(b);
        if (self.cross_k_norm) |b| allocator.free(b);
        allocator.free(self.ffn_norm);
    }
};

// ============================================================================
// 4. Scratch Buffers (0 allocations inside decodeStep)
// ============================================================================

const EncScratch = struct {
    max_t: usize,
    norm_buf: []f32,
    ff_gate: []f32,
    ff_up: []f32,
    proj_out: []f32,
    q_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    q_hm: []f32,
    k_hm: []f32,
    v_hm: []f32,
    attn_out_hm: []f32,
    conv_pw1_buf: []f32,
    conv_glu_buf: []f32,
    conv_dw_buf: []f32,
    packed_act: []PackedAct4,

    fn init(allocator: std.mem.Allocator, max_t: usize, hp: CohereV2HParams) !EncScratch {
        const d_model: usize = hp.enc_d_model;
        const d_ff: usize = hp.enc_d_ff;
        const td = try std.math.mul(usize, max_t, d_model);
        const tff = try std.math.mul(usize, max_t, d_ff);
        const t2d = try std.math.mul(usize, td, 2);
        const max_in_dim = @max(d_model, d_ff);
        const n_chunks = (max_t + 3) / 4;
        const n_packed = n_chunks * (max_in_dim / 32);

        const norm_buf = try allocator.alloc(f32, td);
        errdefer allocator.free(norm_buf);
        const ff_gate = try allocator.alloc(f32, tff);
        errdefer allocator.free(ff_gate);
        const ff_up = try allocator.alloc(f32, tff);
        errdefer allocator.free(ff_up);
        const proj_out = try allocator.alloc(f32, td);
        errdefer allocator.free(proj_out);
        const q_buf = try allocator.alloc(f32, td);
        errdefer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, td);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, td);
        errdefer allocator.free(v_buf);
        const q_hm = try allocator.alloc(f32, td);
        errdefer allocator.free(q_hm);
        const k_hm = try allocator.alloc(f32, td);
        errdefer allocator.free(k_hm);
        const v_hm = try allocator.alloc(f32, td);
        errdefer allocator.free(v_hm);
        const attn_out_hm = try allocator.alloc(f32, td);
        errdefer allocator.free(attn_out_hm);
        const conv_pw1_buf = try allocator.alloc(f32, t2d);
        errdefer allocator.free(conv_pw1_buf);
        const conv_glu_buf = try allocator.alloc(f32, td);
        errdefer allocator.free(conv_glu_buf);
        const conv_dw_buf = try allocator.alloc(f32, td);
        errdefer allocator.free(conv_dw_buf);
        const packed_act: []PackedAct4 = if (n_packed > 0) try allocator.alloc(PackedAct4, n_packed) else &.{};
        errdefer if (packed_act.len > 0) allocator.free(packed_act);

        return .{
            .max_t = max_t,
            .norm_buf = norm_buf,
            .ff_gate = ff_gate,
            .ff_up = ff_up,
            .proj_out = proj_out,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .q_hm = q_hm,
            .k_hm = k_hm,
            .v_hm = v_hm,
            .attn_out_hm = attn_out_hm,
            .conv_pw1_buf = conv_pw1_buf,
            .conv_glu_buf = conv_glu_buf,
            .conv_dw_buf = conv_dw_buf,
            .packed_act = packed_act,
        };
    }

    fn deinit(self: *EncScratch, allocator: std.mem.Allocator) void {
        allocator.free(self.norm_buf);
        allocator.free(self.ff_gate);
        allocator.free(self.ff_up);
        allocator.free(self.proj_out);
        allocator.free(self.q_buf);
        allocator.free(self.k_buf);
        allocator.free(self.v_buf);
        allocator.free(self.q_hm);
        allocator.free(self.k_hm);
        allocator.free(self.v_hm);
        allocator.free(self.attn_out_hm);
        allocator.free(self.conv_pw1_buf);
        allocator.free(self.conv_glu_buf);
        allocator.free(self.conv_dw_buf);
        if (self.packed_act.len > 0) allocator.free(self.packed_act);
    }

    fn maybePack(self: *EncScratch, x_mat: []const f32, n_tokens: usize, in_dim: usize, needed: bool) ?[]const PackedAct4 {
        if (!needed or in_dim % 32 != 0 or self.packed_act.len == 0) return null;
        const n_blocks = in_dim / 32;
        const n_chunks = (n_tokens + 3) / 4;
        const count = n_chunks * n_blocks;
        if (count > self.packed_act.len) return null;
        kernels.quantizeMatrixPacked4(x_mat.ptr, self.packed_act.ptr, n_tokens, in_dim);
        return self.packed_act[0..count];
    }
};

const DecState = struct {
    effective_max_seq: usize,
    kv_len: usize = 0,

    // Self-attention KV cache: [dec_n_layers * dec_n_kv_heads * effective_max_seq * dec_head_dim]
    self_k: []f32,
    self_v: []f32,

    // Reusable per-step scratch (0 allocations in decodeStep)
    x: []f32, // [dec_d_model]
    norm: []f32, // [dec_d_model]
    q: []f32, // [dec_d_model]
    k_step: []f32, // [dec_n_kv_heads * dec_head_dim]
    v_step: []f32, // [dec_n_kv_heads * dec_head_dim]
    attn_out: []f32, // [dec_d_model]
    proj: []f32, // [dec_d_model]
    ff_gate: []f32, // [dec_d_ff]
    ff_up: []f32, // [dec_d_ff]
    logits: []f32, // [vocab_size]
    packed_act: []PackedAct4,

    fn init(allocator: std.mem.Allocator, hp: CohereV2HParams) !DecState {
        const eff_max = hp.effectiveMaxSeq();
        const kv_dim: usize = @as(usize, hp.dec_n_kv_heads) * @as(usize, hp.dec_head_dim);
        const cache_total = try std.math.mul(usize, try std.math.mul(usize, hp.dec_n_layers, eff_max), kv_dim);
        const max_in_dim = @max(@as(usize, hp.dec_d_model), @as(usize, hp.dec_d_ff));
        const n_packed = max_in_dim / 32;

        const self_k = try allocator.alloc(f32, cache_total);
        errdefer allocator.free(self_k);
        const self_v = try allocator.alloc(f32, cache_total);
        errdefer allocator.free(self_v);
        const x = try allocator.alloc(f32, hp.dec_d_model);
        errdefer allocator.free(x);
        const norm = try allocator.alloc(f32, hp.dec_d_model);
        errdefer allocator.free(norm);
        const q = try allocator.alloc(f32, hp.dec_d_model);
        errdefer allocator.free(q);
        const k_step = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(k_step);
        const v_step = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(v_step);
        const attn_out = try allocator.alloc(f32, hp.dec_d_model);
        errdefer allocator.free(attn_out);
        const proj = try allocator.alloc(f32, hp.dec_d_model);
        errdefer allocator.free(proj);
        const ff_gate = try allocator.alloc(f32, hp.dec_d_ff);
        errdefer allocator.free(ff_gate);
        const ff_up = try allocator.alloc(f32, hp.dec_d_ff);
        errdefer allocator.free(ff_up);
        const logits = try allocator.alloc(f32, hp.vocab_size);
        errdefer allocator.free(logits);
        const packed_act: []PackedAct4 = if (n_packed > 0) try allocator.alloc(PackedAct4, n_packed) else &.{};
        errdefer if (packed_act.len > 0) allocator.free(packed_act);

        return .{
            .effective_max_seq = eff_max,
            .kv_len = 0,
            .self_k = self_k,
            .self_v = self_v,
            .x = x,
            .norm = norm,
            .q = q,
            .k_step = k_step,
            .v_step = v_step,
            .attn_out = attn_out,
            .proj = proj,
            .ff_gate = ff_gate,
            .ff_up = ff_up,
            .logits = logits,
            .packed_act = packed_act,
        };
    }

    fn deinit(self: *DecState, allocator: std.mem.Allocator) void {
        allocator.free(self.self_k);
        allocator.free(self.self_v);
        allocator.free(self.x);
        allocator.free(self.norm);
        allocator.free(self.q);
        allocator.free(self.k_step);
        allocator.free(self.v_step);
        allocator.free(self.attn_out);
        allocator.free(self.proj);
        allocator.free(self.ff_gate);
        allocator.free(self.ff_up);
        allocator.free(self.logits);
        if (self.packed_act.len > 0) allocator.free(self.packed_act);
    }

    fn reset(self: *DecState) void {
        self.kv_len = 0;
    }

    fn maybePack(self: *DecState, x_vec: []const f32, in_dim: usize, needed: bool) ?[]const PackedAct4 {
        if (!needed or in_dim % 32 != 0 or self.packed_act.len == 0) return null;
        const n_blocks = in_dim / 32;
        if (n_blocks > self.packed_act.len) return null;
        kernels.quantizeMatrixPacked4(x_vec.ptr, self.packed_act.ptr, 1, in_dim);
        return self.packed_act[0..n_blocks];
    }
};

pub const MAX_DECODE_BATCH: usize = 8;

const BatchDecState = struct {
    cap_b: usize,
    effective_max_seq: usize,

    // Self-attention KV cache: [cap_b * dec_n_layers * dec_n_kv_heads * effective_max_seq * dec_head_dim]
    self_k: []f32,
    self_v: []f32,

    // Reusable per-step batched scratch (0 allocations inside decodeStepBatch)
    x: []f32, // [cap_b * dec_d_model]
    norm: []f32, // [cap_b * dec_d_model]
    q: []f32, // [cap_b * dec_d_model]
    k_step: []f32, // [cap_b * dec_n_kv_heads * dec_head_dim]
    v_step: []f32, // [cap_b * dec_n_kv_heads * dec_head_dim]
    attn_out: []f32, // [cap_b * dec_d_model]
    proj: []f32, // [cap_b * dec_d_model]
    ff_gate: []f32, // [cap_b * dec_d_ff]
    ff_up: []f32, // [cap_b * dec_d_ff]
    logits: []f32, // [cap_b * vocab_size]
    packed_act: []PackedAct4,

    fn init(allocator: std.mem.Allocator, hp: CohereV2HParams, cap_b: usize) !BatchDecState {
        std.debug.assert(cap_b >= 1 and cap_b <= MAX_DECODE_BATCH);
        const eff_max = hp.effectiveMaxSeq();
        const d_model: usize = hp.dec_d_model;
        const d_ff: usize = hp.dec_d_ff;
        const kv_dim: usize = @as(usize, hp.dec_n_kv_heads) * @as(usize, hp.dec_head_dim);
        const slot_cache = try std.math.mul(usize, try std.math.mul(usize, hp.dec_n_layers, eff_max), kv_dim);
        const cache_total = try std.math.mul(usize, cap_b, slot_cache);
        const max_in_dim = @max(d_model, d_ff);
        const n_chunks = (cap_b + 3) / 4;
        const n_packed = n_chunks * (max_in_dim / 32);

        const self_k = try allocator.alloc(f32, cache_total);
        errdefer allocator.free(self_k);
        const self_v = try allocator.alloc(f32, cache_total);
        errdefer allocator.free(self_v);
        const x = try allocator.alloc(f32, try std.math.mul(usize, cap_b, d_model));
        errdefer allocator.free(x);
        const norm = try allocator.alloc(f32, try std.math.mul(usize, cap_b, d_model));
        errdefer allocator.free(norm);
        const q = try allocator.alloc(f32, try std.math.mul(usize, cap_b, d_model));
        errdefer allocator.free(q);
        const k_step = try allocator.alloc(f32, try std.math.mul(usize, cap_b, kv_dim));
        errdefer allocator.free(k_step);
        const v_step = try allocator.alloc(f32, try std.math.mul(usize, cap_b, kv_dim));
        errdefer allocator.free(v_step);
        const attn_out = try allocator.alloc(f32, try std.math.mul(usize, cap_b, d_model));
        errdefer allocator.free(attn_out);
        const proj = try allocator.alloc(f32, try std.math.mul(usize, cap_b, d_model));
        errdefer allocator.free(proj);
        const ff_gate = try allocator.alloc(f32, try std.math.mul(usize, cap_b, d_ff));
        errdefer allocator.free(ff_gate);
        const ff_up = try allocator.alloc(f32, try std.math.mul(usize, cap_b, d_ff));
        errdefer allocator.free(ff_up);
        const logits = try allocator.alloc(f32, try std.math.mul(usize, cap_b, hp.vocab_size));
        errdefer allocator.free(logits);
        const packed_act: []PackedAct4 = if (n_packed > 0) try allocator.alloc(PackedAct4, n_packed) else &.{};
        errdefer if (packed_act.len > 0) allocator.free(packed_act);

        return .{
            .cap_b = cap_b,
            .effective_max_seq = eff_max,
            .self_k = self_k,
            .self_v = self_v,
            .x = x,
            .norm = norm,
            .q = q,
            .k_step = k_step,
            .v_step = v_step,
            .attn_out = attn_out,
            .proj = proj,
            .ff_gate = ff_gate,
            .ff_up = ff_up,
            .logits = logits,
            .packed_act = packed_act,
        };
    }

    fn deinit(self: *BatchDecState, allocator: std.mem.Allocator) void {
        allocator.free(self.self_k);
        allocator.free(self.self_v);
        allocator.free(self.x);
        allocator.free(self.norm);
        allocator.free(self.q);
        allocator.free(self.k_step);
        allocator.free(self.v_step);
        allocator.free(self.attn_out);
        allocator.free(self.proj);
        allocator.free(self.ff_gate);
        allocator.free(self.ff_up);
        allocator.free(self.logits);
        if (self.packed_act.len > 0) allocator.free(self.packed_act);
    }

    fn maybePack(self: *BatchDecState, x_mat: []const f32, n_tokens: usize, in_dim: usize, needed: bool) ?[]const PackedAct4 {
        if (!needed or in_dim % 32 != 0 or self.packed_act.len == 0) return null;
        const n_blocks = in_dim / 32;
        const n_chunks = (n_tokens + 3) / 4;
        const count = n_chunks * n_blocks;
        if (count > self.packed_act.len) return null;
        kernels.quantizeMatrixPacked4(x_mat.ptr, self.packed_act.ptr, n_tokens, in_dim);
        return self.packed_act[0..count];
    }
};

// ============================================================================
// 5. Public API: TranscribeOptions, TranscribeResult, CohereTranscribeModel
// ============================================================================

pub const TranscribeOptions = struct {
    max_tokens: ?u32 = null,
    batch_size: usize = MAX_DECODE_BATCH,
    lang: ?[]const u8 = null,
};

pub const TranscribeResult = struct {
    text: []u8,
    tokens: []u32,

    pub fn deinit(self: *TranscribeResult, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.tokens);
        self.text = &.{};
        self.tokens = &.{};
    }
};

pub const CohereTranscribeModel = struct {
    allocator: std.mem.Allocator,
    hp: CohereV2HParams,
    owned_gguf: ?gguf.GenericGguf = null,

    pre_encode: PreEncodeWeights,
    enc_layers: []EncLayerWeights,
    enc_final_norm: []f32,
    enc_proj_w: ?WeightMatrix = null,
    enc_proj_b: ?[]f32 = null,

    dec_token_embd: WeightMatrix, // [vocab_size, dec_d_model]
    dec_layers: []DecLayerWeights,
    dec_final_norm: []f32,
    dec_lm_head: WeightMatrix,
    dec_rope: RopeTable,
    dec_state: DecState,
    batch_dec_state: ?BatchDecState = null,
    gpu_dec: ?metal_gguf.CohereDecodeCtx = null,
    gpu_dec_unsupported: bool = false,

    vocab: [][]u8,
    pool: *kernels.ThreadPool,

    pub fn initFromGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !CohereTranscribeModel {
        var g = try gguf.GenericGguf.open(allocator, io, path);
        errdefer g.deinit();

        var model = try initFromGenericGguf(allocator, io, &g, n_threads);
        model.owned_gguf = g;
        return model;
    }

    /// Initialize borrowing `g` (caller retains ownership of `g` and must keep it alive
    /// for the lifetime of the returned `CohereTranscribeModel`; `deinit()` will NOT free `g`).
    pub fn initFromGenericGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        g: *const gguf.GenericGguf,
        n_threads: usize,
    ) !CohereTranscribeModel {
        const hp = try CohereV2HParams.fromGguf(g);

        const c_sub: usize = hp.sub_channels;
        const k_sub: usize = hp.sub_kernel;
        const f_out = hp.subsampledDim(hp.n_mels);
        if (f_out == 0) return error.InvalidHParams;

        var pre_encode_owned = false;
        // 1. Pre-Encode weights (`enc.pre_encode.conv.{0, 2, 3, 5, 6, ...}`)
        const conv0_w = try (try g.requireTensor("enc.pre_encode.conv.0.weight")).copyToF32(allocator);
        errdefer if (!pre_encode_owned) allocator.free(conv0_w);
        if (conv0_w.len != c_sub * k_sub * k_sub) return error.InvalidShape;

        const conv0_b: ?[]f32 = if (g.getTensor("enc.pre_encode.conv.0.bias")) |tv|
            try tv.copyToF32(allocator)
        else
            null;
        errdefer if (!pre_encode_owned) if (conv0_b) |b| allocator.free(b);

        const n_dw_stages: usize = hp.sub_n_stages - 1;
        const stages = try allocator.alloc(DwSepStageWeights, n_dw_stages);
        var loaded_stages: usize = 0;
        errdefer if (!pre_encode_owned) {
            for (stages[0..loaded_stages]) |*s| s.deinit(allocator);
            allocator.free(stages);
        };

        var name_buf: [128]u8 = undefined;
        for (0..n_dw_stages) |si| {
            const dw_idx = 2 + si * 3;
            const pw_idx = 3 + si * 3;
            const dw_w_name = std.fmt.bufPrint(&name_buf, "enc.pre_encode.conv.{d}.weight", .{dw_idx}) catch unreachable;
            const dw_w = try (try g.requireTensor(dw_w_name)).copyToF32(allocator);
            errdefer allocator.free(dw_w);
            if (dw_w.len != c_sub * k_sub * k_sub) return error.InvalidShape;

            const dw_b_name = std.fmt.bufPrint(&name_buf, "enc.pre_encode.conv.{d}.bias", .{dw_idx}) catch unreachable;
            const dw_b: ?[]f32 = if (g.getTensor(dw_b_name)) |tv| try tv.copyToF32(allocator) else null;
            errdefer if (dw_b) |b| allocator.free(b);

            const pw_w_name = std.fmt.bufPrint(&name_buf, "enc.pre_encode.conv.{d}.weight", .{pw_idx}) catch unreachable;
            const pw_w = try (try g.requireTensor(pw_w_name)).copyToF32(allocator);
            errdefer allocator.free(pw_w);
            if (pw_w.len != c_sub * c_sub) return error.InvalidShape;

            const pw_b_name = std.fmt.bufPrint(&name_buf, "enc.pre_encode.conv.{d}.bias", .{pw_idx}) catch unreachable;
            const pw_b: ?[]f32 = if (g.getTensor(pw_b_name)) |tv| try tv.copyToF32(allocator) else null;
            errdefer if (pw_b) |b| allocator.free(b);

            stages[si] = .{ .dw_w = dw_w, .dw_b = dw_b, .pw_w = pw_w, .pw_b = pw_b };
            loaded_stages += 1;
        }

        const out_w = try WeightMatrix.fromTensorView(
            try g.requireTensor("enc.pre_encode.out.weight"),
            hp.enc_d_model,
            c_sub * f_out,
        );
        const out_b: ?[]f32 = if (g.getTensor("enc.pre_encode.out.bias")) |tv|
            try tv.copyToF32(allocator)
        else
            null;
        errdefer if (!pre_encode_owned) if (out_b) |b| allocator.free(b);

        var pre_encode = PreEncodeWeights{
            .conv0_w = conv0_w,
            .conv0_b = conv0_b,
            .stages = stages,
            .out_w = out_w,
            .out_b = out_b,
        };
        pre_encode_owned = true;
        errdefer pre_encode.deinit(allocator);

        // 2. Encoder layers (`enc.blocks.{li}.*`)
        const enc_layers = try allocator.alloc(EncLayerWeights, hp.enc_n_layers);
        var loaded_enc: usize = 0;
        errdefer {
            for (enc_layers[0..loaded_enc]) |*l| l.deinit(allocator);
            allocator.free(enc_layers);
        }

        for (0..hp.enc_n_layers) |li| {
            const ff1_norm = try (try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.norm_ff1.weight", .{li}))).copyToF32(allocator);
            errdefer allocator.free(ff1_norm);
            const ff1_gate_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.ff1.gate_proj.bias", .{li}));
            errdefer if (ff1_gate_b) |b| allocator.free(b);
            const ff1_up_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.ff1.up_proj.bias", .{li}));
            errdefer if (ff1_up_b) |b| allocator.free(b);
            const ff1_down_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.ff1.down_proj.bias", .{li}));
            errdefer if (ff1_down_b) |b| allocator.free(b);

            const attn_norm = try (try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.norm_attn.weight", .{li}))).copyToF32(allocator);
            errdefer allocator.free(attn_norm);
            const attn_out_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.attn.linear_out.bias", .{li}));
            errdefer if (attn_out_b) |b| allocator.free(b);
            const attn_q_norm = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.attn.q_norm.weight", .{li}));
            errdefer if (attn_q_norm) |b| allocator.free(b);
            const attn_k_norm = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.attn.k_norm.weight", .{li}));
            errdefer if (attn_k_norm) |b| allocator.free(b);

            const conv_norm = try (try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.norm_conv.weight", .{li}))).copyToF32(allocator);
            errdefer allocator.free(conv_norm);
            const conv_pw1_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.conv.pointwise1.bias", .{li}));
            errdefer if (conv_pw1_b) |b| allocator.free(b);
            const conv_dw_w = try (try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.conv.depthwise.weight", .{li}))).copyToF32(allocator);
            errdefer allocator.free(conv_dw_w);
            if (conv_dw_w.len != @as(usize, hp.enc_d_model) * @as(usize, hp.enc_conv_kernel)) return error.InvalidShape;
            const conv_dw_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.conv.depthwise.bias", .{li}));
            errdefer if (conv_dw_b) |b| allocator.free(b);

            // Fuse BatchNorm1d (weight, bias, running_mean, running_var) into scale & shift
            const bn_w = try (try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.conv.bn.weight", .{li}))).copyToF32(allocator);
            defer allocator.free(bn_w);
            const bn_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.conv.bn.bias", .{li}));
            defer if (bn_b) |b| allocator.free(b);
            const bn_mean = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.conv.bn.running_mean", .{li}));
            defer if (bn_mean) |b| allocator.free(b);
            const bn_var = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.conv.bn.running_var", .{li}));
            defer if (bn_var) |b| allocator.free(b);

            const conv_bn_scale = try allocator.alloc(f32, hp.enc_d_model);
            errdefer allocator.free(conv_bn_scale);
            const conv_bn_shift = try allocator.alloc(f32, hp.enc_d_model);
            errdefer allocator.free(conv_bn_shift);
            for (0..hp.enc_d_model) |c| {
                const v: f32 = if (bn_var) |bv| bv[c] else 1.0;
                const m: f32 = if (bn_mean) |bm| bm[c] else 0.0;
                const b: f32 = if (bn_b) |bb| bb[c] else 0.0;
                const sc = bn_w[c] / @sqrt(v + hp.enc_conv_bn_eps);
                conv_bn_scale[c] = sc;
                conv_bn_shift[c] = b - m * sc;
            }

            const conv_pw2_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.conv.pointwise2.bias", .{li}));
            errdefer if (conv_pw2_b) |b| allocator.free(b);

            const ff2_norm = try (try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.norm_ff2.weight", .{li}))).copyToF32(allocator);
            errdefer allocator.free(ff2_norm);
            const ff2_gate_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.ff2.gate_proj.bias", .{li}));
            errdefer if (ff2_gate_b) |b| allocator.free(b);
            const ff2_up_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.ff2.up_proj.bias", .{li}));
            errdefer if (ff2_up_b) |b| allocator.free(b);
            const ff2_down_b = try optF32(allocator, g, fmtName(&name_buf, "enc.blocks.{d}.ff2.down_proj.bias", .{li}));
            errdefer if (ff2_down_b) |b| allocator.free(b);

            enc_layers[li] = .{
                .ff1_norm = ff1_norm,
                .ff1_gate = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.ff1.gate_proj.weight", .{li})), hp.enc_d_ff, hp.enc_d_model),
                .ff1_gate_b = ff1_gate_b,
                .ff1_up = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.ff1.up_proj.weight", .{li})), hp.enc_d_ff, hp.enc_d_model),
                .ff1_up_b = ff1_up_b,
                .ff1_down = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.ff1.down_proj.weight", .{li})), hp.enc_d_model, hp.enc_d_ff),
                .ff1_down_b = ff1_down_b,
                .attn_norm = attn_norm,
                .attn_q = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.attn.linear_q.weight", .{li})), hp.enc_d_model, hp.enc_d_model),
                .attn_k = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.attn.linear_k.weight", .{li})), hp.enc_d_model, hp.enc_d_model),
                .attn_v = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.attn.linear_v.weight", .{li})), hp.enc_d_model, hp.enc_d_model),
                .attn_out = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.attn.linear_out.weight", .{li})), hp.enc_d_model, hp.enc_d_model),
                .attn_out_b = attn_out_b,
                .attn_q_norm = attn_q_norm,
                .attn_k_norm = attn_k_norm,
                .conv_norm = conv_norm,
                .conv_pw1 = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.conv.pointwise1.weight", .{li})), 2 * hp.enc_d_model, hp.enc_d_model),
                .conv_pw1_b = conv_pw1_b,
                .conv_dw_w = conv_dw_w,
                .conv_dw_b = conv_dw_b,
                .conv_bn_scale = conv_bn_scale,
                .conv_bn_shift = conv_bn_shift,
                .conv_pw2 = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.conv.pointwise2.weight", .{li})), hp.enc_d_model, hp.enc_d_model),
                .conv_pw2_b = conv_pw2_b,
                .ff2_norm = ff2_norm,
                .ff2_gate = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.ff2.gate_proj.weight", .{li})), hp.enc_d_ff, hp.enc_d_model),
                .ff2_gate_b = ff2_gate_b,
                .ff2_up = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.ff2.up_proj.weight", .{li})), hp.enc_d_ff, hp.enc_d_model),
                .ff2_up_b = ff2_up_b,
                .ff2_down = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "enc.blocks.{d}.ff2.down_proj.weight", .{li})), hp.enc_d_model, hp.enc_d_ff),
                .ff2_down_b = ff2_down_b,
            };
            loaded_enc += 1;
        }

        const enc_final_norm = try (try g.requireTensor("enc.final_norm.weight")).copyToF32(allocator);
        errdefer allocator.free(enc_final_norm);

        const enc_proj_w: ?WeightMatrix = if (g.getTensor("enc_dec_proj.weight")) |tv|
            try WeightMatrix.fromTensorView(tv, hp.dec_d_model, hp.enc_d_model)
        else
            null;
        const enc_proj_b: ?[]f32 = try optF32(allocator, g, "enc_dec_proj.bias");
        errdefer if (enc_proj_b) |b| allocator.free(b);

        const cross_in_dim: usize = if (enc_proj_w != null) hp.dec_d_model else hp.enc_d_model;

        // 3. Decoder weights (`dec.embed.token.weight`, `dec.blocks.{li}.*`)
        const embd_tv = try g.requireTensor("dec.embed.token.weight");
        const dec_token_embd = try WeightMatrix.fromTensorView(embd_tv, hp.vocab_size, hp.dec_d_model);

        const kv_dim: usize = @as(usize, hp.dec_n_kv_heads) * @as(usize, hp.dec_head_dim);
        const cross_kv_dim: usize = @as(usize, hp.dec_cross_n_heads) * @as(usize, hp.dec_head_dim);
        const dec_layers = try allocator.alloc(DecLayerWeights, hp.dec_n_layers);
        var loaded_dec: usize = 0;
        errdefer {
            for (dec_layers[0..loaded_dec]) |*l| l.deinit(allocator);
            allocator.free(dec_layers);
        }

        for (0..hp.dec_n_layers) |li| {
            const attn_norm = try (try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.norm_self.weight", .{li}))).copyToF32(allocator);
            errdefer allocator.free(attn_norm);
            const self_q_norm = try optF32(allocator, g, fmtName(&name_buf, "dec.blocks.{d}.self_attn.q_norm.weight", .{li}));
            errdefer if (self_q_norm) |b| allocator.free(b);
            const self_k_norm = try optF32(allocator, g, fmtName(&name_buf, "dec.blocks.{d}.self_attn.k_norm.weight", .{li}));
            errdefer if (self_k_norm) |b| allocator.free(b);

            const cross_norm = try (try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.norm_cross.weight", .{li}))).copyToF32(allocator);
            errdefer allocator.free(cross_norm);
            const cross_q_norm = try optF32(allocator, g, fmtName(&name_buf, "dec.blocks.{d}.cross_attn.q_norm.weight", .{li}));
            errdefer if (cross_q_norm) |b| allocator.free(b);
            const cross_k_norm = try optF32(allocator, g, fmtName(&name_buf, "dec.blocks.{d}.cross_attn.k_norm.weight", .{li}));
            errdefer if (cross_k_norm) |b| allocator.free(b);

            const ffn_norm = try (try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.norm_ff.weight", .{li}))).copyToF32(allocator);
            errdefer allocator.free(ffn_norm);

            dec_layers[li] = .{
                .attn_norm = attn_norm,
                .attn_q = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.self_attn.q.weight", .{li})), hp.dec_d_model, hp.dec_d_model),
                .attn_k = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.self_attn.k.weight", .{li})), kv_dim, hp.dec_d_model),
                .attn_v = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.self_attn.v.weight", .{li})), kv_dim, hp.dec_d_model),
                .attn_out = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.self_attn.out.weight", .{li})), hp.dec_d_model, hp.dec_d_model),
                .self_q_norm = self_q_norm,
                .self_k_norm = self_k_norm,
                .cross_norm = cross_norm,
                .cross_q = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.cross_attn.q.weight", .{li})), hp.dec_d_model, hp.dec_d_model),
                .cross_k = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.cross_attn.k.weight", .{li})), cross_kv_dim, cross_in_dim),
                .cross_v = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.cross_attn.v.weight", .{li})), cross_kv_dim, cross_in_dim),
                .cross_out = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.cross_attn.out.weight", .{li})), hp.dec_d_model, hp.dec_d_model),
                .cross_q_norm = cross_q_norm,
                .cross_k_norm = cross_k_norm,
                .ffn_norm = ffn_norm,
                .ffn_gate = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.ffn.gate_proj.weight", .{li})), hp.dec_d_ff, hp.dec_d_model),
                .ffn_up = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.ffn.up_proj.weight", .{li})), hp.dec_d_ff, hp.dec_d_model),
                .ffn_down = try WeightMatrix.fromTensorView(try g.requireTensor(fmtName(&name_buf, "dec.blocks.{d}.ffn.down_proj.weight", .{li})), hp.dec_d_model, hp.dec_d_ff),
            };
            loaded_dec += 1;
        }

        const dec_final_norm = try (try g.requireTensor("dec.final_norm.weight")).copyToF32(allocator);
        errdefer allocator.free(dec_final_norm);

        const lm_head_tv = g.getTensor("dec.lm_head.weight") orelse embd_tv;
        const dec_lm_head = try WeightMatrix.fromTensorView(lm_head_tv, hp.vocab_size, hp.dec_d_model);

        var dec_rope = try RopeTable.init(allocator, hp.effectiveMaxSeq(), hp.dec_head_dim, hp.dec_rope_theta);
        errdefer dec_rope.deinit(allocator);

        var dec_state = try DecState.init(allocator, hp);
        errdefer dec_state.deinit(allocator);

        // Copy tokenizer vocabulary (owned by model so it's independent of g lifetime if needed)
        const vocab = try allocator.alloc([]u8, g.tokens.len);
        var loaded_vocab: usize = 0;
        errdefer {
            for (vocab[0..loaded_vocab]) |tok| allocator.free(tok);
            allocator.free(vocab);
        }
        for (g.tokens, 0..) |tok, i| {
            vocab[i] = try allocator.dupe(u8, tok);
            loaded_vocab += 1;
        }

        const pool = try allocator.create(kernels.ThreadPool);
        errdefer allocator.destroy(pool);
        try pool.init(io, n_threads);
        errdefer pool.deinit();

        return .{
            .allocator = allocator,
            .hp = hp,
            .owned_gguf = null,
            .pre_encode = pre_encode,
            .enc_layers = enc_layers,
            .enc_final_norm = enc_final_norm,
            .enc_proj_w = enc_proj_w,
            .enc_proj_b = enc_proj_b,
            .dec_token_embd = dec_token_embd,
            .dec_layers = dec_layers,
            .dec_final_norm = dec_final_norm,
            .dec_lm_head = dec_lm_head,
            .dec_rope = dec_rope,
            .dec_state = dec_state,
            .vocab = vocab,
            .pool = pool,
        };
    }

    pub fn deinit(self: *CohereTranscribeModel) void {
        if (self.gpu_dec) |*ctx| ctx.deinit();
        self.gpu_dec = null;
        self.pool.deinit();
        self.allocator.destroy(self.pool);
        for (self.vocab) |tok| self.allocator.free(tok);
        self.allocator.free(self.vocab);
        if (self.batch_dec_state) |*bds| bds.deinit(self.allocator);
        self.dec_state.deinit(self.allocator);
        self.dec_rope.deinit(self.allocator);
        self.allocator.free(self.dec_final_norm);
        for (self.dec_layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.dec_layers);
        if (self.enc_proj_b) |b| self.allocator.free(b);
        self.allocator.free(self.enc_final_norm);
        for (self.enc_layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.enc_layers);
        self.pre_encode.deinit(self.allocator);
        if (self.owned_gguf) |*g| g.deinit();
    }

    /// Transcribe 16 kHz mono PCM audio using 30s chunking, KV reset per chunk,
    /// and SentencePiece `▁` -> `' '` detokenization.
    pub fn transcribe(
        self: *CohereTranscribeModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        opts: TranscribeOptions,
    ) !TranscribeResult {
        if (pcm_16k.len == 0) {
            return .{
                .text = try allocator.alloc(u8, 0),
                .tokens = try allocator.alloc(u32, 0),
            };
        }

        const chunk_samples: usize = @max(1, @as(usize, @intFromFloat(@round(self.hp.chunk_max_audio_clip_s * 16000.0))));
        var all_tokens: std.ArrayList(u32) = .empty;
        errdefer all_tokens.deinit(allocator);

        self.pool.beginBurst();
        defer self.pool.endBurst();

        var offset: usize = 0;
        while (offset < pcm_16k.len) {
            const end = @min(offset + chunk_samples, pcm_16k.len);
            try self.transcribeChunk(allocator, pcm_16k[offset..end], opts, &all_tokens);
            offset = end;
        }

        const tokens_slice = try all_tokens.toOwnedSlice(allocator);
        errdefer allocator.free(tokens_slice);

        const text = try self.detokenize(allocator, tokens_slice);
        return .{
            .text = text,
            .tokens = tokens_slice,
        };
    }

    const EncodedChunk = struct {
        t_enc: usize,
        cross_k: []f32,
        cross_v: []f32,

        fn deinit(self: *EncodedChunk, allocator: std.mem.Allocator) void {
            if (self.cross_k.len > 0) allocator.free(self.cross_k);
            if (self.cross_v.len > 0) allocator.free(self.cross_v);
            self.t_enc = 0;
            self.cross_k = &.{};
            self.cross_v = &.{};
        }
    };

    const SubChunkRef = struct {
        owner_idx: usize,
        pcm: []const f32,
    };

    fn ensureBatchDecState(self: *CohereTranscribeModel, need_b: usize) !*BatchDecState {
        const cap = @max(@as(usize, 1), @min(need_b, MAX_DECODE_BATCH));
        if (self.batch_dec_state) |*bds| {
            if (bds.cap_b >= cap) return bds;
        }
        const next_state = try BatchDecState.init(self.allocator, self.hp, cap);
        if (self.batch_dec_state) |*old| old.deinit(self.allocator);
        self.batch_dec_state = next_state;
        return &self.batch_dec_state.?;
    }

    fn buildPrompt(self: *const CohereTranscribeModel, prompt_buf: *[6]u32, lang: ?[]const u8) usize {
        prompt_buf[0] = self.hp.decoder_start_token_id;
        if (self.findToken("<|startofcontext|>")) |t_ctx| {
            if (self.findToken("<|startoftranscript|>")) |t_sot| {
                if (self.findToken("<|pnc|>")) |t_pnc| {
                    if (self.findToken("<|verbatim|>")) |t_verb| {
                        var lang_tok: ?u32 = null;
                        if (lang) |code| {
                            if (code.len > 0 and !std.mem.eql(u8, code, "auto")) {
                                var tag_buf: [32]u8 = undefined;
                                if (std.fmt.bufPrint(&tag_buf, "<|{s}|>", .{code})) |tag| {
                                    lang_tok = self.findToken(tag);
                                } else |_| {}
                            }
                        }
                        const t_lang: u32 = lang_tok orelse
                            if (self.hp.auto_language_token_id > 0 and self.hp.auto_language_token_id < self.hp.vocab_size)
                                self.hp.auto_language_token_id
                            else
                                self.findToken("<|en|>") orelse t_verb;
                        prompt_buf.* = .{ self.hp.decoder_start_token_id, t_ctx, t_sot, t_pnc, t_verb, t_lang };
                        return 6;
                    }
                }
            }
        }
        return 1;
    }

    fn prepareGpuDecoder(
        self: *CohereTranscribeModel,
        t_enc: usize,
        cross_k: []const f32,
        cross_v: []const f32,
    ) bool {
        if (self.gpu_dec_unsupported) return false;
        if (self.hp.dec_head_dim > 128 or self.dec_layers.len > metal_gguf.MAX_GPU_DEC_LAYERS) {
            self.gpu_dec_unsupported = true;
            return false;
        }
        const gpu = metal_gguf.global() orelse return false;

        if (self.gpu_dec == null) {
            var layer_descs: [metal_gguf.MAX_GPU_DEC_LAYERS]metal_gguf.CohereDecLayerDesc = undefined;
            const lm_head_desc = self.dec_lm_head.toMetalDesc() orelse {
                self.gpu_dec_unsupported = true;
                return false;
            };
            for (self.dec_layers, 0..) |*l, i| {
                const aq = l.attn_q.toMetalDesc() orelse {
                    self.gpu_dec_unsupported = true;
                    return false;
                };
                const ak = l.attn_k.toMetalDesc() orelse {
                    self.gpu_dec_unsupported = true;
                    return false;
                };
                const av = l.attn_v.toMetalDesc() orelse {
                    self.gpu_dec_unsupported = true;
                    return false;
                };
                const ao = l.attn_out.toMetalDesc() orelse {
                    self.gpu_dec_unsupported = true;
                    return false;
                };
                const cq = l.cross_q.toMetalDesc() orelse {
                    self.gpu_dec_unsupported = true;
                    return false;
                };
                const co = l.cross_out.toMetalDesc() orelse {
                    self.gpu_dec_unsupported = true;
                    return false;
                };
                const fg = l.ffn_gate.toMetalDesc() orelse {
                    self.gpu_dec_unsupported = true;
                    return false;
                };
                const fu = l.ffn_up.toMetalDesc() orelse {
                    self.gpu_dec_unsupported = true;
                    return false;
                };
                const fd = l.ffn_down.toMetalDesc() orelse {
                    self.gpu_dec_unsupported = true;
                    return false;
                };
                layer_descs[i] = .{
                    .attn_norm = l.attn_norm,
                    .attn_q = aq,
                    .attn_k = ak,
                    .attn_v = av,
                    .attn_out = ao,
                    .self_q_norm = l.self_q_norm,
                    .self_k_norm = l.self_k_norm,
                    .cross_norm = l.cross_norm,
                    .cross_q = cq,
                    .cross_out = co,
                    .cross_q_norm = l.cross_q_norm,
                    .ffn_norm = l.ffn_norm,
                    .ffn_gate = fg,
                    .ffn_up = fu,
                    .ffn_down = fd,
                };
            }
            const dec_cfg = metal_gguf.CohereDecGpuConfig{
                .n_layers = self.dec_layers.len,
                .d_model = self.hp.dec_d_model,
                .d_ff = self.hp.dec_d_ff,
                .n_heads = self.hp.dec_n_heads,
                .n_kv_heads = self.hp.dec_n_kv_heads,
                .n_cross_kv_heads = self.hp.dec_cross_n_heads,
                .head_dim = self.hp.dec_head_dim,
                .vocab_size = self.hp.vocab_size,
                .max_seq_len = self.dec_state.effective_max_seq,
                .rms_norm_eps = self.hp.dec_rms_eps,
            };
            self.gpu_dec = gpu.initCohereDecodeCtx(
                dec_cfg,
                layer_descs[0..self.dec_layers.len],
                self.dec_final_norm,
                lm_head_desc,
                self.dec_rope.cos_buf,
                self.dec_rope.sin_buf,
            );
            if (self.gpu_dec == null) {
                self.gpu_dec_unsupported = true;
                return false;
            }
        }

        if (self.gpu_dec) |*ctx| {
            return gpu.uploadCohereCrossKv(ctx, t_enc, cross_k, cross_v);
        }
        return false;
    }

    /// Transcribe multiple 16 kHz mono PCM chunks using batched autoregressive decoding
    /// (`B <= MAX_DECODE_BATCH` active chunks per step).
    /// Produces bit-exact parity with sequential `transcribe()` on every chunk.
    pub fn transcribeBatch(
        self: *CohereTranscribeModel,
        allocator: std.mem.Allocator,
        chunks_pcm: []const []const f32,
        opts: TranscribeOptions,
    ) ![]TranscribeResult {
        if (chunks_pcm.len == 0) {
            return try allocator.alloc(TranscribeResult, 0);
        }
        if (chunks_pcm.len == 1) {
            const results = try allocator.alloc(TranscribeResult, 1);
            errdefer allocator.free(results);
            results[0] = try self.transcribe(allocator, chunks_pcm[0], opts);
            return results;
        }

        const chunk_samples: usize = @max(1, @as(usize, @intFromFloat(@round(self.hp.chunk_max_audio_clip_s * 16000.0))));
        const eff_batch: usize = @max(@as(usize, 1), @min(opts.batch_size, MAX_DECODE_BATCH));

        var sub_chunks: std.ArrayList(SubChunkRef) = .empty;
        defer sub_chunks.deinit(self.allocator);

        for (chunks_pcm, 0..) |pcm, owner_idx| {
            var offset: usize = 0;
            while (offset < pcm.len) {
                const end = @min(offset + chunk_samples, pcm.len);
                try sub_chunks.append(self.allocator, .{
                    .owner_idx = owner_idx,
                    .pcm = pcm[offset..end],
                });
                offset = end;
            }
        }

        const token_lists = try self.allocator.alloc(std.ArrayList(u32), chunks_pcm.len);
        for (token_lists) |*tl| tl.* = .empty;
        defer {
            for (token_lists) |*tl| tl.deinit(allocator);
            self.allocator.free(token_lists);
        }

        if (sub_chunks.items.len > 0) {
            self.pool.beginBurst();
            defer self.pool.endBurst();

            var start: usize = 0;
            while (start < sub_chunks.items.len) {
                const end = @min(start + eff_batch, sub_chunks.items.len);
                const slice = sub_chunks.items[start..end];
                if (slice.len == 1) {
                    try self.transcribeChunk(allocator, slice[0].pcm, opts, &token_lists[slice[0].owner_idx]);
                } else {
                    try self.transcribeChunkBatch(allocator, slice, opts, token_lists);
                }
                start = end;
            }
        }

        const results = try allocator.alloc(TranscribeResult, chunks_pcm.len);
        var built: usize = 0;
        errdefer {
            for (results[0..built]) |*r| r.deinit(allocator);
            allocator.free(results);
        }

        for (0..chunks_pcm.len) |i| {
            const tokens_slice = try token_lists[i].toOwnedSlice(allocator);
            errdefer allocator.free(tokens_slice);
            const text = try self.detokenize(allocator, tokens_slice);
            results[i] = .{
                .text = text,
                .tokens = tokens_slice,
            };
            built += 1;
        }
        return results;
    }

    fn encodeChunkForDecoder(
        self: *CohereTranscribeModel,
        pcm_chunk: []const f32,
    ) !EncodedChunk {
        // 1. Log-Mel spectrogram -> frame-major [T, F] (directly [C=1, H=T, W=F] for conv2dF32)
        var mel_cfg = audio.MelConfig.nemo128(null);
        mel_cfg.n_mels = self.hp.n_mels;
        var mel = try audio.computeLogMel(self.allocator, pcm_chunk, mel_cfg);
        defer mel.deinit(self.allocator);
        if (mel.n_frames == 0) {
            return .{ .t_enc = 0, .cross_k = &.{}, .cross_v = &.{} };
        }

        // Per-feature normalization (NeMo / Cohere `stt.frontend.normalize = per_feature`)
        if (mel.n_frames > 1) {
            const t_f: f64 = @floatFromInt(mel.n_frames);
            const t_bessel: f64 = @floatFromInt(mel.n_frames - 1);
            for (0..mel.n_mels) |f| {
                var sum: f64 = 0.0;
                for (0..mel.n_frames) |t| {
                    sum += mel.data[t * mel.n_mels + f];
                }
                const mean = sum / t_f;
                var sq_sum: f64 = 0.0;
                for (0..mel.n_frames) |t| {
                    const diff = @as(f64, mel.data[t * mel.n_mels + f]) - mean;
                    sq_sum += diff * diff;
                }
                const inv_std: f32 = @floatCast(1.0 / (@sqrt(sq_sum / t_bessel) + 1e-5));
                const mean_f32: f32 = @floatCast(mean);
                for (0..mel.n_frames) |t| {
                    const idx = t * mel.n_mels + f;
                    mel.data[idx] = (mel.data[idx] - mean_f32) * inv_std;
                }
            }
        }

        // 2. Pre-Encode DW-separable Conv2d subsampling -> [T', enc_d_model]
        const enc_out = try self.runPreEncode(mel.data, mel.n_frames, mel.n_mels);
        defer self.allocator.free(enc_out.data);
        if (enc_out.t_len == 0) {
            return .{ .t_enc = 0, .cross_k = &.{}, .cross_v = &.{} };
        }

        // 3. Conformer Encoder (1-pass Metal GPU when available)
        try self.runEncoder(enc_out.data, enc_out.t_len);

        // Optional encoder -> decoder projection
        var enc_for_dec: []f32 = enc_out.data;
        var enc_proj_buf: ?[]f32 = null;
        defer if (enc_proj_buf) |b| self.allocator.free(b);
        if (self.enc_proj_w) |pw| {
            const buf = try self.allocator.alloc(f32, enc_out.t_len * self.hp.dec_d_model);
            enc_proj_buf = buf;
            pw.matMul(self.pool, buf, enc_out.data, null, enc_out.t_len, self.enc_proj_b);
            enc_for_dec = buf;
        }

        // 4. Precompute Cross-Attention K/V once per audio chunk
        const cross_kv_dim: usize = @as(usize, self.hp.dec_cross_n_heads) * @as(usize, self.hp.dec_head_dim);
        const cross_total = self.hp.dec_n_layers * enc_out.t_len * cross_kv_dim;
        const cross_k = try self.allocator.alloc(f32, cross_total);
        errdefer self.allocator.free(cross_k);
        const cross_v = try self.allocator.alloc(f32, cross_total);
        errdefer self.allocator.free(cross_v);
        try self.precomputeCrossKv(enc_for_dec, enc_out.t_len, cross_k, cross_v);

        return .{
            .t_enc = enc_out.t_len,
            .cross_k = cross_k,
            .cross_v = cross_v,
        };
    }

    fn transcribeChunk(
        self: *CohereTranscribeModel,
        allocator: std.mem.Allocator,
        pcm_chunk: []const f32,
        opts: TranscribeOptions,
        out_tokens: *std.ArrayList(u32),
    ) !void {
        var enc = try self.encodeChunkForDecoder(pcm_chunk);
        defer enc.deinit(self.allocator);
        if (enc.t_enc == 0) return;

        // Autoregressive greedy decoding with KV-Cache reset per chunk
        self.dec_state.reset();

        var prompt_buf: [6]u32 = undefined;
        const prompt_len = self.buildPrompt(&prompt_buf, opts.lang);

        const max_gen = @min(
            opts.max_tokens orelse self.hp.gen_max_length,
            @as(u32, @intCast(self.dec_state.effective_max_seq -| prompt_len)),
        );

        const chunk_tok_start = out_tokens.items.len;
        const use_gpu = self.prepareGpuDecoder(enc.t_enc, enc.cross_k, enc.cross_v);
        if (use_gpu) {
            const gpu = metal_gguf.global().?;
            const gpu_ctx = &self.gpu_dec.?;

            var next_tok: u32 = self.hp.eos_id;
            var gpu_ok = true;
            for (prompt_buf[0..prompt_len], 0..) |ptok, pi| {
                const need_logits = (pi + 1 == prompt_len);
                try lookupEmbedding(self.dec_token_embd, ptok, self.dec_state.x);
                if (gpu.runCohereDecodeStep(gpu_ctx, pi, self.dec_state.x, enc.t_enc, need_logits)) |tok| {
                    next_tok = if (need_logits) tok else self.hp.eos_id;
                } else {
                    gpu_ok = false;
                    break;
                }
            }

            if (gpu_ok) {
                for (0..max_gen) |step| {
                    if (next_tok == self.hp.eos_id) break;
                    try out_tokens.append(allocator, next_tok);
                    if (hasRepetitionLoop(out_tokens.items[chunk_tok_start..])) break;
                    if (step + 1 < max_gen) {
                        const pos = prompt_len + step;
                        try lookupEmbedding(self.dec_token_embd, next_tok, self.dec_state.x);
                        next_tok = gpu.runCohereDecodeStep(gpu_ctx, pos, self.dec_state.x, enc.t_enc, true) orelse break;
                    }
                }
                return;
            }
            // If GPU failed during prompt, fall through to CPU decode from scratch
            self.dec_state.reset();
        }

        var next_tok: u32 = self.hp.eos_id;
        for (prompt_buf[0..prompt_len], 0..) |ptok, pi| {
            const need_logits = (pi + 1 == prompt_len);
            next_tok = try self.decodeStep(ptok, enc.t_enc, enc.cross_k, enc.cross_v, need_logits);
        }

        for (0..max_gen) |step| {
            if (next_tok == self.hp.eos_id) break;
            try out_tokens.append(allocator, next_tok);
            if (hasRepetitionLoop(out_tokens.items[chunk_tok_start..])) break;
            if (step + 1 < max_gen) {
                next_tok = try self.decodeStep(next_tok, enc.t_enc, enc.cross_k, enc.cross_v, true);
            }
        }
    }

    fn transcribeChunkBatch(
        self: *CohereTranscribeModel,
        allocator: std.mem.Allocator,
        batch: []const SubChunkRef,
        opts: TranscribeOptions,
        out_tokens: []std.ArrayList(u32),
    ) !void {
        const batch_n = batch.len;
        std.debug.assert(batch_n >= 1 and batch_n <= MAX_DECODE_BATCH);

        // 1. Encode each chunk on GPU (Conformer encoder) and precompute per-chunk Cross-KV
        var encoded: [MAX_DECODE_BATCH]EncodedChunk = undefined;
        var enc_count: usize = 0;
        defer {
            for (encoded[0..enc_count]) |*ec| ec.deinit(self.allocator);
        }

        var finished: [MAX_DECODE_BATCH]bool = @splat(true);
        var cur_tok: [MAX_DECODE_BATCH]u32 = @splat(self.hp.eos_id);
        var any_active = false;

        for (batch, 0..) |item, b| {
            encoded[b] = try self.encodeChunkForDecoder(item.pcm);
            enc_count = b + 1;
            if (encoded[b].t_enc > 0) {
                finished[b] = false;
                any_active = true;
            }
        }
        if (!any_active) return;

        // 2. Batched autoregressive decoding across all active chunks simultaneously
        const bds = try self.ensureBatchDecState(batch_n);
        var prompt_buf: [6]u32 = undefined;
        const prompt_len = self.buildPrompt(&prompt_buf, opts.lang);

        const max_gen = @min(
            opts.max_tokens orelse self.hp.gen_max_length,
            @as(u32, @intCast(bds.effective_max_seq -| prompt_len)),
        );

        var active_slots: [MAX_DECODE_BATCH]usize = undefined;
        var active_toks: [MAX_DECODE_BATCH]u32 = undefined;
        var next_toks: [MAX_DECODE_BATCH]u32 = undefined;
        var active_n: usize = 0;
        for (0..batch_n) |b| {
            if (!finished[b]) {
                active_slots[active_n] = b;
                active_n += 1;
            }
        }

        // Batched prompt prefill
        var pos: usize = 0;
        for (prompt_buf[0..prompt_len], 0..) |ptok, pi| {
            const need_logits = (pi + 1 == prompt_len);
            @memset(active_toks[0..active_n], ptok);
            try self.decodeStepBatch(
                bds,
                pos,
                active_slots[0..active_n],
                active_toks[0..active_n],
                encoded[0..batch_n],
                need_logits,
                next_toks[0..active_n],
            );
            pos += 1;
        }
        for (0..active_n) |a| {
            cur_tok[active_slots[a]] = next_toks[a];
        }

        // Batched greedy token generation with per-slot EOS early exit, repetition loop guard & active compaction
        var slot_hist: [MAX_DECODE_BATCH][64]u32 = undefined;
        var slot_hist_len: [MAX_DECODE_BATCH]usize = @splat(0);

        for (0..max_gen) |step| {
            active_n = 0;
            for (0..batch_n) |b| {
                if (finished[b]) continue;
                if (cur_tok[b] == self.hp.eos_id) {
                    finished[b] = true;
                    continue;
                }
                try out_tokens[batch[b].owner_idx].append(allocator, cur_tok[b]);
                if (slot_hist_len[b] < 64) {
                    slot_hist[b][slot_hist_len[b]] = cur_tok[b];
                    slot_hist_len[b] += 1;
                } else {
                    std.mem.copyForwards(u32, slot_hist[b][0..63], slot_hist[b][1..64]);
                    slot_hist[b][63] = cur_tok[b];
                }
                if (hasRepetitionLoop(slot_hist[b][0..slot_hist_len[b]])) {
                    finished[b] = true;
                    continue;
                }
                active_slots[active_n] = b;
                active_toks[active_n] = cur_tok[b];
                active_n += 1;
            }
            if (active_n == 0 or step + 1 >= max_gen) break;

            try self.decodeStepBatch(
                bds,
                pos,
                active_slots[0..active_n],
                active_toks[0..active_n],
                encoded[0..batch_n],
                true,
                next_toks[0..active_n],
            );
            pos += 1;
            for (0..active_n) |a| {
                cur_tok[active_slots[a]] = next_toks[a];
            }
        }
    }

    fn findToken(self: *const CohereTranscribeModel, needle: []const u8) ?u32 {
        for (self.vocab, 0..) |tok, i| {
            if (std.mem.eql(u8, tok, needle)) return @intCast(i);
        }
        return null;
    }

    const PreEncodeResult = struct {
        data: []f32,
        t_len: usize,
    };

    fn runPreEncode(self: *CohereTranscribeModel, mel_tf: []const f32, t_in: usize, f_in: usize) !PreEncodeResult {
        const c_sub: usize = self.hp.sub_channels;
        const k: usize = self.hp.sub_kernel;
        const s: usize = self.hp.sub_stride;
        const pad: usize = k / 2;

        if (t_in + 2 * pad < k or f_in + 2 * pad < k) {
            return .{ .data = try self.allocator.alloc(f32, 0), .t_len = 0 };
        }

        var cur_h = (t_in + 2 * pad - k) / s + 1;
        var cur_w = (f_in + 2 * pad - k) / s + 1;

        var buf_a = try self.allocator.alloc(f32, c_sub * cur_h * cur_w);
        errdefer self.allocator.free(buf_a);

        // Stage 0: conv.0 ([1, T, F] -> [C, T1, F1]) + bias + act
        kernels.conv2dF32Parallel(self.pool, buf_a, mel_tf, self.pre_encode.conv0_w, self.pre_encode.conv0_b, 1, t_in, f_in, c_sub, k, k, s, s, pad, pad, false);
        if (self.hp.sub_act_silu) kernels.siluInPlace(buf_a) else reluInPlace(buf_a);

        // Stages 1..(sub_n_stages - 1): DWConv2d -> PW 1x1 Conv2d + bias + act
        for (self.pre_encode.stages) |stage| {
            if (cur_h + 2 * pad < k or cur_w + 2 * pad < k) {
                self.allocator.free(buf_a);
                return .{ .data = try self.allocator.alloc(f32, 0), .t_len = 0 };
            }
            const next_h = (cur_h + 2 * pad - k) / s + 1;
            const next_w = (cur_w + 2 * pad - k) / s + 1;

            const dw_out = try self.allocator.alloc(f32, c_sub * next_h * next_w);
            defer self.allocator.free(dw_out);

            depthwiseConv2dParallel(self.pool, dw_out, buf_a, stage.dw_w, stage.dw_b, c_sub, cur_h, cur_w, k, k, s, s, pad, pad);

            const pw_out = try self.allocator.alloc(f32, c_sub * next_h * next_w);
            errdefer self.allocator.free(pw_out);

            kernels.conv2dF32Parallel(self.pool, pw_out, dw_out, stage.pw_w, stage.pw_b, c_sub, next_h, next_w, c_sub, 1, 1, 1, 1, 0, 0, false);
            if (self.hp.sub_act_silu) kernels.siluInPlace(pw_out) else reluInPlace(pw_out);

            self.allocator.free(buf_a);
            buf_a = pw_out;
            cur_h = next_h;
            cur_w = next_w;
        }

        // Repack [C, T', F'] -> [T', C * F']
        const feat_dim = c_sub * cur_w;
        const repacked = try self.allocator.alloc(f32, cur_h * feat_dim);
        defer self.allocator.free(repacked);

        const plane_size = cur_h * cur_w;
        for (0..cur_h) |t| {
            const dst_row = repacked[t * feat_dim ..][0..feat_dim];
            for (0..c_sub) |c| {
                const src = buf_a[c * plane_size + t * cur_w ..][0..cur_w];
                @memcpy(dst_row[c * cur_w ..][0..cur_w], src);
            }
        }
        self.allocator.free(buf_a);

        // Linear projection pre_encode.out: [T', C * F'] -> [T', enc_d_model]
        const enc_in = try self.allocator.alloc(f32, cur_h * self.hp.enc_d_model);
        errdefer self.allocator.free(enc_in);

        self.pre_encode.out_w.matMul(self.pool, enc_in, repacked, null, cur_h, self.pre_encode.out_b);
        return .{ .data = enc_in, .t_len = cur_h };
    }

    fn runEncoder(self: *CohereTranscribeModel, x: []f32, t_len: usize) !void {
        const d_model: usize = self.hp.enc_d_model;
        const d_ff: usize = self.hp.enc_d_ff;
        const n_heads: usize = self.hp.enc_n_heads;
        const head_dim: usize = self.hp.enc_head_dim;
        const td = t_len * d_model;
        const tff = t_len * d_ff;
        const t2d = t_len * 2 * d_model;

        var rope = try RopeTable.init(self.allocator, t_len, head_dim, self.hp.enc_rope_theta);
        defer rope.deinit(self.allocator);

        // Fast 1-pass Metal GPU Conformer encoder (0 inter-layer copies, 1 waitUntilCompleted)
        if (t_len >= 8 and head_dim <= 256) {
            if (metal_gguf.global()) |gpu| {
                const layer_descs = try self.allocator.alloc(metal_gguf.CohereLayerDesc, self.enc_layers.len);
                defer self.allocator.free(layer_descs);
                var all_gpu_ok = true;
                for (self.enc_layers, 0..) |*lw, li| {
                    const ff1_g = lw.ff1_gate.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const ff1_u = lw.ff1_up.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const ff1_d = lw.ff1_down.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const aq = lw.attn_q.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const ak = lw.attn_k.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const av = lw.attn_v.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const ao = lw.attn_out.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const pw1 = lw.conv_pw1.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const pw2 = lw.conv_pw2.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const ff2_g = lw.ff2_gate.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const ff2_u = lw.ff2_up.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const ff2_d = lw.ff2_down.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    layer_descs[li] = .{
                        .ff1_norm = lw.ff1_norm,
                        .ff1_gate = ff1_g,
                        .ff1_gate_b = lw.ff1_gate_b,
                        .ff1_up = ff1_u,
                        .ff1_up_b = lw.ff1_up_b,
                        .ff1_down = ff1_d,
                        .ff1_down_b = lw.ff1_down_b,
                        .attn_norm = lw.attn_norm,
                        .attn_q = aq,
                        .attn_k = ak,
                        .attn_v = av,
                        .attn_out = ao,
                        .attn_out_b = lw.attn_out_b,
                        .attn_q_norm = lw.attn_q_norm,
                        .attn_k_norm = lw.attn_k_norm,
                        .conv_norm = lw.conv_norm,
                        .conv_pw1 = pw1,
                        .conv_pw1_b = lw.conv_pw1_b,
                        .conv_dw_w = lw.conv_dw_w,
                        .conv_dw_b = lw.conv_dw_b,
                        .conv_bn_scale = lw.conv_bn_scale,
                        .conv_bn_shift = lw.conv_bn_shift,
                        .conv_pw2 = pw2,
                        .conv_pw2_b = lw.conv_pw2_b,
                        .ff2_norm = lw.ff2_norm,
                        .ff2_gate = ff2_g,
                        .ff2_gate_b = lw.ff2_gate_b,
                        .ff2_up = ff2_u,
                        .ff2_up_b = lw.ff2_up_b,
                        .ff2_down = ff2_d,
                        .ff2_down_b = lw.ff2_down_b,
                    };
                }
                if (all_gpu_ok) {
                    const enc_cfg = metal_gguf.CohereEncConfig{
                        .d_model = d_model,
                        .d_ff = d_ff,
                        .n_heads = n_heads,
                        .head_dim = head_dim,
                        .conv_kernel = self.hp.enc_conv_kernel,
                        .rms_eps = self.hp.enc_rms_eps,
                        .ffn_scale = self.hp.enc_ffn_scale,
                    };
                    if (gpu.runCohereEncoder(x[0..td], t_len, enc_cfg, layer_descs, self.enc_final_norm, rope.cos_buf, rope.sin_buf)) {
                        return;
                    }
                }
            }
        }

        var scratch = try EncScratch.init(self.allocator, t_len, self.hp);
        defer scratch.deinit(self.allocator);

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const head_stride = t_len * head_dim;

        for (self.enc_layers) |*w| {
            // 1. Macaron SwiGLU FF1
            rmsNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, w.ff1_norm, self.hp.enc_rms_eps);
            {
                const p1 = scratch.maybePack(scratch.norm_buf[0..td], t_len, d_model, w.ff1_gate.needsPacked() or w.ff1_up.needsPacked());
                w.ff1_gate.matMul(self.pool, scratch.ff_gate[0..tff], scratch.norm_buf[0..td], p1, t_len, w.ff1_gate_b);
                w.ff1_up.matMul(self.pool, scratch.ff_up[0..tff], scratch.norm_buf[0..td], p1, t_len, w.ff1_up_b);
                swigluInPlace(scratch.ff_gate[0..tff], scratch.ff_up[0..tff]);
                const p2 = scratch.maybePack(scratch.ff_gate[0..tff], t_len, d_ff, w.ff1_down.needsPacked());
                w.ff1_down.matMul(self.pool, scratch.proj_out[0..td], scratch.ff_gate[0..tff], p2, t_len, w.ff1_down_b);
                kernels.axpyF32(x[0..td], scratch.proj_out[0..td], self.hp.enc_ffn_scale);
            }

            // 2. MHSA with QK-Norm + NEOX RoPE + head-major online softmax
            rmsNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, w.attn_norm, self.hp.enc_rms_eps);
            {
                const pqkv = scratch.maybePack(scratch.norm_buf[0..td], t_len, d_model, w.attn_q.needsPacked() or w.attn_k.needsPacked() or w.attn_v.needsPacked());
                w.attn_q.matMul(self.pool, scratch.q_buf[0..td], scratch.norm_buf[0..td], pqkv, t_len, null);
                w.attn_k.matMul(self.pool, scratch.k_buf[0..td], scratch.norm_buf[0..td], pqkv, t_len, null);
                w.attn_v.matMul(self.pool, scratch.v_buf[0..td], scratch.norm_buf[0..td], pqkv, t_len, null);

                for (0..t_len) |t| {
                    const cos_r = rope.cosRow(t);
                    const sin_r = rope.sinRow(t);
                    for (0..n_heads) |h| {
                        const src_off = t * d_model + h * head_dim;
                        const dst_off = h * head_stride + t * head_dim;
                        const q_dst = scratch.q_hm[dst_off .. dst_off + head_dim];
                        const k_dst = scratch.k_hm[dst_off .. dst_off + head_dim];
                        const v_dst = scratch.v_hm[dst_off .. dst_off + head_dim];
                        if (w.attn_q_norm) |qn| {
                            kernels.rmsNorm(scratch.q_buf[src_off .. src_off + head_dim], q_dst, qn.ptr, self.hp.enc_rms_eps);
                        } else {
                            @memcpy(q_dst, scratch.q_buf[src_off .. src_off + head_dim]);
                        }
                        if (w.attn_k_norm) |kn| {
                            kernels.rmsNorm(scratch.k_buf[src_off .. src_off + head_dim], k_dst, kn.ptr, self.hp.enc_rms_eps);
                        } else {
                            @memcpy(k_dst, scratch.k_buf[src_off .. src_off + head_dim]);
                        }
                        @memcpy(v_dst, scratch.v_buf[src_off .. src_off + head_dim]);
                        kernels.ropeNeoxInPlace(q_dst, cos_r, sin_r);
                        kernels.ropeNeoxInPlace(k_dst, cos_r, sin_r);
                    }
                }

                if (self.pool.n_workers > 0 and n_heads > 1) {
                    var actx = EncAttnCtx{
                        .q_hm = scratch.q_hm[0..td],
                        .k_hm = scratch.k_hm[0..td],
                        .v_hm = scratch.v_hm[0..td],
                        .out_hm = scratch.attn_out_hm[0..td],
                        .t_len = t_len,
                        .n_heads = n_heads,
                        .head_dim = head_dim,
                        .scale = attn_scale,
                        .next_head = .init(0),
                    };
                    self.pool.dispatch(encAttnWorker, @ptrCast(&actx));
                } else {
                    for (0..n_heads) |h| {
                        const off = h * head_stride;
                        attentionHeadOnlineSoftmax(
                            scratch.q_hm[off .. off + head_stride],
                            scratch.k_hm[off .. off + head_stride],
                            scratch.v_hm[off .. off + head_stride],
                            scratch.attn_out_hm[off .. off + head_stride],
                            t_len,
                            head_dim,
                            attn_scale,
                        );
                    }
                }

                for (0..t_len) |t| {
                    for (0..n_heads) |h| {
                        const src_off = h * head_stride + t * head_dim;
                        const dst_off = t * d_model + h * head_dim;
                        @memcpy(
                            scratch.norm_buf[dst_off .. dst_off + head_dim],
                            scratch.attn_out_hm[src_off .. src_off + head_dim],
                        );
                    }
                }

                const pout = scratch.maybePack(scratch.norm_buf[0..td], t_len, d_model, w.attn_out.needsPacked());
                w.attn_out.matMul(self.pool, scratch.proj_out[0..td], scratch.norm_buf[0..td], pout, t_len, w.attn_out_b);
                kernels.axpyF32(x[0..td], scratch.proj_out[0..td], 1.0);
            }

            // 3. Conv Module: RMSNorm -> PW1 -> GLU -> DWConv1d -> BatchNorm1d -> SiLU -> PW2 + res
            rmsNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, w.conv_norm, self.hp.enc_rms_eps);
            {
                const ppw1 = scratch.maybePack(scratch.norm_buf[0..td], t_len, d_model, w.conv_pw1.needsPacked());
                w.conv_pw1.matMul(self.pool, scratch.conv_pw1_buf[0..t2d], scratch.norm_buf[0..td], ppw1, t_len, w.conv_pw1_b);
                gluFastExp(scratch.conv_glu_buf[0..td], scratch.conv_pw1_buf[0..t2d], t_len, d_model);
                depthwiseConv1d(scratch.conv_dw_buf[0..td], scratch.conv_glu_buf[0..td], t_len, d_model, w.conv_dw_w, w.conv_dw_b, self.hp.enc_conv_kernel);
                affineNormRows(scratch.norm_buf[0..td], scratch.conv_dw_buf[0..td], t_len, d_model, w.conv_bn_scale, w.conv_bn_shift);
                kernels.siluInPlace(scratch.norm_buf[0..td]);
                const ppw2 = scratch.maybePack(scratch.norm_buf[0..td], t_len, d_model, w.conv_pw2.needsPacked());
                w.conv_pw2.matMul(self.pool, scratch.proj_out[0..td], scratch.norm_buf[0..td], ppw2, t_len, w.conv_pw2_b);
                kernels.axpyF32(x[0..td], scratch.proj_out[0..td], 1.0);
            }

            // 4. Macaron SwiGLU FF2
            rmsNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, w.ff2_norm, self.hp.enc_rms_eps);
            {
                const p1 = scratch.maybePack(scratch.norm_buf[0..td], t_len, d_model, w.ff2_gate.needsPacked() or w.ff2_up.needsPacked());
                w.ff2_gate.matMul(self.pool, scratch.ff_gate[0..tff], scratch.norm_buf[0..td], p1, t_len, w.ff2_gate_b);
                w.ff2_up.matMul(self.pool, scratch.ff_up[0..tff], scratch.norm_buf[0..td], p1, t_len, w.ff2_up_b);
                swigluInPlace(scratch.ff_gate[0..tff], scratch.ff_up[0..tff]);
                const p2 = scratch.maybePack(scratch.ff_gate[0..tff], t_len, d_ff, w.ff2_down.needsPacked());
                w.ff2_down.matMul(self.pool, scratch.proj_out[0..td], scratch.ff_gate[0..tff], p2, t_len, w.ff2_down_b);
                kernels.axpyF32(x[0..td], scratch.proj_out[0..td], self.hp.enc_ffn_scale);
            }
        }

        // Final encoder RMSNorm
        rmsNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, self.enc_final_norm, self.hp.enc_rms_eps);
        @memcpy(x[0..td], scratch.norm_buf[0..td]);
    }

    /// Precompute Cross-Attention K and V once per audio chunk, stored head-major
    /// `[layer, cross_head, t_enc, dec_head_dim]`.
    fn precomputeCrossKv(
        self: *CohereTranscribeModel,
        enc_out: []const f32,
        t_enc: usize,
        cross_k: []f32,
        cross_v: []f32,
    ) !void {
        const n_kv: usize = self.hp.dec_cross_n_heads;
        const hd: usize = self.hp.dec_head_dim;
        const kv_dim = n_kv * hd;
        const layer_stride = t_enc * kv_dim;
        const head_stride = t_enc * hd;

        const tmp_k = try self.allocator.alloc(f32, layer_stride);
        defer self.allocator.free(tmp_k);
        const tmp_v = try self.allocator.alloc(f32, layer_stride);
        defer self.allocator.free(tmp_v);

        for (self.dec_layers, 0..) |*w, li| {
            w.cross_k.matMul(self.pool, tmp_k, enc_out, null, t_enc, null);
            w.cross_v.matMul(self.pool, tmp_v, enc_out, null, t_enc, null);

            const dst_k = cross_k[li * layer_stride .. (li + 1) * layer_stride];
            const dst_v = cross_v[li * layer_stride .. (li + 1) * layer_stride];
            for (0..t_enc) |t| {
                for (0..n_kv) |kvh| {
                    const src_off = t * kv_dim + kvh * hd;
                    const dst_off = kvh * head_stride + t * hd;
                    if (w.cross_k_norm) |kn| {
                        kernels.rmsNorm(tmp_k[src_off .. src_off + hd], dst_k[dst_off .. dst_off + hd], kn.ptr, self.hp.dec_rms_eps);
                    } else {
                        @memcpy(dst_k[dst_off .. dst_off + hd], tmp_k[src_off .. src_off + hd]);
                    }
                    @memcpy(dst_v[dst_off .. dst_off + hd], tmp_v[src_off .. src_off + hd]);
                }
            }
        }
    }

    /// Single autoregressive decoder step (0 heap allocations).
    fn decodeStep(
        self: *CohereTranscribeModel,
        token_id: u32,
        t_enc: usize,
        cross_k: []const f32,
        cross_v: []const f32,
        compute_logits: bool,
    ) !u32 {
        const pos = self.dec_state.kv_len;
        if (pos >= self.dec_state.effective_max_seq) return error.ContextExceeded;
        if (token_id >= self.hp.vocab_size) return error.InvalidTokenId;

        const d_model: usize = self.hp.dec_d_model;
        const d_ff: usize = self.hp.dec_d_ff;
        const n_heads: usize = self.hp.dec_n_heads;
        const n_kv: usize = self.hp.dec_n_kv_heads;
        const n_cross_kv: usize = self.hp.dec_cross_n_heads;
        const hd: usize = self.hp.dec_head_dim;
        const heads_per_kv = n_heads / n_kv;
        const heads_per_cross_kv = n_heads / n_cross_kv;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        const ds = &self.dec_state;
        try lookupEmbedding(self.dec_token_embd, token_id, ds.x);

        const cos_r = self.dec_rope.cosRow(pos);
        const sin_r = self.dec_rope.sinRow(pos);

        const self_head_stride = ds.effective_max_seq * hd;
        const self_layer_stride = n_kv * self_head_stride;
        const cross_head_stride = t_enc * hd;
        const cross_layer_stride = n_cross_kv * cross_head_stride;

        for (self.dec_layers, 0..) |*w, li| {
            // 1. Self-Attention (GQA + QK-Norm + NEOX RoPE + KV-Cache)
            kernels.rmsNorm(ds.x, ds.norm, w.attn_norm.ptr, self.hp.dec_rms_eps);
            {
                const pqkv = ds.maybePack(ds.norm, d_model, w.attn_q.needsPacked() or w.attn_k.needsPacked() or w.attn_v.needsPacked());
                w.attn_q.matMul(self.pool, ds.q, ds.norm, pqkv, 1, null);
                w.attn_k.matMul(self.pool, ds.k_step, ds.norm, pqkv, 1, null);
                w.attn_v.matMul(self.pool, ds.v_step, ds.norm, pqkv, 1, null);

                // Apply QK-Norm + RoPE to Q and K, and store K/V into self-attention cache
                for (0..n_heads) |h| {
                    const q_h = ds.q[h * hd ..][0..hd];
                    if (w.self_q_norm) |qn| kernels.rmsNorm(q_h, q_h, qn.ptr, self.hp.dec_rms_eps);
                    kernels.ropeNeoxInPlace(q_h, cos_r, sin_r);
                }
                const sk_layer = ds.self_k[li * self_layer_stride .. (li + 1) * self_layer_stride];
                const sv_layer = ds.self_v[li * self_layer_stride .. (li + 1) * self_layer_stride];
                for (0..n_kv) |kvh| {
                    const k_vec = ds.k_step[kvh * hd ..][0..hd];
                    if (w.self_k_norm) |kn| kernels.rmsNorm(k_vec, k_vec, kn.ptr, self.hp.dec_rms_eps);
                    kernels.ropeNeoxInPlace(k_vec, cos_r, sin_r);
                    const cache_off = kvh * self_head_stride + pos * hd;
                    @memcpy(sk_layer[cache_off .. cache_off + hd], k_vec);
                    @memcpy(sv_layer[cache_off .. cache_off + hd], ds.v_step[kvh * hd ..][0..hd]);
                }

                for (0..n_heads) |h| {
                    const kvh = h / heads_per_kv;
                    const k_h = sk_layer[kvh * self_head_stride ..][0 .. (pos + 1) * hd];
                    const v_h = sv_layer[kvh * self_head_stride ..][0 .. (pos + 1) * hd];
                    singleQueryOnlineSoftmax(
                        ds.q[h * hd ..][0..hd],
                        k_h,
                        v_h,
                        ds.attn_out[h * hd ..][0..hd],
                        pos + 1,
                        hd,
                        scale,
                    );
                }

                const pout = ds.maybePack(ds.attn_out, d_model, w.attn_out.needsPacked());
                w.attn_out.matMul(self.pool, ds.proj, ds.attn_out, pout, 1, null);
                kernels.axpyF32(ds.x, ds.proj, 1.0);
            }

            // 2. Cross-Attention (QK-Norm over precomputed cross_k / cross_v)
            kernels.rmsNorm(ds.x, ds.norm, w.cross_norm.ptr, self.hp.dec_rms_eps);
            {
                const pq = ds.maybePack(ds.norm, d_model, w.cross_q.needsPacked());
                w.cross_q.matMul(self.pool, ds.q, ds.norm, pq, 1, null);

                const ck_layer = cross_k[li * cross_layer_stride .. (li + 1) * cross_layer_stride];
                const cv_layer = cross_v[li * cross_layer_stride .. (li + 1) * cross_layer_stride];
                for (0..n_heads) |h| {
                    const q_h = ds.q[h * hd ..][0..hd];
                    if (w.cross_q_norm) |qn| kernels.rmsNorm(q_h, q_h, qn.ptr, self.hp.dec_rms_eps);
                    const kvh = h / heads_per_cross_kv;
                    const k_h = ck_layer[kvh * cross_head_stride ..][0..cross_head_stride];
                    const v_h = cv_layer[kvh * cross_head_stride ..][0..cross_head_stride];
                    singleQueryOnlineSoftmax(
                        q_h,
                        k_h,
                        v_h,
                        ds.attn_out[h * hd ..][0..hd],
                        t_enc,
                        hd,
                        scale,
                    );
                }

                const pout = ds.maybePack(ds.attn_out, d_model, w.cross_out.needsPacked());
                w.cross_out.matMul(self.pool, ds.proj, ds.attn_out, pout, 1, null);
                kernels.axpyF32(ds.x, ds.proj, 1.0);
            }

            // 3. SwiGLU FFN
            kernels.rmsNorm(ds.x, ds.norm, w.ffn_norm.ptr, self.hp.dec_rms_eps);
            {
                const p1 = ds.maybePack(ds.norm, d_model, w.ffn_gate.needsPacked() or w.ffn_up.needsPacked());
                w.ffn_gate.matMul(self.pool, ds.ff_gate, ds.norm, p1, 1, null);
                w.ffn_up.matMul(self.pool, ds.ff_up, ds.norm, p1, 1, null);
                swigluInPlace(ds.ff_gate, ds.ff_up);
                const p2 = ds.maybePack(ds.ff_gate, d_ff, w.ffn_down.needsPacked());
                w.ffn_down.matMul(self.pool, ds.proj, ds.ff_gate, p2, 1, null);
                kernels.axpyF32(ds.x, ds.proj, 1.0);
            }
        }

        ds.kv_len = pos + 1;
        if (!compute_logits) return self.hp.eos_id;

        // Final RMSNorm -> lm_head -> deterministic argmax
        kernels.rmsNorm(ds.x, ds.norm, self.dec_final_norm.ptr, self.hp.dec_rms_eps);
        const plm = ds.maybePack(ds.norm, d_model, self.dec_lm_head.needsPacked());
        self.dec_lm_head.matMul(self.pool, ds.logits, ds.norm, plm, 1, null);
        return argmaxDeterministic(ds.logits);
    }

    /// Batched autoregressive decoder step for `active_n = active_slots.len` active chunks
    /// (0 heap allocations). All linear projections (Q/K/V/O, Cross-Q/O, FFN, lm_head) execute
    /// as a single batched `matMulCpu(n_tokens = active_n)` so decoder weights are read once
    /// per step across the entire active batch with bit-exact parity to `decodeStep()`.
    fn decodeStepBatch(
        self: *CohereTranscribeModel,
        bds: *BatchDecState,
        pos: usize,
        active_slots: []const usize,
        active_toks: []const u32,
        encoded: []const EncodedChunk,
        compute_logits: bool,
        out_next_toks: []u32,
    ) !void {
        const active_n = active_slots.len;
        std.debug.assert(active_n >= 1 and active_n <= bds.cap_b);
        std.debug.assert(active_toks.len == active_n and out_next_toks.len == active_n);
        if (pos >= bds.effective_max_seq) return error.ContextExceeded;

        const d_model: usize = self.hp.dec_d_model;
        const d_ff: usize = self.hp.dec_d_ff;
        const n_heads: usize = self.hp.dec_n_heads;
        const n_kv: usize = self.hp.dec_n_kv_heads;
        const n_cross_kv: usize = self.hp.dec_cross_n_heads;
        const hd: usize = self.hp.dec_head_dim;
        const kv_dim = n_kv * hd;
        const heads_per_kv = n_heads / n_kv;
        const heads_per_cross_kv = n_heads / n_cross_kv;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const vocab_size: usize = self.hp.vocab_size;

        const bd = active_n * d_model;
        const bkv = active_n * kv_dim;
        const bff = active_n * d_ff;

        const x_buf = bds.x[0..bd];
        const norm_buf = bds.norm[0..bd];
        const q_buf = bds.q[0..bd];
        const k_buf = bds.k_step[0..bkv];
        const v_buf = bds.v_step[0..bkv];
        const attn_out_buf = bds.attn_out[0..bd];
        const proj_buf = bds.proj[0..bd];
        const ff_gate_buf = bds.ff_gate[0..bff];
        const ff_up_buf = bds.ff_up[0..bff];

        for (active_toks, 0..) |tid, a| {
            if (tid >= vocab_size) return error.InvalidTokenId;
            try lookupEmbedding(self.dec_token_embd, tid, x_buf[a * d_model ..][0..d_model]);
        }

        const cos_r = self.dec_rope.cosRow(pos);
        const sin_r = self.dec_rope.sinRow(pos);

        const self_head_stride = bds.effective_max_seq * hd;
        const self_layer_stride = n_kv * self_head_stride;
        const self_slot_stride = self.hp.dec_n_layers * self_layer_stride;

        for (self.dec_layers, 0..) |*w, li| {
            // 1. Self-Attention (batched Q/K/V/O, per-slot QK-Norm + RoPE + KV-Cache)
            rmsNormRows(norm_buf, x_buf, active_n, d_model, w.attn_norm, self.hp.dec_rms_eps);
            {
                const pqkv = bds.maybePack(norm_buf, active_n, d_model, w.attn_q.needsPacked() or w.attn_k.needsPacked() or w.attn_v.needsPacked());
                w.attn_q.matMulCpu(self.pool, q_buf, norm_buf, pqkv, active_n, null);
                w.attn_k.matMulCpu(self.pool, k_buf, norm_buf, pqkv, active_n, null);
                w.attn_v.matMulCpu(self.pool, v_buf, norm_buf, pqkv, active_n, null);

                for (active_slots, 0..) |slot, a| {
                    const q_row = q_buf[a * d_model ..][0..d_model];
                    const k_row = k_buf[a * kv_dim ..][0..kv_dim];
                    const v_row = v_buf[a * kv_dim ..][0..kv_dim];
                    const out_row = attn_out_buf[a * d_model ..][0..d_model];

                    for (0..n_heads) |h| {
                        const q_h = q_row[h * hd ..][0..hd];
                        if (w.self_q_norm) |qn| kernels.rmsNorm(q_h, q_h, qn.ptr, self.hp.dec_rms_eps);
                        kernels.ropeNeoxInPlace(q_h, cos_r, sin_r);
                    }

                    const base_off = slot * self_slot_stride + li * self_layer_stride;
                    const sk_layer = bds.self_k[base_off .. base_off + self_layer_stride];
                    const sv_layer = bds.self_v[base_off .. base_off + self_layer_stride];
                    for (0..n_kv) |kvh| {
                        const k_vec = k_row[kvh * hd ..][0..hd];
                        if (w.self_k_norm) |kn| kernels.rmsNorm(k_vec, k_vec, kn.ptr, self.hp.dec_rms_eps);
                        kernels.ropeNeoxInPlace(k_vec, cos_r, sin_r);
                        const cache_off = kvh * self_head_stride + pos * hd;
                        @memcpy(sk_layer[cache_off .. cache_off + hd], k_vec);
                        @memcpy(sv_layer[cache_off .. cache_off + hd], v_row[kvh * hd ..][0..hd]);
                    }

                    for (0..n_heads) |h| {
                        const kvh = h / heads_per_kv;
                        const k_h = sk_layer[kvh * self_head_stride ..][0 .. (pos + 1) * hd];
                        const v_h = sv_layer[kvh * self_head_stride ..][0 .. (pos + 1) * hd];
                        singleQueryOnlineSoftmax(
                            q_row[h * hd ..][0..hd],
                            k_h,
                            v_h,
                            out_row[h * hd ..][0..hd],
                            pos + 1,
                            hd,
                            scale,
                        );
                    }
                }

                const pout = bds.maybePack(attn_out_buf, active_n, d_model, w.attn_out.needsPacked());
                w.attn_out.matMulCpu(self.pool, proj_buf, attn_out_buf, pout, active_n, null);
                kernels.axpyF32(x_buf, proj_buf, 1.0);
            }

            // 2. Cross-Attention (batched Cross-Q/O, per-slot Cross-KV)
            rmsNormRows(norm_buf, x_buf, active_n, d_model, w.cross_norm, self.hp.dec_rms_eps);
            {
                const pq = bds.maybePack(norm_buf, active_n, d_model, w.cross_q.needsPacked());
                w.cross_q.matMulCpu(self.pool, q_buf, norm_buf, pq, active_n, null);

                for (active_slots, 0..) |slot, a| {
                    const ec = encoded[slot];
                    const t_enc = ec.t_enc;
                    const cross_head_stride = t_enc * hd;
                    const cross_layer_stride = n_cross_kv * cross_head_stride;
                    const ck_layer = ec.cross_k[li * cross_layer_stride .. (li + 1) * cross_layer_stride];
                    const cv_layer = ec.cross_v[li * cross_layer_stride .. (li + 1) * cross_layer_stride];

                    const q_row = q_buf[a * d_model ..][0..d_model];
                    const out_row = attn_out_buf[a * d_model ..][0..d_model];

                    for (0..n_heads) |h| {
                        const q_h = q_row[h * hd ..][0..hd];
                        if (w.cross_q_norm) |qn| kernels.rmsNorm(q_h, q_h, qn.ptr, self.hp.dec_rms_eps);
                        const kvh = h / heads_per_cross_kv;
                        const k_h = ck_layer[kvh * cross_head_stride ..][0..cross_head_stride];
                        const v_h = cv_layer[kvh * cross_head_stride ..][0..cross_head_stride];
                        singleQueryOnlineSoftmax(
                            q_h,
                            k_h,
                            v_h,
                            out_row[h * hd ..][0..hd],
                            t_enc,
                            hd,
                            scale,
                        );
                    }
                }

                const pout = bds.maybePack(attn_out_buf, active_n, d_model, w.cross_out.needsPacked());
                w.cross_out.matMulCpu(self.pool, proj_buf, attn_out_buf, pout, active_n, null);
                kernels.axpyF32(x_buf, proj_buf, 1.0);
            }

            // 3. SwiGLU FFN (batched Gate/Up/Down)
            rmsNormRows(norm_buf, x_buf, active_n, d_model, w.ffn_norm, self.hp.dec_rms_eps);
            {
                const p1 = bds.maybePack(norm_buf, active_n, d_model, w.ffn_gate.needsPacked() or w.ffn_up.needsPacked());
                w.ffn_gate.matMulCpu(self.pool, ff_gate_buf, norm_buf, p1, active_n, null);
                w.ffn_up.matMulCpu(self.pool, ff_up_buf, norm_buf, p1, active_n, null);
                swigluInPlace(ff_gate_buf, ff_up_buf);
                const p2 = bds.maybePack(ff_gate_buf, active_n, d_ff, w.ffn_down.needsPacked());
                w.ffn_down.matMulCpu(self.pool, proj_buf, ff_gate_buf, p2, active_n, null);
                kernels.axpyF32(x_buf, proj_buf, 1.0);
            }
        }

        if (!compute_logits) {
            @memset(out_next_toks, self.hp.eos_id);
            return;
        }

        // Final RMSNorm -> batched lm_head -> per-slot deterministic argmax
        rmsNormRows(norm_buf, x_buf, active_n, d_model, self.dec_final_norm, self.hp.dec_rms_eps);
        const plm = bds.maybePack(norm_buf, active_n, d_model, self.dec_lm_head.needsPacked());
        const logits_buf = bds.logits[0 .. active_n * vocab_size];
        self.dec_lm_head.matMulCpu(self.pool, logits_buf, norm_buf, plm, active_n, null);
        for (0..active_n) |a| {
            out_next_toks[a] = argmaxDeterministic(logits_buf[a * vocab_size ..][0..vocab_size]);
        }
    }

    fn detokenize(self: *const CohereTranscribeModel, allocator: std.mem.Allocator, tokens: []const u32) ![]u8 {
        return detokenizePieces(
            allocator,
            self.vocab,
            tokens,
            self.hp.decoder_start_token_id,
            self.hp.eos_id,
        );
    }
};

/// Repetition loop guard: returns true if a suffix of length `1..16` tokens
/// repeats at least 4 times consecutively at the end of `tokens`.
pub fn hasRepetitionLoop(tokens: []const u32) bool {
    const n = tokens.len;
    const max_period = @min(@as(usize, 16), n / 4);
    var period: usize = 1;
    while (period <= max_period) : (period += 1) {
        const tail = tokens[n - period .. n];
        if (std.mem.eql(u32, tokens[n - 2 * period .. n - period], tail) and
            std.mem.eql(u32, tokens[n - 3 * period .. n - 2 * period], tail) and
            std.mem.eql(u32, tokens[n - 4 * period .. n - 3 * period], tail))
        {
            return true;
        }
    }
    return false;
}

inline fn hexNibble(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'A'...'F' => c - 'A' + 10,
        'a'...'f' => c - 'a' + 10,
        else => null,
    };
}

/// Parse a SentencePiece byte-fallback token `<0xHH>` into its raw byte value.
pub fn parseSpByteToken(piece: []const u8) ?u8 {
    if (piece.len != 6) return null;
    if (piece[0] != '<' or piece[1] != '0' or (piece[2] != 'x' and piece[2] != 'X') or piece[5] != '>') return null;
    const hi = hexNibble(piece[3]) orelse return null;
    const lo = hexNibble(piece[4]) orelse return null;
    return (hi << 4) | lo;
}

/// Detokenize SentencePiece tokens, decoding `▁` -> `' '` and `<0xHH>` byte-fallback
/// tokens directly into raw UTF-8 bytes.
pub fn detokenizePieces(
    allocator: std.mem.Allocator,
    vocab: anytype,
    tokens: []const u32,
    start_id: u32,
    eos_id: u32,
) ![]u8 {
    const sp_space = "\xe2\x96\x81"; // SentencePiece '▁' (U+2581)
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    for (tokens) |tid| {
        if (tid == start_id or tid == eos_id) continue;
        if (tid >= vocab.len) continue;
        const piece: []const u8 = vocab[tid];
        if (piece.len >= 4 and std.mem.startsWith(u8, piece, "<|") and std.mem.endsWith(u8, piece, "|>")) continue;
        if (std.mem.eql(u8, piece, "<pad>") or std.mem.eql(u8, piece, "<unk>")) continue;
        if (parseSpByteToken(piece)) |raw_byte| {
            try out.append(allocator, raw_byte);
            continue;
        }
        var i: usize = 0;
        while (i < piece.len) {
            if (i + 3 <= piece.len and std.mem.eql(u8, piece[i .. i + 3], sp_space)) {
                if (out.items.len > 0) {
                    try out.append(allocator, ' ');
                }
                i += 3;
            } else {
                try out.append(allocator, piece[i]);
                i += 1;
            }
        }
    }
    return out.toOwnedSlice(allocator);
}

fn lookupEmbedding(wm: WeightMatrix, token_id: u32, dst: []f32) !void {
    const row: usize = token_id;
    const cols: usize = wm.in_dim;
    std.debug.assert(dst.len == cols);
    switch (wm.data) {
        .f32 => |ptr| {
            const off = row * cols;
            @memcpy(dst, ptr[off .. off + cols]);
        },
        .f16 => |ptr| {
            const off = row * cols;
            for (0..cols) |i| {
                dst[i] = @floatCast(ptr[off + i]);
            }
        },
        .q8_0 => |blocks| {
            const n_blocks = cols / 32;
            const row_blocks = blocks[row * n_blocks ..][0..n_blocks];
            for (row_blocks, 0..) |blk, bi| {
                const scale: f32 = @floatCast(blk.d);
                const out = dst[bi * 32 ..][0..32];
                for (0..32) |k| {
                    out[k] = scale * @as(f32, @floatFromInt(blk.qs[k]));
                }
            }
        },
        else => return error.UnsupportedDtype,
    }
}

fn optF32(allocator: std.mem.Allocator, g: *const gguf.GenericGguf, name: []const u8) !?[]f32 {
    if (g.getTensor(name)) |tv| return try tv.copyToF32(allocator);
    return null;
}

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

const SyntheticGgufBuilder = struct {
    allocator: std.mem.Allocator,
    kvs: std.ArrayList(u8) = .empty,
    n_kv: u64 = 0,
    tensors: std.ArrayList(TensorSpec) = .empty,
    data: std.ArrayList(u8) = .empty,

    const TensorSpec = struct {
        name: []const u8,
        dims: [4]u64,
        n_dims: u32,
        offset: u64,
    };

    fn deinit(self: *SyntheticGgufBuilder) void {
        self.kvs.deinit(self.allocator);
        for (self.tensors.items) |t| self.allocator.free(t.name);
        self.tensors.deinit(self.allocator);
        self.data.deinit(self.allocator);
    }

    fn appendInt(list: *std.ArrayList(u8), allocator: std.mem.Allocator, comptime T: type, v: T) !void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        try list.appendSlice(allocator, &b);
    }

    fn appendStr(list: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
        try appendInt(list, allocator, u64, s.len);
        try list.appendSlice(allocator, s);
    }

    fn addString(self: *SyntheticGgufBuilder, key: []const u8, val: []const u8) !void {
        try appendStr(&self.kvs, self.allocator, key);
        try appendInt(&self.kvs, self.allocator, u32, 8);
        try appendStr(&self.kvs, self.allocator, val);
        self.n_kv += 1;
    }

    fn addU32(self: *SyntheticGgufBuilder, key: []const u8, val: u32) !void {
        try appendStr(&self.kvs, self.allocator, key);
        try appendInt(&self.kvs, self.allocator, u32, 4);
        try appendInt(&self.kvs, self.allocator, u32, val);
        self.n_kv += 1;
    }

    fn addF32(self: *SyntheticGgufBuilder, key: []const u8, val: f32) !void {
        try appendStr(&self.kvs, self.allocator, key);
        try appendInt(&self.kvs, self.allocator, u32, 6);
        try appendInt(&self.kvs, self.allocator, u32, @bitCast(val));
        self.n_kv += 1;
    }

    fn addTokenArray(self: *SyntheticGgufBuilder, tokens: []const []const u8) !void {
        try appendStr(&self.kvs, self.allocator, "tokenizer.ggml.tokens");
        try appendInt(&self.kvs, self.allocator, u32, 9); // array
        try appendInt(&self.kvs, self.allocator, u32, 8); // string
        try appendInt(&self.kvs, self.allocator, u64, tokens.len);
        for (tokens) |tok| try appendStr(&self.kvs, self.allocator, tok);
        self.n_kv += 1;
    }

    fn addTensorF32(self: *SyntheticGgufBuilder, name: []const u8, dims: []const u64, seed: u32) !void {
        // Align tensor data to 32 bytes
        while (self.data.items.len % 32 != 0) try self.data.append(self.allocator, 0);
        const offset: u64 = self.data.items.len;

        var total: usize = 1;
        var d4: [4]u64 = .{ 1, 1, 1, 1 };
        for (dims, 0..) |d, i| {
            d4[i] = d;
            total *= @intCast(d);
        }

        var state: u32 = seed *% 2654435761 +% 1;
        for (0..total) |_| {
            state = state *% 1664525 +% 1013904223;
            const norm: f32 = (@as(f32, @floatFromInt(state >> 16)) / 65536.0 - 0.5) * 0.1;
            try appendInt(&self.data, self.allocator, u32, @bitCast(norm));
        }

        try self.tensors.append(self.allocator, .{
            .name = try self.allocator.dupe(u8, name),
            .dims = d4,
            .n_dims = @intCast(dims.len),
            .offset = offset,
        });
    }

    fn addTensorOnes(self: *SyntheticGgufBuilder, name: []const u8, len: u64) !void {
        while (self.data.items.len % 32 != 0) try self.data.append(self.allocator, 0);
        const offset: u64 = self.data.items.len;
        const one_bits: u32 = @bitCast(@as(f32, 1.0));
        for (0..@as(usize, @intCast(len))) |_| {
            try appendInt(&self.data, self.allocator, u32, one_bits);
        }
        try self.tensors.append(self.allocator, .{
            .name = try self.allocator.dupe(u8, name),
            .dims = .{ len, 1, 1, 1 },
            .n_dims = 1,
            .offset = offset,
        });
    }

    fn finish(self: *SyntheticGgufBuilder) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "GGUF");
        try appendInt(&out, self.allocator, u32, 3);
        try appendInt(&out, self.allocator, u64, self.tensors.items.len);
        try appendInt(&out, self.allocator, u64, self.n_kv);
        try out.appendSlice(self.allocator, self.kvs.items);

        for (self.tensors.items) |t| {
            try appendStr(&out, self.allocator, t.name);
            try appendInt(&out, self.allocator, u32, t.n_dims);
            for (0..t.n_dims) |i| try appendInt(&out, self.allocator, u64, t.dims[i]);
            try appendInt(&out, self.allocator, u32, 0); // F32
            try appendInt(&out, self.allocator, u64, t.offset);
        }

        while (out.items.len % 32 != 0) try out.append(self.allocator, 0);
        try out.appendSlice(self.allocator, self.data.items);
        return out.toOwnedSlice(self.allocator);
    }
};

fn buildTinyCohereV2Gguf(allocator: std.mem.Allocator, arch: []const u8) ![]u8 {
    var b = SyntheticGgufBuilder{ .allocator = allocator };
    defer b.deinit();

    const d_model: u64 = 32;
    const d_ff: u64 = 64;
    const head_dim: u64 = 16;
    const n_heads: u64 = 2;
    const n_kv_heads: u64 = 1;
    const kv_dim: u64 = n_kv_heads * head_dim;
    const sub_c: u64 = 4;
    const sub_k: u64 = 3;
    const n_mels: u64 = 8;
    const f_out: u64 = 2; // 8 -> 4 -> 2
    const conv_k: u64 = 3;
    const vocab: u64 = 32;

    try b.addString("general.architecture", arch);
    try b.addU32("stt.cohere_v2.encoder.n_layers", 1);
    try b.addU32("stt.cohere_v2.encoder.d_model", @intCast(d_model));
    try b.addU32("stt.cohere_v2.encoder.n_heads", @intCast(n_heads));
    try b.addU32("stt.cohere_v2.encoder.head_dim", @intCast(head_dim));
    try b.addU32("stt.cohere_v2.encoder.d_ff", @intCast(d_ff));
    try b.addF32("stt.cohere_v2.encoder.ffn_residual_scale", 0.5);
    try b.addF32("stt.cohere_v2.encoder.rms_norm_eps", 1e-5);
    try b.addF32("stt.cohere_v2.encoder.rope_theta", 10000.0);
    try b.addU32("stt.cohere_v2.encoder.conv_kernel", @intCast(conv_k));
    try b.addF32("stt.cohere_v2.encoder.conv_bn_eps", 1e-5);
    try b.addU32("stt.cohere_v2.encoder.subsampling_channels", @intCast(sub_c));
    try b.addU32("stt.cohere_v2.encoder.subsampling_kernel", @intCast(sub_k));
    try b.addU32("stt.cohere_v2.encoder.subsampling_stride", 2);
    try b.addU32("stt.cohere_v2.encoder.subsampling_factor", 4); // 2 stages
    try b.addString("stt.cohere_v2.encoder.subsampling_act", "silu");
    try b.addU32("stt.cohere_v2.encoder.num_mel_bins", @intCast(n_mels));
    try b.addU32("stt.cohere_v2.decoder.n_layers", 1);
    try b.addU32("stt.cohere_v2.decoder.d_model", @intCast(d_model));
    try b.addU32("stt.cohere_v2.decoder.n_heads", @intCast(n_heads));
    try b.addU32("stt.cohere_v2.decoder.n_kv_heads", @intCast(n_kv_heads));
    try b.addU32("stt.cohere_v2.decoder.cross_n_heads", @intCast(n_heads));
    try b.addU32("stt.cohere_v2.decoder.head_dim", @intCast(head_dim));
    try b.addU32("stt.cohere_v2.decoder.d_ff", @intCast(d_ff));
    try b.addF32("stt.cohere_v2.decoder.rms_norm_eps", 1e-5);
    try b.addF32("stt.cohere_v2.decoder.rope_theta", 10000.0);
    try b.addU32("stt.cohere_v2.decoder.max_position_embeddings", 32);
    try b.addU32("stt.cohere_v2.decoder.vocab_size", @intCast(vocab));
    try b.addU32("stt.cohere_v2.decoder_start_token_id", 1);
    try b.addU32("stt.cohere_v2.generation.max_length", 6);
    try b.addU32("tokenizer.ggml.eos_token_id", 2);
    try b.addF32("stt.cohere_v2.chunk.max_audio_clip_s", 35.0);

    var tok_strs: [32][]const u8 = undefined;
    tok_strs[0] = "<pad>";
    tok_strs[1] = "<bos>";
    tok_strs[2] = "<eos>";
    tok_strs[3] = "\xe2\x96\x81hello";
    tok_strs[4] = "\xe2\x96\x81world";
    for (5..32) |i| tok_strs[i] = "\xe2\x96\x81tok";
    try b.addTokenArray(&tok_strs);

    // Pre-encode (canonical handy-computer names)
    try b.addTensorF32("enc.pre_encode.conv.0.weight", &.{ sub_k, sub_k, 1, sub_c }, 1);
    try b.addTensorF32("enc.pre_encode.conv.0.bias", &.{sub_c}, 2);
    try b.addTensorF32("enc.pre_encode.conv.2.weight", &.{ sub_k, sub_k, 1, sub_c }, 3);
    try b.addTensorF32("enc.pre_encode.conv.2.bias", &.{sub_c}, 4);
    try b.addTensorF32("enc.pre_encode.conv.3.weight", &.{ 1, 1, sub_c, sub_c }, 5);
    try b.addTensorF32("enc.pre_encode.conv.3.bias", &.{sub_c}, 6);
    try b.addTensorF32("enc.pre_encode.out.weight", &.{ sub_c * f_out, d_model }, 7);
    try b.addTensorF32("enc.pre_encode.out.bias", &.{d_model}, 8);

    // Encoder layer 0
    try b.addTensorOnes("enc.blocks.0.norm_ff1.weight", d_model);
    try b.addTensorF32("enc.blocks.0.ff1.gate_proj.weight", &.{ d_model, d_ff }, 10);
    try b.addTensorF32("enc.blocks.0.ff1.up_proj.weight", &.{ d_model, d_ff }, 11);
    try b.addTensorF32("enc.blocks.0.ff1.down_proj.weight", &.{ d_ff, d_model }, 12);
    try b.addTensorOnes("enc.blocks.0.norm_attn.weight", d_model);
    try b.addTensorF32("enc.blocks.0.attn.linear_q.weight", &.{ d_model, d_model }, 13);
    try b.addTensorF32("enc.blocks.0.attn.linear_k.weight", &.{ d_model, d_model }, 14);
    try b.addTensorF32("enc.blocks.0.attn.linear_v.weight", &.{ d_model, d_model }, 15);
    try b.addTensorF32("enc.blocks.0.attn.linear_out.weight", &.{ d_model, d_model }, 16);
    try b.addTensorOnes("enc.blocks.0.attn.q_norm.weight", head_dim);
    try b.addTensorOnes("enc.blocks.0.attn.k_norm.weight", head_dim);
    try b.addTensorOnes("enc.blocks.0.norm_conv.weight", d_model);
    try b.addTensorF32("enc.blocks.0.conv.pointwise1.weight", &.{ d_model, 2 * d_model }, 17);
    try b.addTensorF32("enc.blocks.0.conv.depthwise.weight", &.{ conv_k, 1, d_model }, 18);
    try b.addTensorOnes("enc.blocks.0.conv.bn.weight", d_model);
    try b.addTensorF32("enc.blocks.0.conv.pointwise2.weight", &.{ d_model, d_model }, 19);
    try b.addTensorOnes("enc.blocks.0.norm_ff2.weight", d_model);
    try b.addTensorF32("enc.blocks.0.ff2.gate_proj.weight", &.{ d_model, d_ff }, 20);
    try b.addTensorF32("enc.blocks.0.ff2.up_proj.weight", &.{ d_model, d_ff }, 21);
    try b.addTensorF32("enc.blocks.0.ff2.down_proj.weight", &.{ d_ff, d_model }, 22);
    try b.addTensorOnes("enc.final_norm.weight", d_model);

    // Decoder
    try b.addTensorF32("dec.embed.token.weight", &.{ d_model, vocab }, 30);
    try b.addTensorOnes("dec.blocks.0.norm_self.weight", d_model);
    try b.addTensorF32("dec.blocks.0.self_attn.q.weight", &.{ d_model, d_model }, 31);
    try b.addTensorF32("dec.blocks.0.self_attn.k.weight", &.{ d_model, kv_dim }, 32);
    try b.addTensorF32("dec.blocks.0.self_attn.v.weight", &.{ d_model, kv_dim }, 33);
    try b.addTensorF32("dec.blocks.0.self_attn.out.weight", &.{ d_model, d_model }, 34);
    try b.addTensorOnes("dec.blocks.0.self_attn.q_norm.weight", head_dim);
    try b.addTensorOnes("dec.blocks.0.self_attn.k_norm.weight", head_dim);
    try b.addTensorOnes("dec.blocks.0.norm_cross.weight", d_model);
    try b.addTensorF32("dec.blocks.0.cross_attn.q.weight", &.{ d_model, d_model }, 35);
    try b.addTensorF32("dec.blocks.0.cross_attn.k.weight", &.{ d_model, d_model }, 36);
    try b.addTensorF32("dec.blocks.0.cross_attn.v.weight", &.{ d_model, d_model }, 37);
    try b.addTensorF32("dec.blocks.0.cross_attn.out.weight", &.{ d_model, d_model }, 38);
    try b.addTensorOnes("dec.blocks.0.cross_attn.q_norm.weight", head_dim);
    try b.addTensorOnes("dec.blocks.0.cross_attn.k_norm.weight", head_dim);
    try b.addTensorOnes("dec.blocks.0.norm_ff.weight", d_model);
    try b.addTensorF32("dec.blocks.0.ffn.gate_proj.weight", &.{ d_model, d_ff }, 39);
    try b.addTensorF32("dec.blocks.0.ffn.up_proj.weight", &.{ d_model, d_ff }, 40);
    try b.addTensorF32("dec.blocks.0.ffn.down_proj.weight", &.{ d_ff, d_model }, 41);
    try b.addTensorOnes("dec.final_norm.weight", d_model);

    return b.finish();
}

test "CohereV2HParams rejects unsupported architecture" {
    const alloc = std.testing.allocator;
    const bytes = try buildTinyCohereV2Gguf(alloc, "gigaam");
    defer alloc.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(alloc, bytes);
    defer g.deinit();

    try std.testing.expectError(error.UnsupportedArchitecture, CohereV2HParams.fromGguf(&g));
}

test "CohereTranscribeModel tiny d_model=32 end-to-end and bitwise 1t == 4t determinism" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const bytes = try buildTinyCohereV2Gguf(alloc, "cohere_v2");
    defer alloc.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(alloc, bytes);
    defer g.deinit();

    // 0.25s of synthetic 16 kHz audio (4000 samples)
    const pcm = try alloc.alloc(f32, 4000);
    defer alloc.free(pcm);
    for (pcm, 0..) |*s, i| {
        s.* = 0.25 * @sin(@as(f32, @floatFromInt(i)) * 0.05);
    }

    var m1 = try CohereTranscribeModel.initFromGenericGguf(alloc, io, &g, 1);
    defer m1.deinit();
    var r1 = try m1.transcribe(alloc, pcm, .{});
    defer r1.deinit(alloc);

    var m4 = try CohereTranscribeModel.initFromGenericGguf(alloc, io, &g, 4);
    defer m4.deinit();
    var r4 = try m4.transcribe(alloc, pcm, .{});
    defer r4.deinit(alloc);

    try std.testing.expectEqualSlices(u32, r1.tokens, r4.tokens);
    try std.testing.expectEqualStrings(r1.text, r4.text);
}

test "CohereTranscribeModel transcribeBatch exact parity with sequential transcribe" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const bytes = try buildTinyCohereV2Gguf(alloc, "cohere_v2");
    defer alloc.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(alloc, bytes);
    defer g.deinit();

    // 5 chunks of varying lengths + waveforms, including an empty chunk
    const c0 = try alloc.alloc(f32, 4000);
    defer alloc.free(c0);
    const c1: []const f32 = &.{};
    const c2 = try alloc.alloc(f32, 2400);
    defer alloc.free(c2);
    const c3 = try alloc.alloc(f32, 5600);
    defer alloc.free(c3);
    const c4 = try alloc.alloc(f32, 3200);
    defer alloc.free(c4);

    for (c0, 0..) |*s, i| s.* = 0.25 * @sin(@as(f32, @floatFromInt(i)) * 0.05);
    for (c2, 0..) |*s, i| s.* = 0.30 * @cos(@as(f32, @floatFromInt(i)) * 0.03 + 0.7);
    for (c3, 0..) |*s, i| s.* = 0.20 * @sin(@as(f32, @floatFromInt(i)) * 0.08 + 1.4);
    for (c4, 0..) |*s, i| s.* = 0.15 * @sin(@as(f32, @floatFromInt(i)) * 0.02 + 2.1);

    const chunks = [_][]const f32{ c0, c1, c2, c3, c4 };

    var m = try CohereTranscribeModel.initFromGenericGguf(alloc, io, &g, 4);
    defer m.deinit();

    // Sequential baseline
    var seq_results: [chunks.len]TranscribeResult = undefined;
    var seq_init: usize = 0;
    defer {
        for (seq_results[0..seq_init]) |*r| r.deinit(alloc);
    }
    for (chunks, 0..) |pcm, i| {
        seq_results[i] = try m.transcribe(alloc, pcm, .{});
        seq_init += 1;
    }

    // Batched with batch_size=4 (tests multi-wave batching: 4 + 1) and batch_size=8 (single wave)
    for ([_]usize{ 4, 8 }) |bs| {
        const batch_results = try m.transcribeBatch(alloc, &chunks, .{ .batch_size = bs });
        defer {
            for (batch_results) |*r| r.deinit(alloc);
            alloc.free(batch_results);
        }
        try std.testing.expectEqual(chunks.len, batch_results.len);
        for (0..chunks.len) |i| {
            try std.testing.expectEqualSlices(u32, seq_results[i].tokens, batch_results[i].tokens);
            try std.testing.expectEqualStrings(seq_results[i].text, batch_results[i].text);
        }
    }

    // Edge cases: empty slice & single-chunk slice
    const empty_res = try m.transcribeBatch(alloc, &.{}, .{});
    defer alloc.free(empty_res);
    try std.testing.expectEqual(@as(usize, 0), empty_res.len);

    const one_res = try m.transcribeBatch(alloc, chunks[0..1], .{});
    defer {
        for (one_res) |*r| r.deinit(alloc);
        alloc.free(one_res);
    }
    try std.testing.expectEqual(@as(usize, 1), one_res.len);
    try std.testing.expectEqualSlices(u32, seq_results[0].tokens, one_res[0].tokens);
    try std.testing.expectEqualStrings(seq_results[0].text, one_res[0].text);
}

test "cohere_transcribe: <0xHH> SentencePiece byte-fallback detokenizer" {
    const alloc = std.testing.allocator;
    // UTF-8 for "Привет" = D0 9F D1 80 D0 B8 D0 B2 D0 B5 D1 82
    const vocab = [_][]const u8{
        "<pad>", // 0
        "<bos>", // 1
        "<eos>", // 2
        "<|ru|>", // 3
        "<0xD0>", // 4
        "<0x9F>", // 5
        "<0xD1>", // 6
        "<0x80>", // 7
        "<0xd0>", // 8 (lowercase hex)
        "<0xb8>", // 9
        "<0xB2>", // 10
        "<0xB5>", // 11
        "<0x82>", // 12
        "\xe2\x96\x81world", // 13
        "<0x21>", // 14 ('!')
        "<0xZZ>", // 15 (invalid hex -> literal passthrough)
    };

    const toks = [_]u32{ 1, 3, 4, 5, 6, 7, 8, 9, 4, 10, 4, 11, 6, 12, 13, 14, 2 };
    const text = try detokenizePieces(alloc, &vocab, &toks, 1, 2);
    defer alloc.free(text);
    try std.testing.expectEqualStrings("Привет world!", text);

    try std.testing.expectEqual(@as(?u8, 0x00), parseSpByteToken("<0x00>"));
    try std.testing.expectEqual(@as(?u8, 0xFF), parseSpByteToken("<0xFF>"));
    try std.testing.expectEqual(@as(?u8, 0xAB), parseSpByteToken("<0Xab>"));
    try std.testing.expectEqual(@as(?u8, null), parseSpByteToken("<0xZZ>"));
    try std.testing.expectEqual(@as(?u8, null), parseSpByteToken("<0x1>"));
    try std.testing.expectEqual(@as(?u8, null), parseSpByteToken("<|ru|>"));
}

test "cohere_transcribe: hasRepetitionLoop guard (periods 1..16, >= 4 repeats)" {
    // Period 1
    try std.testing.expect(!hasRepetitionLoop(&[_]u32{ 42, 42, 42 }));
    try std.testing.expect(hasRepetitionLoop(&[_]u32{ 42, 42, 42, 42 }));
    try std.testing.expect(hasRepetitionLoop(&[_]u32{ 1, 2, 3, 9, 9, 9, 9 }));

    // Period 3
    try std.testing.expect(!hasRepetitionLoop(&[_]u32{ 10, 20, 30, 10, 20, 30, 10, 20, 30 }));
    try std.testing.expect(hasRepetitionLoop(&[_]u32{ 5, 10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30 }));

    // Period 16 (boundary)
    var p16: [64]u32 = undefined;
    for (0..4) |rep| {
        for (0..16) |k| p16[rep * 16 + k] = @intCast(10 + k);
    }
    try std.testing.expect(hasRepetitionLoop(&p16));
    try std.testing.expect(!hasRepetitionLoop(p16[0..63]));

    // Period 17 (above cap 16 -> should NOT trigger)
    var p17: [68]u32 = undefined;
    for (0..4) |rep| {
        for (0..17) |k| p17[rep * 17 + k] = @intCast(50 + k);
    }
    try std.testing.expect(!hasRepetitionLoop(&p17));
}

test "cohere_transcribe: buildPrompt resolves <|lang|> token" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const bytes = try buildTinyCohereV2Gguf(alloc, "cohere_v2");
    defer alloc.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(alloc, bytes);
    defer g.deinit();

    var m = try CohereTranscribeModel.initFromGenericGguf(alloc, io, &g, 1);
    defer m.deinit();

    // Patch vocab entries with Cohere prompt special tokens & language tags
    const patches = [_]struct { idx: usize, s: []const u8 }{
        .{ .idx = 5, .s = "<|startofcontext|>" },
        .{ .idx = 6, .s = "<|startoftranscript|>" },
        .{ .idx = 7, .s = "<|pnc|>" },
        .{ .idx = 8, .s = "<|verbatim|>" },
        .{ .idx = 9, .s = "<|en|>" },
        .{ .idx = 10, .s = "<|ru|>" },
    };
    for (patches) |p| {
        alloc.free(m.vocab[p.idx]);
        m.vocab[p.idx] = try alloc.dupe(u8, p.s);
    }

    var prompt: [6]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 6), m.buildPrompt(&prompt, "ru"));
    try std.testing.expectEqual(@as(u32, 10), prompt[5]);

    try std.testing.expectEqual(@as(usize, 6), m.buildPrompt(&prompt, null));
    try std.testing.expectEqual(@as(u32, 9), prompt[5]);

    try std.testing.expectEqual(@as(usize, 6), m.buildPrompt(&prompt, "auto"));
    try std.testing.expectEqual(@as(u32, 9), prompt[5]);
}

test "cohere_transcribe: Q8_0 1-pass GPU runCohereDecodeStep parity vs CPU decodeStep" {
    const alloc = std.testing.allocator;
    const gpu = metal_gguf.global() orelse return;

    const d_model: usize = 64;
    const d_ff: usize = 128;
    const n_heads: usize = 4;
    const n_kv: usize = 2;
    const n_cross_kv: usize = 4;
    const hd: usize = 16;
    const kv_dim = n_kv * hd;
    const cross_kv_dim = n_cross_kv * hd;
    const vocab_size: usize = 64;
    const max_seq: usize = 16;
    const t_enc: usize = 6;
    const n_layers: usize = 2;
    const rms_eps: f32 = 1e-5;

    var prng = std.Random.DefaultPrng.init(0xC04E_8888);
    const rand = prng.random();

    var f32_bufs: std.ArrayList([]f32) = .empty;
    defer {
        for (f32_bufs.items) |b| alloc.free(b);
        f32_bufs.deinit(alloc);
    }
    var q8_bufs: std.ArrayList([]gguf.BlockQ8_0) = .empty;
    defer {
        for (q8_bufs.items) |b| alloc.free(b);
        q8_bufs.deinit(alloc);
    }

    const mkF32 = struct {
        fn f(a: std.mem.Allocator, list: *std.ArrayList([]f32), r: std.Random, n: usize, sc: f32, bias: f32) ![]f32 {
            const s = try a.alloc(f32, n);
            errdefer a.free(s);
            for (s) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * sc + bias;
            try list.append(a, s);
            return s;
        }
    }.f;

    const mkQ8 = struct {
        fn f(a: std.mem.Allocator, list: *std.ArrayList([]gguf.BlockQ8_0), r: std.Random, out_d: usize, in_d: usize) !WeightMatrix {
            const nb = in_d / 32;
            const blks = try a.alloc(gguf.BlockQ8_0, out_d * nb);
            errdefer a.free(blks);
            for (blks) |*blk| {
                blk.d = @floatCast(0.01 + r.float(f32) * 0.02);
                for (&blk.qs) |*q| q.* = @intCast(@as(i32, @intCast(r.intRangeAtMost(u8, 0, 200))) - 100);
            }
            try list.append(a, blks);
            return .{ .out_dim = out_d, .in_dim = in_d, .data = .{ .q8_0 = blks.ptr } };
        }
    }.f;

    var layers: [n_layers]DecLayerWeights = undefined;
    var gpu_descs: [n_layers]metal_gguf.CohereDecLayerDesc = undefined;
    for (0..n_layers) |li| {
        const attn_q = try mkQ8(alloc, &q8_bufs, rand, d_model, d_model);
        const attn_k = try mkQ8(alloc, &q8_bufs, rand, kv_dim, d_model);
        const attn_v = try mkQ8(alloc, &q8_bufs, rand, kv_dim, d_model);
        const attn_out = try mkQ8(alloc, &q8_bufs, rand, d_model, d_model);
        const cross_q = try mkQ8(alloc, &q8_bufs, rand, d_model, d_model);
        const cross_k = try mkQ8(alloc, &q8_bufs, rand, cross_kv_dim, d_model);
        const cross_v = try mkQ8(alloc, &q8_bufs, rand, cross_kv_dim, d_model);
        const cross_out = try mkQ8(alloc, &q8_bufs, rand, d_model, d_model);
        const ffn_gate = try mkQ8(alloc, &q8_bufs, rand, d_ff, d_model);
        const ffn_up = try mkQ8(alloc, &q8_bufs, rand, d_ff, d_model);
        const ffn_down = try mkQ8(alloc, &q8_bufs, rand, d_model, d_ff);

        layers[li] = .{
            .attn_norm = try mkF32(alloc, &f32_bufs, rand, d_model, 0.1, 1.0),
            .attn_q = attn_q,
            .attn_k = attn_k,
            .attn_v = attn_v,
            .attn_out = attn_out,
            .self_q_norm = try mkF32(alloc, &f32_bufs, rand, hd, 0.1, 1.0),
            .self_k_norm = try mkF32(alloc, &f32_bufs, rand, hd, 0.1, 1.0),
            .cross_norm = try mkF32(alloc, &f32_bufs, rand, d_model, 0.1, 1.0),
            .cross_q = cross_q,
            .cross_k = cross_k,
            .cross_v = cross_v,
            .cross_out = cross_out,
            .cross_q_norm = try mkF32(alloc, &f32_bufs, rand, hd, 0.1, 1.0),
            .cross_k_norm = null,
            .ffn_norm = try mkF32(alloc, &f32_bufs, rand, d_model, 0.1, 1.0),
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .ffn_down = ffn_down,
        };
        gpu_descs[li] = .{
            .attn_norm = layers[li].attn_norm,
            .attn_q = attn_q.toMetalDesc().?,
            .attn_k = attn_k.toMetalDesc().?,
            .attn_v = attn_v.toMetalDesc().?,
            .attn_out = attn_out.toMetalDesc().?,
            .self_q_norm = layers[li].self_q_norm,
            .self_k_norm = layers[li].self_k_norm,
            .cross_norm = layers[li].cross_norm,
            .cross_q = cross_q.toMetalDesc().?,
            .cross_out = cross_out.toMetalDesc().?,
            .cross_q_norm = layers[li].cross_q_norm,
            .ffn_norm = layers[li].ffn_norm,
            .ffn_gate = ffn_gate.toMetalDesc().?,
            .ffn_up = ffn_up.toMetalDesc().?,
            .ffn_down = ffn_down.toMetalDesc().?,
        };
    }

    const final_norm = try mkF32(alloc, &f32_bufs, rand, d_model, 0.1, 1.0);
    const lm_head = try mkQ8(alloc, &q8_bufs, rand, vocab_size, d_model);
    const cross_k = try mkF32(alloc, &f32_bufs, rand, n_layers * n_cross_kv * t_enc * hd, 0.2, 0.0);
    const cross_v = try mkF32(alloc, &f32_bufs, rand, n_layers * n_cross_kv * t_enc * hd, 0.2, 0.0);

    var rope = try RopeTable.init(alloc, max_seq, hd, 10000.0);
    defer rope.deinit(alloc);

    const gpu_cfg = metal_gguf.CohereDecGpuConfig{
        .n_layers = n_layers,
        .d_model = d_model,
        .d_ff = d_ff,
        .n_heads = n_heads,
        .n_kv_heads = n_kv,
        .n_cross_kv_heads = n_cross_kv,
        .head_dim = hd,
        .vocab_size = vocab_size,
        .max_seq_len = max_seq,
        .rms_norm_eps = rms_eps,
    };
    var gpu_ctx = gpu.initCohereDecodeCtx(gpu_cfg, &gpu_descs, final_norm, lm_head.toMetalDesc().?, rope.cos_buf, rope.sin_buf) orelse return error.MetalInitFailed;
    defer gpu_ctx.deinit();
    try std.testing.expect(gpu.uploadCohereCrossKv(&gpu_ctx, t_enc, cross_k, cross_v));

    // CPU reference state
    const hp = CohereV2HParams{
        .dec_n_layers = n_layers,
        .dec_d_model = d_model,
        .dec_n_heads = n_heads,
        .dec_n_kv_heads = n_kv,
        .dec_cross_n_heads = n_cross_kv,
        .dec_head_dim = hd,
        .dec_d_ff = d_ff,
        .dec_rms_eps = rms_eps,
        .dec_max_pos = max_seq,
        .vocab_size = vocab_size,
        .gen_max_length = max_seq - 1,
    };
    var ds = try DecState.init(alloc, hp);
    defer ds.deinit(alloc);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const self_head_stride = max_seq * hd;
    const self_layer_stride = n_kv * self_head_stride;
    const cross_head_stride = t_enc * hd;
    const cross_layer_stride = n_cross_kv * cross_head_stride;

    // Compare 5 autoregressive decode steps: CPU vs 1-pass GPU
    var emb: [d_model]f32 = undefined;
    for (0..5) |pos| {
        for (&emb, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(pos * 13 + i * 7))) * 0.25;

        // CPU step
        @memcpy(ds.x, &emb);
        const cos_r = rope.cosRow(pos);
        const sin_r = rope.sinRow(pos);
        for (&layers, 0..) |*w, li| {
            kernels.rmsNorm(ds.x, ds.norm, w.attn_norm.ptr, rms_eps);
            w.attn_q.matMulCpu(null, ds.q, ds.norm, null, 1, null);
            w.attn_k.matMulCpu(null, ds.k_step, ds.norm, null, 1, null);
            w.attn_v.matMulCpu(null, ds.v_step, ds.norm, null, 1, null);
            for (0..n_heads) |h| {
                const q_h = ds.q[h * hd ..][0..hd];
                kernels.rmsNorm(q_h, q_h, w.self_q_norm.?.ptr, rms_eps);
                kernels.ropeNeoxInPlace(q_h, cos_r, sin_r);
            }
            const sk_l = ds.self_k[li * self_layer_stride .. (li + 1) * self_layer_stride];
            const sv_l = ds.self_v[li * self_layer_stride .. (li + 1) * self_layer_stride];
            for (0..n_kv) |kvh| {
                const kv = ds.k_step[kvh * hd ..][0..hd];
                kernels.rmsNorm(kv, kv, w.self_k_norm.?.ptr, rms_eps);
                kernels.ropeNeoxInPlace(kv, cos_r, sin_r);
                const off = kvh * self_head_stride + pos * hd;
                @memcpy(sk_l[off .. off + hd], kv);
                @memcpy(sv_l[off .. off + hd], ds.v_step[kvh * hd ..][0..hd]);
            }
            for (0..n_heads) |h| {
                const kvh = h / (n_heads / n_kv);
                singleQueryOnlineSoftmax(ds.q[h * hd ..][0..hd], sk_l[kvh * self_head_stride ..][0 .. (pos + 1) * hd], sv_l[kvh * self_head_stride ..][0 .. (pos + 1) * hd], ds.attn_out[h * hd ..][0..hd], pos + 1, hd, scale);
            }
            w.attn_out.matMulCpu(null, ds.proj, ds.attn_out, null, 1, null);
            kernels.axpyF32(ds.x, ds.proj, 1.0);

            kernels.rmsNorm(ds.x, ds.norm, w.cross_norm.ptr, rms_eps);
            w.cross_q.matMulCpu(null, ds.q, ds.norm, null, 1, null);
            const ck_l = cross_k[li * cross_layer_stride .. (li + 1) * cross_layer_stride];
            const cv_l = cross_v[li * cross_layer_stride .. (li + 1) * cross_layer_stride];
            for (0..n_heads) |h| {
                const q_h = ds.q[h * hd ..][0..hd];
                kernels.rmsNorm(q_h, q_h, w.cross_q_norm.?.ptr, rms_eps);
                const kvh = h / (n_heads / n_cross_kv);
                singleQueryOnlineSoftmax(q_h, ck_l[kvh * cross_head_stride ..][0..cross_head_stride], cv_l[kvh * cross_head_stride ..][0..cross_head_stride], ds.attn_out[h * hd ..][0..hd], t_enc, hd, scale);
            }
            w.cross_out.matMulCpu(null, ds.proj, ds.attn_out, null, 1, null);
            kernels.axpyF32(ds.x, ds.proj, 1.0);

            kernels.rmsNorm(ds.x, ds.norm, w.ffn_norm.ptr, rms_eps);
            w.ffn_gate.matMulCpu(null, ds.ff_gate, ds.norm, null, 1, null);
            w.ffn_up.matMulCpu(null, ds.ff_up, ds.norm, null, 1, null);
            swigluInPlace(ds.ff_gate, ds.ff_up);
            w.ffn_down.matMulCpu(null, ds.proj, ds.ff_gate, null, 1, null);
            kernels.axpyF32(ds.x, ds.proj, 1.0);
        }
        kernels.rmsNorm(ds.x, ds.norm, final_norm.ptr, rms_eps);
        lm_head.matMulCpu(null, ds.logits, ds.norm, null, 1, null);
        const cpu_tok = argmaxDeterministic(ds.logits);

        const gpu_tok = gpu.runCohereDecodeStep(&gpu_ctx, pos, &emb, t_enc, true) orelse return error.GpuDecodeFailed;
        try std.testing.expectEqual(cpu_tok, gpu_tok);
    }
}
