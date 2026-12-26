//! Shared schema constants, safe activation quantization, portable `@Vector` math/linear
//! adapters, fail-closed GGUF tensor validators, and bidirectional CPU/Metal-GPU ragged-batch
//! Transformer encoder for the Panini Sanskrit ML Suite (`panini-morph-v1`, `panini-phon-v1`,
//! `panini-ctx-v1`).
//!
//! 100% pure-Zig 0.17.1 (0 C/C++, 0 Python, 0 inline asm, 0 dependencies on `ashtadhyaya`).

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const metal_gguf = @import("../core/metal_gguf.zig");

const Allocator = std.mem.Allocator;
pub const BlockQ8_0 = gguf.BlockQ8_0;
pub const PackedAct4 = kernels.PackedAct4;

// ============================================================================
// Schema Constants (`panini-morph-schema/v1` + `panini-ctx-v1`)
// ============================================================================

pub const SCHEMA_VERSION_MORPH: []const u8 = "panini-morph-schema/v1";
pub const SCHEMA_VERSION_CTX: []const u8 = "panini-ctx-v1";
pub const EXPECTED_SCHEMA_SHA256: []const u8 =
    "454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676";

pub const VOCAB_SIZE: usize = 256;
pub const LEMMA_VOCAB_SIZE: usize = 128;
pub const IPA_VOCAB_SIZE: usize = 63;
pub const COARSE_VOCAB_SIZE: usize = 15;
pub const IPA_COUNT: u8 = 62;
pub const COARSE_COUNT: u8 = 14;

pub const PAD_ID: u8 = 0;
pub const BOS_ID: u8 = 1;
pub const EOS_ID: u8 = 2;
pub const UNK_ID: u8 = 3;
pub const MODE_SLP1_ID: u8 = 4;
pub const MODE_IPA_ID: u8 = 5;
pub const SEP_ID: u8 = 6;
pub const MASK_ID: u8 = 7;

pub const SLP1_MIN: u8 = 32;
pub const SLP1_MAX: u8 = 126;
pub const IPA_OFFSET: u8 = 128;
pub const COARSE_OFFSET: u8 = 192;

pub const NUM_SLOTS: usize = 16;
pub const SLOT_VOCAB_SIZES = [NUM_SLOTS]usize{
    16, 13, 9, 4, 4, 12, 11, 4, 4, 25, 25, 46, 5, 4, 7, 3,
};

pub const SLOT_OFFSETS: [NUM_SLOTS]usize = blk: {
    var offs: [NUM_SLOTS]usize = undefined;
    var acc: usize = 0;
    for (SLOT_VOCAB_SIZES, 0..) |sz, i| {
        offs[i] = acc;
        acc += sz;
    }
    break :blk offs;
};

pub const SLOT_VOCAB_TOTAL: usize = blk: {
    var acc: usize = 0;
    for (SLOT_VOCAB_SIZES) |sz| acc += sz;
    break :blk acc;
};

pub const OP_TAG_NAMES = [16][]const u8{
    "subanta",
    "present",
    "lit",
    "lan",
    "participle_active",
    "participle_active_fem",
    "participle_middle",
    "absolutive",
    "krdanta_feminine",
    "stri_feminine",
    "taddhita",
    "compound",
    "bahuvrihi",
    "pronoun_subanta",
    "sarvanaman",
    "prakriya",
};

pub const SLOT_NAMES = [NUM_SLOTS][]const u8{
    "op_tag_id",
    "stem_class_id",
    "vibhakti_id",
    "vacana_id",
    "gender_id",
    "lakara_id",
    "gana_id",
    "purusha_id",
    "pada_id",
    "upasarga1_id",
    "upasarga2_id",
    "prakriya_kind_id",
    "taddhita_affix_id",
    "stri_target_id",
    "pronoun_kind_id",
    "absolutive_krt_id",
};

pub const MAX_ALIGNED_PHONEMES: usize = 2;

pub const AlignedIpa = struct {
    phoneme_id: u8, // 0..61
    coarse_id: u8, // 0..13
};

comptime {
    std.debug.assert(NUM_SLOTS == 16);
    std.debug.assert(SLOT_VOCAB_TOTAL == 192);
    std.debug.assert(OP_TAG_NAMES.len == SLOT_VOCAB_SIZES[0]);
    std.debug.assert(MASK_ID > SEP_ID and MASK_ID < SLP1_MIN);
}

// ============================================================================
// Safe Activation Quantization (1-to-1 with `ashtadhyaya/src/ml/morph_infer.zig`)
// ============================================================================

/// Safe Q8_0 row quantization for activations:
/// - Checks all 32 lanes for finiteness (`(v - v) == 0.0`, avoiding `@max` NaN swallowing).
/// - Rounds `d` through `f16` BEFORE computing `inv_d = 1.0 / d_f32`.
/// - Zeroes the block on non-finite inputs, `f16` overflow, or `f16` underflow to 0.
/// - Clamps `@round(v * inv_d)` strictly to `[-127.0, 127.0]` before `@intFromFloat`.
pub fn quantizeRowQ8_0Safe(src: []const f32, dst: [*]BlockQ8_0) void {
    const n_blocks = src.len / 32;
    const V8 = @Vector(8, f32);
    const zero8: V8 = @splat(0.0);
    const min_q: V8 = @splat(-127.0);
    const max_q: V8 = @splat(127.0);

    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const base = b * 32;
        const v0: V8 = src[base..][0..8].*;
        const v1: V8 = src[base + 8 ..][0..8].*;
        const v2: V8 = src[base + 16 ..][0..8].*;
        const v3: V8 = src[base + 24 ..][0..8].*;

        const fin0 = (v0 - v0) == zero8;
        const fin1 = (v1 - v1) == zero8;
        const fin2 = (v2 - v2) == zero8;
        const fin3 = (v3 - v3) == zero8;
        const all_finite = @reduce(.And, fin0) and @reduce(.And, fin1) and @reduce(.And, fin2) and @reduce(.And, fin3);

        if (!all_finite) {
            dst[b].d = 0.0;
            dst[b].qs = @splat(0);
            continue;
        }

        const m01 = @max(@abs(v0), @abs(v1));
        const m23 = @max(@abs(v2), @abs(v3));
        const amax = @reduce(.Max, @max(m01, m23));

        const d_f16: f16 = @floatCast(amax / 127.0);
        const d_f32: f32 = @floatCast(d_f16);
        if (!std.math.isFinite(amax) or !std.math.isFinite(d_f32) or d_f32 == 0.0) {
            dst[b].d = 0.0;
            dst[b].qs = @splat(0);
            continue;
        }

        const inv_d: f32 = 1.0 / d_f32;
        const idv: V8 = @splat(inv_d);
        dst[b].d = d_f16;
        dst[b].qs[0..8].* = @as(@Vector(8, i8), @intFromFloat(@min(@max(@round(v0 * idv), min_q), max_q)));
        dst[b].qs[8..16].* = @as(@Vector(8, i8), @intFromFloat(@min(@max(@round(v1 * idv), min_q), max_q)));
        dst[b].qs[16..24].* = @as(@Vector(8, i8), @intFromFloat(@min(@max(@round(v2 * idv), min_q), max_q)));
        dst[b].qs[24..32].* = @as(@Vector(8, i8), @intFromFloat(@min(@max(@round(v3 * idv), min_q), max_q)));
    }
}

/// Safe packed 4-token activation quantization into `PackedAct4` for `kernels.matMulPacked4Range`.
pub fn quantizeMatrixPacked4Safe(
    src: [*]const f32,
    dst: [*]PackedAct4,
    n_tokens: usize,
    k: usize,
) void {
    const n_blocks = k / 32;
    const n_chunks = (n_tokens + 3) / 4;
    const V8 = @Vector(8, f32);
    const zero8: V8 = @splat(0.0);
    const min_q: V8 = @splat(-127.0);
    const max_q: V8 = @splat(127.0);

    var c: usize = 0;
    while (c < n_chunks) : (c += 1) {
        const base_t = c * 4;
        const dst_chunk = dst + c * n_blocks;
        var b: usize = 0;
        while (b < n_blocks) : (b += 1) {
            const blk_off = b * 32;
            var d_arr: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
            inline for (0..4) |lane| {
                const t = base_t + lane;
                if (t < n_tokens) {
                    const row = src + t * k + blk_off;
                    const v0: V8 = row[0..8].*;
                    const v1: V8 = row[8..16].*;
                    const v2: V8 = row[16..24].*;
                    const v3: V8 = row[24..32].*;

                    const fin0 = (v0 - v0) == zero8;
                    const fin1 = (v1 - v1) == zero8;
                    const fin2 = (v2 - v2) == zero8;
                    const fin3 = (v3 - v3) == zero8;
                    const all_finite = @reduce(.And, fin0) and @reduce(.And, fin1) and @reduce(.And, fin2) and @reduce(.And, fin3);

                    if (!all_finite) {
                        dst_chunk[b].qs[lane] = @splat(0);
                    } else {
                        const m01 = @max(@abs(v0), @abs(v1));
                        const m23 = @max(@abs(v2), @abs(v3));
                        const amax = @reduce(.Max, @max(m01, m23));
                        const d_f16: f16 = @floatCast(amax / 127.0);
                        const d_f32: f32 = @floatCast(d_f16);
                        if (!std.math.isFinite(amax) or !std.math.isFinite(d_f32) or d_f32 == 0.0) {
                            dst_chunk[b].qs[lane] = @splat(0);
                        } else {
                            const inv_d: f32 = 1.0 / d_f32;
                            const idv: V8 = @splat(inv_d);
                            d_arr[lane] = d_f32;
                            dst_chunk[b].qs[lane][0..8].* = @as(@Vector(8, i8), @intFromFloat(@min(@max(@round(v0 * idv), min_q), max_q)));
                            dst_chunk[b].qs[lane][8..16].* = @as(@Vector(8, i8), @intFromFloat(@min(@max(@round(v1 * idv), min_q), max_q)));
                            dst_chunk[b].qs[lane][16..24].* = @as(@Vector(8, i8), @intFromFloat(@min(@max(@round(v2 * idv), min_q), max_q)));
                            dst_chunk[b].qs[lane][24..32].* = @as(@Vector(8, i8), @intFromFloat(@min(@max(@round(v3 * idv), min_q), max_q)));
                        }
                    }
                } else {
                    dst_chunk[b].qs[lane] = @splat(0);
                }
            }
            dst_chunk[b].d = d_arr;
        }
    }
}

pub fn quantizeBatchInput(
    src: []const f32,
    n_tokens: usize,
    k: usize,
    act_packed: ?[]PackedAct4,
    act_q8: ?[]BlockQ8_0,
) void {
    if (n_tokens == 1) {
        if (act_q8) |q8| {
            quantizeRowQ8_0Safe(src[0..k], q8.ptr);
            return;
        }
    }
    if (act_packed) |packed_buf| {
        quantizeMatrixPacked4Safe(src.ptr, packed_buf.ptr, n_tokens, k);
    }
}

// ============================================================================
// Linear & Math Primitives (Adapters to `src/core/kernels.zig`)
// ============================================================================

inline fn dotF32Unaligned(w: [*]align(1) const f32, x: [*]const f32, k: usize) f32 {
    const V8f = @Vector(8, f32);
    var acc0: V8f = @splat(0.0);
    var acc1: V8f = @splat(0.0);
    var i: usize = 0;
    while (i + 15 < k) : (i += 16) {
        const w0: V8f = @as(*align(1) const V8f, @ptrCast(w + i)).*;
        const w1: V8f = @as(*align(1) const V8f, @ptrCast(w + i + 8)).*;
        const x0: V8f = x[i..][0..8].*;
        const x1: V8f = x[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8f, w0, x0, acc0);
        acc1 = @mulAdd(V8f, w1, x1, acc1);
    }
    while (i + 7 < k) : (i += 8) {
        const w0: V8f = @as(*align(1) const V8f, @ptrCast(w + i)).*;
        const x0: V8f = x[i..][0..8].*;
        acc0 = @mulAdd(V8f, w0, x0, acc0);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < k) : (i += 1) {
        sum = @mulAdd(f32, w[i], x[i], sum);
    }
    return sum;
}

pub fn matMulF32Range(
    w_base: [*]align(1) const f32,
    x_f32: [*]const f32,
    y_out: [*]f32,
    n_tokens: usize,
    k: usize,
    y_stride: usize,
    row_start: usize,
    row_end: usize,
) void {
    var r = row_start;
    while (r < row_end) : (r += 1) {
        const w = w_base + r * k;
        for (0..n_tokens) |t| {
            y_out[t * y_stride + r] = dotF32Unaligned(w, x_f32 + t * k, k);
        }
    }
}

pub fn linearExactVec(
    w: gguf.TensorView,
    x_f32: []const f32,
    y_out: []f32,
    in_dim: usize,
    out_dim: usize,
) void {
    switch (w.dtype) {
        .f32 => {
            const wp = w.asF32Ptr();
            for (0..out_dim) |r| {
                y_out[r] = dotF32Unaligned(wp + r * in_dim, x_f32.ptr, in_dim);
            }
        },
        .f16 => {
            const wp = w.asF16Ptr();
            const x_slice = x_f32[0..in_dim];
            for (0..out_dim) |r| {
                y_out[r] = kernels.dotF16F32(wp + r * in_dim, x_slice);
            }
        },
        .q8_0 => {
            const wp = w.asQ8_0Ptr();
            const n_blocks = in_dim / 32;
            for (0..out_dim) |r| {
                y_out[r] = kernels.dotQ8_0F32(wp + r * n_blocks, x_f32.ptr, n_blocks);
            }
        },
        else => unreachable,
    }
}

pub fn linearBatch(
    w: gguf.TensorView,
    x_f32: []const f32,
    x_packed: ?[]const PackedAct4,
    x_q8: ?[]const BlockQ8_0,
    y_out: []f32,
    n_tokens: usize,
    in_dim: usize,
    out_dim: usize,
    ref_f32: bool,
) void {
    switch (w.dtype) {
        .f32 => matMulF32Range(w.asF32Ptr(), x_f32.ptr, y_out.ptr, n_tokens, in_dim, out_dim, 0, out_dim),
        .f16 => kernels.matMulF16F32Range(
            y_out[0 .. n_tokens * out_dim],
            out_dim,
            w.asF16Ptr(),
            x_f32[0 .. n_tokens * in_dim],
            n_tokens,
            in_dim,
            0,
            out_dim,
        ),
        .q8_0 => {
            const n_blocks = in_dim / 32;
            if (ref_f32) {
                kernels.matMulQ8_0F32Range(w.asQ8_0Ptr(), x_f32.ptr, y_out.ptr, n_tokens, n_blocks, out_dim, 0, out_dim);
            } else if (n_tokens == 1 and x_q8 != null) {
                kernels.matVecQ8_0Range(w.asQ8_0Ptr(), x_q8.?.ptr, y_out.ptr, n_blocks, 0, out_dim);
            } else if (x_packed != null) {
                kernels.matMulPacked4Range(w.asQ8_0Ptr(), x_packed.?.ptr, y_out.ptr, n_tokens, n_blocks, out_dim, 0, out_dim);
            } else {
                kernels.matMulQ8_0F32Range(w.asQ8_0Ptr(), x_f32.ptr, y_out.ptr, n_tokens, n_blocks, out_dim, 0, out_dim);
            }
        },
        else => unreachable,
    }
}

pub fn embeddingLookup(
    w: gguf.TensorView,
    row_idx: usize,
    dst: []f32,
    scale: f32,
) void {
    const d_model = dst.len;
    switch (w.dtype) {
        .f32 => {
            const src = w.asF32Ptr() + row_idx * d_model;
            for (dst, 0..d_model) |*out, i| out.* = src[i] * scale;
        },
        .f16 => {
            const src = w.asF16Ptr() + row_idx * d_model;
            for (dst, 0..d_model) |*out, i| out.* = @as(f32, @floatCast(src[i])) * scale;
        },
        .q8_0 => {
            const n_blocks = d_model / 32;
            kernels.dequantizeRowQ8_0(w.asQ8_0Ptr() + row_idx * n_blocks, dst, scale);
        },
        else => unreachable,
    }
}

pub fn embeddingLookupAdd(
    w: gguf.TensorView,
    row_idx: usize,
    dst: []f32,
    tmp_row: []f32,
    scale: f32,
) void {
    const d_model = dst.len;
    switch (w.dtype) {
        .f32 => {
            const src = w.asF32Ptr() + row_idx * d_model;
            for (dst, 0..d_model) |*out, i| out.* += src[i] * scale;
        },
        .f16 => {
            const src = w.asF16Ptr() + row_idx * d_model;
            for (dst, 0..d_model) |*out, i| out.* += @as(f32, @floatCast(src[i])) * scale;
        },
        .q8_0 => {
            const n_blocks = d_model / 32;
            kernels.dequantizeRowQ8_0(w.asQ8_0Ptr() + row_idx * n_blocks, tmp_row, scale);
            addResidualInPlace(dst, tmp_row);
        },
        else => unreachable,
    }
}

pub fn siluMulInPlace(gate: []f32, up: []const f32) void {
    std.debug.assert(gate.len == up.len);
    for (gate, up) |*g, u| {
        const gv = g.*;
        const s = if (gv >= -88.0) gv / (1.0 + @exp(-gv)) else 0.0;
        g.* = s * u;
    }
}

pub fn softmaxInPlace(x: []f32) void {
    if (x.len == 0) return;
    var max_val: f32 = -std.math.inf(f32);
    for (x) |v| {
        if (v > max_val) max_val = v;
    }
    if (!std.math.isFinite(max_val)) {
        const uniform = 1.0 / @as(f32, @floatFromInt(x.len));
        for (x) |*v| v.* = uniform;
        return;
    }
    var sum: f32 = 0.0;
    for (x) |*v| {
        const e = @exp(v.* - max_val);
        v.* = e;
        sum += e;
    }
    if (sum > 0.0 and std.math.isFinite(sum)) {
        const inv_sum = 1.0 / sum;
        for (x) |*v| v.* *= inv_sum;
    } else {
        const uniform = 1.0 / @as(f32, @floatFromInt(x.len));
        for (x) |*v| v.* = uniform;
    }
}

pub fn logSoftmaxInPlace(x: []f32) void {
    if (x.len == 0) return;
    var max_val: f32 = -std.math.inf(f32);
    for (x) |v| {
        if (v > max_val) max_val = v;
    }
    if (!std.math.isFinite(max_val)) {
        const uniform_log = -@log(@as(f32, @floatFromInt(x.len)));
        for (x) |*v| v.* = uniform_log;
        return;
    }
    var sum_exp: f32 = 0.0;
    for (x) |v| {
        sum_exp += @exp(v - max_val);
    }
    const lse = max_val + @log(sum_exp);
    for (x) |*v| {
        v.* = v.* - lse;
    }
}

/// Unaligned bias addition for GGUF F32 tensors (`TensorView.asF32Ptr()` has `align(1)`).
pub fn addBiasInPlace(dst: []f32, bias: [*]align(1) const f32) void {
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 7 < dst.len) : (i += 8) {
        const d: V8 = dst[i..][0..8].*;
        const b: V8 = @as(*align(1) const V8, @ptrCast(bias + i)).*;
        dst[i..][0..8].* = d + b;
    }
    while (i < dst.len) : (i += 1) {
        dst[i] += bias[i];
    }
}

pub fn addResidualInPlace(dst: []f32, src: []const f32) void {
    std.debug.assert(dst.len == src.len);
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 7 < dst.len) : (i += 8) {
        const d: V8 = dst[i..][0..8].*;
        const s: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = d + s;
    }
    while (i < dst.len) : (i += 1) {
        dst[i] += src[i];
    }
}

/// Exact L2 normalization matching PyTorch `F.normalize(raw, p=2, dim=-1, eps=1e-12)`:
/// - Non-finite `sum_sq` (NaN/Inf) zeroes `out`.
/// - Otherwise `denom = @max(@sqrt(sum_sq), 1e-12)`.
pub fn l2NormalizeSafe(raw: []const f32, out: []f32) void {
    std.debug.assert(raw.len == out.len);
    var sum_sq: f32 = 0.0;
    for (raw) |v| {
        sum_sq = @mulAdd(f32, v, v, sum_sq);
    }
    if (!std.math.isFinite(sum_sq)) {
        @memset(out, 0.0);
        return;
    }
    const denom = @max(@sqrt(sum_sq), @as(f32, 1e-12));
    const inv_denom: f32 = 1.0 / denom;
    for (raw, out) |v, *dst| {
        dst.* = v * inv_denom;
    }
}

/// Select top-K class IDs ordered by descending logit, with deterministic tie-breaking
/// by ascending class ID. NaN logits are always ranked below all finite values.
pub fn topKSlotIds(logits: []const f32, out_ids: []u8) usize {
    const n = @min(logits.len, 256);
    const k = @min(n, out_ids.len);
    if (k == 0) return 0;

    var used: [256]bool = @splat(false);
    var picked: usize = 0;
    while (picked < k) : (picked += 1) {
        var best_idx: ?usize = null;
        var best_val: f32 = -std.math.inf(f32);
        for (0..n) |i| {
            if (used[i]) continue;
            const v = logits[i];
            if (best_idx == null) {
                best_idx = i;
                best_val = v;
            } else if (std.math.isNan(best_val)) {
                if (!std.math.isNan(v)) {
                    best_idx = i;
                    best_val = v;
                }
            } else if (!std.math.isNan(v) and v > best_val) {
                best_idx = i;
                best_val = v;
            }
        }
        const winner = best_idx.?;
        used[winner] = true;
        out_ids[picked] = @intCast(winner);
    }
    return k;
}

pub fn argmaxU8(logits: []const f32) u8 {
    var out: [1]u8 = .{0};
    _ = topKSlotIds(logits, &out);
    return out[0];
}

// ============================================================================
// Fail-Closed GGUF Tensor Validators & Metal Descriptors
// ============================================================================

pub const TensorValidateError = error{
    MissingTensor,
    UnsupportedDtype,
    InvalidTensorShape,
    Overflow,
    TruncatedTensorData,
};

pub fn require1DF32(
    file: *const gguf.GenericGguf,
    name: []const u8,
    ne0: usize,
) TensorValidateError!gguf.TensorView {
    const tv = try file.requireTensor(name);
    if (tv.dtype != .f32) return error.UnsupportedDtype;
    if (tv.n_dims != 1 or tv.dims[0] != ne0) return error.InvalidTensorShape;
    const expected = try std.math.mul(usize, ne0, 4);
    if (tv.data.len < expected) return error.TruncatedTensorData;
    return tv;
}

pub fn require2DWeight(
    file: *const gguf.GenericGguf,
    name: []const u8,
    ne0: usize,
    ne1: usize,
) TensorValidateError!gguf.TensorView {
    const tv = try file.requireTensor(name);
    switch (tv.dtype) {
        .f32, .f16, .q8_0 => {},
        else => return error.UnsupportedDtype,
    }
    if (tv.n_dims != 2 or tv.dims[0] != ne0 or tv.dims[1] != ne1) return error.InvalidTensorShape;
    if (tv.dtype == .q8_0 and ne0 % 32 != 0) return error.InvalidTensorShape;
    const expected = try tv.byteSize();
    if (tv.data.len < expected) return error.TruncatedTensorData;
    return tv;
}

pub fn require1DF32Fmt(
    file: *const gguf.GenericGguf,
    buf: []u8,
    comptime fmt: []const u8,
    idx: usize,
    ne0: usize,
) TensorValidateError!gguf.TensorView {
    const name = std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
    return require1DF32(file, name, ne0);
}

pub fn require2DFmt(
    file: *const gguf.GenericGguf,
    buf: []u8,
    comptime fmt: []const u8,
    idx: usize,
    ne0: usize,
    ne1: usize,
) TensorValidateError!gguf.TensorView {
    const name = std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
    return require2DWeight(file, name, ne0, ne1);
}

pub fn tensorToMetalDesc(
    tv: gguf.TensorView,
    out_dim: usize,
    in_dim: usize,
) ?metal_gguf.WeightDesc {
    const kind: metal_gguf.WeightKind = switch (tv.dtype) {
        .q8_0 => .q8_0,
        .f16 => .f16,
        else => return null,
    };
    if (kind == .q8_0 and (in_dim % 32 != 0)) return null;
    if (tv.n_dims != 2 or tv.dims[0] != in_dim or tv.dims[1] != out_dim) return null;
    const desc = metal_gguf.WeightDesc{
        .kind = kind,
        .ptr = tv.data.ptr,
        .out_dim = out_dim,
        .in_dim = in_dim,
    };
    if (tv.data.len < desc.byteSize()) return null;
    return desc;
}

// ============================================================================
// Shared Bidirectional Transformer Encoder (CPU + Metal GPU Ragged-Batch)
// ============================================================================

pub const EncLayerWeights = struct {
    attn_norm: gguf.TensorView,
    attn_q: gguf.TensorView,
    attn_k: gguf.TensorView,
    attn_v: gguf.TensorView,
    attn_o: gguf.TensorView,
    ffn_norm: gguf.TensorView,
    ffn_gate: gguf.TensorView,
    ffn_up: gguf.TensorView,
    ffn_down: gguf.TensorView,
};

pub const EncConfig = struct {
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    head_dim: usize,
    max_pos: usize,
    rms_eps: f32,
};

pub const RopeTables = struct {
    cos: []f32,
    sin: []f32,

    pub fn deinit(self: *RopeTables, allocator: Allocator) void {
        if (self.cos.len > 0) allocator.free(self.cos);
        if (self.sin.len > 0) allocator.free(self.sin);
        self.cos = &.{};
        self.sin = &.{};
    }
};

/// Precompute NeoX RoPE cos/sin tables `(max_pos, head_dim / 2)` using `f64` frequency exponentiation.
pub fn precomputeRopeTables(
    allocator: Allocator,
    max_pos: usize,
    head_dim: usize,
    rope_theta: f32,
) Allocator.Error!RopeTables {
    const half = head_dim / 2;
    const cos = try allocator.alloc(f32, max_pos * half);
    errdefer allocator.free(cos);
    const sin = try allocator.alloc(f32, max_pos * half);
    errdefer allocator.free(sin);

    for (0..half) |i| {
        const exp_val = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(half));
        const freq: f32 = @floatCast(1.0 / std.math.pow(f64, @as(f64, rope_theta), exp_val));
        for (0..max_pos) |pos| {
            const angle = @as(f32, @floatFromInt(pos)) * freq;
            cos[pos * half + i] = @cos(angle);
            sin[pos * half + i] = @sin(angle);
        }
    }
    return .{ .cos = cos, .sin = sin };
}

const EncoderCpuScratch = struct {
    x: []f32,
    h: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn_out: []f32,
    proj_out: []f32,
    scores: []f32,
    ffn_gate: []f32,
    ffn_up: []f32,
    act_packed: ?[]PackedAct4,
    act_q8: ?[]BlockQ8_0,

    fn init(aa: Allocator, max_t: usize, cfg: EncConfig, ref_f32: bool) Allocator.Error!EncoderCpuScratch {
        const td = max_t * cfg.d_model;
        const tff = max_t * cfg.d_ff;
        const max_blocks = @max(cfg.d_model, cfg.d_ff) / 32;
        const n_chunks = (max_t + 3) / 4;
        return .{
            .x = try aa.alloc(f32, td),
            .h = try aa.alloc(f32, td),
            .q = try aa.alloc(f32, td),
            .k = try aa.alloc(f32, td),
            .v = try aa.alloc(f32, td),
            .attn_out = try aa.alloc(f32, td),
            .proj_out = try aa.alloc(f32, td),
            .scores = try aa.alloc(f32, max_t),
            .ffn_gate = try aa.alloc(f32, tff),
            .ffn_up = try aa.alloc(f32, tff),
            .act_packed = if (!ref_f32 and max_blocks > 0)
                try aa.alloc(PackedAct4, n_chunks * max_blocks)
            else
                null,
            .act_q8 = if (!ref_f32 and max_blocks > 0)
                try aa.alloc(BlockQ8_0, max_blocks)
            else
                null,
        };
    }
};

fn runEncoderCpuWithScratch(
    scratch: *const EncoderCpuScratch,
    x_in: []const f32,
    x_out: []f32,
    t_len: usize,
    token_pos: ?[]const u32,
    cfg: EncConfig,
    layers: []const EncLayerWeights,
    final_norm: gguf.TensorView,
    rope_cos: []const f32,
    rope_sin: []const f32,
    ref_f32: bool,
) void {
    if (t_len == 0) return;

    const d_model = cfg.d_model;
    const d_ff = cfg.d_ff;
    const n_heads = cfg.n_heads;
    const head_dim = cfg.head_dim;
    const half = head_dim / 2;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const td = t_len * d_model;
    const tff = t_len * d_ff;

    const x = scratch.x[0..td];
    const h = scratch.h[0..td];
    const q = scratch.q[0..td];
    const k = scratch.k[0..td];
    const v = scratch.v[0..td];
    const attn_out = scratch.attn_out[0..td];
    const proj_out = scratch.proj_out[0..td];
    const scores = scratch.scores[0..t_len];
    const ffn_gate = scratch.ffn_gate[0..tff];
    const ffn_up = scratch.ffn_up[0..tff];
    const act_packed = scratch.act_packed;
    const act_q8: ?[]BlockQ8_0 = if (t_len == 1) scratch.act_q8 else null;

    @memcpy(x, x_in[0..td]);

    for (layers) |layer| {
        // 1. Pre-RMSNorm + Bidirectional Self-Attention
        for (0..t_len) |t| {
            kernels.rmsNorm(
                x[t * d_model ..][0..d_model],
                h[t * d_model ..][0..d_model],
                layer.attn_norm.asF32Ptr(),
                cfg.rms_eps,
            );
        }

        const need_qkv_quant = !ref_f32 and (layer.attn_q.dtype == .q8_0 or layer.attn_k.dtype == .q8_0 or layer.attn_v.dtype == .q8_0);
        if (need_qkv_quant) {
            quantizeBatchInput(h, t_len, d_model, act_packed, act_q8);
        }
        linearBatch(layer.attn_q, h, act_packed, act_q8, q, t_len, d_model, d_model, ref_f32);
        linearBatch(layer.attn_k, h, act_packed, act_q8, k, t_len, d_model, d_model, ref_f32);
        linearBatch(layer.attn_v, h, act_packed, act_q8, v, t_len, d_model, d_model, ref_f32);

        // Apply NeoX RoPE to Q and K
        for (0..t_len) |t| {
            const pos: usize = if (token_pos) |tp| @as(usize, tp[t]) else t;
            const cos_row = rope_cos[pos * half ..][0..half];
            const sin_row = rope_sin[pos * half ..][0..half];
            for (0..n_heads) |hd| {
                const off = t * d_model + hd * head_dim;
                kernels.ropeNeoxInPlace(q[off..][0..head_dim], cos_row, sin_row);
                kernels.ropeNeoxInPlace(k[off..][0..head_dim], cos_row, sin_row);
            }
        }

        // Bidirectional scaled dot-product attention
        @memset(attn_out, 0.0);
        for (0..n_heads) |hd| {
            const h_off = hd * head_dim;
            for (0..t_len) |t| {
                const q_vec = q[t * d_model + h_off ..][0..head_dim];
                for (0..t_len) |s| {
                    const k_vec = k[s * d_model + h_off ..][0..head_dim];
                    scores[s] = kernels.dotF32(q_vec, k_vec) * attn_scale;
                }
                softmaxInPlace(scores);
                const out_vec = attn_out[t * d_model + h_off ..][0..head_dim];
                for (0..t_len) |s| {
                    const v_vec = v[s * d_model + h_off ..][0..head_dim];
                    kernels.axpyF32(out_vec, v_vec, scores[s]);
                }
            }
        }

        if (!ref_f32 and layer.attn_o.dtype == .q8_0) {
            quantizeBatchInput(attn_out, t_len, d_model, act_packed, act_q8);
        }
        linearBatch(layer.attn_o, attn_out, act_packed, act_q8, proj_out, t_len, d_model, d_model, ref_f32);
        addResidualInPlace(x, proj_out);

        // 2. Pre-RMSNorm + SwiGLU FFN
        for (0..t_len) |t| {
            kernels.rmsNorm(
                x[t * d_model ..][0..d_model],
                h[t * d_model ..][0..d_model],
                layer.ffn_norm.asF32Ptr(),
                cfg.rms_eps,
            );
        }
        if (!ref_f32 and (layer.ffn_gate.dtype == .q8_0 or layer.ffn_up.dtype == .q8_0)) {
            quantizeBatchInput(h, t_len, d_model, act_packed, act_q8);
        }
        linearBatch(layer.ffn_gate, h, act_packed, act_q8, ffn_gate, t_len, d_model, d_ff, ref_f32);
        linearBatch(layer.ffn_up, h, act_packed, act_q8, ffn_up, t_len, d_model, d_ff, ref_f32);
        siluMulInPlace(ffn_gate, ffn_up);

        if (!ref_f32 and layer.ffn_down.dtype == .q8_0) {
            quantizeBatchInput(ffn_gate, t_len, d_ff, act_packed, act_q8);
        }
        linearBatch(layer.ffn_down, ffn_gate, act_packed, act_q8, proj_out, t_len, d_ff, d_model, ref_f32);
        addResidualInPlace(x, proj_out);
    }

    // Final encoder RMSNorm
    for (0..t_len) |t| {
        kernels.rmsNorm(
            x[t * d_model ..][0..d_model],
            x_out[t * d_model ..][0..d_model],
            final_norm.asF32Ptr(),
            cfg.rms_eps,
        );
    }
}

pub fn runEncoderCpu(
    aa: Allocator,
    x_in: []const f32,
    x_out: []f32,
    t_len: usize,
    cfg: EncConfig,
    layers: []const EncLayerWeights,
    final_norm: gguf.TensorView,
    rope_cos: []const f32,
    rope_sin: []const f32,
    ref_f32: bool,
) Allocator.Error!void {
    if (t_len == 0) return;
    const scratch = try EncoderCpuScratch.init(aa, t_len, cfg, ref_f32);
    runEncoderCpuWithScratch(&scratch, x_in, x_out, t_len, null, cfg, layers, final_norm, rope_cos, rope_sin, ref_f32);
}

fn copyF32Unaligned(aa: Allocator, tv: gguf.TensorView, len: usize) Allocator.Error![]f32 {
    const out = try aa.alloc(f32, len);
    const src = tv.asF32Ptr();
    for (out, 0..len) |*dst, i| dst.* = src[i];
    return out;
}

/// Run the bidirectional Transformer encoder over a ragged batch of sequences `[T_total, d_model]`.
/// When `use_gpu and !ref_f32` and all layer weights are `.q8_0`/`.f16` and Metal GPU is available,
/// lazily registers the mmap'd GGUF (`file.ensureMetalRegistered()`) and dispatches a single
/// 1-pass Metal command buffer via `gpu.runPaniniEncoderRagged(...)`.
/// On any GPU unavailability or `false` return, deterministically falls back to per-sequence CPU execution.
pub fn runEncoderRagged(
    aa: Allocator,
    file: *const gguf.GenericGguf,
    x_in: []const f32,
    x_out: []f32,
    t_total: usize,
    seq_offsets: []const u32,
    seq_lens: []const u32,
    token_seq_id: []const u32,
    token_pos: []const u32,
    cfg: EncConfig,
    layers: []const EncLayerWeights,
    final_norm: gguf.TensorView,
    rope_cos: []const f32,
    rope_sin: []const f32,
    use_gpu: bool,
    ref_f32: bool,
) Allocator.Error!void {
    if (t_total == 0 or seq_offsets.len == 0) return;

    if (use_gpu and !ref_f32 and layers.len > 0) {
        var all_gpu_compatible = true;
        for (layers) |l| {
            if (tensorToMetalDesc(l.attn_q, cfg.d_model, cfg.d_model) == null or
                tensorToMetalDesc(l.attn_k, cfg.d_model, cfg.d_model) == null or
                tensorToMetalDesc(l.attn_v, cfg.d_model, cfg.d_model) == null or
                tensorToMetalDesc(l.attn_o, cfg.d_model, cfg.d_model) == null or
                tensorToMetalDesc(l.ffn_gate, cfg.d_ff, cfg.d_model) == null or
                tensorToMetalDesc(l.ffn_up, cfg.d_ff, cfg.d_model) == null or
                tensorToMetalDesc(l.ffn_down, cfg.d_model, cfg.d_ff) == null)
            {
                all_gpu_compatible = false;
                break;
            }
        }

        if (all_gpu_compatible) {
            if (metal_gguf.global()) |gpu| {
                file.ensureMetalRegistered();

                const gpu_layers = try aa.alloc(metal_gguf.PaniniLayerDesc, layers.len);
                for (layers, 0..) |l, i| {
                    gpu_layers[i] = .{
                        .attn_norm = try copyF32Unaligned(aa, l.attn_norm, cfg.d_model),
                        .attn_q = tensorToMetalDesc(l.attn_q, cfg.d_model, cfg.d_model).?,
                        .attn_k = tensorToMetalDesc(l.attn_k, cfg.d_model, cfg.d_model).?,
                        .attn_v = tensorToMetalDesc(l.attn_v, cfg.d_model, cfg.d_model).?,
                        .attn_o = tensorToMetalDesc(l.attn_o, cfg.d_model, cfg.d_model).?,
                        .ffn_norm = try copyF32Unaligned(aa, l.ffn_norm, cfg.d_model),
                        .ffn_gate = tensorToMetalDesc(l.ffn_gate, cfg.d_ff, cfg.d_model).?,
                        .ffn_up = tensorToMetalDesc(l.ffn_up, cfg.d_ff, cfg.d_model).?,
                        .ffn_down = tensorToMetalDesc(l.ffn_down, cfg.d_model, cfg.d_ff).?,
                    };
                }
                const final_norm_aligned = try copyF32Unaligned(aa, final_norm, cfg.d_model);
                const gpu_cfg = metal_gguf.PaniniEncGpuConfig{
                    .d_model = cfg.d_model,
                    .d_ff = cfg.d_ff,
                    .n_heads = cfg.n_heads,
                    .head_dim = cfg.head_dim,
                    .max_pos = cfg.max_pos,
                    .rms_eps = cfg.rms_eps,
                };
                if (gpu.runPaniniEncoderRagged(
                    x_in,
                    x_out,
                    t_total,
                    seq_offsets,
                    seq_lens,
                    token_seq_id,
                    token_pos,
                    gpu_cfg,
                    gpu_layers,
                    final_norm_aligned,
                    rope_cos,
                    rope_sin,
                )) {
                    return;
                }
            }
        }
    }

    // Deterministic per-sequence CPU path (reusing scratch sized for max sequence length)
    var max_len: usize = 0;
    for (seq_lens) |l| {
        if (l > max_len) max_len = l;
    }
    if (max_len == 0) return;

    const scratch = try EncoderCpuScratch.init(aa, max_len, cfg, ref_f32);
    const d_model = cfg.d_model;
    for (seq_offsets, seq_lens) |off_u32, len_u32| {
        const off: usize = off_u32;
        const len: usize = len_u32;
        if (len == 0) continue;
        runEncoderCpuWithScratch(
            &scratch,
            x_in[off * d_model .. (off + len) * d_model],
            x_out[off * d_model .. (off + len) * d_model],
            len,
            token_pos[off .. off + len],
            cfg,
            layers,
            final_norm,
            rope_cos,
            rope_sin,
            ref_f32,
        );
    }
}

// ============================================================================
// Shared Synthetic GGUF v3 Builder (for Unit Tests across Panini Models)
// ============================================================================

pub const SynthGgufWriter = struct {
    const TensorDraft = struct {
        name: []u8,
        n_dims: u32,
        dims: [2]u64,
        dtype: gguf.GgmlType,
        payload: []u8,
    };

    allocator: Allocator,
    kv_bytes: std.ArrayList(u8) = .empty,
    n_kv: u64 = 0,
    drafts: std.ArrayList(TensorDraft) = .empty,

    pub fn init(allocator: Allocator) SynthGgufWriter {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *SynthGgufWriter) void {
        self.kv_bytes.deinit(self.allocator);
        for (self.drafts.items) |d| {
            self.allocator.free(d.name);
            self.allocator.free(d.payload);
        }
        self.drafts.deinit(self.allocator);
    }

    pub fn appendInt(list: *std.ArrayList(u8), allocator: Allocator, comptime T: type, val: T) Allocator.Error!void {
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, val, .little);
        try list.appendSlice(allocator, &buf);
    }

    pub fn appendString(list: *std.ArrayList(u8), allocator: Allocator, s: []const u8) Allocator.Error!void {
        try appendInt(list, allocator, u64, s.len);
        try list.appendSlice(allocator, s);
    }

    pub fn appendPad32(list: *std.ArrayList(u8), allocator: Allocator) Allocator.Error!void {
        const rem = list.items.len % 32;
        if (rem != 0) {
            for (0 .. 32 - rem) |_| try list.append(allocator, 0);
        }
    }

    pub fn addKvStr(self: *SynthGgufWriter, key: []const u8, val: []const u8) Allocator.Error!void {
        try appendString(&self.kv_bytes, self.allocator, key);
        try appendInt(&self.kv_bytes, self.allocator, u32, 8);
        try appendString(&self.kv_bytes, self.allocator, val);
        self.n_kv += 1;
    }

    pub fn addKvU32(self: *SynthGgufWriter, key: []const u8, val: u32) Allocator.Error!void {
        try appendString(&self.kv_bytes, self.allocator, key);
        try appendInt(&self.kv_bytes, self.allocator, u32, 4);
        try appendInt(&self.kv_bytes, self.allocator, u32, val);
        self.n_kv += 1;
    }

    pub fn addKvI32(self: *SynthGgufWriter, key: []const u8, val: i32) Allocator.Error!void {
        try appendString(&self.kv_bytes, self.allocator, key);
        try appendInt(&self.kv_bytes, self.allocator, u32, 5);
        try appendInt(&self.kv_bytes, self.allocator, i32, val);
        self.n_kv += 1;
    }

    pub fn addKvF32(self: *SynthGgufWriter, key: []const u8, val: f32) Allocator.Error!void {
        try appendString(&self.kv_bytes, self.allocator, key);
        try appendInt(&self.kv_bytes, self.allocator, u32, 6);
        try appendInt(&self.kv_bytes, self.allocator, u32, @bitCast(val));
        self.n_kv += 1;
    }

    pub fn addKvBool(self: *SynthGgufWriter, key: []const u8, val: bool) Allocator.Error!void {
        try appendString(&self.kv_bytes, self.allocator, key);
        try appendInt(&self.kv_bytes, self.allocator, u32, 7);
        try appendInt(&self.kv_bytes, self.allocator, u8, if (val) 1 else 0);
        self.n_kv += 1;
    }

    pub fn addTensor1DF32(self: *SynthGgufWriter, name: []const u8, vals: []const f32) Allocator.Error!void {
        const payload = try self.allocator.alloc(u8, vals.len * 4);
        errdefer self.allocator.free(payload);
        for (vals, 0..) |v, i| {
            std.mem.writeInt(u32, payload[i * 4 ..][0..4], @bitCast(v), .little);
        }
        const owned_name = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(owned_name);
        try self.drafts.append(self.allocator, .{
            .name = owned_name,
            .n_dims = 1,
            .dims = .{ vals.len, 1 },
            .dtype = .f32,
            .payload = payload,
        });
    }

    pub fn addTensor1DF32Rand(
        self: *SynthGgufWriter,
        name: []const u8,
        len: usize,
        val_ones: bool,
        rand: std.Random,
    ) Allocator.Error!void {
        const vals = try self.allocator.alloc(f32, len);
        defer self.allocator.free(vals);
        for (vals) |*v| {
            v.* = if (val_ones) 1.0 else (rand.float(f32) * 0.2 - 0.1);
        }
        try self.addTensor1DF32(name, vals);
    }

    pub fn addTensor2D(
        self: *SynthGgufWriter,
        name: []const u8,
        ne0: usize,
        ne1: usize,
        dtype: gguf.GgmlType,
        vals: []const f32,
    ) Allocator.Error!void {
        const ne = ne0 * ne1;
        std.debug.assert(vals.len == ne);
        var payload: []u8 = undefined;
        switch (dtype) {
            .f32 => {
                payload = try self.allocator.alloc(u8, ne * 4);
                for (vals, 0..) |v, i| {
                    std.mem.writeInt(u32, payload[i * 4 ..][0..4], @bitCast(v), .little);
                }
            },
            .f16 => {
                payload = try self.allocator.alloc(u8, ne * 2);
                for (vals, 0..) |v, i| {
                    const h: f16 = @floatCast(v);
                    std.mem.writeInt(u16, payload[i * 2 ..][0..2], @bitCast(h), .little);
                }
            },
            .q8_0 => {
                std.debug.assert(ne0 % 32 == 0);
                const n_blocks = ne / 32;
                const blocks = try self.allocator.alloc(BlockQ8_0, n_blocks);
                defer self.allocator.free(blocks);
                quantizeRowQ8_0Safe(vals, blocks.ptr);
                payload = try self.allocator.dupe(u8, std.mem.sliceAsBytes(blocks));
            },
            else => unreachable,
        }
        errdefer self.allocator.free(payload);
        const owned_name = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(owned_name);
        try self.drafts.append(self.allocator, .{
            .name = owned_name,
            .n_dims = 2,
            .dims = .{ ne0, ne1 },
            .dtype = dtype,
            .payload = payload,
        });
    }

    pub fn addTensor2DRand(
        self: *SynthGgufWriter,
        name: []const u8,
        ne0: usize,
        ne1: usize,
        dtype: gguf.GgmlType,
        rand: std.Random,
    ) Allocator.Error!void {
        const ne = ne0 * ne1;
        const vals = try self.allocator.alloc(f32, ne);
        defer self.allocator.free(vals);
        const scale: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(ne0)));
        for (vals) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * scale;
        try self.addTensor2D(name, ne0, ne1, dtype, vals);
    }

    pub fn finish(self: *SynthGgufWriter) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "GGUF");
        try appendInt(&out, self.allocator, u32, 3);
        try appendInt(&out, self.allocator, u64, self.drafts.items.len);
        try appendInt(&out, self.allocator, u64, self.n_kv);
        try out.appendSlice(self.allocator, self.kv_bytes.items);

        var rel_off: u64 = 0;
        for (self.drafts.items) |d| {
            try appendString(&out, self.allocator, d.name);
            try appendInt(&out, self.allocator, u32, d.n_dims);
            for (0..d.n_dims) |i| {
                try appendInt(&out, self.allocator, u64, d.dims[i]);
            }
            try appendInt(&out, self.allocator, u32, @intFromEnum(d.dtype));
            try appendInt(&out, self.allocator, u64, rel_off);
            const rem = d.payload.len % 32;
            const aligned = if (rem == 0) d.payload.len else d.payload.len + (32 - rem);
            rel_off += aligned;
        }

        try appendPad32(&out, self.allocator);
        for (self.drafts.items) |d| {
            try out.appendSlice(self.allocator, d.payload);
            try appendPad32(&out, self.allocator);
        }

        return out.toOwnedSlice(self.allocator);
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "W17-C panini_common: schema invariants" {
    try std.testing.expectEqual(@as(usize, 16), NUM_SLOTS);
    try std.testing.expectEqual(@as(usize, 192), SLOT_VOCAB_TOTAL);
    try std.testing.expectEqual(@as(usize, 0), SLOT_OFFSETS[0]);
    try std.testing.expectEqual(@as(usize, 16), SLOT_OFFSETS[1]);
    try std.testing.expectEqual(@as(usize, 189), SLOT_OFFSETS[15]);
    try std.testing.expectEqualStrings("subanta", OP_TAG_NAMES[0]);
    try std.testing.expectEqualStrings("prakriya", OP_TAG_NAMES[15]);
}

test "W17-C panini_common: quantizeRowQ8_0Safe and quantizeMatrixPacked4Safe handle NaN/Inf/extreme safely" {
    var src: [32]f32 = @splat(0.5);
    var blk: [1]BlockQ8_0 = undefined;

    // 1. Single NaN in middle of block must NOT panic and must zero the block
    src[17] = std.math.nan(f32);
    quantizeRowQ8_0Safe(&src, &blk);
    try std.testing.expectEqual(@as(f32, 0.0), @as(f32, @floatCast(blk[0].d)));
    for (blk[0].qs) |q| try std.testing.expectEqual(@as(i8, 0), q);

    // 2. Extreme value causing f16 scale overflow must zero cleanly without Inf/NaN
    src = @splat(1.0);
    src[3] = 1e20;
    quantizeRowQ8_0Safe(&src, &blk);
    try std.testing.expectEqual(@as(f32, 0.0), @as(f32, @floatCast(blk[0].d)));
    for (blk[0].qs) |q| try std.testing.expectEqual(@as(i8, 0), q);

    // 3. Tiny subnormal causing f16 underflow to 0 must zero cleanly without division by zero
    src = @splat(1e-12);
    quantizeRowQ8_0Safe(&src, &blk);
    try std.testing.expectEqual(@as(f32, 0.0), @as(f32, @floatCast(blk[0].d)));

    // 4. Normal finite values quantize accurately within [-127, 127]
    for (&src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 16)) * 0.25;
    quantizeRowQ8_0Safe(&src, &blk);
    try std.testing.expect(@as(f32, @floatCast(blk[0].d)) > 0.0);
    for (blk[0].qs) |q| try std.testing.expect(q >= -127 and q <= 127);

    // 5. Packed4 with Inf in lane 1 and normal values in lane 0
    var mat: [2 * 32]f32 = undefined;
    for (0..32) |i| {
        mat[i] = @as(f32, @floatFromInt(i)) * 0.1;
        mat[32 + i] = 0.5;
    }
    mat[32 + 5] = std.math.inf(f32);
    var p4: [1]PackedAct4 = undefined;
    quantizeMatrixPacked4Safe(&mat, &p4, 2, 32);
    const d_arr: [4]f32 = p4[0].d;
    try std.testing.expect(d_arr[0] > 0.0);
    try std.testing.expectEqual(@as(f32, 0.0), d_arr[1]);
    try std.testing.expectEqual(@as(f32, 0.0), d_arr[2]);
}

test "W17-C panini_common: topKSlotIds, argmaxU8, logSoftmaxInPlace, l2NormalizeSafe" {
    const logits = [_]f32{ 0.5, 2.0, std.math.nan(f32), 2.0, -1.0 };
    var out: [5]u8 = undefined;
    const k = topKSlotIds(&logits, &out);
    try std.testing.expectEqual(@as(usize, 5), k);
    try std.testing.expectEqualSlices(u8, &.{ 1, 3, 0, 4, 2 }, &out);
    try std.testing.expectEqual(@as(u8, 1), argmaxU8(&logits));

    var neg_inf = [_]f32{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
    logSoftmaxInPlace(&neg_inf);
    for (neg_inf) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expectApproxEqAbs(-@log(@as(f32, 4.0)), v, 1e-6);
    }

    var norm_out: [4]f32 = undefined;
    l2NormalizeSafe(&.{ 3.0, 4.0, 0.0, 0.0 }, &norm_out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), norm_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), norm_out[1], 1e-6);

    l2NormalizeSafe(&.{ 1.0, std.math.nan(f32), 0.0, 0.0 }, &norm_out);
    for (norm_out) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "W17-C panini_common: fail-closed tensor validators and tensorToMetalDesc" {
    const allocator = std.testing.allocator;
    var w = SynthGgufWriter.init(allocator);
    defer w.deinit();

    var prng = std.Random.DefaultPrng.init(0x1234);
    const rand = prng.random();
    try w.addKvU32("general.alignment", 32);
    try w.addTensor1DF32Rand("n1", 32, true, rand);
    try w.addTensor2DRand("w_f32", 32, 16, .f32, rand);
    try w.addTensor2DRand("w_f16", 32, 16, .f16, rand);
    try w.addTensor2DRand("w_q8", 32, 16, .q8_0, rand);

    const bytes = try w.finish();
    defer allocator.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(allocator, bytes);
    defer g.deinit();

    _ = try require1DF32(&g, "n1", 32);
    try std.testing.expectError(error.InvalidTensorShape, require1DF32(&g, "n1", 16));
    try std.testing.expectError(error.MissingTensor, require1DF32(&g, "missing", 32));
    try std.testing.expectError(error.UnsupportedDtype, require1DF32(&g, "w_f16", 32));

    const tv_f32 = try require2DWeight(&g, "w_f32", 32, 16);
    const tv_f16 = try require2DWeight(&g, "w_f16", 32, 16);
    const tv_q8 = try require2DWeight(&g, "w_q8", 32, 16);

    try std.testing.expect(tensorToMetalDesc(tv_f32, 16, 32) == null);
    try std.testing.expect(tensorToMetalDesc(tv_f16, 16, 32) != null);
    try std.testing.expect(tensorToMetalDesc(tv_q8, 16, 32) != null);
    try std.testing.expect(tensorToMetalDesc(tv_q8, 32, 16) == null); // swapped dims rejected
}
