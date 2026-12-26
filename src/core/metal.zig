//! Pure-Zig Apple Metal GPU Backend (0 C/C++, 0 Objective-C, 0 Python, 0 inline asm).
//!
//! Uses `std.DynLib` to bind `libobjc.A.dylib`, `Metal.framework`, and `Foundation.framework`
//! directly on macOS, providing zero-copy unified-memory compute dispatch for `MlxAffineLinear`
//! (4-bit and 8-bit, `group_size = 64`). On non-macOS targets, compiles cleanly and returns
//! `error.MetalUnavailable`.

const std = @import("std");
const builtin = @import("builtin");
pub const profile = @import("metal_profile.zig");

const CLOCK_UPTIME_RAW: c_int = 8;
extern "c" fn clock_gettime_nsec_np(clock_id: c_int) u64;

inline fn nowNs() u64 {
    return if (builtin.os.tag == .macos) clock_gettime_nsec_np(CLOCK_UPTIME_RAW) else 0;
}

pub const MetalError = error{
    MetalUnavailable,
    ObjCRuntimeLoadFailed,
    MetalFrameworkLoadFailed,
    DeviceCreationFailed,
    CommandQueueCreationFailed,
    ShaderCompilationFailed,
    KernelFunctionNotFound,
    PipelineCreationFailed,
    BufferCreationFailed,
    CommandBufferCreationFailed,
    CommandEncoderCreationFailed,
    UnsupportedBitWidth,
};

pub const MTLResourceStorageModeShared: usize = 0;

pub const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

const MatVecParams = extern struct {
    rows: u32,
    cols: u32,
};

const MatVecBatchParams = extern struct {
    rows: u32,
    cols: u32,
    group_size: u32,
    batch_size: u32,
};

const RmsNormParams = extern struct {
    n: u32,
    eps: f32,
};

const RmsNormBatchParams = extern struct {
    n: u32,
    batch_size: u32,
    eps: f32,
};

const QkNormRopeKvParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    layer_idx: u32,
    max_seq: u32,
    pos: u32,
    eps: f32,
};

const QkNormRopeKvBatchParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    layer_idx: u32,
    max_seq: u32,
    batch_size: u32,
    kv_slot_stride: u32,
    eps: f32,
    pos: [8]u32,
};

const GqaAttnParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    layer_idx: u32,
    max_seq: u32,
    seq_len: u32,
    attn_scale: f32,
};

const GqaAttnBatchParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    layer_idx: u32,
    max_seq: u32,
    batch_size: u32,
    kv_slot_stride: u32,
    attn_scale: f32,
    seq_len: [8]u32,
};

const ElemParams = extern struct {
    n: u32,
};

pub const CommandPass = struct {
    pool: *anyopaque,
    cmd_buf: *anyopaque,
    encoder: *anyopaque,
    t_begin_ns: u64 = 0,
};

pub const BufferBinding = struct {
    buf: *anyopaque,
    offset: usize = 0,
    index: usize,
};

pub const BytesBinding = struct {
    ptr: *const anyopaque,
    len: usize,
    index: usize,
};

/// Embedded Metal Shading Language (MSL) compute kernels for MLX affine quantized matvec
/// (`group_size = 64`, BF16 scales and biases, little-endian packed `u32` weights).
const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct MatVecParams {
    \\    uint rows;
    \\    uint cols;
    \\};
    \\
    \\kernel void mlx_affine1_matvec(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint words_per_row = (cols + 31u) >> 5u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc = 0.0f;
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 5u;
    \\        uint g = w_idx >> 1u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx = 0.0f;
    \\        float sum_x  = 0.0f;
    \\        if (col_base + 32u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 32u; ++k) {
    \\                float xv = x[col_base + k];
    \\                float q  = float((w >> k) & 1u);
    \\                sum_qx = fma(q, xv, sum_qx);
    \\                sum_x += xv;
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 32u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float xv = x[col];
    \\                    float q  = float((w >> k) & 1u);
    \\                    sum_qx = fma(q, xv, sum_qx);
    \\                    sum_x += xv;
    \\                }
    \\            }
    \\        }
    \\        acc = fma(scale, sum_qx, fma(bias, sum_x, acc));
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        out[row] = total;
    \\    }
    \\}
    \\
    \\kernel void mlx_affine2_matvec(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint r0 = tgid * 4u;
    \\    if (r0 >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint words_per_row = (cols + 15u) >> 4u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    uint r1 = min(r0 + 1u, params.rows - 1u);
    \\    uint r2 = min(r0 + 2u, params.rows - 1u);
    \\    uint r3 = min(r0 + 3u, params.rows - 1u);
    \\
    \\    device const uint*   rw0 = weights + (size_t)r0 * words_per_row;
    \\    device const uint*   rw1 = weights + (size_t)r1 * words_per_row;
    \\    device const uint*   rw2 = weights + (size_t)r2 * words_per_row;
    \\    device const uint*   rw3 = weights + (size_t)r3 * words_per_row;
    \\    device const ushort* rs0 = scales  + (size_t)r0 * groups_per_row;
    \\    device const ushort* rs1 = scales  + (size_t)r1 * groups_per_row;
    \\    device const ushort* rs2 = scales  + (size_t)r2 * groups_per_row;
    \\    device const ushort* rs3 = scales  + (size_t)r3 * groups_per_row;
    \\    device const ushort* rb0 = biases  + (size_t)r0 * groups_per_row;
    \\    device const ushort* rb1 = biases  + (size_t)r1 * groups_per_row;
    \\    device const ushort* rb2 = biases  + (size_t)r2 * groups_per_row;
    \\    device const ushort* rb3 = biases  + (size_t)r3 * groups_per_row;
    \\
    \\    float4 acc = float4(0.0f);
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w0 = rw0[w_idx];
    \\        uint w1 = rw1[w_idx];
    \\        uint w2 = rw2[w_idx];
    \\        uint w3 = rw3[w_idx];
    \\        uint col_base = w_idx << 4u;
    \\        uint g = w_idx >> 2u;
    \\        float4 scale = float4(
    \\            as_type<float>(uint(rs0[g]) << 16u),
    \\            as_type<float>(uint(rs1[g]) << 16u),
    \\            as_type<float>(uint(rs2[g]) << 16u),
    \\            as_type<float>(uint(rs3[g]) << 16u)
    \\        );
    \\        float4 bias = float4(
    \\            as_type<float>(uint(rb0[g]) << 16u),
    \\            as_type<float>(uint(rb1[g]) << 16u),
    \\            as_type<float>(uint(rb2[g]) << 16u),
    \\            as_type<float>(uint(rb3[g]) << 16u)
    \\        );
    \\
    \\        float4 sum_qx = float4(0.0f);
    \\        float sum_x = 0.0f;
    \\        if (col_base + 16u <= cols) {
    \\            device const float4* xp = (device const float4*)(x + col_base);
    \\            float4 xv0 = xp[0];
    \\            float4 xv1 = xp[1];
    \\            float4 xv2 = xp[2];
    \\            float4 xv3 = xp[3];
    \\            float4 sx_v = xv0 + xv1 + xv2 + xv3;
    \\            sum_x = sx_v.x + sx_v.y + sx_v.z + sx_v.w;
    \\            {
    \\                float4 q0 = float4(float(w0 & 3u), float((w0 >> 2u) & 3u), float((w0 >> 4u) & 3u), float((w0 >> 6u) & 3u));
    \\                float4 q1 = float4(float((w0 >> 8u) & 3u), float((w0 >> 10u) & 3u), float((w0 >> 12u) & 3u), float((w0 >> 14u) & 3u));
    \\                float4 q2 = float4(float((w0 >> 16u) & 3u), float((w0 >> 18u) & 3u), float((w0 >> 20u) & 3u), float((w0 >> 22u) & 3u));
    \\                float4 q3 = float4(float((w0 >> 24u) & 3u), float((w0 >> 26u) & 3u), float((w0 >> 28u) & 3u), float((w0 >> 30u) & 3u));
    \\                sum_qx.x = dot(q0, xv0) + dot(q1, xv1) + dot(q2, xv2) + dot(q3, xv3);
    \\            }
    \\            {
    \\                float4 q0 = float4(float(w1 & 3u), float((w1 >> 2u) & 3u), float((w1 >> 4u) & 3u), float((w1 >> 6u) & 3u));
    \\                float4 q1 = float4(float((w1 >> 8u) & 3u), float((w1 >> 10u) & 3u), float((w1 >> 12u) & 3u), float((w1 >> 14u) & 3u));
    \\                float4 q2 = float4(float((w1 >> 16u) & 3u), float((w1 >> 18u) & 3u), float((w1 >> 20u) & 3u), float((w1 >> 22u) & 3u));
    \\                float4 q3 = float4(float((w1 >> 24u) & 3u), float((w1 >> 26u) & 3u), float((w1 >> 28u) & 3u), float((w1 >> 30u) & 3u));
    \\                sum_qx.y = dot(q0, xv0) + dot(q1, xv1) + dot(q2, xv2) + dot(q3, xv3);
    \\            }
    \\            {
    \\                float4 q0 = float4(float(w2 & 3u), float((w2 >> 2u) & 3u), float((w2 >> 4u) & 3u), float((w2 >> 6u) & 3u));
    \\                float4 q1 = float4(float((w2 >> 8u) & 3u), float((w2 >> 10u) & 3u), float((w2 >> 12u) & 3u), float((w2 >> 14u) & 3u));
    \\                float4 q2 = float4(float((w2 >> 16u) & 3u), float((w2 >> 18u) & 3u), float((w2 >> 20u) & 3u), float((w2 >> 22u) & 3u));
    \\                float4 q3 = float4(float((w2 >> 24u) & 3u), float((w2 >> 26u) & 3u), float((w2 >> 28u) & 3u), float((w2 >> 30u) & 3u));
    \\                sum_qx.z = dot(q0, xv0) + dot(q1, xv1) + dot(q2, xv2) + dot(q3, xv3);
    \\            }
    \\            {
    \\                float4 q0 = float4(float(w3 & 3u), float((w3 >> 2u) & 3u), float((w3 >> 4u) & 3u), float((w3 >> 6u) & 3u));
    \\                float4 q1 = float4(float((w3 >> 8u) & 3u), float((w3 >> 10u) & 3u), float((w3 >> 12u) & 3u), float((w3 >> 14u) & 3u));
    \\                float4 q2 = float4(float((w3 >> 16u) & 3u), float((w3 >> 18u) & 3u), float((w3 >> 20u) & 3u), float((w3 >> 22u) & 3u));
    \\                float4 q3 = float4(float((w3 >> 24u) & 3u), float((w3 >> 26u) & 3u), float((w3 >> 28u) & 3u), float((w3 >> 30u) & 3u));
    \\                sum_qx.w = dot(q0, xv0) + dot(q1, xv1) + dot(q2, xv2) + dot(q3, xv3);
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 16u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float xv = x[col];
    \\                    sum_x += xv;
    \\                    uint sh = k * 2u;
    \\                    sum_qx.x = fma(float((w0 >> sh) & 3u), xv, sum_qx.x);
    \\                    sum_qx.y = fma(float((w1 >> sh) & 3u), xv, sum_qx.y);
    \\                    sum_qx.z = fma(float((w2 >> sh) & 3u), xv, sum_qx.z);
    \\                    sum_qx.w = fma(float((w3 >> sh) & 3u), xv, sum_qx.w);
    \\                }
    \\            }
    \\        }
    \\        acc = fma(scale, sum_qx, fma(bias, float4(sum_x), acc));
    \\    }
    \\
    \\    float t0 = simd_sum(acc.x);
    \\    float t1 = simd_sum(acc.y);
    \\    float t2 = simd_sum(acc.z);
    \\    float t3 = simd_sum(acc.w);
    \\    if (lane == 0u) {
    \\        out[r0] = t0;
    \\        if (r0 + 1u < params.rows) out[r0 + 1u] = t1;
    \\        if (r0 + 2u < params.rows) out[r0 + 2u] = t2;
    \\        if (r0 + 3u < params.rows) out[r0 + 3u] = t3;
    \\    }
    \\}
    \\
    \\kernel void mlx_affine3_matvec(
    \\    device const uchar*  weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint triples_per_row = (cols + 7u) >> 3u;
    \\    uint bytes_per_row = triples_per_row * 3u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uchar*  row_w = weights + row * bytes_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc = 0.0f;
    \\    for (uint t_idx = lane; t_idx < triples_per_row; t_idx += 32u) {
    \\        device const uchar* bp = row_w + t_idx * 3u;
    \\        uint v = uint(bp[0]) | (uint(bp[1]) << 8u) | (uint(bp[2]) << 16u);
    \\        uint col_base = t_idx << 3u;
    \\        uint g = t_idx >> 3u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx = 0.0f;
    \\        float sum_x  = 0.0f;
    \\        if (col_base + 8u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                float xv = x[col_base + k];
    \\                float q  = float((v >> (k * 3u)) & 0x7u);
    \\                sum_qx = fma(q, xv, sum_qx);
    \\                sum_x += xv;
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float xv = x[col];
    \\                    float q  = float((v >> (k * 3u)) & 0x7u);
    \\                    sum_qx = fma(q, xv, sum_qx);
    \\                    sum_x += xv;
    \\                }
    \\            }
    \\        }
    \\        acc = fma(scale, sum_qx, fma(bias, sum_x, acc));
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        out[row] = total;
    \\    }
    \\}
    \\
    \\kernel void mlx_affine4_matvec(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint words_per_row = (cols + 7u) >> 3u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc = 0.0f;
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 3u;
    \\        uint g = w_idx >> 3u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx = 0.0f;
    \\        float sum_x  = 0.0f;
    \\        if (col_base + 8u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                float xv = x[col_base + k];
    \\                float q  = float((w >> (k * 4u)) & 0xFu);
    \\                sum_qx = fma(q, xv, sum_qx);
    \\                sum_x += xv;
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float xv = x[col];
    \\                    float q  = float((w >> (k * 4u)) & 0xFu);
    \\                    sum_qx = fma(q, xv, sum_qx);
    \\                    sum_x += xv;
    \\                }
    \\            }
    \\        }
    \\        acc = fma(scale, sum_qx, fma(bias, sum_x, acc));
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        out[row] = total;
    \\    }
    \\}
    \\
    \\kernel void mlx_affine8_matvec(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint words_per_row = (cols + 3u) >> 2u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc = 0.0f;
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 2u;
    \\        uint g = w_idx >> 4u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx = 0.0f;
    \\        float sum_x  = 0.0f;
    \\        if (col_base + 4u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 4u; ++k) {
    \\                float xv = x[col_base + k];
    \\                float q  = float((w >> (k * 8u)) & 0xFFu);
    \\                sum_qx = fma(q, xv, sum_qx);
    \\                sum_x += xv;
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 4u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float xv = x[col];
    \\                    float q  = float((w >> (k * 8u)) & 0xFFu);
    \\                    sum_qx = fma(q, xv, sum_qx);
    \\                    sum_x += xv;
    \\                }
    \\            }
    \\        }
    \\        acc = fma(scale, sum_qx, fma(bias, sum_x, acc));
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        out[row] = total;
    \\    }
    \\}
    \\
    \\struct RmsNormParams {
    \\    uint n;
    \\    float eps;
    \\};
    \\
    \\kernel void rms_norm_f32(
    \\    device const float* x   [[buffer(0)]],
    \\    device const float* w   [[buffer(1)]],
    \\    device float*       out [[buffer(2)]],
    \\    constant RmsNormParams& params [[buffer(3)]],
    \\    uint tid   [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint n = params.n;
    \\    float sq = 0.0f;
    \\    for (uint i = tid; i < n; i += 256u) {
    \\        float v = x[i];
    \\        sq = fma(v, v, sq);
    \\    }
    \\    float sg_sum = simd_sum(sq);
    \\    threadgroup float sg_sums[8];
    \\    if (lane == 0u) {
    \\        sg_sums[sg_id] = sg_sum;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    threadgroup float shared_inv_rms;
    \\    if (tid == 0u) {
    \\        float total = 0.0f;
    \\        for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
    \\        shared_inv_rms = rsqrt(total / float(n) + params.eps);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    float inv_rms = shared_inv_rms;
    \\    for (uint i = tid; i < n; i += 256u) {
    \\        out[i] = x[i] * inv_rms * w[i];
    \\    }
    \\}
    \\
    \\struct QkNormRopeKvParams {
    \\    uint n_heads;
    \\    uint n_kv_heads;
    \\    uint head_dim;
    \\    uint layer_idx;
    \\    uint max_seq;
    \\    uint pos;
    \\    float eps;
    \\};
    \\
    \\kernel void qk_norm_rope_kv_write(
    \\    device float*       q         [[buffer(0)]],
    \\    device float*       k         [[buffer(1)]],
    \\    device const float* v         [[buffer(2)]],
    \\    device const float* q_norm    [[buffer(3)]],
    \\    device const float* k_norm    [[buffer(4)]],
    \\    device const float* cos_table [[buffer(5)]],
    \\    device const float* sin_table [[buffer(6)]],
    \\    device half*        kv_k      [[buffer(7)]],
    \\    device half*        kv_v      [[buffer(8)]],
    \\    constant QkNormRopeKvParams& params [[buffer(9)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint tid   [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint head_dim = params.head_dim;
    \\    if (tid >= head_dim) return;
    \\
    \\    bool is_q = (tgid < params.n_heads);
    \\    uint h = is_q ? tgid : (tgid - params.n_heads);
    \\    device float* vec = is_q ? (q + h * head_dim) : (k + h * head_dim);
    \\    device const float* nw = is_q ? q_norm : k_norm;
    \\
    \\    float val = vec[tid];
    \\    float sg_sum = simd_sum(val * val);
    \\    threadgroup float sg_sums[8];
    \\    if (lane == 0u) {
    \\        sg_sums[sg_id] = sg_sum;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    threadgroup float shared_inv_rms;
    \\    if (tid == 0u) {
    \\        uint n_sg = (head_dim + 31u) >> 5u;
    \\        float total = 0.0f;
    \\        for (uint s = 0u; s < n_sg; ++s) total += sg_sums[s];
    \\        shared_inv_rms = rsqrt(total / float(head_dim) + params.eps);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    threadgroup float normed[256];
    \\    normed[tid] = val * shared_inv_rms * nw[tid];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    uint half_dim = head_dim >> 1u;
    \\    device const float* cos_row = cos_table + params.pos * half_dim;
    \\    device const float* sin_row = sin_table + params.pos * half_dim;
    \\
    \\    float out_val;
    \\    if (tid < half_dim) {
    \\        float x0 = normed[tid];
    \\        float x1 = normed[tid + half_dim];
    \\        float c = cos_row[tid];
    \\        float s = sin_row[tid];
    \\        out_val = x0 * c - x1 * s;
    \\    } else {
    \\        uint d0 = tid - half_dim;
    \\        float x0 = normed[d0];
    \\        float x1 = normed[tid];
    \\        float c = cos_row[d0];
    \\        float s = sin_row[d0];
    \\        out_val = x0 * s + x1 * c;
    \\    }
    \\
    \\    vec[tid] = out_val;
    \\    if (!is_q) {
    \\        uint kv_off = ((params.layer_idx * params.n_kv_heads + h) * params.max_seq + params.pos) * head_dim + tid;
    \\        kv_k[kv_off] = half(out_val);
    \\        kv_v[kv_off] = half(v[h * head_dim + tid]);
    \\    }
    \\}
    \\
    \\struct GqaAttnParams {
    \\    uint n_heads;
    \\    uint n_kv_heads;
    \\    uint head_dim;
    \\    uint layer_idx;
    \\    uint max_seq;
    \\    uint seq_len;
    \\    float attn_scale;
    \\};
    \\
    \\kernel void gqa_attention_f16kv(
    \\    device const float* q        [[buffer(0)]],
    \\    device const half*  kv_k     [[buffer(1)]],
    \\    device const half*  kv_v     [[buffer(2)]],
    \\    device float*       attn_out [[buffer(3)]],
    \\    constant GqaAttnParams& params [[buffer(4)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint tid   [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint head_dim = params.head_dim;
    \\    if (tid >= head_dim) return;
    \\
    \\    uint h = tgid;
    \\    uint gqa_ratio = params.n_heads / params.n_kv_heads;
    \\    uint kvh = h / gqa_ratio;
    \\    uint n_sg = (head_dim + 31u) >> 5u;
    \\
    \\    float q_val = q[h * head_dim + tid];
    \\    uint kv_base = (params.layer_idx * params.n_kv_heads + kvh) * params.max_seq * head_dim;
    \\
    \\    threadgroup float sg_sums[8];
    \\    threadgroup float shared_score;
    \\
    \\    float m = -INFINITY;
    \\    float l = 0.0f;
    \\    float acc = 0.0f;
    \\
    \\    for (uint t = 0u; t < params.seq_len; ++t) {
    \\        uint off = kv_base + t * head_dim + tid;
    \\        float prod = q_val * float(kv_k[off]);
    \\        float sg_sum = simd_sum(prod);
    \\        if (lane == 0u) {
    \\            sg_sums[sg_id] = sg_sum;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        if (tid == 0u) {
    \\            float dot = 0.0f;
    \\            for (uint s = 0u; s < n_sg; ++s) dot += sg_sums[s];
    \\            shared_score = dot * params.attn_scale;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        float score = shared_score;
    \\        float m_new = max(m, score);
    \\        float alpha = exp(m - m_new);
    \\        float beta = exp(score - m_new);
    \\        l = l * alpha + beta;
    \\        acc = fma(acc, alpha, beta * float(kv_v[off]));
    \\        m = m_new;
    \\    }
    \\
    \\    attn_out[h * head_dim + tid] = acc / l;
    \\}
    \\
    \\kernel void gqa_attention_f16kv_d128(
    \\    device const float* q        [[buffer(0)]],
    \\    device const half*  kv_k     [[buffer(1)]],
    \\    device const half*  kv_v     [[buffer(2)]],
    \\    device float*       attn_out [[buffer(3)]],
    \\    constant GqaAttnParams& params [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint h = tgid;
    \\    if (h >= params.n_heads) return;
    \\    uint gqa_ratio = params.n_heads / params.n_kv_heads;
    \\    uint kvh = h / gqa_ratio;
    \\
    \\    device const float4* q4_ptr = (device const float4*)(q + (size_t)h * 128u);
    \\    device float4* out4_ptr = (device float4*)(attn_out + (size_t)h * 128u);
    \\
    \\    uint seq_len = params.seq_len;
    \\    if (seq_len == 0u) {
    \\        out4_ptr[lane] = float4(0.0f);
    \\        return;
    \\    }
    \\
    \\    float4 q4 = q4_ptr[lane];
    \\    float scale_log2e = params.attn_scale * 1.4426950408889634f;
    \\    size_t kv_base = ((size_t)params.layer_idx * params.n_kv_heads + kvh) * params.max_seq * 128u;
    \\    device const half4* k_ptr = (device const half4*)(kv_k + kv_base) + lane;
    \\    device const half4* v_ptr = (device const half4*)(kv_v + kv_base) + lane;
    \\
    \\    half4 k0 = *k_ptr;
    \\    half4 v0 = *v_ptr;
    \\    k_ptr += 32u;
    \\    v_ptr += 32u;
    \\    float m = simd_sum(dot(q4, float4(k0))) * scale_log2e;
    \\    float l = 1.0f;
    \\    float4 acc4 = float4(v0);
    \\
    \\    uint t = 1u;
    \\    for (; t + 1u < seq_len; t += 2u) {
    \\        half4 k4_0 = *k_ptr;
    \\        half4 v4_0 = *v_ptr;
    \\        half4 k4_1 = *(k_ptr + 32u);
    \\        half4 v4_1 = *(v_ptr + 32u);
    \\        k_ptr += 64u;
    \\        v_ptr += 64u;
    \\
    \\        float s0 = simd_sum(dot(q4, float4(k4_0))) * scale_log2e;
    \\        float s1 = simd_sum(dot(q4, float4(k4_1))) * scale_log2e;
    \\
    \\        float m_new = max(m, max(s0, s1));
    \\        float alpha = exp2(m - m_new);
    \\        float b0 = exp2(s0 - m_new);
    \\        float b1 = exp2(s1 - m_new);
    \\        l = fma(l, alpha, b0 + b1);
    \\        acc4 = fma(acc4, float4(alpha), fma(float4(b0), float4(v4_0), float4(b1) * float4(v4_1)));
    \\        m = m_new;
    \\    }
    \\    if (t < seq_len) {
    \\        half4 k4 = *k_ptr;
    \\        half4 v4 = *v_ptr;
    \\        float score = simd_sum(dot(q4, float4(k4))) * scale_log2e;
    \\        float m_new = max(m, score);
    \\        float alpha = exp2(m - m_new);
    \\        float beta = exp2(score - m_new);
    \\        l = fma(l, alpha, beta);
    \\        acc4 = fma(acc4, float4(alpha), float4(beta) * float4(v4));
    \\    }
    \\
    \\    out4_ptr[lane] = acc4 * (1.0f / l);
    \\}
    \\
    \\struct ElemParams {
    \\    uint n;
    \\};
    \\
    \\kernel void add_residual_f32(
    \\    device float*       hidden [[buffer(0)]],
    \\    device const float* proj   [[buffer(1)]],
    \\    constant ElemParams& params [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid < params.n) {
    \\        hidden[gid] += proj[gid];
    \\    }
    \\}
    \\
    \\kernel void copy_f32(
    \\    device float*       dst    [[buffer(0)]],
    \\    device const float* src    [[buffer(1)]],
    \\    constant ElemParams& params [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid < params.n) {
    \\        dst[gid] = src[gid];
    \\    }
    \\}
    \\
    \\kernel void swiglu_f32(
    \\    device float*       gate [[buffer(0)]],
    \\    device const float* up   [[buffer(1)]],
    \\    constant ElemParams& params [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid < params.n) {
    \\        float g = gate[gid];
    \\        gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
    \\    }
    \\}
    \\
    \\kernel void bf16_matvec(
    \\    device const ushort* weights [[buffer(0)]],
    \\    device const float*  x       [[buffer(1)]],
    \\    device float*        out     [[buffer(2)]],
    \\    constant MatVecParams& params [[buffer(3)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    device const ushort* row_w = weights + row * cols;
    \\    float acc = 0.0f;
    \\    for (uint c = lane; c < cols; c += 32u) {
    \\        float w = as_type<float>(uint(row_w[c]) << 16u);
    \\        acc = fma(w, x[c], acc);
    \\    }
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        out[row] = total;
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// Batched Decode Kernels (B = 1..4)
    \\// ============================================================================
    \\
    \\struct MatVecBatchParams {
    \\    uint rows;
    \\    uint cols;
    \\    uint group_size;
    \\    uint batch_size;
    \\};
    \\
    \\kernel void mlx_affine1_matvec_batch(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecBatchParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint B = params.batch_size;
    \\    uint words_per_row = (cols + 31u) >> 5u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc[8] = {0};
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 5u;
    \\        uint g = w_idx >> 1u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx[8] = {0};
    \\        float sum_x[8]  = {0};
    \\        for (uint k = 0u; k < 32u; ++k) {
    \\            uint col = col_base + k;
    \\            if (col < cols) {
    \\                float q = float((w >> k) & 1u);
    \\                for (uint b = 0u; b < B; ++b) {
    \\                    float xv = x[b * cols + col];
    \\                    sum_qx[b] = fma(q, xv, sum_qx[b]);
    \\                    sum_x[b] += xv;
    \\                }
    \\            }
    \\        }
    \\        for (uint b = 0u; b < B; ++b) {
    \\            acc[b] = fma(scale, sum_qx[b], fma(bias, sum_x[b], acc[b]));
    \\        }
    \\    }
    \\
    \\    for (uint b = 0u; b < B; ++b) {
    \\        float total = simd_sum(acc[b]);
    \\        if (lane == 0u) {
    \\            out[b * params.rows + row] = total;
    \\        }
    \\    }
    \\}
    \\
    \\kernel void mlx_affine2_matvec_batch4(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecBatchParams& params [[buffer(5)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint tg_r0 = tgid * 16u;
    \\    uint B = params.batch_size;
    \\    if (tg_r0 >= params.rows || B == 0u) return;
    \\
    \\    uint cols = params.cols;
    \\    uint words_per_row = (cols + 15u) >> 4u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    uint r0 = tg_r0 + sg_id * 4u;
    \\    uint row0 = min(r0,      params.rows - 1u);
    \\    uint row1 = min(r0 + 1u, params.rows - 1u);
    \\    uint row2 = min(r0 + 2u, params.rows - 1u);
    \\    uint row3 = min(r0 + 3u, params.rows - 1u);
    \\
    \\    uint w_step1 = (row1 - row0) * words_per_row;
    \\    uint w_step2 = (row2 - row0) * words_per_row;
    \\    uint w_step3 = (row3 - row0) * words_per_row;
    \\    device const uint* rw0 = weights + (size_t)row0 * words_per_row;
    \\
    \\    uint sb_off0 = row0 * groups_per_row;
    \\    uint sb_step1 = (row1 - row0) * groups_per_row;
    \\    uint sb_step2 = (row2 - row0) * groups_per_row;
    \\    uint sb_step3 = (row3 - row0) * groups_per_row;
    \\
    \\    device const float* x_my = x + (size_t)min(sg_id, B - 1u) * cols;
    \\    bool aligned4 = ((cols & 3u) == 0u);
    \\
    \\    // TG SRAM: 4 * 4 * 32 * 8 + 8 * 4 * 4 = 4096 + 128 = 4224 B (~4.125 KB <= 4.5 KB)
    \\    threadgroup half4 x_sh[4][4][32];
    \\    threadgroup float sx_sh[8][4];
    \\
    \\    float4 acc0 = float4(0.0f);
    \\    float4 acc1 = float4(0.0f);
    \\    float4 acc2 = float4(0.0f);
    \\    float4 acc3 = float4(0.0f);
    \\
    \\    uint g_local = lane >> 2u;
    \\
    \\    for (uint tile_col = 0u; tile_col < cols; tile_col += 512u) {
    \\        float4 v0, v1, v2, v3;
    \\        if (aligned4 && tile_col + 512u <= cols) {
    \\            device const float4* xp = (device const float4*)(x_my + tile_col);
    \\            v0 = xp[lane * 4u];
    \\            v1 = xp[lane * 4u + 1u];
    \\            v2 = xp[lane * 4u + 2u];
    \\            v3 = xp[lane * 4u + 3u];
    \\        } else {
    \\            uint c0 = tile_col + (lane << 4u);
    \\            v0 = float4(
    \\                (c0       < cols) ? x_my[c0]       : 0.0f,
    \\                (c0 + 1u  < cols) ? x_my[c0 + 1u]  : 0.0f,
    \\                (c0 + 2u  < cols) ? x_my[c0 + 2u]  : 0.0f,
    \\                (c0 + 3u  < cols) ? x_my[c0 + 3u]  : 0.0f
    \\            );
    \\            v1 = float4(
    \\                (c0 + 4u  < cols) ? x_my[c0 + 4u]  : 0.0f,
    \\                (c0 + 5u  < cols) ? x_my[c0 + 5u]  : 0.0f,
    \\                (c0 + 6u  < cols) ? x_my[c0 + 6u]  : 0.0f,
    \\                (c0 + 7u  < cols) ? x_my[c0 + 7u]  : 0.0f
    \\            );
    \\            v2 = float4(
    \\                (c0 + 8u  < cols) ? x_my[c0 + 8u]  : 0.0f,
    \\                (c0 + 9u  < cols) ? x_my[c0 + 9u]  : 0.0f,
    \\                (c0 + 10u < cols) ? x_my[c0 + 10u] : 0.0f,
    \\                (c0 + 11u < cols) ? x_my[c0 + 11u] : 0.0f
    \\            );
    \\            v3 = float4(
    \\                (c0 + 12u < cols) ? x_my[c0 + 12u] : 0.0f,
    \\                (c0 + 13u < cols) ? x_my[c0 + 13u] : 0.0f,
    \\                (c0 + 14u < cols) ? x_my[c0 + 14u] : 0.0f,
    \\                (c0 + 15u < cols) ? x_my[c0 + 15u] : 0.0f
    \\            );
    \\        }
    \\        x_sh[0][sg_id][lane] = half4(v0);
    \\        x_sh[1][sg_id][lane] = half4(v1);
    \\        x_sh[2][sg_id][lane] = half4(v2);
    \\        x_sh[3][sg_id][lane] = half4(v3);
    \\
    \\        float4 s4 = (v0 + v1) + (v2 + v3);
    \\        float gs = (s4.x + s4.y) + (s4.z + s4.w);
    \\        gs += simd_shuffle_xor(gs, 2u);
    \\        gs += simd_shuffle_xor(gs, 1u);
    \\        if ((lane & 3u) == 0u) sx_sh[g_local][sg_id] = gs;
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        uint col_base = tile_col + (lane << 4u);
    \\        if (col_base < cols) {
    \\            uint w_idx = (tile_col >> 4u) + lane;
    \\            uint g = (tile_col >> 6u) + g_local;
    \\            uint sb0 = sb_off0 + g;
    \\
    \\            uint w0 = rw0[w_idx];
    \\            uint w1 = rw0[w_idx + w_step1];
    \\            uint w2 = rw0[w_idx + w_step2];
    \\            uint w3 = rw0[w_idx + w_step3];
    \\
    \\            float s0 = as_type<float>(uint(scales[sb0]) << 16u);
    \\            float s1 = as_type<float>(uint(scales[sb0 + sb_step1]) << 16u);
    \\            float s2 = as_type<float>(uint(scales[sb0 + sb_step2]) << 16u);
    \\            float s3 = as_type<float>(uint(scales[sb0 + sb_step3]) << 16u);
    \\
    \\            // Low 8 weights (bits 0..15)
    \\            {
    \\                half4 xv0_0 = x_sh[0][0][lane]; half4 xv0_1 = x_sh[1][0][lane];
    \\                half4 xv1_0 = x_sh[0][1][lane]; half4 xv1_1 = x_sh[1][1][lane];
    \\                half4 xv2_0 = x_sh[0][2][lane]; half4 xv2_1 = x_sh[1][2][lane];
    \\                half4 xv3_0 = x_sh[0][3][lane]; half4 xv3_1 = x_sh[1][3][lane];
    \\                {
    \\                    ushort hw = ushort(w0);
    \\                    float4 ql = float4(half4(hw & 3u, (hw >> 2u) & 3u, (hw >> 4u) & 3u, (hw >> 6u) & 3u));
    \\                    float4 qh = float4(half4((hw >> 8u) & 3u, (hw >> 10u) & 3u, (hw >> 12u) & 3u, hw >> 14u));
    \\                    acc0 = fma(float4(s0), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc0);
    \\                }
    \\                {
    \\                    ushort hw = ushort(w1);
    \\                    float4 ql = float4(half4(hw & 3u, (hw >> 2u) & 3u, (hw >> 4u) & 3u, (hw >> 6u) & 3u));
    \\                    float4 qh = float4(half4((hw >> 8u) & 3u, (hw >> 10u) & 3u, (hw >> 12u) & 3u, hw >> 14u));
    \\                    acc1 = fma(float4(s1), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc1);
    \\                }
    \\                {
    \\                    ushort hw = ushort(w2);
    \\                    float4 ql = float4(half4(hw & 3u, (hw >> 2u) & 3u, (hw >> 4u) & 3u, (hw >> 6u) & 3u));
    \\                    float4 qh = float4(half4((hw >> 8u) & 3u, (hw >> 10u) & 3u, (hw >> 12u) & 3u, hw >> 14u));
    \\                    acc2 = fma(float4(s2), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc2);
    \\                }
    \\                {
    \\                    ushort hw = ushort(w3);
    \\                    float4 ql = float4(half4(hw & 3u, (hw >> 2u) & 3u, (hw >> 4u) & 3u, (hw >> 6u) & 3u));
    \\                    float4 qh = float4(half4((hw >> 8u) & 3u, (hw >> 10u) & 3u, (hw >> 12u) & 3u, hw >> 14u));
    \\                    acc3 = fma(float4(s3), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc3);
    \\                }
    \\            }
    \\            // High 8 weights (bits 16..31)
    \\            {
    \\                half4 xv0_0 = x_sh[2][0][lane]; half4 xv0_1 = x_sh[3][0][lane];
    \\                half4 xv1_0 = x_sh[2][1][lane]; half4 xv1_1 = x_sh[3][1][lane];
    \\                half4 xv2_0 = x_sh[2][2][lane]; half4 xv2_1 = x_sh[3][2][lane];
    \\                half4 xv3_0 = x_sh[2][3][lane]; half4 xv3_1 = x_sh[3][3][lane];
    \\                {
    \\                    ushort hw = ushort(w0 >> 16u);
    \\                    float4 ql = float4(half4(hw & 3u, (hw >> 2u) & 3u, (hw >> 4u) & 3u, (hw >> 6u) & 3u));
    \\                    float4 qh = float4(half4((hw >> 8u) & 3u, (hw >> 10u) & 3u, (hw >> 12u) & 3u, hw >> 14u));
    \\                    acc0 = fma(float4(s0), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc0);
    \\                }
    \\                {
    \\                    ushort hw = ushort(w1 >> 16u);
    \\                    float4 ql = float4(half4(hw & 3u, (hw >> 2u) & 3u, (hw >> 4u) & 3u, (hw >> 6u) & 3u));
    \\                    float4 qh = float4(half4((hw >> 8u) & 3u, (hw >> 10u) & 3u, (hw >> 12u) & 3u, hw >> 14u));
    \\                    acc1 = fma(float4(s1), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc1);
    \\                }
    \\                {
    \\                    ushort hw = ushort(w2 >> 16u);
    \\                    float4 ql = float4(half4(hw & 3u, (hw >> 2u) & 3u, (hw >> 4u) & 3u, (hw >> 6u) & 3u));
    \\                    float4 qh = float4(half4((hw >> 8u) & 3u, (hw >> 10u) & 3u, (hw >> 12u) & 3u, hw >> 14u));
    \\                    acc2 = fma(float4(s2), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc2);
    \\                }
    \\                {
    \\                    ushort hw = ushort(w3 >> 16u);
    \\                    float4 ql = float4(half4(hw & 3u, (hw >> 2u) & 3u, (hw >> 4u) & 3u, (hw >> 6u) & 3u));
    \\                    float4 qh = float4(half4((hw >> 8u) & 3u, (hw >> 10u) & 3u, (hw >> 12u) & 3u, hw >> 14u));
    \\                    acc3 = fma(float4(s3), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc3);
    \\                }
    \\            }
    \\
    \\            if ((lane & 3u) == 0u) {
    \\                float4 sx = float4(sx_sh[g_local][0], sx_sh[g_local][1], sx_sh[g_local][2], sx_sh[g_local][3]);
    \\                acc0 = fma(float4(as_type<float>(uint(biases[sb0]) << 16u)), sx, acc0);
    \\                acc1 = fma(float4(as_type<float>(uint(biases[sb0 + sb_step1]) << 16u)), sx, acc1);
    \\                acc2 = fma(float4(as_type<float>(uint(biases[sb0 + sb_step2]) << 16u)), sx, acc2);
    \\                acc3 = fma(float4(as_type<float>(uint(biases[sb0 + sb_step3]) << 16u)), sx, acc3);
    \\            }
    \\        }
    \\
    \\        if (tile_col + 512u < cols) {
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\    }
    \\
    \\    float4 t0 = float4(simd_sum(acc0.x), simd_sum(acc0.y), simd_sum(acc0.z), simd_sum(acc0.w));
    \\    float4 t1 = float4(simd_sum(acc1.x), simd_sum(acc1.y), simd_sum(acc1.z), simd_sum(acc1.w));
    \\    float4 t2 = float4(simd_sum(acc2.x), simd_sum(acc2.y), simd_sum(acc2.z), simd_sum(acc2.w));
    \\    float4 t3 = float4(simd_sum(acc3.x), simd_sum(acc3.y), simd_sum(acc3.z), simd_sum(acc3.w));
    \\    if (lane == 0u) {
    \\        for (uint b = 0u; b < B; ++b) {
    \\            size_t base = (size_t)b * params.rows;
    \\            if (r0      < params.rows) out[base + r0]      = t0[b];
    \\            if (r0 + 1u < params.rows) out[base + r0 + 1u] = t1[b];
    \\            if (r0 + 2u < params.rows) out[base + r0 + 2u] = t2[b];
    \\            if (r0 + 3u < params.rows) out[base + r0 + 3u] = t3[b];
    \\        }
    \\    }
    \\}
    \\
    \\kernel void mlx_affine2_matvec_batch8(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecBatchParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint B = params.batch_size;
    \\    if (B == 0u) return;
    \\    uint words_per_row = (cols + 15u) >> 4u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    uint b1 = min(1u, B - 1u);
    \\    uint b2 = min(2u, B - 1u);
    \\    uint b3 = min(3u, B - 1u);
    \\    uint b4 = min(4u, B - 1u);
    \\    uint b5 = min(5u, B - 1u);
    \\    uint b6 = min(6u, B - 1u);
    \\    uint b7 = min(7u, B - 1u);
    \\    device const float* x0 = x;
    \\    device const float* x1 = x + b1 * cols;
    \\    device const float* x2 = x + b2 * cols;
    \\    device const float* x3 = x + b3 * cols;
    \\    device const float* x4 = x + b4 * cols;
    \\    device const float* x5 = x + b5 * cols;
    \\    device const float* x6 = x + b6 * cols;
    \\    device const float* x7 = x + b7 * cols;
    \\
    \\    float4 acc_lo = float4(0.0f);
    \\    float4 acc_hi = float4(0.0f);
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 4u;
    \\        uint g = w_idx >> 2u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float4 sum_qx_lo = float4(0.0f);
    \\        float4 sum_x_lo  = float4(0.0f);
    \\        float4 sum_qx_hi = float4(0.0f);
    \\        float4 sum_x_hi  = float4(0.0f);
    \\        if (col_base + 16u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 16u; ++k) {
    \\                uint col = col_base + k;
    \\                float q = float((w >> (k * 2u)) & 0x3u);
    \\                float4 xv_lo = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                float4 xv_hi = float4(x4[col], x5[col], x6[col], x7[col]);
    \\                sum_qx_lo = fma(float4(q), xv_lo, sum_qx_lo);
    \\                sum_x_lo += xv_lo;
    \\                sum_qx_hi = fma(float4(q), xv_hi, sum_qx_hi);
    \\                sum_x_hi += xv_hi;
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 16u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float q = float((w >> (k * 2u)) & 0x3u);
    \\                    float4 xv_lo = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                    float4 xv_hi = float4(x4[col], x5[col], x6[col], x7[col]);
    \\                    sum_qx_lo = fma(float4(q), xv_lo, sum_qx_lo);
    \\                    sum_x_lo += xv_lo;
    \\                    sum_qx_hi = fma(float4(q), xv_hi, sum_qx_hi);
    \\                    sum_x_hi += xv_hi;
    \\                }
    \\            }
    \\        }
    \\        acc_lo = fma(float4(scale), sum_qx_lo, fma(float4(bias), sum_x_lo, acc_lo));
    \\        acc_hi = fma(float4(scale), sum_qx_hi, fma(float4(bias), sum_x_hi, acc_hi));
    \\    }
    \\
    \\    float t0 = simd_sum(acc_lo.x);
    \\    float t1 = simd_sum(acc_lo.y);
    \\    float t2 = simd_sum(acc_lo.z);
    \\    float t3 = simd_sum(acc_lo.w);
    \\    float t4 = simd_sum(acc_hi.x);
    \\    float t5 = simd_sum(acc_hi.y);
    \\    float t6 = simd_sum(acc_hi.z);
    \\    float t7 = simd_sum(acc_hi.w);
    \\    if (lane == 0u) {
    \\        out[row] = t0;
    \\        if (B > 1u) out[params.rows + row] = t1;
    \\        if (B > 2u) out[2u * params.rows + row] = t2;
    \\        if (B > 3u) out[3u * params.rows + row] = t3;
    \\        if (B > 4u) out[4u * params.rows + row] = t4;
    \\        if (B > 5u) out[5u * params.rows + row] = t5;
    \\        if (B > 6u) out[6u * params.rows + row] = t6;
    \\        if (B > 7u) out[7u * params.rows + row] = t7;
    \\    }
    \\}
    \\
    \\kernel void mlx_affine3_matvec_batch(
    \\    device const uchar*  weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecBatchParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint B = params.batch_size;
    \\    uint triples_per_row = (cols + 7u) >> 3u;
    \\    uint bytes_per_row = triples_per_row * 3u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uchar*  row_w = weights + row * bytes_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc[8] = {0};
    \\    for (uint t_idx = lane; t_idx < triples_per_row; t_idx += 32u) {
    \\        device const uchar* bp = row_w + t_idx * 3u;
    \\        uint v = uint(bp[0]) | (uint(bp[1]) << 8u) | (uint(bp[2]) << 16u);
    \\        uint col_base = t_idx << 3u;
    \\        uint g = t_idx >> 3u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx[8] = {0};
    \\        float sum_x[8]  = {0};
    \\        if (col_base + 8u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                float q = float((v >> (k * 3u)) & 0x7u);
    \\                for (uint b = 0u; b < B; ++b) {
    \\                    float xv = x[b * cols + col_base + k];
    \\                    sum_qx[b] = fma(q, xv, sum_qx[b]);
    \\                    sum_x[b] += xv;
    \\                }
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float q = float((v >> (k * 3u)) & 0x7u);
    \\                    for (uint b = 0u; b < B; ++b) {
    \\                        float xv = x[b * cols + col];
    \\                        sum_qx[b] = fma(q, xv, sum_qx[b]);
    \\                        sum_x[b] += xv;
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        for (uint b = 0u; b < B; ++b) {
    \\            acc[b] = fma(scale, sum_qx[b], fma(bias, sum_x[b], acc[b]));
    \\        }
    \\    }
    \\
    \\    for (uint b = 0u; b < B; ++b) {
    \\        float total = simd_sum(acc[b]);
    \\        if (lane == 0u) {
    \\            out[b * params.rows + row] = total;
    \\        }
    \\    }
    \\}
    \\
    \\kernel void mlx_affine4_matvec_batch4(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecBatchParams& params [[buffer(5)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint tg_r0 = tgid * 16u;
    \\    uint B = params.batch_size;
    \\    if (tg_r0 >= params.rows || B == 0u) return;
    \\
    \\    uint cols = params.cols;
    \\    uint words_per_row = (cols + 7u) >> 3u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    uint r0 = tg_r0 + sg_id * 4u;
    \\    uint row0 = min(r0,      params.rows - 1u);
    \\    uint row1 = min(r0 + 1u, params.rows - 1u);
    \\    uint row2 = min(r0 + 2u, params.rows - 1u);
    \\    uint row3 = min(r0 + 3u, params.rows - 1u);
    \\
    \\    uint w_step1 = (row1 - row0) * words_per_row;
    \\    uint w_step2 = (row2 - row0) * words_per_row;
    \\    uint w_step3 = (row3 - row0) * words_per_row;
    \\    device const uint* rw0 = weights + (size_t)row0 * words_per_row;
    \\
    \\    uint sb_off0 = row0 * groups_per_row;
    \\    uint sb_step1 = (row1 - row0) * groups_per_row;
    \\    uint sb_step2 = (row2 - row0) * groups_per_row;
    \\    uint sb_step3 = (row3 - row0) * groups_per_row;
    \\
    \\    device const float* x_my = x + (size_t)min(sg_id, B - 1u) * cols;
    \\    bool aligned4 = ((cols & 3u) == 0u);
    \\
    \\    // TG SRAM: 4 * 4 * 32 * 8 + 8 * 4 * 4 = 4096 + 128 = 4224 B (~4.125 KB <= 4.5 KB)
    \\    threadgroup half4 x_sh[4][4][32];
    \\    threadgroup float sx_sh[8][4];
    \\
    \\    float4 acc0 = float4(0.0f);
    \\    float4 acc1 = float4(0.0f);
    \\    float4 acc2 = float4(0.0f);
    \\    float4 acc3 = float4(0.0f);
    \\
    \\    uint g_local = lane >> 2u;
    \\
    \\    for (uint tile_col = 0u; tile_col < cols; tile_col += 512u) {
    \\        float4 v0, v1, v2, v3;
    \\        if (aligned4 && tile_col + 512u <= cols) {
    \\            device const float4* xp = (device const float4*)(x_my + tile_col);
    \\            v0 = xp[lane * 4u];
    \\            v1 = xp[lane * 4u + 1u];
    \\            v2 = xp[lane * 4u + 2u];
    \\            v3 = xp[lane * 4u + 3u];
    \\        } else {
    \\            uint c0 = tile_col + (lane << 4u);
    \\            v0 = float4(
    \\                (c0       < cols) ? x_my[c0]       : 0.0f,
    \\                (c0 + 1u  < cols) ? x_my[c0 + 1u]  : 0.0f,
    \\                (c0 + 2u  < cols) ? x_my[c0 + 2u]  : 0.0f,
    \\                (c0 + 3u  < cols) ? x_my[c0 + 3u]  : 0.0f
    \\            );
    \\            v1 = float4(
    \\                (c0 + 4u  < cols) ? x_my[c0 + 4u]  : 0.0f,
    \\                (c0 + 5u  < cols) ? x_my[c0 + 5u]  : 0.0f,
    \\                (c0 + 6u  < cols) ? x_my[c0 + 6u]  : 0.0f,
    \\                (c0 + 7u  < cols) ? x_my[c0 + 7u]  : 0.0f
    \\            );
    \\            v2 = float4(
    \\                (c0 + 8u  < cols) ? x_my[c0 + 8u]  : 0.0f,
    \\                (c0 + 9u  < cols) ? x_my[c0 + 9u]  : 0.0f,
    \\                (c0 + 10u < cols) ? x_my[c0 + 10u] : 0.0f,
    \\                (c0 + 11u < cols) ? x_my[c0 + 11u] : 0.0f
    \\            );
    \\            v3 = float4(
    \\                (c0 + 12u < cols) ? x_my[c0 + 12u] : 0.0f,
    \\                (c0 + 13u < cols) ? x_my[c0 + 13u] : 0.0f,
    \\                (c0 + 14u < cols) ? x_my[c0 + 14u] : 0.0f,
    \\                (c0 + 15u < cols) ? x_my[c0 + 15u] : 0.0f
    \\            );
    \\        }
    \\        x_sh[0][sg_id][lane] = half4(v0);
    \\        x_sh[1][sg_id][lane] = half4(v1);
    \\        x_sh[2][sg_id][lane] = half4(v2);
    \\        x_sh[3][sg_id][lane] = half4(v3);
    \\
    \\        float4 s4 = (v0 + v1) + (v2 + v3);
    \\        float gs = (s4.x + s4.y) + (s4.z + s4.w);
    \\        gs += simd_shuffle_xor(gs, 2u);
    \\        gs += simd_shuffle_xor(gs, 1u);
    \\        if ((lane & 3u) == 0u) sx_sh[g_local][sg_id] = gs;
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        uint col_base = tile_col + (lane << 4u);
    \\        if (col_base < cols) {
    \\            uint w_idx0 = (tile_col >> 3u) + (lane << 1u);
    \\            uint g = (tile_col >> 6u) + g_local;
    \\            uint sb0 = sb_off0 + g;
    \\
    \\            float s0 = as_type<float>(uint(scales[sb0]) << 16u);
    \\            float s1 = as_type<float>(uint(scales[sb0 + sb_step1]) << 16u);
    \\            float s2 = as_type<float>(uint(scales[sb0 + sb_step2]) << 16u);
    \\            float s3 = as_type<float>(uint(scales[sb0 + sb_step3]) << 16u);
    \\
    \\            // Word A (cols 0..7 of lane)
    \\            {
    \\                uint w0 = rw0[w_idx0];
    \\                uint w1 = rw0[w_idx0 + w_step1];
    \\                uint w2 = rw0[w_idx0 + w_step2];
    \\                uint w3 = rw0[w_idx0 + w_step3];
    \\
    \\                half4 xv0_0 = x_sh[0][0][lane]; half4 xv0_1 = x_sh[1][0][lane];
    \\                half4 xv1_0 = x_sh[0][1][lane]; half4 xv1_1 = x_sh[1][1][lane];
    \\                half4 xv2_0 = x_sh[0][2][lane]; half4 xv2_1 = x_sh[1][2][lane];
    \\                half4 xv3_0 = x_sh[0][3][lane]; half4 xv3_1 = x_sh[1][3][lane];
    \\                {
    \\                    ushort lo = ushort(w0); ushort hi = ushort(w0 >> 16u);
    \\                    float4 ql = float4(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u));
    \\                    float4 qh = float4(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u));
    \\                    acc0 = fma(float4(s0), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc0);
    \\                }
    \\                {
    \\                    ushort lo = ushort(w1); ushort hi = ushort(w1 >> 16u);
    \\                    float4 ql = float4(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u));
    \\                    float4 qh = float4(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u));
    \\                    acc1 = fma(float4(s1), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc1);
    \\                }
    \\                {
    \\                    ushort lo = ushort(w2); ushort hi = ushort(w2 >> 16u);
    \\                    float4 ql = float4(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u));
    \\                    float4 qh = float4(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u));
    \\                    acc2 = fma(float4(s2), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc2);
    \\                }
    \\                {
    \\                    ushort lo = ushort(w3); ushort hi = ushort(w3 >> 16u);
    \\                    float4 ql = float4(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u));
    \\                    float4 qh = float4(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u));
    \\                    acc3 = fma(float4(s3), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc3);
    \\                }
    \\            }
    \\            // Word B (cols 8..15 of lane)
    \\            if (col_base + 8u < cols) {
    \\                uint w_idx1 = w_idx0 + 1u;
    \\                uint w0 = rw0[w_idx1];
    \\                uint w1 = rw0[w_idx1 + w_step1];
    \\                uint w2 = rw0[w_idx1 + w_step2];
    \\                uint w3 = rw0[w_idx1 + w_step3];
    \\
    \\                half4 xv0_0 = x_sh[2][0][lane]; half4 xv0_1 = x_sh[3][0][lane];
    \\                half4 xv1_0 = x_sh[2][1][lane]; half4 xv1_1 = x_sh[3][1][lane];
    \\                half4 xv2_0 = x_sh[2][2][lane]; half4 xv2_1 = x_sh[3][2][lane];
    \\                half4 xv3_0 = x_sh[2][3][lane]; half4 xv3_1 = x_sh[3][3][lane];
    \\                {
    \\                    ushort lo = ushort(w0); ushort hi = ushort(w0 >> 16u);
    \\                    float4 ql = float4(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u));
    \\                    float4 qh = float4(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u));
    \\                    acc0 = fma(float4(s0), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc0);
    \\                }
    \\                {
    \\                    ushort lo = ushort(w1); ushort hi = ushort(w1 >> 16u);
    \\                    float4 ql = float4(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u));
    \\                    float4 qh = float4(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u));
    \\                    acc1 = fma(float4(s1), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc1);
    \\                }
    \\                {
    \\                    ushort lo = ushort(w2); ushort hi = ushort(w2 >> 16u);
    \\                    float4 ql = float4(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u));
    \\                    float4 qh = float4(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u));
    \\                    acc2 = fma(float4(s2), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc2);
    \\                }
    \\                {
    \\                    ushort lo = ushort(w3); ushort hi = ushort(w3 >> 16u);
    \\                    float4 ql = float4(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u));
    \\                    float4 qh = float4(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u));
    \\                    acc3 = fma(float4(s3), float4(
    \\                        dot(ql, float4(xv0_0)) + dot(qh, float4(xv0_1)),
    \\                        dot(ql, float4(xv1_0)) + dot(qh, float4(xv1_1)),
    \\                        dot(ql, float4(xv2_0)) + dot(qh, float4(xv2_1)),
    \\                        dot(ql, float4(xv3_0)) + dot(qh, float4(xv3_1))
    \\                    ), acc3);
    \\                }
    \\            }
    \\
    \\            if ((lane & 3u) == 0u) {
    \\                float4 sx = float4(sx_sh[g_local][0], sx_sh[g_local][1], sx_sh[g_local][2], sx_sh[g_local][3]);
    \\                acc0 = fma(float4(as_type<float>(uint(biases[sb0]) << 16u)), sx, acc0);
    \\                acc1 = fma(float4(as_type<float>(uint(biases[sb0 + sb_step1]) << 16u)), sx, acc1);
    \\                acc2 = fma(float4(as_type<float>(uint(biases[sb0 + sb_step2]) << 16u)), sx, acc2);
    \\                acc3 = fma(float4(as_type<float>(uint(biases[sb0 + sb_step3]) << 16u)), sx, acc3);
    \\            }
    \\        }
    \\
    \\        if (tile_col + 512u < cols) {
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\    }
    \\
    \\    float4 t0 = float4(simd_sum(acc0.x), simd_sum(acc0.y), simd_sum(acc0.z), simd_sum(acc0.w));
    \\    float4 t1 = float4(simd_sum(acc1.x), simd_sum(acc1.y), simd_sum(acc1.z), simd_sum(acc1.w));
    \\    float4 t2 = float4(simd_sum(acc2.x), simd_sum(acc2.y), simd_sum(acc2.z), simd_sum(acc2.w));
    \\    float4 t3 = float4(simd_sum(acc3.x), simd_sum(acc3.y), simd_sum(acc3.z), simd_sum(acc3.w));
    \\    if (lane == 0u) {
    \\        for (uint b = 0u; b < B; ++b) {
    \\            size_t base = (size_t)b * params.rows;
    \\            if (r0      < params.rows) out[base + r0]      = t0[b];
    \\            if (r0 + 1u < params.rows) out[base + r0 + 1u] = t1[b];
    \\            if (r0 + 2u < params.rows) out[base + r0 + 2u] = t2[b];
    \\            if (r0 + 3u < params.rows) out[base + r0 + 3u] = t3[b];
    \\        }
    \\    }
    \\}
    \\
    \\kernel void mlx_affine4_matvec_batch8(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecBatchParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint B = params.batch_size;
    \\    if (B == 0u) return;
    \\    uint words_per_row = (cols + 7u) >> 3u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    uint b1 = min(1u, B - 1u);
    \\    uint b2 = min(2u, B - 1u);
    \\    uint b3 = min(3u, B - 1u);
    \\    uint b4 = min(4u, B - 1u);
    \\    uint b5 = min(5u, B - 1u);
    \\    uint b6 = min(6u, B - 1u);
    \\    uint b7 = min(7u, B - 1u);
    \\    device const float* x0 = x;
    \\    device const float* x1 = x + b1 * cols;
    \\    device const float* x2 = x + b2 * cols;
    \\    device const float* x3 = x + b3 * cols;
    \\    device const float* x4 = x + b4 * cols;
    \\    device const float* x5 = x + b5 * cols;
    \\    device const float* x6 = x + b6 * cols;
    \\    device const float* x7 = x + b7 * cols;
    \\
    \\    float4 acc_lo = float4(0.0f);
    \\    float4 acc_hi = float4(0.0f);
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 3u;
    \\        uint g = w_idx >> 3u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float4 sum_qx_lo = float4(0.0f);
    \\        float4 sum_x_lo  = float4(0.0f);
    \\        float4 sum_qx_hi = float4(0.0f);
    \\        float4 sum_x_hi  = float4(0.0f);
    \\        if (col_base + 8u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                uint col = col_base + k;
    \\                float q = float((w >> (k * 4u)) & 0xFu);
    \\                float4 xv_lo = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                float4 xv_hi = float4(x4[col], x5[col], x6[col], x7[col]);
    \\                sum_qx_lo = fma(float4(q), xv_lo, sum_qx_lo);
    \\                sum_x_lo += xv_lo;
    \\                sum_qx_hi = fma(float4(q), xv_hi, sum_qx_hi);
    \\                sum_x_hi += xv_hi;
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float q = float((w >> (k * 4u)) & 0xFu);
    \\                    float4 xv_lo = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                    float4 xv_hi = float4(x4[col], x5[col], x6[col], x7[col]);
    \\                    sum_qx_lo = fma(float4(q), xv_lo, sum_qx_lo);
    \\                    sum_x_lo += xv_lo;
    \\                    sum_qx_hi = fma(float4(q), xv_hi, sum_qx_hi);
    \\                    sum_x_hi += xv_hi;
    \\                }
    \\            }
    \\        }
    \\        acc_lo = fma(float4(scale), sum_qx_lo, fma(float4(bias), sum_x_lo, acc_lo));
    \\        acc_hi = fma(float4(scale), sum_qx_hi, fma(float4(bias), sum_x_hi, acc_hi));
    \\    }
    \\
    \\    float t0 = simd_sum(acc_lo.x);
    \\    float t1 = simd_sum(acc_lo.y);
    \\    float t2 = simd_sum(acc_lo.z);
    \\    float t3 = simd_sum(acc_lo.w);
    \\    float t4 = simd_sum(acc_hi.x);
    \\    float t5 = simd_sum(acc_hi.y);
    \\    float t6 = simd_sum(acc_hi.z);
    \\    float t7 = simd_sum(acc_hi.w);
    \\    if (lane == 0u) {
    \\        out[row] = t0;
    \\        if (B > 1u) out[params.rows + row] = t1;
    \\        if (B > 2u) out[2u * params.rows + row] = t2;
    \\        if (B > 3u) out[3u * params.rows + row] = t3;
    \\        if (B > 4u) out[4u * params.rows + row] = t4;
    \\        if (B > 5u) out[5u * params.rows + row] = t5;
    \\        if (B > 6u) out[6u * params.rows + row] = t6;
    \\        if (B > 7u) out[7u * params.rows + row] = t7;
    \\    }
    \\}
    \\
    \\kernel void mlx_affine8_matvec_batch(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecBatchParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint B = params.batch_size;
    \\    uint words_per_row = (cols + 3u) >> 2u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc[8] = {0};
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 2u;
    \\        uint g = w_idx >> 4u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx[8] = {0};
    \\        float sum_x[8]  = {0};
    \\        if (col_base + 4u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 4u; ++k) {
    \\                float q = float((w >> (k * 8u)) & 0xFFu);
    \\                for (uint b = 0u; b < B; ++b) {
    \\                    float xv = x[b * cols + col_base + k];
    \\                    sum_qx[b] = fma(q, xv, sum_qx[b]);
    \\                    sum_x[b] += xv;
    \\                }
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 4u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float q = float((w >> (k * 8u)) & 0xFFu);
    \\                    for (uint b = 0u; b < B; ++b) {
    \\                        float xv = x[b * cols + col];
    \\                        sum_qx[b] = fma(q, xv, sum_qx[b]);
    \\                        sum_x[b] += xv;
    \\                    }
    \\                }
    \\            }
    \\        }
    \\        for (uint b = 0u; b < B; ++b) {
    \\            acc[b] = fma(scale, sum_qx[b], fma(bias, sum_x[b], acc[b]));
    \\        }
    \\    }
    \\
    \\    for (uint b = 0u; b < B; ++b) {
    \\        float total = simd_sum(acc[b]);
    \\        if (lane == 0u) {
    \\            out[b * params.rows + row] = total;
    \\        }
    \\    }
    \\}
    \\
    \\kernel void bf16_matvec_batch(
    \\    device const ushort* weights [[buffer(0)]],
    \\    device const float*  x       [[buffer(1)]],
    \\    device float*        out     [[buffer(2)]],
    \\    constant MatVecBatchParams& params [[buffer(3)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint B = params.batch_size;
    \\    if (B == 0u) return;
    \\    device const ushort* row_w = weights + row * cols;
    \\
    \\    uint b1 = min(1u, B - 1u);
    \\    uint b2 = min(2u, B - 1u);
    \\    uint b3 = min(3u, B - 1u);
    \\    device const float* x0 = x;
    \\    device const float* x1 = x + b1 * cols;
    \\    device const float* x2 = x + b2 * cols;
    \\    device const float* x3 = x + b3 * cols;
    \\
    \\    if (B <= 4u) {
    \\        float4 acc = float4(0.0f);
    \\        for (uint c = lane; c < cols; c += 32u) {
    \\            float w = as_type<float>(uint(row_w[c]) << 16u);
    \\            float4 xv = float4(x0[c], x1[c], x2[c], x3[c]);
    \\            acc = fma(float4(w), xv, acc);
    \\        }
    \\        float t0 = simd_sum(acc.x);
    \\        float t1 = simd_sum(acc.y);
    \\        float t2 = simd_sum(acc.z);
    \\        float t3 = simd_sum(acc.w);
    \\        if (lane == 0u) {
    \\            out[row] = t0;
    \\            if (B > 1u) out[params.rows + row] = t1;
    \\            if (B > 2u) out[2u * params.rows + row] = t2;
    \\            if (B > 3u) out[3u * params.rows + row] = t3;
    \\        }
    \\    } else {
    \\        uint b4 = min(4u, B - 1u);
    \\        uint b5 = min(5u, B - 1u);
    \\        uint b6 = min(6u, B - 1u);
    \\        uint b7 = min(7u, B - 1u);
    \\        device const float* x4 = x + b4 * cols;
    \\        device const float* x5 = x + b5 * cols;
    \\        device const float* x6 = x + b6 * cols;
    \\        device const float* x7 = x + b7 * cols;
    \\
    \\        float4 acc_lo = float4(0.0f);
    \\        float4 acc_hi = float4(0.0f);
    \\        for (uint c = lane; c < cols; c += 32u) {
    \\            float w = as_type<float>(uint(row_w[c]) << 16u);
    \\            float4 xv_lo = float4(x0[c], x1[c], x2[c], x3[c]);
    \\            float4 xv_hi = float4(x4[c], x5[c], x6[c], x7[c]);
    \\            acc_lo = fma(float4(w), xv_lo, acc_lo);
    \\            acc_hi = fma(float4(w), xv_hi, acc_hi);
    \\        }
    \\        float t0 = simd_sum(acc_lo.x);
    \\        float t1 = simd_sum(acc_lo.y);
    \\        float t2 = simd_sum(acc_lo.z);
    \\        float t3 = simd_sum(acc_lo.w);
    \\        float t4 = simd_sum(acc_hi.x);
    \\        float t5 = simd_sum(acc_hi.y);
    \\        float t6 = simd_sum(acc_hi.z);
    \\        float t7 = simd_sum(acc_hi.w);
    \\        if (lane == 0u) {
    \\            out[row] = t0;
    \\            out[params.rows + row] = t1;
    \\            out[2u * params.rows + row] = t2;
    \\            out[3u * params.rows + row] = t3;
    \\            out[4u * params.rows + row] = t4;
    \\            if (B > 5u) out[5u * params.rows + row] = t5;
    \\            if (B > 6u) out[6u * params.rows + row] = t6;
    \\            if (B > 7u) out[7u * params.rows + row] = t7;
    \\        }
    \\    }
    \\}
    \\
    \\struct RmsNormBatchParams {
    \\    uint n;
    \\    uint batch_size;
    \\    float eps;
    \\};
    \\
    \\kernel void rms_norm_f32_batch(
    \\    device const float* x   [[buffer(0)]],
    \\    device const float* w   [[buffer(1)]],
    \\    device float*       out [[buffer(2)]],
    \\    constant RmsNormBatchParams& params [[buffer(3)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint tid   [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint b = tgid;
    \\    if (b >= params.batch_size) return;
    \\    uint n = params.n;
    \\    device const float* xb = x + b * n;
    \\    device float* outb = out + b * n;
    \\
    \\    float sq = 0.0f;
    \\    for (uint i = tid; i < n; i += 256u) {
    \\        float v = xb[i];
    \\        sq = fma(v, v, sq);
    \\    }
    \\    float sg_sum = simd_sum(sq);
    \\    threadgroup float sg_sums[8];
    \\    if (lane == 0u) {
    \\        sg_sums[sg_id] = sg_sum;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    threadgroup float shared_inv_rms;
    \\    if (tid == 0u) {
    \\        float total = 0.0f;
    \\        for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
    \\        shared_inv_rms = rsqrt(total / float(n) + params.eps);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    float inv_rms = shared_inv_rms;
    \\    for (uint i = tid; i < n; i += 256u) {
    \\        outb[i] = xb[i] * inv_rms * w[i];
    \\    }
    \\}
    \\
    \\struct QkNormRopeKvBatchParams {
    \\    uint n_heads;
    \\    uint n_kv_heads;
    \\    uint head_dim;
    \\    uint layer_idx;
    \\    uint max_seq;
    \\    uint batch_size;
    \\    uint kv_slot_stride;
    \\    float eps;
    \\    uint pos[8];
    \\};
    \\
    \\kernel void qk_norm_rope_kv_write_batch(
    \\    device float*       q         [[buffer(0)]],
    \\    device float*       k         [[buffer(1)]],
    \\    device const float* v         [[buffer(2)]],
    \\    device const float* q_norm    [[buffer(3)]],
    \\    device const float* k_norm    [[buffer(4)]],
    \\    device const float* cos_table [[buffer(5)]],
    \\    device const float* sin_table [[buffer(6)]],
    \\    device half*        kv_k      [[buffer(7)]],
    \\    device half*        kv_v      [[buffer(8)]],
    \\    constant QkNormRopeKvBatchParams& params [[buffer(9)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint tid   [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint head_dim = params.head_dim;
    \\    if (tid >= head_dim) return;
    \\
    \\    uint total_heads = params.n_heads + params.n_kv_heads;
    \\    uint b = tgid / total_heads;
    \\    if (b >= params.batch_size) return;
    \\    uint local_h = tgid % total_heads;
    \\
    \\    bool is_q = (local_h < params.n_heads);
    \\    uint h = is_q ? local_h : (local_h - params.n_heads);
    \\    device float* vec = is_q
    \\        ? (q + (b * params.n_heads + h) * head_dim)
    \\        : (k + (b * params.n_kv_heads + h) * head_dim);
    \\    device const float* nw = is_q ? q_norm : k_norm;
    \\
    \\    float val = vec[tid];
    \\    float sg_sum = simd_sum(val * val);
    \\    threadgroup float sg_sums[8];
    \\    if (lane == 0u) {
    \\        sg_sums[sg_id] = sg_sum;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    threadgroup float shared_inv_rms;
    \\    if (tid == 0u) {
    \\        uint n_sg = (head_dim + 31u) >> 5u;
    \\        float total = 0.0f;
    \\        for (uint s = 0u; s < n_sg; ++s) total += sg_sums[s];
    \\        shared_inv_rms = rsqrt(total / float(head_dim) + params.eps);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    threadgroup float normed[256];
    \\    normed[tid] = val * shared_inv_rms * nw[tid];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    uint pos_b = params.pos[b];
    \\    uint half_dim = head_dim >> 1u;
    \\    device const float* cos_row = cos_table + pos_b * half_dim;
    \\    device const float* sin_row = sin_table + pos_b * half_dim;
    \\
    \\    float out_val;
    \\    if (tid < half_dim) {
    \\        float x0 = normed[tid];
    \\        float x1 = normed[tid + half_dim];
    \\        float c = cos_row[tid];
    \\        float s = sin_row[tid];
    \\        out_val = x0 * c - x1 * s;
    \\    } else {
    \\        uint d0 = tid - half_dim;
    \\        float x0 = normed[d0];
    \\        float x1 = normed[tid];
    \\        float c = cos_row[d0];
    \\        float s = sin_row[d0];
    \\        out_val = x0 * s + x1 * c;
    \\    }
    \\
    \\    vec[tid] = out_val;
    \\    if (!is_q) {
    \\        uint kv_off = b * params.kv_slot_stride + ((params.layer_idx * params.n_kv_heads + h) * params.max_seq + pos_b) * head_dim + tid;
    \\        kv_k[kv_off] = half(out_val);
    \\        kv_v[kv_off] = half(v[(b * params.n_kv_heads + h) * head_dim + tid]);
    \\    }
    \\}
    \\
    \\struct GqaAttnBatchParams {
    \\    uint n_heads;
    \\    uint n_kv_heads;
    \\    uint head_dim;
    \\    uint layer_idx;
    \\    uint max_seq;
    \\    uint batch_size;
    \\    uint kv_slot_stride;
    \\    float attn_scale;
    \\    uint seq_len[8];
    \\};
    \\
    \\kernel void gqa_attention_f16kv_batch(
    \\    device const float* q        [[buffer(0)]],
    \\    device const half*  kv_k     [[buffer(1)]],
    \\    device const half*  kv_v     [[buffer(2)]],
    \\    device float*       attn_out [[buffer(3)]],
    \\    constant GqaAttnBatchParams& params [[buffer(4)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint tid   [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint head_dim = params.head_dim;
    \\    if (tid >= head_dim) return;
    \\
    \\    uint b = tgid / params.n_heads;
    \\    if (b >= params.batch_size) return;
    \\    uint h = tgid % params.n_heads;
    \\    uint gqa_ratio = params.n_heads / params.n_kv_heads;
    \\    uint kvh = h / gqa_ratio;
    \\    uint n_sg = (head_dim + 31u) >> 5u;
    \\
    \\    float q_val = q[(b * params.n_heads + h) * head_dim + tid];
    \\    uint kv_base = b * params.kv_slot_stride + (params.layer_idx * params.n_kv_heads + kvh) * params.max_seq * head_dim;
    \\    uint seq_len_b = params.seq_len[b];
    \\
    \\    threadgroup float sg_sums[8];
    \\    threadgroup float shared_score;
    \\
    \\    float m = -INFINITY;
    \\    float l = 0.0f;
    \\    float acc = 0.0f;
    \\
    \\    for (uint t = 0u; t < seq_len_b; ++t) {
    \\        uint off = kv_base + t * head_dim + tid;
    \\        float prod = q_val * float(kv_k[off]);
    \\        float sg_sum = simd_sum(prod);
    \\        if (lane == 0u) {
    \\            sg_sums[sg_id] = sg_sum;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        if (tid == 0u) {
    \\            float dot = 0.0f;
    \\            for (uint s = 0u; s < n_sg; ++s) dot += sg_sums[s];
    \\            shared_score = dot * params.attn_scale;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        float score = shared_score;
    \\        float m_new = max(m, score);
    \\        float alpha = exp(m - m_new);
    \\        float beta = exp(score - m_new);
    \\        l = l * alpha + beta;
    \\        acc = fma(acc, alpha, beta * float(kv_v[off]));
    \\        m = m_new;
    \\    }
    \\
    \\    attn_out[(b * params.n_heads + h) * head_dim + tid] = acc / l;
    \\}
    \\
    \\kernel void gqa_attention_f16kv_batch_d128(
    \\    device const float* q        [[buffer(0)]],
    \\    device const half*  kv_k     [[buffer(1)]],
    \\    device const half*  kv_v     [[buffer(2)]],
    \\    device float*       attn_out [[buffer(3)]],
    \\    constant GqaAttnBatchParams& params [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint b = tgid / params.n_heads;
    \\    if (b >= params.batch_size) return;
    \\    uint h = tgid % params.n_heads;
    \\    uint gqa_ratio = params.n_heads / params.n_kv_heads;
    \\    uint kvh = h / gqa_ratio;
    \\
    \\    size_t q_off = ((size_t)b * params.n_heads + h) * 128u;
    \\    device const float4* q4_ptr = (device const float4*)(q + q_off);
    \\    device float4* out4_ptr = (device float4*)(attn_out + q_off);
    \\
    \\    uint seq_len_b = params.seq_len[b];
    \\    if (seq_len_b == 0u) {
    \\        out4_ptr[lane] = float4(0.0f);
    \\        return;
    \\    }
    \\
    \\    float4 q4 = q4_ptr[lane];
    \\    float scale_log2e = params.attn_scale * 1.4426950408889634f;
    \\    size_t kv_base = (size_t)b * params.kv_slot_stride + ((size_t)params.layer_idx * params.n_kv_heads + kvh) * params.max_seq * 128u;
    \\    device const half4* k_ptr = (device const half4*)(kv_k + kv_base) + lane;
    \\    device const half4* v_ptr = (device const half4*)(kv_v + kv_base) + lane;
    \\
    \\    half4 k0 = *k_ptr;
    \\    half4 v0 = *v_ptr;
    \\    k_ptr += 32u;
    \\    v_ptr += 32u;
    \\    float m = simd_sum(dot(q4, float4(k0))) * scale_log2e;
    \\    float l = 1.0f;
    \\    float4 acc4 = float4(v0);
    \\
    \\    uint t = 1u;
    \\    for (; t + 1u < seq_len_b; t += 2u) {
    \\        half4 k4_0 = *k_ptr;
    \\        half4 v4_0 = *v_ptr;
    \\        half4 k4_1 = *(k_ptr + 32u);
    \\        half4 v4_1 = *(v_ptr + 32u);
    \\        k_ptr += 64u;
    \\        v_ptr += 64u;
    \\
    \\        float s0 = simd_sum(dot(q4, float4(k4_0))) * scale_log2e;
    \\        float s1 = simd_sum(dot(q4, float4(k4_1))) * scale_log2e;
    \\
    \\        float m_new = max(m, max(s0, s1));
    \\        float alpha = exp2(m - m_new);
    \\        float b0 = exp2(s0 - m_new);
    \\        float b1 = exp2(s1 - m_new);
    \\        l = fma(l, alpha, b0 + b1);
    \\        acc4 = fma(acc4, float4(alpha), fma(float4(b0), float4(v4_0), float4(b1) * float4(v4_1)));
    \\        m = m_new;
    \\    }
    \\    if (t < seq_len_b) {
    \\        half4 k4 = *k_ptr;
    \\        half4 v4 = *v_ptr;
    \\        float score = simd_sum(dot(q4, float4(k4))) * scale_log2e;
    \\        float m_new = max(m, score);
    \\        float alpha = exp2(m - m_new);
    \\        float beta = exp2(score - m_new);
    \\        l = fma(l, alpha, beta);
    \\        acc4 = fma(acc4, float4(alpha), float4(beta) * float4(v4));
    \\    }
    \\
    \\    out4_ptr[lane] = acc4 * (1.0f / l);
    \\}
    \\
    \\// W11-B microbench: isolated 4-bit dequantization (group_size = 64) with anti-DCE row reduction.
    \\kernel void micro_dequant_4bit(
    \\    device const uint32_t* w [[buffer(0)]],
    \\    device const uint16_t* scales [[buffer(1)]],
    \\    device const uint16_t* biases [[buffer(2)]],
    \\    device float* out [[buffer(3)]],
    \\    constant MatVecParams& params [[buffer(4)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]]
    \\) {
    \\    if (row >= params.rows) return;
    \\    const uint cols = params.cols;
    \\    const uint words_per_row = cols >> 3;
    \\    const uint groups_per_row = cols >> 6;
    \\    device const uint32_t* w_row = w + (size_t)row * words_per_row;
    \\    device const uint16_t* s_row = scales + (size_t)row * groups_per_row;
    \\    device const uint16_t* b_row = biases + (size_t)row * groups_per_row;
    \\    float acc = 0.0f;
    \\    for (uint word_idx = tid; word_idx < words_per_row; word_idx += 32) {
    \\        const uint g = word_idx >> 3;
    \\        const float s = as_type<float>((uint32_t)s_row[g] << 16);
    \\        const float b = as_type<float>((uint32_t)b_row[g] << 16);
    \\        const uint32_t packed = w_row[word_idx];
    \\        float local = 0.0f;
    \\        local += fma((float)(packed & 0xFu), s, b);
    \\        local += fma((float)((packed >> 4) & 0xFu), s, b);
    \\        local += fma((float)((packed >> 8) & 0xFu), s, b);
    \\        local += fma((float)((packed >> 12) & 0xFu), s, b);
    \\        local += fma((float)((packed >> 16) & 0xFu), s, b);
    \\        local += fma((float)((packed >> 20) & 0xFu), s, b);
    \\        local += fma((float)((packed >> 24) & 0xFu), s, b);
    \\        local += fma((float)((packed >> 28) & 0xFu), s, b);
    \\        acc += local;
    \\    }
    \\    acc = simd_sum(acc);
    \\    if (tid == 0) out[row] = acc;
    \\}
    \\
    \\// W11-B microbench: isolated 2-bit dequantization (group_size = 64) with anti-DCE row reduction.
    \\kernel void micro_dequant_2bit(
    \\    device const uint32_t* w [[buffer(0)]],
    \\    device const uint16_t* scales [[buffer(1)]],
    \\    device const uint16_t* biases [[buffer(2)]],
    \\    device float* out [[buffer(3)]],
    \\    constant MatVecParams& params [[buffer(4)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]]
    \\) {
    \\    if (row >= params.rows) return;
    \\    const uint cols = params.cols;
    \\    const uint words_per_row = cols >> 4;
    \\    const uint groups_per_row = cols >> 6;
    \\    device const uint32_t* w_row = w + (size_t)row * words_per_row;
    \\    device const uint16_t* s_row = scales + (size_t)row * groups_per_row;
    \\    device const uint16_t* b_row = biases + (size_t)row * groups_per_row;
    \\    float acc = 0.0f;
    \\    for (uint word_idx = tid; word_idx < words_per_row; word_idx += 32) {
    \\        const uint g = word_idx >> 2;
    \\        const float s = as_type<float>((uint32_t)s_row[g] << 16);
    \\        const float b = as_type<float>((uint32_t)b_row[g] << 16);
    \\        const uint32_t packed = w_row[word_idx];
    \\        uint32_t p = packed;
    \\        float local = 0.0f;
    \\        #pragma unroll
    \\        for (uint k = 0; k < 16; ++k) {
    \\            local += fma((float)(p & 0x3u), s, b);
    \\            p >>= 2;
    \\        }
    \\        acc += local;
    \\    }
    \\    acc = simd_sum(acc);
    \\    if (tid == 0) out[row] = acc;
    \\}
    \\
    \\// W11-B microbench: control read of packed weights + scales + biases with anti-DCE XOR/sum.
    \\kernel void micro_control_read(
    \\    device const uint32_t* w [[buffer(0)]],
    \\    device const uint16_t* scales [[buffer(1)]],
    \\    device const uint16_t* biases [[buffer(2)]],
    \\    device float* out [[buffer(3)]],
    \\    constant MatVecBatchParams& params [[buffer(4)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]]
    \\) {
    \\    if (row >= params.rows) return;
    \\    const uint words_per_row = params.cols; // passed as words_per_row
    \\    const uint groups_per_row = params.group_size; // passed as groups_per_row
    \\    device const uint32_t* w_row = w + (size_t)row * words_per_row;
    \\    device const uint16_t* s_row = scales + (size_t)row * groups_per_row;
    \\    device const uint16_t* b_row = biases + (size_t)row * groups_per_row;
    \\    uint32_t xacc = 0;
    \\    for (uint i = tid; i < words_per_row; i += 32) {
    \\        xacc ^= w_row[i];
    \\    }
    \\    for (uint g = tid; g < groups_per_row; g += 32) {
    \\        xacc ^= ((uint32_t)s_row[g] | ((uint32_t)b_row[g] << 16));
    \\    }
    \\    float f = (float)(xacc & 0xFFFFu);
    \\    f = simd_sum(f);
    \\    if (tid == 0) out[row] = f;
    \\}
;

const ObjCRuntime = struct {
    pub const Id = *anyopaque;
    pub const Sel = *anyopaque;

    const SelRegisterNameFn = *const fn ([*:0]const u8) callconv(.c) Sel;
    const ObjcGetClassFn = *const fn ([*:0]const u8) callconv(.c) ?Id;
    const AutoreleasePushFn = *const fn () callconv(.c) *anyopaque;
    const AutoreleasePopFn = *const fn (*anyopaque) callconv(.c) void;
    const CreateSystemDefaultDeviceFn = *const fn () callconv(.c) ?Id;

    libobjc: std.DynLib,
    foundation_lib: std.DynLib,
    metal_lib: std.DynLib,

    sel_registerName: SelRegisterNameFn,
    objc_getClass: ObjcGetClassFn,
    objc_msgSend: *const anyopaque,
    autoreleasePoolPush: AutoreleasePushFn,
    autoreleasePoolPop: AutoreleasePopFn,
    mtlCreateSystemDefaultDevice: CreateSystemDefaultDeviceFn,

    // Cached selectors
    sel_release: Sel,
    sel_stringWithUTF8String: Sel,
    sel_newCommandQueue: Sel,
    sel_newLibraryWithSource: Sel,
    sel_newFunctionWithName: Sel,
    sel_newComputePipelineStateWithFunction: Sel,
    sel_newBufferWithLength: Sel,
    sel_newBufferWithBytes: Sel,
    sel_newBufferWithBytesNoCopy: Sel,
    sel_contents: Sel,
    sel_commandBuffer: Sel,
    sel_computeCommandEncoder: Sel,
    sel_setComputePipelineState: Sel,
    sel_setBufferOffsetAtIndex: Sel,
    sel_setBytesLengthAtIndex: Sel,
    sel_dispatchThreadgroups: Sel,
    sel_endEncoding: Sel,
    sel_commit: Sel,
    sel_waitUntilCompleted: Sel,
    sel_GPUStartTime: Sel,
    sel_GPUEndTime: Sel,

    nsstring_class: Id,

    fn load() MetalError!ObjCRuntime {
        var libobjc = std.DynLib.open("/usr/lib/libobjc.A.dylib") catch return MetalError.ObjCRuntimeLoadFailed;
        errdefer libobjc.close();

        var foundation_lib = std.DynLib.open("/System/Library/Frameworks/Foundation.framework/Foundation") catch return MetalError.ObjCRuntimeLoadFailed;
        errdefer foundation_lib.close();

        var metal_lib = std.DynLib.open("/System/Library/Frameworks/Metal.framework/Metal") catch return MetalError.MetalFrameworkLoadFailed;
        errdefer metal_lib.close();

        const sel_reg = libobjc.lookup(SelRegisterNameFn, "sel_registerName") orelse return MetalError.ObjCRuntimeLoadFailed;
        const get_cls = libobjc.lookup(ObjcGetClassFn, "objc_getClass") orelse return MetalError.ObjCRuntimeLoadFailed;
        const msg_send = libobjc.lookup(*const anyopaque, "objc_msgSend") orelse return MetalError.ObjCRuntimeLoadFailed;
        const pool_push = libobjc.lookup(AutoreleasePushFn, "objc_autoreleasePoolPush") orelse return MetalError.ObjCRuntimeLoadFailed;
        const pool_pop = libobjc.lookup(AutoreleasePopFn, "objc_autoreleasePoolPop") orelse return MetalError.ObjCRuntimeLoadFailed;
        const create_dev = metal_lib.lookup(CreateSystemDefaultDeviceFn, "MTLCreateSystemDefaultDevice") orelse return MetalError.MetalFrameworkLoadFailed;

        const nsstring_class = get_cls("NSString") orelse return MetalError.ObjCRuntimeLoadFailed;

        return .{
            .libobjc = libobjc,
            .foundation_lib = foundation_lib,
            .metal_lib = metal_lib,
            .sel_registerName = sel_reg,
            .objc_getClass = get_cls,
            .objc_msgSend = msg_send,
            .autoreleasePoolPush = pool_push,
            .autoreleasePoolPop = pool_pop,
            .mtlCreateSystemDefaultDevice = create_dev,
            .sel_release = sel_reg("release"),
            .sel_stringWithUTF8String = sel_reg("stringWithUTF8String:"),
            .sel_newCommandQueue = sel_reg("newCommandQueue"),
            .sel_newLibraryWithSource = sel_reg("newLibraryWithSource:options:error:"),
            .sel_newFunctionWithName = sel_reg("newFunctionWithName:"),
            .sel_newComputePipelineStateWithFunction = sel_reg("newComputePipelineStateWithFunction:error:"),
            .sel_newBufferWithLength = sel_reg("newBufferWithLength:options:"),
            .sel_newBufferWithBytes = sel_reg("newBufferWithBytes:length:options:"),
            .sel_newBufferWithBytesNoCopy = sel_reg("newBufferWithBytesNoCopy:length:options:deallocator:"),
            .sel_contents = sel_reg("contents"),
            .sel_commandBuffer = sel_reg("commandBuffer"),
            .sel_computeCommandEncoder = sel_reg("computeCommandEncoder"),
            .sel_setComputePipelineState = sel_reg("setComputePipelineState:"),
            .sel_setBufferOffsetAtIndex = sel_reg("setBuffer:offset:atIndex:"),
            .sel_setBytesLengthAtIndex = sel_reg("setBytes:length:atIndex:"),
            .sel_dispatchThreadgroups = sel_reg("dispatchThreadgroups:threadsPerThreadgroup:"),
            .sel_endEncoding = sel_reg("endEncoding"),
            .sel_commit = sel_reg("commit"),
            .sel_waitUntilCompleted = sel_reg("waitUntilCompleted"),
            .sel_GPUStartTime = sel_reg("GPUStartTime"),
            .sel_GPUEndTime = sel_reg("GPUEndTime"),
            .nsstring_class = nsstring_class,
        };
    }

    fn close(self: *ObjCRuntime) void {
        self.metal_lib.close();
        self.foundation_lib.close();
        self.libobjc.close();
    }

    inline fn msgSendVoid(self: *const ObjCRuntime, obj: Id, sel: Sel) void {
        const f: *const fn (Id, Sel) callconv(.c) void = @ptrCast(@alignCast(self.objc_msgSend));
        f(obj, sel);
    }

    inline fn msgSendId(self: *const ObjCRuntime, obj: Id, sel: Sel) ?Id {
        const f: *const fn (Id, Sel) callconv(.c) ?Id = @ptrCast(@alignCast(self.objc_msgSend));
        return f(obj, sel);
    }

    inline fn msgSendId1(self: *const ObjCRuntime, obj: Id, sel: Sel, a1: Id) ?Id {
        const f: *const fn (Id, Sel, Id) callconv(.c) ?Id = @ptrCast(@alignCast(self.objc_msgSend));
        return f(obj, sel, a1);
    }

    inline fn msgSendVoidId(self: *const ObjCRuntime, obj: Id, sel: Sel, a1: Id) void {
        const f: *const fn (Id, Sel, Id) callconv(.c) void = @ptrCast(@alignCast(self.objc_msgSend));
        f(obj, sel, a1);
    }

    inline fn msgSendF64(self: *const ObjCRuntime, obj: Id, sel: Sel) f64 {
        const f: *const fn (Id, Sel) callconv(.c) f64 = @ptrCast(@alignCast(self.objc_msgSend));
        return f(obj, sel);
    }

    inline fn nsString(self: *const ObjCRuntime, c_str: [*:0]const u8) ?Id {
        const f: *const fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id = @ptrCast(@alignCast(self.objc_msgSend));
        return f(self.nsstring_class, self.sel_stringWithUTF8String, c_str);
    }

    inline fn release(self: *const ObjCRuntime, obj: Id) void {
        self.msgSendVoid(obj, self.sel_release);
    }
};

pub const MetalContext = if (builtin.os.tag == .macos) struct {
    allocator: std.mem.Allocator,
    objc: ObjCRuntime,
    device: *anyopaque,
    command_queue: *anyopaque,
    library: *anyopaque,
    pipeline_1bit: *anyopaque,
    pipeline_2bit: *anyopaque,
    pipeline_3bit: *anyopaque,
    pipeline_4bit: *anyopaque,
    pipeline_8bit: *anyopaque,
    pipeline_rms_norm: *anyopaque,
    pipeline_qk_norm_rope_kv: *anyopaque,
    pipeline_gqa_attn: *anyopaque,
    pipeline_gqa_attn_d128: *anyopaque,
    pipeline_add_residual: *anyopaque,
    pipeline_copy_f32: *anyopaque,
    pipeline_swiglu: *anyopaque,
    pipeline_bf16_matvec: *anyopaque,
    pipeline_1bit_batch: *anyopaque,
    pipeline_2bit_batch4: *anyopaque,
    pipeline_2bit_batch8: *anyopaque,
    pipeline_3bit_batch: *anyopaque,
    pipeline_4bit_batch4: *anyopaque,
    pipeline_4bit_batch8: *anyopaque,
    pipeline_8bit_batch: *anyopaque,
    pipeline_bf16_matvec_batch: *anyopaque,
    pipeline_rms_norm_batch: *anyopaque,
    pipeline_qk_norm_rope_kv_batch: *anyopaque,
    pipeline_gqa_attn_batch: *anyopaque,
    pipeline_gqa_attn_batch_d128: *anyopaque,
    pipeline_micro_dequant_2bit: *anyopaque,
    pipeline_micro_dequant_4bit: *anyopaque,
    pipeline_micro_control_read: *anyopaque,
    profile_enabled: bool = false,
    last_cb_timings: profile.SingleCbTimings = .{},

    fn makePipeline(objc: *const ObjCRuntime, device: *anyopaque, library: *anyopaque, name: [*:0]const u8) MetalError!*anyopaque {
        const fn_name = objc.nsString(name) orelse return MetalError.KernelFunctionNotFound;
        const func = objc.msgSendId1(library, objc.sel_newFunctionWithName, fn_name) orelse return MetalError.KernelFunctionNotFound;
        defer objc.release(func);

        const newPipeFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, *?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(objc.objc_msgSend));
        var err_obj: ?*anyopaque = null;
        return newPipeFn(device, objc.sel_newComputePipelineStateWithFunction, func, &err_obj) orelse
            MetalError.PipelineCreationFailed;
    }

    pub fn init(allocator: std.mem.Allocator) MetalError!MetalContext {
        var objc = try ObjCRuntime.load();
        errdefer objc.close();

        const pool = objc.autoreleasePoolPush();
        defer objc.autoreleasePoolPop(pool);

        const device = objc.mtlCreateSystemDefaultDevice() orelse return MetalError.DeviceCreationFailed;
        errdefer objc.release(device);

        const command_queue = objc.msgSendId(device, objc.sel_newCommandQueue) orelse return MetalError.CommandQueueCreationFailed;
        errdefer objc.release(command_queue);

        const src_ns = objc.nsString(msl_source.ptr) orelse return MetalError.ShaderCompilationFailed;
        var err_obj: ?*anyopaque = null;
        const newLibFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, ?*anyopaque, *?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(objc.objc_msgSend));
        const library = newLibFn(device, objc.sel_newLibraryWithSource, src_ns, null, &err_obj) orelse
            return MetalError.ShaderCompilationFailed;
        errdefer objc.release(library);

        const pipeline_1bit = try makePipeline(&objc, device, library, "mlx_affine1_matvec");
        errdefer objc.release(pipeline_1bit);
        const pipeline_2bit = try makePipeline(&objc, device, library, "mlx_affine2_matvec");
        errdefer objc.release(pipeline_2bit);
        const pipeline_3bit = try makePipeline(&objc, device, library, "mlx_affine3_matvec");
        errdefer objc.release(pipeline_3bit);
        const pipeline_4bit = try makePipeline(&objc, device, library, "mlx_affine4_matvec");
        errdefer objc.release(pipeline_4bit);
        const pipeline_8bit = try makePipeline(&objc, device, library, "mlx_affine8_matvec");
        errdefer objc.release(pipeline_8bit);
        const pipeline_rms_norm = try makePipeline(&objc, device, library, "rms_norm_f32");
        errdefer objc.release(pipeline_rms_norm);
        const pipeline_qk_norm_rope_kv = try makePipeline(&objc, device, library, "qk_norm_rope_kv_write");
        errdefer objc.release(pipeline_qk_norm_rope_kv);
        const pipeline_gqa_attn = try makePipeline(&objc, device, library, "gqa_attention_f16kv");
        errdefer objc.release(pipeline_gqa_attn);
        const pipeline_gqa_attn_d128 = try makePipeline(&objc, device, library, "gqa_attention_f16kv_d128");
        errdefer objc.release(pipeline_gqa_attn_d128);
        const pipeline_add_residual = try makePipeline(&objc, device, library, "add_residual_f32");
        errdefer objc.release(pipeline_add_residual);
        const pipeline_copy_f32 = try makePipeline(&objc, device, library, "copy_f32");
        errdefer objc.release(pipeline_copy_f32);
        const pipeline_swiglu = try makePipeline(&objc, device, library, "swiglu_f32");
        errdefer objc.release(pipeline_swiglu);
        const pipeline_bf16_matvec = try makePipeline(&objc, device, library, "bf16_matvec");
        errdefer objc.release(pipeline_bf16_matvec);
        const pipeline_1bit_batch = try makePipeline(&objc, device, library, "mlx_affine1_matvec_batch");
        errdefer objc.release(pipeline_1bit_batch);
        const pipeline_2bit_batch4 = try makePipeline(&objc, device, library, "mlx_affine2_matvec_batch4");
        errdefer objc.release(pipeline_2bit_batch4);
        const pipeline_2bit_batch8 = try makePipeline(&objc, device, library, "mlx_affine2_matvec_batch8");
        errdefer objc.release(pipeline_2bit_batch8);
        const pipeline_3bit_batch = try makePipeline(&objc, device, library, "mlx_affine3_matvec_batch");
        errdefer objc.release(pipeline_3bit_batch);
        const pipeline_4bit_batch4 = try makePipeline(&objc, device, library, "mlx_affine4_matvec_batch4");
        errdefer objc.release(pipeline_4bit_batch4);
        const pipeline_4bit_batch8 = try makePipeline(&objc, device, library, "mlx_affine4_matvec_batch8");
        errdefer objc.release(pipeline_4bit_batch8);
        const pipeline_8bit_batch = try makePipeline(&objc, device, library, "mlx_affine8_matvec_batch");
        errdefer objc.release(pipeline_8bit_batch);
        const pipeline_bf16_matvec_batch = try makePipeline(&objc, device, library, "bf16_matvec_batch");
        errdefer objc.release(pipeline_bf16_matvec_batch);
        const pipeline_rms_norm_batch = try makePipeline(&objc, device, library, "rms_norm_f32_batch");
        errdefer objc.release(pipeline_rms_norm_batch);
        const pipeline_qk_norm_rope_kv_batch = try makePipeline(&objc, device, library, "qk_norm_rope_kv_write_batch");
        errdefer objc.release(pipeline_qk_norm_rope_kv_batch);
        const pipeline_gqa_attn_batch = try makePipeline(&objc, device, library, "gqa_attention_f16kv_batch");
        errdefer objc.release(pipeline_gqa_attn_batch);
        const pipeline_gqa_attn_batch_d128 = try makePipeline(&objc, device, library, "gqa_attention_f16kv_batch_d128");
        errdefer objc.release(pipeline_gqa_attn_batch_d128);
        const pipeline_micro_dequant_2bit = try makePipeline(&objc, device, library, "micro_dequant_2bit");
        errdefer objc.release(pipeline_micro_dequant_2bit);
        const pipeline_micro_dequant_4bit = try makePipeline(&objc, device, library, "micro_dequant_4bit");
        errdefer objc.release(pipeline_micro_dequant_4bit);
        const pipeline_micro_control_read = try makePipeline(&objc, device, library, "micro_control_read");
        errdefer objc.release(pipeline_micro_control_read);

        return .{
            .allocator = allocator,
            .objc = objc,
            .device = device,
            .command_queue = command_queue,
            .library = library,
            .pipeline_1bit = pipeline_1bit,
            .pipeline_2bit = pipeline_2bit,
            .pipeline_3bit = pipeline_3bit,
            .pipeline_4bit = pipeline_4bit,
            .pipeline_8bit = pipeline_8bit,
            .pipeline_rms_norm = pipeline_rms_norm,
            .pipeline_qk_norm_rope_kv = pipeline_qk_norm_rope_kv,
            .pipeline_gqa_attn = pipeline_gqa_attn,
            .pipeline_gqa_attn_d128 = pipeline_gqa_attn_d128,
            .pipeline_add_residual = pipeline_add_residual,
            .pipeline_copy_f32 = pipeline_copy_f32,
            .pipeline_swiglu = pipeline_swiglu,
            .pipeline_bf16_matvec = pipeline_bf16_matvec,
            .pipeline_1bit_batch = pipeline_1bit_batch,
            .pipeline_2bit_batch4 = pipeline_2bit_batch4,
            .pipeline_2bit_batch8 = pipeline_2bit_batch8,
            .pipeline_3bit_batch = pipeline_3bit_batch,
            .pipeline_4bit_batch4 = pipeline_4bit_batch4,
            .pipeline_4bit_batch8 = pipeline_4bit_batch8,
            .pipeline_8bit_batch = pipeline_8bit_batch,
            .pipeline_bf16_matvec_batch = pipeline_bf16_matvec_batch,
            .pipeline_rms_norm_batch = pipeline_rms_norm_batch,
            .pipeline_qk_norm_rope_kv_batch = pipeline_qk_norm_rope_kv_batch,
            .pipeline_gqa_attn_batch = pipeline_gqa_attn_batch,
            .pipeline_gqa_attn_batch_d128 = pipeline_gqa_attn_batch_d128,
            .pipeline_micro_dequant_2bit = pipeline_micro_dequant_2bit,
            .pipeline_micro_dequant_4bit = pipeline_micro_dequant_4bit,
            .pipeline_micro_control_read = pipeline_micro_control_read,
        };
    }

    pub fn deinit(self: *MetalContext) void {
        self.objc.release(self.pipeline_micro_control_read);
        self.objc.release(self.pipeline_micro_dequant_4bit);
        self.objc.release(self.pipeline_micro_dequant_2bit);
        self.objc.release(self.pipeline_gqa_attn_batch_d128);
        self.objc.release(self.pipeline_gqa_attn_batch);
        self.objc.release(self.pipeline_qk_norm_rope_kv_batch);
        self.objc.release(self.pipeline_rms_norm_batch);
        self.objc.release(self.pipeline_bf16_matvec_batch);
        self.objc.release(self.pipeline_8bit_batch);
        self.objc.release(self.pipeline_4bit_batch8);
        self.objc.release(self.pipeline_4bit_batch4);
        self.objc.release(self.pipeline_3bit_batch);
        self.objc.release(self.pipeline_2bit_batch8);
        self.objc.release(self.pipeline_2bit_batch4);
        self.objc.release(self.pipeline_1bit_batch);
        self.objc.release(self.pipeline_bf16_matvec);
        self.objc.release(self.pipeline_swiglu);
        self.objc.release(self.pipeline_copy_f32);
        self.objc.release(self.pipeline_add_residual);
        self.objc.release(self.pipeline_gqa_attn_d128);
        self.objc.release(self.pipeline_gqa_attn);
        self.objc.release(self.pipeline_qk_norm_rope_kv);
        self.objc.release(self.pipeline_rms_norm);
        self.objc.release(self.pipeline_8bit);
        self.objc.release(self.pipeline_4bit);
        self.objc.release(self.pipeline_3bit);
        self.objc.release(self.pipeline_2bit);
        self.objc.release(self.pipeline_1bit);
        self.objc.release(self.library);
        self.objc.release(self.command_queue);
        self.objc.release(self.device);
        self.objc.close();
        self.* = undefined;
    }

    /// Creates a zero-copy shared Metal buffer wrapping page-aligned unified memory
    /// (e.g. an `mmap`-ed `model.safetensors` region).
    pub fn createSharedBufferNoCopy(self: *MetalContext, ptr: *anyopaque, len: usize) MetalError!*anyopaque {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize, ?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return f(self.device, self.objc.sel_newBufferWithBytesNoCopy, ptr, len, MTLResourceStorageModeShared, null) orelse
            MetalError.BufferCreationFailed;
    }

    /// Allocates a new shared Metal buffer of `len` bytes.
    pub fn createSharedBuffer(self: *MetalContext, len: usize) MetalError!*anyopaque {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, usize, usize) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return f(self.device, self.objc.sel_newBufferWithLength, len, MTLResourceStorageModeShared) orelse
            MetalError.BufferCreationFailed;
    }

    /// Allocates a new shared Metal buffer initialized with `len` bytes copied from `ptr`.
    pub fn createSharedBufferWithBytes(self: *MetalContext, ptr: *const anyopaque, len: usize) MetalError!*anyopaque {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return f(self.device, self.objc.sel_newBufferWithBytes, ptr, len, MTLResourceStorageModeShared) orelse
            MetalError.BufferCreationFailed;
    }

    /// Returns the CPU-accessible pointer for a shared Metal buffer.
    pub fn bufferContents(self: *const MetalContext, buf: *anyopaque) ?*anyopaque {
        return self.objc.msgSendId(buf, self.objc.sel_contents);
    }

    /// Releases a Metal buffer created by this context.
    pub fn releaseBuffer(self: *const MetalContext, buf: *anyopaque) void {
        self.objc.release(buf);
    }

    /// Releases any Objective-C/Metal object (library, pipeline, buffer).
    pub fn releaseObject(self: *const MetalContext, obj: *anyopaque) void {
        self.objc.release(obj);
    }

    /// Compiles an MSL source string into a `MTLLibrary`.
    pub fn compileLibrary(self: *const MetalContext, source: [:0]const u8) MetalError!*anyopaque {
        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const src_ns = self.objc.nsString(source.ptr) orelse return MetalError.ShaderCompilationFailed;
        var err_obj: ?*anyopaque = null;
        const newLibFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, ?*anyopaque, *?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return newLibFn(self.device, self.objc.sel_newLibraryWithSource, src_ns, null, &err_obj) orelse
            MetalError.ShaderCompilationFailed;
    }

    /// Creates a `MTLComputePipelineState` from a compiled library and kernel function name.
    pub fn createPipeline(self: *const MetalContext, library: *anyopaque, name: [*:0]const u8) MetalError!*anyopaque {
        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);
        return makePipeline(&self.objc, self.device, library, name);
    }

    /// Encodes a generic compute dispatch into an active command encoder.
    pub fn encodeDispatch(
        self: *const MetalContext,
        encoder: *anyopaque,
        pipeline: *anyopaque,
        buffers: []const BufferBinding,
        bytes_list: []const BytesBinding,
        grid: MTLSize,
        threadgroup: MTLSize,
    ) void {
        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));

        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, pipeline);
        for (buffers) |b| {
            setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, b.buf, b.offset, b.index);
        }
        for (bytes_list) |b| {
            setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, b.ptr, b.len, b.index);
        }
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, grid, threadgroup);
    }

    /// Begins a single-CommandBuffer compute pass (call `endCommandPass` to commit & wait).
    pub fn beginCommandPass(self: *MetalContext) MetalError!CommandPass {
        const t_begin = if (self.profile_enabled) nowNs() else 0;
        const pool = self.objc.autoreleasePoolPush();
        errdefer self.objc.autoreleasePoolPop(pool);

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse
            return MetalError.CommandBufferCreationFailed;
        const encoder = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse
            return MetalError.CommandEncoderCreationFailed;

        return .{
            .pool = pool,
            .cmd_buf = cmd_buf,
            .encoder = encoder,
            .t_begin_ns = t_begin,
        };
    }

    /// Ends encoding, commits the command buffer, waits for GPU completion, and pops the autorelease pool.
    /// When `self.profile_enabled` is false, performs zero timing calls.
    pub fn endCommandPass(self: *MetalContext, pass: CommandPass) void {
        if (!self.profile_enabled) {
            self.objc.msgSendVoid(pass.encoder, self.objc.sel_endEncoding);
            self.objc.msgSendVoid(pass.cmd_buf, self.objc.sel_commit);
            self.objc.msgSendVoid(pass.cmd_buf, self.objc.sel_waitUntilCompleted);
            self.objc.autoreleasePoolPop(pass.pool);
            return;
        }

        self.objc.msgSendVoid(pass.encoder, self.objc.sel_endEncoding);
        const t_encode_end = nowNs();
        self.objc.msgSendVoid(pass.cmd_buf, self.objc.sel_commit);
        const t_commit_end = nowNs();
        self.objc.msgSendVoid(pass.cmd_buf, self.objc.sel_waitUntilCompleted);
        const t_wait_end = nowNs();

        const gpu_start = self.objc.msgSendF64(pass.cmd_buf, self.objc.sel_GPUStartTime);
        const gpu_end = self.objc.msgSendF64(pass.cmd_buf, self.objc.sel_GPUEndTime);
        const gpu_ms = if (gpu_end >= gpu_start and gpu_start > 0.0)
            (gpu_end - gpu_start) * 1000.0
        else
            0.0;

        self.last_cb_timings = .{
            .cpu_encode_ms = @as(f64, @floatFromInt(t_encode_end -| pass.t_begin_ns)) / 1e6,
            .cpu_submit_ms = @as(f64, @floatFromInt(t_commit_end -| t_encode_end)) / 1e6,
            .cpu_wait_ms = @as(f64, @floatFromInt(t_wait_end -| t_commit_end)) / 1e6,
            .gpu_exec_ms = gpu_ms,
        };

        self.objc.autoreleasePoolPop(pass.pool);
    }

    /// Runs paired Metal GPU microbenchmarks for `group_size = 64` (e.g., `rows=9728, cols=2560`):
    /// (a) fused quantized GEMV, (b) isolated dequant, (c) control read.
    /// Every probe writes a per-row reduction verified on the host (DCE-safe).
    pub fn runMicroBench(
        self: *MetalContext,
        bits: u8,
        rows: u32,
        cols: u32,
        warm: bool,
    ) (MetalError || std.mem.Allocator.Error)!profile.MicroBenchResult {
        if (bits != 2 and bits != 4) return MetalError.UnsupportedBitWidth;
        const group_size: u32 = 64;
        const words_per_row: u32 = if (bits == 4) cols / 8 else cols / 16;
        const groups_per_row: u32 = cols / group_size;

        const w_len = @as(usize, rows) * words_per_row;
        const sb_len = @as(usize, rows) * groups_per_row;

        const w = try self.allocator.alloc(u32, w_len);
        defer self.allocator.free(w);
        const scales = try self.allocator.alloc(u16, sb_len);
        defer self.allocator.free(scales);
        const biases = try self.allocator.alloc(u16, sb_len);
        defer self.allocator.free(biases);
        const x = try self.allocator.alloc(f32, cols);
        defer self.allocator.free(x);

        var prng = std.Random.DefaultPrng.init(0xC0DE_11B0);
        const rand = prng.random();
        for (w) |*v| v.* = rand.int(u32);
        for (scales) |*s| s.* = f32ToBf16((rand.float(f32) * 0.1) + 0.01);
        for (biases) |*b| b.* = f32ToBf16((rand.float(f32) * 0.2) - 0.1);
        for (x) |*v| v.* = (rand.float(f32) * 2.0) - 1.0;

        const w_buf = try self.createSharedBufferWithBytes(w.ptr, w.len * @sizeOf(u32));
        defer self.releaseBuffer(w_buf);
        const s_buf = try self.createSharedBufferWithBytes(scales.ptr, scales.len * @sizeOf(u16));
        defer self.releaseBuffer(s_buf);
        const b_buf = try self.createSharedBufferWithBytes(biases.ptr, biases.len * @sizeOf(u16));
        defer self.releaseBuffer(b_buf);
        const x_buf = try self.createSharedBufferWithBytes(x.ptr, x.len * @sizeOf(f32));
        defer self.releaseBuffer(x_buf);
        const out_buf = try self.createSharedBuffer(@as(usize, rows) * @sizeOf(f32));
        defer self.releaseBuffer(out_buf);

        const prev_prof = self.profile_enabled;
        self.profile_enabled = true;
        defer self.profile_enabled = prev_prof;

        const packed_bytes: u64 = @as(u64, w_len) * @sizeOf(u32) + @as(u64, sb_len) * 2 * @sizeOf(u16);
        const out_bytes: u64 = @as(u64, rows) * @sizeOf(f32);
        const x_bytes: u64 = @as(u64, cols) * @sizeOf(f32);

        const out_ptr: [*]const f32 = @ptrCast(@alignCast(self.bufferContents(out_buf).?));

        // (a) Fused quantized GEMV
        if (warm) {
            try self.dispatchMatVec(bits, w_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, rows, cols);
        }
        try self.dispatchMatVec(bits, w_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, rows, cols);
        const t_fused = self.last_cb_timings;
        var sum_fused: f64 = 0.0;
        var ok_fused = true;
        for (0..rows) |r| {
            const v = out_ptr[r];
            if (!std.math.isFinite(v)) ok_fused = false;
            sum_fused += @as(f64, v);
        }
        const bw_fused = profile.computeBandwidth(packed_bytes + x_bytes + out_bytes, t_fused.gpu_exec_ms);

        // (b) Isolated dequantization
        const deq_pipe = if (bits == 4) self.pipeline_micro_dequant_4bit else self.pipeline_micro_dequant_2bit;
        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));

        const deq_params = MatVecParams{ .rows = rows, .cols = cols };
        const n_deq: usize = if (warm) 2 else 1;
        for (0..n_deq) |_| {
            const pass = try self.beginCommandPass();
            self.objc.msgSendVoidId(pass.encoder, self.objc.sel_setComputePipelineState, deq_pipe);
            setBufFn(pass.encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf, 0, 0);
            setBufFn(pass.encoder, self.objc.sel_setBufferOffsetAtIndex, s_buf, 0, 1);
            setBufFn(pass.encoder, self.objc.sel_setBufferOffsetAtIndex, b_buf, 0, 2);
            setBufFn(pass.encoder, self.objc.sel_setBufferOffsetAtIndex, out_buf, 0, 3);
            setBytesFn(pass.encoder, self.objc.sel_setBytesLengthAtIndex, &deq_params, @sizeOf(MatVecParams), 4);
            dispatchFn(pass.encoder, self.objc.sel_dispatchThreadgroups, .{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            self.endCommandPass(pass);
        }
        const t_deq = self.last_cb_timings;
        var sum_deq: f64 = 0.0;
        var ok_deq = true;
        for (0..rows) |r| {
            const v = out_ptr[r];
            if (!std.math.isFinite(v)) ok_deq = false;
            sum_deq += @as(f64, v);
        }
        const bw_deq = profile.computeBandwidth(packed_bytes + out_bytes, t_deq.gpu_exec_ms);

        // (c) Control read
        const ctrl_params = MatVecBatchParams{
            .rows = rows,
            .cols = words_per_row,
            .group_size = groups_per_row,
            .batch_size = 1,
        };
        const n_ctrl: usize = if (warm) 2 else 1;
        for (0..n_ctrl) |_| {
            const pass = try self.beginCommandPass();
            self.objc.msgSendVoidId(pass.encoder, self.objc.sel_setComputePipelineState, self.pipeline_micro_control_read);
            setBufFn(pass.encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf, 0, 0);
            setBufFn(pass.encoder, self.objc.sel_setBufferOffsetAtIndex, s_buf, 0, 1);
            setBufFn(pass.encoder, self.objc.sel_setBufferOffsetAtIndex, b_buf, 0, 2);
            setBufFn(pass.encoder, self.objc.sel_setBufferOffsetAtIndex, out_buf, 0, 3);
            setBytesFn(pass.encoder, self.objc.sel_setBytesLengthAtIndex, &ctrl_params, @sizeOf(MatVecBatchParams), 4);
            dispatchFn(pass.encoder, self.objc.sel_dispatchThreadgroups, .{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            self.endCommandPass(pass);
        }
        const t_ctrl = self.last_cb_timings;
        var sum_ctrl: f64 = 0.0;
        var ok_ctrl = true;
        for (0..rows) |r| {
            const v = out_ptr[r];
            if (!std.math.isFinite(v)) ok_ctrl = false;
            sum_ctrl += @as(f64, v);
        }
        const bw_ctrl = profile.computeBandwidth(packed_bytes + out_bytes, t_ctrl.gpu_exec_ms);

        return .{
            .bits = bits,
            .group_size = group_size,
            .rows = rows,
            .cols = cols,
            .warm = warm,
            .fused_gemv = .{
                .gpu_exec_ms = t_fused.gpu_exec_ms,
                .cpu_wait_ms = t_fused.cpu_wait_ms,
                .bytes_read = packed_bytes + x_bytes,
                .bytes_written = out_bytes,
                .gb_per_s = bw_fused.gb_per_s,
                .pct_of_m1_peak = bw_fused.pct_of_m1_peak,
                .checksum = sum_fused,
                .verified = ok_fused and sum_fused != 0.0,
            },
            .isolated_dequant = .{
                .gpu_exec_ms = t_deq.gpu_exec_ms,
                .cpu_wait_ms = t_deq.cpu_wait_ms,
                .bytes_read = packed_bytes,
                .bytes_written = out_bytes,
                .gb_per_s = bw_deq.gb_per_s,
                .pct_of_m1_peak = bw_deq.pct_of_m1_peak,
                .checksum = sum_deq,
                .verified = ok_deq and sum_deq != 0.0,
            },
            .control_read = .{
                .gpu_exec_ms = t_ctrl.gpu_exec_ms,
                .cpu_wait_ms = t_ctrl.cpu_wait_ms,
                .bytes_read = packed_bytes,
                .bytes_written = out_bytes,
                .gb_per_s = bw_ctrl.gb_per_s,
                .pct_of_m1_peak = bw_ctrl.pct_of_m1_peak,
                .checksum = sum_ctrl,
                .verified = ok_ctrl and sum_ctrl != 0.0,
            },
        };
    }

    /// Encodes `rms_norm_f32` into an active compute encoder.
    pub fn encodeRmsNorm(
        self: *const MetalContext,
        encoder: *anyopaque,
        x_buf: *anyopaque,
        w_buf: *anyopaque,
        w_off: usize,
        out_buf: *anyopaque,
        n: u32,
        eps: f32,
    ) void {
        if (n == 0) return;
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_rms_norm);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, x_buf, 0, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf, w_off, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, out_buf, 0, 2);

        const params = RmsNormParams{ .n = n, .eps = eps };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(RmsNormParams), 3);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    /// Encodes `qk_norm_rope_kv_write` into an active compute encoder.
    pub fn encodeQkNormRopeKvWrite(
        self: *const MetalContext,
        encoder: *anyopaque,
        q_buf: *anyopaque,
        k_buf: *anyopaque,
        v_buf: *anyopaque,
        q_norm_buf: *anyopaque,
        q_norm_off: usize,
        k_norm_buf: *anyopaque,
        k_norm_off: usize,
        cos_buf: *anyopaque,
        sin_buf: *anyopaque,
        kv_k_buf: *anyopaque,
        kv_v_buf: *anyopaque,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        layer_idx: u32,
        max_seq: u32,
        pos: u32,
        eps: f32,
    ) void {
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_qk_norm_rope_kv);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, q_buf, 0, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, k_buf, 0, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, v_buf, 0, 2);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, q_norm_buf, q_norm_off, 3);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, k_norm_buf, k_norm_off, 4);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, cos_buf, 0, 5);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, sin_buf, 0, 6);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, kv_k_buf, 0, 7);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, kv_v_buf, 0, 8);

        const params = QkNormRopeKvParams{
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .layer_idx = layer_idx,
            .max_seq = max_seq,
            .pos = pos,
            .eps = eps,
        };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(QkNormRopeKvParams), 9);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        dispatchFn(
            encoder,
            self.objc.sel_dispatchThreadgroups,
            .{ .width = n_heads + n_kv_heads, .height = 1, .depth = 1 },
            .{ .width = head_dim, .height = 1, .depth = 1 },
        );
    }

    /// Encodes `gqa_attention_f16kv` into an active compute encoder.
    pub fn encodeGqaAttention(
        self: *const MetalContext,
        encoder: *anyopaque,
        q_buf: *anyopaque,
        kv_k_buf: *anyopaque,
        kv_v_buf: *anyopaque,
        attn_out_buf: *anyopaque,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        layer_idx: u32,
        max_seq: u32,
        seq_len: u32,
        attn_scale: f32,
    ) void {
        const use_d128 = (head_dim == 128);
        const pipeline = if (use_d128) self.pipeline_gqa_attn_d128 else self.pipeline_gqa_attn;
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, pipeline);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, q_buf, 0, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, kv_k_buf, 0, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, kv_v_buf, 0, 2);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, attn_out_buf, 0, 3);

        const params = GqaAttnParams{
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .layer_idx = layer_idx,
            .max_seq = max_seq,
            .seq_len = seq_len,
            .attn_scale = attn_scale,
        };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(GqaAttnParams), 4);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        dispatchFn(
            encoder,
            self.objc.sel_dispatchThreadgroups,
            .{ .width = n_heads, .height = 1, .depth = 1 },
            .{ .width = if (use_d128) 32 else head_dim, .height = 1, .depth = 1 },
        );
    }

    /// Encodes `add_residual_f32` (`hidden[i] += proj[i]`) into an active compute encoder.
    pub fn encodeAddResidual(
        self: *const MetalContext,
        encoder: *anyopaque,
        hidden_buf: *anyopaque,
        proj_buf: *anyopaque,
        n: u32,
    ) void {
        self.encodeAddResidualOffset(encoder, hidden_buf, 0, proj_buf, 0, n);
    }

    /// Encodes `add_residual_f32` with byte offsets into `hidden_buf` and `proj_buf`.
    pub fn encodeAddResidualOffset(
        self: *const MetalContext,
        encoder: *anyopaque,
        hidden_buf: *anyopaque,
        hidden_off_bytes: usize,
        proj_buf: *anyopaque,
        proj_off_bytes: usize,
        n: u32,
    ) void {
        if (n == 0) return;
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_add_residual);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, hidden_buf, hidden_off_bytes, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, proj_buf, proj_off_bytes, 1);

        const params = ElemParams{ .n = n };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(ElemParams), 2);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const tg_size: usize = 256;
        const n_tg: usize = (@as(usize, n) + tg_size - 1) / tg_size;
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, .{ .width = n_tg, .height = 1, .depth = 1 }, .{ .width = tg_size, .height = 1, .depth = 1 });
    }

    /// Encodes `copy_f32` (`dst[i] = src[i]`) with byte offsets into an active compute encoder.
    pub fn encodeCopyF32Offset(
        self: *const MetalContext,
        encoder: *anyopaque,
        dst_buf: *anyopaque,
        dst_off_bytes: usize,
        src_buf: *anyopaque,
        src_off_bytes: usize,
        n: u32,
    ) void {
        if (n == 0) return;
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_copy_f32);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, dst_buf, dst_off_bytes, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, src_buf, src_off_bytes, 1);

        const params = ElemParams{ .n = n };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(ElemParams), 2);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const tg_size: usize = 256;
        const n_tg: usize = (@as(usize, n) + tg_size - 1) / tg_size;
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, .{ .width = n_tg, .height = 1, .depth = 1 }, .{ .width = tg_size, .height = 1, .depth = 1 });
    }

    /// Encodes `swiglu_f32` (`gate[i] = silu(gate[i]) * up[i]`) into an active compute encoder.
    pub fn encodeSwiglu(
        self: *const MetalContext,
        encoder: *anyopaque,
        gate_buf: *anyopaque,
        up_buf: *anyopaque,
        n: u32,
    ) void {
        if (n == 0) return;
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_swiglu);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, gate_buf, 0, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, up_buf, 0, 1);

        const params = ElemParams{ .n = n };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(ElemParams), 2);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const tg_size: usize = 256;
        const n_tg: usize = (@as(usize, n) + tg_size - 1) / tg_size;
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, .{ .width = n_tg, .height = 1, .depth = 1 }, .{ .width = tg_size, .height = 1, .depth = 1 });
    }

    /// Encodes `bf16_matvec` into an active compute encoder.
    pub fn encodeBf16MatVec(
        self: *const MetalContext,
        encoder: *anyopaque,
        w_buf: *anyopaque,
        w_off: usize,
        x_buf: *anyopaque,
        out_buf: *anyopaque,
        rows: u32,
        cols: u32,
    ) void {
        if (rows == 0 or cols == 0) return;
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_bf16_matvec);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf, w_off, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, x_buf, 0, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, out_buf, 0, 2);

        const params = MatVecParams{ .rows = rows, .cols = cols };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(MatVecParams), 3);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, .{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    }

    /// Encodes a single `mlx_affine{4,8}_matvec` dispatch into an active `MTLComputeCommandEncoder`.
    pub fn encodeMatVec(
        self: *const MetalContext,
        encoder: *anyopaque,
        bits: u8,
        w_buf: *anyopaque,
        w_off: usize,
        s_buf: *anyopaque,
        s_off: usize,
        b_buf: *anyopaque,
        b_off: usize,
        x_buf: *anyopaque,
        out_buf: *anyopaque,
        rows: u32,
        cols: u32,
    ) MetalError!void {
        if (rows == 0 or cols == 0) return;

        const pipeline = switch (bits) {
            1 => self.pipeline_1bit,
            2 => self.pipeline_2bit,
            3 => self.pipeline_3bit,
            4 => self.pipeline_4bit,
            8 => self.pipeline_8bit,
            else => return MetalError.UnsupportedBitWidth,
        };

        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, pipeline);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf, w_off, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, s_buf, s_off, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, b_buf, b_off, 2);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, x_buf, 0, 3);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, out_buf, 0, 4);

        const params = MatVecParams{ .rows = rows, .cols = cols };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(MatVecParams), 5);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const grid_w: usize = if (bits == 2) (@as(usize, rows) + 3) / 4 else rows;
        const grid = MTLSize{ .width = grid_w, .height = 1, .depth = 1 };
        const tg = MTLSize{ .width = 32, .height = 1, .depth = 1 };
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, grid, tg);
    }

    /// Encodes `mlx_affine{1,2,3,4,8}_matvec_batch` (`B ∈ 1..8`) into an active compute encoder.
    pub fn encodeMatVecBatch(
        self: *const MetalContext,
        encoder: *anyopaque,
        bits: u8,
        w_buf: *anyopaque,
        w_off: usize,
        s_buf: *anyopaque,
        s_off: usize,
        b_buf: *anyopaque,
        b_off: usize,
        x_buf: *anyopaque,
        out_buf: *anyopaque,
        rows: u32,
        cols: u32,
        batch_size: u32,
    ) MetalError!void {
        if (rows == 0 or cols == 0 or batch_size == 0) return;
        std.debug.assert(batch_size >= 1 and batch_size <= 8);

        const is_multi_row = (bits == 2 or bits == 4) and batch_size <= 4;
        const pipeline = switch (bits) {
            1 => self.pipeline_1bit_batch,
            2 => if (batch_size <= 4) self.pipeline_2bit_batch4 else self.pipeline_2bit_batch8,
            3 => self.pipeline_3bit_batch,
            4 => if (batch_size <= 4) self.pipeline_4bit_batch4 else self.pipeline_4bit_batch8,
            8 => self.pipeline_8bit_batch,
            else => return MetalError.UnsupportedBitWidth,
        };

        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, pipeline);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf, w_off, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, s_buf, s_off, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, b_buf, b_off, 2);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, x_buf, 0, 3);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, out_buf, 0, 4);

        const params = MatVecBatchParams{ .rows = rows, .cols = cols, .group_size = 64, .batch_size = batch_size };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(MatVecBatchParams), 5);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const grid_w: usize = if (is_multi_row) (@as(usize, rows) + 15) / 16 else rows;
        const tg_w: usize = if (is_multi_row) 128 else 32;
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, .{ .width = grid_w, .height = 1, .depth = 1 }, .{ .width = tg_w, .height = 1, .depth = 1 });
    }

    /// Encodes `bf16_matvec_batch` (`B ∈ 1..8`) into an active compute encoder.
    pub fn encodeBf16MatVecBatch(
        self: *const MetalContext,
        encoder: *anyopaque,
        w_buf: *anyopaque,
        w_off: usize,
        x_buf: *anyopaque,
        out_buf: *anyopaque,
        rows: u32,
        cols: u32,
        batch_size: u32,
    ) void {
        if (rows == 0 or cols == 0 or batch_size == 0) return;
        std.debug.assert(batch_size >= 1 and batch_size <= 8);
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_bf16_matvec_batch);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf, w_off, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, x_buf, 0, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, out_buf, 0, 2);

        const params = MatVecBatchParams{ .rows = rows, .cols = cols, .group_size = 64, .batch_size = batch_size };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(MatVecBatchParams), 3);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, .{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    }

    /// Encodes `rms_norm_f32_batch` (`B ∈ 1..8`) into an active compute encoder.
    pub fn encodeRmsNormBatch(
        self: *const MetalContext,
        encoder: *anyopaque,
        x_buf: *anyopaque,
        w_buf: *anyopaque,
        w_off: usize,
        out_buf: *anyopaque,
        n: u32,
        batch_size: u32,
        eps: f32,
    ) void {
        if (n == 0 or batch_size == 0) return;
        std.debug.assert(batch_size >= 1 and batch_size <= 8);
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_rms_norm_batch);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, x_buf, 0, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf, w_off, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, out_buf, 0, 2);

        const params = RmsNormBatchParams{ .n = n, .batch_size = batch_size, .eps = eps };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(RmsNormBatchParams), 3);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, .{ .width = batch_size, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    /// Encodes `qk_norm_rope_kv_write_batch` (`B ∈ 1..8`) into an active compute encoder.
    pub fn encodeQkNormRopeKvWriteBatch(
        self: *const MetalContext,
        encoder: *anyopaque,
        q_buf: *anyopaque,
        k_buf: *anyopaque,
        v_buf: *anyopaque,
        q_norm_buf: *anyopaque,
        q_norm_off: usize,
        k_norm_buf: *anyopaque,
        k_norm_off: usize,
        cos_buf: *anyopaque,
        sin_buf: *anyopaque,
        kv_k_buf: *anyopaque,
        kv_v_buf: *anyopaque,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        layer_idx: u32,
        max_seq: u32,
        batch_size: u32,
        kv_slot_stride: u32,
        pos_arr: [8]u32,
        eps: f32,
    ) void {
        if (batch_size == 0) return;
        std.debug.assert(batch_size >= 1 and batch_size <= 8);
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_qk_norm_rope_kv_batch);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, q_buf, 0, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, k_buf, 0, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, v_buf, 0, 2);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, q_norm_buf, q_norm_off, 3);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, k_norm_buf, k_norm_off, 4);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, cos_buf, 0, 5);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, sin_buf, 0, 6);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, kv_k_buf, 0, 7);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, kv_v_buf, 0, 8);

        const params = QkNormRopeKvBatchParams{
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .layer_idx = layer_idx,
            .max_seq = max_seq,
            .batch_size = batch_size,
            .kv_slot_stride = kv_slot_stride,
            .eps = eps,
            .pos = pos_arr,
        };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(QkNormRopeKvBatchParams), 9);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        dispatchFn(
            encoder,
            self.objc.sel_dispatchThreadgroups,
            .{ .width = @as(usize, batch_size) * @as(usize, n_heads + n_kv_heads), .height = 1, .depth = 1 },
            .{ .width = head_dim, .height = 1, .depth = 1 },
        );
    }

    /// Encodes `gqa_attention_f16kv_batch` (`B ∈ 1..8`) into an active compute encoder.
    pub fn encodeGqaAttentionBatch(
        self: *const MetalContext,
        encoder: *anyopaque,
        q_buf: *anyopaque,
        kv_k_buf: *anyopaque,
        kv_v_buf: *anyopaque,
        attn_out_buf: *anyopaque,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        layer_idx: u32,
        max_seq: u32,
        batch_size: u32,
        kv_slot_stride: u32,
        seq_len_arr: [8]u32,
        attn_scale: f32,
    ) void {
        if (batch_size == 0) return;
        std.debug.assert(batch_size >= 1 and batch_size <= 8);
        const use_d128 = (head_dim == 128) and ((kv_slot_stride & 3) == 0);
        const pipeline = if (use_d128) self.pipeline_gqa_attn_batch_d128 else self.pipeline_gqa_attn_batch;
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, pipeline);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, q_buf, 0, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, kv_k_buf, 0, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, kv_v_buf, 0, 2);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, attn_out_buf, 0, 3);

        const params = GqaAttnBatchParams{
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .layer_idx = layer_idx,
            .max_seq = max_seq,
            .batch_size = batch_size,
            .kv_slot_stride = kv_slot_stride,
            .attn_scale = attn_scale,
            .seq_len = seq_len_arr,
        };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(GqaAttnBatchParams), 4);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        dispatchFn(
            encoder,
            self.objc.sel_dispatchThreadgroups,
            .{ .width = @as(usize, batch_size) * @as(usize, n_heads), .height = 1, .depth = 1 },
            .{ .width = if (use_d128) 32 else head_dim, .height = 1, .depth = 1 },
        );
    }

    /// Dispatches a single `mlx_affine{1,2,3,4,8}_matvec_batch` kernel and waits for completion.
    pub fn dispatchMatVecBatch(
        self: *MetalContext,
        bits: u8,
        w_buf: *anyopaque,
        w_off: usize,
        s_buf: *anyopaque,
        s_off: usize,
        b_buf: *anyopaque,
        b_off: usize,
        x_buf: *anyopaque,
        out_buf: *anyopaque,
        rows: u32,
        cols: u32,
        batch_size: u32,
    ) MetalError!void {
        if (rows == 0 or cols == 0 or batch_size == 0) return;
        std.debug.assert(batch_size >= 1 and batch_size <= 8);

        const pass = try self.beginCommandPass();
        try self.encodeMatVecBatch(pass.encoder, bits, w_buf, w_off, s_buf, s_off, b_buf, b_off, x_buf, out_buf, rows, cols, batch_size);
        self.endCommandPass(pass);
    }

    /// Dispatches a single `mlx_affine{4,8}_matvec` kernel and waits for completion.
    pub fn dispatchMatVec(
        self: *MetalContext,
        bits: u8,
        w_buf: *anyopaque,
        w_off: usize,
        s_buf: *anyopaque,
        s_off: usize,
        b_buf: *anyopaque,
        b_off: usize,
        x_buf: *anyopaque,
        out_buf: *anyopaque,
        rows: u32,
        cols: u32,
    ) MetalError!void {
        if (rows == 0 or cols == 0) return;

        const pass = try self.beginCommandPass();
        defer self.endCommandPass(pass);
        try self.encodeMatVec(pass.encoder, bits, w_buf, w_off, s_buf, s_off, b_buf, b_off, x_buf, out_buf, rows, cols);
    }
    /// Dispatches 2 `mlx_affine{4,8}_matvec` kernels sharing the same input `x_buf` in a single
    /// `MTLCommandBuffer` (1 GPU sync instead of 2).
    pub fn dispatchMatVec2(
        self: *MetalContext,
        bits: u8,
        w_buf: *anyopaque,
        w0_off: usize,
        s0_off: usize,
        b0_off: usize,
        out0_buf: *anyopaque,
        rows0: u32,
        w1_off: usize,
        s1_off: usize,
        b1_off: usize,
        out1_buf: *anyopaque,
        rows1: u32,
        x_buf: *anyopaque,
        cols: u32,
    ) MetalError!void {
        if (cols == 0) return;

        const pass = try self.beginCommandPass();
        defer self.endCommandPass(pass);
        try self.encodeMatVec(pass.encoder, bits, w_buf, w0_off, w_buf, s0_off, w_buf, b0_off, x_buf, out0_buf, rows0, cols);
        try self.encodeMatVec(pass.encoder, bits, w_buf, w1_off, w_buf, s1_off, w_buf, b1_off, x_buf, out1_buf, rows1, cols);
    }

    /// Dispatches 3 `mlx_affine{4,8}_matvec` kernels sharing the same input `x_buf` in a single
    /// `MTLCommandBuffer` (1 GPU sync instead of 3).
    pub fn dispatchMatVec3(
        self: *MetalContext,
        bits: u8,
        w_buf: *anyopaque,
        w0_off: usize,
        s0_off: usize,
        b0_off: usize,
        out0_buf: *anyopaque,
        rows0: u32,
        w1_off: usize,
        s1_off: usize,
        b1_off: usize,
        out1_buf: *anyopaque,
        rows1: u32,
        w2_off: usize,
        s2_off: usize,
        b2_off: usize,
        out2_buf: *anyopaque,
        rows2: u32,
        x_buf: *anyopaque,
        cols: u32,
    ) MetalError!void {
        if (cols == 0) return;

        const pass = try self.beginCommandPass();
        defer self.endCommandPass(pass);
        try self.encodeMatVec(pass.encoder, bits, w_buf, w0_off, w_buf, s0_off, w_buf, b0_off, x_buf, out0_buf, rows0, cols);
        try self.encodeMatVec(pass.encoder, bits, w_buf, w1_off, w_buf, s1_off, w_buf, b1_off, x_buf, out1_buf, rows1, cols);
        try self.encodeMatVec(pass.encoder, bits, w_buf, w2_off, w_buf, s2_off, w_buf, b2_off, x_buf, out2_buf, rows2, cols);
    }
} else struct {
    profile_enabled: bool = false,
    last_cb_timings: profile.SingleCbTimings = .{},

    pub fn init(_: std.mem.Allocator) MetalError!MetalContext {
        return MetalError.MetalUnavailable;
    }

    pub fn runMicroBench(_: *MetalContext, _: u8, _: u32, _: u32, _: bool) (MetalError || std.mem.Allocator.Error)!profile.MicroBenchResult {
        return MetalError.MetalUnavailable;
    }

    pub fn deinit(_: *MetalContext) void {}

    pub fn createSharedBufferNoCopy(_: *MetalContext, _: *anyopaque, _: usize) MetalError!*anyopaque {
        return MetalError.MetalUnavailable;
    }

    pub fn createSharedBuffer(_: *MetalContext, _: usize) MetalError!*anyopaque {
        return MetalError.MetalUnavailable;
    }

    pub fn createSharedBufferWithBytes(_: *MetalContext, _: *const anyopaque, _: usize) MetalError!*anyopaque {
        return MetalError.MetalUnavailable;
    }

    pub fn bufferContents(_: *const MetalContext, _: *anyopaque) ?*anyopaque {
        return null;
    }

    pub fn releaseBuffer(_: *const MetalContext, _: *anyopaque) void {}

    pub fn releaseObject(_: *const MetalContext, _: *anyopaque) void {}

    pub fn compileLibrary(_: *const MetalContext, _: [:0]const u8) MetalError!*anyopaque {
        return MetalError.MetalUnavailable;
    }

    pub fn createPipeline(_: *const MetalContext, _: *anyopaque, _: [*:0]const u8) MetalError!*anyopaque {
        return MetalError.MetalUnavailable;
    }

    pub fn encodeDispatch(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: []const BufferBinding, _: []const BytesBinding, _: MTLSize, _: MTLSize) void {}

    pub fn beginCommandPass(_: *MetalContext) MetalError!CommandPass {
        return MetalError.MetalUnavailable;
    }

    pub fn endCommandPass(_: *MetalContext, _: CommandPass) void {}

    pub fn encodeMatVec(_: *const MetalContext, _: *anyopaque, _: u8, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: *anyopaque, _: *anyopaque, _: u32, _: u32) MetalError!void {
        return MetalError.MetalUnavailable;
    }

    pub fn encodeRmsNorm(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: usize, _: *anyopaque, _: u32, _: f32) void {}

    pub fn encodeQkNormRopeKvWrite(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: f32) void {}

    pub fn encodeGqaAttention(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: f32) void {}

    pub fn encodeAddResidual(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: u32) void {}

    pub fn encodeAddResidualOffset(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: u32) void {}

    pub fn encodeCopyF32Offset(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: u32) void {}

    pub fn encodeSwiglu(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: u32) void {}

    pub fn encodeBf16MatVec(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: usize, _: *anyopaque, _: *anyopaque, _: u32, _: u32) void {}

    pub fn encodeMatVecBatch(_: *const MetalContext, _: *anyopaque, _: u8, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: *anyopaque, _: *anyopaque, _: u32, _: u32, _: u32) MetalError!void {
        return MetalError.MetalUnavailable;
    }

    pub fn encodeBf16MatVecBatch(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: usize, _: *anyopaque, _: *anyopaque, _: u32, _: u32, _: u32) void {}

    pub fn encodeRmsNormBatch(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: usize, _: *anyopaque, _: u32, _: u32, _: f32) void {}

    pub fn encodeQkNormRopeKvWriteBatch(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: [8]u32, _: f32) void {}

    pub fn encodeGqaAttentionBatch(_: *const MetalContext, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: *anyopaque, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: [8]u32, _: f32) void {}

    pub fn dispatchMatVecBatch(_: *MetalContext, _: u8, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: *anyopaque, _: usize, _: *anyopaque, _: *anyopaque, _: u32, _: u32, _: u32) MetalError!void {
        return MetalError.MetalUnavailable;
    }

    pub fn dispatchMatVec(
        _: *MetalContext,
        _: u8,
        _: *anyopaque,
        _: usize,
        _: *anyopaque,
        _: usize,
        _: *anyopaque,
        _: usize,
        _: *anyopaque,
        _: *anyopaque,
        _: u32,
        _: u32,
    ) MetalError!void {
        return MetalError.MetalUnavailable;
    }

    pub fn dispatchMatVec2(
        _: *MetalContext,
        _: u8,
        _: *anyopaque,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: *anyopaque,
        _: u32,
    ) MetalError!void {
        return MetalError.MetalUnavailable;
    }

    pub fn dispatchMatVec3(
        _: *MetalContext,
        _: u8,
        _: *anyopaque,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: *anyopaque,
        _: u32,
    ) MetalError!void {
        return MetalError.MetalUnavailable;
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    return @truncate(bits >> 16);
}

fn bf16ToF32(val: u16) f32 {
    return @bitCast(@as(u32, val) << 16);
}

fn cpuRefAffineMatVec(
    bits: u8,
    weights: []const u32,
    scales: []const u16,
    biases: []const u16,
    x: []const f32,
    out: []f32,
    rows: usize,
    cols: usize,
) void {
    const group_size: usize = 64;
    const groups_per_row = (cols + group_size - 1) / group_size;

    if (bits == 3) {
        const w_bytes: [*]const u8 = @ptrCast(weights.ptr);
        const triples_per_row = (cols + 7) / 8;
        const bytes_per_row = triples_per_row * 3;
        for (0..rows) |r| {
            var acc: f32 = 0.0;
            const row_b = w_bytes + r * bytes_per_row;
            for (0..cols) |c| {
                const t_idx = c / 8;
                const k: u5 = @intCast(c % 8);
                const bp = row_b + t_idx * 3;
                const v: u32 = @as(u32, bp[0]) | (@as(u32, bp[1]) << 8) | (@as(u32, bp[2]) << 16);
                const q: f32 = @floatFromInt((v >> (k * 3)) & 0x7);
                const g = c / group_size;
                const scale = bf16ToF32(scales[r * groups_per_row + g]);
                const bias = bf16ToF32(biases[r * groups_per_row + g]);
                acc += (q * scale + bias) * x[c];
            }
            out[r] = acc;
        }
        return;
    }

    const vals_per_word: usize = switch (bits) {
        1 => 32,
        2 => 16,
        4 => 8,
        else => 4,
    };
    const words_per_row = (cols + vals_per_word - 1) / vals_per_word;
    const mask: u32 = switch (bits) {
        1 => 0x1,
        2 => 0x3,
        4 => 0xF,
        else => 0xFF,
    };

    for (0..rows) |r| {
        var acc: f32 = 0.0;
        for (0..cols) |c| {
            const w = weights[r * words_per_row + (c / vals_per_word)];
            const shift: u5 = @intCast((c % vals_per_word) * @as(usize, bits));
            const q: f32 = @floatFromInt((w >> shift) & mask);
            const g = c / group_size;
            const scale = bf16ToF32(scales[r * groups_per_row + g]);
            const bias = bf16ToF32(biases[r * groups_per_row + g]);
            acc += (q * scale + bias) * x[c];
        }
        out[r] = acc;
    }
}

test "metal: mlx_affine4_matvec and mlx_affine8_matvec parity vs CPU" {
    if (builtin.os.tag != .macos) {
        try std.testing.expectError(MetalError.MetalUnavailable, MetalContext.init(std.testing.allocator));
        return;
    }

    const allocator = std.testing.allocator;
    var ctx = try MetalContext.init(allocator);
    defer ctx.deinit();

    const rows: usize = 256;
    const cols: usize = 256;
    const group_size: usize = 64;
    const groups_per_row = cols / group_size;

    var prng = std.Random.DefaultPrng.init(0x5A17_0008);
    const rand = prng.random();

    // Shared input vector x
    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    for (x) |*v| v.* = (rand.float(f32) * 2.0) - 1.0;

    // Shared scales & biases (BF16)
    const scales = try allocator.alloc(u16, rows * groups_per_row);
    defer allocator.free(scales);
    const biases = try allocator.alloc(u16, rows * groups_per_row);
    defer allocator.free(biases);
    for (scales) |*s| s.* = f32ToBf16((rand.float(f32) * 0.2) + 0.01);
    for (biases) |*b| b.* = f32ToBf16((rand.float(f32) * 0.4) - 0.2);

    const x_buf = try ctx.createSharedBufferWithBytes(x.ptr, x.len * @sizeOf(f32));
    defer ctx.releaseBuffer(x_buf);
    const s_buf = try ctx.createSharedBufferWithBytes(scales.ptr, scales.len * @sizeOf(u16));
    defer ctx.releaseBuffer(s_buf);
    const b_buf = try ctx.createSharedBufferWithBytes(biases.ptr, biases.len * @sizeOf(u16));
    defer ctx.releaseBuffer(b_buf);
    const out_buf = try ctx.createSharedBuffer(rows * @sizeOf(f32));
    defer ctx.releaseBuffer(out_buf);

    const cpu_out = try allocator.alloc(f32, rows);
    defer allocator.free(cpu_out);

    // --- 1-bit test ---
    {
        const words_per_row = cols / 32;
        const w1 = try allocator.alloc(u32, rows * words_per_row);
        defer allocator.free(w1);
        for (w1) |*w| w.* = rand.int(u32);

        const w1_buf = try ctx.createSharedBufferWithBytes(w1.ptr, w1.len * @sizeOf(u32));
        defer ctx.releaseBuffer(w1_buf);

        try ctx.dispatchMatVec(1, w1_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols));
        cpuRefAffineMatVec(1, w1, scales, biases, x, cpu_out, rows, cols);

        const gpu_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));
        var max_diff: f32 = 0.0;
        for (0..rows) |r| {
            const diff = @abs(gpu_ptr[r] - cpu_out[r]);
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff < 1e-4);
    }

    // --- 2-bit test ---
    {
        const words_per_row = cols / 16;
        const w2 = try allocator.alloc(u32, rows * words_per_row);
        defer allocator.free(w2);
        for (w2) |*w| w.* = rand.int(u32);

        const w2_buf = try ctx.createSharedBufferWithBytes(w2.ptr, w2.len * @sizeOf(u32));
        defer ctx.releaseBuffer(w2_buf);

        try ctx.dispatchMatVec(2, w2_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols));
        cpuRefAffineMatVec(2, w2, scales, biases, x, cpu_out, rows, cols);

        const gpu_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));
        var max_diff: f32 = 0.0;
        for (0..rows) |r| {
            const diff = @abs(gpu_ptr[r] - cpu_out[r]);
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff < 1e-4);
    }

    // --- 3-bit test ---
    {
        const words_per_row = (cols * 3) / 32;
        const w3 = try allocator.alloc(u32, rows * words_per_row);
        defer allocator.free(w3);
        for (w3) |*w| w.* = rand.int(u32);

        const w3_buf = try ctx.createSharedBufferWithBytes(w3.ptr, w3.len * @sizeOf(u32));
        defer ctx.releaseBuffer(w3_buf);

        try ctx.dispatchMatVec(3, w3_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols));
        cpuRefAffineMatVec(3, w3, scales, biases, x, cpu_out, rows, cols);

        const gpu_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));
        var max_diff: f32 = 0.0;
        for (0..rows) |r| {
            const diff = @abs(gpu_ptr[r] - cpu_out[r]);
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff < 1e-4);
    }

    // --- 4-bit test ---
    {
        const words_per_row = cols / 8;
        const w4 = try allocator.alloc(u32, rows * words_per_row);
        defer allocator.free(w4);
        for (w4) |*w| w.* = rand.int(u32);

        const w4_buf = try ctx.createSharedBufferWithBytes(w4.ptr, w4.len * @sizeOf(u32));
        defer ctx.releaseBuffer(w4_buf);

        try ctx.dispatchMatVec(4, w4_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols));
        cpuRefAffineMatVec(4, w4, scales, biases, x, cpu_out, rows, cols);

        const gpu_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));
        var max_diff: f32 = 0.0;
        for (0..rows) |r| {
            const diff = @abs(gpu_ptr[r] - cpu_out[r]);
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff < 1e-4);
    }

    // --- 8-bit test ---
    {
        const scales8 = try allocator.alloc(u16, rows * groups_per_row);
        defer allocator.free(scales8);
        for (scales8) |*s| s.* = f32ToBf16((rand.float(f32) * 0.01) + 0.001);
        const s8_buf = try ctx.createSharedBufferWithBytes(scales8.ptr, scales8.len * @sizeOf(u16));
        defer ctx.releaseBuffer(s8_buf);

        const words_per_row = cols / 4;
        const w8 = try allocator.alloc(u32, rows * words_per_row);
        defer allocator.free(w8);
        for (w8) |*w| w.* = rand.int(u32);

        const w8_buf = try ctx.createSharedBufferWithBytes(w8.ptr, w8.len * @sizeOf(u32));
        defer ctx.releaseBuffer(w8_buf);

        try ctx.dispatchMatVec(8, w8_buf, 0, s8_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols));
        cpuRefAffineMatVec(8, w8, scales8, biases, x, cpu_out, rows, cols);

        const gpu_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));
        var max_diff: f32 = 0.0;
        for (0..rows) |r| {
            const diff = @abs(gpu_ptr[r] - cpu_out[r]);
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff < 1e-4);
    }
}

test "metal: mlx_affine2_matvec_batch and mlx_affine4_matvec_batch (B=8) parity vs CPU" {
    if (builtin.os.tag != .macos) {
        try std.testing.expectError(MetalError.MetalUnavailable, MetalContext.init(std.testing.allocator));
        return;
    }

    const allocator = std.testing.allocator;
    var ctx = try MetalContext.init(allocator);
    defer ctx.deinit();

    const batch_size: usize = 8;
    const rows: usize = 256;
    const cols: usize = 256;
    const group_size: usize = 64;
    const groups_per_row = cols / group_size;

    var prng = std.Random.DefaultPrng.init(0xBA7C_0004);
    const rand = prng.random();

    const x = try allocator.alloc(f32, batch_size * cols);
    defer allocator.free(x);
    for (x) |*v| v.* = (rand.float(f32) * 2.0) - 1.0;

    const scales = try allocator.alloc(u16, rows * groups_per_row);
    defer allocator.free(scales);
    const biases = try allocator.alloc(u16, rows * groups_per_row);
    defer allocator.free(biases);
    for (scales) |*s| s.* = f32ToBf16((rand.float(f32) * 0.2) + 0.01);
    for (biases) |*b| b.* = f32ToBf16((rand.float(f32) * 0.4) - 0.2);

    const x_buf = try ctx.createSharedBufferWithBytes(x.ptr, x.len * @sizeOf(f32));
    defer ctx.releaseBuffer(x_buf);
    const s_buf = try ctx.createSharedBufferWithBytes(scales.ptr, scales.len * @sizeOf(u16));
    defer ctx.releaseBuffer(s_buf);
    const b_buf = try ctx.createSharedBufferWithBytes(biases.ptr, biases.len * @sizeOf(u16));
    defer ctx.releaseBuffer(b_buf);
    const out_buf = try ctx.createSharedBuffer(batch_size * rows * @sizeOf(f32));
    defer ctx.releaseBuffer(out_buf);

    const cpu_out = try allocator.alloc(f32, rows);
    defer allocator.free(cpu_out);

    // --- 2-bit batch test ---
    {
        const words_per_row = cols / 16;
        const w2 = try allocator.alloc(u32, rows * words_per_row);
        defer allocator.free(w2);
        for (w2) |*w| w.* = rand.int(u32);

        const w2_buf = try ctx.createSharedBufferWithBytes(w2.ptr, w2.len * @sizeOf(u32));
        defer ctx.releaseBuffer(w2_buf);

        try ctx.dispatchMatVecBatch(2, w2_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols), @intCast(batch_size));

        const gpu_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));
        var max_diff: f32 = 0.0;
        for (0..batch_size) |b| {
            cpuRefAffineMatVec(2, w2, scales, biases, x[b * cols ..][0..cols], cpu_out, rows, cols);
            for (0..rows) |r| {
                const diff = @abs(gpu_ptr[b * rows + r] - cpu_out[r]);
                if (diff > max_diff) max_diff = diff;
            }
        }
        try std.testing.expect(max_diff < 1e-4);
    }

    // --- 4-bit batch test ---
    {
        const words_per_row = cols / 8;
        const w4 = try allocator.alloc(u32, rows * words_per_row);
        defer allocator.free(w4);
        for (w4) |*w| w.* = rand.int(u32);

        const w4_buf = try ctx.createSharedBufferWithBytes(w4.ptr, w4.len * @sizeOf(u32));
        defer ctx.releaseBuffer(w4_buf);

        try ctx.dispatchMatVecBatch(4, w4_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols), @intCast(batch_size));

        const gpu_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));
        var max_diff: f32 = 0.0;
        for (0..batch_size) |b| {
            cpuRefAffineMatVec(4, w4, scales, biases, x[b * cols ..][0..cols], cpu_out, rows, cols);
            for (0..rows) |r| {
                const diff = @abs(gpu_ptr[b * rows + r] - cpu_out[r]);
                if (diff > max_diff) max_diff = diff;
            }
        }
        try std.testing.expect(max_diff < 1e-4);
    }
}

test "metal: bf16_matvec_batch parity (B=1..8, two geometries, §4 p.5)" {
    if (builtin.os.tag != .macos) {
        try std.testing.expectError(MetalError.MetalUnavailable, MetalContext.init(std.testing.allocator));
        return;
    }

    const allocator = std.testing.allocator;
    var ctx = try MetalContext.init(allocator);
    defer ctx.deinit();

    const Geometry = struct { rows: usize, cols: usize };
    const geometries = [_]Geometry{
        .{ .rows = 1024, .cols = 2560 },
        .{ .rows = 1023, .cols = 2559 },
    };

    const base_seed: u64 = 11001;
    const weight_seed: u64 = 22002;
    const sentinel_val: f32 = -123456.75;
    const sentinel_tail: usize = 64;

    for (geometries) |geom| {
        const rows = geom.rows;
        const cols = geom.cols;

        // Generate BF16 weights from U[-1, 1] with weight_seed = 22002
        var w_prng = std.Random.DefaultPrng.init(weight_seed);
        const w_rand = w_prng.random();
        const w_bf16 = try allocator.alloc(u16, rows * cols);
        defer allocator.free(w_bf16);
        for (w_bf16) |*w| {
            const v = (w_rand.float(f32) * 2.0) - 1.0;
            w.* = f32ToBf16(v);
        }
        const w_buf = try ctx.createSharedBufferWithBytes(w_bf16.ptr, w_bf16.len * @sizeOf(u16));
        defer ctx.releaseBuffer(w_buf);

        // Generate 8 independent inputs x[b] from U[-1, 1] with seed_b = base_seed + b
        const x_all = try allocator.alloc(f32, 8 * cols);
        defer allocator.free(x_all);
        for (0..8) |b| {
            var x_prng = std.Random.DefaultPrng.init(base_seed + b);
            const x_rand = x_prng.random();
            for (0..cols) |c| {
                x_all[b * cols + c] = (x_rand.float(f32) * 2.0) - 1.0;
            }
        }

        // Verify pairwise |cos(x[b], x[b'])| <= 0.5 for all b != b'
        for (0..8) |b1| {
            for ((b1 + 1)..8) |b2| {
                var dot: f64 = 0.0;
                var n1: f64 = 0.0;
                var n2: f64 = 0.0;
                for (0..cols) |c| {
                    const a: f64 = x_all[b1 * cols + c];
                    const d: f64 = x_all[b2 * cols + c];
                    dot += a * d;
                    n1 += a * a;
                    n2 += d * d;
                }
                const cos_val = dot / (@sqrt(n1) * @sqrt(n2));
                try std.testing.expect(@abs(cos_val) <= 0.5);
            }
        }

        // Compute independent CPU f32 oracle for all 8 slots (with BF16-rounded weights)
        const oracle_all = try allocator.alloc(f32, 8 * rows);
        defer allocator.free(oracle_all);
        for (0..8) |b| {
            const x_slot = x_all[b * cols ..][0..cols];
            for (0..rows) |r| {
                var acc: f32 = 0.0;
                const w_row = w_bf16[r * cols ..][0..cols];
                for (0..cols) |c| {
                    acc += bf16ToF32(w_row[c]) * x_slot[c];
                }
                oracle_all[b * rows + r] = acc;
            }
        }

        const x_buf = try ctx.createSharedBufferWithBytes(x_all.ptr, x_all.len * @sizeOf(f32));
        defer ctx.releaseBuffer(x_buf);

        const out_cap = 8 * rows + sentinel_tail;
        const out_buf = try ctx.createSharedBuffer(out_cap * @sizeOf(f32));
        defer ctx.releaseBuffer(out_buf);
        const out_ptr: [*]f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));

        var worst_rel_diff: f64 = 0.0;
        var worst_abs_diff: f64 = 0.0;
        var min_cos: f64 = 1.0;

        // Test every B = 1..8 (both float4 branches 0..3 and 4..7, plus partial B = 2, 3, 5, 6, 7)
        for (1..9) |batch_size| {
            // Fill entire output buffer with sentinel before dispatch
            for (0..out_cap) |i| out_ptr[i] = sentinel_val;

            const pass = try ctx.beginCommandPass();
            ctx.encodeBf16MatVecBatch(pass.encoder, w_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols), @intCast(batch_size));
            ctx.endCommandPass(pass);

            // Check each active slot b in 0..batch_size
            for (0..batch_size) |b| {
                const gpu_slot = out_ptr[b * rows ..][0..rows];
                const orc_slot = oracle_all[b * rows ..][0..rows];
                var max_orc: f64 = 0.0;
                var max_abs: f64 = 0.0;
                var dot: f64 = 0.0;
                var ng: f64 = 0.0;
                var no: f64 = 0.0;
                for (0..rows) |r| {
                    const g = gpu_slot[r];
                    const o = orc_slot[r];
                    try std.testing.expect(std.math.isFinite(g));
                    try std.testing.expect(std.math.isFinite(o));
                    const ao = @abs(@as(f64, o));
                    if (ao > max_orc) max_orc = ao;
                    const diff = @abs(@as(f64, g) - @as(f64, o));
                    if (diff > max_abs) max_abs = diff;
                    dot += @as(f64, g) * @as(f64, o);
                    ng += @as(f64, g) * @as(f64, g);
                    no += @as(f64, o) * @as(f64, o);
                }
                try std.testing.expect(max_orc > 0.0);
                const cos_sim = dot / (@sqrt(ng) * @sqrt(no));
                const rel_diff = max_abs / max_orc;
                if (max_abs > worst_abs_diff) worst_abs_diff = max_abs;
                if (rel_diff > worst_rel_diff) worst_rel_diff = rel_diff;
                if (cos_sim < min_cos) min_cos = cos_sim;

                try std.testing.expect(max_abs <= 1e-2);
                try std.testing.expect(max_abs <= 1e-3 * max_orc);
                try std.testing.expect(cos_sim >= 0.9999);
            }

            // Sentinel guard: no writes beyond batch_size * rows
            for ((batch_size * rows)..out_cap) |i| {
                try std.testing.expectEqual(sentinel_val, out_ptr[i]);
            }
        }

        const strict_f32_ok = worst_rel_diff <= 1e-5;
        std.debug.print(
            "[bf16_matvec_batch] geom={d}x{d} B=1..8 PASS: worst_abs={e:.3} worst_rel={e:.3} min_cos={d:.8} strict_1e-5={}\n",
            .{ rows, cols, worst_abs_diff, worst_rel_diff, min_cos, strict_f32_ok },
        );
    }
}

test "metal_profile: GPU SingleCbTimings and MicroBenchResult (4-bit, d=256, d_ff=256)" {
    if (builtin.os.tag != .macos) return;
    var ctx = try MetalContext.init(std.testing.allocator);
    defer ctx.deinit();

    const mb = try ctx.runMicroBench(4, 256, 256, true);
    try std.testing.expect(mb.allVerified());
    try std.testing.expect(mb.fused_gemv.gpu_exec_ms > 0.0);
    try std.testing.expect(mb.fused_gemv.gb_per_s > 0.0);
    try std.testing.expect(mb.isolated_dequant.gpu_exec_ms > 0.0);
    try std.testing.expect(mb.control_read.gpu_exec_ms > 0.0);
    try std.testing.expect(ctx.last_cb_timings.isValid());
}

test "metal: multi-row mlx_affine2_matvec (B=1) and batch4/batch8 (rows=1023, cols=2560) parity vs CPU" {
    if (builtin.os.tag != .macos) return;
    var ctx = try MetalContext.init(std.testing.allocator);
    defer ctx.deinit();

    const alloc = std.testing.allocator;
    const rows: usize = 1023; // intentionally non-multiple of 4
    const cols: usize = 2560;
    const groups_per_row: usize = (cols + 63) / 64;
    const words2_per_row: usize = (cols + 15) / 16;
    const words4_per_row: usize = (cols + 7) / 8;

    const w2 = try alloc.alloc(u32, rows * words2_per_row);
    defer alloc.free(w2);
    const w4 = try alloc.alloc(u32, rows * words4_per_row);
    defer alloc.free(w4);
    const scales = try alloc.alloc(u16, rows * groups_per_row);
    defer alloc.free(scales);
    const biases = try alloc.alloc(u16, rows * groups_per_row);
    defer alloc.free(biases);
    const x_all = try alloc.alloc(f32, 8 * cols);
    defer alloc.free(x_all);

    var state: u64 = 0x51a7_9b3c_1d2e_4f08;
    const nextU32 = struct {
        fn call(s: *u64) u32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @truncate(s.* >> 32);
        }
    }.call;

    for (w2) |*v| v.* = nextU32(&state);
    for (w4) |*v| v.* = nextU32(&state);
    for (scales) |*s| {
        const f: f32 = 0.02 + 0.08 * (@as(f32, @floatFromInt(nextU32(&state) & 0xFFFF)) / 65535.0);
        s.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    for (biases) |*b| {
        const f: f32 = -0.05 + 0.10 * (@as(f32, @floatFromInt(nextU32(&state) & 0xFFFF)) / 65535.0);
        b.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    for (x_all) |*xv| {
        xv.* = -0.5 + (@as(f32, @floatFromInt(nextU32(&state) & 0xFFFF)) / 65535.0);
    }

    const w2_buf = try ctx.createSharedBuffer(std.mem.sliceAsBytes(w2).len);
    defer ctx.releaseBuffer(w2_buf);
    @memcpy(@as([*]u8, @ptrCast(ctx.bufferContents(w2_buf)))[0..std.mem.sliceAsBytes(w2).len], std.mem.sliceAsBytes(w2));

    const w4_buf = try ctx.createSharedBuffer(std.mem.sliceAsBytes(w4).len);
    defer ctx.releaseBuffer(w4_buf);
    @memcpy(@as([*]u8, @ptrCast(ctx.bufferContents(w4_buf)))[0..std.mem.sliceAsBytes(w4).len], std.mem.sliceAsBytes(w4));

    const s_buf = try ctx.createSharedBuffer(std.mem.sliceAsBytes(scales).len);
    defer ctx.releaseBuffer(s_buf);
    @memcpy(@as([*]u8, @ptrCast(ctx.bufferContents(s_buf)))[0..std.mem.sliceAsBytes(scales).len], std.mem.sliceAsBytes(scales));

    const b_buf = try ctx.createSharedBuffer(std.mem.sliceAsBytes(biases).len);
    defer ctx.releaseBuffer(b_buf);
    @memcpy(@as([*]u8, @ptrCast(ctx.bufferContents(b_buf)))[0..std.mem.sliceAsBytes(biases).len], std.mem.sliceAsBytes(biases));

    const x_buf = try ctx.createSharedBuffer(std.mem.sliceAsBytes(x_all).len);
    defer ctx.releaseBuffer(x_buf);
    @memcpy(@as([*]u8, @ptrCast(ctx.bufferContents(x_buf)))[0..std.mem.sliceAsBytes(x_all).len], std.mem.sliceAsBytes(x_all));

    const out_buf = try ctx.createSharedBuffer(8 * rows * @sizeOf(f32));
    defer ctx.releaseBuffer(out_buf);
    const out_ptr: [*]f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf)));

    const cpu_ref = try alloc.alloc(f32, 8 * rows);
    defer alloc.free(cpu_ref);

    // Helper: compute CPU oracle for 2-bit or 4-bit
    const computeOracle = struct {
        fn run(
            bits: u8,
            w: []const u32,
            sc: []const u16,
            bi: []const u16,
            x: []const f32,
            ref: []f32,
            n_rows: usize,
            n_cols: usize,
            bsz: usize,
        ) void {
            const gpr = (n_cols + 63) / 64;
            const wpr = if (bits == 2) (n_cols + 15) / 16 else (n_cols + 7) / 8;
            const epw: usize = if (bits == 2) 16 else 8;
            const mask: u32 = if (bits == 2) 0x3 else 0xF;
            const shift_mul: u5 = if (bits == 2) 2 else 4;
            for (0..bsz) |b| {
                const xb = x[b * n_cols .. (b + 1) * n_cols];
                for (0..n_rows) |r| {
                    var sum: f64 = 0.0;
                    for (0..wpr) |wi| {
                        const word = w[r * wpr + wi];
                        const g = (wi * epw) / 64;
                        const s: f64 = @as(f32, @bitCast(@as(u32, sc[r * gpr + g]) << 16));
                        const bias: f64 = @as(f32, @bitCast(@as(u32, bi[r * gpr + g]) << 16));
                        for (0..epw) |k| {
                            const col = wi * epw + k;
                            if (col >= n_cols) break;
                            const q: f64 = @floatFromInt((word >> @as(u5, @intCast(k * shift_mul))) & mask);
                            sum += (q * s + bias) * @as(f64, xb[col]);
                        }
                    }
                    ref[b * n_rows + r] = @floatCast(sum);
                }
            }
        }
    }.run;

    const checkParity = struct {
        fn check(gpu: []const f32, ref: []const f32) !struct { cos: f64, max_abs: f32 } {
            var dot_p: f64 = 0.0;
            var n_g: f64 = 0.0;
            var n_r: f64 = 0.0;
            var max_abs: f32 = 0.0;
            for (gpu, ref) |g, r| {
                const diff = @abs(g - r);
                if (diff > max_abs) max_abs = diff;
                dot_p += @as(f64, g) * @as(f64, r);
                n_g += @as(f64, g) * @as(f64, g);
                n_r += @as(f64, r) * @as(f64, r);
            }
            const cos = dot_p / (@sqrt(n_g) * @sqrt(n_r));
            try std.testing.expect(cos >= 0.9999);
            try std.testing.expect(max_abs <= 1e-2);
            return .{ .cos = cos, .max_abs = max_abs };
        }
    }.check;

    // 1. mlx_affine2_matvec (B=1, multi-row 4 rows/simdgroup)
    computeOracle(2, w2, scales, biases, x_all, cpu_ref, rows, cols, 1);
    try ctx.dispatchMatVec(2, w2_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols));
    _ = try checkParity(out_ptr[0..rows], cpu_ref[0..rows]);

    // 2. mlx_affine2_matvec_batch (B=1..4 -> batch4, B=5..8 -> batch8)
    for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |bsz| {
        computeOracle(2, w2, scales, biases, x_all, cpu_ref, rows, cols, bsz);
        try ctx.dispatchMatVecBatch(2, w2_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols), @intCast(bsz));
        _ = try checkParity(out_ptr[0 .. bsz * rows], cpu_ref[0 .. bsz * rows]);
    }

    // 3. mlx_affine4_matvec_batch (B=1..4 -> batch4, B=5..8 -> batch8)
    for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |bsz| {
        computeOracle(4, w4, scales, biases, x_all, cpu_ref, rows, cols, bsz);
        try ctx.dispatchMatVecBatch(4, w4_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols), @intCast(bsz));
        _ = try checkParity(out_ptr[0 .. bsz * rows], cpu_ref[0 .. bsz * rows]);
    }

    // 4. Tail & unaligned geometry checks for TG-tiled 16 rows/TG batch4 (rows not % 16, cols not % 512 / % 64 / % 4)
    const tail_geoms = [_]struct { r: usize, c: usize }{
        .{ .r = 1, .c = 1 },
        .{ .r = 17, .c = 511 },
        .{ .r = 33, .c = 2559 },
    };
    for (tail_geoms) |tg| {
        const gpr = (tg.c + 63) / 64;
        const w2pr = (tg.c + 15) / 16;
        const w4pr = (tg.c + 7) / 8;

        const tw2 = try alloc.alloc(u32, tg.r * w2pr);
        defer alloc.free(tw2);
        const tw4 = try alloc.alloc(u32, tg.r * w4pr);
        defer alloc.free(tw4);
        const tsc = try alloc.alloc(u16, tg.r * gpr);
        defer alloc.free(tsc);
        const tbi = try alloc.alloc(u16, tg.r * gpr);
        defer alloc.free(tbi);
        const tx = try alloc.alloc(f32, 4 * tg.c);
        defer alloc.free(tx);
        const tref = try alloc.alloc(f32, 4 * tg.r);
        defer alloc.free(tref);

        for (tw2) |*v| v.* = nextU32(&state);
        for (tw4) |*v| v.* = nextU32(&state);
        for (tsc) |*s| {
            const f: f32 = 0.02 + 0.08 * (@as(f32, @floatFromInt(nextU32(&state) & 0xFFFF)) / 65535.0);
            s.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        for (tbi) |*b| {
            const f: f32 = -0.05 + 0.10 * (@as(f32, @floatFromInt(nextU32(&state) & 0xFFFF)) / 65535.0);
            b.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        for (tx) |*xv| {
            xv.* = -0.5 + (@as(f32, @floatFromInt(nextU32(&state) & 0xFFFF)) / 65535.0);
        }

        const tw2_b = try ctx.createSharedBufferWithBytes(tw2.ptr, std.mem.sliceAsBytes(tw2).len);
        defer ctx.releaseBuffer(tw2_b);
        const tw4_b = try ctx.createSharedBufferWithBytes(tw4.ptr, std.mem.sliceAsBytes(tw4).len);
        defer ctx.releaseBuffer(tw4_b);
        const tsc_b = try ctx.createSharedBufferWithBytes(tsc.ptr, std.mem.sliceAsBytes(tsc).len);
        defer ctx.releaseBuffer(tsc_b);
        const tbi_b = try ctx.createSharedBufferWithBytes(tbi.ptr, std.mem.sliceAsBytes(tbi).len);
        defer ctx.releaseBuffer(tbi_b);
        const tx_b = try ctx.createSharedBufferWithBytes(tx.ptr, std.mem.sliceAsBytes(tx).len);
        defer ctx.releaseBuffer(tx_b);
        const tout_b = try ctx.createSharedBuffer((4 * tg.r + 16) * @sizeOf(f32));
        defer ctx.releaseBuffer(tout_b);
        const tout_ptr: [*]f32 = @ptrCast(@alignCast(ctx.bufferContents(tout_b).?));

        const sentinel: f32 = -99999.25;
        for ([_]usize{ 1, 2, 3, 4 }) |bsz| {
            for (0..(4 * tg.r + 16)) |i| tout_ptr[i] = sentinel;
            computeOracle(2, tw2, tsc, tbi, tx, tref, tg.r, tg.c, bsz);
            try ctx.dispatchMatVecBatch(2, tw2_b, 0, tsc_b, 0, tbi_b, 0, tx_b, tout_b, @intCast(tg.r), @intCast(tg.c), @intCast(bsz));
            if (tg.r * bsz >= 4) {
                _ = try checkParity(tout_ptr[0 .. bsz * tg.r], tref[0 .. bsz * tg.r]);
            } else {
                for (0..(bsz * tg.r)) |i| try std.testing.expect(@abs(tout_ptr[i] - tref[i]) <= 1e-2);
            }
            for ((bsz * tg.r)..(4 * tg.r + 16)) |i| try std.testing.expectEqual(sentinel, tout_ptr[i]);

            for (0..(4 * tg.r + 16)) |i| tout_ptr[i] = sentinel;
            computeOracle(4, tw4, tsc, tbi, tx, tref, tg.r, tg.c, bsz);
            try ctx.dispatchMatVecBatch(4, tw4_b, 0, tsc_b, 0, tbi_b, 0, tx_b, tout_b, @intCast(tg.r), @intCast(tg.c), @intCast(bsz));
            if (tg.r * bsz >= 4) {
                _ = try checkParity(tout_ptr[0 .. bsz * tg.r], tref[0 .. bsz * tg.r]);
            } else {
                for (0..(bsz * tg.r)) |i| try std.testing.expect(@abs(tout_ptr[i] - tref[i]) <= 1e-2);
            }
            for ((bsz * tg.r)..(4 * tg.r + 16)) |i| try std.testing.expectEqual(sentinel, tout_ptr[i]);
        }
    }
}

test "metal: gqa_attention_f16kv and gqa_attention_f16kv_batch (B=1,4, seq_len=524, head_dim=128) parity vs CPU" {
    if (builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var ctx = try MetalContext.init(alloc);
    defer ctx.deinit();

    const n_heads: usize = 32;
    const n_kv_heads: usize = 8;
    const head_dim: usize = 128;
    const n_layers: usize = 2;
    const layer_idx: usize = 1;
    const max_seq: usize = 540;
    const seq_len: usize = 524;
    const max_b: usize = 4;
    const kv_slot_stride: usize = n_layers * n_kv_heads * max_seq * head_dim;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const q_all = try alloc.alloc(f32, max_b * n_heads * head_dim);
    defer alloc.free(q_all);
    const kv_k = try alloc.alloc(f16, max_b * kv_slot_stride);
    defer alloc.free(kv_k);
    const kv_v = try alloc.alloc(f16, max_b * kv_slot_stride);
    defer alloc.free(kv_v);

    var prng = std.Random.DefaultPrng.init(0x6CA0_0524);
    const rand = prng.random();
    for (q_all) |*v| v.* = (rand.float(f32) * 2.0) - 1.0;
    for (kv_k) |*v| v.* = @floatCast((rand.float(f32) * 2.0) - 1.0);
    for (kv_v) |*v| v.* = @floatCast((rand.float(f32) * 2.0) - 1.0);

    const q_buf = try ctx.createSharedBufferWithBytes(q_all.ptr, q_all.len * @sizeOf(f32));
    defer ctx.releaseBuffer(q_buf);
    const k_buf = try ctx.createSharedBufferWithBytes(kv_k.ptr, kv_k.len * @sizeOf(f16));
    defer ctx.releaseBuffer(k_buf);
    const v_buf = try ctx.createSharedBufferWithBytes(kv_v.ptr, kv_v.len * @sizeOf(f16));
    defer ctx.releaseBuffer(v_buf);
    const out_buf = try ctx.createSharedBuffer(max_b * n_heads * head_dim * @sizeOf(f32));
    defer ctx.releaseBuffer(out_buf);
    const out_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));

    const cpu_out = try alloc.alloc(f32, max_b * n_heads * head_dim);
    defer alloc.free(cpu_out);
    const scores = try alloc.alloc(f64, max_seq);
    defer alloc.free(scores);

    const computeCpuGqa = struct {
        fn run(
            q: []const f32,
            k: []const f16,
            v: []const f16,
            dst: []f32,
            scr: []f64,
            bsz: usize,
            nh: usize,
            nkvh: usize,
            hd: usize,
            l_idx: usize,
            m_seq: usize,
            slot_stride: usize,
            seq_lens: [8]u32,
            scale: f32,
        ) void {
            const gqa_ratio = nh / nkvh;
            for (0..bsz) |b| {
                const sl: usize = seq_lens[b];
                for (0..nh) |h| {
                    const kvh = h / gqa_ratio;
                    const q_vec = q[(b * nh + h) * hd ..][0..hd];
                    const kv_base = b * slot_stride + (l_idx * nkvh + kvh) * m_seq * hd;
                    var max_s: f64 = -std.math.inf(f64);
                    for (0..sl) |t| {
                        var dot_v: f64 = 0.0;
                        const k_vec = k[kv_base + t * hd ..][0..hd];
                        for (0..hd) |d| {
                            dot_v += @as(f64, q_vec[d]) * @as(f64, @floatCast(k_vec[d]));
                        }
                        const s = dot_v * @as(f64, scale);
                        scr[t] = s;
                        if (s > max_s) max_s = s;
                    }
                    var l_sum: f64 = 0.0;
                    for (0..sl) |t| {
                        const w = @exp(scr[t] - max_s);
                        scr[t] = w;
                        l_sum += w;
                    }
                    const dst_vec = dst[(b * nh + h) * hd ..][0..hd];
                    for (0..hd) |d| {
                        var acc: f64 = 0.0;
                        for (0..sl) |t| {
                            acc += scr[t] * @as(f64, @floatCast(v[kv_base + t * hd + d]));
                        }
                        dst_vec[d] = @floatCast(acc / l_sum);
                    }
                }
            }
        }
    }.run;

    const verify = struct {
        fn check(gpu: []const f32, ref: []const f32) !struct { cos: f64, max_abs: f32 } {
            var dot_p: f64 = 0.0;
            var n_g: f64 = 0.0;
            var n_r: f64 = 0.0;
            var max_abs: f32 = 0.0;
            for (gpu, ref) |g, r| {
                try std.testing.expect(std.math.isFinite(g));
                const diff = @abs(g - r);
                if (diff > max_abs) max_abs = diff;
                dot_p += @as(f64, g) * @as(f64, r);
                n_g += @as(f64, g) * @as(f64, g);
                n_r += @as(f64, r) * @as(f64, r);
            }
            const cos = dot_p / (@sqrt(n_g) * @sqrt(n_r));
            try std.testing.expect(cos >= 0.9999);
            try std.testing.expect(max_abs <= 1e-3);
            return .{ .cos = cos, .max_abs = max_abs };
        }
    }.check;

    ctx.profile_enabled = true;

    // 1. Single-sequence gqa_attention_f16kv (B=1, seq_len=524, head_dim=128)
    {
        const sl_arr = [8]u32{ seq_len, 0, 0, 0, 0, 0, 0, 0 };
        computeCpuGqa(q_all, kv_k, kv_v, cpu_out, scores, 1, n_heads, n_kv_heads, head_dim, layer_idx, max_seq, kv_slot_stride, sl_arr, attn_scale);

        // Warmup + timed run
        for (0..2) |_| {
            const pass = try ctx.beginCommandPass();
            ctx.encodeGqaAttention(pass.encoder, q_buf, k_buf, v_buf, out_buf, n_heads, n_kv_heads, head_dim, layer_idx, max_seq, seq_len, attn_scale);
            ctx.endCommandPass(pass);
        }
        const m = try verify(out_ptr[0 .. n_heads * head_dim], cpu_out[0 .. n_heads * head_dim]);
        std.debug.print("[gqa_f16kv B=1 seq=524 d=128] gpu={d:.4}ms cos={d:.8} max_abs={e:.3}\n", .{ ctx.last_cb_timings.gpu_exec_ms, m.cos, m.max_abs });
    }

    // 2. Batched gqa_attention_f16kv_batch (B=1, seq_len=524, head_dim=128)
    {
        const sl_arr = [8]u32{ seq_len, 0, 0, 0, 0, 0, 0, 0 };
        computeCpuGqa(q_all, kv_k, kv_v, cpu_out, scores, 1, n_heads, n_kv_heads, head_dim, layer_idx, max_seq, kv_slot_stride, sl_arr, attn_scale);

        for (0..2) |_| {
            const pass = try ctx.beginCommandPass();
            ctx.encodeGqaAttentionBatch(pass.encoder, q_buf, k_buf, v_buf, out_buf, n_heads, n_kv_heads, head_dim, layer_idx, max_seq, 1, kv_slot_stride, sl_arr, attn_scale);
            ctx.endCommandPass(pass);
        }
        const m = try verify(out_ptr[0 .. n_heads * head_dim], cpu_out[0 .. n_heads * head_dim]);
        std.debug.print("[gqa_f16kv_batch B=1 seq=524 d=128] gpu={d:.4}ms cos={d:.8} max_abs={e:.3}\n", .{ ctx.last_cb_timings.gpu_exec_ms, m.cos, m.max_abs });
    }

    // 3. Batched gqa_attention_f16kv_batch (B=4, seq_len=524, head_dim=128)
    {
        const sl_arr = [8]u32{ seq_len, seq_len, seq_len, seq_len, 0, 0, 0, 0 };
        computeCpuGqa(q_all, kv_k, kv_v, cpu_out, scores, 4, n_heads, n_kv_heads, head_dim, layer_idx, max_seq, kv_slot_stride, sl_arr, attn_scale);

        for (0..2) |_| {
            const pass = try ctx.beginCommandPass();
            ctx.encodeGqaAttentionBatch(pass.encoder, q_buf, k_buf, v_buf, out_buf, n_heads, n_kv_heads, head_dim, layer_idx, max_seq, 4, kv_slot_stride, sl_arr, attn_scale);
            ctx.endCommandPass(pass);
        }
        const m = try verify(out_ptr[0 .. 4 * n_heads * head_dim], cpu_out[0 .. 4 * n_heads * head_dim]);
        std.debug.print("[gqa_f16kv_batch B=4 seq=524 d=128] gpu={d:.4}ms cos={d:.8} max_abs={e:.3}\n", .{ ctx.last_cb_timings.gpu_exec_ms, m.cos, m.max_abs });
    }

    // 4. Batched gqa_attention_f16kv_batch (B=4, heterogeneous seq_lens: 1, 2, 137, 523)
    {
        const sl_arr = [8]u32{ 1, 2, 137, 523, 0, 0, 0, 0 };
        computeCpuGqa(q_all, kv_k, kv_v, cpu_out, scores, 4, n_heads, n_kv_heads, head_dim, layer_idx, max_seq, kv_slot_stride, sl_arr, attn_scale);

        const pass = try ctx.beginCommandPass();
        ctx.encodeGqaAttentionBatch(pass.encoder, q_buf, k_buf, v_buf, out_buf, n_heads, n_kv_heads, head_dim, layer_idx, max_seq, 4, kv_slot_stride, sl_arr, attn_scale);
        ctx.endCommandPass(pass);
        _ = try verify(out_ptr[0 .. 4 * n_heads * head_dim], cpu_out[0 .. 4 * n_heads * head_dim]);
    }

    // 5. Fallback path check (head_dim = 64 != 128) for both single and batched GQA
    {
        const hd64: usize = 64;
        const sl64: usize = 64;
        const stride64: usize = n_layers * n_kv_heads * max_seq * hd64;
        const scale64: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd64)));
        const sl_arr = [8]u32{ sl64, sl64 - 1, sl64 - 7, sl64, 0, 0, 0, 0 };

        computeCpuGqa(q_all, kv_k, kv_v, cpu_out, scores, 1, n_heads, n_kv_heads, hd64, layer_idx, max_seq, stride64, sl_arr, scale64);
        {
            const pass = try ctx.beginCommandPass();
            ctx.encodeGqaAttention(pass.encoder, q_buf, k_buf, v_buf, out_buf, n_heads, n_kv_heads, hd64, layer_idx, max_seq, sl64, scale64);
            ctx.endCommandPass(pass);
        }
        _ = try verify(out_ptr[0 .. n_heads * hd64], cpu_out[0 .. n_heads * hd64]);

        computeCpuGqa(q_all, kv_k, kv_v, cpu_out, scores, 4, n_heads, n_kv_heads, hd64, layer_idx, max_seq, stride64, sl_arr, scale64);
        {
            const pass = try ctx.beginCommandPass();
            ctx.encodeGqaAttentionBatch(pass.encoder, q_buf, k_buf, v_buf, out_buf, n_heads, n_kv_heads, hd64, layer_idx, max_seq, 4, stride64, sl_arr, scale64);
            ctx.endCommandPass(pass);
        }
        _ = try verify(out_ptr[0 .. 4 * n_heads * hd64], cpu_out[0 .. 4 * n_heads * hd64]);
    }
}
