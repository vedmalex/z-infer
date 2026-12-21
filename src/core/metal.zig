//! Pure-Zig Apple Metal GPU Backend (0 C/C++, 0 Objective-C, 0 Python, 0 inline asm).
//!
//! Uses `std.DynLib` to bind `libobjc.A.dylib`, `Metal.framework`, and `Foundation.framework`
//! directly on macOS, providing zero-copy unified-memory compute dispatch for `MlxAffineLinear`
//! (4-bit and 8-bit, `group_size = 64`). On non-macOS targets, compiles cleanly and returns
//! `error.MetalUnavailable`.

const std = @import("std");
const builtin = @import("builtin");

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
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint words_per_row = (cols + 15u) >> 4u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc = 0.0f;
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 4u;
    \\        uint g = w_idx >> 2u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx = 0.0f;
    \\        float sum_x  = 0.0f;
    \\        if (col_base + 16u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 16u; ++k) {
    \\                float xv = x[col_base + k];
    \\                float q  = float((w >> (k * 2u)) & 0x3u);
    \\                sum_qx = fma(q, xv, sum_qx);
    \\                sum_x += xv;
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 16u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float xv = x[col];
    \\                    float q  = float((w >> (k * 2u)) & 0x3u);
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
    \\kernel void mlx_affine2_matvec_batch(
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
    \\    device const float* x0 = x;
    \\    device const float* x1 = x + b1 * cols;
    \\    device const float* x2 = x + b2 * cols;
    \\    device const float* x3 = x + b3 * cols;
    \\
    \\    if (B <= 4u) {
    \\        float4 acc = float4(0.0f);
    \\        for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\            uint w = row_w[w_idx];
    \\            uint col_base = w_idx << 4u;
    \\            uint g = w_idx >> 2u;
    \\            float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\            float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\            float4 sum_qx = float4(0.0f);
    \\            float4 sum_x  = float4(0.0f);
    \\            if (col_base + 16u <= cols) {
    \\                #pragma unroll
    \\                for (uint k = 0u; k < 16u; ++k) {
    \\                    uint col = col_base + k;
    \\                    float q = float((w >> (k * 2u)) & 0x3u);
    \\                    float4 xv = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                    sum_qx = fma(float4(q), xv, sum_qx);
    \\                    sum_x += xv;
    \\                }
    \\            } else {
    \\                for (uint k = 0u; k < 16u; ++k) {
    \\                    uint col = col_base + k;
    \\                    if (col < cols) {
    \\                        float q = float((w >> (k * 2u)) & 0x3u);
    \\                        float4 xv = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                        sum_qx = fma(float4(q), xv, sum_qx);
    \\                        sum_x += xv;
    \\                    }
    \\                }
    \\            }
    \\            acc = fma(float4(scale), sum_qx, fma(float4(bias), sum_x, acc));
    \\        }
    \\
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
    \\        for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\            uint w = row_w[w_idx];
    \\            uint col_base = w_idx << 4u;
    \\            uint g = w_idx >> 2u;
    \\            float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\            float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\            float4 sum_qx_lo = float4(0.0f);
    \\            float4 sum_x_lo  = float4(0.0f);
    \\            float4 sum_qx_hi = float4(0.0f);
    \\            float4 sum_x_hi  = float4(0.0f);
    \\            if (col_base + 16u <= cols) {
    \\                #pragma unroll
    \\                for (uint k = 0u; k < 16u; ++k) {
    \\                    uint col = col_base + k;
    \\                    float q = float((w >> (k * 2u)) & 0x3u);
    \\                    float4 xv_lo = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                    float4 xv_hi = float4(x4[col], x5[col], x6[col], x7[col]);
    \\                    sum_qx_lo = fma(float4(q), xv_lo, sum_qx_lo);
    \\                    sum_x_lo += xv_lo;
    \\                    sum_qx_hi = fma(float4(q), xv_hi, sum_qx_hi);
    \\                    sum_x_hi += xv_hi;
    \\                }
    \\            } else {
    \\                for (uint k = 0u; k < 16u; ++k) {
    \\                    uint col = col_base + k;
    \\                    if (col < cols) {
    \\                        float q = float((w >> (k * 2u)) & 0x3u);
    \\                        float4 xv_lo = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                        float4 xv_hi = float4(x4[col], x5[col], x6[col], x7[col]);
    \\                        sum_qx_lo = fma(float4(q), xv_lo, sum_qx_lo);
    \\                        sum_x_lo += xv_lo;
    \\                        sum_qx_hi = fma(float4(q), xv_hi, sum_qx_hi);
    \\                        sum_x_hi += xv_hi;
    \\                    }
    \\                }
    \\            }
    \\            acc_lo = fma(float4(scale), sum_qx_lo, fma(float4(bias), sum_x_lo, acc_lo));
    \\            acc_hi = fma(float4(scale), sum_qx_hi, fma(float4(bias), sum_x_hi, acc_hi));
    \\        }
    \\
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
    \\kernel void mlx_affine4_matvec_batch(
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
    \\    device const float* x0 = x;
    \\    device const float* x1 = x + b1 * cols;
    \\    device const float* x2 = x + b2 * cols;
    \\    device const float* x3 = x + b3 * cols;
    \\
    \\    if (B <= 4u) {
    \\        float4 acc = float4(0.0f);
    \\        for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\            uint w = row_w[w_idx];
    \\            uint col_base = w_idx << 3u;
    \\            uint g = w_idx >> 3u;
    \\            float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\            float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\            float4 sum_qx = float4(0.0f);
    \\            float4 sum_x  = float4(0.0f);
    \\            if (col_base + 8u <= cols) {
    \\                #pragma unroll
    \\                for (uint k = 0u; k < 8u; ++k) {
    \\                    uint col = col_base + k;
    \\                    float q = float((w >> (k * 4u)) & 0xFu);
    \\                    float4 xv = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                    sum_qx = fma(float4(q), xv, sum_qx);
    \\                    sum_x += xv;
    \\                }
    \\            } else {
    \\                for (uint k = 0u; k < 8u; ++k) {
    \\                    uint col = col_base + k;
    \\                    if (col < cols) {
    \\                        float q = float((w >> (k * 4u)) & 0xFu);
    \\                        float4 xv = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                        sum_qx = fma(float4(q), xv, sum_qx);
    \\                        sum_x += xv;
    \\                    }
    \\                }
    \\            }
    \\            acc = fma(float4(scale), sum_qx, fma(float4(bias), sum_x, acc));
    \\        }
    \\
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
    \\        for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\            uint w = row_w[w_idx];
    \\            uint col_base = w_idx << 3u;
    \\            uint g = w_idx >> 3u;
    \\            float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\            float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\            float4 sum_qx_lo = float4(0.0f);
    \\            float4 sum_x_lo  = float4(0.0f);
    \\            float4 sum_qx_hi = float4(0.0f);
    \\            float4 sum_x_hi  = float4(0.0f);
    \\            if (col_base + 8u <= cols) {
    \\                #pragma unroll
    \\                for (uint k = 0u; k < 8u; ++k) {
    \\                    uint col = col_base + k;
    \\                    float q = float((w >> (k * 4u)) & 0xFu);
    \\                    float4 xv_lo = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                    float4 xv_hi = float4(x4[col], x5[col], x6[col], x7[col]);
    \\                    sum_qx_lo = fma(float4(q), xv_lo, sum_qx_lo);
    \\                    sum_x_lo += xv_lo;
    \\                    sum_qx_hi = fma(float4(q), xv_hi, sum_qx_hi);
    \\                    sum_x_hi += xv_hi;
    \\                }
    \\            } else {
    \\                for (uint k = 0u; k < 8u; ++k) {
    \\                    uint col = col_base + k;
    \\                    if (col < cols) {
    \\                        float q = float((w >> (k * 4u)) & 0xFu);
    \\                        float4 xv_lo = float4(x0[col], x1[col], x2[col], x3[col]);
    \\                        float4 xv_hi = float4(x4[col], x5[col], x6[col], x7[col]);
    \\                        sum_qx_lo = fma(float4(q), xv_lo, sum_qx_lo);
    \\                        sum_x_lo += xv_lo;
    \\                        sum_qx_hi = fma(float4(q), xv_hi, sum_qx_hi);
    \\                        sum_x_hi += xv_hi;
    \\                    }
    \\                }
    \\            }
    \\            acc_lo = fma(float4(scale), sum_qx_lo, fma(float4(bias), sum_x_lo, acc_lo));
    \\            acc_hi = fma(float4(scale), sum_qx_hi, fma(float4(bias), sum_x_hi, acc_hi));
    \\        }
    \\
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
    pipeline_add_residual: *anyopaque,
    pipeline_swiglu: *anyopaque,
    pipeline_bf16_matvec: *anyopaque,
    pipeline_1bit_batch: *anyopaque,
    pipeline_2bit_batch: *anyopaque,
    pipeline_3bit_batch: *anyopaque,
    pipeline_4bit_batch: *anyopaque,
    pipeline_8bit_batch: *anyopaque,
    pipeline_bf16_matvec_batch: *anyopaque,
    pipeline_rms_norm_batch: *anyopaque,
    pipeline_qk_norm_rope_kv_batch: *anyopaque,
    pipeline_gqa_attn_batch: *anyopaque,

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
        const pipeline_add_residual = try makePipeline(&objc, device, library, "add_residual_f32");
        errdefer objc.release(pipeline_add_residual);
        const pipeline_swiglu = try makePipeline(&objc, device, library, "swiglu_f32");
        errdefer objc.release(pipeline_swiglu);
        const pipeline_bf16_matvec = try makePipeline(&objc, device, library, "bf16_matvec");
        errdefer objc.release(pipeline_bf16_matvec);
        const pipeline_1bit_batch = try makePipeline(&objc, device, library, "mlx_affine1_matvec_batch");
        errdefer objc.release(pipeline_1bit_batch);
        const pipeline_2bit_batch = try makePipeline(&objc, device, library, "mlx_affine2_matvec_batch");
        errdefer objc.release(pipeline_2bit_batch);
        const pipeline_3bit_batch = try makePipeline(&objc, device, library, "mlx_affine3_matvec_batch");
        errdefer objc.release(pipeline_3bit_batch);
        const pipeline_4bit_batch = try makePipeline(&objc, device, library, "mlx_affine4_matvec_batch");
        errdefer objc.release(pipeline_4bit_batch);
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
            .pipeline_add_residual = pipeline_add_residual,
            .pipeline_swiglu = pipeline_swiglu,
            .pipeline_bf16_matvec = pipeline_bf16_matvec,
            .pipeline_1bit_batch = pipeline_1bit_batch,
            .pipeline_2bit_batch = pipeline_2bit_batch,
            .pipeline_3bit_batch = pipeline_3bit_batch,
            .pipeline_4bit_batch = pipeline_4bit_batch,
            .pipeline_8bit_batch = pipeline_8bit_batch,
            .pipeline_bf16_matvec_batch = pipeline_bf16_matvec_batch,
            .pipeline_rms_norm_batch = pipeline_rms_norm_batch,
            .pipeline_qk_norm_rope_kv_batch = pipeline_qk_norm_rope_kv_batch,
            .pipeline_gqa_attn_batch = pipeline_gqa_attn_batch,
        };
    }

    pub fn deinit(self: *MetalContext) void {
        self.objc.release(self.pipeline_gqa_attn_batch);
        self.objc.release(self.pipeline_qk_norm_rope_kv_batch);
        self.objc.release(self.pipeline_rms_norm_batch);
        self.objc.release(self.pipeline_bf16_matvec_batch);
        self.objc.release(self.pipeline_8bit_batch);
        self.objc.release(self.pipeline_4bit_batch);
        self.objc.release(self.pipeline_3bit_batch);
        self.objc.release(self.pipeline_2bit_batch);
        self.objc.release(self.pipeline_1bit_batch);
        self.objc.release(self.pipeline_bf16_matvec);
        self.objc.release(self.pipeline_swiglu);
        self.objc.release(self.pipeline_add_residual);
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

    /// Begins a single-CommandBuffer compute pass (call `endCommandPass` to commit & wait).
    pub fn beginCommandPass(self: *MetalContext) MetalError!CommandPass {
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
        };
    }

    /// Ends encoding, commits the command buffer, waits for GPU completion, and pops the autorelease pool.
    pub fn endCommandPass(self: *MetalContext, pass: CommandPass) void {
        self.objc.msgSendVoid(pass.encoder, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(pass.cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(pass.cmd_buf, self.objc.sel_waitUntilCompleted);
        self.objc.autoreleasePoolPop(pass.pool);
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
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_gqa_attn);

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
            .{ .width = head_dim, .height = 1, .depth = 1 },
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
        if (n == 0) return;
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_add_residual);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, hidden_buf, 0, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, proj_buf, 0, 1);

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
        const grid = MTLSize{ .width = rows, .height = 1, .depth = 1 };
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

        const pipeline = switch (bits) {
            1 => self.pipeline_1bit_batch,
            2 => self.pipeline_2bit_batch,
            3 => self.pipeline_3bit_batch,
            4 => self.pipeline_4bit_batch,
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
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, .{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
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
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, self.pipeline_gqa_attn_batch);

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
            .{ .width = head_dim, .height = 1, .depth = 1 },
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

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse
            return MetalError.CommandBufferCreationFailed;
        const encoder = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse
            return MetalError.CommandEncoderCreationFailed;

        try self.encodeMatVec(encoder, bits, w_buf, w_off, s_buf, s_off, b_buf, b_off, x_buf, out_buf, rows, cols);

        self.objc.msgSendVoid(encoder, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);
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

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse
            return MetalError.CommandBufferCreationFailed;
        const encoder = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse
            return MetalError.CommandEncoderCreationFailed;

        try self.encodeMatVec(encoder, bits, w_buf, w0_off, w_buf, s0_off, w_buf, b0_off, x_buf, out0_buf, rows0, cols);
        try self.encodeMatVec(encoder, bits, w_buf, w1_off, w_buf, s1_off, w_buf, b1_off, x_buf, out1_buf, rows1, cols);

        self.objc.msgSendVoid(encoder, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);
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

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse
            return MetalError.CommandBufferCreationFailed;
        const encoder = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse
            return MetalError.CommandEncoderCreationFailed;

        try self.encodeMatVec(encoder, bits, w_buf, w0_off, w_buf, s0_off, w_buf, b0_off, x_buf, out0_buf, rows0, cols);
        try self.encodeMatVec(encoder, bits, w_buf, w1_off, w_buf, s1_off, w_buf, b1_off, x_buf, out1_buf, rows1, cols);
        try self.encodeMatVec(encoder, bits, w_buf, w2_off, w_buf, s2_off, w_buf, b2_off, x_buf, out2_buf, rows2, cols);

        self.objc.msgSendVoid(encoder, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);
    }
} else struct {
    pub fn init(_: std.mem.Allocator) MetalError!MetalContext {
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
