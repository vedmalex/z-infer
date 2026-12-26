//! Pure-Zig Apple Metal FP16 Backend for Pocket-TTS 24-layer FlowLM (0 C/C++, 0 Python, 0 inline asm).
//!
//! Runs the entire 24-layer Causal Transformer (`d=1024, 16 heads, head_dim=64, ff=4096, RoPE max_period=10000`)
//! + KV-cache update + `out_norm` + `out_eos` in a **single `MTLCommandBuffer`** per decode step,
//! using FP16 weights (~576 MiB) with coalesced `half4` loads and FP32 accumulation.

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal.zig");
const pocket = @import("../models/pocket_tts.zig");
const safetensors = @import("safetensors.zig");

pub const D_MODEL = pocket.D_MODEL;
pub const NUM_HEADS = pocket.NUM_HEADS;
pub const HEAD_DIM = pocket.HEAD_DIM;
pub const FF_DIM = pocket.FF_DIM;
pub const NUM_LAYERS = pocket.NUM_LAYERS;
pub const LATENT_DIM = pocket.LATENT_DIM;

// Weight sizes in elements per layer
const IN_PROJ_ELEMS: usize = 3 * D_MODEL * D_MODEL; // 3072 * 1024
const OUT_PROJ_ELEMS: usize = D_MODEL * D_MODEL; // 1024 * 1024
const LINEAR1_ELEMS: usize = FF_DIM * D_MODEL; // 4096 * 1024
const LINEAR2_ELEMS: usize = D_MODEL * FF_DIM; // 1024 * 4096
const LAYER_FP16_ELEMS: usize = IN_PROJ_ELEMS + OUT_PROJ_ELEMS + LINEAR1_ELEMS + LINEAR2_ELEMS;

// Byte offsets within a single layer's FP16 weight slice
const OFF_IN_PROJ: usize = 0;
const OFF_OUT_PROJ: usize = IN_PROJ_ELEMS * @sizeOf(f16);
const OFF_LINEAR1: usize = (IN_PROJ_ELEMS + OUT_PROJ_ELEMS) * @sizeOf(f16);
const OFF_LINEAR2: usize = (IN_PROJ_ELEMS + OUT_PROJ_ELEMS + LINEAR1_ELEMS) * @sizeOf(f16);
const LAYER_FP16_BYTES: usize = LAYER_FP16_ELEMS * @sizeOf(f16);

// Norm/bias FP32 layout:
// Per layer: norm1_w[1024], norm1_b[1024], norm2_w[1024], norm2_b[1024] = 4 * 1024 f32
// Tail: out_norm_w[1024], out_norm_b[1024], out_eos_w[1024], out_eos_b[1]
const LAYER_NORM_ELEMS: usize = 4 * D_MODEL;
const LAYER_NORM_BYTES: usize = LAYER_NORM_ELEMS * @sizeOf(f32);
const TAIL_NORM_OFFSET_BYTES: usize = NUM_LAYERS * LAYER_NORM_BYTES;
const TOTAL_NORM_ELEMS: usize = NUM_LAYERS * LAYER_NORM_ELEMS + 3 * D_MODEL + 1;

const GemvParams = extern struct {
    rows: u32,
    cols: u32,
};

const GemmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    mode: u32, // 0 = store, 1 = residual add, 2 = gelu_tanh
};

const LayerNormParams = extern struct {
    n: u32,
    eps: f32,
};

const RopeKvParams = extern struct {
    layer_idx: u32,
    max_seq: u32,
    pos: u32,
    _pad: u32 = 0,
};

const RopeKvBatchedParams = extern struct {
    layer_idx: u32,
    max_seq: u32,
    start_pos: u32,
    seq_len: u32,
};

const CausalAttnParams = extern struct {
    layer_idx: u32,
    max_seq: u32,
    total_k: u32,
    inv_sqrt_d: f32,
};

const CausalAttnBatchedParams = extern struct {
    layer_idx: u32,
    max_seq: u32,
    start_pos: u32,
    inv_sqrt_d: f32,
};

const CopyParams = extern struct {
    n: u32,
};

const msl_pocket_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\
    \\struct GemvParams {
    \\    uint rows;
    \\    uint cols;
    \\};
    \\
    \\struct GemmParams {
    \\    uint M;
    \\    uint N;
    \\    uint K;
    \\    uint mode; // 0 = store, 1 = residual add, 2 = gelu_tanh
    \\};
    \\
    \\struct LayerNormParams {
    \\    uint n;
    \\    float eps;
    \\};
    \\
    \\struct RopeKvParams {
    \\    uint layer_idx;
    \\    uint max_seq;
    \\    uint pos;
    \\    uint _pad;
    \\};
    \\
    \\struct RopeKvBatchedParams {
    \\    uint layer_idx;
    \\    uint max_seq;
    \\    uint start_pos;
    \\    uint seq_len;
    \\};
    \\
    \\struct CausalAttnParams {
    \\    uint layer_idx;
    \\    uint max_seq;
    \\    uint total_k;
    \\    float inv_sqrt_d;
    \\};
    \\
    \\struct CausalAttnBatchedParams {
    \\    uint layer_idx;
    \\    uint max_seq;
    \\    uint start_pos;
    \\    float inv_sqrt_d;
    \\};
    \\
    \\struct CopyParams {
    \\    uint n;
    \\};
    \\
    \\inline float gelu_tanh(float x) {
    \\    const float k = 0.7978845608028654f;
    \\    float inner = clamp(k * (x + 0.044715f * x * x * x), -20.0f, 20.0f);
    \\    return 0.5f * x * (1.0f + tanh(inner));
    \\}
    \\
    \\// 4 simdgroups per threadgroup (128 threads), 4 rows per simdgroup (16 rows/TG),
    \\// 2x unrolled coalesced half4 loads, FP32 accumulation.
    \\// cols must be a multiple of 256 (true for 1024 and 4096).
    \\kernel void pocket_fp16_gemv(
    \\    device const half4*  W   [[buffer(0)]],
    \\    device const float4* x   [[buffer(1)]],
    \\    device float*        out [[buffer(2)]],
    \\    constant GemvParams& p   [[buffer(3)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint r0 = (tgid * 4u + sg_id) * 4u;
    \\    if (r0 >= p.rows) return;
    \\
    \\    uint cols4 = p.cols >> 2u;
    \\    uint r1 = min(r0 + 1u, p.rows - 1u);
    \\    uint r2 = min(r0 + 2u, p.rows - 1u);
    \\    uint r3 = min(r0 + 3u, p.rows - 1u);
    \\
    \\    device const half4* w0 = W + (size_t)r0 * cols4;
    \\    device const half4* w1 = W + (size_t)r1 * cols4;
    \\    device const half4* w2 = W + (size_t)r2 * cols4;
    \\    device const half4* w3 = W + (size_t)r3 * cols4;
    \\
    \\    float4 acc = float4(0.0f);
    \\    for (uint k = lane; k < cols4; k += 64u) {
    \\        float4 xv0 = x[k];
    \\        float4 xv1 = x[k + 32u];
    \\        acc.x += dot(float4(w0[k]), xv0) + dot(float4(w0[k + 32u]), xv1);
    \\        acc.y += dot(float4(w1[k]), xv0) + dot(float4(w1[k + 32u]), xv1);
    \\        acc.z += dot(float4(w2[k]), xv0) + dot(float4(w2[k + 32u]), xv1);
    \\        acc.w += dot(float4(w3[k]), xv0) + dot(float4(w3[k + 32u]), xv1);
    \\    }
    \\
    \\    float s0 = simd_sum(acc.x);
    \\    float s1 = simd_sum(acc.y);
    \\    float s2 = simd_sum(acc.z);
    \\    float s3 = simd_sum(acc.w);
    \\
    \\    if (lane == 0u) {
    \\        out[r0] = s0;
    \\        if (r0 + 1u < p.rows) out[r0 + 1u] = s1;
    \\        if (r0 + 2u < p.rows) out[r0 + 2u] = s2;
    \\        if (r0 + 3u < p.rows) out[r0 + 3u] = s3;
    \\    }
    \\}
    \\
    \\// Fused FP16 GEMV + residual add: out[r] += dot(W[r], x)
    \\kernel void pocket_fp16_gemv_add(
    \\    device const half4*  W   [[buffer(0)]],
    \\    device const float4* x   [[buffer(1)]],
    \\    device float*        out [[buffer(2)]],
    \\    constant GemvParams& p   [[buffer(3)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint r0 = (tgid * 4u + sg_id) * 4u;
    \\    if (r0 >= p.rows) return;
    \\
    \\    uint cols4 = p.cols >> 2u;
    \\    uint r1 = min(r0 + 1u, p.rows - 1u);
    \\    uint r2 = min(r0 + 2u, p.rows - 1u);
    \\    uint r3 = min(r0 + 3u, p.rows - 1u);
    \\
    \\    device const half4* w0 = W + (size_t)r0 * cols4;
    \\    device const half4* w1 = W + (size_t)r1 * cols4;
    \\    device const half4* w2 = W + (size_t)r2 * cols4;
    \\    device const half4* w3 = W + (size_t)r3 * cols4;
    \\
    \\    float4 acc = float4(0.0f);
    \\    for (uint k = lane; k < cols4; k += 64u) {
    \\        float4 xv0 = x[k];
    \\        float4 xv1 = x[k + 32u];
    \\        acc.x += dot(float4(w0[k]), xv0) + dot(float4(w0[k + 32u]), xv1);
    \\        acc.y += dot(float4(w1[k]), xv0) + dot(float4(w1[k + 32u]), xv1);
    \\        acc.z += dot(float4(w2[k]), xv0) + dot(float4(w2[k + 32u]), xv1);
    \\        acc.w += dot(float4(w3[k]), xv0) + dot(float4(w3[k + 32u]), xv1);
    \\    }
    \\
    \\    float s0 = simd_sum(acc.x);
    \\    float s1 = simd_sum(acc.y);
    \\    float s2 = simd_sum(acc.z);
    \\    float s3 = simd_sum(acc.w);
    \\
    \\    if (lane == 0u) {
    \\        out[r0] += s0;
    \\        if (r0 + 1u < p.rows) out[r0 + 1u] += s1;
    \\        if (r0 + 2u < p.rows) out[r0 + 2u] += s2;
    \\        if (r0 + 3u < p.rows) out[r0 + 3u] += s3;
    \\    }
    \\}
    \\
    \\// Fused FP16 GEMV + GELU(tanh): out[r] = gelu_tanh(dot(W[r], x))
    \\kernel void pocket_fp16_gemv_gelu(
    \\    device const half4*  W   [[buffer(0)]],
    \\    device const float4* x   [[buffer(1)]],
    \\    device float*        out [[buffer(2)]],
    \\    constant GemvParams& p   [[buffer(3)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    uint r0 = (tgid * 4u + sg_id) * 4u;
    \\    if (r0 >= p.rows) return;
    \\
    \\    uint cols4 = p.cols >> 2u;
    \\    uint r1 = min(r0 + 1u, p.rows - 1u);
    \\    uint r2 = min(r0 + 2u, p.rows - 1u);
    \\    uint r3 = min(r0 + 3u, p.rows - 1u);
    \\
    \\    device const half4* w0 = W + (size_t)r0 * cols4;
    \\    device const half4* w1 = W + (size_t)r1 * cols4;
    \\    device const half4* w2 = W + (size_t)r2 * cols4;
    \\    device const half4* w3 = W + (size_t)r3 * cols4;
    \\
    \\    float4 acc = float4(0.0f);
    \\    for (uint k = lane; k < cols4; k += 64u) {
    \\        float4 xv0 = x[k];
    \\        float4 xv1 = x[k + 32u];
    \\        acc.x += dot(float4(w0[k]), xv0) + dot(float4(w0[k + 32u]), xv1);
    \\        acc.y += dot(float4(w1[k]), xv0) + dot(float4(w1[k + 32u]), xv1);
    \\        acc.z += dot(float4(w2[k]), xv0) + dot(float4(w2[k + 32u]), xv1);
    \\        acc.w += dot(float4(w3[k]), xv0) + dot(float4(w3[k + 32u]), xv1);
    \\    }
    \\
    \\    float s0 = simd_sum(acc.x);
    \\    float s1 = simd_sum(acc.y);
    \\    float s2 = simd_sum(acc.z);
    \\    float s3 = simd_sum(acc.w);
    \\
    \\    if (lane == 0u) {
    \\        out[r0] = gelu_tanh(s0);
    \\        if (r0 + 1u < p.rows) out[r0 + 1u] = gelu_tanh(s1);
    \\        if (r0 + 2u < p.rows) out[r0 + 2u] = gelu_tanh(s2);
    \\        if (r0 + 3u < p.rows) out[r0 + 3u] = gelu_tanh(s3);
    \\    }
    \\}
    \\
    \\// LayerNorm for n = 1024 using 1 threadgroup of 256 threads (8 simdgroups).
    \\kernel void pocket_layernorm(
    \\    device const float* x   [[buffer(0)]],
    \\    device const float* w   [[buffer(1)]],
    \\    device const float* b   [[buffer(2)]],
    \\    device float*       out [[buffer(3)]],
    \\    constant LayerNormParams& p [[buffer(4)]],
    \\    uint tid   [[thread_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    threadgroup float sg_sums[8];
    \\
    \\    float local_sum = 0.0f;
    \\    for (uint i = tid; i < p.n; i += 256u) {
    \\        local_sum += x[i];
    \\    }
    \\    float s = simd_sum(local_sum);
    \\    if (lane == 0u) sg_sums[sg_id] = s;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    float mean = 0.0f;
    \\    if (sg_id == 0u) {
    \\        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
    \\        float total = simd_sum(v);
    \\        if (lane == 0u) sg_sums[0] = total / float(p.n);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    mean = sg_sums[0];
    \\
    \\    float local_var = 0.0f;
    \\    for (uint i = tid; i < p.n; i += 256u) {
    \\        float d = x[i] - mean;
    \\        local_var += d * d;
    \\    }
    \\    float vs = simd_sum(local_var);
    \\    if (lane == 0u) sg_sums[sg_id] = vs;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (sg_id == 0u) {
    \\        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
    \\        float total_v = simd_sum(v);
    \\        if (lane == 0u) sg_sums[0] = rsqrt(total_v / float(p.n) + p.eps);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float inv_std = sg_sums[0];
    \\
    \\    for (uint i = tid; i < p.n; i += 256u) {
    \\        out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    \\    }
    \\}
    \\
    \\// Interleaved RoPE on Q, K + write K, V into KV cache.
    \\// Grid: (16, 1, 1) [heads], Threadgroup: (32, 1, 1) [head_dim / 2 pairs].
    \\kernel void pocket_rope_kv_write(
    \\    device float* qkv  [[buffer(0)]],
    \\    device float* kv_k [[buffer(1)]],
    \\    device float* kv_v [[buffer(2)]],
    \\    constant RopeKvParams& p [[buffer(3)]],
    \\    uint h    [[threadgroup_position_in_grid]],
    \\    uint pair [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint D = 1024u;
    \\    const uint HD = 64u;
    \\    const float scale = -9.210340371976184f * (2.0f / 64.0f); // -log(10000) * 2 / 64
    \\    float freq = exp(float(pair) * scale);
    \\    float angle = float(p.pos) * freq;
    \\    float c = cos(angle);
    \\    float s = sin(angle);
    \\
    \\    uint base = h * HD + 2u * pair;
    \\    // Q
    \\    float qr = qkv[base];
    \\    float qi = qkv[base + 1u];
    \\    qkv[base]      = qr * c - qi * s;
    \\    qkv[base + 1u] = qr * s + qi * c;
    \\
    \\    // K
    \\    float kr = qkv[D + base];
    \\    float ki = qkv[D + base + 1u];
    \\    float kr_rot = kr * c - ki * s;
    \\    float ki_rot = kr * s + ki * c;
    \\
    \\    size_t kv_off = ((size_t)p.layer_idx * p.max_seq + p.pos) * D + base;
    \\    kv_k[kv_off]      = kr_rot;
    \\    kv_k[kv_off + 1u] = ki_rot;
    \\
    \\    // V
    \\    kv_v[kv_off]      = qkv[2u * D + base];
    \\    kv_v[kv_off + 1u] = qkv[2u * D + base + 1u];
    \\}
    \\
    \\// Causal multi-head attention with online softmax.
    \\// Grid: (16, 1, 1) [heads], Threadgroup: (32, 1, 1) [1 simdgroup per head, 2 dims/lane].
    \\kernel void pocket_causal_attn(
    \\    device const float* qkv  [[buffer(0)]],
    \\    device const float* kv_k [[buffer(1)]],
    \\    device const float* kv_v [[buffer(2)]],
    \\    device float*       out  [[buffer(3)]],
    \\    constant CausalAttnParams& p [[buffer(4)]],
    \\    uint h    [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint D = 1024u;
    \\    const uint HD = 64u;
    \\    uint h_off = h * HD;
    \\
    \\    float q0 = qkv[h_off + lane];
    \\    float q1 = qkv[h_off + lane + 32u];
    \\
    \\    size_t layer_base = (size_t)p.layer_idx * p.max_seq * D + h_off;
    \\
    \\    float m_val = -INFINITY;
    \\    float l_val = 0.0f;
    \\    float acc0 = 0.0f;
    \\    float acc1 = 0.0f;
    \\
    \\    for (uint t = 0u; t < p.total_k; ++t) {
    \\        size_t off = layer_base + (size_t)t * D;
    \\        float k0 = kv_k[off + lane];
    \\        float k1 = kv_k[off + lane + 32u];
    \\        float score = simd_sum(q0 * k0 + q1 * k1) * p.inv_sqrt_d;
    \\
    \\        float new_max = max(m_val, score);
    \\        float alpha = exp(m_val - new_max);
    \\        float beta = exp(score - new_max);
    \\        l_val = l_val * alpha + beta;
    \\
    \\        float v0 = kv_v[off + lane];
    \\        float v1 = kv_v[off + lane + 32u];
    \\        acc0 = acc0 * alpha + beta * v0;
    \\        acc1 = acc1 * alpha + beta * v1;
    \\        m_val = new_max;
    \\    }
    \\
    \\    float inv_l = 1.0f / l_val;
    \\    out[h_off + lane]       = acc0 * inv_l;
    \\    out[h_off + lane + 32u] = acc1 * inv_l;
    \\}
    \\
    \\// out_eos: dot(w[0..1024], h[0..1024]) + b[0] -> eos_out[0]
    \\kernel void pocket_eos_dot(
    \\    device const float* w       [[buffer(0)]],
    \\    device const float* b       [[buffer(1)]],
    \\    device const float* h       [[buffer(2)]],
    \\    device float*       eos_out [[buffer(3)]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    float acc = 0.0f;
    \\    for (uint i = lane; i < 1024u; i += 32u) {
    \\        acc += w[i] * h[i];
    \\    }
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        eos_out[0] = total + b[0];
    \\    }
    \\}
    \\
    \\// Simple f32 copy (used to feed prefill token embeddings inside a single command buffer).
    \\kernel void pocket_copy_f32(
    \\    device const float* src [[buffer(0)]],
    \\    device float*       dst [[buffer(1)]],
    \\    constant CopyParams& p  [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid < p.n) {
    \\        dst[gid] = src[gid];
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// Batched Prefill Kernels (FP16 GEMM with FP32 accumulation + batched ops)
    \\// ============================================================================
    \\
    \\// Tiled FP16->FP32 GEMM: C[M, N] = A[M, K] * W[N, K]^T
    \\// A is f32 (converted to half in shared mem), W is half [N, K] (row-major, transposed via simdgroup_load),
    \\// C is f32. 64x64 output tile per threadgroup, 128 threads = 4 simdgroups (each 32x32 = 4x4 of 8x8).
    \\union PocketGemmSmem {
    \\    struct {
    \\        half As[64][36];
    \\        half Bs[64][36];
    \\    } ab;
    \\    float Cs[32][64];
    \\};
    \\
    \\kernel void pocket_fp16_gemm(
    \\    device const float* A   [[buffer(0)]],
    \\    device const half*  W   [[buffer(1)]],
    \\    device float*       C   [[buffer(2)]],
    \\    constant GemmParams& p  [[buffer(3)]],
    \\    uint2 tgid              [[threadgroup_position_in_grid]],
    \\    uint  tid               [[thread_index_in_threadgroup]],
    \\    uint  sg_id             [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    const uint m0 = tgid.y * 64u;
    \\    const uint n0 = tgid.x * 64u;
    \\    const uint M = p.M;
    \\    const uint N = p.N;
    \\    const uint K = p.K;
    \\    if (m0 >= M || n0 >= N) return;
    \\
    \\    threadgroup PocketGemmSmem smem;
    \\
    \\    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint sg_m = (sg_id >> 1u) * 32u;
    \\    const uint sg_n = (sg_id & 1u) * 32u;
    \\
    \\    const uint row_l = tid >> 1u;         // 0..63
    \\    const uint col_l = (tid & 1u) << 4u;  // 0 or 16
    \\
    \\    for (uint k0 = 0u; k0 < K; k0 += 32u) {
    \\        // Load A tile [64, 32] -> As[row_l][col_l..col_l+15]
    \\        uint gm = m0 + row_l;
    \\        if (gm < M) {
    \\            device const float4* a4 = (device const float4*)(A + (size_t)gm * K + k0 + col_l);
    \\            threadgroup half4* dst4 = (threadgroup half4*)(&smem.ab.As[row_l][col_l]);
    \\            dst4[0] = half4(a4[0]);
    \\            dst4[1] = half4(a4[1]);
    \\            dst4[2] = half4(a4[2]);
    \\            dst4[3] = half4(a4[3]);
    \\        } else {
    \\            threadgroup half4* dst4 = (threadgroup half4*)(&smem.ab.As[row_l][col_l]);
    \\            dst4[0] = half4(0.0h);
    \\            dst4[1] = half4(0.0h);
    \\            dst4[2] = half4(0.0h);
    \\            dst4[3] = half4(0.0h);
    \\        }
    \\
    \\        // Load W tile [64, 32] (row-major [N, K]) -> Bs[row_l][col_l..col_l+15]
    \\        uint gn_b = n0 + row_l;
    \\        if (gn_b < N) {
    \\            device const half4* b4 = (device const half4*)(W + (size_t)gn_b * K + k0 + col_l);
    \\            threadgroup half4* dst4 = (threadgroup half4*)(&smem.ab.Bs[row_l][col_l]);
    \\            dst4[0] = b4[0];
    \\            dst4[1] = b4[1];
    \\            dst4[2] = b4[2];
    \\            dst4[3] = b4[3];
    \\        } else {
    \\            threadgroup half4* dst4 = (threadgroup half4*)(&smem.ab.Bs[row_l][col_l]);
    \\            dst4[0] = half4(0.0h);
    \\            dst4[1] = half4(0.0h);
    \\            dst4[2] = half4(0.0h);
    \\            dst4[3] = half4(0.0h);
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma unroll
    \\        for (uint kk = 0u; kk < 32u; kk += 8u) {
    \\            simdgroup_half8x8 a0, a1, a2, a3;
    \\            simdgroup_half8x8 b0, b1, b2, b3;
    \\            simdgroup_load(a0, &smem.ab.As[sg_m + 0u][kk],  36u);
    \\            simdgroup_load(a1, &smem.ab.As[sg_m + 8u][kk],  36u);
    \\            simdgroup_load(a2, &smem.ab.As[sg_m + 16u][kk], 36u);
    \\            simdgroup_load(a3, &smem.ab.As[sg_m + 24u][kk], 36u);
    \\            simdgroup_load(b0, &smem.ab.Bs[sg_n + 0u][kk],  36u, ulong2(0), true);
    \\            simdgroup_load(b1, &smem.ab.Bs[sg_n + 8u][kk],  36u, ulong2(0), true);
    \\            simdgroup_load(b2, &smem.ab.Bs[sg_n + 16u][kk], 36u, ulong2(0), true);
    \\            simdgroup_load(b3, &smem.ab.Bs[sg_n + 24u][kk], 36u, ulong2(0), true);
    \\
    \\            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
    \\            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
    \\            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
    \\            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
    \\            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
    \\            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    \\            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
    \\            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
    \\            simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
    \\            simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
    \\            simdgroup_multiply_accumulate(acc22, a2, b2, acc22);
    \\            simdgroup_multiply_accumulate(acc23, a2, b3, acc23);
    \\            simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
    \\            simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
    \\            simdgroup_multiply_accumulate(acc32, a3, b2, acc32);
    \\            simdgroup_multiply_accumulate(acc33, a3, b3, acc33);
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    const uint cs_row_base = (sg_id >> 1u) * 16u;
    \\    const uint ep_row = tid >> 2u;         // 0..31
    \\    const uint ep_col = (tid & 3u) << 4u;  // 0, 16, 32, 48
    \\
    \\    // Epilogue pass 0: rows [0..15] of each simdgroup's 32-row block
    \\    simdgroup_store(acc00, &smem.Cs[cs_row_base + 0u][sg_n + 0u],  64u);
    \\    simdgroup_store(acc01, &smem.Cs[cs_row_base + 0u][sg_n + 8u],  64u);
    \\    simdgroup_store(acc02, &smem.Cs[cs_row_base + 0u][sg_n + 16u], 64u);
    \\    simdgroup_store(acc03, &smem.Cs[cs_row_base + 0u][sg_n + 24u], 64u);
    \\    simdgroup_store(acc10, &smem.Cs[cs_row_base + 8u][sg_n + 0u],  64u);
    \\    simdgroup_store(acc11, &smem.Cs[cs_row_base + 8u][sg_n + 8u],  64u);
    \\    simdgroup_store(acc12, &smem.Cs[cs_row_base + 8u][sg_n + 16u], 64u);
    \\    simdgroup_store(acc13, &smem.Cs[cs_row_base + 8u][sg_n + 24u], 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    {
    \\        uint gm = m0 + ((ep_row < 16u) ? ep_row : (ep_row + 16u));
    \\        if (gm < M) {
    \\            device float* c_row = C + (size_t)gm * N;
    \\            for (uint i = 0u; i < 16u; ++i) {
    \\                uint c_local = ep_col + i;
    \\                uint gn = n0 + c_local;
    \\                if (gn < N) {
    \\                    float v = smem.Cs[ep_row][c_local];
    \\                    if (p.mode == 1u) {
    \\                        c_row[gn] += v;
    \\                    } else if (p.mode == 2u) {
    \\                        c_row[gn] = gelu_tanh(v);
    \\                    } else {
    \\                        c_row[gn] = v;
    \\                    }
    \\                }
    \\            }
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    // Epilogue pass 1: rows [16..31] of each simdgroup's 32-row block
    \\    simdgroup_store(acc20, &smem.Cs[cs_row_base + 0u][sg_n + 0u],  64u);
    \\    simdgroup_store(acc21, &smem.Cs[cs_row_base + 0u][sg_n + 8u],  64u);
    \\    simdgroup_store(acc22, &smem.Cs[cs_row_base + 0u][sg_n + 16u], 64u);
    \\    simdgroup_store(acc23, &smem.Cs[cs_row_base + 0u][sg_n + 24u], 64u);
    \\    simdgroup_store(acc30, &smem.Cs[cs_row_base + 8u][sg_n + 0u],  64u);
    \\    simdgroup_store(acc31, &smem.Cs[cs_row_base + 8u][sg_n + 8u],  64u);
    \\    simdgroup_store(acc32, &smem.Cs[cs_row_base + 8u][sg_n + 16u], 64u);
    \\    simdgroup_store(acc33, &smem.Cs[cs_row_base + 8u][sg_n + 24u], 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    {
    \\        uint gm = m0 + ((ep_row < 16u) ? (ep_row + 16u) : (ep_row + 32u));
    \\        if (gm < M) {
    \\            device float* c_row = C + (size_t)gm * N;
    \\            for (uint i = 0u; i < 16u; ++i) {
    \\                uint c_local = ep_col + i;
    \\                uint gn = n0 + c_local;
    \\                if (gn < N) {
    \\                    float v = smem.Cs[ep_row][c_local];
    \\                    if (p.mode == 1u) {
    \\                        c_row[gn] += v;
    \\                    } else if (p.mode == 2u) {
    \\                        c_row[gn] = gelu_tanh(v);
    \\                    } else {
    \\                        c_row[gn] = v;
    \\                    }
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\// Batched LayerNorm: Grid (M, 1, 1), TG (256, 1, 1).
    \\kernel void pocket_layernorm_batched(
    \\    device const float* x   [[buffer(0)]],
    \\    device const float* w   [[buffer(1)]],
    \\    device const float* b   [[buffer(2)]],
    \\    device float*       out [[buffer(3)]],
    \\    constant LayerNormParams& p [[buffer(4)]],
    \\    uint row   [[threadgroup_position_in_grid]],
    \\    uint tid   [[thread_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    threadgroup float sg_sums[8];
    \\    device const float* xr = x + (size_t)row * p.n;
    \\    device float* outr = out + (size_t)row * p.n;
    \\
    \\    float local_sum = 0.0f;
    \\    for (uint i = tid; i < p.n; i += 256u) {
    \\        local_sum += xr[i];
    \\    }
    \\    float s = simd_sum(local_sum);
    \\    if (lane == 0u) sg_sums[sg_id] = s;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (sg_id == 0u) {
    \\        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
    \\        float total = simd_sum(v);
    \\        if (lane == 0u) sg_sums[0] = total / float(p.n);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float mean = sg_sums[0];
    \\
    \\    float local_var = 0.0f;
    \\    for (uint i = tid; i < p.n; i += 256u) {
    \\        float d = xr[i] - mean;
    \\        local_var += d * d;
    \\    }
    \\    float vs = simd_sum(local_var);
    \\    if (lane == 0u) sg_sums[sg_id] = vs;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (sg_id == 0u) {
    \\        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
    \\        float total_v = simd_sum(v);
    \\        if (lane == 0u) sg_sums[0] = rsqrt(total_v / float(p.n) + p.eps);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float inv_std = sg_sums[0];
    \\
    \\    for (uint i = tid; i < p.n; i += 256u) {
    \\        outr[i] = (xr[i] - mean) * inv_std * w[i] + b[i];
    \\    }
    \\}
    \\
    \\// Batched interleaved RoPE on Q, K + scatter K, V into KV cache.
    \\// Grid: (16, M, 1) [heads, seq_len], Threadgroup: (32, 1, 1) [head_dim / 2 pairs].
    \\kernel void pocket_rope_kv_write_batched(
    \\    device float* qkv  [[buffer(0)]],
    \\    device float* kv_k [[buffer(1)]],
    \\    device float* kv_v [[buffer(2)]],
    \\    constant RopeKvBatchedParams& p [[buffer(3)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  pair [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint h = tgid.x;
    \\    const uint m = tgid.y;
    \\    const uint pos = p.start_pos + m;
    \\    const uint D = 1024u;
    \\    const uint HD = 64u;
    \\    const float scale = -9.210340371976184f * (2.0f / 64.0f);
    \\    float freq = exp(float(pair) * scale);
    \\    float angle = float(pos) * freq;
    \\    float c = cos(angle);
    \\    float s = sin(angle);
    \\
    \\    device float* qkv_row = qkv + (size_t)m * (3u * D);
    \\    uint base = h * HD + 2u * pair;
    \\    // Q
    \\    float qr = qkv_row[base];
    \\    float qi = qkv_row[base + 1u];
    \\    qkv_row[base]      = qr * c - qi * s;
    \\    qkv_row[base + 1u] = qr * s + qi * c;
    \\
    \\    // K
    \\    float kr = qkv_row[D + base];
    \\    float ki = qkv_row[D + base + 1u];
    \\    float kr_rot = kr * c - ki * s;
    \\    float ki_rot = kr * s + ki * c;
    \\
    \\    size_t kv_off = ((size_t)p.layer_idx * p.max_seq + pos) * D + base;
    \\    kv_k[kv_off]      = kr_rot;
    \\    kv_k[kv_off + 1u] = ki_rot;
    \\
    \\    // V
    \\    kv_v[kv_off]      = qkv_row[2u * D + base];
    \\    kv_v[kv_off + 1u] = qkv_row[2u * D + base + 1u];
    \\}
    \\
    \\// Batched causal multi-head attention with online softmax.
    \\// Grid: (16, M, 1) [heads, seq_len], Threadgroup: (32, 1, 1) [1 simdgroup per head, 2 dims/lane].
    \\kernel void pocket_causal_attn_batched(
    \\    device const float* qkv  [[buffer(0)]],
    \\    device const float* kv_k [[buffer(1)]],
    \\    device const float* kv_v [[buffer(2)]],
    \\    device float*       out  [[buffer(3)]],
    \\    constant CausalAttnBatchedParams& p [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  lane [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint h = tgid.x;
    \\    const uint m = tgid.y;
    \\    const uint total_k = p.start_pos + m + 1u;
    \\    const uint D = 1024u;
    \\    const uint HD = 64u;
    \\    uint h_off = h * HD;
    \\
    \\    device const float* q_row = qkv + (size_t)m * (3u * D) + h_off;
    \\    float q0 = q_row[lane];
    \\    float q1 = q_row[lane + 32u];
    \\
    \\    size_t layer_base = (size_t)p.layer_idx * p.max_seq * D + h_off;
    \\
    \\    float m_val = -INFINITY;
    \\    float l_val = 0.0f;
    \\    float acc0 = 0.0f;
    \\    float acc1 = 0.0f;
    \\
    \\    for (uint t = 0u; t < total_k; ++t) {
    \\        size_t off = layer_base + (size_t)t * D;
    \\        float k0 = kv_k[off + lane];
    \\        float k1 = kv_k[off + lane + 32u];
    \\        float score = simd_sum(q0 * k0 + q1 * k1) * p.inv_sqrt_d;
    \\
    \\        float new_max = max(m_val, score);
    \\        float alpha = exp(m_val - new_max);
    \\        float beta = exp(score - new_max);
    \\        l_val = l_val * alpha + beta;
    \\
    \\        float v0 = kv_v[off + lane];
    \\        float v1 = kv_v[off + lane + 32u];
    \\        acc0 = acc0 * alpha + beta * v0;
    \\        acc1 = acc1 * alpha + beta * v1;
    \\        m_val = new_max;
    \\    }
    \\
    \\    float inv_l = 1.0f / l_val;
    \\    device float* out_row = out + (size_t)m * D + h_off;
    \\    out_row[lane]       = acc0 * inv_l;
    \\    out_row[lane + 32u] = acc1 * inv_l;
    \\}
;

pub const MetalPocketModel = struct {
    allocator: std.mem.Allocator,
    ctx: metal.MetalContext,
    library: *anyopaque,

    // Pipelines
    pipe_gemv: *anyopaque,
    pipe_gemv_add: *anyopaque,
    pipe_gemv_gelu: *anyopaque,
    pipe_layernorm: *anyopaque,
    pipe_rope_kv: *anyopaque,
    pipe_causal_attn: *anyopaque,
    pipe_eos_dot: *anyopaque,
    pipe_copy_f32: *anyopaque,
    pipe_gemm: *anyopaque,
    pipe_layernorm_batched: *anyopaque,
    pipe_rope_kv_batched: *anyopaque,
    pipe_causal_attn_batched: *anyopaque,

    // Model weight buffers (shared unified memory)
    weights_fp16_buf: *anyopaque, // ~576 MiB: all 24 layers' in_proj, out_proj, linear1, linear2 in FP16
    norms_f32_buf: *anyopaque, // all 24 layers' norm1/norm2 + out_norm + out_eos in FP32

    // Activation scratch buffers (shared unified memory)
    x_buf: *anyopaque, // [D_MODEL] f32
    x_norm_buf: *anyopaque, // [D_MODEL] f32
    qkv_buf: *anyopaque, // [3 * D_MODEL] f32
    attn_out_buf: *anyopaque, // [D_MODEL] f32
    ff_mid_buf: *anyopaque, // [FF_DIM] f32
    h_out_buf: *anyopaque, // [D_MODEL] f32 (after out_norm)
    eos_out_buf: *anyopaque, // [1] f32

    // KV Cache buffers (allocated lazily or resized to max_seq)
    kv_k_buf: ?*anyopaque = null,
    kv_v_buf: ?*anyopaque = null,
    kv_max_seq: usize = 0,
    kv_seq_len: usize = 0,

    pub fn init(allocator: std.mem.Allocator, cpu_model: *const pocket.FlowLmModel) !MetalPocketModel {
        if (builtin.os.tag != .macos) return metal.MetalError.MetalUnavailable;

        var ctx = try metal.MetalContext.init(allocator);
        errdefer ctx.deinit();

        const library = try ctx.compileLibrary(msl_pocket_source);
        errdefer ctx.releaseObject(library);

        const pipe_gemv = try ctx.createPipeline(library, "pocket_fp16_gemv");
        errdefer ctx.releaseObject(pipe_gemv);
        const pipe_gemv_add = try ctx.createPipeline(library, "pocket_fp16_gemv_add");
        errdefer ctx.releaseObject(pipe_gemv_add);
        const pipe_gemv_gelu = try ctx.createPipeline(library, "pocket_fp16_gemv_gelu");
        errdefer ctx.releaseObject(pipe_gemv_gelu);
        const pipe_layernorm = try ctx.createPipeline(library, "pocket_layernorm");
        errdefer ctx.releaseObject(pipe_layernorm);
        const pipe_rope_kv = try ctx.createPipeline(library, "pocket_rope_kv_write");
        errdefer ctx.releaseObject(pipe_rope_kv);
        const pipe_causal_attn = try ctx.createPipeline(library, "pocket_causal_attn");
        errdefer ctx.releaseObject(pipe_causal_attn);
        const pipe_eos_dot = try ctx.createPipeline(library, "pocket_eos_dot");
        errdefer ctx.releaseObject(pipe_eos_dot);
        const pipe_copy_f32 = try ctx.createPipeline(library, "pocket_copy_f32");
        errdefer ctx.releaseObject(pipe_copy_f32);
        const pipe_gemm = try ctx.createPipeline(library, "pocket_fp16_gemm");
        errdefer ctx.releaseObject(pipe_gemm);
        const pipe_layernorm_batched = try ctx.createPipeline(library, "pocket_layernorm_batched");
        errdefer ctx.releaseObject(pipe_layernorm_batched);
        const pipe_rope_kv_batched = try ctx.createPipeline(library, "pocket_rope_kv_write_batched");
        errdefer ctx.releaseObject(pipe_rope_kv_batched);
        const pipe_causal_attn_batched = try ctx.createPipeline(library, "pocket_causal_attn_batched");
        errdefer ctx.releaseObject(pipe_causal_attn_batched);

        // Allocate FP16 weights buffer and convert F32 -> F16
        const total_fp16_bytes = NUM_LAYERS * LAYER_FP16_BYTES;
        const weights_fp16_buf = try ctx.createSharedBuffer(total_fp16_bytes);
        errdefer ctx.releaseBuffer(weights_fp16_buf);

        const w_ptr: [*]f16 = @ptrCast(@alignCast(ctx.bufferContents(weights_fp16_buf) orelse return metal.MetalError.BufferCreationFailed));
        for (0..NUM_LAYERS) |l| {
            const lw = &cpu_model.layers[l];
            const base = l * LAYER_FP16_ELEMS;
            convertF32ToF16(w_ptr + base, lw.in_proj_w.ptr, IN_PROJ_ELEMS);
            convertF32ToF16(w_ptr + base + IN_PROJ_ELEMS, lw.out_proj_w.ptr, OUT_PROJ_ELEMS);
            convertF32ToF16(w_ptr + base + IN_PROJ_ELEMS + OUT_PROJ_ELEMS, lw.linear1_w.ptr, LINEAR1_ELEMS);
            convertF32ToF16(w_ptr + base + IN_PROJ_ELEMS + OUT_PROJ_ELEMS + LINEAR1_ELEMS, lw.linear2_w.ptr, LINEAR2_ELEMS);
        }

        // Allocate FP32 norms + out_norm + out_eos buffer
        const norms_f32_buf = try ctx.createSharedBuffer(TOTAL_NORM_ELEMS * @sizeOf(f32));
        errdefer ctx.releaseBuffer(norms_f32_buf);

        const n_ptr: [*]f32 = @ptrCast(@alignCast(ctx.bufferContents(norms_f32_buf) orelse return metal.MetalError.BufferCreationFailed));
        for (0..NUM_LAYERS) |l| {
            const lw = &cpu_model.layers[l];
            const base = l * LAYER_NORM_ELEMS;
            copyF32View(n_ptr + base, lw.norm1_w, D_MODEL);
            copyF32View(n_ptr + base + D_MODEL, lw.norm1_b, D_MODEL);
            copyF32View(n_ptr + base + 2 * D_MODEL, lw.norm2_w, D_MODEL);
            copyF32View(n_ptr + base + 3 * D_MODEL, lw.norm2_b, D_MODEL);
        }
        const tail_base = NUM_LAYERS * LAYER_NORM_ELEMS;
        copyF32View(n_ptr + tail_base, cpu_model.out_norm_w, D_MODEL);
        copyF32View(n_ptr + tail_base + D_MODEL, cpu_model.out_norm_b, D_MODEL);
        copyF32View(n_ptr + tail_base + 2 * D_MODEL, cpu_model.out_eos_w, D_MODEL);
        n_ptr[tail_base + 3 * D_MODEL] = cpu_model.out_eos_b.get(0);

        // Scratch buffers
        const x_buf = try ctx.createSharedBuffer(D_MODEL * @sizeOf(f32));
        errdefer ctx.releaseBuffer(x_buf);
        const x_norm_buf = try ctx.createSharedBuffer(D_MODEL * @sizeOf(f32));
        errdefer ctx.releaseBuffer(x_norm_buf);
        const qkv_buf = try ctx.createSharedBuffer(3 * D_MODEL * @sizeOf(f32));
        errdefer ctx.releaseBuffer(qkv_buf);
        const attn_out_buf = try ctx.createSharedBuffer(D_MODEL * @sizeOf(f32));
        errdefer ctx.releaseBuffer(attn_out_buf);
        const ff_mid_buf = try ctx.createSharedBuffer(FF_DIM * @sizeOf(f32));
        errdefer ctx.releaseBuffer(ff_mid_buf);
        const h_out_buf = try ctx.createSharedBuffer(D_MODEL * @sizeOf(f32));
        errdefer ctx.releaseBuffer(h_out_buf);
        const eos_out_buf = try ctx.createSharedBuffer(@sizeOf(f32));
        errdefer ctx.releaseBuffer(eos_out_buf);

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .library = library,
            .pipe_gemv = pipe_gemv,
            .pipe_gemv_add = pipe_gemv_add,
            .pipe_gemv_gelu = pipe_gemv_gelu,
            .pipe_layernorm = pipe_layernorm,
            .pipe_rope_kv = pipe_rope_kv,
            .pipe_causal_attn = pipe_causal_attn,
            .pipe_eos_dot = pipe_eos_dot,
            .pipe_copy_f32 = pipe_copy_f32,
            .pipe_gemm = pipe_gemm,
            .pipe_layernorm_batched = pipe_layernorm_batched,
            .pipe_rope_kv_batched = pipe_rope_kv_batched,
            .pipe_causal_attn_batched = pipe_causal_attn_batched,
            .weights_fp16_buf = weights_fp16_buf,
            .norms_f32_buf = norms_f32_buf,
            .x_buf = x_buf,
            .x_norm_buf = x_norm_buf,
            .qkv_buf = qkv_buf,
            .attn_out_buf = attn_out_buf,
            .ff_mid_buf = ff_mid_buf,
            .h_out_buf = h_out_buf,
            .eos_out_buf = eos_out_buf,
        };
    }

    pub fn deinit(self: *MetalPocketModel) void {
        if (self.kv_k_buf) |b| self.ctx.releaseBuffer(b);
        if (self.kv_v_buf) |b| self.ctx.releaseBuffer(b);
        self.ctx.releaseBuffer(self.eos_out_buf);
        self.ctx.releaseBuffer(self.h_out_buf);
        self.ctx.releaseBuffer(self.ff_mid_buf);
        self.ctx.releaseBuffer(self.attn_out_buf);
        self.ctx.releaseBuffer(self.qkv_buf);
        self.ctx.releaseBuffer(self.x_norm_buf);
        self.ctx.releaseBuffer(self.x_buf);
        self.ctx.releaseBuffer(self.norms_f32_buf);
        self.ctx.releaseBuffer(self.weights_fp16_buf);
        self.ctx.releaseObject(self.pipe_causal_attn_batched);
        self.ctx.releaseObject(self.pipe_rope_kv_batched);
        self.ctx.releaseObject(self.pipe_layernorm_batched);
        self.ctx.releaseObject(self.pipe_gemm);
        self.ctx.releaseObject(self.pipe_copy_f32);
        self.ctx.releaseObject(self.pipe_eos_dot);
        self.ctx.releaseObject(self.pipe_causal_attn);
        self.ctx.releaseObject(self.pipe_rope_kv);
        self.ctx.releaseObject(self.pipe_layernorm);
        self.ctx.releaseObject(self.pipe_gemv_gelu);
        self.ctx.releaseObject(self.pipe_gemv_add);
        self.ctx.releaseObject(self.pipe_gemv);
        self.ctx.releaseObject(self.library);
        self.ctx.deinit();
    }

    /// Ensures KV cache buffers can hold at least `max_seq` positions and resets `kv_seq_len = 0`.
    pub fn resetKvCache(self: *MetalPocketModel, max_seq: usize) !void {
        if (max_seq > self.kv_max_seq) {
            if (self.kv_k_buf) |b| self.ctx.releaseBuffer(b);
            if (self.kv_v_buf) |b| self.ctx.releaseBuffer(b);
            self.kv_k_buf = null;
            self.kv_v_buf = null;
            self.kv_max_seq = 0;

            const bytes = NUM_LAYERS * max_seq * D_MODEL * @sizeOf(f32);
            const k_buf = try self.ctx.createSharedBuffer(bytes);
            errdefer self.ctx.releaseBuffer(k_buf);
            const v_buf = try self.ctx.createSharedBuffer(bytes);

            self.kv_k_buf = k_buf;
            self.kv_v_buf = v_buf;
            self.kv_max_seq = max_seq;
        }
        self.kv_seq_len = 0;
    }

    /// Encodes all 24 transformer layers for a single token at `pos` into `encoder`.
    fn encode24Layers(self: *const MetalPocketModel, encoder: *anyopaque, pos: usize) void {
        const kv_k = self.kv_k_buf.?;
        const kv_v = self.kv_v_buf.?;
        const ln_params = LayerNormParams{ .n = D_MODEL, .eps = 1e-5 };
        const in_proj_params = GemvParams{ .rows = 3 * D_MODEL, .cols = D_MODEL };
        const out_proj_params = GemvParams{ .rows = D_MODEL, .cols = D_MODEL };
        const lin1_params = GemvParams{ .rows = FF_DIM, .cols = D_MODEL };
        const lin2_params = GemvParams{ .rows = D_MODEL, .cols = FF_DIM };
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, HEAD_DIM));

        for (0..NUM_LAYERS) |l| {
            const w_base = l * LAYER_FP16_BYTES;
            const n_base = l * LAYER_NORM_BYTES;

            // 1. norm1: x -> x_norm
            self.ctx.encodeDispatch(
                encoder,
                self.pipe_layernorm,
                &.{
                    .{ .buf = self.x_buf, .index = 0 },
                    .{ .buf = self.norms_f32_buf, .offset = n_base, .index = 1 },
                    .{ .buf = self.norms_f32_buf, .offset = n_base + D_MODEL * @sizeOf(f32), .index = 2 },
                    .{ .buf = self.x_norm_buf, .index = 3 },
                },
                &.{.{ .ptr = &ln_params, .len = @sizeOf(LayerNormParams), .index = 4 }},
                .{ .width = 1, .height = 1, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );

            // 2. in_proj: x_norm -> qkv
            self.ctx.encodeDispatch(
                encoder,
                self.pipe_gemv,
                &.{
                    .{ .buf = self.weights_fp16_buf, .offset = w_base + OFF_IN_PROJ, .index = 0 },
                    .{ .buf = self.x_norm_buf, .index = 1 },
                    .{ .buf = self.qkv_buf, .index = 2 },
                },
                &.{.{ .ptr = &in_proj_params, .len = @sizeOf(GemvParams), .index = 3 }},
                .{ .width = (3 * D_MODEL + 15) / 16, .height = 1, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );

            // 3. RoPE + KV cache write
            const rope_params = RopeKvParams{
                .layer_idx = @intCast(l),
                .max_seq = @intCast(self.kv_max_seq),
                .pos = @intCast(pos),
            };
            self.ctx.encodeDispatch(
                encoder,
                self.pipe_rope_kv,
                &.{
                    .{ .buf = self.qkv_buf, .index = 0 },
                    .{ .buf = kv_k, .index = 1 },
                    .{ .buf = kv_v, .index = 2 },
                },
                &.{.{ .ptr = &rope_params, .len = @sizeOf(RopeKvParams), .index = 3 }},
                .{ .width = NUM_HEADS, .height = 1, .depth = 1 },
                .{ .width = HEAD_DIM / 2, .height = 1, .depth = 1 },
            );

            // 4. Causal attention
            const attn_params = CausalAttnParams{
                .layer_idx = @intCast(l),
                .max_seq = @intCast(self.kv_max_seq),
                .total_k = @intCast(pos + 1),
                .inv_sqrt_d = inv_sqrt_d,
            };
            self.ctx.encodeDispatch(
                encoder,
                self.pipe_causal_attn,
                &.{
                    .{ .buf = self.qkv_buf, .index = 0 },
                    .{ .buf = kv_k, .index = 1 },
                    .{ .buf = kv_v, .index = 2 },
                    .{ .buf = self.attn_out_buf, .index = 3 },
                },
                &.{.{ .ptr = &attn_params, .len = @sizeOf(CausalAttnParams), .index = 4 }},
                .{ .width = NUM_HEADS, .height = 1, .depth = 1 },
                .{ .width = 32, .height = 1, .depth = 1 },
            );

            // 5. out_proj + residual add: x += out_proj(attn_out)
            self.ctx.encodeDispatch(
                encoder,
                self.pipe_gemv_add,
                &.{
                    .{ .buf = self.weights_fp16_buf, .offset = w_base + OFF_OUT_PROJ, .index = 0 },
                    .{ .buf = self.attn_out_buf, .index = 1 },
                    .{ .buf = self.x_buf, .index = 2 },
                },
                &.{.{ .ptr = &out_proj_params, .len = @sizeOf(GemvParams), .index = 3 }},
                .{ .width = (D_MODEL + 15) / 16, .height = 1, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );

            // 6. norm2: x -> x_norm
            self.ctx.encodeDispatch(
                encoder,
                self.pipe_layernorm,
                &.{
                    .{ .buf = self.x_buf, .index = 0 },
                    .{ .buf = self.norms_f32_buf, .offset = n_base + 2 * D_MODEL * @sizeOf(f32), .index = 1 },
                    .{ .buf = self.norms_f32_buf, .offset = n_base + 3 * D_MODEL * @sizeOf(f32), .index = 2 },
                    .{ .buf = self.x_norm_buf, .index = 3 },
                },
                &.{.{ .ptr = &ln_params, .len = @sizeOf(LayerNormParams), .index = 4 }},
                .{ .width = 1, .height = 1, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );

            // 7. linear1 + GELU(tanh): x_norm -> ff_mid
            self.ctx.encodeDispatch(
                encoder,
                self.pipe_gemv_gelu,
                &.{
                    .{ .buf = self.weights_fp16_buf, .offset = w_base + OFF_LINEAR1, .index = 0 },
                    .{ .buf = self.x_norm_buf, .index = 1 },
                    .{ .buf = self.ff_mid_buf, .index = 2 },
                },
                &.{.{ .ptr = &lin1_params, .len = @sizeOf(GemvParams), .index = 3 }},
                .{ .width = (FF_DIM + 15) / 16, .height = 1, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );

            // 8. linear2 + residual add: x += linear2(ff_mid)
            self.ctx.encodeDispatch(
                encoder,
                self.pipe_gemv_add,
                &.{
                    .{ .buf = self.weights_fp16_buf, .offset = w_base + OFF_LINEAR2, .index = 0 },
                    .{ .buf = self.ff_mid_buf, .index = 1 },
                    .{ .buf = self.x_buf, .index = 2 },
                },
                &.{.{ .ptr = &lin2_params, .len = @sizeOf(GemvParams), .index = 3 }},
                .{ .width = (D_MODEL + 15) / 16, .height = 1, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );
        }
    }

    /// Prefills a batch of token embeddings `[n_tokens, D_MODEL]` in a single `MTLCommandBuffer`
    /// using batched FP16 GEMM (`simdgroup_half8x8` -> `simdgroup_float8x8` with FP32 accumulation).
    pub fn prefillEmbeddings(self: *MetalPocketModel, embeddings: []const [D_MODEL]f32) !void {
        if (embeddings.len == 0) return;
        if (self.kv_seq_len + embeddings.len > self.kv_max_seq) return error.KvCacheOverflow;

        // Fast path for single token
        if (embeddings.len == 1) {
            const x_dst: [*]f32 = @ptrCast(@alignCast(self.ctx.bufferContents(self.x_buf).?));
            @memcpy(x_dst[0..D_MODEL], &embeddings[0]);
            const pass = try self.ctx.beginCommandPass();
            self.encode24Layers(pass.encoder, self.kv_seq_len);
            self.ctx.endCommandPass(pass);
            self.kv_seq_len += 1;
            return;
        }

        const m = embeddings.len;
        const m_u32: u32 = @intCast(m);
        const kv_k = self.kv_k_buf.?;
        const kv_v = self.kv_v_buf.?;
        const start_pos: u32 = @intCast(self.kv_seq_len);

        // Allocate temporary batched activation buffers for prefill
        const x_batch_buf = try self.ctx.createSharedBufferWithBytes(embeddings.ptr, m * D_MODEL * @sizeOf(f32));
        defer self.ctx.releaseBuffer(x_batch_buf);
        const x_norm_batch_buf = try self.ctx.createSharedBuffer(m * D_MODEL * @sizeOf(f32));
        defer self.ctx.releaseBuffer(x_norm_batch_buf);
        const qkv_batch_buf = try self.ctx.createSharedBuffer(m * 3 * D_MODEL * @sizeOf(f32));
        defer self.ctx.releaseBuffer(qkv_batch_buf);
        const attn_out_batch_buf = try self.ctx.createSharedBuffer(m * D_MODEL * @sizeOf(f32));
        defer self.ctx.releaseBuffer(attn_out_batch_buf);
        const ff_mid_batch_buf = try self.ctx.createSharedBuffer(m * FF_DIM * @sizeOf(f32));
        defer self.ctx.releaseBuffer(ff_mid_batch_buf);

        const ln_params = LayerNormParams{ .n = D_MODEL, .eps = 1e-5 };
        const in_proj_params = GemmParams{ .M = m_u32, .N = 3 * D_MODEL, .K = D_MODEL, .mode = 0 };
        const out_proj_params = GemmParams{ .M = m_u32, .N = D_MODEL, .K = D_MODEL, .mode = 1 };
        const lin1_params = GemmParams{ .M = m_u32, .N = FF_DIM, .K = D_MODEL, .mode = 2 };
        const lin2_params = GemmParams{ .M = m_u32, .N = D_MODEL, .K = FF_DIM, .mode = 1 };
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, HEAD_DIM));
        const grid_m = (m + 63) / 64;

        const pass = try self.ctx.beginCommandPass();
        for (0..NUM_LAYERS) |l| {
            const w_base = l * LAYER_FP16_BYTES;
            const n_base = l * LAYER_NORM_BYTES;

            // 1. Batched norm1: x_batch -> x_norm_batch
            self.ctx.encodeDispatch(
                pass.encoder,
                self.pipe_layernorm_batched,
                &.{
                    .{ .buf = x_batch_buf, .index = 0 },
                    .{ .buf = self.norms_f32_buf, .offset = n_base, .index = 1 },
                    .{ .buf = self.norms_f32_buf, .offset = n_base + D_MODEL * @sizeOf(f32), .index = 2 },
                    .{ .buf = x_norm_batch_buf, .index = 3 },
                },
                &.{.{ .ptr = &ln_params, .len = @sizeOf(LayerNormParams), .index = 4 }},
                .{ .width = m, .height = 1, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );

            // 2. Batched in_proj GEMM: x_norm_batch[M, 1024] @ W[3072, 1024]^T -> qkv_batch[M, 3072]
            self.ctx.encodeDispatch(
                pass.encoder,
                self.pipe_gemm,
                &.{
                    .{ .buf = x_norm_batch_buf, .index = 0 },
                    .{ .buf = self.weights_fp16_buf, .offset = w_base + OFF_IN_PROJ, .index = 1 },
                    .{ .buf = qkv_batch_buf, .index = 2 },
                },
                &.{.{ .ptr = &in_proj_params, .len = @sizeOf(GemmParams), .index = 3 }},
                .{ .width = (3 * D_MODEL + 63) / 64, .height = grid_m, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );

            // 3. Batched RoPE + KV cache scatter
            const rope_params = RopeKvBatchedParams{
                .layer_idx = @intCast(l),
                .max_seq = @intCast(self.kv_max_seq),
                .start_pos = start_pos,
                .seq_len = m_u32,
            };
            self.ctx.encodeDispatch(
                pass.encoder,
                self.pipe_rope_kv_batched,
                &.{
                    .{ .buf = qkv_batch_buf, .index = 0 },
                    .{ .buf = kv_k, .index = 1 },
                    .{ .buf = kv_v, .index = 2 },
                },
                &.{.{ .ptr = &rope_params, .len = @sizeOf(RopeKvBatchedParams), .index = 3 }},
                .{ .width = NUM_HEADS, .height = m, .depth = 1 },
                .{ .width = HEAD_DIM / 2, .height = 1, .depth = 1 },
            );

            // 4. Batched causal SDPA
            const attn_params = CausalAttnBatchedParams{
                .layer_idx = @intCast(l),
                .max_seq = @intCast(self.kv_max_seq),
                .start_pos = start_pos,
                .inv_sqrt_d = inv_sqrt_d,
            };
            self.ctx.encodeDispatch(
                pass.encoder,
                self.pipe_causal_attn_batched,
                &.{
                    .{ .buf = qkv_batch_buf, .index = 0 },
                    .{ .buf = kv_k, .index = 1 },
                    .{ .buf = kv_v, .index = 2 },
                    .{ .buf = attn_out_batch_buf, .index = 3 },
                },
                &.{.{ .ptr = &attn_params, .len = @sizeOf(CausalAttnBatchedParams), .index = 4 }},
                .{ .width = NUM_HEADS, .height = m, .depth = 1 },
                .{ .width = 32, .height = 1, .depth = 1 },
            );

            // 5. Batched out_proj GEMM + residual add: x_batch += attn_out_batch @ W^T
            self.ctx.encodeDispatch(
                pass.encoder,
                self.pipe_gemm,
                &.{
                    .{ .buf = attn_out_batch_buf, .index = 0 },
                    .{ .buf = self.weights_fp16_buf, .offset = w_base + OFF_OUT_PROJ, .index = 1 },
                    .{ .buf = x_batch_buf, .index = 2 },
                },
                &.{.{ .ptr = &out_proj_params, .len = @sizeOf(GemmParams), .index = 3 }},
                .{ .width = (D_MODEL + 63) / 64, .height = grid_m, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );

            // 6. Batched norm2: x_batch -> x_norm_batch
            self.ctx.encodeDispatch(
                pass.encoder,
                self.pipe_layernorm_batched,
                &.{
                    .{ .buf = x_batch_buf, .index = 0 },
                    .{ .buf = self.norms_f32_buf, .offset = n_base + 2 * D_MODEL * @sizeOf(f32), .index = 1 },
                    .{ .buf = self.norms_f32_buf, .offset = n_base + 3 * D_MODEL * @sizeOf(f32), .index = 2 },
                    .{ .buf = x_norm_batch_buf, .index = 3 },
                },
                &.{.{ .ptr = &ln_params, .len = @sizeOf(LayerNormParams), .index = 4 }},
                .{ .width = m, .height = 1, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );

            // 7. Batched linear1 GEMM + GELU(tanh): x_norm_batch -> ff_mid_batch
            self.ctx.encodeDispatch(
                pass.encoder,
                self.pipe_gemm,
                &.{
                    .{ .buf = x_norm_batch_buf, .index = 0 },
                    .{ .buf = self.weights_fp16_buf, .offset = w_base + OFF_LINEAR1, .index = 1 },
                    .{ .buf = ff_mid_batch_buf, .index = 2 },
                },
                &.{.{ .ptr = &lin1_params, .len = @sizeOf(GemmParams), .index = 3 }},
                .{ .width = (FF_DIM + 63) / 64, .height = grid_m, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );

            // 8. Batched linear2 GEMM + residual add: x_batch += ff_mid_batch @ W^T
            self.ctx.encodeDispatch(
                pass.encoder,
                self.pipe_gemm,
                &.{
                    .{ .buf = ff_mid_batch_buf, .index = 0 },
                    .{ .buf = self.weights_fp16_buf, .offset = w_base + OFF_LINEAR2, .index = 1 },
                    .{ .buf = x_batch_buf, .index = 2 },
                },
                &.{.{ .ptr = &lin2_params, .len = @sizeOf(GemmParams), .index = 3 }},
                .{ .width = (D_MODEL + 63) / 64, .height = grid_m, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );
        }
        self.ctx.endCommandPass(pass);
        self.kv_seq_len += m;
    }

    pub const TransformerStepOut = struct {
        h: [D_MODEL]f32,
        eos_logit: f32,
    };

    /// Runs a single decode step (24 layers + KV update + out_norm + out_eos) in ONE `MTLCommandBuffer`.
    pub fn forwardDecodeStep(self: *MetalPocketModel, x_in: *const [D_MODEL]f32) !TransformerStepOut {
        const pos = self.kv_seq_len;
        if (pos >= self.kv_max_seq) return error.KvCacheOverflow;

        // Copy input embedding into shared x_buf
        const x_dst: [*]f32 = @ptrCast(@alignCast(self.ctx.bufferContents(self.x_buf).?));
        @memcpy(x_dst[0..D_MODEL], x_in);

        const ln_params = LayerNormParams{ .n = D_MODEL, .eps = 1e-5 };

        const pass = try self.ctx.beginCommandPass();
        self.encode24Layers(pass.encoder, pos);

        // out_norm: x_buf -> h_out_buf
        self.ctx.encodeDispatch(
            pass.encoder,
            self.pipe_layernorm,
            &.{
                .{ .buf = self.x_buf, .index = 0 },
                .{ .buf = self.norms_f32_buf, .offset = TAIL_NORM_OFFSET_BYTES, .index = 1 },
                .{ .buf = self.norms_f32_buf, .offset = TAIL_NORM_OFFSET_BYTES + D_MODEL * @sizeOf(f32), .index = 2 },
                .{ .buf = self.h_out_buf, .index = 3 },
            },
            &.{.{ .ptr = &ln_params, .len = @sizeOf(LayerNormParams), .index = 4 }},
            .{ .width = 1, .height = 1, .depth = 1 },
            .{ .width = 256, .height = 1, .depth = 1 },
        );

        // out_eos: dot(out_eos_w, h_out_buf) + out_eos_b -> eos_out_buf
        self.ctx.encodeDispatch(
            pass.encoder,
            self.pipe_eos_dot,
            &.{
                .{ .buf = self.norms_f32_buf, .offset = TAIL_NORM_OFFSET_BYTES + 2 * D_MODEL * @sizeOf(f32), .index = 0 },
                .{ .buf = self.norms_f32_buf, .offset = TAIL_NORM_OFFSET_BYTES + 3 * D_MODEL * @sizeOf(f32), .index = 1 },
                .{ .buf = self.h_out_buf, .index = 2 },
                .{ .buf = self.eos_out_buf, .index = 3 },
            },
            &.{},
            .{ .width = 1, .height = 1, .depth = 1 },
            .{ .width = 32, .height = 1, .depth = 1 },
        );

        self.ctx.endCommandPass(pass);
        self.kv_seq_len += 1;

        var out: TransformerStepOut = undefined;
        const h_src: [*]const f32 = @ptrCast(@alignCast(self.ctx.bufferContents(self.h_out_buf).?));
        @memcpy(&out.h, h_src[0..D_MODEL]);
        const eos_src: [*]const f32 = @ptrCast(@alignCast(self.ctx.bufferContents(self.eos_out_buf).?));
        out.eos_logit = eos_src[0];
        return out;
    }
};

/// End-to-end Metal-accelerated latent generation:
/// prefills voice + text on Metal GPU, runs autoregressive 24-layer FlowLM on Metal GPU
/// and 6-block FlowNet (`lsdDecode`) on CPU (< 1 ms), returning denormalized `[T_gen, 32]` latents.
pub fn generateLatentsMetal(
    allocator: std.mem.Allocator,
    metal_model: *MetalPocketModel,
    cpu_model: *const pocket.FlowLmModel,
    voice_latents: []const f32,
    voice_frames: usize,
    text_tokens: []const u32,
    temp: f32,
    max_frames: usize,
    seed: u64,
) ![]f32 {
    std.debug.assert(voice_latents.len >= voice_frames * LATENT_DIM);
    const bos_extra: usize = if (cpu_model.bos_before_voice != null) 1 else 0;
    const prefill_len = bos_extra + voice_frames + text_tokens.len;
    const max_seq = prefill_len + max_frames + 1;

    try metal_model.resetKvCache(max_seq);

    // Build prefill embeddings on CPU and run them in a single Metal command buffer
    const prefill_embs = try allocator.alloc([D_MODEL]f32, prefill_len);
    defer allocator.free(prefill_embs);

    var idx: usize = 0;
    if (cpu_model.bos_before_voice) |bos| {
        for (0..D_MODEL) |i| prefill_embs[idx][i] = bos.get(i);
        idx += 1;
    }
    for (0..voice_frames) |f| {
        const frame = voice_latents[f * LATENT_DIM .. (f + 1) * LATENT_DIM];
        linearSmall(&prefill_embs[idx], frame, cpu_model.speaker_proj_w, D_MODEL, LATENT_DIM);
        idx += 1;
    }
    for (text_tokens) |tok| {
        const row_idx: usize = if (tok <= cpu_model.vocab_size) @intCast(tok) else cpu_model.vocab_size;
        const row = cpu_model.embed_w.row(row_idx, D_MODEL);
        for (0..D_MODEL) |i| prefill_embs[idx][i] = row[i];
        idx += 1;
    }

    try metal_model.prefillEmbeddings(prefill_embs);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const noise_std: f32 = @sqrt(@max(temp, 0.0));
    const eos_threshold: f32 = -4.0;

    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, max_frames * LATENT_DIM);

    var cur_input: [LATENT_DIM]f32 = undefined;
    for (0..LATENT_DIM) |d| cur_input[d] = cpu_model.bos_emb.get(d);

    var x_in: [D_MODEL]f32 = undefined;
    var noise: [LATENT_DIM]f32 = undefined;
    var next_latent: [LATENT_DIM]f32 = undefined;

    for (0..max_frames) |_| {
        for (0..LATENT_DIM) |d| {
            noise[d] = if (noise_std > 0.0) @floatCast(rng.floatNorm(f64) * @as(f64, noise_std)) else 0.0;
        }

        linearSmall(&x_in, &cur_input, cpu_model.input_linear_w, D_MODEL, LATENT_DIM);
        const step = try metal_model.forwardDecodeStep(&x_in);
        cpu_model.lsdDecode(&step.h, &noise, 1, &next_latent);

        for (0..LATENT_DIM) |d| {
            const denorm = next_latent[d] * cpu_model.emb_std.get(d) + cpu_model.emb_mean.get(d);
            try out.append(allocator, denorm);
        }

        cur_input = next_latent;
        if (step.eos_logit > eos_threshold) break;
    }

    return try out.toOwnedSlice(allocator);
}

// ============================================================================
// Helpers
// ============================================================================

fn convertF32ToF16(dst: [*]f16, src: [*]align(1) const f32, n: usize) void {
    for (0..n) |i| {
        dst[i] = @floatCast(src[i]);
    }
}

fn copyF32View(dst: [*]f32, src: pocket.F32View, n: usize) void {
    for (0..n) |i| {
        dst[i] = src.get(i);
    }
}

fn linearSmall(out: *[D_MODEL]f32, x: []const f32, w: pocket.F32View, out_dim: usize, in_dim: usize) void {
    for (0..out_dim) |r| {
        const row = w.row(r, in_dim);
        var acc: f32 = 0.0;
        for (0..in_dim) |c| {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

// ============================================================================
// Tests (Parity Metal FP16 vs CPU FP32 + M1 Benchmark for 75 steps = 6s audio)
// ============================================================================

fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

test "metal_pocket FP16 parity vs CPU FP32 + 75-step M1 benchmark" {
    if (builtin.os.tag != .macos) return;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const model_path = "/var/folders/_y/w32ykyg53_d0kw28dq82k8g40000gn/T/z_infer_target/tts-eval-py/models/pocket-ipa/model.safetensors";
    const check = std.Io.Dir.cwd().openFile(io, model_path, .{ .mode = .read_only }) catch return;
    check.close(io);

    var cpu_model = try pocket.FlowLmModel.loadFromFile(allocator, io, model_path);
    defer cpu_model.deinit();

    var metal_model = try MetalPocketModel.init(allocator, &cpu_model);
    defer metal_model.deinit();

    // Small prefill: 2 voice frames + 4 text tokens
    const voice_frames: usize = 2;
    var voice_latents: [voice_frames * LATENT_DIM]f32 = undefined;
    for (0..voice_latents.len) |i| {
        voice_latents[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.05;
    }
    const text_tokens = [_]u32{ 10, 42, 123, 7 };

    const bos_extra: usize = if (cpu_model.bos_before_voice != null) 1 else 0;
    const prefill_len = bos_extra + voice_frames + text_tokens.len;
    const max_seq = prefill_len + 80;

    // 1. CPU FP32 reference: prefill + 1 decode step
    var cpu_kv = try pocket.KvCache.init(allocator, max_seq);
    defer cpu_kv.deinit();
    const scores_buf = try allocator.alloc(f32, max_seq);
    defer allocator.free(scores_buf);

    try cpu_model.prefillVoice(&voice_latents, voice_frames, &cpu_kv, scores_buf);
    try cpu_model.prefillText(&text_tokens, &cpu_kv, scores_buf);

    var bos_in: [LATENT_DIM]f32 = undefined;
    for (0..LATENT_DIM) |d| bos_in[d] = cpu_model.bos_emb.get(d);
    var noise: [LATENT_DIM]f32 = @splat(0.1);

    const cpu_step = try cpu_model.decodeStep(&bos_in, &noise, 1, &cpu_kv, scores_buf);

    // 2. Metal FP16: prefill + 1 decode step
    try metal_model.resetKvCache(max_seq);

    const prefill_embs = try allocator.alloc([D_MODEL]f32, prefill_len);
    defer allocator.free(prefill_embs);
    var idx: usize = 0;
    if (cpu_model.bos_before_voice) |bos| {
        for (0..D_MODEL) |i| prefill_embs[idx][i] = bos.get(i);
        idx += 1;
    }
    for (0..voice_frames) |f| {
        const frame = voice_latents[f * LATENT_DIM .. (f + 1) * LATENT_DIM];
        linearSmall(&prefill_embs[idx], frame, cpu_model.speaker_proj_w, D_MODEL, LATENT_DIM);
        idx += 1;
    }
    for (text_tokens) |tok| {
        const row = cpu_model.embed_w.row(tok, D_MODEL);
        for (0..D_MODEL) |i| prefill_embs[idx][i] = row[i];
        idx += 1;
    }

    try metal_model.prefillEmbeddings(prefill_embs);

    var x_in: [D_MODEL]f32 = undefined;
    linearSmall(&x_in, &bos_in, cpu_model.input_linear_w, D_MODEL, LATENT_DIM);

    const t_step0 = std.Io.Clock.awake.now(io);
    const gpu_step = try metal_model.forwardDecodeStep(&x_in);
    var gpu_latent: [LATENT_DIM]f32 = undefined;
    cpu_model.lsdDecode(&gpu_step.h, &noise, 1, &gpu_latent);
    const t_step1 = std.Io.Clock.awake.now(io);
    const step1_ms = @as(f64, @floatFromInt(t_step0.durationTo(t_step1).nanoseconds)) / 1e6;

    // Check finite
    for (gpu_step.h) |v| try std.testing.expect(std.math.isFinite(v));
    for (gpu_latent) |v| try std.testing.expect(std.math.isFinite(v));
    try std.testing.expect(std.math.isFinite(gpu_step.eos_logit));

    const cos_latent = cosineSimilarity(&gpu_latent, &cpu_step.latent);
    const eos_diff = @abs(gpu_step.eos_logit - cpu_step.eos_logit);

    std.debug.print(
        "\n[metal_pocket parity] cos(Metal FP16, CPU FP32)={d:.6}, eos_gpu={d:.4}, eos_cpu={d:.4}, eos_diff={d:.6}, 1-step={d:.2} ms\n",
        .{ cos_latent, gpu_step.eos_logit, cpu_step.eos_logit, eos_diff, step1_ms },
    );

    try std.testing.expect(cos_latent >= 0.999);

    // 3. Benchmark 75 steps (= 6.0 s audio at 12.5 Hz)
    const bench_steps: usize = 75;
    var cur_lat = gpu_latent;
    const t_bench0 = std.Io.Clock.awake.now(io);
    for (0..bench_steps) |_| {
        linearSmall(&x_in, &cur_lat, cpu_model.input_linear_w, D_MODEL, LATENT_DIM);
        const s = try metal_model.forwardDecodeStep(&x_in);
        cpu_model.lsdDecode(&s.h, &noise, 1, &cur_lat);
    }
    const t_bench1 = std.Io.Clock.awake.now(io);
    const total_ms = @as(f64, @floatFromInt(t_bench0.durationTo(t_bench1).nanoseconds)) / 1e6;
    const ms_per_step = total_ms / @as(f64, bench_steps);
    const rtf = total_ms / 6000.0; // 75 frames / 12.5 Hz = 6.0 s = 6000 ms

    std.debug.print(
        "[metal_pocket bench 75 steps = 6.0s audio] total={d:.1} ms, ms/step={d:.2} ms, RTF={d:.4}\n",
        .{ total_ms, ms_per_step, rtf },
    );

    // 4. Benchmark 194-token batched GEMM prefill
    const prefill_bench_len: usize = 194;
    try metal_model.resetKvCache(prefill_bench_len + 16);
    const bench_embs = try allocator.alloc([D_MODEL]f32, prefill_bench_len);
    defer allocator.free(bench_embs);
    for (0..prefill_bench_len) |i| {
        bench_embs[i] = prefill_embs[i % prefill_embs.len];
    }
    const t_pf0 = std.Io.Clock.awake.now(io);
    try metal_model.prefillEmbeddings(bench_embs);
    const t_pf1 = std.Io.Clock.awake.now(io);
    const pf_ms = @as(f64, @floatFromInt(t_pf0.durationTo(t_pf1).nanoseconds)) / 1e6;
    const pf_step = try metal_model.forwardDecodeStep(&x_in);
    for (pf_step.h) |v| try std.testing.expect(std.math.isFinite(v));
    try std.testing.expect(std.math.isFinite(pf_step.eos_logit));
    std.debug.print(
        "[metal_pocket prefill 194 tokens] total={d:.1} ms ({d:.2} ms/tok)\n",
        .{ pf_ms, pf_ms / @as(f64, prefill_bench_len) },
    );
}
