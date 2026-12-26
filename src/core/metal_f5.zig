//! Pure-Zig Apple Metal FP16 Backend for F5-TTS DiT (0 C/C++, 0 Objective-C, 0 Python, 0 inline asm).
//!
//! Accelerates the 22-layer F5-TTS Diffusion Transformer (DiT) on Apple Silicon via:
//! - FP16 weight storage (~675 MB) with FP32 accumulation (`simdgroup_float8x8`) to prevent overflow/NaN.
//! - Batched CFG (`batch = 2`: `[cond, uncond]`) in a single DiT pass (`2 * seq_len` rows).
//! - Single-CommandBuffer encoding per NFE step (zero mid-step CPU-GPU sync).
//! - Cached `TextEmbedding` (`text_cond` and `text_uncond` computed once before the ODE loop).

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal.zig");
const f5_tts = @import("../models/f5_tts.zig");

const CLOCK_UPTIME_RAW: c_int = 8;
extern "c" fn clock_gettime_nsec_np(clock_id: c_int) u64;

inline fn nowNs() u64 {
    return if (builtin.os.tag == .macos) clock_gettime_nsec_np(CLOCK_UPTIME_RAW) else 0;
}

// ============================================================================
// MSL Shader Source (FP16 weights, FP32 accumulation throughout)
// ============================================================================

const msl_f5_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\
    \\struct GemmParams {
    \\    uint M;
    \\    uint N;
    \\    uint K;
    \\    uint apply_gelu;
    \\};
    \\
    \\inline float gelu_tanh_f32(float x) {
    \\    const float k = 0.7978845608028654f;
    \\    float inner = clamp(k * (x + 0.044715f * x * x * x), -20.0f, 20.0f);
    \\    return 0.5f * x * (1.0f + tanh(inner));
    \\}
    \\
    \\inline float mish_f32(float x) {
    \\    float sp = (x > 20.0f) ? 20.0f : log(1.0f + exp(x));
    \\    return x * tanh(sp);
    \\}
    \\
    \\// Tiled FP16->FP32 GEMM: C[M, N] = A[M, K] * B_T[K, N] + bias[N]
    \\// A is f32 (converted to half in shared mem), B_T is pre-transposed half [K, N], bias & C are f32.
    \\// 64x64 output tile per threadgroup, 128 threads = 4 simdgroups (each 32x32 = 4x4 of 8x8).
    \\union GemmSmem {
    \\    struct {
    \\        half As[64][36];
    \\        half Bs[32][68];
    \\    } ab;
    \\    float Cs[32][64];
    \\};
    \\
    \\kernel void f5_gemm_f16_f32acc(
    \\    device const float* A    [[buffer(0)]],
    \\    device const half*  B    [[buffer(1)]],
    \\    device const float* bias [[buffer(2)]],
    \\    device float*       C    [[buffer(3)]],
    \\    constant GemmParams& p   [[buffer(4)]],
    \\    uint2 tgid               [[threadgroup_position_in_grid]],
    \\    uint  tid                [[thread_index_in_threadgroup]],
    \\    uint  sg_id              [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    const uint m0 = tgid.y * 64u;
    \\    const uint n0 = tgid.x * 64u;
    \\    const uint M = p.M;
    \\    const uint N = p.N;
    \\    const uint K = p.K;
    \\    if (m0 >= M || n0 >= N) return;
    \\
    \\    threadgroup GemmSmem smem;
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
    \\    const uint a_row_l = tid >> 1u;         // 0..63
    \\    const uint a_col_l = (tid & 1u) << 4u;  // 0 or 16
    \\    const uint b_row_l = tid >> 2u;         // 0..31
    \\    const uint b_col_l = (tid & 3u) << 4u;  // 0, 16, 32, 48
    \\    const bool k_aligned4 = ((K & 3u) == 0u);
    \\    const bool n_aligned4 = ((N & 3u) == 0u);
    \\
    \\    for (uint k0 = 0u; k0 < K; k0 += 32u) {
    \\        // Load A tile [64, 32] -> As[a_row_l][a_col_l..a_col_l+15]
    \\        uint gm = m0 + a_row_l;
    \\        if (gm < M) {
    \\            device const float* a_row = A + (size_t)gm * K + k0 + a_col_l;
    \\            if (k_aligned4 && (k0 + a_col_l + 16u <= K)) {
    \\                device const float4* a4 = (device const float4*)a_row;
    \\                threadgroup half4* dst4 = (threadgroup half4*)(&smem.ab.As[a_row_l][a_col_l]);
    \\                dst4[0] = half4(a4[0]);
    \\                dst4[1] = half4(a4[1]);
    \\                dst4[2] = half4(a4[2]);
    \\                dst4[3] = half4(a4[3]);
    \\            } else {
    \\                for (uint i = 0u; i < 16u; ++i) {
    \\                    uint gk = k0 + a_col_l + i;
    \\                    smem.ab.As[a_row_l][a_col_l + i] = (gk < K) ? half(a_row[i]) : half(0.0h);
    \\                }
    \\            }
    \\        } else {
    \\            threadgroup half4* dst4 = (threadgroup half4*)(&smem.ab.As[a_row_l][a_col_l]);
    \\            dst4[0] = half4(0.0h);
    \\            dst4[1] = half4(0.0h);
    \\            dst4[2] = half4(0.0h);
    \\            dst4[3] = half4(0.0h);
    \\        }
    \\
    \\        // Load pre-transposed B_T tile [32, 64] -> Bs[b_row_l][b_col_l..b_col_l+15]
    \\        uint gk_b = k0 + b_row_l;
    \\        if (gk_b < K) {
    \\            device const half* b_row = B + (size_t)gk_b * N + n0 + b_col_l;
    \\            if (n_aligned4 && (n0 + b_col_l + 16u <= N)) {
    \\                device const half4* b4 = (device const half4*)b_row;
    \\                threadgroup half4* dst4 = (threadgroup half4*)(&smem.ab.Bs[b_row_l][b_col_l]);
    \\                dst4[0] = b4[0];
    \\                dst4[1] = b4[1];
    \\                dst4[2] = b4[2];
    \\                dst4[3] = b4[3];
    \\            } else {
    \\                for (uint i = 0u; i < 16u; ++i) {
    \\                    uint gn = n0 + b_col_l + i;
    \\                    smem.ab.Bs[b_row_l][b_col_l + i] = (gn < N) ? b_row[i] : half(0.0h);
    \\                }
    \\            }
    \\        } else {
    \\            threadgroup half4* dst4 = (threadgroup half4*)(&smem.ab.Bs[b_row_l][b_col_l]);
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
    \\            simdgroup_load(b0, &smem.ab.Bs[kk][sg_n + 0u],  68u);
    \\            simdgroup_load(b1, &smem.ab.Bs[kk][sg_n + 8u],  68u);
    \\            simdgroup_load(b2, &smem.ab.Bs[kk][sg_n + 16u], 68u);
    \\            simdgroup_load(b3, &smem.ab.Bs[kk][sg_n + 24u], 68u);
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
    \\                    float v = smem.Cs[ep_row][c_local] + bias[gn];
    \\                    if (p.apply_gelu != 0u) {
    \\                        v = gelu_tanh_f32(v);
    \\                    }
    \\                    c_row[gn] = v;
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
    \\                    float v = smem.Cs[ep_row][c_local] + bias[gn];
    \\                    if (p.apply_gelu != 0u) {
    \\                        v = gelu_tanh_f32(v);
    \\                    }
    \\                    c_row[gn] = v;
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\struct ConcatParams {
    \\    uint seq_len;
    \\    uint batch;
    \\    uint drop_audio_cond0;
    \\};
    \\
    \\// Builds [batch * seq_len, 712] = concat(x_t[100], cond[100], text[512])
    \\kernel void f5_build_input_concat(
    \\    device const float* x_t         [[buffer(0)]],
    \\    device const float* cond        [[buffer(1)]],
    \\    device const float* text_cond   [[buffer(2)]],
    \\    device const float* text_uncond [[buffer(3)]],
    \\    device float*       out         [[buffer(4)]],
    \\    constant ConcatParams& p        [[buffer(5)]],
    \\    uint2 gid                       [[thread_position_in_grid]]
    \\) {
    \\    uint col = gid.x;
    \\    uint row = gid.y;
    \\    if (col >= 712u || row >= p.batch * p.seq_len) return;
    \\
    \\    uint b = row / p.seq_len;
    \\    uint pos = row - b * p.seq_len;
    \\    float val = 0.0f;
    \\    if (col < 100u) {
    \\        val = x_t[pos * 100u + col];
    \\    } else if (col < 200u) {
    \\        bool drop = (b == 1u) || (p.drop_audio_cond0 != 0u);
    \\        val = drop ? 0.0f : cond[pos * 100u + (col - 100u)];
    \\    } else {
    \\        device const float* txt = (b == 0u) ? text_cond : text_uncond;
    \\        val = txt[pos * 512u + (col - 200u)];
    \\    }
    \\    out[(size_t)row * 712u + col] = val;
    \\}
    \\
    \\struct ConvPosParams {
    \\    uint seq_len;
    \\    uint batch;
    \\    uint residual_add;
    \\};
    \\
    \\// Tiled simdgroup_matrix Grouped Conv1d: dim=1024, groups=16 (64 ch/group), k=31, pad=15 + Mish (+ optional residual)
    \\// Weight layout (repacked at upload): [16 groups, 31 k, 64 oc_l, 64 ic] in half.
    \\// Grid threadgroups: x = ceil(seq_len / 32), y = 16 (groups), z = batch; 128 threads = 4 simdgroups.
    \\union ConvPosSmem {
    \\    struct {
    \\        half Xs[62][68];
    \\        half Ws[64][36];
    \\    } xw;
    \\    float Cs[32][64];
    \\};
    \\
    \\kernel void f5_grouped_conv1d_k31_g16(
    \\    device const float* x      [[buffer(0)]],
    \\    device const half*  weight [[buffer(1)]],
    \\    device const float* bias   [[buffer(2)]],
    \\    device float*       out    [[buffer(3)]],
    \\    constant ConvPosParams& p  [[buffer(4)]],
    \\    uint3 tgid                 [[threadgroup_position_in_grid]],
    \\    uint  tid                  [[thread_index_in_threadgroup]],
    \\    uint  sg_id                [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    const uint t0 = tgid.x * 32u;
    \\    const uint g  = tgid.y;
    \\    const uint b  = tgid.z;
    \\    if (t0 >= p.seq_len || g >= 16u || b >= p.batch) return;
    \\
    \\    threadgroup ConvPosSmem smem;
    \\    const size_t batch_base = (size_t)b * p.seq_len * 1024u;
    \\    const uint g_off = g << 6u;
    \\
    \\    // 1. Load input window Xs[62][64] for t in [t0 - 15 .. t0 + 46]
    \\    const uint x_row0 = tid >> 2u;         // 0..31
    \\    const uint x_col  = (tid & 3u) << 4u;  // 0, 16, 32, 48
    \\    for (uint row = x_row0; row < 62u; row += 32u) {
    \\        int src_t = int(t0) + int(row) - 15;
    \\        threadgroup half4* dst4 = (threadgroup half4*)(&smem.xw.Xs[row][x_col]);
    \\        if (src_t >= 0 && src_t < int(p.seq_len)) {
    \\            device const float4* src4 = (device const float4*)(x + batch_base + (size_t)src_t * 1024u + g_off + x_col);
    \\            dst4[0] = half4(src4[0]);
    \\            dst4[1] = half4(src4[1]);
    \\            dst4[2] = half4(src4[2]);
    \\            dst4[3] = half4(src4[3]);
    \\        } else {
    \\            dst4[0] = half4(0.0h);
    \\            dst4[1] = half4(0.0h);
    \\            dst4[2] = half4(0.0h);
    \\            dst4[3] = half4(0.0h);
    \\        }
    \\    }
    \\
    \\    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint sg_t  = (sg_id >> 1u) * 16u;
    \\    const uint sg_oc = (sg_id & 1u) * 32u;
    \\    const uint w_row = tid >> 1u;         // 0..63 (oc_l)
    \\    const uint w_col = (tid & 1u) << 4u;  // 0 or 16 (ic within 32-half chunk)
    \\    device const half* w_g = weight + (size_t)g * (31u * 64u * 64u);
    \\
    \\    for (uint k = 0u; k < 31u; ++k) {
    \\        device const half* w_k = w_g + (size_t)k * (64u * 64u);
    \\        #pragma unroll
    \\        for (uint ic_blk = 0u; ic_blk < 64u; ic_blk += 32u) {
    \\            device const half4* src4 = (device const half4*)(w_k + (size_t)w_row * 64u + ic_blk + w_col);
    \\            threadgroup half4* dst4 = (threadgroup half4*)(&smem.xw.Ws[w_row][w_col]);
    \\            dst4[0] = src4[0];
    \\            dst4[1] = src4[1];
    \\            dst4[2] = src4[2];
    \\            dst4[3] = src4[3];
    \\
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\            #pragma unroll
    \\            for (uint kk = 0u; kk < 32u; kk += 8u) {
    \\                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
    \\                simdgroup_load(a0, &smem.xw.Xs[k + sg_t + 0u][ic_blk + kk], 68u);
    \\                simdgroup_load(a1, &smem.xw.Xs[k + sg_t + 8u][ic_blk + kk], 68u);
    \\                simdgroup_load(b0, &smem.xw.Ws[sg_oc + 0u][kk],  36u, ulong2(0u, 0u), true);
    \\                simdgroup_load(b1, &smem.xw.Ws[sg_oc + 8u][kk],  36u, ulong2(0u, 0u), true);
    \\                simdgroup_load(b2, &smem.xw.Ws[sg_oc + 16u][kk], 36u, ulong2(0u, 0u), true);
    \\                simdgroup_load(b3, &smem.xw.Ws[sg_oc + 24u][kk], 36u, ulong2(0u, 0u), true);
    \\
    \\                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
    \\                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
    \\                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
    \\                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
    \\                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
    \\                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    \\                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
    \\                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
    \\            }
    \\
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\    }
    \\
    \\    simdgroup_store(acc00, &smem.Cs[sg_t + 0u][sg_oc + 0u],  64u);
    \\    simdgroup_store(acc01, &smem.Cs[sg_t + 0u][sg_oc + 8u],  64u);
    \\    simdgroup_store(acc02, &smem.Cs[sg_t + 0u][sg_oc + 16u], 64u);
    \\    simdgroup_store(acc03, &smem.Cs[sg_t + 0u][sg_oc + 24u], 64u);
    \\    simdgroup_store(acc10, &smem.Cs[sg_t + 8u][sg_oc + 0u],  64u);
    \\    simdgroup_store(acc11, &smem.Cs[sg_t + 8u][sg_oc + 8u],  64u);
    \\    simdgroup_store(acc12, &smem.Cs[sg_t + 8u][sg_oc + 16u], 64u);
    \\    simdgroup_store(acc13, &smem.Cs[sg_t + 8u][sg_oc + 24u], 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    const uint t = t0 + x_row0;
    \\    if (t < p.seq_len) {
    \\        device float* out_row = out + batch_base + (size_t)t * 1024u + g_off;
    \\        for (uint i = 0u; i < 16u; ++i) {
    \\            uint oc_l = x_col + i;
    \\            float y = mish_f32(smem.Cs[x_row0][oc_l] + bias[g_off + oc_l]);
    \\            if (p.residual_add != 0u) {
    \\                out_row[oc_l] += y;
    \\            } else {
    \\                out_row[oc_l] = y;
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\struct AdaNormParams {
    \\    uint rows;
    \\    uint dim;
    \\    uint scale_off;
    \\    uint shift_off;
    \\    float eps;
    \\};
    \\
    \\// AdaLayerNormZero: out = ((x - mean) * inv_std) * (1 + scale) + shift
    \\// 256 threads (8 simdgroups) per row.
    \\kernel void f5_ada_layernorm(
    \\    device const float* x      [[buffer(0)]],
    \\    device const float* ada    [[buffer(1)]],
    \\    device float*       out    [[buffer(2)]],
    \\    constant AdaNormParams& p  [[buffer(3)]],
    \\    uint tgid  [[threadgroup_position_in_grid]],
    \\    uint tid   [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint lane  [[thread_index_in_simdgroup]]
    \\) {
    \\    if (tgid >= p.rows) return;
    \\    const uint dim = p.dim;
    \\    device const float* x_row = x + (size_t)tgid * dim;
    \\    device float* out_row = out + (size_t)tgid * dim;
    \\
    \\    float sum = 0.0f;
    \\    for (uint i = tid; i < dim; i += 256u) {
    \\        sum += x_row[i];
    \\    }
    \\    float sg_s = simd_sum(sum);
    \\    threadgroup float sg_buf[8];
    \\    if (lane == 0u) sg_buf[sg_id] = sg_s;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    threadgroup float shared_mean;
    \\    if (tid == 0u) {
    \\        float total = 0.0f;
    \\        for (uint s = 0u; s < 8u; ++s) total += sg_buf[s];
    \\        shared_mean = total / float(dim);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float mean = shared_mean;
    \\
    \\    float var_sum = 0.0f;
    \\    for (uint i = tid; i < dim; i += 256u) {
    \\        float d = x_row[i] - mean;
    \\        var_sum = fma(d, d, var_sum);
    \\    }
    \\    float sg_v = simd_sum(var_sum);
    \\    if (lane == 0u) sg_buf[sg_id] = sg_v;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    threadgroup float shared_inv_std;
    \\    if (tid == 0u) {
    \\        float total = 0.0f;
    \\        for (uint s = 0u; s < 8u; ++s) total += sg_buf[s];
    \\        shared_inv_std = rsqrt(total / float(dim) + p.eps);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float inv_std = shared_inv_std;
    \\
    \\    device const float* scale = ada + p.scale_off;
    \\    device const float* shift = ada + p.shift_off;
    \\    for (uint i = tid; i < dim; i += 256u) {
    \\        float normed = (x_row[i] - mean) * inv_std;
    \\        out_row[i] = fma(normed, 1.0f + scale[i], shift[i]);
    \\    }
    \\}
    \\
    \\struct RopeParams {
    \\    uint seq_len;
    \\    uint batch;
    \\};
    \\
    \\// Interleaved RoPE in-place on Q and K: [batch * seq_len, 1024] (16 heads x 64)
    \\// Grid: x = 16 * 32 = 512 (head * 32 + k), y = batch * seq_len
    \\kernel void f5_interleaved_rope(
    \\    device float*       q        [[buffer(0)]],
    \\    device float*       k        [[buffer(1)]],
    \\    device const float* rope_cos [[buffer(2)]],
    \\    device const float* rope_sin [[buffer(3)]],
    \\    constant RopeParams& p       [[buffer(4)]],
    \\    uint2 gid                    [[thread_position_in_grid]]
    \\) {
    \\    uint pair_idx = gid.x; // 0..511
    \\    uint row = gid.y;      // 0..batch*seq_len-1
    \\    if (pair_idx >= 512u || row >= p.batch * p.seq_len) return;
    \\
    \\    uint pos = row % p.seq_len;
    \\    uint k_idx = pair_idx & 31u;
    \\    float c = rope_cos[pos * 32u + k_idx];
    \\    float s = rope_sin[pos * 32u + k_idx];
    \\
    \\    size_t off = (size_t)row * 1024u + (pair_idx << 1u);
    \\    float q0 = q[off];
    \\    float q1 = q[off + 1u];
    \\    q[off]      = q0 * c - q1 * s;
    \\    q[off + 1u] = q0 * s + q1 * c;
    \\
    \\    float k0 = k[off];
    \\    float k1 = k[off + 1u];
    \\    k[off]      = k0 * c - k1 * s;
    \\    k[off + 1u] = k0 * s + k1 * c;
    \\}
    \\
    \\struct SdpaParams {
    \\    uint seq_len;
    \\    uint batch;
    \\    float scale;
    \\};
    \\
    \\// FlashAttention-style Tiled Bidirectional SDPA: 16 heads, head_dim=64, f32 online softmax.
    \\// Br=32, Bc=32, 128 threads = 4 simdgroups (each handles 8 queries via simdgroup_matrix).
    \\// Grid threadgroups: x = ceil(seq_len / 32), y = 16, z = batch.
    \\kernel void f5_bidir_sdpa_d64(
    \\    device const float* q        [[buffer(0)]],
    \\    device const float* k        [[buffer(1)]],
    \\    device const float* v        [[buffer(2)]],
    \\    device float*       attn_out [[buffer(3)]],
    \\    constant SdpaParams& p       [[buffer(4)]],
    \\    uint3 tgid                   [[threadgroup_position_in_grid]],
    \\    uint  tid                    [[thread_index_in_threadgroup]],
    \\    uint  sg_id                  [[simdgroup_index_in_threadgroup]],
    \\    uint  lane                   [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint q0 = tgid.x * 32u;
    \\    const uint h  = tgid.y;
    \\    const uint b  = tgid.z;
    \\    if (p.seq_len == 0u || q0 >= p.seq_len || h >= 16u || b >= p.batch) return;
    \\
    \\    threadgroup half  K_s[64][36];
    \\    threadgroup half  V_s[32][68];
    \\    threadgroup float S_s[32][36];
    \\    threadgroup half  P_s[32][36];
    \\
    \\    const size_t batch_base = (size_t)b * p.seq_len * 1024u;
    \\    const uint h_off = h * 64u;
    \\    const uint load_row = tid >> 2u;         // 0..31
    \\    const uint load_col = (tid & 3u) << 4u;  // 0, 16, 32, 48
    \\    const uint sg_row   = sg_id * 8u;
    \\
    \\    // 1. Load Q_tile[32][64] cooperatively into V_s, then into Q_reg[8] per simdgroup
    \\    {
    \\        uint gq = q0 + load_row;
    \\        threadgroup half4* dst4 = (threadgroup half4*)(&V_s[load_row][load_col]);
    \\        if (gq < p.seq_len) {
    \\            device const float4* q4 = (device const float4*)(q + batch_base + (size_t)gq * 1024u + h_off + load_col);
    \\            dst4[0] = half4(q4[0]);
    \\            dst4[1] = half4(q4[1]);
    \\            dst4[2] = half4(q4[2]);
    \\            dst4[3] = half4(q4[3]);
    \\        } else {
    \\            dst4[0] = half4(0.0h);
    \\            dst4[1] = half4(0.0h);
    \\            dst4[2] = half4(0.0h);
    \\            dst4[3] = half4(0.0h);
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    simdgroup_half8x8 Q_reg[8];
    \\    #pragma unroll
    \\    for (uint d_blk = 0u; d_blk < 8u; ++d_blk) {
    \\        simdgroup_load(Q_reg[d_blk], &V_s[sg_row][d_blk * 8u], 68u);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    const float scale_log2e = p.scale * 1.4426950408889634f;
    \\    float  m_reg[8];
    \\    float  l_reg[8];
    \\    float2 o_reg[8];
    \\    #pragma unroll
    \\    for (uint r = 0u; r < 8u; ++r) {
    \\        m_reg[r] = 0.0f;
    \\        l_reg[r] = 0.0f;
    \\        o_reg[r] = float2(0.0f, 0.0f);
    \\    }
    \\
    \\    for (uint k0 = 0u; k0 < p.seq_len; k0 += 32u) {
    \\        // 2. Cooperatively load K_s[64][36] (transposed [d][k]) and V_s[32][68] once for all 32 queries
    \\        uint gk = k0 + load_row;
    \\        threadgroup half4* vd4 = (threadgroup half4*)(&V_s[load_row][load_col]);
    \\        if (gk < p.seq_len) {
    \\            size_t kv_off = batch_base + (size_t)gk * 1024u + h_off + load_col;
    \\            device const float4* k4 = (device const float4*)(k + kv_off);
    \\            device const float4* v4 = (device const float4*)(v + kv_off);
    \\            #pragma unroll
    \\            for (uint c = 0u; c < 4u; ++c) {
    \\                half4 kh = half4(k4[c]);
    \\                uint d0 = load_col + c * 4u;
    \\                K_s[d0 + 0u][load_row] = kh.x;
    \\                K_s[d0 + 1u][load_row] = kh.y;
    \\                K_s[d0 + 2u][load_row] = kh.z;
    \\                K_s[d0 + 3u][load_row] = kh.w;
    \\            }
    \\            vd4[0] = half4(v4[0]); vd4[1] = half4(v4[1]); vd4[2] = half4(v4[2]); vd4[3] = half4(v4[3]);
    \\        } else {
    \\            #pragma unroll
    \\            for (uint i = 0u; i < 16u; ++i) {
    \\                K_s[load_col + i][load_row] = half(0.0h);
    \\            }
    \\            vd4[0] = half4(0.0h); vd4[1] = half4(0.0h); vd4[2] = half4(0.0h); vd4[3] = half4(0.0h);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // 3. S[8, 32] = Q_reg[8, 64] * K_s[64, 32] (non-transposed simdgroup_load!)
    \\        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        #pragma unroll
    \\        for (uint d_blk = 0u; d_blk < 8u; ++d_blk) {
    \\            simdgroup_half8x8 k0m, k1m, k2m, k3m;
    \\            simdgroup_load(k0m, &K_s[d_blk * 8u][0u],  36u);
    \\            simdgroup_load(k1m, &K_s[d_blk * 8u][8u],  36u);
    \\            simdgroup_load(k2m, &K_s[d_blk * 8u][16u], 36u);
    \\            simdgroup_load(k3m, &K_s[d_blk * 8u][24u], 36u);
    \\            simdgroup_multiply_accumulate(s0, Q_reg[d_blk], k0m, s0);
    \\            simdgroup_multiply_accumulate(s1, Q_reg[d_blk], k1m, s1);
    \\            simdgroup_multiply_accumulate(s2, Q_reg[d_blk], k2m, s2);
    \\            simdgroup_multiply_accumulate(s3, Q_reg[d_blk], k3m, s3);
    \\        }
    \\        simdgroup_store(s0, &S_s[sg_row][0u],  36u);
    \\        simdgroup_store(s1, &S_s[sg_row][8u],  36u);
    \\        simdgroup_store(s2, &S_s[sg_row][16u], 36u);
    \\        simdgroup_store(s3, &S_s[sg_row][24u], 36u);
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // 4. Online softmax in f32 (no -INFINITY, 0 NaN/Inf)
    \\        const uint valid_bc = min(32u, p.seq_len - k0);
    \\        const bool is_valid = (lane < valid_bc);
    \\        const bool is_first = (k0 == 0u);
    \\        #pragma unroll
    \\        for (uint r = 0u; r < 8u; ++r) {
    \\            float s_val = S_s[sg_row + r][lane] * scale_log2e;
    \\            float s_ref = S_s[sg_row + r][0u] * scale_log2e;
    \\            float tile_max = simd_max(is_valid ? s_val : s_ref);
    \\            float m_new = is_first ? tile_max : max(m_reg[r], tile_max);
    \\            float alpha = is_first ? 0.0f : exp2(m_reg[r] - m_new);
    \\            float p_val = is_valid ? exp2(s_val - m_new) : 0.0f;
    \\            float tile_l = simd_sum(p_val);
    \\            l_reg[r] = fma(l_reg[r], alpha, tile_l);
    \\            m_reg[r] = m_new;
    \\            o_reg[r] *= alpha;
    \\            P_s[sg_row + r][lane] = half(p_val);
    \\        }
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // 5. O[8, 64] += P[8, 32] * V_s[32, 64] (two 32-col halves reusing S_s)
    \\        simdgroup_half8x8 p0m, p1m, p2m, p3m;
    \\        simdgroup_load(p0m, &P_s[sg_row][0u],  36u);
    \\        simdgroup_load(p1m, &P_s[sg_row][8u],  36u);
    \\        simdgroup_load(p2m, &P_s[sg_row][16u], 36u);
    \\        simdgroup_load(p3m, &P_s[sg_row][24u], 36u);
    \\
    \\        // Half 0: d = 0..31
    \\        {
    \\            simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            simdgroup_half8x8 v0, v1, v2, v3;
    \\            simdgroup_load(v0, &V_s[0u][0u],  68u); simdgroup_multiply_accumulate(o0, p0m, v0, o0);
    \\            simdgroup_load(v1, &V_s[0u][8u],  68u); simdgroup_multiply_accumulate(o1, p0m, v1, o1);
    \\            simdgroup_load(v2, &V_s[0u][16u], 68u); simdgroup_multiply_accumulate(o2, p0m, v2, o2);
    \\            simdgroup_load(v3, &V_s[0u][24u], 68u); simdgroup_multiply_accumulate(o3, p0m, v3, o3);
    \\            simdgroup_load(v0, &V_s[8u][0u],  68u); simdgroup_multiply_accumulate(o0, p1m, v0, o0);
    \\            simdgroup_load(v1, &V_s[8u][8u],  68u); simdgroup_multiply_accumulate(o1, p1m, v1, o1);
    \\            simdgroup_load(v2, &V_s[8u][16u], 68u); simdgroup_multiply_accumulate(o2, p1m, v2, o2);
    \\            simdgroup_load(v3, &V_s[8u][24u], 68u); simdgroup_multiply_accumulate(o3, p1m, v3, o3);
    \\            simdgroup_load(v0, &V_s[16u][0u],  68u); simdgroup_multiply_accumulate(o0, p2m, v0, o0);
    \\            simdgroup_load(v1, &V_s[16u][8u],  68u); simdgroup_multiply_accumulate(o1, p2m, v1, o1);
    \\            simdgroup_load(v2, &V_s[16u][16u], 68u); simdgroup_multiply_accumulate(o2, p2m, v2, o2);
    \\            simdgroup_load(v3, &V_s[16u][24u], 68u); simdgroup_multiply_accumulate(o3, p2m, v3, o3);
    \\            simdgroup_load(v0, &V_s[24u][0u],  68u); simdgroup_multiply_accumulate(o0, p3m, v0, o0);
    \\            simdgroup_load(v1, &V_s[24u][8u],  68u); simdgroup_multiply_accumulate(o1, p3m, v1, o1);
    \\            simdgroup_load(v2, &V_s[24u][16u], 68u); simdgroup_multiply_accumulate(o2, p3m, v2, o2);
    \\            simdgroup_load(v3, &V_s[24u][24u], 68u); simdgroup_multiply_accumulate(o3, p3m, v3, o3);
    \\
    \\            simdgroup_store(o0, &S_s[sg_row][0u],  36u);
    \\            simdgroup_store(o1, &S_s[sg_row][8u],  36u);
    \\            simdgroup_store(o2, &S_s[sg_row][16u], 36u);
    \\            simdgroup_store(o3, &S_s[sg_row][24u], 36u);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            #pragma unroll
    \\            for (uint r = 0u; r < 8u; ++r) {
    \\                o_reg[r].x += S_s[sg_row + r][lane];
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\
    \\        // Half 1: d = 32..63
    \\        {
    \\            simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            simdgroup_half8x8 v0, v1, v2, v3;
    \\            simdgroup_load(v0, &V_s[0u][32u], 68u); simdgroup_multiply_accumulate(o0, p0m, v0, o0);
    \\            simdgroup_load(v1, &V_s[0u][40u], 68u); simdgroup_multiply_accumulate(o1, p0m, v1, o1);
    \\            simdgroup_load(v2, &V_s[0u][48u], 68u); simdgroup_multiply_accumulate(o2, p0m, v2, o2);
    \\            simdgroup_load(v3, &V_s[0u][56u], 68u); simdgroup_multiply_accumulate(o3, p0m, v3, o3);
    \\            simdgroup_load(v0, &V_s[8u][32u], 68u); simdgroup_multiply_accumulate(o0, p1m, v0, o0);
    \\            simdgroup_load(v1, &V_s[8u][40u], 68u); simdgroup_multiply_accumulate(o1, p1m, v1, o1);
    \\            simdgroup_load(v2, &V_s[8u][48u], 68u); simdgroup_multiply_accumulate(o2, p1m, v2, o2);
    \\            simdgroup_load(v3, &V_s[8u][56u], 68u); simdgroup_multiply_accumulate(o3, p1m, v3, o3);
    \\            simdgroup_load(v0, &V_s[16u][32u], 68u); simdgroup_multiply_accumulate(o0, p2m, v0, o0);
    \\            simdgroup_load(v1, &V_s[16u][40u], 68u); simdgroup_multiply_accumulate(o1, p2m, v1, o1);
    \\            simdgroup_load(v2, &V_s[16u][48u], 68u); simdgroup_multiply_accumulate(o2, p2m, v2, o2);
    \\            simdgroup_load(v3, &V_s[16u][56u], 68u); simdgroup_multiply_accumulate(o3, p2m, v3, o3);
    \\            simdgroup_load(v0, &V_s[24u][32u], 68u); simdgroup_multiply_accumulate(o0, p3m, v0, o0);
    \\            simdgroup_load(v1, &V_s[24u][40u], 68u); simdgroup_multiply_accumulate(o1, p3m, v1, o1);
    \\            simdgroup_load(v2, &V_s[24u][48u], 68u); simdgroup_multiply_accumulate(o2, p3m, v2, o2);
    \\            simdgroup_load(v3, &V_s[24u][56u], 68u); simdgroup_multiply_accumulate(o3, p3m, v3, o3);
    \\
    \\            simdgroup_store(o0, &S_s[sg_row][0u],  36u);
    \\            simdgroup_store(o1, &S_s[sg_row][8u],  36u);
    \\            simdgroup_store(o2, &S_s[sg_row][16u], 36u);
    \\            simdgroup_store(o3, &S_s[sg_row][24u], 36u);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            #pragma unroll
    \\            for (uint r = 0u; r < 8u; ++r) {
    \\                o_reg[r].y += S_s[sg_row + r][lane];
    \\            }
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    // 6. Normalize and store attn_out[b, qi, h*64 + 0..63]
    \\    #pragma unroll
    \\    for (uint r = 0u; r < 8u; ++r) {
    \\        uint qi = q0 + sg_row + r;
    \\        if (qi < p.seq_len) {
    \\            float inv_l = 1.0f / l_reg[r];
    \\            device float* out_ptr = attn_out + batch_base + (size_t)qi * 1024u + h_off;
    \\            out_ptr[lane]       = o_reg[r].x * inv_l;
    \\            out_ptr[lane + 32u] = o_reg[r].y * inv_l;
    \\        }
    \\    }
    \\}
    \\
    \\struct GatedResParams {
    \\    uint rows;
    \\    uint dim;
    \\    uint gate_off;
    \\};
    \\
    \\kernel void f5_gated_residual(
    \\    device float*       x    [[buffer(0)]],
    \\    device const float* proj [[buffer(1)]],
    \\    device const float* ada  [[buffer(2)]],
    \\    constant GatedResParams& p [[buffer(3)]],
    \\    uint2 gid                [[thread_position_in_grid]]
    \\) {
    \\    uint c = gid.x;
    \\    uint row = gid.y;
    \\    if (c >= p.dim || row >= p.rows) return;
    \\    size_t idx = (size_t)row * p.dim + c;
    \\    x[idx] = fma(ada[p.gate_off + c], proj[idx], x[idx]);
    \\}
    \\
;

// ============================================================================
// Parameter Structs (matching MSL layouts)
// ============================================================================

const GemmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    apply_gelu: u32,
};

const ConcatParams = extern struct {
    seq_len: u32,
    batch: u32,
    drop_audio_cond0: u32,
};

const ConvPosParams = extern struct {
    seq_len: u32,
    batch: u32,
    residual_add: u32,
};

const AdaNormParams = extern struct {
    rows: u32,
    dim: u32,
    scale_off: u32,
    shift_off: u32,
    eps: f32,
};

const RopeParams = extern struct {
    seq_len: u32,
    batch: u32,
};

const SdpaParams = extern struct {
    seq_len: u32,
    batch: u32,
    scale: f32,
};

const GatedResParams = extern struct {
    rows: u32,
    dim: u32,
    gate_off: u32,
};

// ============================================================================
// GPU Weight & Model Structs
// ============================================================================

const GpuLinear = struct {
    w_f16: *anyopaque, // [out_dim, in_dim] f16
    b_f32: *anyopaque, // [out_dim] f32
    in_dim: u32,
    out_dim: u32,
};

const GpuDiTBlock = struct {
    attn_norm: GpuLinear, // 1024 -> 6144
    to_q: GpuLinear, // 1024 -> 1024
    to_k: GpuLinear, // 1024 -> 1024
    to_v: GpuLinear, // 1024 -> 1024
    to_out: GpuLinear, // 1024 -> 1024
    ff0: GpuLinear, // 1024 -> 2048
    ff2: GpuLinear, // 2048 -> 1024
};

pub const MetalF5Model = struct {
    allocator: std.mem.Allocator,
    ctx: *metal.MetalContext,
    library: *anyopaque,
    pipe_gemm: *anyopaque,
    pipe_concat: *anyopaque,
    pipe_conv_pos: *anyopaque,
    pipe_ada_norm: *anyopaque,
    pipe_rope: *anyopaque,
    pipe_sdpa: *anyopaque,
    pipe_gated_res: *anyopaque,

    input_proj: GpuLinear, // 712 -> 1024
    conv0_w: *anyopaque, // [1024, 64, 31] f16
    conv0_b: *anyopaque, // [1024] f32
    conv2_w: *anyopaque, // [1024, 64, 31] f16
    conv2_b: *anyopaque, // [1024] f32

    blocks: [22]GpuDiTBlock,
    norm_out: GpuLinear, // 1024 -> 2048
    proj_out: GpuLinear, // 1024 -> 100

    /// Repacks grouped conv1d weights `[1024, 64, 31]` (`[oc, ic, k]`) -> `[16, 31, 64, 64]` (`[g, k, oc_l, ic]`) in FP16.
    fn uploadConvPosWeightF16(ctx: *metal.MetalContext, src: [*]align(1) const f32) !*anyopaque {
        const count: usize = 16 * 31 * 64 * 64;
        const buf = try ctx.createSharedBuffer(count * @sizeOf(f16));
        errdefer ctx.releaseBuffer(buf);
        const dst: [*]f16 = @ptrCast(@alignCast(ctx.bufferContents(buf) orelse return metal.MetalError.BufferCreationFailed));
        for (0..16) |g| {
            for (0..64) |oc_l| {
                const oc = g * 64 + oc_l;
                for (0..64) |ic| {
                    const src_base = (oc * 64 + ic) * 31;
                    for (0..31) |k| {
                        const dst_idx = ((g * 31 + k) * 64 + oc_l) * 64 + ic;
                        dst[dst_idx] = @floatCast(src[src_base + k]);
                    }
                }
            }
        }
        return buf;
    }

    fn uploadF32AsF16(ctx: *metal.MetalContext, src: [*]align(1) const f32, count: usize) !*anyopaque {
        const buf = try ctx.createSharedBuffer(count * @sizeOf(f16));
        errdefer ctx.releaseBuffer(buf);
        const dst: [*]f16 = @ptrCast(@alignCast(ctx.bufferContents(buf) orelse return metal.MetalError.BufferCreationFailed));
        for (0..count) |i| {
            dst[i] = @floatCast(src[i]);
        }
        return buf;
    }

    fn uploadF32(ctx: *metal.MetalContext, src: [*]align(1) const f32, count: usize) !*anyopaque {
        const buf = try ctx.createSharedBuffer(count * @sizeOf(f32));
        errdefer ctx.releaseBuffer(buf);
        const dst: [*]f32 = @ptrCast(@alignCast(ctx.bufferContents(buf) orelse return metal.MetalError.BufferCreationFailed));
        for (0..count) |i| {
            dst[i] = src[i];
        }
        return buf;
    }

    /// Uploads linear weight `[out_dim, in_dim]` pre-transposed to `[in_dim, out_dim]` in FP16
    /// so `f5_gemm_f16_f32acc` performs coalesced loads and non-transposed `simdgroup_load`.
    fn uploadLinearWeightTransposedF16(ctx: *metal.MetalContext, src: [*]align(1) const f32, in_dim: usize, out_dim: usize) !*anyopaque {
        const buf = try ctx.createSharedBuffer(in_dim * out_dim * @sizeOf(f16));
        errdefer ctx.releaseBuffer(buf);
        const dst: [*]f16 = @ptrCast(@alignCast(ctx.bufferContents(buf) orelse return metal.MetalError.BufferCreationFailed));
        for (0..out_dim) |n| {
            const src_row = src + n * in_dim;
            for (0..in_dim) |k| {
                dst[k * out_dim + n] = @floatCast(src_row[k]);
            }
        }
        return buf;
    }

    fn uploadLinear(ctx: *metal.MetalContext, weight: [*]align(1) const f32, bias: [*]align(1) const f32, in_dim: usize, out_dim: usize) !GpuLinear {
        const w_buf = try uploadLinearWeightTransposedF16(ctx, weight, in_dim, out_dim);
        errdefer ctx.releaseBuffer(w_buf);
        const b_buf = try uploadF32(ctx, bias, out_dim);
        return .{
            .w_f16 = w_buf,
            .b_f32 = b_buf,
            .in_dim = @intCast(in_dim),
            .out_dim = @intCast(out_dim),
        };
    }

    fn releaseLinear(ctx: *const metal.MetalContext, lin: GpuLinear) void {
        ctx.releaseBuffer(lin.w_f16);
        ctx.releaseBuffer(lin.b_f32);
    }

    pub fn init(allocator: std.mem.Allocator, ctx: *metal.MetalContext, cpu_model: *const f5_tts.F5TtsModel) !MetalF5Model {
        const library = try ctx.compileLibrary(msl_f5_source);
        errdefer ctx.releaseObject(library);

        const pipe_gemm = try ctx.createPipeline(library, "f5_gemm_f16_f32acc");
        errdefer ctx.releaseObject(pipe_gemm);
        const pipe_concat = try ctx.createPipeline(library, "f5_build_input_concat");
        errdefer ctx.releaseObject(pipe_concat);
        const pipe_conv_pos = try ctx.createPipeline(library, "f5_grouped_conv1d_k31_g16");
        errdefer ctx.releaseObject(pipe_conv_pos);
        const pipe_ada_norm = try ctx.createPipeline(library, "f5_ada_layernorm");
        errdefer ctx.releaseObject(pipe_ada_norm);
        const pipe_rope = try ctx.createPipeline(library, "f5_interleaved_rope");
        errdefer ctx.releaseObject(pipe_rope);
        const pipe_sdpa = try ctx.createPipeline(library, "f5_bidir_sdpa_d64");
        errdefer ctx.releaseObject(pipe_sdpa);
        const pipe_gated_res = try ctx.createPipeline(library, "f5_gated_residual");
        errdefer ctx.releaseObject(pipe_gated_res);

        const input_proj = try uploadLinear(ctx, cpu_model.input_embed.proj.weight, cpu_model.input_embed.proj.bias, 712, 1024);
        errdefer releaseLinear(ctx, input_proj);

        const conv0_w = try uploadConvPosWeightF16(ctx, cpu_model.input_embed.conv0_w);
        errdefer ctx.releaseBuffer(conv0_w);
        const conv0_b = try uploadF32(ctx, cpu_model.input_embed.conv0_b, 1024);
        errdefer ctx.releaseBuffer(conv0_b);
        const conv2_w = try uploadConvPosWeightF16(ctx, cpu_model.input_embed.conv2_w);
        errdefer ctx.releaseBuffer(conv2_w);
        const conv2_b = try uploadF32(ctx, cpu_model.input_embed.conv2_b, 1024);
        errdefer ctx.releaseBuffer(conv2_b);

        var blocks: [22]GpuDiTBlock = undefined;
        var loaded_blocks: usize = 0;
        errdefer {
            for (0..loaded_blocks) |i| {
                releaseLinear(ctx, blocks[i].attn_norm);
                releaseLinear(ctx, blocks[i].to_q);
                releaseLinear(ctx, blocks[i].to_k);
                releaseLinear(ctx, blocks[i].to_v);
                releaseLinear(ctx, blocks[i].to_out);
                releaseLinear(ctx, blocks[i].ff0);
                releaseLinear(ctx, blocks[i].ff2);
            }
        }

        for (0..22) |i| {
            const b = cpu_model.blocks[i];
            const attn_norm = try uploadLinear(ctx, b.attn_norm.weight, b.attn_norm.bias, 1024, 6144);
            errdefer releaseLinear(ctx, attn_norm);
            const to_q = try uploadLinear(ctx, b.to_q.weight, b.to_q.bias, 1024, 1024);
            errdefer releaseLinear(ctx, to_q);
            const to_k = try uploadLinear(ctx, b.to_k.weight, b.to_k.bias, 1024, 1024);
            errdefer releaseLinear(ctx, to_k);
            const to_v = try uploadLinear(ctx, b.to_v.weight, b.to_v.bias, 1024, 1024);
            errdefer releaseLinear(ctx, to_v);
            const to_out = try uploadLinear(ctx, b.to_out.weight, b.to_out.bias, 1024, 1024);
            errdefer releaseLinear(ctx, to_out);
            const ff0 = try uploadLinear(ctx, b.ff0.weight, b.ff0.bias, 1024, 2048);
            errdefer releaseLinear(ctx, ff0);
            const ff2 = try uploadLinear(ctx, b.ff2.weight, b.ff2.bias, 2048, 1024);

            blocks[i] = .{
                .attn_norm = attn_norm,
                .to_q = to_q,
                .to_k = to_k,
                .to_v = to_v,
                .to_out = to_out,
                .ff0 = ff0,
                .ff2 = ff2,
            };
            loaded_blocks += 1;
        }

        const norm_out = try uploadLinear(ctx, cpu_model.norm_out.weight, cpu_model.norm_out.bias, 1024, 2048);
        errdefer releaseLinear(ctx, norm_out);
        const proj_out = try uploadLinear(ctx, cpu_model.proj_out.weight, cpu_model.proj_out.bias, 1024, 100);

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .library = library,
            .pipe_gemm = pipe_gemm,
            .pipe_concat = pipe_concat,
            .pipe_conv_pos = pipe_conv_pos,
            .pipe_ada_norm = pipe_ada_norm,
            .pipe_rope = pipe_rope,
            .pipe_sdpa = pipe_sdpa,
            .pipe_gated_res = pipe_gated_res,
            .input_proj = input_proj,
            .conv0_w = conv0_w,
            .conv0_b = conv0_b,
            .conv2_w = conv2_w,
            .conv2_b = conv2_b,
            .blocks = blocks,
            .norm_out = norm_out,
            .proj_out = proj_out,
        };
    }

    pub fn deinit(self: *MetalF5Model) void {
        releaseLinear(self.ctx, self.proj_out);
        releaseLinear(self.ctx, self.norm_out);
        for (self.blocks) |b| {
            releaseLinear(self.ctx, b.ff2);
            releaseLinear(self.ctx, b.ff0);
            releaseLinear(self.ctx, b.to_out);
            releaseLinear(self.ctx, b.to_v);
            releaseLinear(self.ctx, b.to_k);
            releaseLinear(self.ctx, b.to_q);
            releaseLinear(self.ctx, b.attn_norm);
        }
        self.ctx.releaseBuffer(self.conv2_b);
        self.ctx.releaseBuffer(self.conv2_w);
        self.ctx.releaseBuffer(self.conv0_b);
        self.ctx.releaseBuffer(self.conv0_w);
        releaseLinear(self.ctx, self.input_proj);

        self.ctx.releaseObject(self.pipe_gated_res);
        self.ctx.releaseObject(self.pipe_sdpa);
        self.ctx.releaseObject(self.pipe_rope);
        self.ctx.releaseObject(self.pipe_ada_norm);
        self.ctx.releaseObject(self.pipe_conv_pos);
        self.ctx.releaseObject(self.pipe_concat);
        self.ctx.releaseObject(self.pipe_gemm);
        self.ctx.releaseObject(self.library);
        self.* = undefined;
    }

    fn encodeGemm(
        self: *const MetalF5Model,
        encoder: *anyopaque,
        a_buf: *anyopaque,
        lin: GpuLinear,
        c_buf: *anyopaque,
        m: u32,
        apply_gelu: bool,
    ) void {
        const params = GemmParams{
            .M = m,
            .N = lin.out_dim,
            .K = lin.in_dim,
            .apply_gelu = if (apply_gelu) 1 else 0,
        };
        const grid = metal.MTLSize{
            .width = (@as(usize, lin.out_dim) + 63) / 64,
            .height = (@as(usize, m) + 63) / 64,
            .depth = 1,
        };
        const tg = metal.MTLSize{ .width = 128, .height = 1, .depth = 1 };
        const bufs = [_]metal.BufferBinding{
            .{ .buf = a_buf, .index = 0 },
            .{ .buf = lin.w_f16, .index = 1 },
            .{ .buf = lin.b_f32, .index = 2 },
            .{ .buf = c_buf, .index = 3 },
        };
        const bytes = [_]metal.BytesBinding{
            .{ .ptr = &params, .len = @sizeOf(GemmParams), .index = 4 },
        };
        self.ctx.encodeDispatch(encoder, self.pipe_gemm, &bufs, &bytes, grid, tg);
    }

    /// Reusable GPU scratch workspace for a fixed `(seq_len, batch)` across all ODE steps.
    const Scratch = struct {
        ctx: *metal.MetalContext,
        x_t: *anyopaque, // [seq_len * 100]
        cond: *anyopaque, // [seq_len * 100]
        text_cond: *anyopaque, // [seq_len * 512]
        text_uncond: *anyopaque, // [seq_len * 512]
        t_silu: *anyopaque, // [1024]
        rope_cos: *anyopaque, // [seq_len * 32]
        rope_sin: *anyopaque, // [seq_len * 32]
        concat: *anyopaque, // [M * 712]
        x: *anyopaque, // [M * 1024]
        pos_tmp: *anyopaque, // [M * 1024]
        ada: *anyopaque, // [6144]
        norm: *anyopaque, // [M * 1024]
        q: *anyopaque, // [M * 1024]
        k: *anyopaque, // [M * 1024]
        v: *anyopaque, // [M * 1024]
        attn_out: *anyopaque, // [M * 1024]
        proj: *anyopaque, // [M * 1024]
        ff: *anyopaque, // [M * 2048]
        out: *anyopaque, // [M * 100]

        fn init(ctx: *metal.MetalContext, seq_len: usize, batch: usize) !Scratch {
            const m = seq_len * batch;
            const x_t = try ctx.createSharedBuffer(seq_len * 100 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(x_t);
            const cond = try ctx.createSharedBuffer(seq_len * 100 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(cond);
            const text_cond = try ctx.createSharedBuffer(seq_len * 512 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(text_cond);
            const text_uncond = try ctx.createSharedBuffer(seq_len * 512 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(text_uncond);
            const t_silu = try ctx.createSharedBuffer(1024 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(t_silu);
            const rope_cos = try ctx.createSharedBuffer(seq_len * 32 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(rope_cos);
            const rope_sin = try ctx.createSharedBuffer(seq_len * 32 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(rope_sin);
            const concat = try ctx.createSharedBuffer(m * 712 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(concat);
            const x = try ctx.createSharedBuffer(m * 1024 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(x);
            const pos_tmp = try ctx.createSharedBuffer(m * 1024 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(pos_tmp);
            const ada = try ctx.createSharedBuffer(6144 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(ada);
            const norm = try ctx.createSharedBuffer(m * 1024 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(norm);
            const q = try ctx.createSharedBuffer(m * 1024 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(q);
            const k = try ctx.createSharedBuffer(m * 1024 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(k);
            const v = try ctx.createSharedBuffer(m * 1024 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(v);
            const attn_out = try ctx.createSharedBuffer(m * 1024 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(attn_out);
            const proj = try ctx.createSharedBuffer(m * 1024 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(proj);
            const ff = try ctx.createSharedBuffer(m * 2048 * @sizeOf(f32));
            errdefer ctx.releaseBuffer(ff);
            const out = try ctx.createSharedBuffer(m * 100 * @sizeOf(f32));

            return .{
                .ctx = ctx,
                .x_t = x_t,
                .cond = cond,
                .text_cond = text_cond,
                .text_uncond = text_uncond,
                .t_silu = t_silu,
                .rope_cos = rope_cos,
                .rope_sin = rope_sin,
                .concat = concat,
                .x = x,
                .pos_tmp = pos_tmp,
                .ada = ada,
                .norm = norm,
                .q = q,
                .k = k,
                .v = v,
                .attn_out = attn_out,
                .proj = proj,
                .ff = ff,
                .out = out,
            };
        }

        fn deinit(self: *Scratch) void {
            self.ctx.releaseBuffer(self.out);
            self.ctx.releaseBuffer(self.ff);
            self.ctx.releaseBuffer(self.proj);
            self.ctx.releaseBuffer(self.attn_out);
            self.ctx.releaseBuffer(self.v);
            self.ctx.releaseBuffer(self.k);
            self.ctx.releaseBuffer(self.q);
            self.ctx.releaseBuffer(self.norm);
            self.ctx.releaseBuffer(self.ada);
            self.ctx.releaseBuffer(self.pos_tmp);
            self.ctx.releaseBuffer(self.x);
            self.ctx.releaseBuffer(self.concat);
            self.ctx.releaseBuffer(self.rope_sin);
            self.ctx.releaseBuffer(self.rope_cos);
            self.ctx.releaseBuffer(self.t_silu);
            self.ctx.releaseBuffer(self.text_uncond);
            self.ctx.releaseBuffer(self.text_cond);
            self.ctx.releaseBuffer(self.cond);
            self.ctx.releaseBuffer(self.x_t);
            self.* = undefined;
        }
    };

    /// Encodes and executes one full 22-layer DiT step into a single Metal CommandBuffer.
    fn runDiTStepPass(
        self: *const MetalF5Model,
        scratch: *const Scratch,
        seq_len: u32,
        batch: u32,
        drop_audio_cond0: bool,
    ) !void {
        const m: u32 = seq_len * batch;
        const pass = try self.ctx.beginCommandPass();
        defer self.ctx.endCommandPass(pass);
        const enc = pass.encoder;

        // 1. Build input concat [M, 712]
        {
            const p = ConcatParams{
                .seq_len = seq_len,
                .batch = batch,
                .drop_audio_cond0 = if (drop_audio_cond0) 1 else 0,
            };
            const bufs = [_]metal.BufferBinding{
                .{ .buf = scratch.x_t, .index = 0 },
                .{ .buf = scratch.cond, .index = 1 },
                .{ .buf = scratch.text_cond, .index = 2 },
                .{ .buf = scratch.text_uncond, .index = 3 },
                .{ .buf = scratch.concat, .index = 4 },
            };
            const bytes = [_]metal.BytesBinding{.{ .ptr = &p, .len = @sizeOf(ConcatParams), .index = 5 }};
            self.ctx.encodeDispatch(
                enc,
                self.pipe_concat,
                &bufs,
                &bytes,
                .{ .width = (712 + 15) / 16, .height = (@as(usize, m) + 15) / 16, .depth = 1 },
                .{ .width = 16, .height = 16, .depth = 1 },
            );
        }

        // 2. input_embed.proj: [M, 712] -> [M, 1024]
        self.encodeGemm(enc, scratch.concat, self.input_proj, scratch.x, m, false);

        // 3. conv_pos_embed: conv0 + mish -> pos_tmp, conv2 + mish + residual -> x
        {
            const p0 = ConvPosParams{ .seq_len = seq_len, .batch = batch, .residual_add = 0 };
            const bufs0 = [_]metal.BufferBinding{
                .{ .buf = scratch.x, .index = 0 },
                .{ .buf = self.conv0_w, .index = 1 },
                .{ .buf = self.conv0_b, .index = 2 },
                .{ .buf = scratch.pos_tmp, .index = 3 },
            };
            const bytes0 = [_]metal.BytesBinding{.{ .ptr = &p0, .len = @sizeOf(ConvPosParams), .index = 4 }};
            self.ctx.encodeDispatch(
                enc,
                self.pipe_conv_pos,
                &bufs0,
                &bytes0,
                .{ .width = (@as(usize, seq_len) + 31) / 32, .height = 16, .depth = batch },
                .{ .width = 128, .height = 1, .depth = 1 },
            );

            const p2 = ConvPosParams{ .seq_len = seq_len, .batch = batch, .residual_add = 1 };
            const bufs2 = [_]metal.BufferBinding{
                .{ .buf = scratch.pos_tmp, .index = 0 },
                .{ .buf = self.conv2_w, .index = 1 },
                .{ .buf = self.conv2_b, .index = 2 },
                .{ .buf = scratch.x, .index = 3 },
            };
            const bytes2 = [_]metal.BytesBinding{.{ .ptr = &p2, .len = @sizeOf(ConvPosParams), .index = 4 }};
            self.ctx.encodeDispatch(
                enc,
                self.pipe_conv_pos,
                &bufs2,
                &bytes2,
                .{ .width = (@as(usize, seq_len) + 31) / 32, .height = 16, .depth = batch },
                .{ .width = 128, .height = 1, .depth = 1 },
            );
        }

        // 4. 22x DiTBlock
        for (self.blocks) |blk| {
            // AdaLayerNormZero params: [1, 1024] -> [1, 6144]
            self.encodeGemm(enc, scratch.t_silu, blk.attn_norm, scratch.ada, 1, false);

            // Modulated LayerNorm (MSA): shift=0, scale=1024
            {
                const p = AdaNormParams{ .rows = m, .dim = 1024, .scale_off = 1024, .shift_off = 0, .eps = 1e-6 };
                const bufs = [_]metal.BufferBinding{
                    .{ .buf = scratch.x, .index = 0 },
                    .{ .buf = scratch.ada, .index = 1 },
                    .{ .buf = scratch.norm, .index = 2 },
                };
                const bytes = [_]metal.BytesBinding{.{ .ptr = &p, .len = @sizeOf(AdaNormParams), .index = 3 }};
                self.ctx.encodeDispatch(enc, self.pipe_ada_norm, &bufs, &bytes, .{ .width = m, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }

            // Q, K, V projections
            self.encodeGemm(enc, scratch.norm, blk.to_q, scratch.q, m, false);
            self.encodeGemm(enc, scratch.norm, blk.to_k, scratch.k, m, false);
            self.encodeGemm(enc, scratch.norm, blk.to_v, scratch.v, m, false);

            // Interleaved RoPE on Q and K
            {
                const p = RopeParams{ .seq_len = seq_len, .batch = batch };
                const bufs = [_]metal.BufferBinding{
                    .{ .buf = scratch.q, .index = 0 },
                    .{ .buf = scratch.k, .index = 1 },
                    .{ .buf = scratch.rope_cos, .index = 2 },
                    .{ .buf = scratch.rope_sin, .index = 3 },
                };
                const bytes = [_]metal.BytesBinding{.{ .ptr = &p, .len = @sizeOf(RopeParams), .index = 4 }};
                self.ctx.encodeDispatch(
                    enc,
                    self.pipe_rope,
                    &bufs,
                    &bytes,
                    .{ .width = 512 / 16, .height = (@as(usize, m) + 15) / 16, .depth = 1 },
                    .{ .width = 16, .height = 16, .depth = 1 },
                );
            }

            // Bidirectional SDPA (16 heads, head_dim=64, scale=0.125)
            {
                const p = SdpaParams{ .seq_len = seq_len, .batch = batch, .scale = 0.125 };
                const bufs = [_]metal.BufferBinding{
                    .{ .buf = scratch.q, .index = 0 },
                    .{ .buf = scratch.k, .index = 1 },
                    .{ .buf = scratch.v, .index = 2 },
                    .{ .buf = scratch.attn_out, .index = 3 },
                };
                const bytes = [_]metal.BytesBinding{.{ .ptr = &p, .len = @sizeOf(SdpaParams), .index = 4 }};
                self.ctx.encodeDispatch(
                    enc,
                    self.pipe_sdpa,
                    &bufs,
                    &bytes,
                    .{ .width = (@as(usize, seq_len) + 31) / 32, .height = 16, .depth = batch },
                    .{ .width = 128, .height = 1, .depth = 1 },
                );
            }

            // to_out + gated residual (gate_msa = 2048)
            self.encodeGemm(enc, scratch.attn_out, blk.to_out, scratch.proj, m, false);
            {
                const p = GatedResParams{ .rows = m, .dim = 1024, .gate_off = 2048 };
                const bufs = [_]metal.BufferBinding{
                    .{ .buf = scratch.x, .index = 0 },
                    .{ .buf = scratch.proj, .index = 1 },
                    .{ .buf = scratch.ada, .index = 2 },
                };
                const bytes = [_]metal.BytesBinding{.{ .ptr = &p, .len = @sizeOf(GatedResParams), .index = 3 }};
                self.ctx.encodeDispatch(
                    enc,
                    self.pipe_gated_res,
                    &bufs,
                    &bytes,
                    .{ .width = 1024 / 16, .height = (@as(usize, m) + 15) / 16, .depth = 1 },
                    .{ .width = 16, .height = 16, .depth = 1 },
                );
            }

            // Modulated LayerNorm (MLP): shift=3072, scale=4096
            {
                const p = AdaNormParams{ .rows = m, .dim = 1024, .scale_off = 4096, .shift_off = 3072, .eps = 1e-6 };
                const bufs = [_]metal.BufferBinding{
                    .{ .buf = scratch.x, .index = 0 },
                    .{ .buf = scratch.ada, .index = 1 },
                    .{ .buf = scratch.norm, .index = 2 },
                };
                const bytes = [_]metal.BytesBinding{.{ .ptr = &p, .len = @sizeOf(AdaNormParams), .index = 3 }};
                self.ctx.encodeDispatch(enc, self.pipe_ada_norm, &bufs, &bytes, .{ .width = m, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }

            // FF0 (1024 -> 2048 + GELU tanh) -> FF2 (2048 -> 1024) + gated residual (gate_mlp = 5120)
            self.encodeGemm(enc, scratch.norm, blk.ff0, scratch.ff, m, true);
            self.encodeGemm(enc, scratch.ff, blk.ff2, scratch.proj, m, false);
            {
                const p = GatedResParams{ .rows = m, .dim = 1024, .gate_off = 5120 };
                const bufs = [_]metal.BufferBinding{
                    .{ .buf = scratch.x, .index = 0 },
                    .{ .buf = scratch.proj, .index = 1 },
                    .{ .buf = scratch.ada, .index = 2 },
                };
                const bytes = [_]metal.BytesBinding{.{ .ptr = &p, .len = @sizeOf(GatedResParams), .index = 3 }};
                self.ctx.encodeDispatch(
                    enc,
                    self.pipe_gated_res,
                    &bufs,
                    &bytes,
                    .{ .width = 1024 / 16, .height = (@as(usize, m) + 15) / 16, .depth = 1 },
                    .{ .width = 16, .height = 16, .depth = 1 },
                );
            }
        }

        // 5. OutputHead: norm_out (1024 -> 2048: scale=0, shift=1024) -> AdaNorm -> proj_out (1024 -> 100)
        self.encodeGemm(enc, scratch.t_silu, self.norm_out, scratch.ada, 1, false);
        {
            const p = AdaNormParams{ .rows = m, .dim = 1024, .scale_off = 0, .shift_off = 1024, .eps = 1e-6 };
            const bufs = [_]metal.BufferBinding{
                .{ .buf = scratch.x, .index = 0 },
                .{ .buf = scratch.ada, .index = 1 },
                .{ .buf = scratch.norm, .index = 2 },
            };
            const bytes = [_]metal.BytesBinding{.{ .ptr = &p, .len = @sizeOf(AdaNormParams), .index = 3 }};
            self.ctx.encodeDispatch(enc, self.pipe_ada_norm, &bufs, &bytes, .{ .width = m, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        self.encodeGemm(enc, scratch.norm, self.proj_out, scratch.out, m, false);
    }

    /// Single-step DiT forward on Metal FP16 (for parity verification against CPU FP32).
    pub fn forwardDiTStepMetal(
        self: *const MetalF5Model,
        cpu_model: *const f5_tts.F5TtsModel,
        x_t: []const f32,
        cond: []const f32,
        text_emb: []const f32,
        t: f32,
        seq_len: usize,
        drop_audio_cond: bool,
        out: []f32,
    ) !void {
        var scratch = try Scratch.init(self.ctx, seq_len, 1);
        defer scratch.deinit();

        const x_t_dst: [*]f32 = @ptrCast(@alignCast(self.ctx.bufferContents(scratch.x_t).?));
        @memcpy(x_t_dst[0 .. seq_len * 100], x_t);
        const cond_dst: [*]f32 = @ptrCast(@alignCast(self.ctx.bufferContents(scratch.cond).?));
        @memcpy(cond_dst[0 .. seq_len * 100], cond);
        const txt_dst: [*]f32 = @ptrCast(@alignCast(self.ctx.bufferContents(scratch.text_cond).?));
        @memcpy(txt_dst[0 .. seq_len * 512], text_emb);

        // Precompute RoPE
        const rc_dst: [*]f32 = @ptrCast(@alignCast(self.ctx.bufferContents(scratch.rope_cos).?));
        const rs_dst: [*]f32 = @ptrCast(@alignCast(self.ctx.bufferContents(scratch.rope_sin).?));
        for (0..seq_len) |pos| {
            const pf: f32 = @floatFromInt(pos);
            for (0..32) |k| {
                const angle = pf * cpu_model.rotary_inv_freq[k];
                rc_dst[pos * 32 + k] = @cos(angle);
                rs_dst[pos * 32 + k] = @sin(angle);
            }
        }

        // TimeEmbed + SiLU
        const t_emb = cpu_model.forwardTimeEmbed(t);
        const t_dst: [*]f32 = @ptrCast(@alignCast(self.ctx.bufferContents(scratch.t_silu).?));
        for (0..1024) |i| t_dst[i] = t_emb[i] / (1.0 + @exp(-t_emb[i]));

        try self.runDiTStepPass(&scratch, @intCast(seq_len), 1, drop_audio_cond);

        const out_src: [*]const f32 = @ptrCast(@alignCast(self.ctx.bufferContents(scratch.out).?));
        @memcpy(out, out_src[0 .. seq_len * 100]);
    }
};

/// Full Euler ODE sampler on Metal FP16 with batched CFG (`batch = 2`) and cached `TextEmbedding`.
/// Returns `generated_mel` of shape `[(total_len - ref_mel_len) * 100]` (caller owns).
pub fn sampleMetal(
    allocator: std.mem.Allocator,
    metal_model: *const MetalF5Model,
    cpu_model: *const f5_tts.F5TtsModel,
    ref_mel: []const f32,
    ref_text_ids: []const u32,
    gen_text_ids: []const u32,
    total_len: usize,
    nfe_steps: usize,
    cfg_strength: f32,
    sway_coef: f32,
    seed: u64,
) ![]f32 {
    return sampleMetalWithTeaCache(
        allocator,
        metal_model,
        cpu_model,
        ref_mel,
        ref_text_ids,
        gen_text_ids,
        total_len,
        nfe_steps,
        cfg_strength,
        sway_coef,
        seed,
        0.0,
    );
}

/// Full Euler ODE sampler on Metal FP16 with optional TeaCache / Delta-Step Caching.
/// When `teacache_thresh > 0.0`, intermediate DiT steps whose accumulated relative L1 change
/// on the generated `x_t` slice stays below `teacache_thresh` reuse the cached velocity `v_cached`.
/// First (`step == 0`) and last (`step == nfe_steps - 1`) steps are always computed in full.
pub fn sampleMetalWithTeaCache(
    allocator: std.mem.Allocator,
    metal_model: *const MetalF5Model,
    cpu_model: *const f5_tts.F5TtsModel,
    ref_mel: []const f32,
    ref_text_ids: []const u32,
    gen_text_ids: []const u32,
    total_len: usize,
    nfe_steps: usize,
    cfg_strength: f32,
    sway_coef: f32,
    seed: u64,
    teacache_thresh: f32,
) ![]f32 {
    const mel_dim: usize = 100;
    if (ref_mel.len % mel_dim != 0) return error.InvalidRefMel;
    const ref_mel_len = ref_mel.len / mel_dim;
    if (ref_mel_len == 0 or total_len <= ref_mel_len) return error.InvalidRefMel;
    if (nfe_steps == 0) return error.InvalidNfeSteps;

    // 1. Concatenate ref_text_ids + gen_text_ids and cache TextEmbedding once
    const all_ids = try allocator.alloc(u32, ref_text_ids.len + gen_text_ids.len);
    defer allocator.free(all_ids);
    @memcpy(all_ids[0..ref_text_ids.len], ref_text_ids);
    @memcpy(all_ids[ref_text_ids.len..], gen_text_ids);

    const use_cfg = cfg_strength > 0.0;
    const batch: usize = if (use_cfg) 2 else 1;

    const text_cond = try cpu_model.forwardTextEmbed(allocator, all_ids, total_len, false);
    defer allocator.free(text_cond);
    const text_uncond = if (use_cfg)
        try cpu_model.forwardTextEmbed(allocator, all_ids, total_len, true)
    else
        null;
    defer if (text_uncond) |u| allocator.free(u);

    // 2. Allocate reusable Metal scratch for all NFE steps
    var scratch = try MetalF5Model.Scratch.init(metal_model.ctx, total_len, batch);
    defer scratch.deinit();

    // Upload constant buffers once: cond, text_cond, text_uncond, rope_cos, rope_sin
    const cond_dst: [*]f32 = @ptrCast(@alignCast(metal_model.ctx.bufferContents(scratch.cond).?));
    @memcpy(cond_dst[0 .. ref_mel_len * mel_dim], ref_mel);
    @memset(cond_dst[ref_mel_len * mel_dim .. total_len * mel_dim], 0.0);

    const tc_dst: [*]f32 = @ptrCast(@alignCast(metal_model.ctx.bufferContents(scratch.text_cond).?));
    @memcpy(tc_dst[0 .. total_len * 512], text_cond);
    if (text_uncond) |tu| {
        const tu_dst: [*]f32 = @ptrCast(@alignCast(metal_model.ctx.bufferContents(scratch.text_uncond).?));
        @memcpy(tu_dst[0 .. total_len * 512], tu);
    }

    const rc_dst: [*]f32 = @ptrCast(@alignCast(metal_model.ctx.bufferContents(scratch.rope_cos).?));
    const rs_dst: [*]f32 = @ptrCast(@alignCast(metal_model.ctx.bufferContents(scratch.rope_sin).?));
    for (0..total_len) |pos| {
        const pf: f32 = @floatFromInt(pos);
        for (0..32) |k| {
            const angle = pf * cpu_model.rotary_inv_freq[k];
            rc_dst[pos * 32 + k] = @cos(angle);
            rs_dst[pos * 32 + k] = @sin(angle);
        }
    }

    // 3. Initialize x_0 ~ N(0, I) directly in shared Metal buffer `scratch.x_t`
    const x_buf: [*]f32 = @ptrCast(@alignCast(metal_model.ctx.bufferContents(scratch.x_t).?));
    var rng = f5_tts.Xoshiro256PlusPlus.init(seed);
    rng.fillNormal(x_buf[0 .. total_len * mel_dim]);

    // 4. Sway time grid t in [0, 1]
    const t_grid = try allocator.alloc(f32, nfe_steps + 1);
    defer allocator.free(t_grid);
    for (0..nfe_steps + 1) |i| {
        const lin: f64 = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(nfe_steps));
        const sway: f64 = @floatCast(sway_coef);
        const t_val = lin + sway * (@cos(std.math.pi * 0.5 * lin) - 1.0 + lin);
        t_grid[i] = @floatCast(t_val);
    }

    const t_dst: [*]f32 = @ptrCast(@alignCast(metal_model.ctx.bufferContents(scratch.t_silu).?));
    const out_ptr: [*]const f32 = @ptrCast(@alignCast(metal_model.ctx.bufferContents(scratch.out).?));
    const n_mel = total_len * mel_dim;
    const gen_start = ref_mel_len * mel_dim;
    const gen_n_mel = n_mel - gen_start;

    const use_teacache = teacache_thresh > 0.0;
    const v_cached: ?[]f32 = if (use_teacache) try allocator.alloc(f32, n_mel) else null;
    defer if (v_cached) |vc| allocator.free(vc);
    const x_prev: ?[]f32 = if (use_teacache) try allocator.alloc(f32, gen_n_mel) else null;
    defer if (x_prev) |xp| allocator.free(xp);

    var accum_rel_l1: f32 = 0.0;
    var has_prev: bool = false;
    var skipped_steps: usize = 0;
    var computed_steps: usize = 0;

    // 5. Euler ODE loop (1 CommandBuffer per step, batched CFG, optional TeaCache)
    for (0..nfe_steps) |step| {
        const t = t_grid[step];
        const dt = t_grid[step + 1] - t;
        // Protect initial denoising (first 25% steps) and final refinement (last 15% steps)
        // so TeaCache never skips critical early noise-removal or late high-frequency detail.
        const warmup_steps = @max(@as(usize, 1), nfe_steps / 4);
        const tail_steps = @max(@as(usize, 1), (nfe_steps + 6) / 7);
        const is_boundary = (step < warmup_steps) or (step + tail_steps >= nfe_steps);

        var skip = false;
        if (use_teacache and !is_boundary and has_prev) {
            var diff_l1: f64 = 0.0;
            var prev_l1: f64 = 0.0;
            for (x_buf[gen_start..n_mel], x_prev.?) |cur, prev| {
                diff_l1 += @abs(@as(f64, cur) - @as(f64, prev));
                prev_l1 += @abs(@as(f64, prev));
            }
            const rel_l1: f32 = @floatCast(diff_l1 / (prev_l1 + 1e-6));
            accum_rel_l1 += rel_l1;
            if (accum_rel_l1 < teacache_thresh) {
                skip = true;
            }
        }

        if (skip) {
            skipped_steps += 1;
            const vc = v_cached.?;
            for (0..n_mel) |i| {
                x_buf[i] += dt * vc[i];
            }
        } else {
            computed_steps += 1;
            if (use_teacache) {
                @memcpy(x_prev.?, x_buf[gen_start..n_mel]);
                has_prev = true;
                accum_rel_l1 = 0.0;
            }

            const t_emb = cpu_model.forwardTimeEmbed(t);
            for (0..1024) |i| t_dst[i] = t_emb[i] / (1.0 + @exp(-t_emb[i]));

            try metal_model.runDiTStepPass(&scratch, @intCast(total_len), @intCast(batch), false);

            if (use_cfg) {
                const pred_cond = out_ptr[0..n_mel];
                const pred_uncond = out_ptr[n_mel .. n_mel * 2];
                if (v_cached) |vc| {
                    for (0..n_mel) |i| {
                        const vel = pred_cond[i] + cfg_strength * (pred_cond[i] - pred_uncond[i]);
                        vc[i] = vel;
                        x_buf[i] += dt * vel;
                    }
                } else {
                    for (0..n_mel) |i| {
                        const vel = pred_cond[i] + cfg_strength * (pred_cond[i] - pred_uncond[i]);
                        x_buf[i] += dt * vel;
                    }
                }
            } else {
                if (v_cached) |vc| {
                    for (0..n_mel) |i| {
                        const vel = out_ptr[i];
                        vc[i] = vel;
                        x_buf[i] += dt * vel;
                    }
                } else {
                    for (0..n_mel) |i| {
                        x_buf[i] += dt * out_ptr[i];
                    }
                }
            }
        }
    }

    if (use_teacache) {
        std.debug.print(
            "teacache_skipped={d}/{d} (computed={d}, thresh={d:.3})\n",
            .{ skipped_steps, nfe_steps, computed_steps, teacache_thresh },
        );
    }

    // 6. Slice generated mel out[ref_mel_len..total_len)
    const gen_len = total_len - ref_mel_len;
    const out_mel = try allocator.alloc(f32, gen_len * mel_dim);
    @memcpy(out_mel, x_buf[ref_mel_len * mel_dim .. total_len * mel_dim]);
    return out_mel;
}

// ============================================================================
// Unit / Parity Test & Ceiling-First Benchmark
// ============================================================================

fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

test "metal_f5: parity Metal FP16 vs CPU FP32 (seq_len=64) and RTF benchmark (T=700)" {
    if (builtin.os.tag != .macos) return;

    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const tmpdir = std.c.getenv("TMPDIR");
    const tmp_slice: []const u8 = if (tmpdir) |p| std.mem.span(p) else "/tmp";

    var model_path_buf: [512]u8 = undefined;
    const model_path = try std.fmt.bufPrint(
        &model_path_buf,
        "{s}/z_infer_target/tts-eval-f5/models/misha-v2/F5TTS_v1_Base_v2/model_last_inference.safetensors",
        .{tmp_slice},
    );

    var cpu_model = f5_tts.F5TtsModel.load(alloc, io, model_path) catch |err| switch (err) {
        error.FileNotFound => return, // Skip if weights not downloaded
        else => return err,
    };
    defer cpu_model.deinit();

    var ctx = metal.MetalContext.init(alloc) catch |err| switch (err) {
        metal.MetalError.MetalUnavailable, metal.MetalError.DeviceCreationFailed => return,
        else => return err,
    };
    defer ctx.deinit();

    var gpu_model = try MetalF5Model.init(alloc, &ctx, &cpu_model);
    defer gpu_model.deinit();

    // 1. Parity test: 1-step DiT Metal FP16 vs CPU FP32 on seq_len = 64
    const seq_len: usize = 64;
    const text_ids = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const text_emb = try cpu_model.forwardTextEmbed(alloc, &text_ids, seq_len, false);
    defer alloc.free(text_emb);

    const x_t = try alloc.alloc(f32, seq_len * 100);
    defer alloc.free(x_t);
    const cond = try alloc.alloc(f32, seq_len * 100);
    defer alloc.free(cond);
    var rng = f5_tts.Xoshiro256PlusPlus.init(42);
    rng.fillNormal(x_t);
    rng.fillNormal(cond[0 .. 16 * 100]);
    @memset(cond[16 * 100 ..], 0.0);

    const cpu_out = try alloc.alloc(f32, seq_len * 100);
    defer alloc.free(cpu_out);
    const gpu_out = try alloc.alloc(f32, seq_len * 100);
    defer alloc.free(gpu_out);

    try gpu_model.forwardDiTStepMetal(&cpu_model, x_t, cond, text_emb, 0.5, seq_len, false, gpu_out);

    var nan_count: usize = 0;
    for (gpu_out) |v| {
        if (!std.math.isFinite(v)) nan_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), nan_count);

    try cpu_model.forwardDiTStep(alloc, x_t, cond, text_emb, 0.5, seq_len, false, cpu_out);

    const cos = cosineSimilarity(cpu_out, gpu_out);
    std.debug.print("\n[metal_f5] Parity (seq_len=64): cos(Metal FP16, CPU FP32) = {d:.6}, NaN/Inf = {d}\n", .{ cos, nan_count });
    try std.testing.expect(cos >= 0.999);

    // 2. Ceiling-first benchmark on T_total = 700 (~7.47s audio at 24kHz / hop 256)
    const t_total: usize = 700;
    const t_ref: usize = 200;
    const ref_mel = try alloc.alloc(f32, t_ref * 100);
    defer alloc.free(ref_mel);
    rng.fillNormal(ref_mel);

    const audio_sec: f64 = @as(f64, @floatFromInt(t_total - t_ref)) * 256.0 / 24000.0;
    const total_audio_sec: f64 = @as(f64, @floatFromInt(t_total)) * 256.0 / 24000.0;

    inline for ([_]usize{ 32, 24 }) |nfe| {
        const t0 = nowNs();
        const gen_mel = try sampleMetal(alloc, &gpu_model, &cpu_model, ref_mel, &text_ids, &text_ids, t_total, nfe, 2.0, -1.0, 42);
        const t1 = nowNs();
        defer alloc.free(gen_mel);

        for (gen_mel) |v| try std.testing.expect(std.math.isFinite(v));

        const elapsed_s = @as(f64, @floatFromInt(t1 -| t0)) / 1e9;
        const rtf_gen = elapsed_s / audio_sec;
        const rtf_total = elapsed_s / total_audio_sec;
        std.debug.print("[metal_f5] Bench (T_total=700, T_gen=500, nfe={d}): {d:.3}s | RTF(gen={d:.2}s)={d:.3} | RTF(total={d:.2}s)={d:.3}\n", .{
            nfe, elapsed_s, audio_sec, rtf_gen, total_audio_sec, rtf_total,
        });
    }
}

test "metal_f5_profile: breakdown T=1064 B=2" {
    if (builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const tmpdir = std.c.getenv("TMPDIR");
    const tmp_slice: []const u8 = if (tmpdir) |p| std.mem.span(p) else "/tmp";
    var model_path_buf: [512]u8 = undefined;
    const model_path = try std.fmt.bufPrint(
        &model_path_buf,
        "{s}/z_infer_target/tts-eval-f5/models/misha-v2/F5TTS_v1_Base_v2/model_last_inference.safetensors",
        .{tmp_slice},
    );
    var cpu_model = f5_tts.F5TtsModel.load(alloc, io, model_path) catch return;
    defer cpu_model.deinit();
    var ctx = metal.MetalContext.init(alloc) catch return;
    defer ctx.deinit();
    ctx.profile_enabled = true;

    var gpu_model = try MetalF5Model.init(alloc, &ctx, &cpu_model);
    defer gpu_model.deinit();

    const seq_len: u32 = 1064;
    const batch: u32 = 2;
    const m: u32 = seq_len * batch;

    // 1. CPU TextEmbed x2
    const t_te0 = nowNs();
    const ids = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 };
    const tc = try cpu_model.forwardTextEmbed(alloc, &ids, seq_len, false);
    defer alloc.free(tc);
    const tu = try cpu_model.forwardTextEmbed(alloc, &ids, seq_len, true);
    defer alloc.free(tu);
    const te_ms = @as(f64, @floatFromInt(nowNs() -| t_te0)) / 1e6;

    var scratch = try MetalF5Model.Scratch.init(&ctx, seq_len, batch);
    defer scratch.deinit();

    // Warmup 1 full step
    try gpu_model.runDiTStepPass(&scratch, seq_len, batch, false);
    // Timed full step (single CB)
    try gpu_model.runDiTStepPass(&scratch, seq_len, batch, false);
    const full_step_gpu_ms = ctx.last_cb_timings.gpu_exec_ms;
    const full_step_wait_ms = ctx.last_cb_timings.cpu_wait_ms;

    // Split-pass breakdown for 1 step:
    // A. concat + input_proj
    {
        const pass = try ctx.beginCommandPass();
        gpu_model.encodeGemm(pass.encoder, scratch.concat, gpu_model.input_proj, scratch.x, m, false);
        ctx.endCommandPass(pass);
    }
    const input_proj_ms = ctx.last_cb_timings.gpu_exec_ms;

    // B. conv_pos (2x)
    {
        const pass = try ctx.beginCommandPass();
        const p0 = ConvPosParams{ .seq_len = seq_len, .batch = batch, .residual_add = 0 };
        const bufs0 = [_]metal.BufferBinding{
            .{ .buf = scratch.x, .index = 0 },
            .{ .buf = gpu_model.conv0_w, .index = 1 },
            .{ .buf = gpu_model.conv0_b, .index = 2 },
            .{ .buf = scratch.pos_tmp, .index = 3 },
        };
        const bytes0 = [_]metal.BytesBinding{.{ .ptr = &p0, .len = @sizeOf(ConvPosParams), .index = 4 }};
        ctx.encodeDispatch(pass.encoder, gpu_model.pipe_conv_pos, &bufs0, &bytes0, .{ .width = (@as(usize, seq_len) + 31) / 32, .height = 16, .depth = batch }, .{ .width = 128, .height = 1, .depth = 1 });
        const p2 = ConvPosParams{ .seq_len = seq_len, .batch = batch, .residual_add = 1 };
        const bufs2 = [_]metal.BufferBinding{
            .{ .buf = scratch.pos_tmp, .index = 0 },
            .{ .buf = gpu_model.conv2_w, .index = 1 },
            .{ .buf = gpu_model.conv2_b, .index = 2 },
            .{ .buf = scratch.x, .index = 3 },
        };
        const bytes2 = [_]metal.BytesBinding{.{ .ptr = &p2, .len = @sizeOf(ConvPosParams), .index = 4 }};
        ctx.encodeDispatch(pass.encoder, gpu_model.pipe_conv_pos, &bufs2, &bytes2, .{ .width = (@as(usize, seq_len) + 31) / 32, .height = 16, .depth = batch }, .{ .width = 128, .height = 1, .depth = 1 });
        ctx.endCommandPass(pass);
    }
    const conv_pos_ms = ctx.last_cb_timings.gpu_exec_ms;

    const blk = gpu_model.blocks[0];
    // C. attn_norm (M=1, 1024->6144) x22
    {
        const pass = try ctx.beginCommandPass();
        for (gpu_model.blocks) |b| gpu_model.encodeGemm(pass.encoder, scratch.t_silu, b.attn_norm, scratch.ada, 1, false);
        ctx.endCommandPass(pass);
    }
    const attn_norm_22_ms = ctx.last_cb_timings.gpu_exec_ms;

    // D. QKV + to_out (4x 1024->1024) x22
    {
        const pass = try ctx.beginCommandPass();
        for (gpu_model.blocks) |b| {
            gpu_model.encodeGemm(pass.encoder, scratch.norm, b.to_q, scratch.q, m, false);
            gpu_model.encodeGemm(pass.encoder, scratch.norm, b.to_k, scratch.k, m, false);
            gpu_model.encodeGemm(pass.encoder, scratch.norm, b.to_v, scratch.v, m, false);
            gpu_model.encodeGemm(pass.encoder, scratch.attn_out, b.to_out, scratch.proj, m, false);
        }
        ctx.endCommandPass(pass);
    }
    const qkvo_22_ms = ctx.last_cb_timings.gpu_exec_ms;

    // E. FF0 + FF2 x22
    {
        const pass = try ctx.beginCommandPass();
        for (gpu_model.blocks) |b| {
            gpu_model.encodeGemm(pass.encoder, scratch.norm, b.ff0, scratch.ff, m, true);
            gpu_model.encodeGemm(pass.encoder, scratch.ff, b.ff2, scratch.proj, m, false);
        }
        ctx.endCommandPass(pass);
    }
    const ffn_22_ms = ctx.last_cb_timings.gpu_exec_ms;

    // F. SDPA x22
    {
        const pass = try ctx.beginCommandPass();
        const p = SdpaParams{ .seq_len = seq_len, .batch = batch, .scale = 0.125 };
        const bufs = [_]metal.BufferBinding{
            .{ .buf = scratch.q, .index = 0 },
            .{ .buf = scratch.k, .index = 1 },
            .{ .buf = scratch.v, .index = 2 },
            .{ .buf = scratch.attn_out, .index = 3 },
        };
        const bytes = [_]metal.BytesBinding{.{ .ptr = &p, .len = @sizeOf(SdpaParams), .index = 4 }};
        for (0..22) |_| {
            ctx.encodeDispatch(pass.encoder, gpu_model.pipe_sdpa, &bufs, &bytes, .{ .width = (@as(usize, seq_len) + 31) / 32, .height = 16, .depth = batch }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        ctx.endCommandPass(pass);
    }
    const sdpa_22_ms = ctx.last_cb_timings.gpu_exec_ms;

    // G. AdaNorm (44x) + RoPE (22x) + GatedRes (44x)
    {
        const pass = try ctx.beginCommandPass();
        const pa = AdaNormParams{ .rows = m, .dim = 1024, .scale_off = 1024, .shift_off = 0, .eps = 1e-6 };
        const ba = [_]metal.BufferBinding{ .{ .buf = scratch.x, .index = 0 }, .{ .buf = scratch.ada, .index = 1 }, .{ .buf = scratch.norm, .index = 2 } };
        const bta = [_]metal.BytesBinding{.{ .ptr = &pa, .len = @sizeOf(AdaNormParams), .index = 3 }};
        const pr = RopeParams{ .seq_len = seq_len, .batch = batch };
        const br = [_]metal.BufferBinding{ .{ .buf = scratch.q, .index = 0 }, .{ .buf = scratch.k, .index = 1 }, .{ .buf = scratch.rope_cos, .index = 2 }, .{ .buf = scratch.rope_sin, .index = 3 } };
        const btr = [_]metal.BytesBinding{.{ .ptr = &pr, .len = @sizeOf(RopeParams), .index = 4 }};
        const pg = GatedResParams{ .rows = m, .dim = 1024, .gate_off = 2048 };
        const bg = [_]metal.BufferBinding{ .{ .buf = scratch.x, .index = 0 }, .{ .buf = scratch.proj, .index = 1 }, .{ .buf = scratch.ada, .index = 2 } };
        const btg = [_]metal.BytesBinding{.{ .ptr = &pg, .len = @sizeOf(GatedResParams), .index = 3 }};
        for (0..22) |_| {
            ctx.encodeDispatch(pass.encoder, gpu_model.pipe_ada_norm, &ba, &bta, .{ .width = m, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            ctx.encodeDispatch(pass.encoder, gpu_model.pipe_rope, &br, &btr, .{ .width = 512 / 16, .height = (@as(usize, m) + 15) / 16, .depth = 1 }, .{ .width = 16, .height = 16, .depth = 1 });
            ctx.encodeDispatch(pass.encoder, gpu_model.pipe_gated_res, &bg, &btg, .{ .width = 1024 / 16, .height = (@as(usize, m) + 15) / 16, .depth = 1 }, .{ .width = 16, .height = 16, .depth = 1 });
            ctx.encodeDispatch(pass.encoder, gpu_model.pipe_ada_norm, &ba, &bta, .{ .width = m, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            ctx.encodeDispatch(pass.encoder, gpu_model.pipe_gated_res, &bg, &btg, .{ .width = 1024 / 16, .height = (@as(usize, m) + 15) / 16, .depth = 1 }, .{ .width = 16, .height = 16, .depth = 1 });
        }
        ctx.endCommandPass(pass);
    }
    const misc_22_ms = ctx.last_cb_timings.gpu_exec_ms;
    _ = blk;

    std.debug.print(
        \\
        \\[metal_f5_profile T=1064 B=2 (1 step)]
        \\  CPU text_embed (2x): {d:.1} ms (once)
        \\  Single-CB full step: gpu={d:.1} ms (wait={d:.1} ms) -> 24 steps = {d:.2} s
        \\  Split breakdown (1 step):
        \\    input_proj:     {d:7.1} ms
        \\    conv_pos (2x):  {d:7.1} ms
        \\    attn_norm x22:  {d:7.1} ms
        \\    QKV+Out   x22:  {d:7.1} ms  ({d:.2} TFLOPS)
        \\    FF0+FF2   x22:  {d:7.1} ms  ({d:.2} TFLOPS)
        \\    SDPA      x22:  {d:7.1} ms  ({d:.2} TFLOPS)
        \\    Norm/RoPE/Res:  {d:7.1} ms
        \\    Sum split:      {d:7.1} ms
        \\
    , .{
        te_ms,
        full_step_gpu_ms,
        full_step_wait_ms,
        full_step_gpu_ms * 24.0 / 1000.0,
        input_proj_ms,
        conv_pos_ms,
        attn_norm_22_ms,
        qkvo_22_ms,
        (22.0 * 4.0 * 2.0 * 2128.0 * 1024.0 * 1024.0) / (qkvo_22_ms * 1e9),
        ffn_22_ms,
        (22.0 * 2.0 * 2.0 * 2128.0 * 1024.0 * 2048.0) / (ffn_22_ms * 1e9),
        sdpa_22_ms,
        (22.0 * 2.0 * 2.0 * 16.0 * 1064.0 * 1064.0 * 64.0 * 2.0) / (sdpa_22_ms * 1e9),
        misc_22_ms,
        input_proj_ms + conv_pos_ms + attn_norm_22_ms + qkvo_22_ms + ffn_22_ms + sdpa_22_ms + misc_22_ms,
    });
}
