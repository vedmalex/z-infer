//! Pure-Zig Apple Metal GPU Backend for GGUF Quantized/F16 MatMul (0 C/C++, 0 Objective-C).
//!
//! Uses `std.DynLib` to bind `libobjc.A.dylib`, `Foundation.framework`, and `Metal.framework`
//! directly on macOS arm64/x86_64 without `linkLibC`.
//! Provides zero-copy unified-memory compute dispatch for `Q8_0`, `Q5_0`, `Q4_0`, and `F16` weights.
//! On non-macOS targets, compiles cleanly and `global()` returns `null`.

const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("gguf.zig");
const kernels = @import("kernels.zig");

const MTLResourceStorageModeShared: usize = 0;
const PAGE_SIZE: usize = 16384;

const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

const RmsNormParams = extern struct {
    t_len: u32,
    d_model: u32,
    eps: f32,
    _pad: u32 = 0,
};

const ElemScaleParams = extern struct {
    n: u32,
    scale: f32,
};

const QkNormRopeParams = extern struct {
    t_len: u32,
    n_heads: u32,
    head_dim: u32,
    eps: f32,
    has_q_norm: u32,
    has_k_norm: u32,
};

const BidirAttnParams = extern struct {
    t_len: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
};

const GluParams = extern struct {
    t_len: u32,
    d_model: u32,
};

const Conv2dParams = extern struct {
    in_c: u32,
    out_c: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    has_bias: u32,
    flatten_out: u32,
};

const DwConvBnSiluParams = extern struct {
    t_len: u32,
    d_model: u32,
    conv_kernel: u32,
    has_bias: u32,
};

const QkNormRopeKvParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos: u32,
    max_seq_len: u32,
    layer_idx: u32,
    eps: f32,
    has_q_norm: u32,
    has_k_norm: u32,
    apply_rope: u32,
    write_kv: u32,
    _pad: u32 = 0,
};

const GqaDecodeAttnParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_len: u32,
    kv_stride: u32,
    layer_idx: u32,
    scale: f32,
    _pad: u32 = 0,
};

const ArgmaxParams = extern struct {
    n: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const RaggedRopeParams = extern struct {
    t_total: u32,
    n_heads: u32,
    head_dim: u32,
    max_pos: u32,
};

const RaggedAttnParams = extern struct {
    t_total: u32,
    n_seqs: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const MAX_GPU_DEC_LAYERS: usize = 64;

pub const CausalLmGpuConfig = struct {
    n_layers: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_seq_len: usize,
    rms_norm_eps: f32,
    use_qk_norm: bool,
};

pub const CausalLmLayerDesc = struct {
    input_norm: []const f32,
    q_proj: WeightDesc,
    k_proj: WeightDesc,
    v_proj: WeightDesc,
    o_proj: WeightDesc,
    q_norm: ?[]const f32,
    k_norm: ?[]const f32,
    post_attn_norm: []const f32,
    gate_proj: WeightDesc,
    up_proj: WeightDesc,
    down_proj: WeightDesc,
};

pub const CohereDecGpuConfig = struct {
    n_layers: usize,
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    n_kv_heads: usize,
    n_cross_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_seq_len: usize,
    rms_norm_eps: f32,
};

pub const CohereDecLayerDesc = struct {
    attn_norm: []const f32,
    attn_q: WeightDesc,
    attn_k: WeightDesc,
    attn_v: WeightDesc,
    attn_out: WeightDesc,
    self_q_norm: ?[]const f32,
    self_k_norm: ?[]const f32,

    cross_norm: []const f32,
    cross_q: WeightDesc,
    cross_out: WeightDesc,
    cross_q_norm: ?[]const f32,

    ffn_norm: []const f32,
    ffn_gate: WeightDesc,
    ffn_up: WeightDesc,
    ffn_down: WeightDesc,
};

pub const WeightKind = enum {
    q8_0,
    q5_0,
    q4_0,
    f16,
};

pub const WeightDesc = struct {
    kind: WeightKind,
    ptr: *const anyopaque,
    out_dim: usize,
    in_dim: usize,

    pub fn byteSize(self: WeightDesc) usize {
        return switch (self.kind) {
            .q8_0 => self.out_dim * (self.in_dim / 32) * @sizeOf(gguf.BlockQ8_0),
            .q5_0 => self.out_dim * (self.in_dim / 32) * @sizeOf(gguf.BlockQ5_0),
            .q4_0 => self.out_dim * (self.in_dim / 32) * @sizeOf(gguf.BlockQ4_0),
            .f16 => self.out_dim * self.in_dim * @sizeOf(f16),
        };
    }
};

pub const WeightBufferHandle = struct {
    buf: *anyopaque,
    offset: usize,
    owned_temp: bool,
};

pub const CohereEncConfig = struct {
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
    rms_eps: f32,
    ffn_scale: f32,
};

pub const CohereLayerDesc = struct {
    ff1_norm: []const f32,
    ff1_gate: WeightDesc,
    ff1_gate_b: ?[]const f32,
    ff1_up: WeightDesc,
    ff1_up_b: ?[]const f32,
    ff1_down: WeightDesc,
    ff1_down_b: ?[]const f32,

    attn_norm: []const f32,
    attn_q: WeightDesc,
    attn_k: WeightDesc,
    attn_v: WeightDesc,
    attn_out: WeightDesc,
    attn_out_b: ?[]const f32,
    attn_q_norm: ?[]const f32,
    attn_k_norm: ?[]const f32,

    conv_norm: []const f32,
    conv_pw1: WeightDesc,
    conv_pw1_b: ?[]const f32,
    conv_dw_w: []const f32,
    conv_dw_b: ?[]const f32,
    conv_bn_scale: []const f32,
    conv_bn_shift: []const f32,
    conv_pw2: WeightDesc,
    conv_pw2_b: ?[]const f32,

    ff2_norm: []const f32,
    ff2_gate: WeightDesc,
    ff2_gate_b: ?[]const f32,
    ff2_up: WeightDesc,
    ff2_up_b: ?[]const f32,
    ff2_down: WeightDesc,
    ff2_down_b: ?[]const f32,
};

pub const Qwen3EncConfig = struct {
    d_model: usize,
    ffn_dim: usize,
    out_dim: usize,
    n_heads: usize,
    head_dim: usize,
    ln_eps: f32 = 1e-5,
};

pub const Qwen3LayerDesc = struct {
    attn_ln_w: []const f32,
    attn_ln_b: []const f32,
    attn_q: WeightDesc,
    attn_q_b: ?[]const f32,
    attn_k: WeightDesc,
    attn_k_b: ?[]const f32,
    attn_v: WeightDesc,
    attn_v_b: ?[]const f32,
    attn_out: WeightDesc,
    attn_out_b: ?[]const f32,
    ffn_ln_w: []const f32,
    ffn_ln_b: []const f32,
    fc1: WeightDesc,
    fc1_b: ?[]const f32,
    fc2: WeightDesc,
    fc2_b: ?[]const f32,
};

pub const NemotronEncConfig = struct {
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    head_dim: usize,
    ln_eps: f32 = 1e-5,
};

pub const NemotronLayerDesc = struct {
    norm1_w: []const f32,
    norm1_b: []const f32,
    attn_q: WeightDesc,
    attn_k: WeightDesc,
    attn_v: WeightDesc,
    out_proj: WeightDesc,
    out_proj_b: ?[]const f32,
    norm2_w: []const f32,
    norm2_b: []const f32,
    ffn_0: WeightDesc,
    ffn_0_b: ?[]const f32,
    ffn_3: WeightDesc,
    ffn_3_b: ?[]const f32,
};

pub const WhisperEncConfig = struct {
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    head_dim: usize,
    ln_eps: f32 = 1e-5,
};

pub const WhisperEncLayerDesc = struct {
    attn_ln_w: []const f32,
    attn_ln_b: []const f32,
    attn_q: WeightDesc,
    attn_q_b: ?[]const f32,
    attn_k: WeightDesc,
    attn_v: WeightDesc,
    attn_v_b: ?[]const f32,
    attn_out: WeightDesc,
    attn_out_b: ?[]const f32,
    mlp_ln_w: []const f32,
    mlp_ln_b: []const f32,
    mlp_0: WeightDesc,
    mlp_0_b: ?[]const f32,
    mlp_2: WeightDesc,
    mlp_2_b: ?[]const f32,
};

pub const WhisperDecGpuConfig = struct {
    n_layers: usize,
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_seq_len: usize,
    ln_eps: f32 = 1e-5,
};

pub const WhisperDecLayerDesc = struct {
    attn_ln_w: []const f32,
    attn_ln_b: []const f32,
    attn_q: WeightDesc,
    attn_q_b: ?[]const f32,
    attn_k: WeightDesc,
    attn_v: WeightDesc,
    attn_v_b: ?[]const f32,
    attn_out: WeightDesc,
    attn_out_b: ?[]const f32,

    cross_attn_ln_w: []const f32,
    cross_attn_ln_b: []const f32,
    cross_attn_q: WeightDesc,
    cross_attn_q_b: ?[]const f32,
    cross_attn_out: WeightDesc,
    cross_attn_out_b: ?[]const f32,

    mlp_ln_w: []const f32,
    mlp_ln_b: []const f32,
    mlp_0: WeightDesc,
    mlp_0_b: ?[]const f32,
    mlp_2: WeightDesc,
    mlp_2_b: ?[]const f32,
};

pub const PaniniEncGpuConfig = struct {
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    head_dim: usize,
    max_pos: usize,
    rms_eps: f32,
};

pub const PaniniLayerDesc = struct {
    attn_norm: []const f32,
    attn_q: WeightDesc,
    attn_k: WeightDesc,
    attn_v: WeightDesc,
    attn_o: WeightDesc,
    ffn_norm: []const f32,
    ffn_gate: WeightDesc,
    ffn_up: WeightDesc,
    ffn_down: WeightDesc,
};

const GgufMatMulParams = extern struct {
    out_dim: u32,
    in_dim: u32,
    n_tokens: u32,
    has_bias: u32,
};

const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\
    \\struct GgufMatMulParams {
    \\    uint out_dim;
    \\    uint in_dim;
    \\    uint n_tokens;
    \\    uint has_bias;
    \\};
    \\
    \\inline float load_f16_unaligned(device const uchar* p) {
    \\    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    \\    return float(as_type<half>(bits));
    \\}
    \\
    \\// =========================================================================
    \\// Hardware simdgroup_matrix (8x8) Tiled GEMM: BM=64, BN=64, BK=32 (8 SGs)
    \\// Computes Y[M, N] = X[M, K] * W[N, K]^T + bias[N]
    \\// 256 threads/TG (8 simdgroups, 4x2 layout, 16x32 output tile per SG).
    \\// Uses half8x8 inputs -> float8x8 accumulators:
    \\//   - 10 KB total threadgroup SRAM -> 3 TGs/core (768 threads/core) on M1!
    \\//   - Only 8 float8x8 accumulators (16 regs) -> 0 register spilling!
    \\//   - 4 threads/row, 1-pass coalesced packed_char4 / float4 loads!
    \\//   - 2-half aliased epilogue (no extra SRAM beyond 10 KB)!
    \\// =========================================================================
    \\constant constexpr uint BM = 64u;
    \\constant constexpr uint BN = 64u;
    \\constant constexpr uint BK = 32u;
    \\constant constexpr uint S_STRIDE = 40u; // 32 + 8 halfs (80B) -> 0 bank conflicts & 8B aligned
    \\constant constexpr uint SMEM_FLOATS = (BM * S_STRIDE + BN * S_STRIDE) / 2u; // 2560 floats = 10240 B
    \\
    \\inline half load_f16_half(device const uchar* p) {
    \\    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    \\    return as_type<half>(bits);
    \\}
    \\
    \\inline void store_sg_epilogue_64x64(
    \\    thread simdgroup_float8x8 acc[2][4],
    \\    threadgroup float* sc,
    \\    device float* y,
    \\    device const float* bias,
    \\    uint m0,
    \\    uint n0,
    \\    uint sg,
    \\    uint tid,
    \\    uint M,
    \\    uint N,
    \\    uint has_bias
    \\) {
    \\    uint sg_n = (sg & 1u) * 32u;
    \\    uint sg_half = sg >> 2u;            // 0 for rows 0..31, 1 for rows 32..63
    \\    uint sg_m_in_half = ((sg >> 1u) & 1u) * 16u;
    \\    ulong out_dim = ulong(N);
    \\
    \\    // Half 0: rows 0..31 (SGs 0..3 -> sc[32 * 64] = 8192B <= 10240B)
    \\    if (sg_half == 0u) {
    \\        #pragma unroll
    \\        for (uint mi = 0u; mi < 2u; ++mi) {
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ++ni) {
    \\                simdgroup_store(acc[mi][ni], sc + (sg_m_in_half + mi * 8u) * BN + (sg_n + ni * 8u), BN, ulong2(0u, 0u), false);
    \\            }
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma unroll
    \\    for (uint idx = tid; idx < 32u * BN; idx += 256u) {
    \\        uint r = idx >> 6u;
    \\        uint c = idx & 63u;
    \\        uint gm = m0 + r;
    \\        uint gn = n0 + c;
    \\        if (gm < M && gn < N) {
    \\            float bval = (has_bias != 0u) ? bias[gn] : 0.0f;
    \\            y[ulong(gm) * out_dim + ulong(gn)] = sc[idx] + bval;
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    // Half 1: rows 32..63 (SGs 4..7)
    \\    if (sg_half == 1u) {
    \\        #pragma unroll
    \\        for (uint mi = 0u; mi < 2u; ++mi) {
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ++ni) {
    \\                simdgroup_store(acc[mi][ni], sc + (sg_m_in_half + mi * 8u) * BN + (sg_n + ni * 8u), BN, ulong2(0u, 0u), false);
    \\            }
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma unroll
    \\    for (uint idx = tid; idx < 32u * BN; idx += 256u) {
    \\        uint r = idx >> 6u;
    \\        uint c = idx & 63u;
    \\        uint gm = m0 + 32u + r;
    \\        uint gn = n0 + c;
    \\        if (gm < M && gn < N) {
    \\            float bval = (has_bias != 0u) ? bias[gn] : 0.0f;
    \\            y[ulong(gm) * out_dim + ulong(gn)] = sc[idx] + bval;
    \\        }
    \\    }
    \\}
    \\
    \\kernel void gguf_q8_0_gemm_sg(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint n0 = tgid.x * BN;
    \\    uint m0 = tgid.y * BM;
    \\    uint M = params.n_tokens;
    \\    uint N = params.out_dim;
    \\    uint K = params.in_dim;
    \\    if (n0 >= N || m0 >= M) return;
    \\
    \\    threadgroup float smem[SMEM_FLOATS];
    \\    threadgroup half* sa = (threadgroup half*)smem;
    \\    threadgroup half* sb = sa + BM * S_STRIDE;
    \\
    \\    uint sg = tid >> 5u;
    \\    uint sg_m = (sg >> 1u) * 16u;
    \\    uint sg_n = (sg & 1u) * 32u;
    \\
    \\    simdgroup_float8x8 acc[2][4];
    \\    #pragma unroll
    \\    for (uint mi = 0u; mi < 2u; ++mi) {
    \\        #pragma unroll
    \\        for (uint ni = 0u; ni < 4u; ++ni) {
    \\            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        }
    \\    }
    \\
    \\    uint n_blocks = K >> 5u;
    \\    ulong row_bytes = ulong(n_blocks) * 34ul;
    \\    ulong in_dim = ulong(K);
    \\
    \\    uint r64 = tid >> 2u;       // 0..63 (4 threads per row, 1 pass!)
    \\    uint sub = tid & 3u;        // 0..3 (8 elements per thread)
    \\    uint col_off = sub * 8u;
    \\
    \\    uint gm_load = m0 + r64;
    \\    bool m_valid = (gm_load < M);
    \\    device const float* x_row = x + ulong(gm_load) * in_dim + ulong(col_off);
    \\    threadgroup half4* sa_dst4 = (threadgroup half4*)(sa + r64 * S_STRIDE + col_off);
    \\
    \\    uint gn_load = n0 + r64;
    \\    bool n_valid = (gn_load < N);
    \\    device const uchar* w_row = weights + ulong(gn_load) * row_bytes;
    \\    threadgroup half4* sb_dst4 = (threadgroup half4*)(sb + r64 * S_STRIDE + col_off);
    \\
    \\    for (uint blk = 0u; blk < n_blocks; ++blk) {
    \\        // 1. Coalesced 1-pass load X tile [64, 32] -> half
    \\        if (m_valid) {
    \\            device const float4* src4 = (device const float4*)(x_row + ulong(blk) * 32ul);
    \\            sa_dst4[0] = half4(src4[0]);
    \\            sa_dst4[1] = half4(src4[1]);
    \\        } else {
    \\            sa_dst4[0] = half4(0.0h);
    \\            sa_dst4[1] = half4(0.0h);
    \\        }
    \\
    \\        // 2. Coalesced 1-pass load + dequant Q8_0 W tile [64, 32] -> half (packed_char4!)
    \\        if (n_valid) {
    \\            device const uchar* bp = w_row + ulong(blk) * 34ul;
    \\            half d = load_f16_half(bp);
    \\            packed_char4 q0 = *(device const packed_char4*)(bp + 2u + col_off);
    \\            packed_char4 q1 = *(device const packed_char4*)(bp + 6u + col_off);
    \\            sb_dst4[0] = half4(q0) * d;
    \\            sb_dst4[1] = half4(q1) * d;
    \\        } else {
    \\            sb_dst4[0] = half4(0.0h);
    \\            sb_dst4[1] = half4(0.0h);
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // 3. Hardware 8x8 simdgroup_matrix MMA (half8x8 x half8x8 -> float8x8)
    \\        #pragma unroll
    \\        for (uint ki = 0u; ki < BK; ki += 8u) {
    \\            simdgroup_half8x8 ma0, ma1;
    \\            simdgroup_load(ma0, sa + (sg_m + 0u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\            simdgroup_load(ma1, sa + (sg_m + 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ++ni) {
    \\                simdgroup_half8x8 mb;
    \\                simdgroup_load(mb, sb + (sg_n + ni * 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), true);
    \\                simdgroup_multiply_accumulate(acc[0][ni], ma0, mb, acc[0][ni]);
    \\                simdgroup_multiply_accumulate(acc[1][ni], ma1, mb, acc[1][ni]);
    \\            }
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    store_sg_epilogue_64x64(acc, smem, y, bias, m0, n0, sg, tid, M, N, params.has_bias);
    \\}
    \\
    \\kernel void gguf_q5_0_gemm_sg(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint n0 = tgid.x * BN;
    \\    uint m0 = tgid.y * BM;
    \\    uint M = params.n_tokens;
    \\    uint N = params.out_dim;
    \\    uint K = params.in_dim;
    \\    if (n0 >= N || m0 >= M) return;
    \\
    \\    threadgroup float smem[SMEM_FLOATS];
    \\    threadgroup half* sa = (threadgroup half*)smem;
    \\    threadgroup half* sb = sa + BM * S_STRIDE;
    \\
    \\    uint sg = tid >> 5u;
    \\    uint sg_m = (sg >> 1u) * 16u;
    \\    uint sg_n = (sg & 1u) * 32u;
    \\
    \\    simdgroup_float8x8 acc[2][4];
    \\    #pragma unroll
    \\    for (uint mi = 0u; mi < 2u; ++mi) {
    \\        #pragma unroll
    \\        for (uint ni = 0u; ni < 4u; ++ni) {
    \\            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        }
    \\    }
    \\
    \\    uint n_blocks = K >> 5u;
    \\    ulong row_bytes = ulong(n_blocks) * 22ul;
    \\    ulong in_dim = ulong(K);
    \\
    \\    uint r64 = tid >> 2u;
    \\    uint sub = tid & 3u;
    \\    uint col_off = sub * 8u;
    \\    uint j0 = sub * 4u;
    \\
    \\    uint gm_load = m0 + r64;
    \\    bool m_valid = (gm_load < M);
    \\    device const float* x_row = x + ulong(gm_load) * in_dim + ulong(col_off);
    \\    threadgroup half4* sa_dst4 = (threadgroup half4*)(sa + r64 * S_STRIDE + col_off);
    \\
    \\    uint gn_load = n0 + r64;
    \\    bool n_valid = (gn_load < N);
    \\    device const uchar* w_row = weights + ulong(gn_load) * row_bytes;
    \\    threadgroup half* sb_row = sb + r64 * S_STRIDE;
    \\
    \\    for (uint blk = 0u; blk < n_blocks; ++blk) {
    \\        if (m_valid) {
    \\            device const float4* src4 = (device const float4*)(x_row + ulong(blk) * 32ul);
    \\            sa_dst4[0] = half4(src4[0]);
    \\            sa_dst4[1] = half4(src4[1]);
    \\        } else {
    \\            sa_dst4[0] = half4(0.0h);
    \\            sa_dst4[1] = half4(0.0h);
    \\        }
    \\
    \\        if (n_valid) {
    \\            device const uchar* bp = w_row + ulong(blk) * 22ul;
    \\            half d = load_f16_half(bp);
    \\            uint qh = uint(bp[2]) | (uint(bp[3]) << 8u) | (uint(bp[4]) << 16u) | (uint(bp[5]) << 24u);
    \\            device const uchar* qs = bp + 6u;
    \\            #pragma unroll
    \\            for (uint dj = 0u; dj < 4u; ++dj) {
    \\                uint j = j0 + dj;
    \\                uchar packed = qs[j];
    \\                uint xh0 = ((qh >> j) & 1u) << 4u;
    \\                uint xh1 = ((qh >> (j + 16u)) & 1u) << 4u;
    \\                sb_row[j]       = half(int((uint(packed) & 0x0Fu) | xh0) - 16) * d;
    \\                sb_row[j + 16u] = half(int((uint(packed) >> 4u) | xh1) - 16) * d;
    \\            }
    \\        } else {
    \\            #pragma unroll
    \\            for (uint dj = 0u; dj < 4u; ++dj) {
    \\                uint j = j0 + dj;
    \\                sb_row[j] = 0.0h;
    \\                sb_row[j + 16u] = 0.0h;
    \\            }
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma unroll
    \\        for (uint ki = 0u; ki < BK; ki += 8u) {
    \\            simdgroup_half8x8 ma0, ma1;
    \\            simdgroup_load(ma0, sa + (sg_m + 0u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\            simdgroup_load(ma1, sa + (sg_m + 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ++ni) {
    \\                simdgroup_half8x8 mb;
    \\                simdgroup_load(mb, sb + (sg_n + ni * 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), true);
    \\                simdgroup_multiply_accumulate(acc[0][ni], ma0, mb, acc[0][ni]);
    \\                simdgroup_multiply_accumulate(acc[1][ni], ma1, mb, acc[1][ni]);
    \\            }
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    store_sg_epilogue_64x64(acc, smem, y, bias, m0, n0, sg, tid, M, N, params.has_bias);
    \\}
    \\
    \\kernel void gguf_q4_0_gemm_sg(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint n0 = tgid.x * BN;
    \\    uint m0 = tgid.y * BM;
    \\    uint M = params.n_tokens;
    \\    uint N = params.out_dim;
    \\    uint K = params.in_dim;
    \\    if (n0 >= N || m0 >= M) return;
    \\
    \\    threadgroup float smem[SMEM_FLOATS];
    \\    threadgroup half* sa = (threadgroup half*)smem;
    \\    threadgroup half* sb = sa + BM * S_STRIDE;
    \\
    \\    uint sg = tid >> 5u;
    \\    uint sg_m = (sg >> 1u) * 16u;
    \\    uint sg_n = (sg & 1u) * 32u;
    \\
    \\    simdgroup_float8x8 acc[2][4];
    \\    #pragma unroll
    \\    for (uint mi = 0u; mi < 2u; ++mi) {
    \\        #pragma unroll
    \\        for (uint ni = 0u; ni < 4u; ++ni) {
    \\            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        }
    \\    }
    \\
    \\    uint n_blocks = K >> 5u;
    \\    ulong row_bytes = ulong(n_blocks) * 18ul;
    \\    ulong in_dim = ulong(K);
    \\
    \\    uint r64 = tid >> 2u;
    \\    uint sub = tid & 3u;
    \\    uint col_off = sub * 8u;
    \\    uint j0 = sub * 4u;
    \\
    \\    uint gm_load = m0 + r64;
    \\    bool m_valid = (gm_load < M);
    \\    device const float* x_row = x + ulong(gm_load) * in_dim + ulong(col_off);
    \\    threadgroup half4* sa_dst4 = (threadgroup half4*)(sa + r64 * S_STRIDE + col_off);
    \\
    \\    uint gn_load = n0 + r64;
    \\    bool n_valid = (gn_load < N);
    \\    device const uchar* w_row = weights + ulong(gn_load) * row_bytes;
    \\    threadgroup half* sb_row = sb + r64 * S_STRIDE;
    \\
    \\    for (uint blk = 0u; blk < n_blocks; ++blk) {
    \\        if (m_valid) {
    \\            device const float4* src4 = (device const float4*)(x_row + ulong(blk) * 32ul);
    \\            sa_dst4[0] = half4(src4[0]);
    \\            sa_dst4[1] = half4(src4[1]);
    \\        } else {
    \\            sa_dst4[0] = half4(0.0h);
    \\            sa_dst4[1] = half4(0.0h);
    \\        }
    \\
    \\        if (n_valid) {
    \\            device const uchar* bp = w_row + ulong(blk) * 18ul;
    \\            half d = load_f16_half(bp);
    \\            device const uchar* qs = bp + 2u;
    \\            #pragma unroll
    \\            for (uint dj = 0u; dj < 4u; ++dj) {
    \\                uint j = j0 + dj;
    \\                uchar packed = qs[j];
    \\                sb_row[j]       = half(int(uint(packed) & 0x0Fu) - 8) * d;
    \\                sb_row[j + 16u] = half(int(uint(packed) >> 4u) - 8) * d;
    \\            }
    \\        } else {
    \\            #pragma unroll
    \\            for (uint dj = 0u; dj < 4u; ++dj) {
    \\                uint j = j0 + dj;
    \\                sb_row[j] = 0.0h;
    \\                sb_row[j + 16u] = 0.0h;
    \\            }
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma unroll
    \\        for (uint ki = 0u; ki < BK; ki += 8u) {
    \\            simdgroup_half8x8 ma0, ma1;
    \\            simdgroup_load(ma0, sa + (sg_m + 0u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\            simdgroup_load(ma1, sa + (sg_m + 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ++ni) {
    \\                simdgroup_half8x8 mb;
    \\                simdgroup_load(mb, sb + (sg_n + ni * 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), true);
    \\                simdgroup_multiply_accumulate(acc[0][ni], ma0, mb, acc[0][ni]);
    \\                simdgroup_multiply_accumulate(acc[1][ni], ma1, mb, acc[1][ni]);
    \\            }
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    store_sg_epilogue_64x64(acc, smem, y, bias, m0, n0, sg, tid, M, N, params.has_bias);
    \\}
    \\
    \\kernel void gguf_f16_gemm_sg(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint n0 = tgid.x * BN;
    \\    uint m0 = tgid.y * BM;
    \\    uint M = params.n_tokens;
    \\    uint N = params.out_dim;
    \\    uint K = params.in_dim;
    \\    if (n0 >= N || m0 >= M) return;
    \\
    \\    threadgroup float smem[SMEM_FLOATS];
    \\    threadgroup half* sa = (threadgroup half*)smem;
    \\    threadgroup half* sb = sa + BM * S_STRIDE;
    \\
    \\    uint sg = tid >> 5u;
    \\    uint sg_m = (sg >> 1u) * 16u;
    \\    uint sg_n = (sg & 1u) * 32u;
    \\
    \\    simdgroup_float8x8 acc[2][4];
    \\    #pragma unroll
    \\    for (uint mi = 0u; mi < 2u; ++mi) {
    \\        #pragma unroll
    \\        for (uint ni = 0u; ni < 4u; ++ni) {
    \\            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        }
    \\    }
    \\
    \\    ulong in_dim = ulong(K);
    \\    ulong row_bytes = in_dim * 2ul;
    \\    uint r64 = tid >> 2u;
    \\    uint sub = tid & 3u;
    \\    uint col_off = sub * 8u;
    \\
    \\    uint gm_load = m0 + r64;
    \\    bool m_valid = (gm_load < M);
    \\    device const float* x_row = x + ulong(gm_load) * in_dim;
    \\    threadgroup half* sa_dst = sa + r64 * S_STRIDE + col_off;
    \\
    \\    uint gn_load = n0 + r64;
    \\    bool n_valid = (gn_load < N);
    \\    device const uchar* w_row = weights + ulong(gn_load) * row_bytes;
    \\    threadgroup half* sb_dst = sb + r64 * S_STRIDE + col_off;
    \\
    \\    for (uint k0 = 0u; k0 < K; k0 += BK) {
    \\        uint k_start = k0 + col_off;
    \\        if (m_valid && k_start + 8u <= K) {
    \\            device const float* xs = x_row + ulong(k_start);
    \\            #pragma unroll
    \\            for (uint i = 0u; i < 8u; ++i) sa_dst[i] = half(xs[i]);
    \\        } else if (m_valid) {
    \\            #pragma unroll
    \\            for (uint i = 0u; i < 8u; ++i) {
    \\                uint kc = k_start + i;
    \\                sa_dst[i] = (kc < K) ? half(x_row[ulong(kc)]) : 0.0h;
    \\            }
    \\        } else {
    \\            #pragma unroll
    \\            for (uint i = 0u; i < 8u; ++i) sa_dst[i] = 0.0h;
    \\        }
    \\
    \\        if (n_valid && k_start + 8u <= K) {
    \\            device const uchar* ws = w_row + ulong(k_start) * 2ul;
    \\            #pragma unroll
    \\            for (uint i = 0u; i < 8u; ++i) sb_dst[i] = load_f16_half(ws + ulong(i) * 2ul);
    \\        } else if (n_valid) {
    \\            #pragma unroll
    \\            for (uint i = 0u; i < 8u; ++i) {
    \\                uint kc = k_start + i;
    \\                sb_dst[i] = (kc < K) ? load_f16_half(w_row + ulong(kc) * 2ul) : 0.0h;
    \\            }
    \\        } else {
    \\            #pragma unroll
    \\            for (uint i = 0u; i < 8u; ++i) sb_dst[i] = 0.0h;
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        #pragma unroll
    \\        for (uint ki = 0u; ki < BK; ki += 8u) {
    \\            simdgroup_half8x8 ma0, ma1;
    \\            simdgroup_load(ma0, sa + (sg_m + 0u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\            simdgroup_load(ma1, sa + (sg_m + 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ++ni) {
    \\                simdgroup_half8x8 mb;
    \\                simdgroup_load(mb, sb + (sg_n + ni * 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), true);
    \\                simdgroup_multiply_accumulate(acc[0][ni], ma0, mb, acc[0][ni]);
    \\                simdgroup_multiply_accumulate(acc[1][ni], ma1, mb, acc[1][ni]);
    \\            }
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    store_sg_epilogue_64x64(acc, smem, y, bias, m0, n0, sg, tid, M, N, params.has_bias);
    \\}
    \\
    \\// =========================================================================
    \\// Small-M (n_tokens < 8) Fast Multi-Row SIMD MatVec / Narrow MatMul
    \\// 8 simdgroups (256 threads) = 8 output rows per threadgroup.
    \\// 4 lanes per 32-element block (8 elems/lane, 8 blocks/iter) -> 0 idle lanes!
    \\// =========================================================================
    \\kernel void gguf_q8_0_matvec(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint sg = tid >> 5u;
    \\    uint lane = tid & 31u;
    \\    uint r = tgid.x * 8u + sg;
    \\    uint t = tgid.y;
    \\    if (r >= params.out_dim || t >= params.n_tokens) return;
    \\
    \\    ulong in_dim = ulong(params.in_dim);
    \\    ulong out_dim = ulong(params.out_dim);
    \\    uint n_blocks = params.in_dim >> 5u;
    \\    ulong row_bytes = ulong(n_blocks) * 34ul;
    \\    device const uchar* row_w = weights + ulong(r) * row_bytes;
    \\    device const float* x_row = x + ulong(t) * in_dim;
    \\
    \\    uint sub = lane & 3u;        // 0..3 -> 8 elements per lane
    \\    uint b0  = lane >> 2u;       // 0..7 -> 8 blocks per iteration
    \\    uint elem_off = sub * 8u;
    \\
    \\    float acc = 0.0f;
    \\    for (uint b = b0; b < n_blocks; b += 8u) {
    \\        device const uchar* bp = row_w + ulong(b) * 34ul;
    \\        float d = load_f16_unaligned(bp);
    \\        packed_char4 q0 = *(device const packed_char4*)(bp + 2u + elem_off);
    \\        packed_char4 q1 = *(device const packed_char4*)(bp + 6u + elem_off);
    \\        device const float4* xp = (device const float4*)(x_row + ulong(b) * 32ul + ulong(elem_off));
    \\        float s = dot(float4(q0), xp[0]) + dot(float4(q1), xp[1]);
    \\        acc = fma(d, s, acc);
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        float bval = (params.has_bias != 0u) ? bias[r] : 0.0f;
    \\        y[ulong(t) * out_dim + ulong(r)] = total + bval;
    \\    }
    \\}
    \\
    \\kernel void gguf_q5_0_matvec(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint sg = tid >> 5u;
    \\    uint lane = tid & 31u;
    \\    uint r = tgid.x * 8u + sg;
    \\    uint t = tgid.y;
    \\    if (r >= params.out_dim || t >= params.n_tokens) return;
    \\
    \\    ulong in_dim = ulong(params.in_dim);
    \\    ulong out_dim = ulong(params.out_dim);
    \\    uint n_blocks = params.in_dim >> 5u;
    \\    ulong row_bytes = ulong(n_blocks) * 22ul;
    \\    device const uchar* row_w = weights + ulong(r) * row_bytes;
    \\    device const float* x_row = x + ulong(t) * in_dim;
    \\
    \\    uint sub = lane & 3u;
    \\    uint b0  = lane >> 2u;
    \\    uint j0  = sub * 4u;
    \\
    \\    float acc = 0.0f;
    \\    for (uint b = b0; b < n_blocks; b += 8u) {
    \\        device const uchar* bp = row_w + ulong(b) * 22ul;
    \\        float d = load_f16_unaligned(bp);
    \\        uint qh = uint(bp[2]) | (uint(bp[3]) << 8u) | (uint(bp[4]) << 16u) | (uint(bp[5]) << 24u);
    \\        device const uchar* qs = bp + 6u;
    \\        ulong xb = ulong(b) * 32ul;
    \\        float bsum = 0.0f;
    \\        #pragma unroll
    \\        for (uint dj = 0u; dj < 4u; ++dj) {
    \\            uint j = j0 + dj;
    \\            uchar packed = qs[j];
    \\            uint xh0 = ((qh >> j) & 1u) << 4u;
    \\            uint xh1 = ((qh >> (j + 16u)) & 1u) << 4u;
    \\            float fq0 = float(int((uint(packed) & 0x0Fu) | xh0) - 16);
    \\            float fq1 = float(int((uint(packed) >> 4u) | xh1) - 16);
    \\            bsum = fma(fq0, x_row[xb + ulong(j)], bsum);
    \\            bsum = fma(fq1, x_row[xb + ulong(j + 16u)], bsum);
    \\        }
    \\        acc = fma(d, bsum, acc);
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        float bval = (params.has_bias != 0u) ? bias[r] : 0.0f;
    \\        y[ulong(t) * out_dim + ulong(r)] = total + bval;
    \\    }
    \\}
    \\
    \\kernel void gguf_q4_0_matvec(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint sg = tid >> 5u;
    \\    uint lane = tid & 31u;
    \\    uint r = tgid.x * 8u + sg;
    \\    uint t = tgid.y;
    \\    if (r >= params.out_dim || t >= params.n_tokens) return;
    \\
    \\    ulong in_dim = ulong(params.in_dim);
    \\    ulong out_dim = ulong(params.out_dim);
    \\    uint n_blocks = params.in_dim >> 5u;
    \\    ulong row_bytes = ulong(n_blocks) * 18ul;
    \\    device const uchar* row_w = weights + ulong(r) * row_bytes;
    \\    device const float* x_row = x + ulong(t) * in_dim;
    \\
    \\    uint sub = lane & 3u;
    \\    uint b0  = lane >> 2u;
    \\    uint j0  = sub * 4u;
    \\
    \\    float acc = 0.0f;
    \\    for (uint b = b0; b < n_blocks; b += 8u) {
    \\        device const uchar* bp = row_w + ulong(b) * 18ul;
    \\        float d = load_f16_unaligned(bp);
    \\        device const uchar* qs = bp + 2u + j0;
    \\        uchar q0 = qs[0];
    \\        uchar q1 = qs[1];
    \\        uchar q2 = qs[2];
    \\        uchar q3 = qs[3];
    \\        float4 w_lo = float4(
    \\            float(int(uint(q0) & 0x0Fu) - 8),
    \\            float(int(uint(q1) & 0x0Fu) - 8),
    \\            float(int(uint(q2) & 0x0Fu) - 8),
    \\            float(int(uint(q3) & 0x0Fu) - 8)
    \\        );
    \\        float4 w_hi = float4(
    \\            float(int(uint(q0) >> 4u) - 8),
    \\            float(int(uint(q1) >> 4u) - 8),
    \\            float(int(uint(q2) >> 4u) - 8),
    \\            float(int(uint(q3) >> 4u) - 8)
    \\        );
    \\        ulong xb = ulong(b) * 32ul + ulong(j0);
    \\        float4 x_lo = float4(*(device const packed_float4*)(x_row + xb));
    \\        float4 x_hi = float4(*(device const packed_float4*)(x_row + xb + 16ul));
    \\        acc = fma(d, dot(w_lo, x_lo) + dot(w_hi, x_hi), acc);
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        float bval = (params.has_bias != 0u) ? bias[r] : 0.0f;
    \\        y[ulong(t) * out_dim + ulong(r)] = total + bval;
    \\    }
    \\}
    \\
    \\// =========================================================================
    \\// Register-Reuse Batched MatVec for B=1..8 (reads each weight block ONCE!)
    \\// 8 simdgroups (256 threads) = 8 output rows per threadgroup, grid.y = 1.
    \\// Uses 8 scalar FP32 accumulators (zero register spilling / zero BM=64 pad).
    \\// =========================================================================
    \\kernel void gguf_q8_0_matvec_b(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint sg = tid >> 5u;
    \\    uint lane = tid & 31u;
    \\    uint r = tgid.x * 8u + sg;
    \\    uint B = params.n_tokens;
    \\    if (r >= params.out_dim || B == 0u) return;
    \\
    \\    ulong in_dim = ulong(params.in_dim);
    \\    ulong out_dim = ulong(params.out_dim);
    \\    uint n_blocks = params.in_dim >> 5u;
    \\    ulong row_bytes = ulong(n_blocks) * 34ul;
    \\    device const uchar* row_w = weights + ulong(r) * row_bytes;
    \\    float bval = (params.has_bias != 0u) ? bias[r] : 0.0f;
    \\
    \\    uint sub = lane & 3u;
    \\    uint b0  = lane >> 2u;
    \\    uint elem_off = sub * 8u;
    \\
    \\    for (uint t0 = 0u; t0 < B; t0 += 8u) {
    \\        uint cur_b = min(8u, B - t0);
    \\        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    \\        device const float* x_base = x + ulong(t0) * in_dim;
    \\
    \\        for (uint b = b0; b < n_blocks; b += 8u) {
    \\            device const uchar* bp = row_w + ulong(b) * 34ul;
    \\            float d = load_f16_unaligned(bp);
    \\            packed_char4 q0 = *(device const packed_char4*)(bp + 2u + elem_off);
    \\            packed_char4 q1 = *(device const packed_char4*)(bp + 6u + elem_off);
    \\            float4 w0 = float4(q0) * d;
    \\            float4 w1 = float4(q1) * d;
    \\            ulong xb = ulong(b) * 32ul + ulong(elem_off);
    \\
    \\            if (cur_b > 0u) {
    \\                device const float* xp = x_base + xb;
    \\                acc0 += dot(w0, float4(*(device const packed_float4*)(xp))) + dot(w1, float4(*(device const packed_float4*)(xp + 4ul)));
    \\            }
    \\            if (cur_b > 1u) {
    \\                device const float* xp = x_base + in_dim + xb;
    \\                acc1 += dot(w0, float4(*(device const packed_float4*)(xp))) + dot(w1, float4(*(device const packed_float4*)(xp + 4ul)));
    \\            }
    \\            if (cur_b > 2u) {
    \\                device const float* xp = x_base + 2ul * in_dim + xb;
    \\                acc2 += dot(w0, float4(*(device const packed_float4*)(xp))) + dot(w1, float4(*(device const packed_float4*)(xp + 4ul)));
    \\            }
    \\            if (cur_b > 3u) {
    \\                device const float* xp = x_base + 3ul * in_dim + xb;
    \\                acc3 += dot(w0, float4(*(device const packed_float4*)(xp))) + dot(w1, float4(*(device const packed_float4*)(xp + 4ul)));
    \\            }
    \\            if (cur_b > 4u) {
    \\                device const float* xp = x_base + 4ul * in_dim + xb;
    \\                acc4 += dot(w0, float4(*(device const packed_float4*)(xp))) + dot(w1, float4(*(device const packed_float4*)(xp + 4ul)));
    \\            }
    \\            if (cur_b > 5u) {
    \\                device const float* xp = x_base + 5ul * in_dim + xb;
    \\                acc5 += dot(w0, float4(*(device const packed_float4*)(xp))) + dot(w1, float4(*(device const packed_float4*)(xp + 4ul)));
    \\            }
    \\            if (cur_b > 6u) {
    \\                device const float* xp = x_base + 6ul * in_dim + xb;
    \\                acc6 += dot(w0, float4(*(device const packed_float4*)(xp))) + dot(w1, float4(*(device const packed_float4*)(xp + 4ul)));
    \\            }
    \\            if (cur_b > 7u) {
    \\                device const float* xp = x_base + 7ul * in_dim + xb;
    \\                acc7 += dot(w0, float4(*(device const packed_float4*)(xp))) + dot(w1, float4(*(device const packed_float4*)(xp + 4ul)));
    \\            }
    \\        }
    \\
    \\        if (cur_b > 0u) { float tot = simd_sum(acc0); if (lane == 0u) y[ulong(t0 + 0u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 1u) { float tot = simd_sum(acc1); if (lane == 0u) y[ulong(t0 + 1u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 2u) { float tot = simd_sum(acc2); if (lane == 0u) y[ulong(t0 + 2u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 3u) { float tot = simd_sum(acc3); if (lane == 0u) y[ulong(t0 + 3u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 4u) { float tot = simd_sum(acc4); if (lane == 0u) y[ulong(t0 + 4u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 5u) { float tot = simd_sum(acc5); if (lane == 0u) y[ulong(t0 + 5u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 6u) { float tot = simd_sum(acc6); if (lane == 0u) y[ulong(t0 + 6u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 7u) { float tot = simd_sum(acc7); if (lane == 0u) y[ulong(t0 + 7u) * out_dim + ulong(r)] = tot + bval; }
    \\    }
    \\}
    \\
    \\kernel void gguf_q5_0_matvec_b(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint sg = tid >> 5u;
    \\    uint lane = tid & 31u;
    \\    uint r = tgid.x * 8u + sg;
    \\    uint B = params.n_tokens;
    \\    if (r >= params.out_dim || B == 0u) return;
    \\
    \\    ulong in_dim = ulong(params.in_dim);
    \\    ulong out_dim = ulong(params.out_dim);
    \\    uint n_blocks = params.in_dim >> 5u;
    \\    ulong row_bytes = ulong(n_blocks) * 22ul;
    \\    device const uchar* row_w = weights + ulong(r) * row_bytes;
    \\    float bval = (params.has_bias != 0u) ? bias[r] : 0.0f;
    \\
    \\    uint sub = lane & 3u;
    \\    uint b0  = lane >> 2u;
    \\    uint j0  = sub * 4u;
    \\
    \\    for (uint t0 = 0u; t0 < B; t0 += 8u) {
    \\        uint cur_b = min(8u, B - t0);
    \\        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    \\        device const float* x_base = x + ulong(t0) * in_dim;
    \\
    \\        for (uint b = b0; b < n_blocks; b += 8u) {
    \\            device const uchar* bp = row_w + ulong(b) * 22ul;
    \\            float d = load_f16_unaligned(bp);
    \\            uint qh = uint(bp[2]) | (uint(bp[3]) << 8u) | (uint(bp[4]) << 16u) | (uint(bp[5]) << 24u);
    \\            device const uchar* qs = bp + 6u + j0;
    \\            uchar p0 = qs[0], p1 = qs[1], p2 = qs[2], p3 = qs[3];
    \\            uint j1 = j0 + 1u, j2 = j0 + 2u, j3 = j0 + 3u;
    \\            float4 w_lo = float4(
    \\                float(int((uint(p0) & 0x0Fu) | (((qh >> j0) & 1u) << 4u)) - 16),
    \\                float(int((uint(p1) & 0x0Fu) | (((qh >> j1) & 1u) << 4u)) - 16),
    \\                float(int((uint(p2) & 0x0Fu) | (((qh >> j2) & 1u) << 4u)) - 16),
    \\                float(int((uint(p3) & 0x0Fu) | (((qh >> j3) & 1u) << 4u)) - 16)
    \\            ) * d;
    \\            float4 w_hi = float4(
    \\                float(int((uint(p0) >> 4u) | (((qh >> (j0 + 16u)) & 1u) << 4u)) - 16),
    \\                float(int((uint(p1) >> 4u) | (((qh >> (j1 + 16u)) & 1u) << 4u)) - 16),
    \\                float(int((uint(p2) >> 4u) | (((qh >> (j2 + 16u)) & 1u) << 4u)) - 16),
    \\                float(int((uint(p3) >> 4u) | (((qh >> (j3 + 16u)) & 1u) << 4u)) - 16)
    \\            ) * d;
    \\            ulong xb = ulong(b) * 32ul + ulong(j0);
    \\
    \\            if (cur_b > 0u) {
    \\                device const float* xp = x_base + xb;
    \\                acc0 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 1u) {
    \\                device const float* xp = x_base + in_dim + xb;
    \\                acc1 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 2u) {
    \\                device const float* xp = x_base + 2ul * in_dim + xb;
    \\                acc2 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 3u) {
    \\                device const float* xp = x_base + 3ul * in_dim + xb;
    \\                acc3 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 4u) {
    \\                device const float* xp = x_base + 4ul * in_dim + xb;
    \\                acc4 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 5u) {
    \\                device const float* xp = x_base + 5ul * in_dim + xb;
    \\                acc5 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 6u) {
    \\                device const float* xp = x_base + 6ul * in_dim + xb;
    \\                acc6 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 7u) {
    \\                device const float* xp = x_base + 7ul * in_dim + xb;
    \\                acc7 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\        }
    \\
    \\        if (cur_b > 0u) { float tot = simd_sum(acc0); if (lane == 0u) y[ulong(t0 + 0u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 1u) { float tot = simd_sum(acc1); if (lane == 0u) y[ulong(t0 + 1u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 2u) { float tot = simd_sum(acc2); if (lane == 0u) y[ulong(t0 + 2u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 3u) { float tot = simd_sum(acc3); if (lane == 0u) y[ulong(t0 + 3u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 4u) { float tot = simd_sum(acc4); if (lane == 0u) y[ulong(t0 + 4u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 5u) { float tot = simd_sum(acc5); if (lane == 0u) y[ulong(t0 + 5u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 6u) { float tot = simd_sum(acc6); if (lane == 0u) y[ulong(t0 + 6u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 7u) { float tot = simd_sum(acc7); if (lane == 0u) y[ulong(t0 + 7u) * out_dim + ulong(r)] = tot + bval; }
    \\    }
    \\}
    \\
    \\kernel void gguf_q4_0_matvec_b(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint sg = tid >> 5u;
    \\    uint lane = tid & 31u;
    \\    uint r = tgid.x * 8u + sg;
    \\    uint B = params.n_tokens;
    \\    if (r >= params.out_dim || B == 0u) return;
    \\
    \\    ulong in_dim = ulong(params.in_dim);
    \\    ulong out_dim = ulong(params.out_dim);
    \\    uint n_blocks = params.in_dim >> 5u;
    \\    ulong row_bytes = ulong(n_blocks) * 18ul;
    \\    device const uchar* row_w = weights + ulong(r) * row_bytes;
    \\    float bval = (params.has_bias != 0u) ? bias[r] : 0.0f;
    \\
    \\    uint sub = lane & 3u;
    \\    uint b0  = lane >> 2u;
    \\    uint j0  = sub * 4u;
    \\
    \\    for (uint t0 = 0u; t0 < B; t0 += 8u) {
    \\        uint cur_b = min(8u, B - t0);
    \\        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    \\        device const float* x_base = x + ulong(t0) * in_dim;
    \\
    \\        for (uint b = b0; b < n_blocks; b += 8u) {
    \\            device const uchar* bp = row_w + ulong(b) * 18ul;
    \\            float d = load_f16_unaligned(bp);
    \\            device const uchar* qs = bp + 2u + j0;
    \\            uchar q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
    \\            float4 w_lo = float4(
    \\                float(int(uint(q0) & 0x0Fu) - 8),
    \\                float(int(uint(q1) & 0x0Fu) - 8),
    \\                float(int(uint(q2) & 0x0Fu) - 8),
    \\                float(int(uint(q3) & 0x0Fu) - 8)
    \\            ) * d;
    \\            float4 w_hi = float4(
    \\                float(int(uint(q0) >> 4u) - 8),
    \\                float(int(uint(q1) >> 4u) - 8),
    \\                float(int(uint(q2) >> 4u) - 8),
    \\                float(int(uint(q3) >> 4u) - 8)
    \\            ) * d;
    \\            ulong xb = ulong(b) * 32ul + ulong(j0);
    \\
    \\            if (cur_b > 0u) {
    \\                device const float* xp = x_base + xb;
    \\                acc0 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 1u) {
    \\                device const float* xp = x_base + in_dim + xb;
    \\                acc1 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 2u) {
    \\                device const float* xp = x_base + 2ul * in_dim + xb;
    \\                acc2 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 3u) {
    \\                device const float* xp = x_base + 3ul * in_dim + xb;
    \\                acc3 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 4u) {
    \\                device const float* xp = x_base + 4ul * in_dim + xb;
    \\                acc4 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 5u) {
    \\                device const float* xp = x_base + 5ul * in_dim + xb;
    \\                acc5 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 6u) {
    \\                device const float* xp = x_base + 6ul * in_dim + xb;
    \\                acc6 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\            if (cur_b > 7u) {
    \\                device const float* xp = x_base + 7ul * in_dim + xb;
    \\                acc7 += dot(w_lo, float4(*(device const packed_float4*)(xp))) + dot(w_hi, float4(*(device const packed_float4*)(xp + 16ul)));
    \\            }
    \\        }
    \\
    \\        if (cur_b > 0u) { float tot = simd_sum(acc0); if (lane == 0u) y[ulong(t0 + 0u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 1u) { float tot = simd_sum(acc1); if (lane == 0u) y[ulong(t0 + 1u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 2u) { float tot = simd_sum(acc2); if (lane == 0u) y[ulong(t0 + 2u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 3u) { float tot = simd_sum(acc3); if (lane == 0u) y[ulong(t0 + 3u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 4u) { float tot = simd_sum(acc4); if (lane == 0u) y[ulong(t0 + 4u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 5u) { float tot = simd_sum(acc5); if (lane == 0u) y[ulong(t0 + 5u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 6u) { float tot = simd_sum(acc6); if (lane == 0u) y[ulong(t0 + 6u) * out_dim + ulong(r)] = tot + bval; }
    \\        if (cur_b > 7u) { float tot = simd_sum(acc7); if (lane == 0u) y[ulong(t0 + 7u) * out_dim + ulong(r)] = tot + bval; }
    \\    }
    \\}
    \\
    \\kernel void gguf_f16_matvec(
    \\    device const uchar* weights [[buffer(0)]],
    \\    device const float* x       [[buffer(1)]],
    \\    device float*       y       [[buffer(2)]],
    \\    device const float* bias    [[buffer(3)]],
    \\    constant GgufMatMulParams& params [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint sg = tid >> 5u;
    \\    uint lane = tid & 31u;
    \\    uint r = tgid.x * 8u + sg;
    \\    uint t = tgid.y;
    \\    if (r >= params.out_dim || t >= params.n_tokens) return;
    \\
    \\    ulong in_dim = ulong(params.in_dim);
    \\    ulong out_dim = ulong(params.out_dim);
    \\    ulong row_bytes = in_dim * 2ul;
    \\    device const uchar* row_w = weights + ulong(r) * row_bytes;
    \\    device const float* x_row = x + ulong(t) * in_dim;
    \\
    \\    float acc = 0.0f;
    \\    for (uint c = lane; c < params.in_dim; c += 32u) {
    \\        float wv = load_f16_unaligned(row_w + ulong(c) * 2ul);
    \\        acc = fma(wv, x_row[ulong(c)], acc);
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        float bval = (params.has_bias != 0u) ? bias[r] : 0.0f;
    \\        y[ulong(t) * out_dim + ulong(r)] = total + bval;
    \\    }
    \\}
    \\
    \\// =========================================================================
    \\// Fused GPU Encoder Support Kernels (1-pass zero-copy Conformer / Transformer)
    \\// =========================================================================
    \\struct RmsNormParams {
    \\    uint t_len;
    \\    uint d_model;
    \\    float eps;
    \\    uint _pad;
    \\};
    \\
    \\struct ElemScaleParams {
    \\    uint n;
    \\    float scale;
    \\};
    \\
    \\struct QkNormRopeParams {
    \\    uint t_len;
    \\    uint n_heads;
    \\    uint head_dim;
    \\    float eps;
    \\    uint has_q_norm;
    \\    uint has_k_norm;
    \\};
    \\
    \\struct BidirAttnParams {
    \\    uint t_len;
    \\    uint n_heads;
    \\    uint head_dim;
    \\    float scale;
    \\};
    \\
    \\struct GluParams {
    \\    uint t_len;
    \\    uint d_model;
    \\};
    \\
    \\struct DwConvBnSiluParams {
    \\    uint t_len;
    \\    uint d_model;
    \\    uint conv_kernel;
    \\    uint has_bias;
    \\};
    \\
    \\struct Conv2dParams {
    \\    uint in_c;
    \\    uint out_c;
    \\    uint in_h;
    \\    uint in_w;
    \\    uint out_h;
    \\    uint out_w;
    \\    uint has_bias;
    \\    uint flatten_out;
    \\};
    \\
    \\inline float gelu_exact_scalar(float v) {
    \\    float z = abs(v) * 0.7071067811865475f;
    \\    float t = 1.0f / fma(0.3275911f, z, 1.0f);
    \\    float poly = fma(t, fma(t, fma(t, fma(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    \\    float erf_abs = 1.0f - poly * t * exp(-z * z);
    \\    float erf_v = (v >= 0.0f) ? erf_abs : -erf_abs;
    \\    return 0.5f * v * (1.0f + erf_v);
    \\}
    \\
    \\kernel void gguf_rmsnorm_rows(
    \\    device const float* src    [[buffer(0)]],
    \\    device float*       dst    [[buffer(1)]],
    \\    device const float* weight [[buffer(2)]],
    \\    constant RmsNormParams& p  [[buffer(3)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    if (tgid >= p.t_len) return;
    \\    ulong off = ulong(tgid) * ulong(p.d_model);
    \\    device const float* s = src + off;
    \\    device float* d = dst + off;
    \\    float ss = 0.0f;
    \\    for (uint i = lane; i < p.d_model; i += 32u) {
    \\        float v = s[i];
    \\        ss = fma(v, v, ss);
    \\    }
    \\    ss = simd_sum(ss);
    \\    float scale = rsqrt(ss / float(p.d_model) + p.eps);
    \\    for (uint i = lane; i < p.d_model; i += 32u) {
    \\        d[i] = s[i] * scale * weight[i];
    \\    }
    \\}
    \\
    \\kernel void gguf_layernorm_rows(
    \\    device const float* src   [[buffer(0)]],
    \\    device float*       dst   [[buffer(1)]],
    \\    device const float* gamma [[buffer(2)]],
    \\    device const float* beta  [[buffer(3)]],
    \\    constant RmsNormParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    if (tgid >= p.t_len) return;
    \\    ulong off = ulong(tgid) * ulong(p.d_model);
    \\    device const float* s = src + off;
    \\    device float* d = dst + off;
    \\    float sum = 0.0f;
    \\    for (uint i = lane; i < p.d_model; i += 32u) sum += s[i];
    \\    float mean = simd_sum(sum) / float(p.d_model);
    \\    float var = 0.0f;
    \\    for (uint i = lane; i < p.d_model; i += 32u) {
    \\        float df = s[i] - mean;
    \\        var = fma(df, df, var);
    \\    }
    \\    float inv_std = rsqrt(simd_sum(var) / float(p.d_model) + p.eps);
    \\    for (uint i = lane; i < p.d_model; i += 32u) {
    \\        d[i] = fma((s[i] - mean) * inv_std, gamma[i], beta[i]);
    \\    }
    \\}
    \\
    \\kernel void gguf_swiglu_inplace(
    \\    device float*       gate [[buffer(0)]],
    \\    device const float* up   [[buffer(1)]],
    \\    constant ElemScaleParams& p [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= p.n) return;
    \\    float g = gate[gid];
    \\    gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
    \\}
    \\
    \\kernel void gguf_geglu_inplace(
    \\    device float*       gate [[buffer(0)]],
    \\    device const float* up   [[buffer(1)]],
    \\    constant ElemScaleParams& p [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= p.n) return;
    \\    float g = gate[gid];
    \\    float a = clamp(0.7978845608f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
    \\    float gelu = 0.5f * g * (1.0f + tanh(a));
    \\    gate[gid] = gelu * up[gid];
    \\}
    \\
    \\kernel void gguf_scale_inplace(
    \\    device float* x [[buffer(0)]],
    \\    constant ElemScaleParams& p [[buffer(1)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= p.n) return;
    \\    x[gid] *= p.scale;
    \\}
    \\
    \\struct Gemma4QkvParams {
    \\    uint n_heads;
    \\    uint n_kv_heads;
    \\    uint head_dim;
    \\    uint rotary_dim;
    \\    uint pos;
    \\    uint max_seq_len;
    \\    uint write_kv;
    \\    uint has_q_norm;
    \\    uint has_k_norm;
    \\    uint has_v_norm;
    \\    float eps;
    \\    float rope_theta;
    \\};
    \\
    \\kernel void gguf_gemma4_qkv_rope_kv(
    \\    device float* q [[buffer(0)]],
    \\    device float* k [[buffer(1)]],
    \\    device float* v [[buffer(2)]],
    \\    device const float* q_norm [[buffer(3)]],
    \\    device const float* k_norm [[buffer(4)]],
    \\    device float* k_cache [[buffer(5)]],
    \\    device float* v_cache [[buffer(6)]],
    \\    constant Gemma4QkvParams& p [[buffer(7)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_threadgroup]]
    \\) {
    \\    uint hd = p.head_dim;
    \\    uint half_r = p.rotary_dim / 2;
    \\    if (tgid < p.n_heads) {
    \\        device float* qh = q + tgid * hd;
    \\        if (p.has_q_norm != 0) {
    \\            float ss = 0.0f;
    \\            for (uint i = lane; i < hd; i += 32) ss += qh[i] * qh[i];
    \\            ss = simd_sum(ss);
    \\            float inv = rsqrt(ss / float(hd) + p.eps);
    \\            for (uint i = lane; i < hd; i += 32) qh[i] = qh[i] * inv * q_norm[i];
    \\        }
    \\        for (uint i = lane; i < half_r; i += 32) {
    \\            float freq = 1.0f / pow(p.rope_theta, float(2 * i) / float(p.rotary_dim));
    \\            float ang = float(p.pos) * freq;
    \\            float c = cos(ang), s = sin(ang);
    \\            float x0 = qh[i], x1 = qh[i + half_r];
    \\            qh[i] = x0 * c - x1 * s;
    \\            qh[i + half_r] = x0 * s + x1 * c;
    \\        }
    \\    } else if (p.write_kv != 0) {
    \\        uint kvh = tgid - p.n_heads;
    \\        if (kvh >= p.n_kv_heads) return;
    \\        device float* kh = k + kvh * hd;
    \\        device float* vh = v + kvh * hd;
    \\        if (p.has_k_norm != 0) {
    \\            float ss = 0.0f;
    \\            for (uint i = lane; i < hd; i += 32) ss += kh[i] * kh[i];
    \\            ss = simd_sum(ss);
    \\            float inv = rsqrt(ss / float(hd) + p.eps);
    \\            for (uint i = lane; i < hd; i += 32) kh[i] = kh[i] * inv * k_norm[i];
    \\        }
    \\        for (uint i = lane; i < half_r; i += 32) {
    \\            float freq = 1.0f / pow(p.rope_theta, float(2 * i) / float(p.rotary_dim));
    \\            float ang = float(p.pos) * freq;
    \\            float c = cos(ang), s = sin(ang);
    \\            float x0 = kh[i], x1 = kh[i + half_r];
    \\            kh[i] = x0 * c - x1 * s;
    \\            kh[i + half_r] = x0 * s + x1 * c;
    \\        }
    \\        if (p.has_v_norm != 0) {
    \\            float ss = 0.0f;
    \\            for (uint i = lane; i < hd; i += 32) ss += vh[i] * vh[i];
    \\            ss = simd_sum(ss);
    \\            float inv = rsqrt(ss / float(hd) + p.eps);
    \\            for (uint i = lane; i < hd; i += 32) vh[i] *= inv;
    \\        }
    \\        uint dst_off = (kvh * p.max_seq_len + p.pos) * hd;
    \\        for (uint i = lane; i < hd; i += 32) {
    \\            k_cache[dst_off + i] = kh[i];
    \\            v_cache[dst_off + i] = vh[i];
    \\        }
    \\    }
    \\}
    \\
    \\struct Gemma4AttnParams {
    \\    uint n_heads;
    \\    uint n_kv_heads;
    \\    uint head_dim;
    \\    uint start_pos;
    \\    uint end_pos;
    \\    uint max_seq_len;
    \\    float scale;
    \\};
    \\
    \\kernel void gguf_gemma4_decode_attn(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* k_cache [[buffer(1)]],
    \\    device const float* v_cache [[buffer(2)]],
    \\    device float* out [[buffer(3)]],
    \\    constant Gemma4AttnParams& p [[buffer(4)]],
    \\    uint head [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_threadgroup]]
    \\) {
    \\    if (head >= p.n_heads) return;
    \\    uint hd = p.head_dim;
    \\    uint kvh = head / (p.n_heads / p.n_kv_heads);
    \\    device const float* qh = q + head * hd;
    \\    device const float* kb = k_cache + kvh * p.max_seq_len * hd;
    \\    device const float* vb = v_cache + kvh * p.max_seq_len * hd;
    \\    device float* oh = out + head * hd;
    \\
    \\    float acc[16];
    \\    uint n_per = (hd + 31) / 32;
    \\    for (uint j = 0; j < n_per; ++j) acc[j] = 0.0f;
    \\    float max_s = -1e30f;
    \\    float sum_e = 0.0f;
    \\
    \\    for (uint t = p.start_pos; t < p.end_pos; ++t) {
    \\        device const float* kh = kb + t * hd;
    \\        float dot = 0.0f;
    \\        for (uint i = lane; i < hd; i += 32) dot += qh[i] * kh[i];
    \\        float s = simd_sum(dot) * p.scale;
    \\        float new_max = max(max_s, s);
    \\        float corr = exp(max_s - new_max);
    \\        float w = exp(s - new_max);
    \\        sum_e = sum_e * corr + w;
    \\        max_s = new_max;
    \\        device const float* vh = vb + t * hd;
    \\        for (uint j = 0; j < n_per; ++j) {
    \\            uint idx = lane + j * 32;
    \\            if (idx < hd) acc[j] = acc[j] * corr + w * vh[idx];
    \\        }
    \\    }
    \\    float inv_sum = 1.0f / sum_e;
    \\    for (uint j = 0; j < n_per; ++j) {
    \\        uint idx = lane + j * 32;
    \\        if (idx < hd) oh[idx] = acc[j] * inv_sum;
    \\    }
    \\}
    \\
    \\kernel void gguf_gelu_exact_inplace(
    \\    device float* x [[buffer(0)]],
    \\    constant ElemScaleParams& p [[buffer(1)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= p.n) return;
    \\    float v = x[gid];
    \\    float z = abs(v) * 0.7071067811865475f;
    \\    float t = 1.0f / fma(0.3275911f, z, 1.0f);
    \\    float poly = fma(t, fma(t, fma(t, fma(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    \\    float erf_abs = 1.0f - poly * t * exp(-z * z);
    \\    float erf_v = (v >= 0.0f) ? erf_abs : -erf_abs;
    \\    x[gid] = 0.5f * v * (1.0f + erf_v);
    \\}
    \\
    \\kernel void gguf_axpy_inplace(
    \\    device float*       dst [[buffer(0)]],
    \\    device const float* src [[buffer(1)]],
    \\    constant ElemScaleParams& p [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= p.n) return;
    \\    dst[gid] = fma(p.scale, src[gid], dst[gid]);
    \\}
    \\
    \\kernel void gguf_qknorm_rope(
    \\    device float*       q       [[buffer(0)]],
    \\    device float*       k       [[buffer(1)]],
    \\    device const float* q_norm  [[buffer(2)]],
    \\    device const float* k_norm  [[buffer(3)]],
    \\    device const float* cos_buf [[buffer(4)]],
    \\    device const float* sin_buf [[buffer(5)]],
    \\    constant QkNormRopeParams& p [[buffer(6)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint t = tgid.x;
    \\    uint h = tgid.y;
    \\    if (t >= p.t_len || h >= p.n_heads) return;
    \\    uint hd = p.head_dim;
    \\    uint half_d = hd >> 1u;
    \\    ulong off = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
    \\    device float* qh = q + off;
    \\    device float* kh = k + off;
    \\
    \\    if (p.has_q_norm != 0u) {
    \\        float ss = 0.0f;
    \\        for (uint i = lane; i < hd; i += 32u) { float v = qh[i]; ss = fma(v, v, ss); }
    \\        float sc = rsqrt(simd_sum(ss) / float(hd) + p.eps);
    \\        for (uint i = lane; i < hd; i += 32u) qh[i] = qh[i] * sc * q_norm[i];
    \\    }
    \\    if (p.has_k_norm != 0u) {
    \\        float ss = 0.0f;
    \\        for (uint i = lane; i < hd; i += 32u) { float v = kh[i]; ss = fma(v, v, ss); }
    \\        float sc = rsqrt(simd_sum(ss) / float(hd) + p.eps);
    \\        for (uint i = lane; i < hd; i += 32u) kh[i] = kh[i] * sc * k_norm[i];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_device);
    \\
    \\    device const float* cos_r = cos_buf + ulong(t) * ulong(half_d);
    \\    device const float* sin_r = sin_buf + ulong(t) * ulong(half_d);
    \\    for (uint i = lane; i < half_d; i += 32u) {
    \\        float c = cos_r[i];
    \\        float s = sin_r[i];
    \\        float q0 = qh[i];
    \\        float q1 = qh[i + half_d];
    \\        qh[i]          = q0 * c - q1 * s;
    \\        qh[i + half_d] = q0 * s + q1 * c;
    \\        float k0 = kh[i];
    \\        float k1 = kh[i + half_d];
    \\        kh[i]          = k0 * c - k1 * s;
    \\        kh[i + half_d] = k0 * s + k1 * c;
    \\    }
    \\}
    \\
    \\kernel void gguf_bidir_attn(
    \\    device const float* q   [[buffer(0)]],
    \\    device const float* k   [[buffer(1)]],
    \\    device const float* v   [[buffer(2)]],
    \\    device float*       out [[buffer(3)]],
    \\    constant BidirAttnParams& p [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint tq = tgid.x;
    \\    uint h  = tgid.y;
    \\    if (tq >= p.t_len || h >= p.n_heads) return;
    \\
    \\    uint hd = p.head_dim;
    \\    ulong d_model = ulong(p.n_heads) * ulong(hd);
    \\    ulong h_off = ulong(h) * ulong(hd);
    \\    device const float* q_row = q + ulong(tq) * d_model + h_off;
    \\
    \\    float q_reg[8];
    \\    float o_reg[8];
    \\    uint n_chunks = (hd + 31u) >> 5u;
    \\    for (uint c = 0u; c < n_chunks; ++c) {
    \\        uint idx = lane + (c << 5u);
    \\        q_reg[c] = (idx < hd) ? q_row[idx] : 0.0f;
    \\        o_reg[c] = 0.0f;
    \\    }
    \\
    \\    float m = -INFINITY;
    \\    float l = 0.0f;
    \\    for (uint tk = 0u; tk < p.t_len; ++tk) {
    \\        ulong tk_off = ulong(tk) * d_model + h_off;
    \\        device const float* k_row = k + tk_off;
    \\        device const float* v_row = v + tk_off;
    \\        float dot_val = 0.0f;
    \\        for (uint c = 0u; c < n_chunks; ++c) {
    \\            uint idx = lane + (c << 5u);
    \\            if (idx < hd) dot_val = fma(q_reg[c], k_row[idx], dot_val);
    \\        }
    \\        float s = simd_sum(dot_val) * p.scale;
    \\        float m_new = max(m, s);
    \\        float alpha = (tk == 0u) ? 0.0f : exp(m - m_new);
    \\        float prob  = exp(s - m_new);
    \\        l = fma(l, alpha, prob);
    \\        m = m_new;
    \\        for (uint c = 0u; c < n_chunks; ++c) {
    \\            uint idx = lane + (c << 5u);
    \\            float vv = (idx < hd) ? v_row[idx] : 0.0f;
    \\            o_reg[c] = fma(prob, vv, o_reg[c] * alpha);
    \\        }
    \\    }
    \\
    \\    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    \\    device float* o_row = out + ulong(tq) * d_model + h_off;
    \\    for (uint c = 0u; c < n_chunks; ++c) {
    \\        uint idx = lane + (c << 5u);
    \\        if (idx < hd) o_row[idx] = o_reg[c] * inv_l;
    \\    }
    \\}
    \\
    \\kernel void gguf_glu(
    \\    device const float* src [[buffer(0)]],
    \\    device float*       dst [[buffer(1)]],
    \\    constant GluParams& p   [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = p.t_len * p.d_model;
    \\    if (gid >= total) return;
    \\    uint t = gid / p.d_model;
    \\    uint c = gid - t * p.d_model;
    \\    ulong base = ulong(t) * ulong(p.d_model) * 2ul + ulong(c);
    \\    float a = src[base];
    \\    float b = src[base + ulong(p.d_model)];
    \\    dst[gid] = a / (1.0f + exp(-b));
    \\}
    \\
    \\kernel void gguf_dwconv1d_bn_silu(
    \\    device const float* src      [[buffer(0)]],
    \\    device float*       dst      [[buffer(1)]],
    \\    device const float* kw       [[buffer(2)]],
    \\    device const float* bias     [[buffer(3)]],
    \\    device const float* bn_scale [[buffer(4)]],
    \\    device const float* bn_shift [[buffer(5)]],
    \\    constant DwConvBnSiluParams& p [[buffer(6)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = p.t_len * p.d_model;
    \\    if (gid >= total) return;
    \\    uint t = gid / p.d_model;
    \\    uint c = gid - t * p.d_model;
    \\    int pad = int(p.conv_kernel >> 1u);
    \\    int t_len_i = int(p.t_len);
    \\    float acc = (p.has_bias != 0u) ? bias[c] : 0.0f;
    \\    ulong w_off = ulong(c) * ulong(p.conv_kernel);
    \\    for (uint ki = 0u; ki < p.conv_kernel; ++ki) {
    \\        int ti = int(t) - pad + int(ki);
    \\        if (ti >= 0 && ti < t_len_i) {
    \\            acc = fma(src[ulong(ti) * ulong(p.d_model) + ulong(c)], kw[w_off + ulong(ki)], acc);
    \\        }
    \\    }
    \\    acc = fma(acc, bn_scale[c], bn_shift[c]);
    \\    dst[gid] = acc / (1.0f + exp(-acc));
    \\}
    \\
    \\// Direct 3x3 stride=2 pad=1 Conv2d + exact GELU for in_c == 1 (stage 1)
    \\kernel void gguf_conv2d_3x3_s2_c1_gelu(
    \\    device const float* src  [[buffer(0)]],
    \\    device float*       dst  [[buffer(1)]],
    \\    device const float* w    [[buffer(2)]],
    \\    device const float* bias [[buffer(3)]],
    \\    constant Conv2dParams& p [[buffer(4)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    ulong out_hw = ulong(p.out_h) * ulong(p.out_w);
    \\    ulong total = ulong(p.out_c) * out_hw;
    \\    if (ulong(gid) >= total) return;
    \\    uint oc = uint(ulong(gid) / out_hw);
    \\    uint rem = uint(ulong(gid) - ulong(oc) * out_hw);
    \\    int oh = int(rem / p.out_w);
    \\    int ow = int(rem - uint(oh) * p.out_w);
    \\    int in_h = int(p.in_h);
    \\    int in_w = int(p.in_w);
    \\    float acc = (p.has_bias != 0u) ? bias[oc] : 0.0f;
    \\    device const float* w_oc = w + ulong(oc) * 9ul;
    \\    #pragma unroll
    \\    for (int kh = 0; kh < 3; ++kh) {
    \\        int ih = oh * 2 - 1 + kh;
    \\        if (ih >= 0 && ih < in_h) {
    \\            ulong row_off = ulong(ih) * ulong(p.in_w);
    \\            #pragma unroll
    \\            for (int kw = 0; kw < 3; ++kw) {
    \\                int iw = ow * 2 - 1 + kw;
    \\                if (iw >= 0 && iw < in_w) {
    \\                    acc = fma(src[row_off + ulong(iw)], w_oc[kh * 3 + kw], acc);
    \\                }
    \\            }
    \\        }
    \\    }
    \\    dst[gid] = gelu_exact_scalar(acc);
    \\}
    \\
    \\// Hardware simdgroup_matrix (half8x8 -> float8x8) Implicit-GEMM Conv2d(3x3, s=2, p=1) + exact GELU
    \\// Requires in_c % 32 == 0. BM=64 (output pixels), BN=64 (out_c), BK=32 (in_c), 256 threads (8 SGs).
    \\kernel void gguf_conv2d_3x3_s2_gelu(
    \\    device const float* src  [[buffer(0)]],
    \\    device float*       dst  [[buffer(1)]],
    \\    device const float* w    [[buffer(2)]],
    \\    device const float* bias [[buffer(3)]],
    \\    constant Conv2dParams& p [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  tid  [[thread_index_in_threadgroup]]
    \\) {
    \\    uint n0 = tgid.x * BN;
    \\    uint m0 = tgid.y * BM;
    \\    uint N_pix = p.out_h * p.out_w;
    \\    uint C_out = p.out_c;
    \\    uint C_in  = p.in_c;
    \\    if (n0 >= C_out || m0 >= N_pix) return;
    \\
    \\    threadgroup float smem[SMEM_FLOATS];
    \\    threadgroup half* sa = (threadgroup half*)smem;
    \\    threadgroup half* sb = sa + BM * S_STRIDE;
    \\
    \\    uint sg = tid >> 5u;
    \\    uint sg_m = (sg >> 1u) * 16u;
    \\    uint sg_n = (sg & 1u) * 32u;
    \\
    \\    simdgroup_float8x8 acc[2][4];
    \\    #pragma unroll
    \\    for (uint mi = 0u; mi < 2u; ++mi) {
    \\        #pragma unroll
    \\        for (uint ni = 0u; ni < 4u; ++ni) {
    \\            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        }
    \\    }
    \\
    \\    uint r64 = tid >> 2u;
    \\    uint sub = tid & 3u;
    \\    uint c_off = sub * 8u;
    \\
    \\    uint p_idx = m0 + r64;
    \\    bool p_valid = (p_idx < N_pix);
    \\    int oh_i = p_valid ? int(p_idx / p.out_w) : 0;
    \\    int ow_i = p_valid ? int(p_idx - uint(oh_i) * p.out_w) : 0;
    \\    int in_h_i = int(p.in_h);
    \\    int in_w_i = int(p.in_w);
    \\    ulong in_hw = ulong(p.in_h) * ulong(p.in_w);
    \\
    \\    uint oc_load = n0 + r64;
    \\    bool oc_valid = (oc_load < C_out);
    \\    ulong w_oc_base = ulong(oc_load) * ulong(C_in);
    \\
    \\    threadgroup half* sa_dst = sa + r64 * S_STRIDE + c_off;
    \\    threadgroup half* sb_dst = sb + r64 * S_STRIDE + c_off;
    \\
    \\    for (uint kh = 0u; kh < 3u; ++kh) {
    \\        int ih = oh_i * 2 - 1 + int(kh);
    \\        bool h_ok = p_valid && (ih >= 0) && (ih < in_h_i);
    \\        for (uint kw = 0u; kw < 3u; ++kw) {
    \\            int iw = ow_i * 2 - 1 + int(kw);
    \\            bool pix_ok = h_ok && (iw >= 0) && (iw < in_w_i);
    \\            ulong pix_off = pix_ok ? (ulong(ih) * ulong(p.in_w) + ulong(iw)) : 0ul;
    \\            ulong tap = ulong(kh * 3u + kw);
    \\
    \\            for (uint ic0 = 0u; ic0 < C_in; ic0 += BK) {
    \\                if (pix_ok) {
    \\                    ulong ic_base = ulong(ic0 + c_off);
    \\                    #pragma unroll
    \\                    for (uint i = 0u; i < 8u; ++i) {
    \\                        sa_dst[i] = half(src[(ic_base + ulong(i)) * in_hw + pix_off]);
    \\                    }
    \\                } else {
    \\                    #pragma unroll
    \\                    for (uint i = 0u; i < 8u; ++i) sa_dst[i] = 0.0h;
    \\                }
    \\
    \\                if (oc_valid) {
    \\                    ulong w_base = (w_oc_base + ulong(ic0 + c_off)) * 9ul + tap;
    \\                    #pragma unroll
    \\                    for (uint i = 0u; i < 8u; ++i) {
    \\                        sb_dst[i] = half(w[w_base + ulong(i) * 9ul]);
    \\                    }
    \\                } else {
    \\                    #pragma unroll
    \\                    for (uint i = 0u; i < 8u; ++i) sb_dst[i] = 0.0h;
    \\                }
    \\
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\                #pragma unroll
    \\                for (uint ki = 0u; ki < BK; ki += 8u) {
    \\                    simdgroup_half8x8 ma0, ma1;
    \\                    simdgroup_load(ma0, sa + (sg_m + 0u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\                    simdgroup_load(ma1, sa + (sg_m + 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), false);
    \\                    #pragma unroll
    \\                    for (uint ni = 0u; ni < 4u; ++ni) {
    \\                        simdgroup_half8x8 mb;
    \\                        simdgroup_load(mb, sb + (sg_n + ni * 8u) * S_STRIDE + ki, S_STRIDE, ulong2(0u, 0u), true);
    \\                        simdgroup_multiply_accumulate(acc[0][ni], ma0, mb, acc[0][ni]);
    \\                        simdgroup_multiply_accumulate(acc[1][ni], ma1, mb, acc[1][ni]);
    \\                    }
    \\                }
    \\
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\            }
    \\        }
    \\    }
    \\
    \\    // 2-half epilogue: add bias + exact GELU, write [C_out, H_out, W_out] or flattened [W_out, C_out * H_out]
    \\    uint sg_half = sg >> 2u;
    \\    uint sg_m_in_half = ((sg >> 1u) & 1u) * 16u;
    \\    ulong out_hw = ulong(N_pix);
    \\    ulong flat_dim = ulong(C_out) * ulong(p.out_h);
    \\
    \\    for (uint half_i = 0u; half_i < 2u; ++half_i) {
    \\        if (sg_half == half_i) {
    \\            #pragma unroll
    \\            for (uint mi = 0u; mi < 2u; ++mi) {
    \\                #pragma unroll
    \\                for (uint ni = 0u; ni < 4u; ++ni) {
    \\                    simdgroup_store(acc[mi][ni], smem + (sg_m_in_half + mi * 8u) * BN + (sg_n + ni * 8u), BN, ulong2(0u, 0u), false);
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma unroll
    \\        for (uint idx = tid; idx < 32u * BN; idx += 256u) {
    \\            uint r = idx >> 6u;
    \\            uint c = idx & 63u;
    \\            uint gp = m0 + half_i * 32u + r;
    \\            uint goc = n0 + c;
    \\            if (gp < N_pix && goc < C_out) {
    \\                float bval = (p.has_bias != 0u) ? bias[goc] : 0.0f;
    \\                float v = gelu_exact_scalar(smem[idx] + bval);
    \\                if (p.flatten_out == 0u) {
    \\                    dst[ulong(goc) * out_hw + ulong(gp)] = v;
    \\                } else {
    \\                    uint oh = gp / p.out_w;
    \\                    uint ow = gp - oh * p.out_w;
    \\                    dst[ulong(ow) * flat_dim + ulong(goc) * ulong(p.out_h) + ulong(oh)] = v;
    \\                }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\}
    \\
    \\// =========================================================================
    \\// 1-Pass GPU Autoregressive Decoder Kernels (QK-Norm+RoPE+KV, GQA, Argmax)
    \\// =========================================================================
    \\struct QkNormRopeKvParams {
    \\    uint n_heads;
    \\    uint n_kv_heads;
    \\    uint head_dim;
    \\    uint pos;
    \\    uint max_seq_len;
    \\    uint layer_idx;
    \\    float eps;
    \\    uint has_q_norm;
    \\    uint has_k_norm;
    \\    uint apply_rope;
    \\    uint write_kv;
    \\    uint _pad;
    \\};
    \\
    \\struct GqaDecodeAttnParams {
    \\    uint n_heads;
    \\    uint n_kv_heads;
    \\    uint head_dim;
    \\    uint kv_len;
    \\    uint kv_stride;
    \\    uint layer_idx;
    \\    float scale;
    \\    uint _pad;
    \\};
    \\
    \\struct ArgmaxParams {
    \\    uint n;
    \\    uint _pad0;
    \\    uint _pad1;
    \\    uint _pad2;
    \\};
    \\
    \\kernel void gguf_qknorm_rope_kv_write(
    \\    device float*       q       [[buffer(0)]],
    \\    device float*       k       [[buffer(1)]],
    \\    device const float* v       [[buffer(2)]],
    \\    device const float* q_norm  [[buffer(3)]],
    \\    device const float* k_norm  [[buffer(4)]],
    \\    device const float* cos_buf [[buffer(5)]],
    \\    device const float* sin_buf [[buffer(6)]],
    \\    device float*       k_cache [[buffer(7)]],
    \\    device float*       v_cache [[buffer(8)]],
    \\    constant QkNormRopeKvParams& p [[buffer(9)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint h = tgid;
    \\    uint hd = p.head_dim;
    \\    uint half_d = hd >> 1u;
    \\
    \\    if (h < p.n_heads) {
    \\        device float* qh = q + ulong(h) * ulong(hd);
    \\        if (p.has_q_norm != 0u) {
    \\            float ss = 0.0f;
    \\            for (uint i = lane; i < hd; i += 32u) {
    \\                float val = qh[i];
    \\                ss = fma(val, val, ss);
    \\            }
    \\            float sc = rsqrt(simd_sum(ss) / float(hd) + p.eps);
    \\            for (uint i = lane; i < hd; i += 32u) {
    \\                qh[i] = qh[i] * sc * q_norm[i];
    \\            }
    \\            if (p.apply_rope != 0u) {
    \\                threadgroup_barrier(mem_flags::mem_device);
    \\            }
    \\        }
    \\        if (p.apply_rope != 0u) {
    \\            device const float* cos_r = cos_buf + ulong(p.pos) * ulong(half_d);
    \\            device const float* sin_r = sin_buf + ulong(p.pos) * ulong(half_d);
    \\            for (uint i = lane; i < half_d; i += 32u) {
    \\                float c = cos_r[i];
    \\                float s = sin_r[i];
    \\                float q0 = qh[i];
    \\                float q1 = qh[i + half_d];
    \\                qh[i]          = q0 * c - q1 * s;
    \\                qh[i + half_d] = q0 * s + q1 * c;
    \\            }
    \\        }
    \\    }
    \\
    \\    if (p.write_kv != 0u && h < p.n_kv_heads) {
    \\        device float* kh = k + ulong(h) * ulong(hd);
    \\        device const float* vh = v + ulong(h) * ulong(hd);
    \\        if (p.has_k_norm != 0u) {
    \\            float ss = 0.0f;
    \\            for (uint i = lane; i < hd; i += 32u) {
    \\                float val = kh[i];
    \\                ss = fma(val, val, ss);
    \\            }
    \\            float sc = rsqrt(simd_sum(ss) / float(hd) + p.eps);
    \\            for (uint i = lane; i < hd; i += 32u) {
    \\                kh[i] = kh[i] * sc * k_norm[i];
    \\            }
    \\            if (p.apply_rope != 0u) {
    \\                threadgroup_barrier(mem_flags::mem_device);
    \\            }
    \\        }
    \\        ulong kv_off = ((ulong(p.layer_idx) * ulong(p.n_kv_heads) + ulong(h)) * ulong(p.max_seq_len) + ulong(p.pos)) * ulong(hd);
    \\        device float* k_dst = k_cache + kv_off;
    \\        device float* v_dst = v_cache + kv_off;
    \\        if (p.apply_rope != 0u) {
    \\            device const float* cos_r = cos_buf + ulong(p.pos) * ulong(half_d);
    \\            device const float* sin_r = sin_buf + ulong(p.pos) * ulong(half_d);
    \\            for (uint i = lane; i < half_d; i += 32u) {
    \\                float c = cos_r[i];
    \\                float s = sin_r[i];
    \\                float k0 = kh[i];
    \\                float k1 = kh[i + half_d];
    \\                k_dst[i]          = k0 * c - k1 * s;
    \\                k_dst[i + half_d] = k0 * s + k1 * c;
    \\            }
    \\        } else {
    \\            for (uint i = lane; i < hd; i += 32u) k_dst[i] = kh[i];
    \\        }
    \\        for (uint i = lane; i < hd; i += 32u) v_dst[i] = vh[i];
    \\    }
    \\}
    \\
    \\// 1 simdgroup (32 lanes) per query head, zero-barrier online softmax for head_dim <= 128.
    \\// Works identically for GQA self-attention (kv_stride = max_seq_len) and cross-attention (kv_stride = t_enc).
    \\kernel void gguf_gqa_decode_attn(
    \\    device const float* q       [[buffer(0)]],
    \\    device const float* k_cache [[buffer(1)]],
    \\    device const float* v_cache [[buffer(2)]],
    \\    device float*       out     [[buffer(3)]],
    \\    constant GqaDecodeAttnParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint h = tgid;
    \\    if (h >= p.n_heads) return;
    \\    uint hd = p.head_dim;
    \\    uint heads_per_kv = p.n_heads / p.n_kv_heads;
    \\    uint kvh = h / heads_per_kv;
    \\
    \\    device const float* q_row = q + ulong(h) * ulong(hd);
    \\    device float* o_row = out + ulong(h) * ulong(hd);
    \\
    \\    float q_reg[4];
    \\    float o_reg[4];
    \\    #pragma unroll
    \\    for (uint c = 0u; c < 4u; ++c) {
    \\        uint idx = lane + (c << 5u);
    \\        q_reg[c] = (idx < hd) ? q_row[idx] : 0.0f;
    \\        o_reg[c] = 0.0f;
    \\    }
    \\
    \\    if (p.kv_len == 0u) {
    \\        #pragma unroll
    \\        for (uint c = 0u; c < 4u; ++c) {
    \\            uint idx = lane + (c << 5u);
    \\            if (idx < hd) o_row[idx] = 0.0f;
    \\        }
    \\        return;
    \\    }
    \\
    \\    ulong head_base = (ulong(p.layer_idx) * ulong(p.n_kv_heads) + ulong(kvh)) * ulong(p.kv_stride) * ulong(hd);
    \\    device const float* k_head = k_cache + head_base;
    \\    device const float* v_head = v_cache + head_base;
    \\
    \\    float m = -INFINITY;
    \\    float l = 0.0f;
    \\    for (uint tk = 0u; tk < p.kv_len; ++tk) {
    \\        ulong tk_off = ulong(tk) * ulong(hd);
    \\        device const float* k_row = k_head + tk_off;
    \\        device const float* v_row = v_head + tk_off;
    \\
    \\        float dot_val = 0.0f;
    \\        #pragma unroll
    \\        for (uint c = 0u; c < 4u; ++c) {
    \\            uint idx = lane + (c << 5u);
    \\            if (idx < hd) dot_val = fma(q_reg[c], k_row[idx], dot_val);
    \\        }
    \\        float s = simd_sum(dot_val) * p.scale;
    \\        float m_new = max(m, s);
    \\        float alpha = (tk == 0u) ? 0.0f : exp(m - m_new);
    \\        float prob  = exp(s - m_new);
    \\        l = fma(l, alpha, prob);
    \\        m = m_new;
    \\        #pragma unroll
    \\        for (uint c = 0u; c < 4u; ++c) {
    \\            uint idx = lane + (c << 5u);
    \\            float vv = (idx < hd) ? v_row[idx] : 0.0f;
    \\            o_reg[c] = fma(prob, vv, o_reg[c] * alpha);
    \\        }
    \\    }
    \\
    \\    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    \\    #pragma unroll
    \\    for (uint c = 0u; c < 4u; ++c) {
    \\        uint idx = lane + (c << 5u);
    \\        if (idx < hd) o_row[idx] = o_reg[c] * inv_l;
    \\    }
    \\}
    \\
    \\// Deterministic lowest-index tie-breaking argmax on GPU (copies only 4 bytes to CPU).
    \\kernel void gguf_argmax_reduce(
    \\    device const float* logits [[buffer(0)]],
    \\    device uint*        out_id [[buffer(1)]],
    \\    constant ArgmaxParams& p   [[buffer(2)]],
    \\    uint tid [[thread_index_in_threadgroup]]
    \\) {
    \\    uint n = p.n;
    \\    float best_val = -INFINITY;
    \\    uint  best_idx = 0xFFFFFFFFu;
    \\
    \\    for (uint i = tid; i < n; i += 256u) {
    \\        float v = logits[i];
    \\        if (best_idx == 0xFFFFFFFFu || v > best_val || (v == best_val && i < best_idx)) {
    \\            best_val = v;
    \\            best_idx = i;
    \\        }
    \\    }
    \\
    \\    #pragma unroll
    \\    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
    \\        float ov = simd_shuffle_down(best_val, offset);
    \\        uint  oi = simd_shuffle_down(best_idx, offset);
    \\        if (oi != 0xFFFFFFFFu && (best_idx == 0xFFFFFFFFu || ov > best_val || (ov == best_val && oi < best_idx))) {
    \\            best_val = ov;
    \\            best_idx = oi;
    \\        }
    \\    }
    \\
    \\    threadgroup float sg_vals[8];
    \\    threadgroup uint  sg_idxs[8];
    \\    uint sg = tid >> 5u;
    \\    uint lane = tid & 31u;
    \\    if (lane == 0u) {
    \\        sg_vals[sg] = best_val;
    \\        sg_idxs[sg] = best_idx;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (tid == 0u) {
    \\        float fv = sg_vals[0];
    \\        uint  fi = sg_idxs[0];
    \\        #pragma unroll
    \\        for (uint s = 1u; s < 8u; ++s) {
    \\            float ov = sg_vals[s];
    \\            uint  oi = sg_idxs[s];
    \\            if (oi != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || ov > fv || (ov == fv && oi < fi))) {
    \\                fv = ov;
    \\                fi = oi;
    \\            }
    \\        }
    \\        out_id[0] = (fi == 0xFFFFFFFFu) ? 0u : fi;
    \\    }
    \\}
    \\
    \\// =========================================================================
    \\// Ragged-Batch Bidirectional RoPE + Attention Kernels (Panini Encoder)
    \\// =========================================================================
    \\struct RaggedRopeParams {
    \\    uint t_total;
    \\    uint n_heads;
    \\    uint head_dim;
    \\    uint max_pos;
    \\};
    \\
    \\struct RaggedAttnParams {
    \\    uint t_total;
    \\    uint n_seqs;
    \\    uint n_heads;
    \\    uint head_dim;
    \\    float scale;
    \\    uint _pad;
    \\};
    \\
    \\kernel void gguf_rope_ragged(
    \\    device float*       q         [[buffer(0)]],
    \\    device float*       k         [[buffer(1)]],
    \\    device const float* cos_buf   [[buffer(2)]],
    \\    device const float* sin_buf   [[buffer(3)]],
    \\    device const uint*  token_pos [[buffer(4)]],
    \\    constant RaggedRopeParams& p  [[buffer(5)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint t = tgid.x;
    \\    uint h = tgid.y;
    \\    if (t >= p.t_total || h >= p.n_heads) return;
    \\    uint pos = token_pos[t];
    \\    if (pos >= p.max_pos) return;
    \\    uint hd = p.head_dim;
    \\    uint half_d = hd >> 1u;
    \\    ulong off = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
    \\    device float* qh = q + off;
    \\    device float* kh = k + off;
    \\    device const float* cos_r = cos_buf + ulong(pos) * ulong(half_d);
    \\    device const float* sin_r = sin_buf + ulong(pos) * ulong(half_d);
    \\    for (uint i = lane; i < half_d; i += 32u) {
    \\        float c = cos_r[i];
    \\        float s = sin_r[i];
    \\        float q0 = qh[i];
    \\        float q1 = qh[i + half_d];
    \\        qh[i]          = q0 * c - q1 * s;
    \\        qh[i + half_d] = q0 * s + q1 * c;
    \\        float k0 = kh[i];
    \\        float k1 = kh[i + half_d];
    \\        kh[i]          = k0 * c - k1 * s;
    \\        kh[i + half_d] = k0 * s + k1 * c;
    \\    }
    \\}
    \\
    \\kernel void gguf_bidir_attn_ragged(
    \\    device const float* q            [[buffer(0)]],
    \\    device const float* k            [[buffer(1)]],
    \\    device const float* v            [[buffer(2)]],
    \\    device float*       out          [[buffer(3)]],
    \\    device const uint*  token_seq_id [[buffer(4)]],
    \\    device const uint*  seq_offsets  [[buffer(5)]],
    \\    device const uint*  seq_lens     [[buffer(6)]],
    \\    constant RaggedAttnParams& p     [[buffer(7)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint  lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint tq = tgid.x;
    \\    uint h  = tgid.y;
    \\    if (tq >= p.t_total || h >= p.n_heads) return;
    \\
    \\    uint b = token_seq_id[tq];
    \\    if (b >= p.n_seqs) return;
    \\    ulong start = ulong(seq_offsets[b]);
    \\    ulong len   = ulong(seq_lens[b]);
    \\    ulong end   = start + len;
    \\    if (len == 0ul || end > ulong(p.t_total)) return;
    \\
    \\    uint hd = p.head_dim;
    \\    ulong d_model = ulong(p.n_heads) * ulong(hd);
    \\    ulong h_off = ulong(h) * ulong(hd);
    \\    device const float* q_row = q + ulong(tq) * d_model + h_off;
    \\
    \\    float q_reg[8];
    \\    float o_reg[8];
    \\    uint n_chunks = (hd + 31u) >> 5u;
    \\    for (uint c = 0u; c < n_chunks; ++c) {
    \\        uint idx = lane + (c << 5u);
    \\        q_reg[c] = (idx < hd) ? q_row[idx] : 0.0f;
    \\        o_reg[c] = 0.0f;
    \\    }
    \\
    \\    float m = -INFINITY;
    \\    float l = 0.0f;
    \\    for (ulong tk = start; tk < end; ++tk) {
    \\        ulong tk_off = tk * d_model + h_off;
    \\        device const float* k_row = k + tk_off;
    \\        device const float* v_row = v + tk_off;
    \\        float dot_val = 0.0f;
    \\        for (uint c = 0u; c < n_chunks; ++c) {
    \\            uint idx = lane + (c << 5u);
    \\            if (idx < hd) dot_val = fma(q_reg[c], k_row[idx], dot_val);
    \\        }
    \\        float s = simd_sum(dot_val) * p.scale;
    \\        float m_new = max(m, s);
    \\        float alpha = (tk == start) ? 0.0f : exp(m - m_new);
    \\        float prob  = exp(s - m_new);
    \\        l = fma(l, alpha, prob);
    \\        m = m_new;
    \\        for (uint c = 0u; c < n_chunks; ++c) {
    \\            uint idx = lane + (c << 5u);
    \\            float vv = (idx < hd) ? v_row[idx] : 0.0f;
    \\            o_reg[c] = fma(prob, vv, o_reg[c] * alpha);
    \\        }
    \\    }
    \\
    \\    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    \\    device float* o_row = out + ulong(tq) * d_model + h_off;
    \\    for (uint c = 0u; c < n_chunks; ++c) {
    \\        uint idx = lane + (c << 5u);
    \\        if (idx < hd) o_row[idx] = o_reg[c] * inv_l;
    \\    }
    \\}
    \\
;

const SpinLock = struct {
    state: std.atomic.Value(u8) = .init(0),

    fn lock(self: *SpinLock) void {
        while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *SpinLock) void {
        self.state.store(0, .release);
    }
};

const ObjCRuntime = struct {
    const Id = *anyopaque;
    const Sel = *anyopaque;

    const SelRegisterNameFn = *const fn ([*:0]const u8) callconv(.c) Sel;
    const ObjcGetClassFn = *const fn ([*:0]const u8) callconv(.c) ?Id;
    const AutoreleasePushFn = *const fn () callconv(.c) *anyopaque;
    const AutoreleasePopFn = *const fn (*anyopaque) callconv(.c) void;
    const CreateSystemDefaultDeviceFn = *const fn () callconv(.c) ?Id;

    libobjc: std.DynLib,
    foundation_lib: std.DynLib,
    metal_lib: std.DynLib,

    objc_msgSend: *const anyopaque,
    autoreleasePoolPush: AutoreleasePushFn,
    autoreleasePoolPop: AutoreleasePopFn,
    mtlCreateSystemDefaultDevice: CreateSystemDefaultDeviceFn,

    sel_release: Sel,
    sel_alloc: Sel,
    sel_initWithBytesLengthEncoding: Sel,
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

    fn load() ?ObjCRuntime {
        var libobjc = std.DynLib.open("/usr/lib/libobjc.A.dylib") catch return null;
        errdefer libobjc.close();

        var foundation_lib = std.DynLib.open("/System/Library/Frameworks/Foundation.framework/Foundation") catch return null;
        errdefer foundation_lib.close();

        var metal_lib = std.DynLib.open("/System/Library/Frameworks/Metal.framework/Metal") catch return null;
        errdefer metal_lib.close();

        const sel_reg = libobjc.lookup(SelRegisterNameFn, "sel_registerName") orelse return null;
        const get_cls = libobjc.lookup(ObjcGetClassFn, "objc_getClass") orelse return null;
        const msg_send = libobjc.lookup(*const anyopaque, "objc_msgSend") orelse return null;
        const pool_push = libobjc.lookup(AutoreleasePushFn, "objc_autoreleasePoolPush") orelse return null;
        const pool_pop = libobjc.lookup(AutoreleasePopFn, "objc_autoreleasePoolPop") orelse return null;
        const create_dev = metal_lib.lookup(CreateSystemDefaultDeviceFn, "MTLCreateSystemDefaultDevice") orelse return null;
        const nsstring_class = get_cls("NSString") orelse return null;

        return .{
            .libobjc = libobjc,
            .foundation_lib = foundation_lib,
            .metal_lib = metal_lib,
            .objc_msgSend = msg_send,
            .autoreleasePoolPush = pool_push,
            .autoreleasePoolPop = pool_pop,
            .mtlCreateSystemDefaultDevice = create_dev,
            .sel_release = sel_reg("release"),
            .sel_alloc = sel_reg("alloc"),
            .sel_initWithBytesLengthEncoding = sel_reg("initWithBytes:length:encoding:"),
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

const WeightCacheEntry = struct {
    aligned_addr: usize = 0,
    aligned_len: usize = 0,
    buf: ?*anyopaque = null,
};

const MmapRegionEntry = struct {
    base_addr: usize = 0,
    end_addr: usize = 0,
    buf: ?*anyopaque = null,
};

const WEIGHT_CACHE_SIZE: usize = 2048;
const MAX_MMAP_REGIONS: usize = 64;

fn isCpuForcedByEnv() bool {
    var sys_lib = std.DynLib.open("/usr/lib/libSystem.B.dylib") catch return false;
    defer sys_lib.close();
    const GetenvFn = *const fn ([*:0]const u8) callconv(.c) ?[*:0]const u8;
    const getenv_fn = sys_lib.lookup(GetenvFn, "getenv") orelse return false;
    const val = getenv_fn("Z_INFER_CPU") orelse return false;
    return val[0] == '1' and val[1] == 0;
}

const MetalGgufMacos = struct {
    objc: ObjCRuntime,
    device: *anyopaque,
    command_queue: *anyopaque,
    library: *anyopaque,
    pipeline_q8_0_gemm: *anyopaque,
    pipeline_q5_0_gemm: *anyopaque,
    pipeline_q4_0_gemm: *anyopaque,
    pipeline_f16_gemm: *anyopaque,
    pipeline_q8_0_mv: *anyopaque,
    pipeline_q5_0_mv: *anyopaque,
    pipeline_q4_0_mv: *anyopaque,
    pipeline_q8_0_mv_b: *anyopaque,
    pipeline_q5_0_mv_b: *anyopaque,
    pipeline_q4_0_mv_b: *anyopaque,
    pipeline_f16_mv: *anyopaque,
    pipeline_rmsnorm: *anyopaque,
    pipeline_layernorm: *anyopaque,
    pipeline_swiglu: *anyopaque,
    pipeline_geglu: *anyopaque,
    pipeline_scale: *anyopaque,
    pipeline_gemma4_qkv: *anyopaque,
    pipeline_gemma4_attn: *anyopaque,
    pipeline_gelu: *anyopaque,
    pipeline_axpy: *anyopaque,
    pipeline_qknorm_rope: *anyopaque,
    pipeline_bidir_attn: *anyopaque,
    pipeline_glu: *anyopaque,
    pipeline_dwconv_bn_silu: *anyopaque,
    pipeline_conv2d_c1: *anyopaque,
    pipeline_conv2d_sg: *anyopaque,
    pipeline_qknorm_rope_kv: *anyopaque,
    pipeline_gqa_decode_attn: *anyopaque,
    pipeline_argmax: *anyopaque,
    pipeline_rope_ragged: *anyopaque,
    pipeline_bidir_attn_ragged: *anyopaque,

    spin_lock: SpinLock = .{},

    // Reusable shared scratch buffers for x, y, bias, and fused encoder workspace/params
    x_buf: ?*anyopaque = null,
    x_cap: usize = 0,
    y_buf: ?*anyopaque = null,
    y_cap: usize = 0,
    bias_buf: ?*anyopaque = null,
    bias_cap: usize = 0,
    workspace_buf: ?*anyopaque = null,
    workspace_cap: usize = 0,
    params_buf: ?*anyopaque = null,
    params_cap: usize = 0,

    // Registered large mmap regions (1 MTLBuffer for an entire GGUF file -> eliminates 500+ IOKit traps)
    regions: [MAX_MMAP_REGIONS]MmapRegionEntry = @splat(.{}),

    // Bounded ring cache for zero-copy page-aligned weight buffers (2048 entries covers 48-layer Cohere + Qwen3)
    weight_cache: [WEIGHT_CACHE_SIZE]WeightCacheEntry = @splat(.{}),
    weight_cache_used: usize = 0,
    weight_cache_next: usize = 0,

    fn makePipeline(objc: *const ObjCRuntime, device: *anyopaque, library: *anyopaque, name: [*:0]const u8) ?*anyopaque {
        const fn_name = objc.nsString(name) orelse return null;
        const func = objc.msgSendId1(library, objc.sel_newFunctionWithName, fn_name) orelse return null;
        defer objc.release(func);

        const newPipeFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, *?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(objc.objc_msgSend));
        var err_obj: ?*anyopaque = null;
        return newPipeFn(device, objc.sel_newComputePipelineStateWithFunction, func, &err_obj);
    }

    fn init() ?MetalGgufMacos {
        if (isCpuForcedByEnv()) return null;

        var objc = ObjCRuntime.load() orelse return null;
        errdefer objc.close();

        const pool = objc.autoreleasePoolPush();
        defer objc.autoreleasePoolPop(pool);

        const device = objc.mtlCreateSystemDefaultDevice() orelse return null;
        errdefer objc.release(device);

        const command_queue = objc.msgSendId(device, objc.sel_newCommandQueue) orelse return null;
        errdefer objc.release(command_queue);

        const src_ns = objc.nsString(msl_source.ptr) orelse return null;
        var err_obj: ?*anyopaque = null;
        const newLibFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, ?*anyopaque, *?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(objc.objc_msgSend));
        const library = newLibFn(device, objc.sel_newLibraryWithSource, src_ns, null, &err_obj) orelse return null;
        errdefer objc.release(library);

        const pipeline_q8_0_gemm = makePipeline(&objc, device, library, "gguf_q8_0_gemm_sg") orelse return null;
        errdefer objc.release(pipeline_q8_0_gemm);

        const pipeline_q5_0_gemm = makePipeline(&objc, device, library, "gguf_q5_0_gemm_sg") orelse return null;
        errdefer objc.release(pipeline_q5_0_gemm);

        const pipeline_q4_0_gemm = makePipeline(&objc, device, library, "gguf_q4_0_gemm_sg") orelse return null;
        errdefer objc.release(pipeline_q4_0_gemm);

        const pipeline_f16_gemm = makePipeline(&objc, device, library, "gguf_f16_gemm_sg") orelse return null;
        errdefer objc.release(pipeline_f16_gemm);

        const pipeline_q8_0_mv = makePipeline(&objc, device, library, "gguf_q8_0_matvec") orelse return null;
        errdefer objc.release(pipeline_q8_0_mv);

        const pipeline_q5_0_mv = makePipeline(&objc, device, library, "gguf_q5_0_matvec") orelse return null;
        errdefer objc.release(pipeline_q5_0_mv);

        const pipeline_q4_0_mv = makePipeline(&objc, device, library, "gguf_q4_0_matvec") orelse return null;
        errdefer objc.release(pipeline_q4_0_mv);

        const pipeline_q8_0_mv_b = makePipeline(&objc, device, library, "gguf_q8_0_matvec_b") orelse return null;
        errdefer objc.release(pipeline_q8_0_mv_b);

        const pipeline_q5_0_mv_b = makePipeline(&objc, device, library, "gguf_q5_0_matvec_b") orelse return null;
        errdefer objc.release(pipeline_q5_0_mv_b);

        const pipeline_q4_0_mv_b = makePipeline(&objc, device, library, "gguf_q4_0_matvec_b") orelse return null;
        errdefer objc.release(pipeline_q4_0_mv_b);

        const pipeline_f16_mv = makePipeline(&objc, device, library, "gguf_f16_matvec") orelse return null;
        errdefer objc.release(pipeline_f16_mv);

        const pipeline_rmsnorm = makePipeline(&objc, device, library, "gguf_rmsnorm_rows") orelse return null;
        errdefer objc.release(pipeline_rmsnorm);

        const pipeline_layernorm = makePipeline(&objc, device, library, "gguf_layernorm_rows") orelse return null;
        errdefer objc.release(pipeline_layernorm);

        const pipeline_swiglu = makePipeline(&objc, device, library, "gguf_swiglu_inplace") orelse return null;
        errdefer objc.release(pipeline_swiglu);
        const pipeline_geglu = makePipeline(&objc, device, library, "gguf_geglu_inplace") orelse return null;
        errdefer objc.release(pipeline_geglu);
        const pipeline_scale = makePipeline(&objc, device, library, "gguf_scale_inplace") orelse return null;
        errdefer objc.release(pipeline_scale);
        const pipeline_gemma4_qkv = makePipeline(&objc, device, library, "gguf_gemma4_qkv_rope_kv") orelse return null;
        errdefer objc.release(pipeline_gemma4_qkv);
        const pipeline_gemma4_attn = makePipeline(&objc, device, library, "gguf_gemma4_decode_attn") orelse return null;
        errdefer objc.release(pipeline_gemma4_attn);

        const pipeline_gelu = makePipeline(&objc, device, library, "gguf_gelu_exact_inplace") orelse return null;
        errdefer objc.release(pipeline_gelu);

        const pipeline_axpy = makePipeline(&objc, device, library, "gguf_axpy_inplace") orelse return null;
        errdefer objc.release(pipeline_axpy);

        const pipeline_qknorm_rope = makePipeline(&objc, device, library, "gguf_qknorm_rope") orelse return null;
        errdefer objc.release(pipeline_qknorm_rope);

        const pipeline_bidir_attn = makePipeline(&objc, device, library, "gguf_bidir_attn") orelse return null;
        errdefer objc.release(pipeline_bidir_attn);

        const pipeline_glu = makePipeline(&objc, device, library, "gguf_glu") orelse return null;
        errdefer objc.release(pipeline_glu);

        const pipeline_dwconv_bn_silu = makePipeline(&objc, device, library, "gguf_dwconv1d_bn_silu") orelse return null;
        errdefer objc.release(pipeline_dwconv_bn_silu);

        const pipeline_conv2d_c1 = makePipeline(&objc, device, library, "gguf_conv2d_3x3_s2_c1_gelu") orelse return null;
        errdefer objc.release(pipeline_conv2d_c1);

        const pipeline_conv2d_sg = makePipeline(&objc, device, library, "gguf_conv2d_3x3_s2_gelu") orelse return null;
        errdefer objc.release(pipeline_conv2d_sg);

        const pipeline_qknorm_rope_kv = makePipeline(&objc, device, library, "gguf_qknorm_rope_kv_write") orelse return null;
        errdefer objc.release(pipeline_qknorm_rope_kv);

        const pipeline_gqa_decode_attn = makePipeline(&objc, device, library, "gguf_gqa_decode_attn") orelse return null;
        errdefer objc.release(pipeline_gqa_decode_attn);

        const pipeline_argmax = makePipeline(&objc, device, library, "gguf_argmax_reduce") orelse return null;
        errdefer objc.release(pipeline_argmax);

        const pipeline_rope_ragged = makePipeline(&objc, device, library, "gguf_rope_ragged") orelse return null;
        errdefer objc.release(pipeline_rope_ragged);

        const pipeline_bidir_attn_ragged = makePipeline(&objc, device, library, "gguf_bidir_attn_ragged") orelse return null;
        errdefer objc.release(pipeline_bidir_attn_ragged);

        return .{
            .objc = objc,
            .device = device,
            .command_queue = command_queue,
            .library = library,
            .pipeline_q8_0_gemm = pipeline_q8_0_gemm,
            .pipeline_q5_0_gemm = pipeline_q5_0_gemm,
            .pipeline_q4_0_gemm = pipeline_q4_0_gemm,
            .pipeline_f16_gemm = pipeline_f16_gemm,
            .pipeline_q8_0_mv = pipeline_q8_0_mv,
            .pipeline_q5_0_mv = pipeline_q5_0_mv,
            .pipeline_q4_0_mv = pipeline_q4_0_mv,
            .pipeline_q8_0_mv_b = pipeline_q8_0_mv_b,
            .pipeline_q5_0_mv_b = pipeline_q5_0_mv_b,
            .pipeline_q4_0_mv_b = pipeline_q4_0_mv_b,
            .pipeline_f16_mv = pipeline_f16_mv,
            .pipeline_rmsnorm = pipeline_rmsnorm,
            .pipeline_layernorm = pipeline_layernorm,
            .pipeline_swiglu = pipeline_swiglu,
            .pipeline_geglu = pipeline_geglu,
            .pipeline_scale = pipeline_scale,
            .pipeline_gemma4_qkv = pipeline_gemma4_qkv,
            .pipeline_gemma4_attn = pipeline_gemma4_attn,
            .pipeline_gelu = pipeline_gelu,
            .pipeline_axpy = pipeline_axpy,
            .pipeline_qknorm_rope = pipeline_qknorm_rope,
            .pipeline_bidir_attn = pipeline_bidir_attn,
            .pipeline_glu = pipeline_glu,
            .pipeline_dwconv_bn_silu = pipeline_dwconv_bn_silu,
            .pipeline_conv2d_c1 = pipeline_conv2d_c1,
            .pipeline_conv2d_sg = pipeline_conv2d_sg,
            .pipeline_qknorm_rope_kv = pipeline_qknorm_rope_kv,
            .pipeline_gqa_decode_attn = pipeline_gqa_decode_attn,
            .pipeline_argmax = pipeline_argmax,
            .pipeline_rope_ragged = pipeline_rope_ragged,
            .pipeline_bidir_attn_ragged = pipeline_bidir_attn_ragged,
        };
    }

    pub fn lock(self: *MetalGgufMacos) void {
        self.spin_lock.lock();
    }

    pub fn unlock(self: *MetalGgufMacos) void {
        self.spin_lock.unlock();
    }

    pub fn getDevice(self: *const MetalGgufMacos) ?*anyopaque {
        return self.device;
    }

    pub fn getCommandQueue(self: *const MetalGgufMacos) ?*anyopaque {
        return self.command_queue;
    }

    pub fn getCoreLibrary(self: *const MetalGgufMacos) ?*anyopaque {
        return self.library;
    }

    pub fn releaseObject(self: *const MetalGgufMacos, obj: *anyopaque) void {
        self.objc.release(obj);
    }

    pub fn autoreleasePoolPush(self: *const MetalGgufMacos) ?*anyopaque {
        return self.objc.autoreleasePoolPush();
    }

    pub fn autoreleasePoolPop(self: *const MetalGgufMacos, pool: ?*anyopaque) void {
        if (pool) |p| self.objc.autoreleasePoolPop(p);
    }

    pub fn compileLibraryFromSource(self: *const MetalGgufMacos, source: []const u8) ?*anyopaque {
        if (source.len == 0) return null;
        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const alloc_ns = self.objc.msgSendId(self.objc.nsstring_class, self.objc.sel_alloc) orelse return null;
        const initFn: *const fn (ObjCRuntime.Id, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) ?ObjCRuntime.Id =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        // NSUTF8StringEncoding = 4
        const src_ns = initFn(alloc_ns, self.objc.sel_initWithBytesLengthEncoding, source.ptr, source.len, 4) orelse return null;
        defer self.objc.release(src_ns);

        var err_obj: ?*anyopaque = null;
        const newLibFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, ?*anyopaque, *?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return newLibFn(self.device, self.objc.sel_newLibraryWithSource, src_ns, null, &err_obj);
    }

    pub fn makeComputePipeline(self: *const MetalGgufMacos, lib: *anyopaque, name: [:0]const u8) ?*anyopaque {
        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);
        return makePipeline(&self.objc, self.device, lib, name.ptr);
    }

    pub fn newBufferShared(self: *const MetalGgufMacos, len: usize) ?*anyopaque {
        return self.createSharedBuffer(len);
    }

    /// Acquire a Metal buffer + byte offset for `w` backed by a registered mmap region
    /// or a temporary shared copy.
    ///
    /// SAFETY CONTRACT:
    /// - Caller MUST hold `self.lock()` across acquisition and until the GPU command buffer
    ///   using the returned handle has completed (or until `releaseObject` if `owned_temp`).
    /// - If `owned_temp == true`, caller MUST release `buf` via `self.releaseObject(handle.buf)`
    ///   after GPU work completes.
    /// - NEVER cache the returned `MTLBuffer` outside the lifetime of the owning `GenericGguf`
    ///   (and never across `unregisterRegion` / `munmap`).
    pub fn acquireWeightBufferLocked(self: *MetalGgufMacos, w: WeightDesc) ?WeightBufferHandle {
        if ((w.kind == .q8_0 or w.kind == .q5_0 or w.kind == .q4_0) and (w.in_dim % 32 != 0)) return null;
        const wb = self.acquireWeightBuffer(w.ptr, w.byteSize()) orelse return null;
        return .{
            .buf = wb.buf,
            .offset = wb.offset,
            .owned_temp = wb.owned_temp,
        };
    }

    pub fn newCommandBuffer(self: *const MetalGgufMacos) ?*anyopaque {
        return self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer);
    }

    pub fn newComputeEncoder(self: *const MetalGgufMacos, cmd_buf: *anyopaque) ?*anyopaque {
        return self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder);
    }

    pub fn setComputePipeline(self: *const MetalGgufMacos, encoder: *anyopaque, pipeline: *anyopaque) void {
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, pipeline);
    }

    pub fn setEncoderBuffer(self: *const MetalGgufMacos, encoder: *anyopaque, buf: *anyopaque, offset: usize, index: usize) void {
        self.setBuf(encoder, buf, offset, index);
    }

    pub fn setEncoderBytes(self: *const MetalGgufMacos, encoder: *anyopaque, ptr: *const anyopaque, len: usize, index: usize) void {
        self.setBytes(encoder, ptr, len, index);
    }

    pub fn dispatchEncoderThreadgroups(
        self: *const MetalGgufMacos,
        encoder: *anyopaque,
        grid_w: usize,
        grid_h: usize,
        grid_d: usize,
        tg_w: usize,
        tg_h: usize,
        tg_d: usize,
    ) void {
        self.dispatchTG(
            encoder,
            .{ .width = grid_w, .height = grid_h, .depth = grid_d },
            .{ .width = tg_w, .height = tg_h, .depth = tg_d },
        );
    }

    pub fn endComputeEncoding(self: *const MetalGgufMacos, encoder: *anyopaque) void {
        self.objc.msgSendVoid(encoder, self.objc.sel_endEncoding);
    }

    pub fn commitCommandBuffer(self: *const MetalGgufMacos, cmd_buf: *anyopaque) void {
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
    }

    pub fn waitUntilCompleted(self: *const MetalGgufMacos, cmd_buf: *anyopaque) void {
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);
    }

    fn createSharedBuffer(self: *const MetalGgufMacos, len: usize) ?*anyopaque {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, usize, usize) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return f(self.device, self.objc.sel_newBufferWithLength, @max(len, 16), MTLResourceStorageModeShared);
    }

    fn createSharedBufferWithBytes(self: *const MetalGgufMacos, ptr: *const anyopaque, len: usize) ?*anyopaque {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return f(self.device, self.objc.sel_newBufferWithBytes, ptr, len, MTLResourceStorageModeShared);
    }

    fn createSharedBufferNoCopy(self: *const MetalGgufMacos, ptr: *anyopaque, len: usize) ?*anyopaque {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize, ?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return f(self.device, self.objc.sel_newBufferWithBytesNoCopy, ptr, len, MTLResourceStorageModeShared, null);
    }

    pub fn bufferContents(self: *const MetalGgufMacos, buf: *anyopaque) ?[*]u8 {
        const raw = self.objc.msgSendId(buf, self.objc.sel_contents) orelse return null;
        return @ptrCast(raw);
    }

    fn ensureScratch(self: *MetalGgufMacos, buf_slot: *?*anyopaque, cap_slot: *usize, needed_bytes: usize) ?*anyopaque {
        const min_bytes = @max(needed_bytes, 64);
        if (buf_slot.*) |b| {
            if (cap_slot.* >= min_bytes) return b;
            self.objc.release(b);
            buf_slot.* = null;
            cap_slot.* = 0;
        }
        const alloc_bytes = std.mem.alignForward(usize, min_bytes, 4096);
        const new_buf = self.createSharedBuffer(alloc_bytes) orelse return null;
        buf_slot.* = new_buf;
        cap_slot.* = alloc_bytes;
        return new_buf;
    }

    const WeightBuf = struct {
        buf: *anyopaque,
        offset: usize,
        owned_temp: bool,
    };

    pub fn registerRegion(self: *MetalGgufMacos, base_ptr: *const anyopaque, byte_len: usize) void {
        if (byte_len < PAGE_SIZE) return;
        const addr = @intFromPtr(base_ptr);
        if ((addr & (PAGE_SIZE - 1)) != 0) return;
        // Align up to page boundary (file-backed mmap maps the trailing partial page as zero-filled)
        const aligned_len = std.mem.alignForward(usize, byte_len, PAGE_SIZE);

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        // Avoid duplicate registration
        for (&self.regions) |*r| {
            if (r.buf != null and r.base_addr == addr and r.end_addr >= addr + byte_len) return;
        }

        // Try registering the whole mmap as a single NoCopy buffer; if rejected (e.g. > maxBufferLength),
        // split into 512 MB page-aligned chunks (boundary-straddling tensors fall back to weight_cache).
        const max_chunk: usize = 512 * 1024 * 1024;
        if (self.createSharedBufferNoCopy(@ptrFromInt(addr), aligned_len)) |b| {
            for (&self.regions) |*r| {
                if (r.buf == null) {
                    r.* = .{ .base_addr = addr, .end_addr = addr + aligned_len, .buf = b };
                    return;
                }
            }
            self.objc.release(b);
            return;
        }

        var off: usize = 0;
        while (off < aligned_len) {
            const chunk_len = @min(max_chunk, aligned_len - off);
            const chunk_addr = addr + off;
            if (self.createSharedBufferNoCopy(@ptrFromInt(chunk_addr), chunk_len)) |b| {
                var stored = false;
                for (&self.regions) |*r| {
                    if (r.buf == null) {
                        r.* = .{ .base_addr = chunk_addr, .end_addr = chunk_addr + chunk_len, .buf = b };
                        stored = true;
                        break;
                    }
                }
                if (!stored) self.objc.release(b);
            }
            off += chunk_len;
        }
    }

    pub fn unregisterRegion(self: *MetalGgufMacos, base_ptr: *const anyopaque, byte_len: usize) void {
        const addr = @intFromPtr(base_ptr);
        const end = addr + std.mem.alignForward(usize, byte_len, PAGE_SIZE);

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        for (&self.regions) |*r| {
            if (r.buf) |b| {
                if (r.base_addr >= addr and r.end_addr <= end) {
                    self.objc.release(b);
                    r.* = .{};
                }
            }
        }
        // Also evict any per-tensor weight_cache entries inside the unmapped range
        for (self.weight_cache[0..self.weight_cache_used]) |*entry| {
            if (entry.buf) |b| {
                const e_end = entry.aligned_addr + entry.aligned_len;
                if (entry.aligned_addr < end and e_end > addr) {
                    self.objc.release(b);
                    entry.* = .{};
                }
            }
        }
    }

    fn isCoveredByRegions(self: *const MetalGgufMacos, addr: usize, end: usize) bool {
        var cur = addr;
        while (cur < end) {
            var advanced = false;
            for (&self.regions) |*r| {
                if (r.buf != null and cur >= r.base_addr and cur < r.end_addr) {
                    cur = r.end_addr;
                    advanced = true;
                    break;
                }
            }
            if (!advanced) return false;
        }
        return true;
    }

    fn acquireWeightBuffer(self: *MetalGgufMacos, ptr: *const anyopaque, byte_len: usize) ?WeightBuf {
        if (byte_len == 0) return null;
        const addr = @intFromPtr(ptr);
        const end = std.math.add(usize, addr, byte_len) catch return null;

        // Fast O(1) path: check whole-file registered mmap regions first (0 IOKit traps!)
        for (&self.regions) |*r| {
            if (r.buf) |b| {
                if (addr >= r.base_addr and end <= r.end_addr) {
                    return .{ .buf = b, .offset = addr - r.base_addr, .owned_temp = false };
                }
            }
        }

        // Only cache page-aligned NoCopy buffers in `weight_cache` when the range is backed by
        // registered mmap regions (e.g. a tensor straddling two 512 MB chunks of a large GGUF),
        // because `unregisterRegion` is guaranteed to evict them before `munmap`.
        // Unregistered heap/test buffers must NEVER enter `weight_cache`: freeing & re-mmapping
        // at the same virtual address would hit a stale MTLBuffer pinned to old physical pages.
        if (self.isCoveredByRegions(addr, end)) {
            const aligned_addr = addr & ~(@as(usize, PAGE_SIZE - 1));
            const offset = addr - aligned_addr;
            const aligned_len = std.mem.alignForward(usize, offset + byte_len, PAGE_SIZE);

            for (self.weight_cache[0..self.weight_cache_used]) |*entry| {
                if (entry.buf) |b| {
                    if (entry.aligned_addr == aligned_addr and entry.aligned_len == aligned_len) {
                        return .{ .buf = b, .offset = offset, .owned_temp = false };
                    }
                }
            }

            const aligned_ptr: *anyopaque = @ptrFromInt(aligned_addr);
            if (self.createSharedBufferNoCopy(aligned_ptr, aligned_len)) |b| {
                const slot = &self.weight_cache[self.weight_cache_next];
                if (slot.buf) |old| self.objc.release(old);
                slot.* = .{
                    .aligned_addr = aligned_addr,
                    .aligned_len = aligned_len,
                    .buf = b,
                };
                self.weight_cache_next = (self.weight_cache_next + 1) % WEIGHT_CACHE_SIZE;
                if (self.weight_cache_used < WEIGHT_CACHE_SIZE) self.weight_cache_used += 1;
                return .{ .buf = b, .offset = offset, .owned_temp = false };
            }
        }

        // Fallback for unregistered memory (or if NoCopy is rejected): temporary shared buffer
        // released immediately after waitUntilCompleted.
        const tmp = self.createSharedBufferWithBytes(ptr, byte_len) orelse return null;
        return .{ .buf = tmp, .offset = 0, .owned_temp = true };
    }

    fn dispatchMatMul(
        self: *MetalGgufMacos,
        pipeline_gemm: *anyopaque,
        pipeline_mv: *anyopaque,
        pipeline_mv_b: ?*anyopaque,
        force_mv_b: bool,
        w_ptr: *const anyopaque,
        w_bytes: usize,
        y: []f32,
        x: []const f32,
        out_dim: usize,
        in_dim: usize,
        n_tokens: usize,
        bias: ?[]const f32,
    ) bool {
        if (n_tokens == 0 or out_dim == 0 or in_dim == 0) return true;
        if (out_dim > std.math.maxInt(u32) or in_dim > std.math.maxInt(u32) or n_tokens > std.math.maxInt(u32)) return false;

        const x_elems = n_tokens * in_dim;
        const y_elems = n_tokens * out_dim;
        if (x.len < x_elems or y.len < y_elems) return false;
        if (bias) |b| {
            if (b.len < out_dim) return false;
        }

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const w_buf = self.acquireWeightBuffer(w_ptr, w_bytes) orelse return false;
        defer if (w_buf.owned_temp) self.objc.release(w_buf.buf);

        const x_bytes = x_elems * @sizeOf(f32);
        const y_bytes = y_elems * @sizeOf(f32);
        const bias_bytes = out_dim * @sizeOf(f32);

        const x_buf = self.ensureScratch(&self.x_buf, &self.x_cap, x_bytes) orelse return false;
        const y_buf = self.ensureScratch(&self.y_buf, &self.y_cap, y_bytes) orelse return false;
        const bias_buf = self.ensureScratch(&self.bias_buf, &self.bias_cap, bias_bytes) orelse return false;

        const x_dst_raw = self.bufferContents(x_buf) orelse return false;
        const y_src_raw = self.bufferContents(y_buf) orelse return false;
        @memcpy(x_dst_raw[0..x_bytes], std.mem.sliceAsBytes(x[0..x_elems]));

        if (bias) |b| {
            const b_dst_raw = self.bufferContents(bias_buf) orelse return false;
            @memcpy(b_dst_raw[0..bias_bytes], std.mem.sliceAsBytes(b[0..out_dim]));
        }

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
        const encoder = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

        const use_mv_b = (pipeline_mv_b != null) and (force_mv_b or (n_tokens >= 2 and n_tokens <= 8));
        const use_gemm = !use_mv_b and ((pipeline_mv_b != null and n_tokens > 8) or (pipeline_mv_b == null and n_tokens >= 8));
        const pipeline = if (use_mv_b) pipeline_mv_b.? else if (use_gemm) pipeline_gemm else pipeline_mv;
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, pipeline);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf.buf, w_buf.offset, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, x_buf, 0, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, y_buf, 0, 2);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, bias_buf, 0, 3);

        const params = GgufMatMulParams{
            .out_dim = @intCast(out_dim),
            .in_dim = @intCast(in_dim),
            .n_tokens = @intCast(n_tokens),
            .has_bias = if (bias != null) 1 else 0,
        };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(GgufMatMulParams), 4);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        if (use_mv_b) {
            dispatchFn(
                encoder,
                self.objc.sel_dispatchThreadgroups,
                .{ .width = (out_dim + 7) / 8, .height = 1, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );
        } else if (use_gemm) {
            dispatchFn(
                encoder,
                self.objc.sel_dispatchThreadgroups,
                .{ .width = (out_dim + 63) / 64, .height = (n_tokens + 63) / 64, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );
        } else {
            dispatchFn(
                encoder,
                self.objc.sel_dispatchThreadgroups,
                .{ .width = (out_dim + 7) / 8, .height = n_tokens, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );
        }

        self.objc.msgSendVoid(encoder, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        @memcpy(std.mem.sliceAsBytes(y[0..y_elems]), y_src_raw[0..y_bytes]);
        return true;
    }

    pub fn matMulQ8_0(
        self: *MetalGgufMacos,
        y: []f32,
        w: [*]align(1) const gguf.BlockQ8_0,
        x: []const f32,
        out_dim: usize,
        in_dim: usize,
        n_tokens: usize,
        bias: ?[]const f32,
    ) bool {
        if (in_dim % 32 != 0) return false;
        const w_bytes = out_dim * (in_dim / 32) * @sizeOf(gguf.BlockQ8_0);
        return self.dispatchMatMul(self.pipeline_q8_0_gemm, self.pipeline_q8_0_mv, self.pipeline_q8_0_mv_b, false, @ptrCast(w), w_bytes, y, x, out_dim, in_dim, n_tokens, bias);
    }

    pub fn matMulQ5_0(
        self: *MetalGgufMacos,
        y: []f32,
        w: [*]align(1) const gguf.BlockQ5_0,
        x: []const f32,
        out_dim: usize,
        in_dim: usize,
        n_tokens: usize,
        bias: ?[]const f32,
    ) bool {
        if (in_dim % 32 != 0) return false;
        const w_bytes = out_dim * (in_dim / 32) * @sizeOf(gguf.BlockQ5_0);
        return self.dispatchMatMul(self.pipeline_q5_0_gemm, self.pipeline_q5_0_mv, self.pipeline_q5_0_mv_b, false, @ptrCast(w), w_bytes, y, x, out_dim, in_dim, n_tokens, bias);
    }

    pub fn matMulQ4_0(
        self: *MetalGgufMacos,
        y: []f32,
        w: [*]align(1) const gguf.BlockQ4_0,
        x: []const f32,
        out_dim: usize,
        in_dim: usize,
        n_tokens: usize,
        bias: ?[]const f32,
    ) bool {
        if (in_dim % 32 != 0) return false;
        const w_bytes = out_dim * (in_dim / 32) * @sizeOf(gguf.BlockQ4_0);
        return self.dispatchMatMul(self.pipeline_q4_0_gemm, self.pipeline_q4_0_mv, self.pipeline_q4_0_mv_b, false, @ptrCast(w), w_bytes, y, x, out_dim, in_dim, n_tokens, bias);
    }

    pub fn matMulF16(
        self: *MetalGgufMacos,
        y: []f32,
        w: [*]align(1) const f16,
        x: []const f32,
        out_dim: usize,
        in_dim: usize,
        n_tokens: usize,
        bias: ?[]const f32,
    ) bool {
        const w_bytes = out_dim * in_dim * @sizeOf(f16);
        return self.dispatchMatMul(self.pipeline_f16_gemm, self.pipeline_f16_mv, null, false, @ptrCast(w), w_bytes, y, x, out_dim, in_dim, n_tokens, bias);
    }

    /// Fused 1-pass Metal GPU GeGLU MLP: y = down(gelu_tanh(gate(x)) * up(x)) in a single CommandBuffer.
    pub fn runGemma4Mlp(
        self: *MetalGgufMacos,
        gate_w: WeightDesc,
        up_w: WeightDesc,
        down_w: WeightDesc,
        x: []const f32,
        y: []f32,
    ) bool {
        const h_dim = gate_w.in_dim;
        const inter_dim = gate_w.out_dim;
        if (x.len != h_dim or y.len != h_dim or up_w.out_dim != inter_dim or down_w.in_dim != inter_dim) return false;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const h_bytes = ParamPacker.align256(h_dim * @sizeOf(f32));
        const inter_bytes = ParamPacker.align256(inter_dim * @sizeOf(f32));
        const off_x: usize = 0;
        const off_gate: usize = off_x + h_bytes;
        const off_up: usize = off_gate + inter_bytes;
        const off_y: usize = off_up + inter_bytes;
        const ws_total = off_y + h_bytes;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return false;
        const ws_raw = self.bufferContents(ws_buf) orelse return false;
        const ws_bytes: [*]u8 = @ptrCast(ws_raw);
        @memcpy(ws_bytes[off_x .. off_x + h_dim * @sizeOf(f32)], std.mem.sliceAsBytes(x));

        var temp_bufs_arr: [16]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        defer {
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
        const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

        if (!self.encodeWeightMatMul(enc, gate_w, ws_buf, off_x, off_gate, ws_buf, 0, false, 1, &temp_bufs, &temp_count) or
            !self.encodeWeightMatMul(enc, up_w, ws_buf, off_x, off_up, ws_buf, 0, false, 1, &temp_bufs, &temp_count))
        {
            self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
            return false;
        }

        const geglu_p = ElemScaleParams{ .n = @intCast(inter_dim), .scale = 1.0 };
        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_geglu);
        self.setBuf(enc, ws_buf, off_gate, 0);
        self.setBuf(enc, ws_buf, off_up, 1);
        self.setBytes(enc, &geglu_p, @sizeOf(ElemScaleParams), 2);
        self.dispatchTG(enc, .{ .width = (inter_dim + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        if (!self.encodeWeightMatMul(enc, down_w, ws_buf, off_gate, off_y, ws_buf, 0, false, 1, &temp_bufs, &temp_count)) {
            self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
            return false;
        }

        self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        @memcpy(std.mem.sliceAsBytes(y), ws_bytes[off_y .. off_y + h_dim * @sizeOf(f32)]);
        return true;
    }

    /// Explicitly dispatch register-reuse `gguf_q{4,5,8}_0_matvec_b` for `B = 1..8` (or chunked B > 8).
    pub fn matVecBatch(
        self: *MetalGgufMacos,
        w: WeightDesc,
        y: []f32,
        x: []const f32,
        batch_size: usize,
        bias: ?[]const f32,
    ) bool {
        if (w.in_dim % 32 != 0) return false;
        const pipe = switch (w.kind) {
            .q8_0 => self.pipeline_q8_0_mv_b,
            .q5_0 => self.pipeline_q5_0_mv_b,
            .q4_0 => self.pipeline_q4_0_mv_b,
            .f16 => return false,
        };
        return self.dispatchMatMul(pipe, pipe, pipe, true, w.ptr, w.byteSize(), y, x, w.out_dim, w.in_dim, batch_size, bias);
    }

    inline fn setBuf(self: *const MetalGgufMacos, encoder: *anyopaque, buf: *anyopaque, offset: usize, index: usize) void {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        f(encoder, self.objc.sel_setBufferOffsetAtIndex, buf, offset, index);
    }

    inline fn setBytes(self: *const MetalGgufMacos, encoder: *anyopaque, ptr: *const anyopaque, len: usize, index: usize) void {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        f(encoder, self.objc.sel_setBytesLengthAtIndex, ptr, len, index);
    }

    inline fn dispatchTG(self: *const MetalGgufMacos, encoder: *anyopaque, grid: MTLSize, tg: MTLSize) void {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        f(encoder, self.objc.sel_dispatchThreadgroups, grid, tg);
    }

    fn encodeWeightMatMul(
        self: *MetalGgufMacos,
        encoder: *anyopaque,
        w: WeightDesc,
        ws_buf: *anyopaque,
        x_off: usize,
        y_off: usize,
        params_buf: *anyopaque,
        bias_off: usize,
        has_bias: bool,
        n_tokens: usize,
        temps: *[]?*anyopaque,
        temp_count: *usize,
    ) bool {
        if ((w.kind == .q8_0 or w.kind == .q5_0 or w.kind == .q4_0) and (w.in_dim % 32 != 0)) return false;
        const w_buf = self.acquireWeightBuffer(w.ptr, w.byteSize()) orelse return false;
        if (w_buf.owned_temp) {
            if (temp_count.* >= temps.len) {
                self.objc.release(w_buf.buf);
                return false;
            }
            temps.*[temp_count.*] = w_buf.buf;
            temp_count.* += 1;
        }
        const is_quant = (w.kind != .f16);
        const use_mv_b = is_quant and (n_tokens >= 2 and n_tokens <= 8);
        const use_gemm = if (is_quant) (n_tokens > 8) else (n_tokens >= 8);
        const pipeline = switch (w.kind) {
            .q8_0 => if (use_mv_b) self.pipeline_q8_0_mv_b else if (use_gemm) self.pipeline_q8_0_gemm else self.pipeline_q8_0_mv,
            .q5_0 => if (use_mv_b) self.pipeline_q5_0_mv_b else if (use_gemm) self.pipeline_q5_0_gemm else self.pipeline_q5_0_mv,
            .q4_0 => if (use_mv_b) self.pipeline_q4_0_mv_b else if (use_gemm) self.pipeline_q4_0_gemm else self.pipeline_q4_0_mv,
            .f16 => if (use_gemm) self.pipeline_f16_gemm else self.pipeline_f16_mv,
        };
        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, pipeline);
        self.setBuf(encoder, w_buf.buf, w_buf.offset, 0);
        self.setBuf(encoder, ws_buf, x_off, 1);
        self.setBuf(encoder, ws_buf, y_off, 2);
        self.setBuf(encoder, params_buf, bias_off, 3);
        const mp = GgufMatMulParams{
            .out_dim = @intCast(w.out_dim),
            .in_dim = @intCast(w.in_dim),
            .n_tokens = @intCast(n_tokens),
            .has_bias = if (has_bias) 1 else 0,
        };
        self.setBytes(encoder, &mp, @sizeOf(GgufMatMulParams), 4);
        if (use_mv_b) {
            self.dispatchTG(
                encoder,
                .{ .width = (w.out_dim + 7) / 8, .height = 1, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );
        } else if (use_gemm) {
            self.dispatchTG(
                encoder,
                .{ .width = (w.out_dim + 63) / 64, .height = (n_tokens + 63) / 64, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );
        } else {
            self.dispatchTG(
                encoder,
                .{ .width = (w.out_dim + 7) / 8, .height = n_tokens, .depth = 1 },
                .{ .width = 256, .height = 1, .depth = 1 },
            );
        }
        return true;
    }

    const ParamPacker = struct {
        dst: [*]u8,
        cursor: usize = 0,

        inline fn align256(v: usize) usize {
            return std.mem.alignForward(usize, v, 256);
        }

        fn push(self: *ParamPacker, slice: []const f32) usize {
            const off = self.cursor;
            const bytes = slice.len * @sizeOf(f32);
            @memcpy(self.dst[off .. off + bytes], std.mem.sliceAsBytes(slice));
            self.cursor = align256(off + bytes);
            return off;
        }

        fn pushOpt(self: *ParamPacker, opt: ?[]const f32) usize {
            if (opt) |s| return self.push(s);
            return 0;
        }

        fn pushU32(self: *ParamPacker, slice: []const u32) usize {
            const off = self.cursor;
            const bytes = slice.len * @sizeOf(u32);
            @memcpy(self.dst[off .. off + bytes], std.mem.sliceAsBytes(slice));
            self.cursor = align256(off + bytes);
            return off;
        }
    };

    /// Run the entire Cohere Conformer encoder stack on Metal GPU with 0 inter-layer
    /// CPU↔GPU copies and a single `waitUntilCompleted` at the end.
    pub fn runCohereEncoder(
        self: *MetalGgufMacos,
        x: []f32,
        t_len: usize,
        cfg: CohereEncConfig,
        layers: []const CohereLayerDesc,
        final_norm: []const f32,
        rope_cos: []const f32,
        rope_sin: []const f32,
    ) bool {
        if (t_len == 0 or layers.len == 0) return true;
        if (cfg.head_dim == 0 or cfg.head_dim > 256 or (cfg.head_dim & 1) != 0) return false;
        if (cfg.n_heads * cfg.head_dim != cfg.d_model) return false;
        const td = t_len * cfg.d_model;
        if (x.len < td) return false;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        // 1. Compute workspace buffer layout (256-byte aligned sub-regions)
        const td_bytes = std.mem.alignForward(usize, td * @sizeOf(f32), 256);
        const tff_bytes = std.mem.alignForward(usize, t_len * cfg.d_ff * @sizeOf(f32), 256);
        const t2d_bytes = std.mem.alignForward(usize, t_len * 2 * cfg.d_model * @sizeOf(f32), 256);

        const off_x: usize = 0;
        const off_norm: usize = off_x + td_bytes;
        const off_proj: usize = off_norm + td_bytes;
        const off_q: usize = off_proj + td_bytes;
        const off_k: usize = off_q + td_bytes;
        const off_v: usize = off_k + td_bytes;
        const off_ff_gate: usize = off_v + td_bytes;
        const off_ff_up: usize = off_ff_gate + tff_bytes;
        const off_conv_pw1: usize = off_ff_up + tff_bytes;
        const off_conv_glu: usize = off_conv_pw1 + t2d_bytes;
        const ws_total: usize = off_conv_glu + td_bytes;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return false;
        const ws_raw = self.bufferContents(ws_buf) orelse return false;

        // 2. Compute and pack all 1D f32 parameters into params_buf (one contiguous upload)
        var p_size: usize = 256; // slot 0 = dummy zero padding for null optional biases
        p_size += ParamPacker.align256(final_norm.len * 4);
        p_size += ParamPacker.align256(rope_cos.len * 4);
        p_size += ParamPacker.align256(rope_sin.len * 4);
        for (layers) |l| {
            p_size += ParamPacker.align256(l.ff1_norm.len * 4);
            if (l.ff1_gate_b) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.ff1_up_b) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.ff1_down_b) |b| p_size += ParamPacker.align256(b.len * 4);
            p_size += ParamPacker.align256(l.attn_norm.len * 4);
            if (l.attn_out_b) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.attn_q_norm) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.attn_k_norm) |b| p_size += ParamPacker.align256(b.len * 4);
            p_size += ParamPacker.align256(l.conv_norm.len * 4);
            if (l.conv_pw1_b) |b| p_size += ParamPacker.align256(b.len * 4);
            p_size += ParamPacker.align256(l.conv_dw_w.len * 4);
            if (l.conv_dw_b) |b| p_size += ParamPacker.align256(b.len * 4);
            p_size += ParamPacker.align256(l.conv_bn_scale.len * 4);
            p_size += ParamPacker.align256(l.conv_bn_shift.len * 4);
            if (l.conv_pw2_b) |b| p_size += ParamPacker.align256(b.len * 4);
            p_size += ParamPacker.align256(l.ff2_norm.len * 4);
            if (l.ff2_gate_b) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.ff2_up_b) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.ff2_down_b) |b| p_size += ParamPacker.align256(b.len * 4);
        }

        const params_buf = self.ensureScratch(&self.params_buf, &self.params_cap, p_size) orelse return false;
        const p_raw = self.bufferContents(params_buf) orelse return false;
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        @memset(p_bytes[0..256], 0);
        var packer = ParamPacker{ .dst = p_bytes, .cursor = 256 };

        const off_final_norm = packer.push(final_norm);
        const off_rope_cos = packer.push(rope_cos);
        const off_rope_sin = packer.push(rope_sin);

        // Upload initial activations x[0..td] ONCE
        const x_bytes = td * @sizeOf(f32);
        @memcpy(@as([*]u8, @ptrCast(ws_raw))[off_x .. off_x + x_bytes], std.mem.sliceAsBytes(x[0..td]));

        var temp_bufs_arr: [1024]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        var last_cmd_buf: ?*anyopaque = null;
        var waited = false;
        defer {
            if (!waited) {
                if (last_cmd_buf) |cb| self.objc.msgSendVoid(cb, self.objc.sel_waitUntilCompleted);
            }
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const rms_p = RmsNormParams{ .t_len = @intCast(t_len), .d_model = @intCast(cfg.d_model), .eps = cfg.rms_eps };
        const swiglu_p = ElemScaleParams{ .n = @intCast(t_len * cfg.d_ff), .scale = 1.0 };
        const axpy_ffn_p = ElemScaleParams{ .n = @intCast(td), .scale = cfg.ffn_scale };
        const axpy_one_p = ElemScaleParams{ .n = @intCast(td), .scale = 1.0 };
        const attn_p = BidirAttnParams{
            .t_len = @intCast(t_len),
            .n_heads = @intCast(cfg.n_heads),
            .head_dim = @intCast(cfg.head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))),
        };
        const glu_p = GluParams{ .t_len = @intCast(t_len), .d_model = @intCast(cfg.d_model) };

        const layers_per_cb: usize = 12;
        var li_start: usize = 0;
        while (li_start < layers.len) : (li_start += layers_per_cb) {
            const li_end = @min(li_start + layers_per_cb, layers.len);
            const is_last_cb = (li_end == layers.len);

            const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
            const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

            for (layers[li_start..li_end]) |l| {
                // ---- Step 1: Macaron SwiGLU FF1 ----
                const o_ff1_norm = packer.push(l.ff1_norm);
                const o_ff1_gb = packer.pushOpt(l.ff1_gate_b);
                const o_ff1_ub = packer.pushOpt(l.ff1_up_b);
                const o_ff1_db = packer.pushOpt(l.ff1_down_b);

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_ff1_norm, 2);
                self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.ff1_gate, ws_buf, off_norm, off_ff_gate, params_buf, o_ff1_gb, l.ff1_gate_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }
                if (!self.encodeWeightMatMul(enc, l.ff1_up, ws_buf, off_norm, off_ff_up, params_buf, o_ff1_ub, l.ff1_up_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_swiglu);
                self.setBuf(enc, ws_buf, off_ff_gate, 0);
                self.setBuf(enc, ws_buf, off_ff_up, 1);
                self.setBytes(enc, &swiglu_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (t_len * cfg.d_ff + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.ff1_down, ws_buf, off_ff_gate, off_proj, params_buf, o_ff1_db, l.ff1_down_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_proj, 1);
                self.setBytes(enc, &axpy_ffn_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                // ---- Step 2: MHSA (RMSNorm -> QKV -> QKNorm+RoPE -> BidirAttn -> Out + res) ----
                const o_attn_norm = packer.push(l.attn_norm);
                const o_attn_qn = packer.pushOpt(l.attn_q_norm);
                const o_attn_kn = packer.pushOpt(l.attn_k_norm);
                const o_attn_ob = packer.pushOpt(l.attn_out_b);

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_attn_norm, 2);
                self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.attn_q, ws_buf, off_norm, off_q, params_buf, 0, false, t_len, &temp_bufs, &temp_count) or
                    !self.encodeWeightMatMul(enc, l.attn_k, ws_buf, off_norm, off_k, params_buf, 0, false, t_len, &temp_bufs, &temp_count) or
                    !self.encodeWeightMatMul(enc, l.attn_v, ws_buf, off_norm, off_v, params_buf, 0, false, t_len, &temp_bufs, &temp_count))
                {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                const qkr_p = QkNormRopeParams{
                    .t_len = @intCast(t_len),
                    .n_heads = @intCast(cfg.n_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .eps = cfg.rms_eps,
                    .has_q_norm = if (l.attn_q_norm != null) 1 else 0,
                    .has_k_norm = if (l.attn_k_norm != null) 1 else 0,
                };
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_qknorm_rope);
                self.setBuf(enc, ws_buf, off_q, 0);
                self.setBuf(enc, ws_buf, off_k, 1);
                self.setBuf(enc, params_buf, o_attn_qn, 2);
                self.setBuf(enc, params_buf, o_attn_kn, 3);
                self.setBuf(enc, params_buf, off_rope_cos, 4);
                self.setBuf(enc, params_buf, off_rope_sin, 5);
                self.setBytes(enc, &qkr_p, @sizeOf(QkNormRopeParams), 6);
                self.dispatchTG(enc, .{ .width = t_len, .height = cfg.n_heads, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_bidir_attn);
                self.setBuf(enc, ws_buf, off_q, 0);
                self.setBuf(enc, ws_buf, off_k, 1);
                self.setBuf(enc, ws_buf, off_v, 2);
                self.setBuf(enc, ws_buf, off_norm, 3);
                self.setBytes(enc, &attn_p, @sizeOf(BidirAttnParams), 4);
                self.dispatchTG(enc, .{ .width = t_len, .height = cfg.n_heads, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.attn_out, ws_buf, off_norm, off_proj, params_buf, o_attn_ob, l.attn_out_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_proj, 1);
                self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                // ---- Step 3: Conv Module (RMSNorm -> PW1 -> GLU -> DWConv1d+BN+SiLU -> PW2 + res) ----
                const o_conv_norm = packer.push(l.conv_norm);
                const o_conv_pw1_b = packer.pushOpt(l.conv_pw1_b);
                const o_conv_dw_w = packer.push(l.conv_dw_w);
                const o_conv_dw_b = packer.pushOpt(l.conv_dw_b);
                const o_conv_bn_sc = packer.push(l.conv_bn_scale);
                const o_conv_bn_sh = packer.push(l.conv_bn_shift);
                const o_conv_pw2_b = packer.pushOpt(l.conv_pw2_b);

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_conv_norm, 2);
                self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.conv_pw1, ws_buf, off_norm, off_conv_pw1, params_buf, o_conv_pw1_b, l.conv_pw1_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_glu);
                self.setBuf(enc, ws_buf, off_conv_pw1, 0);
                self.setBuf(enc, ws_buf, off_conv_glu, 1);
                self.setBytes(enc, &glu_p, @sizeOf(GluParams), 2);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                const dw_p = DwConvBnSiluParams{
                    .t_len = @intCast(t_len),
                    .d_model = @intCast(cfg.d_model),
                    .conv_kernel = @intCast(cfg.conv_kernel),
                    .has_bias = if (l.conv_dw_b != null) 1 else 0,
                };
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_dwconv_bn_silu);
                self.setBuf(enc, ws_buf, off_conv_glu, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_conv_dw_w, 2);
                self.setBuf(enc, params_buf, o_conv_dw_b, 3);
                self.setBuf(enc, params_buf, o_conv_bn_sc, 4);
                self.setBuf(enc, params_buf, o_conv_bn_sh, 5);
                self.setBytes(enc, &dw_p, @sizeOf(DwConvBnSiluParams), 6);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.conv_pw2, ws_buf, off_norm, off_proj, params_buf, o_conv_pw2_b, l.conv_pw2_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_proj, 1);
                self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                // ---- Step 4: Macaron SwiGLU FF2 ----
                const o_ff2_norm = packer.push(l.ff2_norm);
                const o_ff2_gb = packer.pushOpt(l.ff2_gate_b);
                const o_ff2_ub = packer.pushOpt(l.ff2_up_b);
                const o_ff2_db = packer.pushOpt(l.ff2_down_b);

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_ff2_norm, 2);
                self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.ff2_gate, ws_buf, off_norm, off_ff_gate, params_buf, o_ff2_gb, l.ff2_gate_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }
                if (!self.encodeWeightMatMul(enc, l.ff2_up, ws_buf, off_norm, off_ff_up, params_buf, o_ff2_ub, l.ff2_up_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_swiglu);
                self.setBuf(enc, ws_buf, off_ff_gate, 0);
                self.setBuf(enc, ws_buf, off_ff_up, 1);
                self.setBytes(enc, &swiglu_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (t_len * cfg.d_ff + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.ff2_down, ws_buf, off_ff_gate, off_proj, params_buf, o_ff2_db, l.ff2_down_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_proj, 1);
                self.setBytes(enc, &axpy_ffn_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }

            if (is_last_cb) {
                // Final encoder RMSNorm -> writes into off_norm
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, off_final_norm, 2);
                self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            }

            self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
            self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
            last_cmd_buf = cmd_buf;
        }

        if (last_cmd_buf) |cb| {
            self.objc.msgSendVoid(cb, self.objc.sel_waitUntilCompleted);
            waited = true;
        }

        // Copy final normalized output back to CPU ONCE
        @memcpy(std.mem.sliceAsBytes(x[0..td]), @as([*]const u8, @ptrCast(ws_raw))[off_norm .. off_norm + x_bytes]);
        return true;
    }

    /// Run the entire Qwen3-ASR Bidirectional Audio Transformer encoder + post-LN + 2-layer GELU MLP
    /// on Metal GPU with 0 inter-layer CPU copies and a single `waitUntilCompleted`.
    pub fn runQwen3Encoder(
        self: *MetalGgufMacos,
        x_in: []const f32,
        out_embs: []f32,
        t_len: usize,
        cfg: Qwen3EncConfig,
        layers: []const Qwen3LayerDesc,
        ln_post_w: []const f32,
        ln_post_b: []const f32,
        proj1_w: WeightDesc,
        proj1_b: ?[]const f32,
        proj2_w: WeightDesc,
        proj2_b: ?[]const f32,
    ) bool {
        if (t_len == 0 or layers.len == 0) return true;
        if (cfg.head_dim == 0 or cfg.head_dim > 256) return false;
        if (cfg.n_heads * cfg.head_dim != cfg.d_model) return false;
        const td = t_len * cfg.d_model;
        const tout = t_len * cfg.out_dim;
        if (x_in.len < td or out_embs.len < tout) return false;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const td_bytes = std.mem.alignForward(usize, td * @sizeOf(f32), 256);
        const tff_bytes = std.mem.alignForward(usize, t_len * cfg.ffn_dim * @sizeOf(f32), 256);
        const tout_bytes = std.mem.alignForward(usize, tout * @sizeOf(f32), 256);

        const off_x: usize = 0;
        const off_norm: usize = off_x + td_bytes;
        const off_proj: usize = off_norm + td_bytes;
        const off_q: usize = off_proj + td_bytes;
        const off_k: usize = off_q + td_bytes;
        const off_v: usize = off_k + td_bytes;
        const off_ffn: usize = off_v + td_bytes;
        const off_out: usize = off_ffn + tff_bytes;
        const ws_total: usize = off_out + tout_bytes;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return false;
        const ws_raw = self.bufferContents(ws_buf) orelse return false;

        var p_size: usize = 256;
        p_size += ParamPacker.align256(ln_post_w.len * 4);
        p_size += ParamPacker.align256(ln_post_b.len * 4);
        if (proj1_b) |b| p_size += ParamPacker.align256(b.len * 4);
        if (proj2_b) |b| p_size += ParamPacker.align256(b.len * 4);
        for (layers) |l| {
            p_size += ParamPacker.align256(l.attn_ln_w.len * 4);
            p_size += ParamPacker.align256(l.attn_ln_b.len * 4);
            if (l.attn_q_b) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.attn_k_b) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.attn_v_b) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.attn_out_b) |b| p_size += ParamPacker.align256(b.len * 4);
            p_size += ParamPacker.align256(l.ffn_ln_w.len * 4);
            p_size += ParamPacker.align256(l.ffn_ln_b.len * 4);
            if (l.fc1_b) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.fc2_b) |b| p_size += ParamPacker.align256(b.len * 4);
        }

        const params_buf = self.ensureScratch(&self.params_buf, &self.params_cap, p_size) orelse return false;
        const p_raw = self.bufferContents(params_buf) orelse return false;
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        @memset(p_bytes[0..256], 0);
        var packer = ParamPacker{ .dst = p_bytes, .cursor = 256 };

        const o_ln_post_w = packer.push(ln_post_w);
        const o_ln_post_b = packer.push(ln_post_b);
        const o_proj1_b = packer.pushOpt(proj1_b);
        const o_proj2_b = packer.pushOpt(proj2_b);

        const x_bytes = td * @sizeOf(f32);
        @memcpy(@as([*]u8, @ptrCast(ws_raw))[off_x .. off_x + x_bytes], std.mem.sliceAsBytes(x_in[0..td]));

        var temp_bufs_arr: [512]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        defer {
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const ln_p = RmsNormParams{ .t_len = @intCast(t_len), .d_model = @intCast(cfg.d_model), .eps = cfg.ln_eps };
        const gelu_ffn_p = ElemScaleParams{ .n = @intCast(t_len * cfg.ffn_dim), .scale = 1.0 };
        const gelu_proj_p = ElemScaleParams{ .n = @intCast(td), .scale = 1.0 };
        const axpy_one_p = ElemScaleParams{ .n = @intCast(td), .scale = 1.0 };
        const attn_p = BidirAttnParams{
            .t_len = @intCast(t_len),
            .n_heads = @intCast(cfg.n_heads),
            .head_dim = @intCast(cfg.head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))),
        };

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
        const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

        for (layers) |l| {
            const o_aln_w = packer.push(l.attn_ln_w);
            const o_aln_b = packer.push(l.attn_ln_b);
            const o_qb = packer.pushOpt(l.attn_q_b);
            const o_kb = packer.pushOpt(l.attn_k_b);
            const o_vb = packer.pushOpt(l.attn_v_b);
            const o_ob = packer.pushOpt(l.attn_out_b);
            const o_fln_w = packer.push(l.ffn_ln_w);
            const o_fln_b = packer.push(l.ffn_ln_b);
            const o_fc1_b = packer.pushOpt(l.fc1_b);
            const o_fc2_b = packer.pushOpt(l.fc2_b);

            // 1. Pre-LN -> Q, K, V -> BidirAttn -> Out + res
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, o_aln_w, 2);
            self.setBuf(enc, params_buf, o_aln_b, 3);
            self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
            self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.attn_q, ws_buf, off_norm, off_q, params_buf, o_qb, l.attn_q_b != null, t_len, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.attn_k, ws_buf, off_norm, off_k, params_buf, o_kb, l.attn_k_b != null, t_len, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.attn_v, ws_buf, off_norm, off_v, params_buf, o_vb, l.attn_v_b != null, t_len, &temp_bufs, &temp_count))
            {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }

            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_bidir_attn);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, ws_buf, off_k, 1);
            self.setBuf(enc, ws_buf, off_v, 2);
            self.setBuf(enc, ws_buf, off_norm, 3);
            self.setBytes(enc, &attn_p, @sizeOf(BidirAttnParams), 4);
            self.dispatchTG(enc, .{ .width = t_len, .height = cfg.n_heads, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.attn_out, ws_buf, off_norm, off_proj, params_buf, o_ob, l.attn_out_b != null, t_len, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }

            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 2. Pre-FFN LN -> fc1 -> GELU -> fc2 + res
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, o_fln_w, 2);
            self.setBuf(enc, params_buf, o_fln_b, 3);
            self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
            self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.fc1, ws_buf, off_norm, off_ffn, params_buf, o_fc1_b, l.fc1_b != null, t_len, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }

            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gelu);
            self.setBuf(enc, ws_buf, off_ffn, 0);
            self.setBytes(enc, &gelu_ffn_p, @sizeOf(ElemScaleParams), 1);
            self.dispatchTG(enc, .{ .width = (t_len * cfg.ffn_dim + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.fc2, ws_buf, off_ffn, off_proj, params_buf, o_fc2_b, l.fc2_b != null, t_len, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }

            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        // ln_post -> proj1 -> GELU -> proj2
        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
        self.setBuf(enc, ws_buf, off_x, 0);
        self.setBuf(enc, ws_buf, off_norm, 1);
        self.setBuf(enc, params_buf, o_ln_post_w, 2);
        self.setBuf(enc, params_buf, o_ln_post_b, 3);
        self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
        self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        if (!self.encodeWeightMatMul(enc, proj1_w, ws_buf, off_norm, off_proj, params_buf, o_proj1_b, proj1_b != null, t_len, &temp_bufs, &temp_count)) {
            self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
            return false;
        }

        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gelu);
        self.setBuf(enc, ws_buf, off_proj, 0);
        self.setBytes(enc, &gelu_proj_p, @sizeOf(ElemScaleParams), 1);
        self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        if (!self.encodeWeightMatMul(enc, proj2_w, ws_buf, off_proj, off_out, params_buf, o_proj2_b, proj2_b != null, t_len, &temp_bufs, &temp_count)) {
            self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
            return false;
        }

        self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        const out_bytes = tout * @sizeOf(f32);
        @memcpy(std.mem.sliceAsBytes(out_embs[0..tout]), @as([*]const u8, @ptrCast(ws_raw))[off_out .. off_out + out_bytes]);
        return true;
    }

    /// Run the entire Nemotron-3-Diarization (Sortformer) RoPE Bidirectional Transformer encoder
    /// + final LayerNorm on Metal GPU with 0 inter-layer CPU copies and a single `waitUntilCompleted`.
    /// Reads `x_in[0 .. t_len * d_model]`, writes final-LayerNorm'd `out_h[0 .. t_len * d_model]`.
    pub fn runNemotronEncoder(
        self: *MetalGgufMacos,
        x_in: []const f32,
        out_h: []f32,
        t_len: usize,
        cfg: NemotronEncConfig,
        layers: []const NemotronLayerDesc,
        final_norm_w: []const f32,
        final_norm_b: []const f32,
        rope_cos: []const f32,
        rope_sin: []const f32,
    ) bool {
        if (t_len == 0) return true;
        if (layers.len == 0) return false;
        if (cfg.d_model == 0 or cfg.d_ff == 0 or cfg.n_heads == 0) return false;
        if (cfg.head_dim == 0 or cfg.head_dim > 256 or (cfg.head_dim & 1) != 0) return false;
        if (cfg.n_heads * cfg.head_dim != cfg.d_model) return false;
        if (t_len > std.math.maxInt(u32) or cfg.d_model > std.math.maxInt(u32) or cfg.d_ff > std.math.maxInt(u32)) return false;

        const td = t_len * cfg.d_model;
        const rope_need = t_len * (cfg.head_dim / 2);
        if (x_in.len < td or out_h.len < td) return false;
        if (final_norm_w.len < cfg.d_model or final_norm_b.len < cfg.d_model) return false;
        if (rope_cos.len < rope_need or rope_sin.len < rope_need) return false;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const td_bytes = std.mem.alignForward(usize, td * @sizeOf(f32), 256);
        const tff_bytes = std.mem.alignForward(usize, t_len * cfg.d_ff * @sizeOf(f32), 256);

        const off_x: usize = 0;
        const off_norm: usize = off_x + td_bytes;
        const off_proj: usize = off_norm + td_bytes;
        const off_q: usize = off_proj + td_bytes;
        const off_k: usize = off_q + td_bytes;
        const off_v: usize = off_k + td_bytes;
        const off_ffn: usize = off_v + td_bytes;
        const ws_total: usize = off_ffn + tff_bytes;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return false;
        const ws_raw = self.bufferContents(ws_buf) orelse return false;

        var p_size: usize = 256; // slot 0 = zero padding for null optional biases / qk norms
        p_size += ParamPacker.align256(cfg.d_model * @sizeOf(f32));
        p_size += ParamPacker.align256(cfg.d_model * @sizeOf(f32));
        p_size += ParamPacker.align256(rope_need * @sizeOf(f32));
        p_size += ParamPacker.align256(rope_need * @sizeOf(f32));
        for (layers) |l| {
            p_size += ParamPacker.align256(l.norm1_w.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.norm1_b.len * @sizeOf(f32));
            if (l.out_proj_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.norm2_w.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.norm2_b.len * @sizeOf(f32));
            if (l.ffn_0_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            if (l.ffn_3_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
        }

        const params_buf = self.ensureScratch(&self.params_buf, &self.params_cap, p_size) orelse return false;
        const p_raw = self.bufferContents(params_buf) orelse return false;
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        @memset(p_bytes[0..256], 0);
        var packer = ParamPacker{ .dst = p_bytes, .cursor = 256 };

        const o_fn_w = packer.push(final_norm_w[0..cfg.d_model]);
        const o_fn_b = packer.push(final_norm_b[0..cfg.d_model]);
        const o_rope_cos = packer.push(rope_cos[0..rope_need]);
        const o_rope_sin = packer.push(rope_sin[0..rope_need]);

        const x_bytes = td * @sizeOf(f32);
        @memcpy(@as([*]u8, @ptrCast(ws_raw))[off_x .. off_x + x_bytes], std.mem.sliceAsBytes(x_in[0..td]));

        var temp_bufs_arr: [1024]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        var last_cmd_buf: ?*anyopaque = null;
        var waited = false;
        defer {
            if (!waited) {
                if (last_cmd_buf) |cb| self.objc.msgSendVoid(cb, self.objc.sel_waitUntilCompleted);
            }
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const ln_p = RmsNormParams{ .t_len = @intCast(t_len), .d_model = @intCast(cfg.d_model), .eps = cfg.ln_eps };
        const qkr_p = QkNormRopeParams{
            .t_len = @intCast(t_len),
            .n_heads = @intCast(cfg.n_heads),
            .head_dim = @intCast(cfg.head_dim),
            .eps = cfg.ln_eps,
            .has_q_norm = 0,
            .has_k_norm = 0,
        };
        const attn_p = BidirAttnParams{
            .t_len = @intCast(t_len),
            .n_heads = @intCast(cfg.n_heads),
            .head_dim = @intCast(cfg.head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))),
        };
        const axpy_one_p = ElemScaleParams{ .n = @intCast(td), .scale = 1.0 };
        const gelu_ffn_p = ElemScaleParams{ .n = @intCast(t_len * cfg.d_ff), .scale = 1.0 };

        const layers_per_cb: usize = 12;
        var li_start: usize = 0;
        while (li_start < layers.len) : (li_start += layers_per_cb) {
            const li_end = @min(li_start + layers_per_cb, layers.len);
            const is_last_cb = (li_end == layers.len);

            const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
            const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

            for (layers[li_start..li_end]) |l| {
                const o_n1w = packer.push(l.norm1_w);
                const o_n1b = packer.push(l.norm1_b);
                const o_ob = packer.pushOpt(l.out_proj_b);
                const o_n2w = packer.push(l.norm2_w);
                const o_n2b = packer.push(l.norm2_b);
                const o_f0b = packer.pushOpt(l.ffn_0_b);
                const o_f3b = packer.pushOpt(l.ffn_3_b);

                // 1. Pre-attention LayerNorm
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_n1w, 2);
                self.setBuf(enc, params_buf, o_n1b, 3);
                self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                // 2. Q / K / V projections (no bias)
                if (!self.encodeWeightMatMul(enc, l.attn_q, ws_buf, off_norm, off_q, params_buf, 0, false, t_len, &temp_bufs, &temp_count) or
                    !self.encodeWeightMatMul(enc, l.attn_k, ws_buf, off_norm, off_k, params_buf, 0, false, t_len, &temp_bufs, &temp_count) or
                    !self.encodeWeightMatMul(enc, l.attn_v, ws_buf, off_norm, off_v, params_buf, 0, false, t_len, &temp_bufs, &temp_count))
                {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                // 3. NEOX RoPE in-place on Q and K
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_qknorm_rope);
                self.setBuf(enc, ws_buf, off_q, 0);
                self.setBuf(enc, ws_buf, off_k, 1);
                self.setBuf(enc, params_buf, 0, 2);
                self.setBuf(enc, params_buf, 0, 3);
                self.setBuf(enc, params_buf, o_rope_cos, 4);
                self.setBuf(enc, params_buf, o_rope_sin, 5);
                self.setBytes(enc, &qkr_p, @sizeOf(QkNormRopeParams), 6);
                self.dispatchTG(enc, .{ .width = t_len, .height = cfg.n_heads, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                // 4. Bidirectional Multi-Head Self-Attention
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_bidir_attn);
                self.setBuf(enc, ws_buf, off_q, 0);
                self.setBuf(enc, ws_buf, off_k, 1);
                self.setBuf(enc, ws_buf, off_v, 2);
                self.setBuf(enc, ws_buf, off_norm, 3);
                self.setBytes(enc, &attn_p, @sizeOf(BidirAttnParams), 4);
                self.dispatchTG(enc, .{ .width = t_len, .height = cfg.n_heads, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                // 5. Output projection + residual
                if (!self.encodeWeightMatMul(enc, l.out_proj, ws_buf, off_norm, off_proj, params_buf, o_ob, l.out_proj_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_proj, 1);
                self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                // 6. Pre-FFN LayerNorm -> ffn_0 -> exact GELU -> ffn_3 + residual
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_n2w, 2);
                self.setBuf(enc, params_buf, o_n2b, 3);
                self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.ffn_0, ws_buf, off_norm, off_ffn, params_buf, o_f0b, l.ffn_0_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gelu);
                self.setBuf(enc, ws_buf, off_ffn, 0);
                self.setBytes(enc, &gelu_ffn_p, @sizeOf(ElemScaleParams), 1);
                self.dispatchTG(enc, .{ .width = (t_len * cfg.d_ff + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.ffn_3, ws_buf, off_ffn, off_proj, params_buf, o_f3b, l.ffn_3_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_proj, 1);
                self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }

            if (is_last_cb) {
                // Final LayerNorm -> writes into off_norm
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_fn_w, 2);
                self.setBuf(enc, params_buf, o_fn_b, 3);
                self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            }

            self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
            self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
            last_cmd_buf = cmd_buf;
        }

        if (last_cmd_buf) |cb| {
            self.objc.msgSendVoid(cb, self.objc.sel_waitUntilCompleted);
            waited = true;
        }

        @memcpy(std.mem.sliceAsBytes(out_h[0..td]), @as([*]const u8, @ptrCast(ws_raw))[off_norm .. off_norm + x_bytes]);
        return true;
    }

    /// Run Qwen3-ASR 3-stage Conv2d(3x3, stride=2, pad=1, GELU) subsampler + flatten
    /// `[1, n_mels, t0] -> [t_ds, ds_hidden * h3]` entirely on Metal GPU in 1 CommandBuffer.
    pub fn runQwen3ConvSubsampler(
        self: *MetalGgufMacos,
        mel_in: []const f32,
        flat_out: []f32,
        n_mels: usize,
        t0: usize,
        ds_hidden: usize,
        conv1_w: []const f32,
        conv1_b: ?[]const f32,
        conv2_w: []const f32,
        conv2_b: ?[]const f32,
        conv3_w: []const f32,
        conv3_b: ?[]const f32,
    ) bool {
        if (ds_hidden == 0 or ds_hidden % 32 != 0 or n_mels == 0 or t0 == 0) return false;
        const h1 = (n_mels + 1) / 2;
        const w1 = (t0 + 1) / 2;
        const h2 = (h1 + 1) / 2;
        const w2 = (w1 + 1) / 2;
        const h3 = (h2 + 1) / 2;
        const w3 = (w2 + 1) / 2;
        const out_elems = w3 * ds_hidden * h3;
        if (mel_in.len < n_mels * t0 or flat_out.len < out_elems) return false;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const in_bytes = std.mem.alignForward(usize, n_mels * t0 * @sizeOf(f32), 256);
        const c1_bytes = std.mem.alignForward(usize, ds_hidden * h1 * w1 * @sizeOf(f32), 256);
        const c2_bytes = std.mem.alignForward(usize, ds_hidden * h2 * w2 * @sizeOf(f32), 256);
        const out_bytes_aligned = std.mem.alignForward(usize, out_elems * @sizeOf(f32), 256);

        // Reuse off_in + c2_bytes safely: c1 is at offset in_bytes; c2/out can live at offset 0 after conv1!
        const off_in: usize = 0;
        const off_c1: usize = in_bytes;
        const off_c2: usize = off_c1 + c1_bytes;
        const off_out: usize = off_c2 + c2_bytes;
        const ws_total = off_out + out_bytes_aligned;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return false;
        const ws_raw = self.bufferContents(ws_buf) orelse return false;

        var p_size: usize = 256;
        p_size += ParamPacker.align256(conv1_w.len * 4);
        if (conv1_b) |b| p_size += ParamPacker.align256(b.len * 4);
        p_size += ParamPacker.align256(conv2_w.len * 4);
        if (conv2_b) |b| p_size += ParamPacker.align256(b.len * 4);
        p_size += ParamPacker.align256(conv3_w.len * 4);
        if (conv3_b) |b| p_size += ParamPacker.align256(b.len * 4);

        const params_buf = self.ensureScratch(&self.params_buf, &self.params_cap, p_size) orelse return false;
        const p_raw = self.bufferContents(params_buf) orelse return false;
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        @memset(p_bytes[0..256], 0);
        var packer = ParamPacker{ .dst = p_bytes, .cursor = 256 };

        const o_c1w = packer.push(conv1_w);
        const o_c1b = packer.pushOpt(conv1_b);
        const o_c2w = packer.push(conv2_w);
        const o_c2b = packer.pushOpt(conv2_b);
        const o_c3w = packer.push(conv3_w);
        const o_c3b = packer.pushOpt(conv3_b);

        const raw_in_bytes = n_mels * t0 * @sizeOf(f32);
        @memcpy(@as([*]u8, @ptrCast(ws_raw))[off_in .. off_in + raw_in_bytes], std.mem.sliceAsBytes(mel_in[0 .. n_mels * t0]));

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
        const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

        // Stage 1: conv1 (1 -> ds_hidden)
        const p1 = Conv2dParams{
            .in_c = 1,
            .out_c = @intCast(ds_hidden),
            .in_h = @intCast(n_mels),
            .in_w = @intCast(t0),
            .out_h = @intCast(h1),
            .out_w = @intCast(w1),
            .has_bias = if (conv1_b != null) 1 else 0,
            .flatten_out = 0,
        };
        const c1_total = ds_hidden * h1 * w1;
        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_conv2d_c1);
        self.setBuf(enc, ws_buf, off_in, 0);
        self.setBuf(enc, ws_buf, off_c1, 1);
        self.setBuf(enc, params_buf, o_c1w, 2);
        self.setBuf(enc, params_buf, o_c1b, 3);
        self.setBytes(enc, &p1, @sizeOf(Conv2dParams), 4);
        self.dispatchTG(enc, .{ .width = (c1_total + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        // Stage 2: conv2 (ds_hidden -> ds_hidden) via simdgroup_matrix Implicit-GEMM
        const p2 = Conv2dParams{
            .in_c = @intCast(ds_hidden),
            .out_c = @intCast(ds_hidden),
            .in_h = @intCast(h1),
            .in_w = @intCast(w1),
            .out_h = @intCast(h2),
            .out_w = @intCast(w2),
            .has_bias = if (conv2_b != null) 1 else 0,
            .flatten_out = 0,
        };
        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_conv2d_sg);
        self.setBuf(enc, ws_buf, off_c1, 0);
        self.setBuf(enc, ws_buf, off_c2, 1);
        self.setBuf(enc, params_buf, o_c2w, 2);
        self.setBuf(enc, params_buf, o_c2b, 3);
        self.setBytes(enc, &p2, @sizeOf(Conv2dParams), 4);
        self.dispatchTG(enc, .{ .width = (ds_hidden + 63) / 64, .height = (h2 * w2 + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        // Stage 3: conv3 (ds_hidden -> ds_hidden) + direct flatten [w3, ds_hidden * h3]
        const p3 = Conv2dParams{
            .in_c = @intCast(ds_hidden),
            .out_c = @intCast(ds_hidden),
            .in_h = @intCast(h2),
            .in_w = @intCast(w2),
            .out_h = @intCast(h3),
            .out_w = @intCast(w3),
            .has_bias = if (conv3_b != null) 1 else 0,
            .flatten_out = 1,
        };
        self.setBuf(enc, ws_buf, off_c2, 0);
        self.setBuf(enc, ws_buf, off_out, 1);
        self.setBuf(enc, params_buf, o_c3w, 2);
        self.setBuf(enc, params_buf, o_c3b, 3);
        self.setBytes(enc, &p3, @sizeOf(Conv2dParams), 4);
        self.dispatchTG(enc, .{ .width = (ds_hidden + 63) / 64, .height = (h3 * w3 + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        const raw_out_bytes = out_elems * @sizeOf(f32);
        @memcpy(std.mem.sliceAsBytes(flat_out[0..out_elems]), @as([*]const u8, @ptrCast(ws_raw))[off_out .. off_out + raw_out_bytes]);
        return true;
    }

    /// Standalone GPU deterministic argmax over `logits[0..n]` (copies only 4 bytes back to CPU).
    pub fn argmaxF32(self: *MetalGgufMacos, logits: []const f32) ?u32 {
        if (logits.len == 0 or logits.len > std.math.maxInt(u32)) return null;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const in_bytes = logits.len * @sizeOf(f32);
        const off_out = std.mem.alignForward(usize, in_bytes, 256);
        const ws_total = off_out + 256;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return null;
        const ws_raw = self.bufferContents(ws_buf) orelse return null;
        const ws_bytes: [*]u8 = @ptrCast(ws_raw);
        @memcpy(ws_bytes[0..in_bytes], std.mem.sliceAsBytes(logits));

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return null;
        const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return null;

        const ap = ArgmaxParams{ .n = @intCast(logits.len) };
        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_argmax);
        self.setBuf(enc, ws_buf, 0, 0);
        self.setBuf(enc, ws_buf, off_out, 1);
        self.setBytes(enc, &ap, @sizeOf(ArgmaxParams), 2);
        self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        var out_id: u32 = 0;
        @memcpy(std.mem.asBytes(&out_id), ws_bytes[off_out .. off_out + @sizeOf(u32)]);
        return out_id;
    }

    const CausalLmGpuLayerMeta = struct {
        q_proj: WeightDesc,
        k_proj: WeightDesc,
        v_proj: WeightDesc,
        o_proj: WeightDesc,
        gate_proj: WeightDesc,
        up_proj: WeightDesc,
        down_proj: WeightDesc,
        o_input_norm: usize,
        o_q_norm: usize,
        o_k_norm: usize,
        o_post_attn_norm: usize,
        has_q_norm: bool,
        has_k_norm: bool,
    };

    pub const CausalLmDecodeCtxImpl = struct {
        gpu: *MetalGgufMacos,
        cfg: CausalLmGpuConfig,
        layers: [MAX_GPU_DEC_LAYERS]CausalLmGpuLayerMeta = undefined,
        lm_head: WeightDesc,
        o_final_norm: usize,
        o_rope_cos: usize,
        o_rope_sin: usize,
        params_buf: ?*anyopaque = null,
        k_cache_buf: ?*anyopaque = null,
        v_cache_buf: ?*anyopaque = null,

        pub fn deinit(self: *CausalLmDecodeCtxImpl) void {
            self.gpu.spin_lock.lock();
            defer self.gpu.spin_lock.unlock();
            const pool = self.gpu.objc.autoreleasePoolPush();
            defer self.gpu.objc.autoreleasePoolPop(pool);
            if (self.params_buf) |b| self.gpu.objc.release(b);
            if (self.k_cache_buf) |b| self.gpu.objc.release(b);
            if (self.v_cache_buf) |b| self.gpu.objc.release(b);
            self.params_buf = null;
            self.k_cache_buf = null;
            self.v_cache_buf = null;
        }
    };

    /// Allocate persistent GPU KV-cache and upload 1D norm/RoPE parameters ONCE for CausalLm decode.
    pub const Gemma4LayerOff = struct {
        o_input_ln: usize,
        o_post_attn_ln: usize,
        o_pre_ffn_ln: usize,
        o_post_ffn_ln: usize,
        o_post_ple_ln: usize,
        o_q_norm: usize,
        o_k_norm: usize,
        has_q_norm: bool,
        has_k_norm: bool,
        layer_scalar: f32,
        q_proj: WeightDesc,
        k_proj: WeightDesc,
        v_proj: WeightDesc,
        o_proj: WeightDesc,
        gate_proj: WeightDesc,
        up_proj: WeightDesc,
        down_proj: WeightDesc,
        ple_gate: ?WeightDesc,
        ple_proj: ?WeightDesc,
    };

    pub const Gemma4DecodeCtxImpl = struct {
        cfg: Gemma4GpuConfig,
        params_buf: ?*anyopaque = null,
        k_cache_bufs: [64]?*anyopaque = @splat(null),
        v_cache_bufs: [64]?*anyopaque = @splat(null),
        n_kv_layers: usize = 0,
        o_final_norm: usize = 0,
        o_ple_proj_norm: usize = 0,
        ple_model_proj: ?WeightDesc = null,
        lm_head: WeightDesc = undefined,
        layers: [64]Gemma4LayerOff = undefined,
    };

    pub fn initGemma4DecodeCtx(
        self: *MetalGgufMacos,
        cfg: Gemma4GpuConfig,
        layer_descs: []const Gemma4LayerDesc,
        final_norm: []const f32,
        ple_proj_norm: ?[]const f32,
        ple_model_proj: ?WeightDesc,
        lm_head: WeightDesc,
    ) ?Gemma4DecodeCtxImpl {
        if (cfg.num_layers == 0 or cfg.num_layers > 64 or layer_descs.len != cfg.num_layers) return null;
        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const norm_offset: f32 = if (cfg.has_ple) 0.0 else 1.0;

        var total_bytes: usize = 256;
        total_bytes += ParamPacker.align256(final_norm.len * @sizeOf(f32));
        if (ple_proj_norm) |pn| total_bytes += ParamPacker.align256(pn.len * @sizeOf(f32));
        for (layer_descs) |ld| {
            total_bytes += ParamPacker.align256(ld.input_ln.len * @sizeOf(f32));
            total_bytes += ParamPacker.align256(ld.post_attn_ln.len * @sizeOf(f32));
            total_bytes += ParamPacker.align256(ld.pre_ffn_ln.len * @sizeOf(f32));
            total_bytes += ParamPacker.align256(ld.post_ffn_ln.len * @sizeOf(f32));
            if (ld.post_ple_ln) |p| total_bytes += ParamPacker.align256(p.len * @sizeOf(f32));
            if (ld.q_norm) |q| total_bytes += ParamPacker.align256(q.len * @sizeOf(f32));
            if (ld.k_norm) |k| total_bytes += ParamPacker.align256(k.len * @sizeOf(f32));
        }

        const params_buf = self.newBufferShared(total_bytes) orelse return null;
        const p_raw = self.bufferContents(params_buf) orelse {
            self.objc.release(params_buf);
            return null;
        };
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        var p_off: usize = 256;

        const packNorm = struct {
            fn f(dst: [*]u8, off: *usize, src: []const f32, add: f32) usize {
                const start = off.*;
                const out: [*]f32 = @ptrCast(@alignCast(dst + start));
                for (src, 0..) |v, i| out[i] = v + add;
                off.* += ParamPacker.align256(src.len * @sizeOf(f32));
                return start;
            }
        }.f;

        var ctx = Gemma4DecodeCtxImpl{
            .cfg = cfg,
            .params_buf = params_buf,
            .ple_model_proj = ple_model_proj,
            .lm_head = lm_head,
        };
        ctx.o_final_norm = packNorm(p_bytes, &p_off, final_norm, norm_offset);
        if (ple_proj_norm) |pn| {
            ctx.o_ple_proj_norm = packNorm(p_bytes, &p_off, pn, norm_offset);
        }

        for (layer_descs, 0..) |ld, l| {
            ctx.layers[l] = .{
                .o_input_ln = packNorm(p_bytes, &p_off, ld.input_ln, norm_offset),
                .o_post_attn_ln = packNorm(p_bytes, &p_off, ld.post_attn_ln, norm_offset),
                .o_pre_ffn_ln = packNorm(p_bytes, &p_off, ld.pre_ffn_ln, norm_offset),
                .o_post_ffn_ln = packNorm(p_bytes, &p_off, ld.post_ffn_ln, norm_offset),
                .o_post_ple_ln = if (ld.post_ple_ln) |p| packNorm(p_bytes, &p_off, p, norm_offset) else 0,
                .o_q_norm = if (ld.q_norm) |q| packNorm(p_bytes, &p_off, q, norm_offset) else 0,
                .o_k_norm = if (ld.k_norm) |k| packNorm(p_bytes, &p_off, k, norm_offset) else 0,
                .has_q_norm = ld.q_norm != null,
                .has_k_norm = ld.k_norm != null,
                .layer_scalar = ld.layer_scalar,
                .q_proj = ld.q_proj,
                .k_proj = ld.k_proj,
                .v_proj = ld.v_proj,
                .o_proj = ld.o_proj,
                .gate_proj = ld.gate_proj,
                .up_proj = ld.up_proj,
                .down_proj = ld.down_proj,
                .ple_gate = ld.ple_gate,
                .ple_proj = ld.ple_proj,
            };
        }

        const first_shared = cfg.num_layers -| cfg.num_kv_shared_layers;
        ctx.n_kv_layers = first_shared;
        for (0..first_shared) |l| {
            const hd = if (cfg.layer_is_full[l]) cfg.global_head_dim else cfg.head_dim;
            const kv_bytes = cfg.num_kv_heads * cfg.max_seq_len * hd * @sizeOf(f32);
            const kb = self.newBufferShared(kv_bytes) orelse {
                self.deinitGemma4DecodeCtx(&ctx);
                return null;
            };
            const vb = self.newBufferShared(kv_bytes) orelse {
                self.objc.release(kb);
                self.deinitGemma4DecodeCtx(&ctx);
                return null;
            };
            ctx.k_cache_bufs[l] = kb;
            ctx.v_cache_bufs[l] = vb;
        }
        return ctx;
    }

    pub fn deinitGemma4DecodeCtx(self: *MetalGgufMacos, ctx: *Gemma4DecodeCtxImpl) void {
        if (ctx.params_buf) |b| self.objc.release(b);
        ctx.params_buf = null;
        for (0..ctx.n_kv_layers) |l| {
            if (ctx.k_cache_bufs[l]) |b| self.objc.release(b);
            if (ctx.v_cache_bufs[l]) |b| self.objc.release(b);
            ctx.k_cache_bufs[l] = null;
            ctx.v_cache_bufs[l] = null;
        }
    }

    /// Execute full 1-pass Gemma 4 / Gemma 3 decode step in a SINGLE Metal CommandBuffer.
    pub fn runGemma4DecodeStep(
        self: *MetalGgufMacos,
        ctx: *const Gemma4DecodeCtxImpl,
        pos: usize,
        h_emb: []const f32,
        ple_tok_in: ?[]const f32,
        logits_out: []f32,
    ) bool {
        const cfg = ctx.cfg;
        if (pos >= cfg.max_seq_len or h_emb.len != cfg.hidden_size or logits_out.len != cfg.vocab_size) return false;
        const params_buf = ctx.params_buf orelse return false;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const H = cfg.hidden_size;
        const max_hd = @max(cfg.head_dim, cfg.global_head_dim);
        const max_mlp = if (cfg.use_double_wide_mlp) cfg.intermediate_size * 2 else cfg.intermediate_size;
        const ple_total = if (cfg.has_ple) cfg.num_layers * cfg.ple_dim else 1;

        const h_bytes = ParamPacker.align256(H * @sizeOf(f32));
        const q_bytes = ParamPacker.align256(cfg.num_heads * max_hd * @sizeOf(f32));
        const kv_bytes = ParamPacker.align256(cfg.num_kv_heads * max_hd * @sizeOf(f32));
        const mlp_bytes = ParamPacker.align256(max_mlp * @sizeOf(f32));
        const ple_bytes = ParamPacker.align256(ple_total * @sizeOf(f32));
        const ple_d_bytes = ParamPacker.align256(@max(cfg.ple_dim, 1) * @sizeOf(f32));
        const logits_bytes = ParamPacker.align256(cfg.vocab_size * @sizeOf(f32));

        const off_h: usize = 0;
        const off_norm: usize = off_h + h_bytes;
        const off_q: usize = off_norm + h_bytes;
        const off_k: usize = off_q + q_bytes;
        const off_v: usize = off_k + kv_bytes;
        const off_attn: usize = off_v + kv_bytes;
        const off_o: usize = off_attn + q_bytes;
        const off_gate: usize = off_o + h_bytes;
        const off_up: usize = off_gate + mlp_bytes;
        const off_ple_tok: usize = off_up + mlp_bytes;
        const off_ple_mod: usize = off_ple_tok + ple_bytes;
        const off_ple_gate: usize = off_ple_mod + ple_bytes;
        const off_logits: usize = off_ple_gate + ple_d_bytes;
        const ws_total = off_logits + logits_bytes;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return false;
        const ws_raw = self.bufferContents(ws_buf) orelse return false;
        const ws_bytes: [*]u8 = @ptrCast(ws_raw);

        @memcpy(ws_bytes[off_h .. off_h + H * @sizeOf(f32)], std.mem.sliceAsBytes(h_emb));
        if (cfg.has_ple) {
            const pt = ple_tok_in orelse return false;
            @memcpy(ws_bytes[off_ple_tok .. off_ple_tok + ple_total * @sizeOf(f32)], std.mem.sliceAsBytes(pt));
        }

        var temp_bufs_arr: [1024]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        defer {
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
        const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

        const rms_h_p = RmsNormParams{ .t_len = 1, .d_model = @intCast(H), .eps = cfg.rms_norm_eps };
        const axpy_h_p = ElemScaleParams{ .n = @intCast(H), .scale = 1.0 };
        const h_tg = (H + 255) / 256;

        // 1. PLE model projection + norm + combine
        if (cfg.has_ple) {
            const pmp = ctx.ple_model_proj orelse {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            };
            if (!self.encodeWeightMatMul(enc, pmp, ws_buf, off_h, off_ple_mod, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(H)));
            const sc_p = ElemScaleParams{ .n = @intCast(ple_total), .scale = inv_sqrt_h };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_scale);
            self.setBuf(enc, ws_buf, off_ple_mod, 0);
            self.setBytes(enc, &sc_p, @sizeOf(ElemScaleParams), 1);
            self.dispatchTG(enc, .{ .width = (ple_total + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            const rms_ple_p = RmsNormParams{ .t_len = @intCast(cfg.num_layers), .d_model = @intCast(cfg.ple_dim), .eps = cfg.rms_norm_eps };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_ple_mod, 0);
            self.setBuf(enc, ws_buf, off_ple_mod, 1);
            self.setBuf(enc, params_buf, ctx.o_ple_proj_norm, 2);
            self.setBytes(enc, &rms_ple_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = cfg.num_layers, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            const add_p = ElemScaleParams{ .n = @intCast(ple_total), .scale = 1.0 };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_ple_tok, 0);
            self.setBuf(enc, ws_buf, off_ple_mod, 1);
            self.setBytes(enc, &add_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = (ple_total + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            const sc2_p = ElemScaleParams{ .n = @intCast(ple_total), .scale = 1.0 / @sqrt(2.0) };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_scale);
            self.setBuf(enc, ws_buf, off_ple_tok, 0);
            self.setBytes(enc, &sc2_p, @sizeOf(ElemScaleParams), 1);
            self.dispatchTG(enc, .{ .width = (ple_total + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        // 2. All transformer layers in 1 CommandBuffer
        const first_shared = cfg.num_layers -| cfg.num_kv_shared_layers;
        for (0..cfg.num_layers) |l| {
            const lw = ctx.layers[l];
            const is_full = cfg.layer_is_full[l];
            const hd = if (is_full) cfg.global_head_dim else cfg.head_dim;
            const rotary_dim: u32 = if (is_full)
                @intFromFloat(@round(@as(f32, @floatFromInt(hd)) * cfg.partial_rotary_factor_full))
            else
                @intCast(hd);
            const mlp_dim = if (cfg.use_double_wide_mlp and l >= first_shared) cfg.intermediate_size * 2 else cfg.intermediate_size;
            const kv_src = cfg.kv_source_layer[l];
            const k_cbuf = ctx.k_cache_bufs[kv_src] orelse {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            };
            const v_cbuf = ctx.v_cache_bufs[kv_src] orelse {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            };

            // 2a. input_ln -> Q (+ K, V if not shared)
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_h, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, lw.o_input_ln, 2);
            self.setBytes(enc, &rms_h_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, lw.q_proj, ws_buf, off_norm, off_q, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            if (l < first_shared) {
                if (!self.encodeWeightMatMul(enc, lw.k_proj, ws_buf, off_norm, off_k, params_buf, 0, false, 1, &temp_bufs, &temp_count) or
                    !self.encodeWeightMatMul(enc, lw.v_proj, ws_buf, off_norm, off_v, params_buf, 0, false, 1, &temp_bufs, &temp_count))
                {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }
            }

            // 2b. QK-norm + RoPE + V-norm + KV cache write
            const qkv_p = Gemma4QkvParamsHost{
                .n_heads = @intCast(cfg.num_heads),
                .n_kv_heads = @intCast(cfg.num_kv_heads),
                .head_dim = @intCast(hd),
                .rotary_dim = rotary_dim,
                .pos = @intCast(pos),
                .max_seq_len = @intCast(cfg.max_seq_len),
                .write_kv = if (l < first_shared) 1 else 0,
                .has_q_norm = if (lw.has_q_norm) 1 else 0,
                .has_k_norm = if (lw.has_k_norm) 1 else 0,
                .has_v_norm = if (cfg.has_ple) 1 else 0,
                .eps = cfg.rms_norm_eps,
                .rope_theta = if (is_full) cfg.rope_theta_full else cfg.rope_theta_sliding,
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gemma4_qkv);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, ws_buf, off_k, 1);
            self.setBuf(enc, ws_buf, off_v, 2);
            self.setBuf(enc, params_buf, lw.o_q_norm, 3);
            self.setBuf(enc, params_buf, lw.o_k_norm, 4);
            self.setBuf(enc, k_cbuf, 0, 5);
            self.setBuf(enc, v_cbuf, 0, 6);
            self.setBytes(enc, &qkv_p, @sizeOf(Gemma4QkvParamsHost), 7);
            const qkv_tgs = cfg.num_heads + (if (l < first_shared) cfg.num_kv_heads else 0);
            self.dispatchTG(enc, .{ .width = qkv_tgs, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 2c. SWA/Full Attention
            const start_pos: usize = if (!is_full and pos >= cfg.sliding_window) pos + 1 - cfg.sliding_window else 0;
            const attn_p = Gemma4AttnParamsHost{
                .n_heads = @intCast(cfg.num_heads),
                .n_kv_heads = @intCast(cfg.num_kv_heads),
                .head_dim = @intCast(hd),
                .start_pos = @intCast(start_pos),
                .end_pos = @intCast(pos + 1),
                .max_seq_len = @intCast(cfg.max_seq_len),
                .scale = if (cfg.has_ple) 1.0 else (1.0 / @sqrt(@as(f32, @floatFromInt(hd)))),
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gemma4_attn);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, k_cbuf, 0, 1);
            self.setBuf(enc, v_cbuf, 0, 2);
            self.setBuf(enc, ws_buf, off_attn, 3);
            self.setBytes(enc, &attn_p, @sizeOf(Gemma4AttnParamsHost), 4);
            self.dispatchTG(enc, .{ .width = cfg.num_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 2d. o_proj -> post_attn_ln -> h += o
            if (!self.encodeWeightMatMul(enc, lw.o_proj, ws_buf, off_attn, off_o, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_o, 0);
            self.setBuf(enc, ws_buf, off_o, 1);
            self.setBuf(enc, params_buf, lw.o_post_attn_ln, 2);
            self.setBytes(enc, &rms_h_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_h, 0);
            self.setBuf(enc, ws_buf, off_o, 1);
            self.setBytes(enc, &axpy_h_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = h_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 2e. pre_ffn_ln -> gate + up -> GeGLU -> down -> post_ffn_ln -> h += o
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_h, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, lw.o_pre_ffn_ln, 2);
            self.setBytes(enc, &rms_h_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, lw.gate_proj, ws_buf, off_norm, off_gate, params_buf, 0, false, 1, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, lw.up_proj, ws_buf, off_norm, off_up, params_buf, 0, false, 1, &temp_bufs, &temp_count))
            {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            const geglu_p = ElemScaleParams{ .n = @intCast(mlp_dim), .scale = 1.0 };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_geglu);
            self.setBuf(enc, ws_buf, off_gate, 0);
            self.setBuf(enc, ws_buf, off_up, 1);
            self.setBytes(enc, &geglu_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = (mlp_dim + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, lw.down_proj, ws_buf, off_gate, off_o, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_o, 0);
            self.setBuf(enc, ws_buf, off_o, 1);
            self.setBuf(enc, params_buf, lw.o_post_ffn_ln, 2);
            self.setBytes(enc, &rms_h_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_h, 0);
            self.setBuf(enc, ws_buf, off_o, 1);
            self.setBytes(enc, &axpy_h_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = h_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 2f. PLE injection (Gemma 4 only)
            if (cfg.has_ple) {
                const pg = lw.ple_gate orelse {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                };
                const pp = lw.ple_proj orelse {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                };
                if (!self.encodeWeightMatMul(enc, pg, ws_buf, off_h, off_ple_gate, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }
                const ple_geglu_p = ElemScaleParams{ .n = @intCast(cfg.ple_dim), .scale = 1.0 };
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_geglu);
                self.setBuf(enc, ws_buf, off_ple_gate, 0);
                self.setBuf(enc, ws_buf, off_ple_tok + l * cfg.ple_dim * @sizeOf(f32), 1);
                self.setBytes(enc, &ple_geglu_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (cfg.ple_dim + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, pp, ws_buf, off_ple_gate, off_o, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
                self.setBuf(enc, ws_buf, off_o, 0);
                self.setBuf(enc, ws_buf, off_o, 1);
                self.setBuf(enc, params_buf, lw.o_post_ple_ln, 2);
                self.setBytes(enc, &rms_h_p, @sizeOf(RmsNormParams), 3);
                self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
                self.setBuf(enc, ws_buf, off_h, 0);
                self.setBuf(enc, ws_buf, off_o, 1);
                self.setBytes(enc, &axpy_h_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = h_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }

            // 2g. layer_scalar
            if (lw.layer_scalar != 1.0) {
                const lsc_p = ElemScaleParams{ .n = @intCast(H), .scale = lw.layer_scalar };
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_scale);
                self.setBuf(enc, ws_buf, off_h, 0);
                self.setBytes(enc, &lsc_p, @sizeOf(ElemScaleParams), 1);
                self.dispatchTG(enc, .{ .width = h_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }

        // 3. Final RMSNorm + tied LM head
        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
        self.setBuf(enc, ws_buf, off_h, 0);
        self.setBuf(enc, ws_buf, off_norm, 1);
        self.setBuf(enc, params_buf, ctx.o_final_norm, 2);
        self.setBytes(enc, &rms_h_p, @sizeOf(RmsNormParams), 3);
        self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        if (!self.encodeWeightMatMul(enc, ctx.lm_head, ws_buf, off_norm, off_logits, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
            self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
            return false;
        }

        self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        @memcpy(std.mem.sliceAsBytes(logits_out), ws_bytes[off_logits .. off_logits + cfg.vocab_size * @sizeOf(f32)]);
        return true;
    }

    pub fn initCausalLmDecodeCtx(
        self: *MetalGgufMacos,
        cfg: CausalLmGpuConfig,
        layers: []const CausalLmLayerDesc,
        final_norm: []const f32,
        lm_head: WeightDesc,
        rope_cos: []const f32,
        rope_sin: []const f32,
    ) ?CausalLmDecodeCtxImpl {
        if (layers.len == 0 or layers.len != cfg.n_layers or layers.len > MAX_GPU_DEC_LAYERS) return null;
        if (cfg.head_dim == 0 or cfg.head_dim > 128 or (cfg.head_dim & 1) != 0) return null;
        if (cfg.n_heads == 0 or cfg.n_kv_heads == 0 or (cfg.n_heads % cfg.n_kv_heads) != 0) return null;
        if (cfg.max_seq_len == 0 or cfg.vocab_size == 0 or cfg.hidden_dim == 0 or cfg.intermediate_dim == 0) return null;
        const rope_need = cfg.max_seq_len * (cfg.head_dim / 2);
        if (rope_cos.len < rope_need or rope_sin.len < rope_need) return null;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        var p_size: usize = 256;
        p_size += ParamPacker.align256(final_norm.len * 4);
        p_size += ParamPacker.align256(rope_need * 4);
        p_size += ParamPacker.align256(rope_need * 4);
        for (layers) |l| {
            p_size += ParamPacker.align256(l.input_norm.len * 4);
            if (l.q_norm) |qn| p_size += ParamPacker.align256(qn.len * 4);
            if (l.k_norm) |kn| p_size += ParamPacker.align256(kn.len * 4);
            p_size += ParamPacker.align256(l.post_attn_norm.len * 4);
        }

        const kv_elems = cfg.n_layers * cfg.n_kv_heads * cfg.max_seq_len * cfg.head_dim;
        const kv_bytes = std.mem.alignForward(usize, @max(kv_elems * @sizeOf(f32), 64), 4096);

        const params_buf = self.createSharedBuffer(std.mem.alignForward(usize, p_size, 4096)) orelse return null;
        const k_cache_buf = self.createSharedBuffer(kv_bytes) orelse {
            self.objc.release(params_buf);
            return null;
        };
        const v_cache_buf = self.createSharedBuffer(kv_bytes) orelse {
            self.objc.release(k_cache_buf);
            self.objc.release(params_buf);
            return null;
        };

        const p_raw = self.bufferContents(params_buf) orelse {
            self.objc.release(v_cache_buf);
            self.objc.release(k_cache_buf);
            self.objc.release(params_buf);
            return null;
        };
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        @memset(p_bytes[0..256], 0);
        var packer = ParamPacker{ .dst = p_bytes, .cursor = 256 };

        var ctx = CausalLmDecodeCtxImpl{
            .gpu = self,
            .cfg = cfg,
            .lm_head = lm_head,
            .o_final_norm = packer.push(final_norm),
            .o_rope_cos = packer.push(rope_cos[0..rope_need]),
            .o_rope_sin = packer.push(rope_sin[0..rope_need]),
            .params_buf = params_buf,
            .k_cache_buf = k_cache_buf,
            .v_cache_buf = v_cache_buf,
        };

        for (layers, 0..) |l, i| {
            ctx.layers[i] = .{
                .q_proj = l.q_proj,
                .k_proj = l.k_proj,
                .v_proj = l.v_proj,
                .o_proj = l.o_proj,
                .gate_proj = l.gate_proj,
                .up_proj = l.up_proj,
                .down_proj = l.down_proj,
                .o_input_norm = packer.push(l.input_norm),
                .o_q_norm = packer.pushOpt(if (cfg.use_qk_norm) l.q_norm else null),
                .o_k_norm = packer.pushOpt(if (cfg.use_qk_norm) l.k_norm else null),
                .o_post_attn_norm = packer.push(l.post_attn_norm),
                .has_q_norm = cfg.use_qk_norm and l.q_norm != null,
                .has_k_norm = cfg.use_qk_norm and l.k_norm != null,
            };
        }
        return ctx;
    }

    /// Upload prefill KV positions `0..kv_len` from CPU `[n_layers][n_kv_heads][max_seq_len][head_dim]` to GPU.
    pub fn syncCausalLmKvToGpu(
        self: *MetalGgufMacos,
        ctx: *const CausalLmDecodeCtxImpl,
        k_cpu: []const f32,
        v_cpu: []const f32,
        kv_len: usize,
    ) bool {
        if (kv_len == 0) return true;
        if (kv_len > ctx.cfg.max_seq_len) return false;
        const k_buf = ctx.k_cache_buf orelse return false;
        const v_buf = ctx.v_cache_buf orelse return false;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const k_raw = self.bufferContents(k_buf) orelse return false;
        const v_raw = self.bufferContents(v_buf) orelse return false;
        const k_dst: [*]u8 = @ptrCast(k_raw);
        const v_dst: [*]u8 = @ptrCast(v_raw);
        const k_src = std.mem.sliceAsBytes(k_cpu);
        const v_src = std.mem.sliceAsBytes(v_cpu);

        const head_stride_bytes = ctx.cfg.max_seq_len * ctx.cfg.head_dim * @sizeOf(f32);
        const copy_bytes = kv_len * ctx.cfg.head_dim * @sizeOf(f32);
        const total_heads = ctx.cfg.n_layers * ctx.cfg.n_kv_heads;
        if (k_src.len < total_heads * head_stride_bytes or v_src.len < total_heads * head_stride_bytes) return false;

        for (0..total_heads) |lh| {
            const off = lh * head_stride_bytes;
            @memcpy(k_dst[off .. off + copy_bytes], k_src[off .. off + copy_bytes]);
            @memcpy(v_dst[off .. off + copy_bytes], v_src[off .. off + copy_bytes]);
        }
        return true;
    }

    /// Copy GPU KV positions `0..kv_len` back to CPU (used only if caller switches back to CPU decode).
    pub fn syncCausalLmKvFromGpu(
        self: *MetalGgufMacos,
        ctx: *const CausalLmDecodeCtxImpl,
        k_cpu: []f32,
        v_cpu: []f32,
        kv_len: usize,
    ) bool {
        if (kv_len == 0) return true;
        if (kv_len > ctx.cfg.max_seq_len) return false;
        const k_buf = ctx.k_cache_buf orelse return false;
        const v_buf = ctx.v_cache_buf orelse return false;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const k_raw = self.bufferContents(k_buf) orelse return false;
        const v_raw = self.bufferContents(v_buf) orelse return false;
        const k_src: [*]const u8 = @ptrCast(k_raw);
        const v_src: [*]const u8 = @ptrCast(v_raw);
        const k_dst = std.mem.sliceAsBytes(k_cpu);
        const v_dst = std.mem.sliceAsBytes(v_cpu);

        const head_stride_bytes = ctx.cfg.max_seq_len * ctx.cfg.head_dim * @sizeOf(f32);
        const copy_bytes = kv_len * ctx.cfg.head_dim * @sizeOf(f32);
        const total_heads = ctx.cfg.n_layers * ctx.cfg.n_kv_heads;
        if (k_dst.len < total_heads * head_stride_bytes or v_dst.len < total_heads * head_stride_bytes) return false;

        for (0..total_heads) |lh| {
            const off = lh * head_stride_bytes;
            @memcpy(k_dst[off .. off + copy_bytes], k_src[off .. off + copy_bytes]);
            @memcpy(v_dst[off .. off + copy_bytes], v_src[off .. off + copy_bytes]);
        }
        return true;
    }

    /// Execute a full 1-pass CausalLm autoregressive decode step (all layers + final_norm + lm_head + argmax)
    /// in a single Metal CommandBuffer, reading only 4 bytes (`u32` token ID) back to CPU.
    pub fn runCausalLmDecodeStep(
        self: *MetalGgufMacos,
        ctx: *const CausalLmDecodeCtxImpl,
        pos: usize,
        emb: []const f32,
    ) ?u32 {
        const cfg = ctx.cfg;
        if (pos >= cfg.max_seq_len or emb.len < cfg.hidden_dim) return null;
        const params_buf = ctx.params_buf orelse return null;
        const k_cache_buf = ctx.k_cache_buf orelse return null;
        const v_cache_buf = ctx.v_cache_buf orelse return null;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const h_bytes = ParamPacker.align256(cfg.hidden_dim * @sizeOf(f32));
        const q_bytes = ParamPacker.align256(q_dim * @sizeOf(f32));
        const kv_bytes = ParamPacker.align256(kv_dim * @sizeOf(f32));
        const inter_bytes = ParamPacker.align256(cfg.intermediate_dim * @sizeOf(f32));
        const logits_bytes = ParamPacker.align256(cfg.vocab_size * @sizeOf(f32));

        const off_x: usize = 0;
        const off_norm: usize = off_x + h_bytes;
        const off_proj: usize = off_norm + h_bytes;
        const off_q: usize = off_proj + h_bytes;
        const off_k: usize = off_q + q_bytes;
        const off_v: usize = off_k + kv_bytes;
        const off_attn: usize = off_v + kv_bytes;
        const off_gate: usize = off_attn + q_bytes;
        const off_up: usize = off_gate + inter_bytes;
        const off_logits: usize = off_up + inter_bytes;
        const off_argmax: usize = off_logits + logits_bytes;
        const ws_total: usize = off_argmax + 256;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return null;
        const ws_raw = self.bufferContents(ws_buf) orelse return null;
        const ws_bytes: [*]u8 = @ptrCast(ws_raw);

        // Upload single token embedding [hidden_dim]
        @memcpy(ws_bytes[off_x .. off_x + cfg.hidden_dim * @sizeOf(f32)], std.mem.sliceAsBytes(emb[0..cfg.hidden_dim]));

        var temp_bufs_arr: [1024]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        defer {
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return null;
        const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return null;

        const rms_p = RmsNormParams{ .t_len = 1, .d_model = @intCast(cfg.hidden_dim), .eps = cfg.rms_norm_eps };
        const axpy_h_p = ElemScaleParams{ .n = @intCast(cfg.hidden_dim), .scale = 1.0 };
        const swiglu_p = ElemScaleParams{ .n = @intCast(cfg.intermediate_dim), .scale = 1.0 };
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const h_tg = (cfg.hidden_dim + 255) / 256;
        const inter_tg = (cfg.intermediate_dim + 255) / 256;

        for (ctx.layers[0..cfg.n_layers], 0..) |l, li| {
            // 1. Input RMSNorm
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, l.o_input_norm, 2);
            self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 2. Q / K / V projections
            if (!self.encodeWeightMatMul(enc, l.q_proj, ws_buf, off_norm, off_q, params_buf, 0, false, 1, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.k_proj, ws_buf, off_norm, off_k, params_buf, 0, false, 1, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.v_proj, ws_buf, off_norm, off_v, params_buf, 0, false, 1, &temp_bufs, &temp_count))
            {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }

            // 3. QK-RMSNorm + NEOX RoPE at pos + write K/V into persistent GPU KV-cache
            const qkr_p = QkNormRopeKvParams{
                .n_heads = @intCast(cfg.n_heads),
                .n_kv_heads = @intCast(cfg.n_kv_heads),
                .head_dim = @intCast(cfg.head_dim),
                .pos = @intCast(pos),
                .max_seq_len = @intCast(cfg.max_seq_len),
                .layer_idx = @intCast(li),
                .eps = cfg.rms_norm_eps,
                .has_q_norm = if (l.has_q_norm) 1 else 0,
                .has_k_norm = if (l.has_k_norm) 1 else 0,
                .apply_rope = 1,
                .write_kv = 1,
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_qknorm_rope_kv);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, ws_buf, off_k, 1);
            self.setBuf(enc, ws_buf, off_v, 2);
            self.setBuf(enc, params_buf, l.o_q_norm, 3);
            self.setBuf(enc, params_buf, l.o_k_norm, 4);
            self.setBuf(enc, params_buf, ctx.o_rope_cos, 5);
            self.setBuf(enc, params_buf, ctx.o_rope_sin, 6);
            self.setBuf(enc, k_cache_buf, 0, 7);
            self.setBuf(enc, v_cache_buf, 0, 8);
            self.setBytes(enc, &qkr_p, @sizeOf(QkNormRopeKvParams), 9);
            self.dispatchTG(enc, .{ .width = cfg.n_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 4. Causal GQA decode attention over 0..pos+1
            const attn_p = GqaDecodeAttnParams{
                .n_heads = @intCast(cfg.n_heads),
                .n_kv_heads = @intCast(cfg.n_kv_heads),
                .head_dim = @intCast(cfg.head_dim),
                .kv_len = @intCast(pos + 1),
                .kv_stride = @intCast(cfg.max_seq_len),
                .layer_idx = @intCast(li),
                .scale = attn_scale,
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gqa_decode_attn);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, k_cache_buf, 0, 1);
            self.setBuf(enc, v_cache_buf, 0, 2);
            self.setBuf(enc, ws_buf, off_attn, 3);
            self.setBytes(enc, &attn_p, @sizeOf(GqaDecodeAttnParams), 4);
            self.dispatchTG(enc, .{ .width = cfg.n_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 5. O projection + residual
            if (!self.encodeWeightMatMul(enc, l.o_proj, ws_buf, off_attn, off_proj, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_h_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = h_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 6. Post-attention RMSNorm
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, l.o_post_attn_norm, 2);
            self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 7. SwiGLU MLP + residual
            if (!self.encodeWeightMatMul(enc, l.gate_proj, ws_buf, off_norm, off_gate, params_buf, 0, false, 1, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.up_proj, ws_buf, off_norm, off_up, params_buf, 0, false, 1, &temp_bufs, &temp_count))
            {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_swiglu);
            self.setBuf(enc, ws_buf, off_gate, 0);
            self.setBuf(enc, ws_buf, off_up, 1);
            self.setBytes(enc, &swiglu_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = inter_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.down_proj, ws_buf, off_gate, off_proj, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_h_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = h_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        // 8. Final RMSNorm -> lm_head -> GPU argmax
        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
        self.setBuf(enc, ws_buf, off_x, 0);
        self.setBuf(enc, ws_buf, off_norm, 1);
        self.setBuf(enc, params_buf, ctx.o_final_norm, 2);
        self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
        self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        if (!self.encodeWeightMatMul(enc, ctx.lm_head, ws_buf, off_norm, off_logits, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
            self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
            return null;
        }

        const ap = ArgmaxParams{ .n = @intCast(cfg.vocab_size) };
        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_argmax);
        self.setBuf(enc, ws_buf, off_logits, 0);
        self.setBuf(enc, ws_buf, off_argmax, 1);
        self.setBytes(enc, &ap, @sizeOf(ArgmaxParams), 2);
        self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        var next_tok: u32 = 0;
        @memcpy(std.mem.asBytes(&next_tok), ws_bytes[off_argmax .. off_argmax + @sizeOf(u32)]);
        return next_tok;
    }

    const CohereDecGpuLayerMeta = struct {
        attn_q: WeightDesc,
        attn_k: WeightDesc,
        attn_v: WeightDesc,
        attn_out: WeightDesc,
        cross_q: WeightDesc,
        cross_out: WeightDesc,
        ffn_gate: WeightDesc,
        ffn_up: WeightDesc,
        ffn_down: WeightDesc,
        o_attn_norm: usize,
        o_self_q_norm: usize,
        o_self_k_norm: usize,
        o_cross_norm: usize,
        o_cross_q_norm: usize,
        o_ffn_norm: usize,
        has_self_q_norm: bool,
        has_self_k_norm: bool,
        has_cross_q_norm: bool,
    };

    pub const CohereDecodeCtxImpl = struct {
        gpu: *MetalGgufMacos,
        cfg: CohereDecGpuConfig,
        layers: [MAX_GPU_DEC_LAYERS]CohereDecGpuLayerMeta = undefined,
        lm_head: WeightDesc,
        o_final_norm: usize,
        o_rope_cos: usize,
        o_rope_sin: usize,
        params_buf: ?*anyopaque = null,
        self_k_buf: ?*anyopaque = null,
        self_v_buf: ?*anyopaque = null,
        cross_k_buf: ?*anyopaque = null,
        cross_k_cap: usize = 0,
        cross_v_buf: ?*anyopaque = null,
        cross_v_cap: usize = 0,

        pub fn deinit(self: *CohereDecodeCtxImpl) void {
            self.gpu.spin_lock.lock();
            defer self.gpu.spin_lock.unlock();
            const pool = self.gpu.objc.autoreleasePoolPush();
            defer self.gpu.objc.autoreleasePoolPop(pool);
            if (self.params_buf) |b| self.gpu.objc.release(b);
            if (self.self_k_buf) |b| self.gpu.objc.release(b);
            if (self.self_v_buf) |b| self.gpu.objc.release(b);
            if (self.cross_k_buf) |b| self.gpu.objc.release(b);
            if (self.cross_v_buf) |b| self.gpu.objc.release(b);
            self.params_buf = null;
            self.self_k_buf = null;
            self.self_v_buf = null;
            self.cross_k_buf = null;
            self.cross_v_buf = null;
            self.cross_k_cap = 0;
            self.cross_v_cap = 0;
        }
    };

    /// Allocate persistent GPU self-KV and upload Cohere decoder 1D norm/RoPE parameters ONCE.
    pub fn initCohereDecodeCtx(
        self: *MetalGgufMacos,
        cfg: CohereDecGpuConfig,
        layers: []const CohereDecLayerDesc,
        final_norm: []const f32,
        lm_head: WeightDesc,
        rope_cos: []const f32,
        rope_sin: []const f32,
    ) ?CohereDecodeCtxImpl {
        if (layers.len == 0 or layers.len != cfg.n_layers or layers.len > MAX_GPU_DEC_LAYERS) return null;
        if (cfg.head_dim == 0 or cfg.head_dim > 128 or (cfg.head_dim & 1) != 0) return null;
        if (cfg.n_heads == 0 or cfg.n_kv_heads == 0 or cfg.n_cross_kv_heads == 0) return null;
        if ((cfg.n_heads % cfg.n_kv_heads) != 0 or (cfg.n_heads % cfg.n_cross_kv_heads) != 0) return null;
        if (cfg.n_heads * cfg.head_dim != cfg.d_model) return null;
        if (cfg.max_seq_len == 0 or cfg.vocab_size == 0 or cfg.d_model == 0 or cfg.d_ff == 0) return null;
        const rope_need = cfg.max_seq_len * (cfg.head_dim / 2);
        if (rope_cos.len < rope_need or rope_sin.len < rope_need) return null;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        var p_size: usize = 256;
        p_size += ParamPacker.align256(final_norm.len * 4);
        p_size += ParamPacker.align256(rope_need * 4);
        p_size += ParamPacker.align256(rope_need * 4);
        for (layers) |l| {
            p_size += ParamPacker.align256(l.attn_norm.len * 4);
            if (l.self_q_norm) |b| p_size += ParamPacker.align256(b.len * 4);
            if (l.self_k_norm) |b| p_size += ParamPacker.align256(b.len * 4);
            p_size += ParamPacker.align256(l.cross_norm.len * 4);
            if (l.cross_q_norm) |b| p_size += ParamPacker.align256(b.len * 4);
            p_size += ParamPacker.align256(l.ffn_norm.len * 4);
        }

        const kv_elems = cfg.n_layers * cfg.n_kv_heads * cfg.max_seq_len * cfg.head_dim;
        const kv_bytes = std.mem.alignForward(usize, @max(kv_elems * @sizeOf(f32), 64), 4096);

        const params_buf = self.createSharedBuffer(std.mem.alignForward(usize, p_size, 4096)) orelse return null;
        const self_k_buf = self.createSharedBuffer(kv_bytes) orelse {
            self.objc.release(params_buf);
            return null;
        };
        const self_v_buf = self.createSharedBuffer(kv_bytes) orelse {
            self.objc.release(self_k_buf);
            self.objc.release(params_buf);
            return null;
        };

        const p_raw = self.bufferContents(params_buf) orelse {
            self.objc.release(self_v_buf);
            self.objc.release(self_k_buf);
            self.objc.release(params_buf);
            return null;
        };
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        @memset(p_bytes[0..256], 0);
        var packer = ParamPacker{ .dst = p_bytes, .cursor = 256 };

        var ctx = CohereDecodeCtxImpl{
            .gpu = self,
            .cfg = cfg,
            .lm_head = lm_head,
            .o_final_norm = packer.push(final_norm),
            .o_rope_cos = packer.push(rope_cos[0..rope_need]),
            .o_rope_sin = packer.push(rope_sin[0..rope_need]),
            .params_buf = params_buf,
            .self_k_buf = self_k_buf,
            .self_v_buf = self_v_buf,
        };

        for (layers, 0..) |l, i| {
            ctx.layers[i] = .{
                .attn_q = l.attn_q,
                .attn_k = l.attn_k,
                .attn_v = l.attn_v,
                .attn_out = l.attn_out,
                .cross_q = l.cross_q,
                .cross_out = l.cross_out,
                .ffn_gate = l.ffn_gate,
                .ffn_up = l.ffn_up,
                .ffn_down = l.ffn_down,
                .o_attn_norm = packer.push(l.attn_norm),
                .o_self_q_norm = packer.pushOpt(l.self_q_norm),
                .o_self_k_norm = packer.pushOpt(l.self_k_norm),
                .o_cross_norm = packer.push(l.cross_norm),
                .o_cross_q_norm = packer.pushOpt(l.cross_q_norm),
                .o_ffn_norm = packer.push(l.ffn_norm),
                .has_self_q_norm = l.self_q_norm != null,
                .has_self_k_norm = l.self_k_norm != null,
                .has_cross_q_norm = l.cross_q_norm != null,
            };
        }
        return ctx;
    }

    /// Upload precomputed cross-attention K/V `[n_layers][n_cross_kv][t_enc][head_dim]` ONCE per chunk.
    pub fn uploadCohereCrossKv(
        self: *MetalGgufMacos,
        ctx: *CohereDecodeCtxImpl,
        t_enc: usize,
        cross_k: []const f32,
        cross_v: []const f32,
    ) bool {
        if (t_enc == 0) return false;
        const need_elems = ctx.cfg.n_layers * ctx.cfg.n_cross_kv_heads * t_enc * ctx.cfg.head_dim;
        if (cross_k.len < need_elems or cross_v.len < need_elems) return false;
        const need_bytes = need_elems * @sizeOf(f32);

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const ck_buf = self.ensureScratch(&ctx.cross_k_buf, &ctx.cross_k_cap, need_bytes) orelse return false;
        const cv_buf = self.ensureScratch(&ctx.cross_v_buf, &ctx.cross_v_cap, need_bytes) orelse return false;
        const ck_raw = self.bufferContents(ck_buf) orelse return false;
        const cv_raw = self.bufferContents(cv_buf) orelse return false;

        @memcpy(@as([*]u8, @ptrCast(ck_raw))[0..need_bytes], std.mem.sliceAsBytes(cross_k[0..need_elems]));
        @memcpy(@as([*]u8, @ptrCast(cv_raw))[0..need_bytes], std.mem.sliceAsBytes(cross_v[0..need_elems]));
        return true;
    }

    /// Execute a full 1-pass Cohere decoder step (all layers + optional final_norm + lm_head + argmax)
    /// in a single Metal CommandBuffer with persistent GPU self-KV and cross-KV, copying only 4 bytes (`u32`) to CPU.
    pub fn runCohereDecodeStep(
        self: *MetalGgufMacos,
        ctx: *const CohereDecodeCtxImpl,
        pos: usize,
        emb: []const f32,
        t_enc: usize,
        compute_logits: bool,
    ) ?u32 {
        const cfg = ctx.cfg;
        if (pos >= cfg.max_seq_len or t_enc == 0 or emb.len < cfg.d_model) return null;
        const params_buf = ctx.params_buf orelse return null;
        const self_k_buf = ctx.self_k_buf orelse return null;
        const self_v_buf = ctx.self_v_buf orelse return null;
        const cross_k_buf = ctx.cross_k_buf orelse return null;
        const cross_v_buf = ctx.cross_v_buf orelse return null;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const d_bytes = ParamPacker.align256(cfg.d_model * @sizeOf(f32));
        const kv_bytes = ParamPacker.align256(kv_dim * @sizeOf(f32));
        const ff_bytes = ParamPacker.align256(cfg.d_ff * @sizeOf(f32));
        const logits_bytes = ParamPacker.align256(cfg.vocab_size * @sizeOf(f32));

        const off_x: usize = 0;
        const off_norm: usize = off_x + d_bytes;
        const off_proj: usize = off_norm + d_bytes;
        const off_q: usize = off_proj + d_bytes;
        const off_k: usize = off_q + d_bytes;
        const off_v: usize = off_k + kv_bytes;
        const off_attn: usize = off_v + kv_bytes;
        const off_gate: usize = off_attn + d_bytes;
        const off_up: usize = off_gate + ff_bytes;
        const off_logits: usize = off_up + ff_bytes;
        const off_argmax: usize = off_logits + logits_bytes;
        const ws_total: usize = off_argmax + 256;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return null;
        const ws_raw = self.bufferContents(ws_buf) orelse return null;
        const ws_bytes: [*]u8 = @ptrCast(ws_raw);

        @memcpy(ws_bytes[off_x .. off_x + cfg.d_model * @sizeOf(f32)], std.mem.sliceAsBytes(emb[0..cfg.d_model]));

        var temp_bufs_arr: [1024]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        defer {
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return null;
        const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return null;

        const rms_p = RmsNormParams{ .t_len = 1, .d_model = @intCast(cfg.d_model), .eps = cfg.rms_norm_eps };
        const axpy_d_p = ElemScaleParams{ .n = @intCast(cfg.d_model), .scale = 1.0 };
        const swiglu_p = ElemScaleParams{ .n = @intCast(cfg.d_ff), .scale = 1.0 };
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const d_tg = (cfg.d_model + 255) / 256;
        const ff_tg = (cfg.d_ff + 255) / 256;

        for (ctx.layers[0..cfg.n_layers], 0..) |l, li| {
            // 1. Self-Attention: RMSNorm -> Q/K/V -> QK-Norm+RoPE+KV write -> GQA attn -> Out + res
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, l.o_attn_norm, 2);
            self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.attn_q, ws_buf, off_norm, off_q, params_buf, 0, false, 1, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.attn_k, ws_buf, off_norm, off_k, params_buf, 0, false, 1, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.attn_v, ws_buf, off_norm, off_v, params_buf, 0, false, 1, &temp_bufs, &temp_count))
            {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }

            const self_qkr_p = QkNormRopeKvParams{
                .n_heads = @intCast(cfg.n_heads),
                .n_kv_heads = @intCast(cfg.n_kv_heads),
                .head_dim = @intCast(cfg.head_dim),
                .pos = @intCast(pos),
                .max_seq_len = @intCast(cfg.max_seq_len),
                .layer_idx = @intCast(li),
                .eps = cfg.rms_norm_eps,
                .has_q_norm = if (l.has_self_q_norm) 1 else 0,
                .has_k_norm = if (l.has_self_k_norm) 1 else 0,
                .apply_rope = 1,
                .write_kv = 1,
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_qknorm_rope_kv);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, ws_buf, off_k, 1);
            self.setBuf(enc, ws_buf, off_v, 2);
            self.setBuf(enc, params_buf, l.o_self_q_norm, 3);
            self.setBuf(enc, params_buf, l.o_self_k_norm, 4);
            self.setBuf(enc, params_buf, ctx.o_rope_cos, 5);
            self.setBuf(enc, params_buf, ctx.o_rope_sin, 6);
            self.setBuf(enc, self_k_buf, 0, 7);
            self.setBuf(enc, self_v_buf, 0, 8);
            self.setBytes(enc, &self_qkr_p, @sizeOf(QkNormRopeKvParams), 9);
            self.dispatchTG(enc, .{ .width = cfg.n_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            const self_attn_p = GqaDecodeAttnParams{
                .n_heads = @intCast(cfg.n_heads),
                .n_kv_heads = @intCast(cfg.n_kv_heads),
                .head_dim = @intCast(cfg.head_dim),
                .kv_len = @intCast(pos + 1),
                .kv_stride = @intCast(cfg.max_seq_len),
                .layer_idx = @intCast(li),
                .scale = attn_scale,
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gqa_decode_attn);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, self_k_buf, 0, 1);
            self.setBuf(enc, self_v_buf, 0, 2);
            self.setBuf(enc, ws_buf, off_attn, 3);
            self.setBytes(enc, &self_attn_p, @sizeOf(GqaDecodeAttnParams), 4);
            self.dispatchTG(enc, .{ .width = cfg.n_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.attn_out, ws_buf, off_attn, off_proj, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_d_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = d_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 2. Cross-Attention: RMSNorm -> Cross-Q -> optional Q-Norm -> Cross GQA attn -> Out + res
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, l.o_cross_norm, 2);
            self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.cross_q, ws_buf, off_norm, off_q, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }

            if (l.has_cross_q_norm) {
                const cross_qkr_p = QkNormRopeKvParams{
                    .n_heads = @intCast(cfg.n_heads),
                    .n_kv_heads = 0,
                    .head_dim = @intCast(cfg.head_dim),
                    .pos = 0,
                    .max_seq_len = 1,
                    .layer_idx = 0,
                    .eps = cfg.rms_norm_eps,
                    .has_q_norm = 1,
                    .has_k_norm = 0,
                    .apply_rope = 0,
                    .write_kv = 0,
                };
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_qknorm_rope_kv);
                self.setBuf(enc, ws_buf, off_q, 0);
                self.setBuf(enc, ws_buf, off_k, 1);
                self.setBuf(enc, ws_buf, off_v, 2);
                self.setBuf(enc, params_buf, l.o_cross_q_norm, 3);
                self.setBuf(enc, params_buf, 0, 4);
                self.setBuf(enc, params_buf, ctx.o_rope_cos, 5);
                self.setBuf(enc, params_buf, ctx.o_rope_sin, 6);
                self.setBuf(enc, self_k_buf, 0, 7);
                self.setBuf(enc, self_v_buf, 0, 8);
                self.setBytes(enc, &cross_qkr_p, @sizeOf(QkNormRopeKvParams), 9);
                self.dispatchTG(enc, .{ .width = cfg.n_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            }

            const cross_attn_p = GqaDecodeAttnParams{
                .n_heads = @intCast(cfg.n_heads),
                .n_kv_heads = @intCast(cfg.n_cross_kv_heads),
                .head_dim = @intCast(cfg.head_dim),
                .kv_len = @intCast(t_enc),
                .kv_stride = @intCast(t_enc),
                .layer_idx = @intCast(li),
                .scale = attn_scale,
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gqa_decode_attn);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, cross_k_buf, 0, 1);
            self.setBuf(enc, cross_v_buf, 0, 2);
            self.setBuf(enc, ws_buf, off_attn, 3);
            self.setBytes(enc, &cross_attn_p, @sizeOf(GqaDecodeAttnParams), 4);
            self.dispatchTG(enc, .{ .width = cfg.n_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.cross_out, ws_buf, off_attn, off_proj, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_d_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = d_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 3. SwiGLU FFN: RMSNorm -> Gate/Up -> SwiGLU -> Down + res
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, l.o_ffn_norm, 2);
            self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.ffn_gate, ws_buf, off_norm, off_gate, params_buf, 0, false, 1, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.ffn_up, ws_buf, off_norm, off_up, params_buf, 0, false, 1, &temp_bufs, &temp_count))
            {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_swiglu);
            self.setBuf(enc, ws_buf, off_gate, 0);
            self.setBuf(enc, ws_buf, off_up, 1);
            self.setBytes(enc, &swiglu_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = ff_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.ffn_down, ws_buf, off_gate, off_proj, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_d_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = d_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        if (compute_logits) {
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, ctx.o_final_norm, 2);
            self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, ctx.lm_head, ws_buf, off_norm, off_logits, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return null;
            }

            const ap = ArgmaxParams{ .n = @intCast(cfg.vocab_size) };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_argmax);
            self.setBuf(enc, ws_buf, off_logits, 0);
            self.setBuf(enc, ws_buf, off_argmax, 1);
            self.setBytes(enc, &ap, @sizeOf(ArgmaxParams), 2);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        if (!compute_logits) return 0;
        var next_tok: u32 = 0;
        @memcpy(std.mem.asBytes(&next_tok), ws_bytes[off_argmax .. off_argmax + @sizeOf(u32)]);
        return next_tok;
    }

    /// Run the entire Whisper Bidirectional Audio Transformer encoder + final LayerNorm (`ln_post`)
    /// on Metal GPU with 0 inter-layer CPU copies and a single `waitUntilCompleted` on the last command buffer.
    /// Reads `x_io[0 .. t_len * d_model]`, overwrites `x_io` with final-LayerNorm'd output on success.
    pub fn runWhisperEncoder(
        self: *MetalGgufMacos,
        x_io: []f32,
        t_len: usize,
        cfg: WhisperEncConfig,
        layers: []const WhisperEncLayerDesc,
        ln_post_w: []const f32,
        ln_post_b: []const f32,
    ) bool {
        if (t_len == 0) return true;
        if (layers.len == 0) return false;
        if (cfg.d_model == 0 or cfg.d_ff == 0 or cfg.n_heads == 0) return false;
        if (cfg.head_dim == 0 or cfg.head_dim > 256) return false;
        if (cfg.n_heads * cfg.head_dim != cfg.d_model) return false;
        if (t_len > std.math.maxInt(u32) or cfg.d_model > std.math.maxInt(u32) or cfg.d_ff > std.math.maxInt(u32)) return false;

        const td = std.math.mul(usize, t_len, cfg.d_model) catch return false;
        const tff = std.math.mul(usize, t_len, cfg.d_ff) catch return false;
        if (td > std.math.maxInt(u32) or tff > std.math.maxInt(u32)) return false;
        if (x_io.len < td or ln_post_w.len < cfg.d_model or ln_post_b.len < cfg.d_model) return false;

        for (layers) |l| {
            if (l.attn_ln_w.len < cfg.d_model or l.attn_ln_b.len < cfg.d_model) return false;
            if (l.mlp_ln_w.len < cfg.d_model or l.mlp_ln_b.len < cfg.d_model) return false;
            if (l.attn_q_b) |b| if (b.len < l.attn_q.out_dim) return false;
            if (l.attn_v_b) |b| if (b.len < l.attn_v.out_dim) return false;
            if (l.attn_out_b) |b| if (b.len < l.attn_out.out_dim) return false;
            if (l.mlp_0_b) |b| if (b.len < l.mlp_0.out_dim) return false;
            if (l.mlp_2_b) |b| if (b.len < l.mlp_2.out_dim) return false;
        }

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const td_bytes = std.mem.alignForward(usize, td * @sizeOf(f32), 256);
        const tff_bytes = std.mem.alignForward(usize, tff * @sizeOf(f32), 256);

        const off_x: usize = 0;
        const off_norm: usize = off_x + td_bytes;
        const off_proj: usize = off_norm + td_bytes;
        const off_q: usize = off_proj + td_bytes;
        const off_k: usize = off_q + td_bytes;
        const off_v: usize = off_k + td_bytes;
        const off_ffn: usize = off_v + td_bytes;
        const ws_total: usize = off_ffn + tff_bytes;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return false;
        const ws_raw = self.bufferContents(ws_buf) orelse return false;

        var p_size: usize = 256; // slot 0 = dummy zero padding for null optional biases
        p_size += ParamPacker.align256(cfg.d_model * @sizeOf(f32));
        p_size += ParamPacker.align256(cfg.d_model * @sizeOf(f32));
        for (layers) |l| {
            p_size += ParamPacker.align256(l.attn_ln_w.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.attn_ln_b.len * @sizeOf(f32));
            if (l.attn_q_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            if (l.attn_v_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            if (l.attn_out_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.mlp_ln_w.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.mlp_ln_b.len * @sizeOf(f32));
            if (l.mlp_0_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            if (l.mlp_2_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
        }

        const params_buf = self.ensureScratch(&self.params_buf, &self.params_cap, p_size) orelse return false;
        const p_raw = self.bufferContents(params_buf) orelse return false;
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        @memset(p_bytes[0..256], 0);
        var packer = ParamPacker{ .dst = p_bytes, .cursor = 256 };

        const o_ln_post_w = packer.push(ln_post_w[0..cfg.d_model]);
        const o_ln_post_b = packer.push(ln_post_b[0..cfg.d_model]);

        const x_bytes = td * @sizeOf(f32);
        @memcpy(@as([*]u8, @ptrCast(ws_raw))[off_x .. off_x + x_bytes], std.mem.sliceAsBytes(x_io[0..td]));

        var temp_bufs_arr: [1024]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        var last_cmd_buf: ?*anyopaque = null;
        var waited = false;
        defer {
            if (!waited) {
                if (last_cmd_buf) |cb| self.objc.msgSendVoid(cb, self.objc.sel_waitUntilCompleted);
            }
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const ln_p = RmsNormParams{ .t_len = @intCast(t_len), .d_model = @intCast(cfg.d_model), .eps = cfg.ln_eps };
        const attn_p = BidirAttnParams{
            .t_len = @intCast(t_len),
            .n_heads = @intCast(cfg.n_heads),
            .head_dim = @intCast(cfg.head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))),
        };
        const axpy_one_p = ElemScaleParams{ .n = @intCast(td), .scale = 1.0 };
        const gelu_ffn_p = ElemScaleParams{ .n = @intCast(tff), .scale = 1.0 };

        const layers_per_cb: usize = 8;
        var li_start: usize = 0;
        while (li_start < layers.len) : (li_start += layers_per_cb) {
            const li_end = @min(li_start + layers_per_cb, layers.len);
            const is_last_cb = (li_end == layers.len);

            const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
            const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

            for (layers[li_start..li_end]) |l| {
                const o_aln_w = packer.push(l.attn_ln_w);
                const o_aln_b = packer.push(l.attn_ln_b);
                const o_qb = packer.pushOpt(l.attn_q_b);
                const o_vb = packer.pushOpt(l.attn_v_b);
                const o_ob = packer.pushOpt(l.attn_out_b);
                const o_mln_w = packer.push(l.mlp_ln_w);
                const o_mln_b = packer.push(l.mlp_ln_b);
                const o_m0b = packer.pushOpt(l.mlp_0_b);
                const o_m2b = packer.pushOpt(l.mlp_2_b);

                // 1. Pre-LN -> Q, K, V -> Bidirectional MHSA -> Out + residual
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_aln_w, 2);
                self.setBuf(enc, params_buf, o_aln_b, 3);
                self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.attn_q, ws_buf, off_norm, off_q, params_buf, o_qb, l.attn_q_b != null, t_len, &temp_bufs, &temp_count) or
                    !self.encodeWeightMatMul(enc, l.attn_k, ws_buf, off_norm, off_k, params_buf, 0, false, t_len, &temp_bufs, &temp_count) or
                    !self.encodeWeightMatMul(enc, l.attn_v, ws_buf, off_norm, off_v, params_buf, o_vb, l.attn_v_b != null, t_len, &temp_bufs, &temp_count))
                {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_bidir_attn);
                self.setBuf(enc, ws_buf, off_q, 0);
                self.setBuf(enc, ws_buf, off_k, 1);
                self.setBuf(enc, ws_buf, off_v, 2);
                self.setBuf(enc, ws_buf, off_norm, 3);
                self.setBytes(enc, &attn_p, @sizeOf(BidirAttnParams), 4);
                self.dispatchTG(enc, .{ .width = t_len, .height = cfg.n_heads, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.attn_out, ws_buf, off_norm, off_proj, params_buf, o_ob, l.attn_out_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_proj, 1);
                self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                // 2. Pre-MLP LN -> mlp_0 -> GELU -> mlp_2 + residual
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_mln_w, 2);
                self.setBuf(enc, params_buf, o_mln_b, 3);
                self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.mlp_0, ws_buf, off_norm, off_ffn, params_buf, o_m0b, l.mlp_0_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gelu);
                self.setBuf(enc, ws_buf, off_ffn, 0);
                self.setBytes(enc, &gelu_ffn_p, @sizeOf(ElemScaleParams), 1);
                self.dispatchTG(enc, .{ .width = (tff + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                if (!self.encodeWeightMatMul(enc, l.mlp_2, ws_buf, off_ffn, off_proj, params_buf, o_m2b, l.mlp_2_b != null, t_len, &temp_bufs, &temp_count)) {
                    self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                    return false;
                }

                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_proj, 1);
                self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
                self.dispatchTG(enc, .{ .width = (td + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }

            if (is_last_cb) {
                self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
                self.setBuf(enc, ws_buf, off_x, 0);
                self.setBuf(enc, ws_buf, off_norm, 1);
                self.setBuf(enc, params_buf, o_ln_post_w, 2);
                self.setBuf(enc, params_buf, o_ln_post_b, 3);
                self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
                self.dispatchTG(enc, .{ .width = t_len, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            }

            self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
            self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
            last_cmd_buf = cmd_buf;
        }

        if (last_cmd_buf) |cb| {
            self.objc.msgSendVoid(cb, self.objc.sel_waitUntilCompleted);
            waited = true;
        }

        @memcpy(std.mem.sliceAsBytes(x_io[0..td]), @as([*]const u8, @ptrCast(ws_raw))[off_norm .. off_norm + x_bytes]);
        return true;
    }

    const WhisperDecGpuLayerMeta = struct {
        attn_q: WeightDesc,
        attn_k: WeightDesc,
        attn_v: WeightDesc,
        attn_out: WeightDesc,
        cross_attn_q: WeightDesc,
        cross_attn_out: WeightDesc,
        mlp_0: WeightDesc,
        mlp_2: WeightDesc,

        o_attn_ln_w: usize,
        o_attn_ln_b: usize,
        o_attn_q_b: usize,
        o_attn_v_b: usize,
        o_attn_out_b: usize,
        o_cross_attn_ln_w: usize,
        o_cross_attn_ln_b: usize,
        o_cross_attn_q_b: usize,
        o_cross_attn_out_b: usize,
        o_mlp_ln_w: usize,
        o_mlp_ln_b: usize,
        o_mlp_0_b: usize,
        o_mlp_2_b: usize,

        has_attn_q_b: bool,
        has_attn_v_b: bool,
        has_attn_out_b: bool,
        has_cross_attn_q_b: bool,
        has_cross_attn_out_b: bool,
        has_mlp_0_b: bool,
        has_mlp_2_b: bool,
    };

    pub const WhisperDecodeCtxImpl = struct {
        gpu: *MetalGgufMacos,
        cfg: WhisperDecGpuConfig,
        layers: [MAX_GPU_DEC_LAYERS]WhisperDecGpuLayerMeta = undefined,
        lm_head: WeightDesc,
        o_final_ln_w: usize,
        o_final_ln_b: usize,
        params_buf: ?*anyopaque = null,
        self_k_buf: ?*anyopaque = null,
        self_v_buf: ?*anyopaque = null,
        cross_k_buf: ?*anyopaque = null,
        cross_k_cap: usize = 0,
        cross_v_buf: ?*anyopaque = null,
        cross_v_cap: usize = 0,

        pub fn deinit(self: *WhisperDecodeCtxImpl) void {
            self.gpu.spin_lock.lock();
            defer self.gpu.spin_lock.unlock();
            const pool = self.gpu.objc.autoreleasePoolPush();
            defer self.gpu.objc.autoreleasePoolPop(pool);
            if (self.params_buf) |b| self.gpu.objc.release(b);
            if (self.self_k_buf) |b| self.gpu.objc.release(b);
            if (self.self_v_buf) |b| self.gpu.objc.release(b);
            if (self.cross_k_buf) |b| self.gpu.objc.release(b);
            if (self.cross_v_buf) |b| self.gpu.objc.release(b);
            self.params_buf = null;
            self.self_k_buf = null;
            self.self_v_buf = null;
            self.cross_k_buf = null;
            self.cross_v_buf = null;
            self.cross_k_cap = 0;
            self.cross_v_cap = 0;
        }
    };

    /// Allocate persistent GPU self-KV and upload Whisper decoder 1D LayerNorm & bias parameters ONCE.
    pub fn initWhisperDecodeCtx(
        self: *MetalGgufMacos,
        cfg: WhisperDecGpuConfig,
        layers: []const WhisperDecLayerDesc,
        final_ln_w: []const f32,
        final_ln_b: []const f32,
        lm_head: WeightDesc,
    ) ?WhisperDecodeCtxImpl {
        if (layers.len == 0 or layers.len != cfg.n_layers or layers.len > MAX_GPU_DEC_LAYERS) return null;
        if (cfg.head_dim == 0 or cfg.head_dim > 128) return null;
        if (cfg.n_heads == 0 or cfg.n_heads * cfg.head_dim != cfg.d_model) return null;
        if (cfg.max_seq_len == 0 or cfg.vocab_size == 0 or cfg.d_model == 0 or cfg.d_ff == 0) return null;
        if (final_ln_w.len < cfg.d_model or final_ln_b.len < cfg.d_model) return null;

        for (layers) |l| {
            if (l.attn_ln_w.len < cfg.d_model or l.attn_ln_b.len < cfg.d_model) return null;
            if (l.cross_attn_ln_w.len < cfg.d_model or l.cross_attn_ln_b.len < cfg.d_model) return null;
            if (l.mlp_ln_w.len < cfg.d_model or l.mlp_ln_b.len < cfg.d_model) return null;
        }

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        var p_size: usize = 256;
        p_size += ParamPacker.align256(cfg.d_model * @sizeOf(f32));
        p_size += ParamPacker.align256(cfg.d_model * @sizeOf(f32));
        for (layers) |l| {
            p_size += ParamPacker.align256(l.attn_ln_w.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.attn_ln_b.len * @sizeOf(f32));
            if (l.attn_q_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            if (l.attn_v_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            if (l.attn_out_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.cross_attn_ln_w.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.cross_attn_ln_b.len * @sizeOf(f32));
            if (l.cross_attn_q_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            if (l.cross_attn_out_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.mlp_ln_w.len * @sizeOf(f32));
            p_size += ParamPacker.align256(l.mlp_ln_b.len * @sizeOf(f32));
            if (l.mlp_0_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
            if (l.mlp_2_b) |b| p_size += ParamPacker.align256(b.len * @sizeOf(f32));
        }

        const kv_elems = cfg.n_layers * cfg.n_heads * cfg.max_seq_len * cfg.head_dim;
        const kv_bytes = std.mem.alignForward(usize, @max(kv_elems * @sizeOf(f32), 64), 4096);

        const params_buf = self.createSharedBuffer(std.mem.alignForward(usize, p_size, 4096)) orelse return null;
        const self_k_buf = self.createSharedBuffer(kv_bytes) orelse {
            self.objc.release(params_buf);
            return null;
        };
        const self_v_buf = self.createSharedBuffer(kv_bytes) orelse {
            self.objc.release(self_k_buf);
            self.objc.release(params_buf);
            return null;
        };

        const p_raw = self.bufferContents(params_buf) orelse {
            self.objc.release(self_v_buf);
            self.objc.release(self_k_buf);
            self.objc.release(params_buf);
            return null;
        };
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        @memset(p_bytes[0..256], 0);
        var packer = ParamPacker{ .dst = p_bytes, .cursor = 256 };

        var ctx = WhisperDecodeCtxImpl{
            .gpu = self,
            .cfg = cfg,
            .lm_head = lm_head,
            .o_final_ln_w = packer.push(final_ln_w[0..cfg.d_model]),
            .o_final_ln_b = packer.push(final_ln_b[0..cfg.d_model]),
            .params_buf = params_buf,
            .self_k_buf = self_k_buf,
            .self_v_buf = self_v_buf,
        };

        for (layers, 0..) |l, i| {
            ctx.layers[i] = .{
                .attn_q = l.attn_q,
                .attn_k = l.attn_k,
                .attn_v = l.attn_v,
                .attn_out = l.attn_out,
                .cross_attn_q = l.cross_attn_q,
                .cross_attn_out = l.cross_attn_out,
                .mlp_0 = l.mlp_0,
                .mlp_2 = l.mlp_2,
                .o_attn_ln_w = packer.push(l.attn_ln_w),
                .o_attn_ln_b = packer.push(l.attn_ln_b),
                .o_attn_q_b = packer.pushOpt(l.attn_q_b),
                .o_attn_v_b = packer.pushOpt(l.attn_v_b),
                .o_attn_out_b = packer.pushOpt(l.attn_out_b),
                .o_cross_attn_ln_w = packer.push(l.cross_attn_ln_w),
                .o_cross_attn_ln_b = packer.push(l.cross_attn_ln_b),
                .o_cross_attn_q_b = packer.pushOpt(l.cross_attn_q_b),
                .o_cross_attn_out_b = packer.pushOpt(l.cross_attn_out_b),
                .o_mlp_ln_w = packer.push(l.mlp_ln_w),
                .o_mlp_ln_b = packer.push(l.mlp_ln_b),
                .o_mlp_0_b = packer.pushOpt(l.mlp_0_b),
                .o_mlp_2_b = packer.pushOpt(l.mlp_2_b),
                .has_attn_q_b = l.attn_q_b != null,
                .has_attn_v_b = l.attn_v_b != null,
                .has_attn_out_b = l.attn_out_b != null,
                .has_cross_attn_q_b = l.cross_attn_q_b != null,
                .has_cross_attn_out_b = l.cross_attn_out_b != null,
                .has_mlp_0_b = l.mlp_0_b != null,
                .has_mlp_2_b = l.mlp_2_b != null,
            };
        }
        return ctx;
    }

    /// Transpose token-major `[t_enc, d_model]` cross-attention K/V for a single decoder layer
    /// directly into persistent GPU head-major `[n_layers, n_heads, t_enc, head_dim]` buffers.
    pub fn uploadWhisperCrossKvLayer(
        self: *MetalGgufMacos,
        ctx: *WhisperDecodeCtxImpl,
        layer_idx: usize,
        t_enc: usize,
        k_th: []const f32,
        v_th: []const f32,
    ) bool {
        const cfg = ctx.cfg;
        if (layer_idx >= cfg.n_layers or t_enc == 0) return false;
        const td = t_enc * cfg.d_model;
        if (k_th.len < td or v_th.len < td) return false;
        const need_elems = cfg.n_layers * cfg.n_heads * t_enc * cfg.head_dim;
        const need_bytes = need_elems * @sizeOf(f32);

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const ck_buf = self.ensureScratch(&ctx.cross_k_buf, &ctx.cross_k_cap, need_bytes) orelse return false;
        const cv_buf = self.ensureScratch(&ctx.cross_v_buf, &ctx.cross_v_cap, need_bytes) orelse return false;
        const ck_raw = self.bufferContents(ck_buf) orelse return false;
        const cv_raw = self.bufferContents(cv_buf) orelse return false;

        const ck_dst: [*]f32 = @ptrCast(@alignCast(ck_raw));
        const cv_dst: [*]f32 = @ptrCast(@alignCast(cv_raw));
        const head_stride = t_enc * cfg.head_dim;
        const layer_base = layer_idx * cfg.n_heads * head_stride;

        for (0..cfg.n_heads) |h| {
            const h_off = h * cfg.head_dim;
            const dst_k_h = ck_dst + layer_base + h * head_stride;
            const dst_v_h = cv_dst + layer_base + h * head_stride;
            for (0..t_enc) |t| {
                const src_off = t * cfg.d_model + h_off;
                const dst_off = t * cfg.head_dim;
                @memcpy(dst_k_h[dst_off .. dst_off + cfg.head_dim], k_th[src_off .. src_off + cfg.head_dim]);
                @memcpy(dst_v_h[dst_off .. dst_off + cfg.head_dim], v_th[src_off .. src_off + cfg.head_dim]);
            }
        }
        return true;
    }

    /// Execute a full 1-pass Whisper decoder step (all layers + optional final LayerNorm + tied lm_head)
    /// in a single Metal CommandBuffer with persistent GPU self-KV and cross-KV.
    /// If `logits_out` is non-null, writes `logits_out.len` rows of `lm_head` directly into `logits_out`.
    pub fn runWhisperDecodeStep(
        self: *MetalGgufMacos,
        ctx: *const WhisperDecodeCtxImpl,
        pos: usize,
        emb: []const f32,
        t_enc: usize,
        logits_out: ?[]f32,
    ) bool {
        const cfg = ctx.cfg;
        if (pos >= cfg.max_seq_len or t_enc == 0 or emb.len < cfg.d_model) return false;
        if (logits_out) |lo| {
            if (lo.len == 0 or lo.len > cfg.vocab_size or lo.len > ctx.lm_head.out_dim) return false;
        }
        const params_buf = ctx.params_buf orelse return false;
        const self_k_buf = ctx.self_k_buf orelse return false;
        const self_v_buf = ctx.self_v_buf orelse return false;
        const cross_k_buf = ctx.cross_k_buf orelse return false;
        const cross_v_buf = ctx.cross_v_buf orelse return false;

        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const d_bytes = ParamPacker.align256(cfg.d_model * @sizeOf(f32));
        const ff_bytes = ParamPacker.align256(cfg.d_ff * @sizeOf(f32));
        const logits_bytes = if (logits_out) |lo| ParamPacker.align256(lo.len * @sizeOf(f32)) else 0;

        const off_x: usize = 0;
        const off_norm: usize = off_x + d_bytes;
        const off_proj: usize = off_norm + d_bytes;
        const off_q: usize = off_proj + d_bytes;
        const off_k: usize = off_q + d_bytes;
        const off_v: usize = off_k + d_bytes;
        const off_attn: usize = off_v + d_bytes;
        const off_ffn: usize = off_attn + d_bytes;
        const off_logits: usize = off_ffn + ff_bytes;
        const ws_total: usize = off_logits + logits_bytes;

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return false;
        const ws_raw = self.bufferContents(ws_buf) orelse return false;
        const ws_bytes: [*]u8 = @ptrCast(ws_raw);

        @memcpy(ws_bytes[off_x .. off_x + cfg.d_model * @sizeOf(f32)], std.mem.sliceAsBytes(emb[0..cfg.d_model]));

        var temp_bufs_arr: [1024]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        defer {
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
        const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

        const ln_p = RmsNormParams{ .t_len = 1, .d_model = @intCast(cfg.d_model), .eps = cfg.ln_eps };
        const axpy_d_p = ElemScaleParams{ .n = @intCast(cfg.d_model), .scale = 1.0 };
        const gelu_ff_p = ElemScaleParams{ .n = @intCast(cfg.d_ff), .scale = 1.0 };
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const d_tg = (cfg.d_model + 255) / 256;
        const ff_tg = (cfg.d_ff + 255) / 256;

        for (ctx.layers[0..cfg.n_layers], 0..) |l, li| {
            // 1. Causal Self-Attention: LN -> Q/K/V -> self-KV write -> MHA attn -> Out + res
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, l.o_attn_ln_w, 2);
            self.setBuf(enc, params_buf, l.o_attn_ln_b, 3);
            self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.attn_q, ws_buf, off_norm, off_q, params_buf, l.o_attn_q_b, l.has_attn_q_b, 1, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.attn_k, ws_buf, off_norm, off_k, params_buf, 0, false, 1, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.attn_v, ws_buf, off_norm, off_v, params_buf, l.o_attn_v_b, l.has_attn_v_b, 1, &temp_bufs, &temp_count))
            {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }

            const kv_write_p = QkNormRopeKvParams{
                .n_heads = @intCast(cfg.n_heads),
                .n_kv_heads = @intCast(cfg.n_heads),
                .head_dim = @intCast(cfg.head_dim),
                .pos = @intCast(pos),
                .max_seq_len = @intCast(cfg.max_seq_len),
                .layer_idx = @intCast(li),
                .eps = cfg.ln_eps,
                .has_q_norm = 0,
                .has_k_norm = 0,
                .apply_rope = 0,
                .write_kv = 1,
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_qknorm_rope_kv);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, ws_buf, off_k, 1);
            self.setBuf(enc, ws_buf, off_v, 2);
            self.setBuf(enc, params_buf, 0, 3);
            self.setBuf(enc, params_buf, 0, 4);
            self.setBuf(enc, params_buf, 0, 5);
            self.setBuf(enc, params_buf, 0, 6);
            self.setBuf(enc, self_k_buf, 0, 7);
            self.setBuf(enc, self_v_buf, 0, 8);
            self.setBytes(enc, &kv_write_p, @sizeOf(QkNormRopeKvParams), 9);
            self.dispatchTG(enc, .{ .width = cfg.n_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            const self_attn_p = GqaDecodeAttnParams{
                .n_heads = @intCast(cfg.n_heads),
                .n_kv_heads = @intCast(cfg.n_heads),
                .head_dim = @intCast(cfg.head_dim),
                .kv_len = @intCast(pos + 1),
                .kv_stride = @intCast(cfg.max_seq_len),
                .layer_idx = @intCast(li),
                .scale = attn_scale,
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gqa_decode_attn);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, self_k_buf, 0, 1);
            self.setBuf(enc, self_v_buf, 0, 2);
            self.setBuf(enc, ws_buf, off_attn, 3);
            self.setBytes(enc, &self_attn_p, @sizeOf(GqaDecodeAttnParams), 4);
            self.dispatchTG(enc, .{ .width = cfg.n_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.attn_out, ws_buf, off_attn, off_proj, params_buf, l.o_attn_out_b, l.has_attn_out_b, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_d_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = d_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 2. Cross-Attention: LN -> Cross-Q -> Cross MHA attn -> Out + res
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, l.o_cross_attn_ln_w, 2);
            self.setBuf(enc, params_buf, l.o_cross_attn_ln_b, 3);
            self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.cross_attn_q, ws_buf, off_norm, off_q, params_buf, l.o_cross_attn_q_b, l.has_cross_attn_q_b, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }

            const cross_attn_p = GqaDecodeAttnParams{
                .n_heads = @intCast(cfg.n_heads),
                .n_kv_heads = @intCast(cfg.n_heads),
                .head_dim = @intCast(cfg.head_dim),
                .kv_len = @intCast(t_enc),
                .kv_stride = @intCast(t_enc),
                .layer_idx = @intCast(li),
                .scale = attn_scale,
            };
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gqa_decode_attn);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, cross_k_buf, 0, 1);
            self.setBuf(enc, cross_v_buf, 0, 2);
            self.setBuf(enc, ws_buf, off_attn, 3);
            self.setBytes(enc, &cross_attn_p, @sizeOf(GqaDecodeAttnParams), 4);
            self.dispatchTG(enc, .{ .width = cfg.n_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.cross_attn_out, ws_buf, off_attn, off_proj, params_buf, l.o_cross_attn_out_b, l.has_cross_attn_out_b, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_d_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = d_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 3. MLP: LN -> mlp_0 -> GELU -> mlp_2 + res
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, l.o_mlp_ln_w, 2);
            self.setBuf(enc, params_buf, l.o_mlp_ln_b, 3);
            self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.mlp_0, ws_buf, off_norm, off_ffn, params_buf, l.o_mlp_0_b, l.has_mlp_0_b, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_gelu);
            self.setBuf(enc, ws_buf, off_ffn, 0);
            self.setBytes(enc, &gelu_ff_p, @sizeOf(ElemScaleParams), 1);
            self.dispatchTG(enc, .{ .width = ff_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.mlp_2, ws_buf, off_ffn, off_proj, params_buf, l.o_mlp_2_b, l.has_mlp_2_b, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_d_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = d_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        if (logits_out) |lo| {
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_layernorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, ctx.o_final_ln_w, 2);
            self.setBuf(enc, params_buf, ctx.o_final_ln_b, 3);
            self.setBytes(enc, &ln_p, @sizeOf(RmsNormParams), 4);
            self.dispatchTG(enc, .{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            const lm_head_sub = WeightDesc{
                .kind = ctx.lm_head.kind,
                .ptr = ctx.lm_head.ptr,
                .out_dim = lo.len,
                .in_dim = ctx.lm_head.in_dim,
            };
            if (!self.encodeWeightMatMul(enc, lm_head_sub, ws_buf, off_norm, off_logits, params_buf, 0, false, 1, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
        }

        self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        if (logits_out) |lo| {
            const copy_bytes = lo.len * @sizeOf(f32);
            @memcpy(std.mem.sliceAsBytes(lo), ws_bytes[off_logits .. off_logits + copy_bytes]);
        }
        return true;
    }

    /// Run a 1-pass ragged-batch bidirectional Transformer encoder (RMSNorm + NeoX RoPE + SwiGLU)
    /// for Panini Sanskrit models on Metal GPU with 0 inter-layer CPU copies and a single `waitUntilCompleted`.
    /// Performs complete fail-closed host validation before acquiring `self.lock`.
    pub fn runPaniniEncoderRagged(
        self: *MetalGgufMacos,
        x_in: []const f32,
        x_out: []f32,
        t_total: usize,
        seq_offsets: []const u32,
        seq_lens: []const u32,
        token_seq_id: []const u32,
        token_pos: []const u32,
        cfg: PaniniEncGpuConfig,
        layers: []const PaniniLayerDesc,
        final_norm: []const f32,
        rope_cos: []const f32,
        rope_sin: []const f32,
    ) bool {
        // --- Fail-closed host validation (before lock / GPU dispatch) ---
        if (t_total == 0 or layers.len == 0) return false;
        if (seq_offsets.len == 0 or seq_offsets.len != seq_lens.len) return false;
        if (token_seq_id.len != t_total or token_pos.len != t_total) return false;

        if (!std.math.isFinite(cfg.rms_eps) or cfg.rms_eps <= 0.0) return false;
        if (cfg.d_model == 0 or cfg.d_ff == 0 or cfg.n_heads == 0 or cfg.max_pos == 0) return false;
        if (cfg.head_dim == 0 or cfg.head_dim > 256 or (cfg.head_dim & 1) != 0) return false;
        const hd_prod = std.math.mul(usize, cfg.n_heads, cfg.head_dim) catch return false;
        if (hd_prod != cfg.d_model) return false;
        if (cfg.d_model % 4 != 0 or cfg.d_ff % 4 != 0) return false;

        const t_total_u32 = std.math.cast(u32, t_total) orelse return false;
        const n_seqs_u32 = std.math.cast(u32, seq_offsets.len) orelse return false;
        const d_model_u32 = std.math.cast(u32, cfg.d_model) orelse return false;
        _ = std.math.cast(u32, cfg.d_ff) orelse return false;
        const n_heads_u32 = std.math.cast(u32, cfg.n_heads) orelse return false;
        const head_dim_u32 = std.math.cast(u32, cfg.head_dim) orelse return false;
        const max_pos_u32 = std.math.cast(u32, cfg.max_pos) orelse return false;

        const td = std.math.mul(usize, t_total, cfg.d_model) catch return false;
        const tff = std.math.mul(usize, t_total, cfg.d_ff) catch return false;
        const td_u32 = std.math.cast(u32, td) orelse return false;
        const tff_u32 = std.math.cast(u32, tff) orelse return false;

        if (x_in.len < td or x_out.len < td) return false;
        if (final_norm.len != cfg.d_model) return false;

        const rope_elems = std.math.mul(usize, cfg.max_pos, cfg.head_dim / 2) catch return false;
        if (rope_cos.len < rope_elems or rope_sin.len < rope_elems) return false;

        for (layers) |l| {
            if (l.attn_norm.len != cfg.d_model or l.ffn_norm.len != cfg.d_model) return false;
            if (l.attn_q.out_dim != cfg.d_model or l.attn_q.in_dim != cfg.d_model) return false;
            if (l.attn_k.out_dim != cfg.d_model or l.attn_k.in_dim != cfg.d_model) return false;
            if (l.attn_v.out_dim != cfg.d_model or l.attn_v.in_dim != cfg.d_model) return false;
            if (l.attn_o.out_dim != cfg.d_model or l.attn_o.in_dim != cfg.d_model) return false;
            if (l.ffn_gate.out_dim != cfg.d_ff or l.ffn_gate.in_dim != cfg.d_model) return false;
            if (l.ffn_up.out_dim != cfg.d_ff or l.ffn_up.in_dim != cfg.d_model) return false;
            if (l.ffn_down.out_dim != cfg.d_model or l.ffn_down.in_dim != cfg.d_ff) return false;
            const weights = [_]WeightDesc{
                l.attn_q, l.attn_k, l.attn_v, l.attn_o,
                l.ffn_gate, l.ffn_up, l.ffn_down,
            };
            for (weights) |w| {
                if ((w.kind == .q8_0 or w.kind == .q5_0 or w.kind == .q4_0) and (w.in_dim % 32 != 0)) return false;
            }
        }

        // Dense non-overlapping ragged packing invariant (checked in usize without u32 wraparound)
        var running: usize = 0;
        for (seq_offsets, seq_lens) |off, len| {
            if (len == 0) return false;
            if (@as(usize, off) != running) return false;
            running = std.math.add(usize, running, @as(usize, len)) catch return false;
        }
        if (running != t_total) return false;

        for (0..t_total) |t| {
            const b: usize = @as(usize, token_seq_id[t]);
            if (b >= seq_offsets.len) return false;
            const start: usize = @as(usize, seq_offsets[b]);
            const end: usize = start + @as(usize, seq_lens[b]);
            if (t < start or t >= end) return false;
            if (@as(usize, token_pos[t]) >= cfg.max_pos) return false;
        }

        const x_bytes = std.math.mul(usize, td, @sizeOf(f32)) catch return false;
        const tff_raw_bytes = std.math.mul(usize, tff, @sizeOf(f32)) catch return false;
        const td_bytes = ParamPacker.align256(x_bytes);
        const tff_bytes = ParamPacker.align256(tff_raw_bytes);

        const off_x: usize = 0;
        const off_norm: usize = std.math.add(usize, off_x, td_bytes) catch return false;
        const off_q: usize = std.math.add(usize, off_norm, td_bytes) catch return false;
        const off_k: usize = std.math.add(usize, off_q, td_bytes) catch return false;
        const off_v: usize = std.math.add(usize, off_k, td_bytes) catch return false;
        const off_attn_out: usize = std.math.add(usize, off_v, td_bytes) catch return false;
        const off_proj: usize = std.math.add(usize, off_attn_out, td_bytes) catch return false;
        const off_ffn_gate: usize = std.math.add(usize, off_proj, td_bytes) catch return false;
        const off_ffn_up: usize = std.math.add(usize, off_ffn_gate, tff_bytes) catch return false;
        const ws_total: usize = std.math.add(usize, off_ffn_up, tff_bytes) catch return false;

        const rope_bytes = std.math.mul(usize, rope_elems, @sizeOf(f32)) catch return false;
        var p_size: usize = 256; // slot 0 = dummy zero padding for null optional biases
        p_size = std.math.add(usize, p_size, ParamPacker.align256(final_norm.len * @sizeOf(f32))) catch return false;
        p_size = std.math.add(usize, p_size, ParamPacker.align256(rope_bytes)) catch return false;
        p_size = std.math.add(usize, p_size, ParamPacker.align256(rope_bytes)) catch return false;
        p_size = std.math.add(usize, p_size, ParamPacker.align256(seq_offsets.len * @sizeOf(u32))) catch return false;
        p_size = std.math.add(usize, p_size, ParamPacker.align256(seq_lens.len * @sizeOf(u32))) catch return false;
        p_size = std.math.add(usize, p_size, ParamPacker.align256(token_seq_id.len * @sizeOf(u32))) catch return false;
        p_size = std.math.add(usize, p_size, ParamPacker.align256(token_pos.len * @sizeOf(u32))) catch return false;
        for (layers) |l| {
            p_size = std.math.add(usize, p_size, ParamPacker.align256(l.attn_norm.len * @sizeOf(f32))) catch return false;
            p_size = std.math.add(usize, p_size, ParamPacker.align256(l.ffn_norm.len * @sizeOf(f32))) catch return false;
        }

        // --- Acquire lock and execute 1-pass CommandBuffer ---
        self.spin_lock.lock();
        defer self.spin_lock.unlock();

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const ws_buf = self.ensureScratch(&self.workspace_buf, &self.workspace_cap, ws_total) orelse return false;
        const ws_raw = self.bufferContents(ws_buf) orelse return false;

        const params_buf = self.ensureScratch(&self.params_buf, &self.params_cap, p_size) orelse return false;
        const p_raw = self.bufferContents(params_buf) orelse return false;
        const p_bytes: [*]u8 = @ptrCast(p_raw);
        @memset(p_bytes[0..256], 0);
        var packer = ParamPacker{ .dst = p_bytes, .cursor = 256 };

        const o_final_norm = packer.push(final_norm);
        const o_rope_cos = packer.push(rope_cos[0..rope_elems]);
        const o_rope_sin = packer.push(rope_sin[0..rope_elems]);
        const o_seq_offsets = packer.pushU32(seq_offsets);
        const o_seq_lens = packer.pushU32(seq_lens);
        const o_token_seq_id = packer.pushU32(token_seq_id);
        const o_token_pos = packer.pushU32(token_pos);

        @memcpy(@as([*]u8, @ptrCast(ws_raw))[off_x .. off_x + x_bytes], std.mem.sliceAsBytes(x_in[0..td]));

        var temp_bufs_arr: [512]?*anyopaque = @splat(null);
        var temp_bufs: []?*anyopaque = &temp_bufs_arr;
        var temp_count: usize = 0;
        defer {
            for (temp_bufs[0..temp_count]) |tb| {
                if (tb) |b| self.objc.release(b);
            }
        }

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse return false;
        const enc = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse return false;

        const rms_p = RmsNormParams{
            .t_len = t_total_u32,
            .d_model = d_model_u32,
            .eps = cfg.rms_eps,
        };
        const rope_p = RaggedRopeParams{
            .t_total = t_total_u32,
            .n_heads = n_heads_u32,
            .head_dim = head_dim_u32,
            .max_pos = max_pos_u32,
        };
        const attn_p = RaggedAttnParams{
            .t_total = t_total_u32,
            .n_seqs = n_seqs_u32,
            .n_heads = n_heads_u32,
            .head_dim = head_dim_u32,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))),
        };
        const swiglu_p = ElemScaleParams{ .n = tff_u32, .scale = 1.0 };
        const axpy_one_p = ElemScaleParams{ .n = td_u32, .scale = 1.0 };

        const td_tg = (td + 255) / 256;
        const tff_tg = (tff + 255) / 256;

        for (layers) |l| {
            const o_attn_norm = packer.push(l.attn_norm);
            const o_ffn_norm = packer.push(l.ffn_norm);

            // 1. Pre-Attention RMSNorm
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, o_attn_norm, 2);
            self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = t_total, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 2. Q / K / V projections (no bias)
            if (!self.encodeWeightMatMul(enc, l.attn_q, ws_buf, off_norm, off_q, params_buf, 0, false, t_total, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.attn_k, ws_buf, off_norm, off_k, params_buf, 0, false, t_total, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.attn_v, ws_buf, off_norm, off_v, params_buf, 0, false, t_total, &temp_bufs, &temp_count))
            {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }

            // 3. Ragged NeoX RoPE in-place on Q and K
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rope_ragged);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, ws_buf, off_k, 1);
            self.setBuf(enc, params_buf, o_rope_cos, 2);
            self.setBuf(enc, params_buf, o_rope_sin, 3);
            self.setBuf(enc, params_buf, o_token_pos, 4);
            self.setBytes(enc, &rope_p, @sizeOf(RaggedRopeParams), 5);
            self.dispatchTG(enc, .{ .width = t_total, .height = cfg.n_heads, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 4. Ragged Bidirectional Multi-Head Self-Attention
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_bidir_attn_ragged);
            self.setBuf(enc, ws_buf, off_q, 0);
            self.setBuf(enc, ws_buf, off_k, 1);
            self.setBuf(enc, ws_buf, off_v, 2);
            self.setBuf(enc, ws_buf, off_attn_out, 3);
            self.setBuf(enc, params_buf, o_token_seq_id, 4);
            self.setBuf(enc, params_buf, o_seq_offsets, 5);
            self.setBuf(enc, params_buf, o_seq_lens, 6);
            self.setBytes(enc, &attn_p, @sizeOf(RaggedAttnParams), 7);
            self.dispatchTG(enc, .{ .width = t_total, .height = cfg.n_heads, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 5. Output projection + residual (+1)
            if (!self.encodeWeightMatMul(enc, l.attn_o, ws_buf, off_attn_out, off_proj, params_buf, 0, false, t_total, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = td_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 6. Pre-FFN RMSNorm
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_norm, 1);
            self.setBuf(enc, params_buf, o_ffn_norm, 2);
            self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
            self.dispatchTG(enc, .{ .width = t_total, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            // 7. SwiGLU FFN: gate, up -> swiglu_inplace -> down + residual (+1)
            if (!self.encodeWeightMatMul(enc, l.ffn_gate, ws_buf, off_norm, off_ffn_gate, params_buf, 0, false, t_total, &temp_bufs, &temp_count) or
                !self.encodeWeightMatMul(enc, l.ffn_up, ws_buf, off_norm, off_ffn_up, params_buf, 0, false, t_total, &temp_bufs, &temp_count))
            {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_swiglu);
            self.setBuf(enc, ws_buf, off_ffn_gate, 0);
            self.setBuf(enc, ws_buf, off_ffn_up, 1);
            self.setBytes(enc, &swiglu_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = tff_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            if (!self.encodeWeightMatMul(enc, l.ffn_down, ws_buf, off_ffn_gate, off_proj, params_buf, 0, false, t_total, &temp_bufs, &temp_count)) {
                self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
                return false;
            }
            self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_axpy);
            self.setBuf(enc, ws_buf, off_x, 0);
            self.setBuf(enc, ws_buf, off_proj, 1);
            self.setBytes(enc, &axpy_one_p, @sizeOf(ElemScaleParams), 2);
            self.dispatchTG(enc, .{ .width = td_tg, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        // Final RMSNorm -> writes into off_norm
        self.objc.msgSendVoidId(enc, self.objc.sel_setComputePipelineState, self.pipeline_rmsnorm);
        self.setBuf(enc, ws_buf, off_x, 0);
        self.setBuf(enc, ws_buf, off_norm, 1);
        self.setBuf(enc, params_buf, o_final_norm, 2);
        self.setBytes(enc, &rms_p, @sizeOf(RmsNormParams), 3);
        self.dispatchTG(enc, .{ .width = t_total, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        self.objc.msgSendVoid(enc, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);

        @memcpy(std.mem.sliceAsBytes(x_out[0..td]), @as([*]const u8, @ptrCast(ws_raw))[off_norm .. off_norm + x_bytes]);
        return true;
    }
};

const MetalGgufStub = struct {
    pub const CausalLmDecodeCtxImpl = struct {
        pub fn deinit(_: *CausalLmDecodeCtxImpl) void {}
    };

    pub const CohereDecodeCtxImpl = struct {
        pub fn deinit(_: *CohereDecodeCtxImpl) void {}
    };

    pub const WhisperDecodeCtxImpl = struct {
        pub fn deinit(_: *WhisperDecodeCtxImpl) void {}
    };

    pub fn lock(_: *MetalGgufStub) void {}
    pub fn unlock(_: *MetalGgufStub) void {}
    pub fn getDevice(_: *const MetalGgufStub) ?*anyopaque {
        return null;
    }
    pub fn getCommandQueue(_: *const MetalGgufStub) ?*anyopaque {
        return null;
    }
    pub fn getCoreLibrary(_: *const MetalGgufStub) ?*anyopaque {
        return null;
    }
    pub fn acquireWeightBufferLocked(_: *MetalGgufStub, _: WeightDesc) ?WeightBufferHandle {
        return null;
    }
    pub fn releaseObject(_: *const MetalGgufStub, _: *anyopaque) void {}
    pub fn autoreleasePoolPush(_: *const MetalGgufStub) ?*anyopaque {
        return null;
    }
    pub fn autoreleasePoolPop(_: *const MetalGgufStub, _: ?*anyopaque) void {}
    pub fn compileLibraryFromSource(_: *const MetalGgufStub, _: []const u8) ?*anyopaque {
        return null;
    }
    pub fn makeComputePipeline(_: *const MetalGgufStub, _: *anyopaque, _: [:0]const u8) ?*anyopaque {
        return null;
    }
    pub fn newBufferShared(_: *const MetalGgufStub, _: usize) ?*anyopaque {
        return null;
    }
    pub fn bufferContents(_: *const MetalGgufStub, _: *anyopaque) ?[*]u8 {
        return null;
    }
    pub fn newCommandBuffer(_: *const MetalGgufStub) ?*anyopaque {
        return null;
    }
    pub fn newComputeEncoder(_: *const MetalGgufStub, _: *anyopaque) ?*anyopaque {
        return null;
    }
    pub fn setComputePipeline(_: *const MetalGgufStub, _: *anyopaque, _: *anyopaque) void {}
    pub fn setEncoderBuffer(_: *const MetalGgufStub, _: *anyopaque, _: *anyopaque, _: usize, _: usize) void {}
    pub fn setEncoderBytes(_: *const MetalGgufStub, _: *anyopaque, _: *const anyopaque, _: usize, _: usize) void {}
    pub fn dispatchEncoderThreadgroups(_: *const MetalGgufStub, _: *anyopaque, _: usize, _: usize, _: usize, _: usize, _: usize, _: usize) void {}
    pub fn endComputeEncoding(_: *const MetalGgufStub, _: *anyopaque) void {}
    pub fn commitCommandBuffer(_: *const MetalGgufStub, _: *anyopaque) void {}
    pub fn waitUntilCompleted(_: *const MetalGgufStub, _: *anyopaque) void {}

    pub fn registerRegion(_: *MetalGgufStub, _: *const anyopaque, _: usize) void {}
    pub fn unregisterRegion(_: *MetalGgufStub, _: *const anyopaque, _: usize) void {}

    pub fn matMulQ8_0(_: *MetalGgufStub, _: []f32, _: [*]align(1) const gguf.BlockQ8_0, _: []const f32, _: usize, _: usize, _: usize, _: ?[]const f32) bool {
        return false;
    }

    pub fn matMulQ5_0(_: *MetalGgufStub, _: []f32, _: [*]align(1) const gguf.BlockQ5_0, _: []const f32, _: usize, _: usize, _: usize, _: ?[]const f32) bool {
        return false;
    }

    pub fn matMulQ4_0(_: *MetalGgufStub, _: []f32, _: [*]align(1) const gguf.BlockQ4_0, _: []const f32, _: usize, _: usize, _: usize, _: ?[]const f32) bool {
        return false;
    }

    pub fn matMulF16(_: *MetalGgufStub, _: []f32, _: [*]align(1) const f16, _: []const f32, _: usize, _: usize, _: usize, _: ?[]const f32) bool {
        return false;
    }

    pub fn matVecBatch(_: *MetalGgufStub, _: WeightDesc, _: []f32, _: []const f32, _: usize, _: ?[]const f32) bool {
        return false;
    }

    pub fn runCohereEncoder(_: *MetalGgufStub, _: []f32, _: usize, _: CohereEncConfig, _: []const CohereLayerDesc, _: []const f32, _: []const f32, _: []const f32) bool {
        return false;
    }

    pub fn runQwen3Encoder(_: *MetalGgufStub, _: []const f32, _: []f32, _: usize, _: Qwen3EncConfig, _: []const Qwen3LayerDesc, _: []const f32, _: []const f32, _: WeightDesc, _: ?[]const f32, _: WeightDesc, _: ?[]const f32) bool {
        return false;
    }

    pub fn runNemotronEncoder(_: *MetalGgufStub, _: []const f32, _: []f32, _: usize, _: NemotronEncConfig, _: []const NemotronLayerDesc, _: []const f32, _: []const f32, _: []const f32, _: []const f32) bool {
        return false;
    }

    pub fn runQwen3ConvSubsampler(_: *MetalGgufStub, _: []const f32, _: []f32, _: usize, _: usize, _: usize, _: []const f32, _: ?[]const f32, _: []const f32, _: ?[]const f32, _: []const f32, _: ?[]const f32) bool {
        return false;
    }

    pub fn argmaxF32(_: *MetalGgufStub, _: []const f32) ?u32 {
        return null;
    }

    pub const Gemma4DecodeCtxImpl = struct {};
    pub fn initGemma4DecodeCtx(_: *MetalGgufStub, _: Gemma4GpuConfig, _: []const Gemma4LayerDesc, _: []const f32, _: ?[]const f32, _: ?WeightDesc, _: WeightDesc) ?Gemma4DecodeCtxImpl {
        return null;
    }
    pub fn deinitGemma4DecodeCtx(_: *MetalGgufStub, _: *Gemma4DecodeCtxImpl) void {}
    pub fn runGemma4DecodeStep(_: *MetalGgufStub, _: *const Gemma4DecodeCtxImpl, _: usize, _: []const f32, _: ?[]const f32, _: []f32) bool {
        return false;
    }

    pub fn initCausalLmDecodeCtx(_: *MetalGgufStub, _: CausalLmGpuConfig, _: []const CausalLmLayerDesc, _: []const f32, _: WeightDesc, _: []const f32, _: []const f32) ?CausalLmDecodeCtxImpl {
        return null;
    }

    pub fn syncCausalLmKvToGpu(_: *MetalGgufStub, _: *const CausalLmDecodeCtxImpl, _: []const f32, _: []const f32, _: usize) bool {
        return false;
    }

    pub fn syncCausalLmKvFromGpu(_: *MetalGgufStub, _: *const CausalLmDecodeCtxImpl, _: []f32, _: []f32, _: usize) bool {
        return false;
    }

    pub fn runCausalLmDecodeStep(_: *MetalGgufStub, _: *const CausalLmDecodeCtxImpl, _: usize, _: []const f32) ?u32 {
        return null;
    }

    pub fn initCohereDecodeCtx(_: *MetalGgufStub, _: CohereDecGpuConfig, _: []const CohereDecLayerDesc, _: []const f32, _: WeightDesc, _: []const f32, _: []const f32) ?CohereDecodeCtxImpl {
        return null;
    }

    pub fn uploadCohereCrossKv(_: *MetalGgufStub, _: *CohereDecodeCtxImpl, _: usize, _: []const f32, _: []const f32) bool {
        return false;
    }

    pub fn runCohereDecodeStep(_: *MetalGgufStub, _: *const CohereDecodeCtxImpl, _: usize, _: []const f32, _: usize, _: bool) ?u32 {
        return null;
    }

    pub fn runWhisperEncoder(_: *MetalGgufStub, _: []f32, _: usize, _: WhisperEncConfig, _: []const WhisperEncLayerDesc, _: []const f32, _: []const f32) bool {
        return false;
    }

    pub fn initWhisperDecodeCtx(_: *MetalGgufStub, _: WhisperDecGpuConfig, _: []const WhisperDecLayerDesc, _: []const f32, _: []const f32, _: WeightDesc) ?WhisperDecodeCtxImpl {
        return null;
    }

    pub fn uploadWhisperCrossKvLayer(_: *MetalGgufStub, _: *WhisperDecodeCtxImpl, _: usize, _: usize, _: []const f32, _: []const f32) bool {
        return false;
    }

    pub fn runWhisperDecodeStep(_: *MetalGgufStub, _: *const WhisperDecodeCtxImpl, _: usize, _: []const f32, _: usize, _: ?[]f32) bool {
        return false;
    }

    pub fn runPaniniEncoderRagged(
        _: *MetalGgufStub,
        _: []const f32,
        _: []f32,
        _: usize,
        _: []const u32,
        _: []const u32,
        _: []const u32,
        _: []const u32,
        _: PaniniEncGpuConfig,
        _: []const PaniniLayerDesc,
        _: []const f32,
        _: []const f32,
        _: []const f32,
    ) bool {
        return false;
    }
};

pub const MetalGguf = if (builtin.os.tag == .macos) MetalGgufMacos else MetalGgufStub;
pub const Gemma4GpuConfig = struct {
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    global_head_dim: usize,
    intermediate_size: usize,
    use_double_wide_mlp: bool,
    num_kv_shared_layers: usize,
    ple_dim: usize,
    vocab_size: usize,
    sliding_window: usize,
    max_seq_len: usize,
    rms_norm_eps: f32,
    rope_theta_sliding: f32,
    rope_theta_full: f32,
    partial_rotary_factor_full: f32,
    has_ple: bool,
    layer_is_full: [64]bool,
    kv_source_layer: [64]u32,
};

pub const Gemma4LayerDesc = struct {
    input_ln: []const f32,
    post_attn_ln: []const f32,
    pre_ffn_ln: []const f32,
    post_ffn_ln: []const f32,
    post_ple_ln: ?[]const f32,
    q_norm: ?[]const f32,
    k_norm: ?[]const f32,
    layer_scalar: f32,
    q_proj: WeightDesc,
    k_proj: WeightDesc,
    v_proj: WeightDesc,
    o_proj: WeightDesc,
    gate_proj: WeightDesc,
    up_proj: WeightDesc,
    down_proj: WeightDesc,
    ple_gate: ?WeightDesc,
    ple_proj: ?WeightDesc,
};

const Gemma4QkvParamsHost = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos: u32,
    max_seq_len: u32,
    write_kv: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    has_v_norm: u32,
    eps: f32,
    rope_theta: f32,
};

const Gemma4AttnParamsHost = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    end_pos: u32,
    max_seq_len: u32,
    scale: f32,
};

pub const CausalLmDecodeCtx = MetalGguf.CausalLmDecodeCtxImpl;
pub const Gemma4DecodeCtx = MetalGguf.Gemma4DecodeCtxImpl;
pub const CohereDecodeCtx = MetalGguf.CohereDecodeCtxImpl;
pub const WhisperDecodeCtx = MetalGguf.WhisperDecodeCtxImpl;

// 3-state atomic lazy one-shot init (0 = uninit, 1 = initializing, 2 = ready, 3 = unavailable)
var g_init_state: std.atomic.Value(u8) = .init(0);
var g_instance: MetalGguf = undefined;

pub fn registerMmapRegion(base_ptr: *const anyopaque, byte_len: usize) void {
    if (global()) |gpu| {
        gpu.registerRegion(base_ptr, byte_len);
    }
}

pub fn unregisterMmapRegionIfReady(base_ptr: *const anyopaque, byte_len: usize) void {
    if (builtin.os.tag != .macos) return;
    if (g_init_state.load(.acquire) == 2) {
        g_instance.unregisterRegion(base_ptr, byte_len);
    }
}

pub fn global() ?*MetalGguf {
    if (builtin.os.tag != .macos) return null;

    const st = g_init_state.load(.acquire);
    if (st == 2) return &g_instance;
    if (st == 3) return null;

    if (g_init_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        if (MetalGgufMacos.init()) |inst| {
            g_instance = inst;
            g_init_state.store(2, .release);
            return &g_instance;
        } else {
            g_init_state.store(3, .release);
            return null;
        }
    }

    while (true) {
        const cur = g_init_state.load(.acquire);
        if (cur == 2) return &g_instance;
        if (cur == 3) return null;
        std.atomic.spinLoopHint();
    }
}

// ============================================================================
// Unit Tests: GPU vs CPU Parity (Q8_0, Q5_0, F16; n_tokens = 1, 7, 16, 25; ±bias)
// ============================================================================

test "metal_gguf: Q8_0 matmul GPU vs CPU parity (multi-tile + edge cases, ±bias)" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;

    const allocator = std.testing.allocator;
    const out_dim: usize = 131; // crosses multiple 64-row tiles + partial tail
    const in_dim: usize = 160; // 5 blocks of 32
    const n_blocks = in_dim / 32;

    const w = try allocator.alloc(gguf.BlockQ8_0, out_dim * n_blocks);
    defer allocator.free(w);

    for (0..out_dim) |r| {
        for (0..n_blocks) |b| {
            var blk: gguf.BlockQ8_0 = .{
                .d = @floatCast(0.015 * @as(f32, @floatFromInt(((r * 7 + b * 3) % 11) + 1))),
                .qs = undefined,
            };
            for (0..32) |k| {
                const v: i32 = @as(i32, @intCast((r * 13 + b * 29 + k * 5) % 251)) - 125;
                blk.qs[k] = @intCast(v);
            }
            w[r * n_blocks + b] = blk;
        }
    }

    const bias = try allocator.alloc(f32, out_dim);
    defer allocator.free(bias);
    for (bias, 0..) |*bv, r| {
        bv.* = @as(f32, @floatFromInt(@as(i32, @intCast(r)) - 18)) * 0.05;
    }

    for ([_]usize{ 1, 7, 8, 16, 25, 71 }) |n_tokens| {
        const x = try allocator.alloc(f32, n_tokens * in_dim);
        defer allocator.free(x);
        for (x, 0..) |*xv, i| {
            xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 3) % 101)) - 50)) * 0.03;
        }

        const y_cpu = try allocator.alloc(f32, n_tokens * out_dim);
        defer allocator.free(y_cpu);
        const y_gpu = try allocator.alloc(f32, n_tokens * out_dim);
        defer allocator.free(y_gpu);

        for ([_]?[]const f32{ null, bias }) |opt_bias| {
            kernels.matMulQ8_0F32Range(w.ptr, x.ptr, y_cpu.ptr, n_tokens, n_blocks, out_dim, 0, out_dim);
            if (opt_bias) |b| {
                for (0..n_tokens) |t| {
                    kernels.addBiasInPlace(y_cpu[t * out_dim ..][0..out_dim], b);
                }
            }

            try std.testing.expect(gpu.matMulQ8_0(y_gpu, w.ptr, x, out_dim, in_dim, n_tokens, opt_bias));

            var sum_sq_err: f64 = 0.0;
            var dot_cg: f64 = 0.0;
            var norm_c: f64 = 0.0;
            var norm_g: f64 = 0.0;
            for (y_cpu, y_gpu) |c, g| {
                const diff = @as(f64, c) - @as(f64, g);
                sum_sq_err += diff * diff;
                dot_cg += @as(f64, c) * @as(f64, g);
                norm_c += @as(f64, c) * @as(f64, c);
                norm_g += @as(f64, g) * @as(f64, g);
            }
            const nrmse = @sqrt(sum_sq_err / (norm_c + 1e-12));
            const cos_sim = dot_cg / (@sqrt(norm_c * norm_g) + 1e-12);
            try std.testing.expect(nrmse < 2e-3);
            try std.testing.expect(cos_sim >= 0.99999);
        }
    }
}

test "metal_gguf: Q5_0 matmul GPU vs CPU parity (multi-tile + edge cases, ±bias)" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;

    const allocator = std.testing.allocator;
    const out_dim: usize = 97;
    const in_dim: usize = 160;
    const n_blocks = in_dim / 32;

    const w = try allocator.alloc(gguf.BlockQ5_0, out_dim * n_blocks);
    defer allocator.free(w);

    for (0..out_dim) |r| {
        for (0..n_blocks) |b| {
            const qh_val: u32 = @truncate((r * 0x9E3779B1) ^ (b * 0x85EBCA6B) ^ 0xA55A5AA5);
            var blk = gguf.BlockQ5_0{
                .d = @floatCast(0.02 * @as(f32, @floatFromInt(((r * 5 + b * 11) % 9) + 1))),
                .qh = @bitCast(qh_val),
                .qs = undefined,
            };
            for (0..16) |j| {
                blk.qs[j] = @truncate((r * 19 + b * 31 + j * 13 + 7) & 0xFF);
            }
            w[r * n_blocks + b] = blk;
        }
    }

    const bias = try allocator.alloc(f32, out_dim);
    defer allocator.free(bias);
    for (bias, 0..) |*bv, r| {
        bv.* = @as(f32, @floatFromInt(@as(i32, @intCast(r)) - 16)) * 0.04;
    }

    for ([_]usize{ 1, 7, 8, 16, 25, 71 }) |n_tokens| {
        const x = try allocator.alloc(f32, n_tokens * in_dim);
        defer allocator.free(x);
        for (x, 0..) |*xv, i| {
            xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 23 + 11) % 97)) - 48)) * 0.025;
        }

        const y_cpu = try allocator.alloc(f32, n_tokens * out_dim);
        defer allocator.free(y_cpu);
        const y_gpu = try allocator.alloc(f32, n_tokens * out_dim);
        defer allocator.free(y_gpu);

        for ([_]?[]const f32{ null, bias }) |opt_bias| {
            kernels.matMulQ5_0F32Range(y_cpu, out_dim, w.ptr, x, n_tokens, in_dim, 0, out_dim);
            if (opt_bias) |b| {
                for (0..n_tokens) |t| {
                    kernels.addBiasInPlace(y_cpu[t * out_dim ..][0..out_dim], b);
                }
            }

            try std.testing.expect(gpu.matMulQ5_0(y_gpu, w.ptr, x, out_dim, in_dim, n_tokens, opt_bias));

            var sum_sq_err: f64 = 0.0;
            var dot_cg: f64 = 0.0;
            var norm_c: f64 = 0.0;
            var norm_g: f64 = 0.0;
            for (y_cpu, y_gpu) |c, g| {
                const diff = @as(f64, c) - @as(f64, g);
                sum_sq_err += diff * diff;
                dot_cg += @as(f64, c) * @as(f64, g);
                norm_c += @as(f64, c) * @as(f64, c);
                norm_g += @as(f64, g) * @as(f64, g);
            }
            const nrmse = @sqrt(sum_sq_err / (norm_c + 1e-12));
            const cos_sim = dot_cg / (@sqrt(norm_c * norm_g) + 1e-12);
            try std.testing.expect(nrmse < 2e-3);
            try std.testing.expect(cos_sim >= 0.99999);
        }
    }
}

test "metal_gguf: F16 matmul GPU vs CPU parity (multi-tile + edge cases, ±bias)" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;

    const allocator = std.testing.allocator;
    const out_dim: usize = 73;
    const in_dim: usize = 137; // non-multiple of 32 to test tail lanes

    const w = try allocator.alloc(f16, out_dim * in_dim);
    defer allocator.free(w);
    for (w, 0..) |*wv, i| {
        wv.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 31 + 5) % 89)) - 44)) * 0.02);
    }

    const bias = try allocator.alloc(f32, out_dim);
    defer allocator.free(bias);
    for (bias, 0..) |*bv, r| {
        bv.* = @as(f32, @floatFromInt(@as(i32, @intCast(r)) - 14)) * 0.07;
    }

    for ([_]usize{ 1, 7, 8, 16, 25, 71 }) |n_tokens| {
        const x = try allocator.alloc(f32, n_tokens * in_dim);
        defer allocator.free(x);
        for (x, 0..) |*xv, i| {
            xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + 7) % 83)) - 41)) * 0.03;
        }

        const y_cpu = try allocator.alloc(f32, n_tokens * out_dim);
        defer allocator.free(y_cpu);
        const y_gpu = try allocator.alloc(f32, n_tokens * out_dim);
        defer allocator.free(y_gpu);

        for ([_]?[]const f32{ null, bias }) |opt_bias| {
            kernels.matMulF16F32Range(y_cpu, out_dim, w.ptr, x, n_tokens, in_dim, 0, out_dim);
            if (opt_bias) |b| {
                for (0..n_tokens) |t| {
                    kernels.addBiasInPlace(y_cpu[t * out_dim ..][0..out_dim], b);
                }
            }

            try std.testing.expect(gpu.matMulF16(y_gpu, w.ptr, x, out_dim, in_dim, n_tokens, opt_bias));

            var sum_sq_err: f64 = 0.0;
            var dot_cg: f64 = 0.0;
            var norm_c: f64 = 0.0;
            var norm_g: f64 = 0.0;
            for (y_cpu, y_gpu) |c, g| {
                const diff = @as(f64, c) - @as(f64, g);
                sum_sq_err += diff * diff;
                dot_cg += @as(f64, c) * @as(f64, g);
                norm_c += @as(f64, c) * @as(f64, c);
                norm_g += @as(f64, g) * @as(f64, g);
            }
            const nrmse = @sqrt(sum_sq_err / (norm_c + 1e-12));
            const cos_sim = dot_cg / (@sqrt(norm_c * norm_g) + 1e-12);
            try std.testing.expect(nrmse < 2e-3);
            try std.testing.expect(cos_sim >= 0.99999);
        }
    }
}

test "metal_gguf: Qwen3 Conv2d(3x3, s=2, p=1, GELU) 3-stage subsampler GPU vs CPU parity" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;

    const allocator = std.testing.allocator;
    const n_mels: usize = 16;
    const t0: usize = 35;
    const ds_hidden: usize = 64;

    const h1 = (n_mels + 1) / 2;
    const w1 = (t0 + 1) / 2;
    const h2 = (h1 + 1) / 2;
    const w2 = (w1 + 1) / 2;
    const h3 = (h2 + 1) / 2;
    const w3 = (w2 + 1) / 2;
    const flat_dim = ds_hidden * h3;

    const mel_in = try allocator.alloc(f32, n_mels * t0);
    defer allocator.free(mel_in);
    for (mel_in, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 7) % 61)) - 30)) * 0.05;

    const c1_w = try allocator.alloc(f32, ds_hidden * 9);
    defer allocator.free(c1_w);
    const c1_b = try allocator.alloc(f32, ds_hidden);
    defer allocator.free(c1_b);
    const c2_w = try allocator.alloc(f32, ds_hidden * ds_hidden * 9);
    defer allocator.free(c2_w);
    const c2_b = try allocator.alloc(f32, ds_hidden);
    defer allocator.free(c2_b);
    const c3_w = try allocator.alloc(f32, ds_hidden * ds_hidden * 9);
    defer allocator.free(c3_w);
    const c3_b = try allocator.alloc(f32, ds_hidden);
    defer allocator.free(c3_b);

    for (c1_w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 3) % 41)) - 20)) * 0.04;
    for (c1_b, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.02;
    for (c2_w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + 5) % 43)) - 21)) * 0.015;
    for (c2_b, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.02;
    for (c3_w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 23 + 11) % 47)) - 23)) * 0.015;
    for (c3_b, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.02;

    // CPU reference
    const c1_out = try allocator.alloc(f32, ds_hidden * h1 * w1);
    defer allocator.free(c1_out);
    kernels.conv2dF32(c1_out, mel_in, c1_w, c1_b, 1, n_mels, t0, ds_hidden, 3, 3, 2, 2, 1, 1, true);
    const c2_out = try allocator.alloc(f32, ds_hidden * h2 * w2);
    defer allocator.free(c2_out);
    kernels.conv2dF32(c2_out, c1_out, c2_w, c2_b, ds_hidden, h1, w1, ds_hidden, 3, 3, 2, 2, 1, 1, true);
    const c3_out = try allocator.alloc(f32, ds_hidden * h3 * w3);
    defer allocator.free(c3_out);
    kernels.conv2dF32(c3_out, c2_out, c3_w, c3_b, ds_hidden, h2, w2, ds_hidden, 3, 3, 2, 2, 1, 1, true);

    const flat_cpu = try allocator.alloc(f32, w3 * flat_dim);
    defer allocator.free(flat_cpu);
    for (0..w3) |t| {
        const dst_row = flat_cpu[t * flat_dim ..][0..flat_dim];
        for (0..ds_hidden) |c| {
            for (0..h3) |f| {
                dst_row[c * h3 + f] = c3_out[(c * h3 + f) * w3 + t];
            }
        }
    }

    const flat_gpu = try allocator.alloc(f32, w3 * flat_dim);
    defer allocator.free(flat_gpu);
    try std.testing.expect(gpu.runQwen3ConvSubsampler(mel_in, flat_gpu, n_mels, t0, ds_hidden, c1_w, c1_b, c2_w, c2_b, c3_w, c3_b));

    var sum_sq_err: f64 = 0.0;
    var dot_cg: f64 = 0.0;
    var norm_c: f64 = 0.0;
    var norm_g: f64 = 0.0;
    for (flat_cpu, flat_gpu) |c, g| {
        const diff = @as(f64, c) - @as(f64, g);
        sum_sq_err += diff * diff;
        dot_cg += @as(f64, c) * @as(f64, g);
        norm_c += @as(f64, c) * @as(f64, c);
        norm_g += @as(f64, g) * @as(f64, g);
    }
    const nrmse = @sqrt(sum_sq_err / (norm_c + 1e-12));
    const cos_sim = dot_cg / (@sqrt(norm_c * norm_g) + 1e-12);
    try std.testing.expect(nrmse < 3e-3);
    try std.testing.expect(cos_sim >= 0.99999);
}

test "metal_gguf: vectorized Q8_0 matvec (8 rows/TG, packed_char4) edge-case parity" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;

    const allocator = std.testing.allocator;
    // Test row counts crossing 8-row TG boundaries (1, 7, 8, 9, 15, 16, 17, 1024)
    for ([_]usize{ 1, 7, 8, 9, 15, 16, 17, 1024 }) |out_dim| {
        const in_dim: usize = 320; // 10 blocks (tests tail blocks past 8 blocks/iter)
        const n_blocks = in_dim / 32;

        const w = try allocator.alloc(gguf.BlockQ8_0, out_dim * n_blocks);
        defer allocator.free(w);
        for (0..out_dim) |r| {
            for (0..n_blocks) |b| {
                var blk: gguf.BlockQ8_0 = .{
                    .d = @floatCast(0.012 * @as(f32, @floatFromInt(((r * 11 + b * 7) % 13) + 1))),
                    .qs = undefined,
                };
                for (0..32) |k| {
                    const v: i32 = @as(i32, @intCast((r * 17 + b * 23 + k * 9) % 255)) - 127;
                    blk.qs[k] = @intCast(v);
                }
                w[r * n_blocks + b] = blk;
            }
        }

        const x = try allocator.alloc(f32, in_dim);
        defer allocator.free(x);
        for (x, 0..) |*xv, i| {
            xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 5) % 103)) - 51)) * 0.02;
        }

        const y_cpu = try allocator.alloc(f32, out_dim);
        defer allocator.free(y_cpu);
        const y_gpu = try allocator.alloc(f32, out_dim);
        defer allocator.free(y_gpu);

        kernels.matMulQ8_0F32Range(w.ptr, x.ptr, y_cpu.ptr, 1, n_blocks, out_dim, 0, out_dim);
        try std.testing.expect(gpu.matMulQ8_0(y_gpu, w.ptr, x, out_dim, in_dim, 1, null));

        var max_abs_err: f32 = 0.0;
        for (y_cpu, y_gpu) |c, g| {
            const err = @abs(c - g);
            if (err > max_abs_err) max_abs_err = err;
        }
        try std.testing.expect(max_abs_err < 1e-4);
    }
}

test "metal_gguf: gguf_argmax_reduce GPU vs CPU parity (edge sizes, negative values, tie-breaking)" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;

    const allocator = std.testing.allocator;

    // 1. Tie-breaking (lowest index must win across and within simdgroups)
    const tied_small = [_]f32{ -1.0, 2.5, 2.5, 1.0, 2.5 };
    try std.testing.expectEqual(@as(?u32, 1), gpu.argmaxF32(&tied_small));

    // 2. Various vocab sizes including small, 256 boundary, Cohere (16384), and Qwen3 (151936)
    for ([_]usize{ 1, 5, 31, 32, 33, 255, 256, 257, 16384, 151936 }) |n| {
        const logits = try allocator.alloc(f32, n);
        defer allocator.free(logits);

        // Fill with all negative values to verify -INFINITY init handles negative maxima
        for (logits, 0..) |*v, i| {
            v.* = -1000.0 + @as(f32, @floatFromInt((i * 37 + 13) % 997)) * 0.5;
        }
        // Plant exact tie at two distant indices (across different threads/simdgroups)
        const expected: usize = if (n > 513) 260 else (n / 2);
        logits[expected] = -1.25;
        if (n > 513) logits[n - 1] = -1.25;

        // CPU reference (lowest-index tie-breaking)
        var cpu_best_idx: u32 = 0;
        var cpu_best_val: f32 = logits[0];
        for (logits[1..], 1..) |v, idx| {
            if (v > cpu_best_val) {
                cpu_best_val = v;
                cpu_best_idx = @intCast(idx);
            }
        }

        const gpu_idx = gpu.argmaxF32(logits) orelse return error.MetalArgmaxFailed;
        try std.testing.expectEqual(cpu_best_idx, gpu_idx);
        try std.testing.expectEqual(@as(u32, @intCast(expected)), gpu_idx);
    }
}

// ============================================================================
// Unit Tests: Panini Ragged-Batch Bidirectional Encoder (W17-B)
// ============================================================================

const PaniniTestWeight = struct {
    kind: WeightKind,
    q8_buf: ?[]gguf.BlockQ8_0 = null,
    f16_buf: ?[]f16 = null,
    out_dim: usize,
    in_dim: usize,

    fn init(allocator: std.mem.Allocator, kind: WeightKind, out_dim: usize, in_dim: usize, seed: u64) !PaniniTestWeight {
        // Keep weights well-scaled (~1/sqrt(in_dim)) to mirror real transformer weights and avoid overflow
        const scale_base: f32 = 0.6 / @sqrt(@as(f32, @floatFromInt(in_dim)));
        switch (kind) {
            .q8_0 => {
                const n_blocks = in_dim / 32;
                const buf = try allocator.alloc(gguf.BlockQ8_0, out_dim * n_blocks);
                for (0..out_dim) |r| {
                    for (0..n_blocks) |b| {
                        const h = (r * 31 +% b * 17 +% @as(usize, @truncate(seed)) * 13) % 11;
                        var blk = gguf.BlockQ8_0{
                            .d = @floatCast((scale_base / 64.0) * (0.2 + 0.08 * @as(f32, @floatFromInt(h)))),
                            .qs = undefined,
                        };
                        for (0..32) |k| {
                            const mix = (r * 19 +% b * 29 +% k * 7 +% @as(usize, @truncate(seed)) * 37) % 127;
                            blk.qs[k] = @intCast(@as(i32, @intCast(mix)) - 63);
                        }
                        buf[r * n_blocks + b] = blk;
                    }
                }
                return .{ .kind = .q8_0, .q8_buf = buf, .out_dim = out_dim, .in_dim = in_dim };
            },
            .f16 => {
                const buf = try allocator.alloc(f16, out_dim * in_dim);
                for (0..out_dim) |r| {
                    for (0..in_dim) |c| {
                        const mix = (r * 23 +% c * 11 +% @as(usize, @truncate(seed)) * 41) % 101;
                        const val = (@as(f32, @floatFromInt(@as(i32, @intCast(mix)) - 50)) / 50.0) * scale_base;
                        buf[r * in_dim + c] = @floatCast(val);
                    }
                }
                return .{ .kind = .f16, .f16_buf = buf, .out_dim = out_dim, .in_dim = in_dim };
            },
            .q5_0, .q4_0 => unreachable,
        }
    }

    fn deinit(self: *PaniniTestWeight, allocator: std.mem.Allocator) void {
        if (self.q8_buf) |b| allocator.free(b);
        if (self.f16_buf) |b| allocator.free(b);
    }

    fn desc(self: *const PaniniTestWeight) WeightDesc {
        return switch (self.kind) {
            .q8_0 => .{
                .kind = .q8_0,
                .ptr = @ptrCast(self.q8_buf.?.ptr),
                .out_dim = self.out_dim,
                .in_dim = self.in_dim,
            },
            .f16 => .{
                .kind = .f16,
                .ptr = @ptrCast(self.f16_buf.?.ptr),
                .out_dim = self.out_dim,
                .in_dim = self.in_dim,
            },
            .q5_0, .q4_0 => unreachable,
        };
    }

    fn matMulCpu(self: *const PaniniTestWeight, y: []f32, x: []const f32, n_tokens: usize) void {
        switch (self.kind) {
            .q8_0 => kernels.matMulQ8_0F32Range(
                self.q8_buf.?.ptr,
                x.ptr,
                y.ptr,
                n_tokens,
                self.in_dim / 32,
                self.out_dim,
                0,
                self.out_dim,
            ),
            .f16 => kernels.matMulF16F32Range(
                y,
                self.out_dim,
                self.f16_buf.?.ptr,
                x,
                n_tokens,
                self.in_dim,
                0,
                self.out_dim,
            ),
            .q5_0, .q4_0 => unreachable,
        }
    }
};

const PaniniTestLayer = struct {
    attn_norm: []f32,
    attn_q: PaniniTestWeight,
    attn_k: PaniniTestWeight,
    attn_v: PaniniTestWeight,
    attn_o: PaniniTestWeight,
    ffn_norm: []f32,
    ffn_gate: PaniniTestWeight,
    ffn_up: PaniniTestWeight,
    ffn_down: PaniniTestWeight,

    fn init(allocator: std.mem.Allocator, kind: WeightKind, d_model: usize, d_ff: usize, layer_idx: usize) !PaniniTestLayer {
        const s0: u64 = @intCast(layer_idx * 100 + 1);
        const attn_norm = try allocator.alloc(f32, d_model);
        errdefer allocator.free(attn_norm);
        const ffn_norm = try allocator.alloc(f32, d_model);
        errdefer allocator.free(ffn_norm);
        for (0..d_model) |i| {
            attn_norm[i] = 0.8 + 0.04 * @as(f32, @floatFromInt((i + layer_idx * 3) % 11));
            ffn_norm[i] = 0.85 + 0.03 * @as(f32, @floatFromInt((i * 5 + layer_idx * 7) % 13));
        }

        var attn_q = try PaniniTestWeight.init(allocator, kind, d_model, d_model, s0 + 1);
        errdefer attn_q.deinit(allocator);
        var attn_k = try PaniniTestWeight.init(allocator, kind, d_model, d_model, s0 + 2);
        errdefer attn_k.deinit(allocator);
        var attn_v = try PaniniTestWeight.init(allocator, kind, d_model, d_model, s0 + 3);
        errdefer attn_v.deinit(allocator);
        var attn_o = try PaniniTestWeight.init(allocator, kind, d_model, d_model, s0 + 4);
        errdefer attn_o.deinit(allocator);
        var ffn_gate = try PaniniTestWeight.init(allocator, kind, d_ff, d_model, s0 + 5);
        errdefer ffn_gate.deinit(allocator);
        var ffn_up = try PaniniTestWeight.init(allocator, kind, d_ff, d_model, s0 + 6);
        errdefer ffn_up.deinit(allocator);
        var ffn_down = try PaniniTestWeight.init(allocator, kind, d_model, d_ff, s0 + 7);
        errdefer ffn_down.deinit(allocator);

        return .{
            .attn_norm = attn_norm,
            .attn_q = attn_q,
            .attn_k = attn_k,
            .attn_v = attn_v,
            .attn_o = attn_o,
            .ffn_norm = ffn_norm,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .ffn_down = ffn_down,
        };
    }

    fn deinit(self: *PaniniTestLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.attn_norm);
        self.attn_q.deinit(allocator);
        self.attn_k.deinit(allocator);
        self.attn_v.deinit(allocator);
        self.attn_o.deinit(allocator);
        allocator.free(self.ffn_norm);
        self.ffn_gate.deinit(allocator);
        self.ffn_up.deinit(allocator);
        self.ffn_down.deinit(allocator);
    }

    fn desc(self: *const PaniniTestLayer) PaniniLayerDesc {
        return .{
            .attn_norm = self.attn_norm,
            .attn_q = self.attn_q.desc(),
            .attn_k = self.attn_k.desc(),
            .attn_v = self.attn_v.desc(),
            .attn_o = self.attn_o.desc(),
            .ffn_norm = self.ffn_norm,
            .ffn_gate = self.ffn_gate.desc(),
            .ffn_up = self.ffn_up.desc(),
            .ffn_down = self.ffn_down.desc(),
        };
    }
};

fn cpuPaniniRmsNormRows(src: []const f32, dst: []f32, weight: []const f32, t_len: usize, d_model: usize, eps: f32) void {
    for (0..t_len) |t| {
        const s = src[t * d_model ..][0..d_model];
        const d = dst[t * d_model ..][0..d_model];
        var ss: f32 = 0.0;
        for (s) |v| ss += v * v;
        const sc: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(d_model)) + eps);
        for (0..d_model) |i| d[i] = s[i] * sc * weight[i];
    }
}

fn cpuPaniniEncoderRaggedRef(
    allocator: std.mem.Allocator,
    x_in: []const f32,
    x_out: []f32,
    t_total: usize,
    seq_offsets: []const u32,
    seq_lens: []const u32,
    token_pos: []const u32,
    cfg: PaniniEncGpuConfig,
    layers: []const PaniniTestLayer,
    final_norm: []const f32,
    rope_cos: []const f32,
    rope_sin: []const f32,
) !void {
    const td = t_total * cfg.d_model;
    const tff = t_total * cfg.d_ff;
    const half_d = cfg.head_dim / 2;

    const x = try allocator.alloc(f32, td);
    defer allocator.free(x);
    @memcpy(x, x_in[0..td]);

    const norm = try allocator.alloc(f32, td);
    defer allocator.free(norm);
    const q = try allocator.alloc(f32, td);
    defer allocator.free(q);
    const k = try allocator.alloc(f32, td);
    defer allocator.free(k);
    const v = try allocator.alloc(f32, td);
    defer allocator.free(v);
    const attn_out = try allocator.alloc(f32, td);
    defer allocator.free(attn_out);
    const proj = try allocator.alloc(f32, td);
    defer allocator.free(proj);
    const ffn_gate = try allocator.alloc(f32, tff);
    defer allocator.free(ffn_gate);
    const ffn_up = try allocator.alloc(f32, tff);
    defer allocator.free(ffn_up);

    var max_seq_len: usize = 0;
    for (seq_lens) |sl| max_seq_len = @max(max_seq_len, @as(usize, sl));
    const scores = try allocator.alloc(f32, max_seq_len);
    defer allocator.free(scores);

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));

    for (layers) |*l| {
        cpuPaniniRmsNormRows(x, norm, l.attn_norm, t_total, cfg.d_model, cfg.rms_eps);
        l.attn_q.matMulCpu(q, norm, t_total);
        l.attn_k.matMulCpu(k, norm, t_total);
        l.attn_v.matMulCpu(v, norm, t_total);

        // NeoX RoPE per token_pos[t]
        for (0..t_total) |t| {
            const pos = @as(usize, token_pos[t]);
            const cos_r = rope_cos[pos * half_d ..][0..half_d];
            const sin_r = rope_sin[pos * half_d ..][0..half_d];
            for (0..cfg.n_heads) |h| {
                const off = t * cfg.d_model + h * cfg.head_dim;
                for (0..half_d) |i| {
                    const c = cos_r[i];
                    const s = sin_r[i];
                    const q0 = q[off + i];
                    const q1 = q[off + i + half_d];
                    q[off + i] = q0 * c - q1 * s;
                    q[off + i + half_d] = q0 * s + q1 * c;
                    const k0 = k[off + i];
                    const k1 = k[off + i + half_d];
                    k[off + i] = k0 * c - k1 * s;
                    k[off + i + half_d] = k0 * s + k1 * c;
                }
            }
        }

        // Bidirectional self-attention strictly within each sequence [start, start + len)
        for (seq_offsets, seq_lens) |off_u, len_u| {
            const start: usize = @as(usize, off_u);
            const len: usize = @as(usize, len_u);
            for (0..len) |qi| {
                const tq = start + qi;
                for (0..cfg.n_heads) |h| {
                    const q_row = q[tq * cfg.d_model + h * cfg.head_dim ..][0..cfg.head_dim];
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..len) |ki| {
                        const tk = start + ki;
                        const k_row = k[tk * cfg.d_model + h * cfg.head_dim ..][0..cfg.head_dim];
                        var dot_val: f32 = 0.0;
                        for (0..cfg.head_dim) |d| dot_val += q_row[d] * k_row[d];
                        const sc = dot_val * attn_scale;
                        scores[ki] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    var sum_exp: f32 = 0.0;
                    for (0..len) |ki| {
                        const p = @exp(scores[ki] - max_s);
                        scores[ki] = p;
                        sum_exp += p;
                    }
                    const inv_sum = 1.0 / sum_exp;
                    const o_row = attn_out[tq * cfg.d_model + h * cfg.head_dim ..][0..cfg.head_dim];
                    @memset(o_row, 0.0);
                    for (0..len) |ki| {
                        const w_prob = scores[ki] * inv_sum;
                        const tk = start + ki;
                        const v_row = v[tk * cfg.d_model + h * cfg.head_dim ..][0..cfg.head_dim];
                        for (0..cfg.head_dim) |d| o_row[d] += w_prob * v_row[d];
                    }
                }
            }
        }

        l.attn_o.matMulCpu(proj, attn_out, t_total);
        for (0..td) |i| x[i] += proj[i];

        cpuPaniniRmsNormRows(x, norm, l.ffn_norm, t_total, cfg.d_model, cfg.rms_eps);
        l.ffn_gate.matMulCpu(ffn_gate, norm, t_total);
        l.ffn_up.matMulCpu(ffn_up, norm, t_total);
        for (0..tff) |i| {
            const g = ffn_gate[i];
            ffn_gate[i] = (g / (1.0 + @exp(-g))) * ffn_up[i];
        }
        l.ffn_down.matMulCpu(proj, ffn_gate, t_total);
        for (0..td) |i| x[i] += proj[i];
    }

    cpuPaniniRmsNormRows(x, x_out[0..td], final_norm, t_total, cfg.d_model, cfg.rms_eps);
}

fn buildPaniniRopeTables(allocator: std.mem.Allocator, max_pos: usize, head_dim: usize) !struct { cos: []f32, sin: []f32 } {
    const half_d = head_dim / 2;
    const cos_buf = try allocator.alloc(f32, max_pos * half_d);
    errdefer allocator.free(cos_buf);
    const sin_buf = try allocator.alloc(f32, max_pos * half_d);
    errdefer allocator.free(sin_buf);
    for (0..max_pos) |pos| {
        for (0..half_d) |i| {
            const exp_val = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(head_dim));
            const inv_freq = std.math.pow(f64, 10000.0, exp_val);
            const angle = @as(f64, @floatFromInt(pos)) * inv_freq;
            cos_buf[pos * half_d + i] = @floatCast(@cos(angle));
            sin_buf[pos * half_d + i] = @floatCast(@sin(angle));
        }
    }
    return .{ .cos = cos_buf, .sin = sin_buf };
}

test "metal_gguf: Panini ragged-batch encoder GPU vs CPU parity (4 geometries x Q8_0/F16 + matvec)" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;
    const allocator = std.testing.allocator;

    const Geom = struct {
        d_model: usize,
        n_heads: usize,
        head_dim: usize,
        d_ff: usize,
    };
    const geoms = [_]Geom{
        .{ .d_model = 64, .n_heads = 4, .head_dim = 16, .d_ff = 128 },
        .{ .d_model = 256, .n_heads = 8, .head_dim = 32, .d_ff = 768 },
        .{ .d_model = 192, .n_heads = 4, .head_dim = 48, .d_ff = 512 },
        .{ .d_model = 96, .n_heads = 4, .head_dim = 24, .d_ff = 224 },
    };

    const BatchSpec = struct {
        offsets: []const u32,
        lens: []const u32,
        t_total: usize,
    };
    const batches = [_]BatchSpec{
        // Primary B=3 ragged batch (t_total = 23 >= 8 -> exercises simdgroup_matrix GEMM)
        .{ .offsets = &[_]u32{ 0, 5, 16 }, .lens = &[_]u32{ 5, 11, 7 }, .t_total = 23 },
        // Small B=2 ragged batch (t_total = 5 < 8 -> exercises multi-row MatVec path)
        .{ .offsets = &[_]u32{ 0, 2 }, .lens = &[_]u32{ 2, 3 }, .t_total = 5 },
    };

    const max_pos: usize = 32;
    const n_layers: usize = 2;

    for (geoms) |g| {
        const rope = try buildPaniniRopeTables(allocator, max_pos, g.head_dim);
        defer allocator.free(rope.cos);
        defer allocator.free(rope.sin);

        const final_norm = try allocator.alloc(f32, g.d_model);
        defer allocator.free(final_norm);
        for (final_norm, 0..) |*v, i| v.* = 0.9 + 0.02 * @as(f32, @floatFromInt(i % 10));

        const cfg = PaniniEncGpuConfig{
            .d_model = g.d_model,
            .d_ff = g.d_ff,
            .n_heads = g.n_heads,
            .head_dim = g.head_dim,
            .max_pos = max_pos,
            .rms_eps = 1e-6,
        };

        for ([_]WeightKind{ .q8_0, .f16 }) |kind| {
            var test_layers: [n_layers]PaniniTestLayer = undefined;
            var init_count: usize = 0;
            defer for (0..init_count) |li| test_layers[li].deinit(allocator);
            for (0..n_layers) |li| {
                test_layers[li] = try PaniniTestLayer.init(allocator, kind, g.d_model, g.d_ff, li);
                init_count += 1;
            }
            var layer_descs: [n_layers]PaniniLayerDesc = undefined;
            for (0..n_layers) |li| layer_descs[li] = test_layers[li].desc();

            for (batches) |bs| {
                const td = bs.t_total * g.d_model;
                const token_seq_id = try allocator.alloc(u32, bs.t_total);
                defer allocator.free(token_seq_id);
                const token_pos = try allocator.alloc(u32, bs.t_total);
                defer allocator.free(token_pos);

                for (bs.offsets, bs.lens, 0..) |off_u, len_u, b| {
                    const start: usize = @as(usize, off_u);
                    const len: usize = @as(usize, len_u);
                    for (0..len) |p| {
                        token_seq_id[start + p] = @intCast(b);
                        token_pos[start + p] = @intCast(p);
                    }
                }

                const x_in = try allocator.alloc(f32, td);
                defer allocator.free(x_in);
                for (x_in, 0..) |*xv, i| {
                    xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 9) % 97)) - 48)) * 0.04;
                }

                const out_cpu = try allocator.alloc(f32, td);
                defer allocator.free(out_cpu);
                const out_gpu = try allocator.alloc(f32, td);
                defer allocator.free(out_gpu);

                try cpuPaniniEncoderRaggedRef(
                    allocator,
                    x_in,
                    out_cpu,
                    bs.t_total,
                    bs.offsets,
                    bs.lens,
                    token_pos,
                    cfg,
                    &test_layers,
                    final_norm,
                    rope.cos,
                    rope.sin,
                );

                try std.testing.expect(gpu.runPaniniEncoderRagged(
                    x_in,
                    out_gpu,
                    bs.t_total,
                    bs.offsets,
                    bs.lens,
                    token_seq_id,
                    token_pos,
                    cfg,
                    &layer_descs,
                    final_norm,
                    rope.cos,
                    rope.sin,
                ));

                var max_abs_diff: f32 = 0.0;
                for (out_cpu, out_gpu) |c, gv| {
                    try std.testing.expect(std.math.isFinite(gv));
                    const err = @abs(c - gv);
                    if (err > max_abs_diff) max_abs_diff = err;
                }
                try std.testing.expect(max_abs_diff < 1e-3);
            }
        }
    }
}

test "metal_gguf: Panini ragged-batch encoder 0 cross-sequence leakage (bitwise isolation)" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;
    const allocator = std.testing.allocator;

    const seq_offsets = [_]u32{ 0, 5, 16 };
    const seq_lens = [_]u32{ 5, 11, 7 };
    const t_total: usize = 23;
    const max_pos: usize = 32;
    const n_layers: usize = 2;

    var token_seq_id: [t_total]u32 = undefined;
    var token_pos: [t_total]u32 = undefined;
    for (seq_offsets, seq_lens, 0..) |off_u, len_u, b| {
        const start: usize = @as(usize, off_u);
        const len: usize = @as(usize, len_u);
        for (0..len) |p| {
            token_seq_id[start + p] = @intCast(b);
            token_pos[start + p] = @intCast(p);
        }
    }

    const Geom = struct { d_model: usize, n_heads: usize, head_dim: usize, d_ff: usize };
    const geoms = [_]Geom{
        .{ .d_model = 192, .n_heads = 4, .head_dim = 48, .d_ff = 512 },
        .{ .d_model = 96, .n_heads = 4, .head_dim = 24, .d_ff = 224 },
    };

    for (geoms) |g| {
        const rope = try buildPaniniRopeTables(allocator, max_pos, g.head_dim);
        defer allocator.free(rope.cos);
        defer allocator.free(rope.sin);

        const final_norm = try allocator.alloc(f32, g.d_model);
        defer allocator.free(final_norm);
        for (final_norm, 0..) |*v, i| v.* = 1.0 + 0.01 * @as(f32, @floatFromInt(i % 7));

        const cfg = PaniniEncGpuConfig{
            .d_model = g.d_model,
            .d_ff = g.d_ff,
            .n_heads = g.n_heads,
            .head_dim = g.head_dim,
            .max_pos = max_pos,
            .rms_eps = 1e-6,
        };

        for ([_]WeightKind{ .q8_0, .f16 }) |kind| {
            var test_layers: [n_layers]PaniniTestLayer = undefined;
            var init_count: usize = 0;
            defer for (0..init_count) |li| test_layers[li].deinit(allocator);
            for (0..n_layers) |li| {
                test_layers[li] = try PaniniTestLayer.init(allocator, kind, g.d_model, g.d_ff, li + 10);
                init_count += 1;
            }
            var layer_descs: [n_layers]PaniniLayerDesc = undefined;
            for (0..n_layers) |li| layer_descs[li] = test_layers[li].desc();

            const td = t_total * g.d_model;
            const x_a = try allocator.alloc(f32, td);
            defer allocator.free(x_a);
            const x_b = try allocator.alloc(f32, td);
            defer allocator.free(x_b);
            for (x_a, 0..) |*xv, i| {
                xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 3) % 89)) - 44)) * 0.035;
            }
            @memcpy(x_b, x_a);
            // Heavily perturb sequence b=1 (tokens 5..16) only
            for (5 * g.d_model .. 16 * g.d_model) |i| {
                x_b[i] = -7.5 * x_b[i] + 3.25;
            }

            const out_a = try allocator.alloc(f32, td);
            defer allocator.free(out_a);
            const out_b = try allocator.alloc(f32, td);
            defer allocator.free(out_b);

            try std.testing.expect(gpu.runPaniniEncoderRagged(
                x_a,
                out_a,
                t_total,
                &seq_offsets,
                &seq_lens,
                &token_seq_id,
                &token_pos,
                cfg,
                &layer_descs,
                final_norm,
                rope.cos,
                rope.sin,
            ));
            try std.testing.expect(gpu.runPaniniEncoderRagged(
                x_b,
                out_b,
                t_total,
                &seq_offsets,
                &seq_lens,
                &token_seq_id,
                &token_pos,
                cfg,
                &layer_descs,
                final_norm,
                rope.cos,
                rope.sin,
            ));

            // Every output element must be finite (prevents vacuous NaN == NaN pass)
            for (out_a) |v| try std.testing.expect(std.math.isFinite(v));
            for (out_b) |v| try std.testing.expect(std.math.isFinite(v));

            // Sequence b=0 (tokens 0..5) and b=2 (tokens 16..23) must be bitwise identical
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out_a[0 .. 5 * g.d_model]), std.mem.sliceAsBytes(out_b[0 .. 5 * g.d_model]));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out_a[16 * g.d_model .. 23 * g.d_model]), std.mem.sliceAsBytes(out_b[16 * g.d_model .. 23 * g.d_model]));

            // Sequence b=1 must have changed meaningfully (non-vacuous check)
            var b1_max_diff: f32 = 0.0;
            for (5 * g.d_model .. 16 * g.d_model) |i| {
                const d = @abs(out_a[i] - out_b[i]);
                if (d > b1_max_diff) b1_max_diff = d;
            }
            try std.testing.expect(b1_max_diff > 0.1);
        }
    }
}

test "metal_gguf: Panini ragged-batch encoder fail-closed host validation" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;
    const allocator = std.testing.allocator;

    const d_model: usize = 64;
    const d_ff: usize = 128;
    const n_heads: usize = 4;
    const head_dim: usize = 16;
    const max_pos: usize = 16;
    const t_total: usize = 8;

    const cfg = PaniniEncGpuConfig{
        .d_model = d_model,
        .d_ff = d_ff,
        .n_heads = n_heads,
        .head_dim = head_dim,
        .max_pos = max_pos,
        .rms_eps = 1e-6,
    };

    var layer = try PaniniTestLayer.init(allocator, .q8_0, d_model, d_ff, 0);
    defer layer.deinit(allocator);
    const layers = [_]PaniniLayerDesc{layer.desc()};

    const final_norm = try allocator.alloc(f32, d_model);
    defer allocator.free(final_norm);
    @memset(final_norm, 1.0);

    const rope = try buildPaniniRopeTables(allocator, max_pos, head_dim);
    defer allocator.free(rope.cos);
    defer allocator.free(rope.sin);

    const x_in = try allocator.alloc(f32, t_total * d_model);
    defer allocator.free(x_in);
    @memset(x_in, 0.25);

    const x_out = try allocator.alloc(f32, t_total * d_model);
    defer allocator.free(x_out);
    const sentinel: f32 = -123.5;
    @memset(x_out, sentinel);

    const ok_offsets = [_]u32{ 0, 3 };
    const ok_lens = [_]u32{ 3, 5 };
    const ok_seq_id = [_]u32{ 0, 0, 0, 1, 1, 1, 1, 1 };
    const ok_pos = [_]u32{ 0, 1, 2, 0, 1, 2, 3, 4 };

    // 1. seq_offsets u32 overflow cases (0xFFFF_FFFF + 1 and wraparound sum)
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, 1, &[_]u32{0xFFFF_FFFF}, &[_]u32{1}, &[_]u32{0}, &[_]u32{0}, cfg, &layers, final_norm, rope.cos, rope.sin));
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, 1, &[_]u32{ 0, 0xFFFF_FFFF }, &[_]u32{ 0xFFFF_FFFF, 2 }, &[_]u32{0}, &[_]u32{0}, cfg, &layers, final_norm, rope.cos, rope.sin));
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, 4, &[_]u32{ 0, 5 }, &[_]u32{ 5, 0xFFFF_FFFF }, &[_]u32{ 0, 0, 0, 0 }, &[_]u32{ 0, 1, 2, 3 }, cfg, &layers, final_norm, rope.cos, rope.sin));

    // 2. seq_lens[b] == 0
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &[_]u32{ 0, 3, 3 }, &[_]u32{ 3, 0, 5 }, &ok_seq_id, &ok_pos, cfg, &layers, final_norm, rope.cos, rope.sin));

    // 3. Gap and overlap in seq_offsets
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &[_]u32{ 0, 4 }, &[_]u32{ 3, 4 }, &ok_seq_id, &ok_pos, cfg, &layers, final_norm, rope.cos, rope.sin));
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &[_]u32{ 0, 2 }, &[_]u32{ 3, 5 }, &ok_seq_id, &ok_pos, cfg, &layers, final_norm, rope.cos, rope.sin));

    // 4. Sum of seq_lens != t_total
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &[_]u32{ 0, 3 }, &[_]u32{ 3, 4 }, &ok_seq_id, &ok_pos, cfg, &layers, final_norm, rope.cos, rope.sin));

    // 5. OOB token_pos >= max_pos
    var bad_pos = ok_pos;
    bad_pos[7] = @intCast(max_pos);
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &bad_pos, cfg, &layers, final_norm, rope.cos, rope.sin));

    // 6. OOB token_seq_id >= n_seqs and cross-sequence mismatch
    var bad_seq_oob = ok_seq_id;
    bad_seq_oob[4] = 2;
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &bad_seq_oob, &ok_pos, cfg, &layers, final_norm, rope.cos, rope.sin));
    var bad_seq_mis = ok_seq_id;
    bad_seq_mis[3] = 0; // token 3 belongs to seq 1, not seq 0
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &bad_seq_mis, &ok_pos, cfg, &layers, final_norm, rope.cos, rope.sin));

    // 7. Invalid rms_eps (<= 0, NaN, Inf)
    var bad_cfg = cfg;
    bad_cfg.rms_eps = 0.0;
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, bad_cfg, &layers, final_norm, rope.cos, rope.sin));
    bad_cfg.rms_eps = -1e-6;
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, bad_cfg, &layers, final_norm, rope.cos, rope.sin));
    bad_cfg.rms_eps = std.math.nan(f32);
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, bad_cfg, &layers, final_norm, rope.cos, rope.sin));
    bad_cfg.rms_eps = std.math.inf(f32);
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, bad_cfg, &layers, final_norm, rope.cos, rope.sin));

    // 8. Empty inputs & mismatched dimensions / buffers
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, 0, &ok_offsets, &ok_lens, &[_]u32{}, &[_]u32{}, cfg, &layers, final_norm, rope.cos, rope.sin));
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, cfg, &[_]PaniniLayerDesc{}, final_norm, rope.cos, rope.sin));
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in[0 .. t_total * d_model - 1], x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, cfg, &layers, final_norm, rope.cos, rope.sin));
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out[0 .. t_total * d_model - 1], t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, cfg, &layers, final_norm, rope.cos, rope.sin));
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, cfg, &layers, final_norm[0 .. d_model - 1], rope.cos, rope.sin));
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, cfg, &layers, final_norm, rope.cos[0 .. rope.cos.len - 1], rope.sin));

    // 9. Geometry & layer weight contract violations
    var bad_geom = cfg;
    bad_geom.head_dim = 0;
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, bad_geom, &layers, final_norm, rope.cos, rope.sin));
    bad_geom = cfg;
    bad_geom.head_dim = 258;
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, bad_geom, &layers, final_norm, rope.cos, rope.sin));
    bad_geom = cfg;
    bad_geom.n_heads = 2; // n_heads * head_dim = 32 != 64
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, bad_geom, &layers, final_norm, rope.cos, rope.sin));

    var bad_layer = layers[0];
    bad_layer.attn_q.out_dim = d_model - 4;
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, cfg, &[_]PaniniLayerDesc{bad_layer}, final_norm, rope.cos, rope.sin));

    var bad_layer_norm = layers[0];
    bad_layer_norm.ffn_norm = layers[0].ffn_norm[0 .. d_model - 1];
    try std.testing.expect(!gpu.runPaniniEncoderRagged(x_in, x_out, t_total, &ok_offsets, &ok_lens, &ok_seq_id, &ok_pos, cfg, &[_]PaniniLayerDesc{bad_layer_norm}, final_norm, rope.cos, rope.sin));

    // Confirm x_out was never mutated by any rejected call
    for (x_out) |v| try std.testing.expectEqual(sentinel, v);
}

test "metal_gguf: unregistered heap weight reuse does not hit stale weight_cache" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;
    const allocator = std.testing.allocator;

    const out_dim: usize = 512;
    const in_dim: usize = 192;
    const n_blocks = in_dim / 32;
    const n_tokens: usize = 16;

    const x = try allocator.alloc(f32, n_tokens * in_dim);
    defer allocator.free(x);
    for (x, 0..) |*xv, i| {
        xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 5) % 89)) - 44)) * 0.03;
    }

    const y_cpu = try allocator.alloc(f32, n_tokens * out_dim);
    defer allocator.free(y_cpu);
    const y_gpu = try allocator.alloc(f32, n_tokens * out_dim);
    defer allocator.free(y_gpu);

    // Repeatedly alloc (>= 16KB mmap pages), run GPU matmul, and free (DebugAllocator poisons with 0xAA + munmaps).
    // macOS mmap frequently reuses the same VA across iterations; stale weight_cache entries would read 0xAA poison.
    for (0..6) |iter| {
        const w = try allocator.alloc(gguf.BlockQ8_0, out_dim * n_blocks);
        defer allocator.free(w);

        for (0..out_dim) |r| {
            for (0..n_blocks) |b| {
                var blk: gguf.BlockQ8_0 = .{
                    .d = @floatCast(0.002 * @as(f32, @floatFromInt(((r + b + iter * 5) % 7) + 1))),
                    .qs = undefined,
                };
                for (0..32) |k| {
                    const v: i32 = @as(i32, @intCast((r * 13 + b * 29 + k * 7 + iter * 41) % 127)) - 63;
                    blk.qs[k] = @intCast(v);
                }
                w[r * n_blocks + b] = blk;
            }
        }

        kernels.matMulQ8_0F32Range(w.ptr, x.ptr, y_cpu.ptr, n_tokens, n_blocks, out_dim, 0, out_dim);
        try std.testing.expect(gpu.matMulQ8_0(y_gpu, w.ptr, x, out_dim, in_dim, n_tokens, null));

        var sum_sq_err: f64 = 0.0;
        var dot_cg: f64 = 0.0;
        var norm_c: f64 = 0.0;
        var norm_g: f64 = 0.0;
        for (y_cpu, y_gpu) |c, gv| {
            try std.testing.expect(std.math.isFinite(gv));
            const diff = @as(f64, c) - @as(f64, gv);
            sum_sq_err += diff * diff;
            dot_cg += @as(f64, c) * @as(f64, gv);
            norm_c += @as(f64, c) * @as(f64, c);
            norm_g += @as(f64, gv) * @as(f64, gv);
        }
        const nrmse = @sqrt(sum_sq_err / (norm_c + 1e-12));
        const cos_sim = dot_cg / (@sqrt(norm_c * norm_g) + 1e-12);
        try std.testing.expect(nrmse < 2e-3);
        try std.testing.expect(cos_sim >= 0.99999);
    }
}

test "W19-A1 metal_gguf: Q4_0 matmul GPU vs CPU parity (B=1, 4, 7, 8, 9, 16, 25, 71; ±bias)" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;

    const allocator = std.testing.allocator;
    const out_dim: usize = 101;
    const in_dim: usize = 160;
    const n_blocks = in_dim / 32;

    const w = try allocator.alloc(gguf.BlockQ4_0, out_dim * n_blocks);
    defer allocator.free(w);

    for (0..out_dim) |r| {
        for (0..n_blocks) |b| {
            var blk = gguf.BlockQ4_0{
                .d = @floatCast(0.025 * @as(f32, @floatFromInt(((r * 5 + b * 11) % 9) + 1))),
                .qs = undefined,
            };
            for (0..16) |j| {
                blk.qs[j] = @truncate((r * 19 + b * 31 + j * 13 + 7) & 0xFF);
            }
            w[r * n_blocks + b] = blk;
        }
    }

    const bias = try allocator.alloc(f32, out_dim);
    defer allocator.free(bias);
    for (bias, 0..) |*bv, r| {
        bv.* = @as(f32, @floatFromInt(@as(i32, @intCast(r)) - 20)) * 0.04;
    }

    for ([_]usize{ 1, 4, 7, 8, 9, 16, 25, 71 }) |n_tokens| {
        const x = try allocator.alloc(f32, n_tokens * in_dim);
        defer allocator.free(x);
        for (x, 0..) |*xv, i| {
            xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 23 + 11) % 97)) - 48)) * 0.025;
        }

        const y_cpu = try allocator.alloc(f32, n_tokens * out_dim);
        defer allocator.free(y_cpu);
        const y_gpu = try allocator.alloc(f32, n_tokens * out_dim);
        defer allocator.free(y_gpu);

        for ([_]?[]const f32{ null, bias }) |opt_bias| {
            kernels.matMulQ4_0F32Range(y_cpu, out_dim, w.ptr, x, n_tokens, in_dim, 0, out_dim);
            if (opt_bias) |b| {
                for (0..n_tokens) |t| {
                    kernels.addBiasInPlace(y_cpu[t * out_dim ..][0..out_dim], b);
                }
            }

            try std.testing.expect(gpu.matMulQ4_0(y_gpu, w.ptr, x, out_dim, in_dim, n_tokens, opt_bias));

            var sum_sq_err: f64 = 0.0;
            var dot_cg: f64 = 0.0;
            var norm_c: f64 = 0.0;
            var norm_g: f64 = 0.0;
            var max_abs_diff: f32 = 0.0;
            for (y_cpu, y_gpu) |c, g| {
                const d_abs = @abs(c - g);
                if (d_abs > max_abs_diff) max_abs_diff = d_abs;
                const diff = @as(f64, c) - @as(f64, g);
                sum_sq_err += diff * diff;
                dot_cg += @as(f64, c) * @as(f64, g);
                norm_c += @as(f64, c) * @as(f64, c);
                norm_g += @as(f64, g) * @as(f64, g);
            }
            const nrmse = @sqrt(sum_sq_err / (norm_c + 1e-12));
            const cos_sim = dot_cg / (@sqrt(norm_c * norm_g) + 1e-12);
            if (n_tokens <= 8) {
                try std.testing.expect(max_abs_diff < 1e-3);
            }
            try std.testing.expect(nrmse < 2e-3);
            try std.testing.expect(cos_sim >= 0.99999);
        }
    }
}

test "W19-A1 metal_gguf: matvec_b register-reuse parity (Q4_0, Q5_0, Q8_0; B=1, 4, 8; ±bias)" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;

    const allocator = std.testing.allocator;
    const out_dim: usize = 73; // non-multiple of 8
    const in_dim: usize = 288; // 9 blocks (exercises tail block beyond 8-block stride)
    const n_blocks = in_dim / 32;

    const w_q4 = try allocator.alloc(gguf.BlockQ4_0, out_dim * n_blocks);
    defer allocator.free(w_q4);
    const w_q5 = try allocator.alloc(gguf.BlockQ5_0, out_dim * n_blocks);
    defer allocator.free(w_q5);
    const w_q8 = try allocator.alloc(gguf.BlockQ8_0, out_dim * n_blocks);
    defer allocator.free(w_q8);

    for (0..out_dim) |r| {
        for (0..n_blocks) |b| {
            const idx = r * n_blocks + b;
            const scale: f16 = @floatCast(0.015 * @as(f32, @floatFromInt(((r * 7 + b * 13) % 9) + 1)));
            w_q4[idx] = .{ .d = scale, .qs = undefined };
            w_q5[idx] = .{ .d = scale, .qh = @bitCast(@as(u32, @truncate((r * 0x9E3779B1) ^ (b * 0x85EBCA6B)))), .qs = undefined };
            w_q8[idx] = .{ .d = scale, .qs = undefined };
            for (0..16) |j| {
                const byte: u8 = @truncate((r * 17 + b * 29 + j * 11 + 3) & 0xFF);
                w_q4[idx].qs[j] = byte;
                w_q5[idx].qs[j] = byte ^ 0x5A;
            }
            for (0..32) |k| {
                const v: i32 = @as(i32, @intCast((r * 13 + b * 23 + k * 7) % 201)) - 100;
                w_q8[idx].qs[k] = @intCast(v);
            }
        }
    }

    const bias = try allocator.alloc(f32, out_dim);
    defer allocator.free(bias);
    for (bias, 0..) |*bv, r| {
        bv.* = @as(f32, @floatFromInt(@as(i32, @intCast(r)) - 36)) * 0.03;
    }

    for ([_]usize{ 1, 4, 8 }) |batch_size| {
        const x = try allocator.alloc(f32, batch_size * in_dim);
        defer allocator.free(x);
        for (x, 0..) |*xv, i| {
            xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 31 + 17) % 89)) - 44)) * 0.02;
        }

        const y_cpu = try allocator.alloc(f32, batch_size * out_dim);
        defer allocator.free(y_cpu);
        const y_gpu = try allocator.alloc(f32, batch_size * out_dim);
        defer allocator.free(y_gpu);

        for ([_]?[]const f32{ null, bias }) |opt_bias| {
            // Q4_0 matvec_b
            kernels.matMulQ4_0F32Range(y_cpu, out_dim, w_q4.ptr, x, batch_size, in_dim, 0, out_dim);
            if (opt_bias) |b| for (0..batch_size) |t| kernels.addBiasInPlace(y_cpu[t * out_dim ..][0..out_dim], b);
            const desc_q4 = WeightDesc{ .kind = .q4_0, .ptr = @ptrCast(w_q4.ptr), .out_dim = out_dim, .in_dim = in_dim };
            try std.testing.expect(gpu.matVecBatch(desc_q4, y_gpu, x, batch_size, opt_bias));
            for (y_cpu, y_gpu) |c, g| try std.testing.expect(@abs(c - g) < 1e-3);

            // Q5_0 matvec_b
            kernels.matMulQ5_0F32Range(y_cpu, out_dim, w_q5.ptr, x, batch_size, in_dim, 0, out_dim);
            if (opt_bias) |b| for (0..batch_size) |t| kernels.addBiasInPlace(y_cpu[t * out_dim ..][0..out_dim], b);
            const desc_q5 = WeightDesc{ .kind = .q5_0, .ptr = @ptrCast(w_q5.ptr), .out_dim = out_dim, .in_dim = in_dim };
            try std.testing.expect(gpu.matVecBatch(desc_q5, y_gpu, x, batch_size, opt_bias));
            for (y_cpu, y_gpu) |c, g| try std.testing.expect(@abs(c - g) < 1e-3);

            // Q8_0 matvec_b
            kernels.matMulQ8_0F32Range(w_q8.ptr, x.ptr, y_cpu.ptr, batch_size, n_blocks, out_dim, 0, out_dim);
            if (opt_bias) |b| for (0..batch_size) |t| kernels.addBiasInPlace(y_cpu[t * out_dim ..][0..out_dim], b);
            const desc_q8 = WeightDesc{ .kind = .q8_0, .ptr = @ptrCast(w_q8.ptr), .out_dim = out_dim, .in_dim = in_dim };
            try std.testing.expect(gpu.matVecBatch(desc_q8, y_gpu, x, batch_size, opt_bias));
            for (y_cpu, y_gpu) |c, g| try std.testing.expect(@abs(c - g) < 1e-3);
        }
    }
}

test "W19-A1 metal_gguf: pub Metal bridge smoke test" {
    if (builtin.os.tag != .macos or isCpuForcedByEnv()) return;
    const gpu = global() orelse return error.MetalInitFailed;

    try std.testing.expect(gpu.getDevice() != null);
    try std.testing.expect(gpu.getCommandQueue() != null);
    const core_lib = gpu.getCoreLibrary() orelse return error.MissingCoreLibrary;

    // Verify core library exposes gguf_q4_0_matvec_b pipeline
    const mv_b_pipe = gpu.makeComputePipeline(core_lib, "gguf_q4_0_matvec_b") orelse return error.PipelineFailed;
    defer gpu.releaseObject(mv_b_pipe);

    // Verify compileLibraryFromSource with non-NUL-terminated slice
    const src_full =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void w19_add_one(device float* a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
        \\    if (gid < 4u) a[gid] += 1.0f;
        \\}
        \\TRAILING_GARBAGE
    ;
    const cut = std.mem.indexOf(u8, src_full, "TRAILING_GARBAGE").?;
    const lib = gpu.compileLibraryFromSource(src_full[0..cut]) orelse return error.CompileFailed;
    defer gpu.releaseObject(lib);
    const pipe = gpu.makeComputePipeline(lib, "w19_add_one") orelse return error.PipelineFailed;
    defer gpu.releaseObject(pipe);

    // Run simple kernel using bridge helpers under lock + autorelease pool
    const buf = gpu.newBufferShared(4 * @sizeOf(f32)) orelse return error.BufferFailed;
    defer gpu.releaseObject(buf);
    const ptr = gpu.bufferContents(buf) orelse return error.BufferContentsFailed;
    const floats: [*]f32 = @ptrCast(@alignCast(ptr));
    floats[0] = 1.0;
    floats[1] = 2.0;
    floats[2] = 3.0;
    floats[3] = 4.0;

    gpu.lock();
    defer gpu.unlock();
    const pool = gpu.autoreleasePoolPush();
    defer gpu.autoreleasePoolPop(pool);

    var dummy_w: [1]gguf.BlockQ4_0 = .{.{ .d = 1.0, .qs = @splat(0x88) }};
    const w_handle = gpu.acquireWeightBufferLocked(.{ .kind = .q4_0, .ptr = @ptrCast(&dummy_w), .out_dim = 1, .in_dim = 32 }) orelse return error.AcquireFailed;
    defer if (w_handle.owned_temp) gpu.releaseObject(w_handle.buf);

    const cb = gpu.newCommandBuffer() orelse return error.CmdBufFailed;
    const enc = gpu.newComputeEncoder(cb) orelse return error.EncoderFailed;
    gpu.setComputePipeline(enc, pipe);
    gpu.setEncoderBuffer(enc, buf, 0, 0);
    gpu.dispatchEncoderThreadgroups(enc, 1, 1, 1, 4, 1, 1);
    gpu.endComputeEncoding(enc);
    gpu.commitCommandBuffer(cb);
    gpu.waitUntilCompleted(cb);

    try std.testing.expectApproxEqAbs(@as(f32, 2.0), floats[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), floats[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), floats[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), floats[3], 1e-6);
}
