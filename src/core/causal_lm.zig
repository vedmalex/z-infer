const std = @import("std");
const conformer = @import("conformer.zig");
const gguf = @import("gguf.zig");
const kernels = @import("kernels.zig");
const metal_gguf = @import("metal_gguf.zig");

pub const WeightMatrix = conformer.WeightMatrix;
pub const RopeTable = conformer.RopeTable;
const PackedAct4 = kernels.PackedAct4;

// ============================================================================
// 1. Configuration & Layer Weights
// ============================================================================

pub const CausalLmConfig = struct {
    n_layers: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_seq_len: usize,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1_000_000.0,
    use_qk_norm: bool = true,
    tie_word_embeddings: bool = true,

    pub fn validate(self: CausalLmConfig) !void {
        if (self.n_layers == 0 or
            self.hidden_dim == 0 or
            self.intermediate_dim == 0 or
            self.n_heads == 0 or
            self.n_kv_heads == 0 or
            self.head_dim == 0 or
            self.vocab_size == 0 or
            self.max_seq_len == 0)
        {
            return error.InvalidConfig;
        }
        if (self.head_dim % 2 != 0) return error.InvalidConfig;
        if (self.n_heads % self.n_kv_heads != 0) return error.InvalidConfig;
        _ = try std.math.mul(usize, self.n_heads, self.head_dim);
        _ = try std.math.mul(usize, self.n_kv_heads, self.head_dim);
    }

    pub inline fn qDim(self: CausalLmConfig) usize {
        return self.n_heads * self.head_dim;
    }

    pub inline fn kvDim(self: CausalLmConfig) usize {
        return self.n_kv_heads * self.head_dim;
    }
};

pub const LayerWeights = struct {
    input_norm: []const f32, // [hidden_dim]
    q_proj: WeightMatrix, // [n_heads * head_dim, hidden_dim]
    k_proj: WeightMatrix, // [n_kv_heads * head_dim, hidden_dim]
    v_proj: WeightMatrix, // [n_kv_heads * head_dim, hidden_dim]
    o_proj: WeightMatrix, // [hidden_dim, n_heads * head_dim]
    q_norm: ?[]const f32 = null, // [head_dim], when use_qk_norm
    k_norm: ?[]const f32 = null, // [head_dim], when use_qk_norm
    post_attn_norm: []const f32, // [hidden_dim]
    gate_proj: WeightMatrix, // [intermediate_dim, hidden_dim]
    up_proj: WeightMatrix, // [intermediate_dim, hidden_dim]
    down_proj: WeightMatrix, // [hidden_dim, intermediate_dim]
};

// ============================================================================
// 2. Bounded Head-Major KV-Cache & Preallocated Scratch
// ============================================================================

/// Head-major KV-cache: `[n_layers][n_kv_heads][max_seq_len][head_dim]`.
pub const KvCache = struct {
    n_layers: usize,
    n_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    pos: usize = 0,
    k_buf: []f32,
    v_buf: []f32,

    pub fn init(allocator: std.mem.Allocator, cfg: CausalLmConfig) !KvCache {
        const layer_kv = try std.math.mul(usize, cfg.n_kv_heads, cfg.max_seq_len);
        const layer_elems = try std.math.mul(usize, layer_kv, cfg.head_dim);
        const total = try std.math.mul(usize, cfg.n_layers, layer_elems);

        const k_buf = try allocator.alloc(f32, total);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, total);
        errdefer allocator.free(v_buf);

        return .{
            .n_layers = cfg.n_layers,
            .n_kv_heads = cfg.n_kv_heads,
            .max_seq_len = cfg.max_seq_len,
            .head_dim = cfg.head_dim,
            .pos = 0,
            .k_buf = k_buf,
            .v_buf = v_buf,
        };
    }

    pub fn deinit(self: *KvCache, allocator: std.mem.Allocator) void {
        allocator.free(self.k_buf);
        allocator.free(self.v_buf);
        self.k_buf = &.{};
        self.v_buf = &.{};
        self.pos = 0;
    }

    pub inline fn reset(self: *KvCache) void {
        self.pos = 0;
    }

    inline fn headBaseOffset(self: *const KvCache, layer: usize, kv_head: usize) usize {
        return (layer * self.n_kv_heads + kv_head) * self.max_seq_len * self.head_dim;
    }

    pub inline fn kSlice(self: *KvCache, layer: usize, kv_head: usize, seq_pos: usize) []f32 {
        const off = self.headBaseOffset(layer, kv_head) + seq_pos * self.head_dim;
        return self.k_buf[off..][0..self.head_dim];
    }

    pub inline fn vSlice(self: *KvCache, layer: usize, kv_head: usize, seq_pos: usize) []f32 {
        const off = self.headBaseOffset(layer, kv_head) + seq_pos * self.head_dim;
        return self.v_buf[off..][0..self.head_dim];
    }

    pub inline fn kHeadConst(self: *const KvCache, layer: usize, kv_head: usize) []const f32 {
        const off = self.headBaseOffset(layer, kv_head);
        return self.k_buf[off..][0 .. self.max_seq_len * self.head_dim];
    }

    pub inline fn vHeadConst(self: *const KvCache, layer: usize, kv_head: usize) []const f32 {
        const off = self.headBaseOffset(layer, kv_head);
        return self.v_buf[off..][0 .. self.max_seq_len * self.head_dim];
    }
};

/// Preallocated scratch buffers (0 allocations in `prefill` and `decodeStep`).
pub const CausalLmScratch = struct {
    x_buf: []f32, // [max_seq_len * hidden_dim]
    norm_buf: []f32, // [max_seq_len * hidden_dim]
    q_buf: []f32, // [max_seq_len * q_dim]
    k_buf: []f32, // [max_seq_len * kv_dim]
    v_buf: []f32, // [max_seq_len * kv_dim]
    attn_out: []f32, // [max_seq_len * q_dim]
    proj_out: []f32, // [max_seq_len * hidden_dim]
    gate_buf: []f32, // [max_seq_len * intermediate_dim]
    up_buf: []f32, // [max_seq_len * intermediate_dim]
    last_norm: []f32, // [hidden_dim]
    logits: []f32, // [vocab_size]
    packed_act: []PackedAct4, // [((max_seq_len + 3) / 4) * (max_in_dim / 32)]
    q8_act: []gguf.BlockQ8_0, // [max_in_dim / 32] for single-token Q8_0 matVec

    pub fn init(allocator: std.mem.Allocator, cfg: CausalLmConfig) !CausalLmScratch {
        const t_h = try std.math.mul(usize, cfg.max_seq_len, cfg.hidden_dim);
        const t_q = try std.math.mul(usize, cfg.max_seq_len, cfg.qDim());
        const t_kv = try std.math.mul(usize, cfg.max_seq_len, cfg.kvDim());
        const t_inter = try std.math.mul(usize, cfg.max_seq_len, cfg.intermediate_dim);

        const max_in_dim = @max(cfg.hidden_dim, @max(cfg.qDim(), cfg.intermediate_dim));
        const n_chunks = (cfg.max_seq_len + 3) / 4;
        const n_packed = try std.math.mul(usize, n_chunks, max_in_dim / 32);
        const n_q8 = max_in_dim / 32;

        const x_buf = try allocator.alloc(f32, t_h);
        errdefer allocator.free(x_buf);
        const norm_buf = try allocator.alloc(f32, t_h);
        errdefer allocator.free(norm_buf);
        const q_buf = try allocator.alloc(f32, t_q);
        errdefer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, t_kv);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, t_kv);
        errdefer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, t_q);
        errdefer allocator.free(attn_out);
        const proj_out = try allocator.alloc(f32, t_h);
        errdefer allocator.free(proj_out);
        const gate_buf = try allocator.alloc(f32, t_inter);
        errdefer allocator.free(gate_buf);
        const up_buf = try allocator.alloc(f32, t_inter);
        errdefer allocator.free(up_buf);
        const last_norm = try allocator.alloc(f32, cfg.hidden_dim);
        errdefer allocator.free(last_norm);
        const logits = try allocator.alloc(f32, cfg.vocab_size);
        errdefer allocator.free(logits);
        const packed_act: []PackedAct4 = if (n_packed > 0) try allocator.alloc(PackedAct4, n_packed) else &.{};
        errdefer if (packed_act.len > 0) allocator.free(packed_act);
        const q8_act: []gguf.BlockQ8_0 = if (n_q8 > 0) try allocator.alloc(gguf.BlockQ8_0, n_q8) else &.{};
        errdefer if (q8_act.len > 0) allocator.free(q8_act);

        return .{
            .x_buf = x_buf,
            .norm_buf = norm_buf,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .proj_out = proj_out,
            .gate_buf = gate_buf,
            .up_buf = up_buf,
            .last_norm = last_norm,
            .logits = logits,
            .packed_act = packed_act,
            .q8_act = q8_act,
        };
    }

    pub fn deinit(self: *CausalLmScratch, allocator: std.mem.Allocator) void {
        allocator.free(self.x_buf);
        allocator.free(self.norm_buf);
        allocator.free(self.q_buf);
        allocator.free(self.k_buf);
        allocator.free(self.v_buf);
        allocator.free(self.attn_out);
        allocator.free(self.proj_out);
        allocator.free(self.gate_buf);
        allocator.free(self.up_buf);
        allocator.free(self.last_norm);
        allocator.free(self.logits);
        if (self.packed_act.len > 0) allocator.free(self.packed_act);
        if (self.q8_act.len > 0) allocator.free(self.q8_act);
    }
};

// ============================================================================
// 3. CausalLm (Qwen3 / Llama-style Transformer Decoder)
// ============================================================================

pub const CausalLm = struct {
    allocator: std.mem.Allocator,
    cfg: CausalLmConfig,
    layers: []const LayerWeights,
    final_norm: []const f32,
    token_embd: WeightMatrix,
    lm_head: WeightMatrix,
    pool: ?*kernels.ThreadPool,
    rope: RopeTable,
    kv: KvCache,
    scratch: CausalLmScratch,
    gpu_dec: ?metal_gguf.CausalLmDecodeCtx = null,
    gpu_dec_unsupported: bool = false,
    gpu_kv_synced_pos: usize = 0,
    gpu_kv_ahead: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: CausalLmConfig,
        layers: []const LayerWeights,
        final_norm: []const f32,
        token_embd: WeightMatrix,
        lm_head: WeightMatrix,
        pool: ?*kernels.ThreadPool,
    ) !CausalLm {
        try cfg.validate();

        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        if (layers.len != cfg.n_layers) return error.InvalidWeights;
        if (final_norm.len != cfg.hidden_dim) return error.InvalidWeights;
        if (token_embd.out_dim != cfg.vocab_size or token_embd.in_dim != cfg.hidden_dim) return error.InvalidWeights;
        if (lm_head.out_dim != cfg.vocab_size or lm_head.in_dim != cfg.hidden_dim) return error.InvalidWeights;

        for (layers) |layer| {
            if (layer.input_norm.len != cfg.hidden_dim) return error.InvalidWeights;
            if (layer.q_proj.out_dim != q_dim or layer.q_proj.in_dim != cfg.hidden_dim) return error.InvalidWeights;
            if (layer.k_proj.out_dim != kv_dim or layer.k_proj.in_dim != cfg.hidden_dim) return error.InvalidWeights;
            if (layer.v_proj.out_dim != kv_dim or layer.v_proj.in_dim != cfg.hidden_dim) return error.InvalidWeights;
            if (layer.o_proj.out_dim != cfg.hidden_dim or layer.o_proj.in_dim != q_dim) return error.InvalidWeights;
            if (cfg.use_qk_norm) {
                const qn = layer.q_norm orelse return error.InvalidWeights;
                const kn = layer.k_norm orelse return error.InvalidWeights;
                if (qn.len != cfg.head_dim or kn.len != cfg.head_dim) return error.InvalidWeights;
            }
            if (layer.post_attn_norm.len != cfg.hidden_dim) return error.InvalidWeights;
            if (layer.gate_proj.out_dim != cfg.intermediate_dim or layer.gate_proj.in_dim != cfg.hidden_dim) return error.InvalidWeights;
            if (layer.up_proj.out_dim != cfg.intermediate_dim or layer.up_proj.in_dim != cfg.hidden_dim) return error.InvalidWeights;
            if (layer.down_proj.out_dim != cfg.hidden_dim or layer.down_proj.in_dim != cfg.intermediate_dim) return error.InvalidWeights;
        }

        var rope = try RopeTable.init(allocator, cfg.max_seq_len, cfg.head_dim, cfg.rope_theta);
        errdefer rope.deinit(allocator);

        var kv = try KvCache.init(allocator, cfg);
        errdefer kv.deinit(allocator);

        var scratch = try CausalLmScratch.init(allocator, cfg);
        errdefer scratch.deinit(allocator);

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .layers = layers,
            .final_norm = final_norm,
            .token_embd = token_embd,
            .lm_head = lm_head,
            .pool = pool,
            .rope = rope,
            .kv = kv,
            .scratch = scratch,
        };
    }

    pub fn deinit(self: *CausalLm) void {
        if (self.gpu_dec) |*ctx| ctx.deinit();
        self.gpu_dec = null;
        self.scratch.deinit(self.allocator);
        self.kv.deinit(self.allocator);
        self.rope.deinit(self.allocator);
    }

    pub inline fn resetCache(self: *CausalLm) void {
        self.kv.reset();
        self.gpu_kv_synced_pos = 0;
        self.gpu_kv_ahead = false;
    }

    /// Lookup embedding row `tok` into `out[0..hidden_dim]`.
    /// Supports `.f32`, `.f16`, `.q8_0`, `.q5_0` `token_embd`.
    pub fn embedToken(self: *const CausalLm, tok: u32, out: []f32) void {
        const d = self.cfg.hidden_dim;
        std.debug.assert(out.len >= d);
        const dst = out[0..d];
        if (tok >= self.cfg.vocab_size) {
            @memset(dst, 0.0);
            return;
        }
        const row: usize = @intCast(tok);
        switch (self.token_embd.data) {
            .f32 => |w_ptr| {
                const src = w_ptr + row * d;
                for (0..d) |i| dst[i] = src[i];
            },
            .f16 => |w_ptr| {
                const src = w_ptr + row * d;
                for (0..d) |i| dst[i] = @floatCast(src[i]);
            },
            .q8_0 => |w_ptr| {
                const n_blocks = d / 32;
                kernels.dequantizeRowQ8_0(w_ptr + row * n_blocks, dst, 1.0);
            },
            .q5_0 => |w_ptr| {
                const n_blocks = d / 32;
                dequantizeRowQ5_0(w_ptr + row * n_blocks, dst);
            },
        }
    }

    /// Run `n_tokens` embeddings `[n_tokens, hidden_dim]` through all layers,
    /// appending K/V to `self.kv` at `self.kv.pos .. self.kv.pos + n_tokens`.
    /// Materializes `final_norm` + `lm_head` ONLY for the last token, returning `logits[0..vocab_size]`.
    pub fn prefill(self: *CausalLm, embs: []const f32, n_tokens: usize) ![]const f32 {
        if (n_tokens == 0) return error.EmptyInput;
        const hidden_dim = self.cfg.hidden_dim;
        const q_dim = self.cfg.qDim();
        const kv_dim = self.cfg.kvDim();
        const head_dim = self.cfg.head_dim;
        const inter_dim = self.cfg.intermediate_dim;

        if (embs.len < n_tokens * hidden_dim) return error.InvalidInput;
        if (self.kv.pos + n_tokens > self.cfg.max_seq_len) return error.ContextExceeded;

        if (self.gpu_kv_ahead) {
            if (self.gpu_dec) |*ctx| {
                if (metal_gguf.global()) |gpu| {
                    _ = gpu.syncCausalLmKvFromGpu(ctx, self.kv.k_buf, self.kv.v_buf, self.kv.pos);
                }
            }
            self.gpu_kv_ahead = false;
        }

        const start_pos = self.kv.pos;
        const x = self.scratch.x_buf[0 .. n_tokens * hidden_dim];
        @memcpy(x, embs[0 .. n_tokens * hidden_dim]);

        const norm = self.scratch.norm_buf[0 .. n_tokens * hidden_dim];
        const q_buf = self.scratch.q_buf[0 .. n_tokens * q_dim];
        const k_buf = self.scratch.k_buf[0 .. n_tokens * kv_dim];
        const v_buf = self.scratch.v_buf[0 .. n_tokens * kv_dim];
        const attn_out = self.scratch.attn_out[0 .. n_tokens * q_dim];
        const proj_out = self.scratch.proj_out[0 .. n_tokens * hidden_dim];
        const gate_buf = self.scratch.gate_buf[0 .. n_tokens * inter_dim];
        const up_buf = self.scratch.up_buf[0 .. n_tokens * inter_dim];

        if (self.pool) |p| p.beginBurst();
        defer if (self.pool) |p| p.endBurst();

        for (self.layers, 0..) |layer, layer_idx| {
            // 1. Input RMSNorm
            for (0..n_tokens) |t| {
                kernels.rmsNorm(
                    x[t * hidden_dim ..][0..hidden_dim],
                    norm[t * hidden_dim ..][0..hidden_dim],
                    layer.input_norm.ptr,
                    self.cfg.rms_norm_eps,
                );
            }

            // 2. Q / K / V projections
            const qkv_q8 = maybeQuantizeQ8Row(
                &self.scratch,
                norm,
                n_tokens,
                hidden_dim,
                layer.q_proj.data == .q8_0 or layer.k_proj.data == .q8_0 or layer.v_proj.data == .q8_0,
            );
            const qkv_packed = maybePack(
                &self.scratch,
                norm,
                n_tokens,
                hidden_dim,
                needsPackedForTokens(layer.q_proj, n_tokens) or
                    needsPackedForTokens(layer.k_proj, n_tokens) or
                    needsPackedForTokens(layer.v_proj, n_tokens),
            );
            matMulProj(self.pool, layer.q_proj, q_buf, norm, qkv_packed, qkv_q8, n_tokens);
            matMulProj(self.pool, layer.k_proj, k_buf, norm, qkv_packed, qkv_q8, n_tokens);
            matMulProj(self.pool, layer.v_proj, v_buf, norm, qkv_packed, qkv_q8, n_tokens);

            // 3. Optional per-head QK-RMSNorm + NEOX RoPE + write K/V into KvCache
            for (0..n_tokens) |t| {
                const seq_pos = start_pos + t;
                const cos_row = self.rope.cosRow(seq_pos);
                const sin_row = self.rope.sinRow(seq_pos);

                for (0..self.cfg.n_heads) |h| {
                    const q_head = q_buf[t * q_dim + h * head_dim ..][0..head_dim];
                    if (self.cfg.use_qk_norm) {
                        kernels.rmsNorm(q_head, q_head, layer.q_norm.?.ptr, self.cfg.rms_norm_eps);
                    }
                    kernels.ropeNeoxInPlace(q_head, cos_row, sin_row);
                }

                for (0..self.cfg.n_kv_heads) |kh| {
                    const k_head = k_buf[t * kv_dim + kh * head_dim ..][0..head_dim];
                    if (self.cfg.use_qk_norm) {
                        kernels.rmsNorm(k_head, k_head, layer.k_norm.?.ptr, self.cfg.rms_norm_eps);
                    }
                    kernels.ropeNeoxInPlace(k_head, cos_row, sin_row);
                    @memcpy(self.kv.kSlice(layer_idx, kh, seq_pos), k_head);
                    @memcpy(
                        self.kv.vSlice(layer_idx, kh, seq_pos),
                        v_buf[t * kv_dim + kh * head_dim ..][0..head_dim],
                    );
                }
            }

            // 4. Causal GQA online softmax (fastExp4)
            self.causalGqaAttention(layer_idx, start_pos, n_tokens, q_buf, attn_out);

            // 5. Output projection + residual
            const o_q8 = maybeQuantizeQ8Row(&self.scratch, attn_out, n_tokens, q_dim, layer.o_proj.data == .q8_0);
            const o_packed = maybePack(&self.scratch, attn_out, n_tokens, q_dim, needsPackedForTokens(layer.o_proj, n_tokens));
            matMulProj(self.pool, layer.o_proj, proj_out, attn_out, o_packed, o_q8, n_tokens);
            addInPlace(x, proj_out);

            // 6. Post-attention RMSNorm
            for (0..n_tokens) |t| {
                kernels.rmsNorm(
                    x[t * hidden_dim ..][0..hidden_dim],
                    norm[t * hidden_dim ..][0..hidden_dim],
                    layer.post_attn_norm.ptr,
                    self.cfg.rms_norm_eps,
                );
            }

            // 7. SwiGLU MLP: down(silu(gate(norm)) * up(norm)) + residual
            const mlp_q8 = maybeQuantizeQ8Row(
                &self.scratch,
                norm,
                n_tokens,
                hidden_dim,
                layer.gate_proj.data == .q8_0 or layer.up_proj.data == .q8_0,
            );
            const mlp_packed = maybePack(
                &self.scratch,
                norm,
                n_tokens,
                hidden_dim,
                needsPackedForTokens(layer.gate_proj, n_tokens) or needsPackedForTokens(layer.up_proj, n_tokens),
            );
            matMulProj(self.pool, layer.gate_proj, gate_buf, norm, mlp_packed, mlp_q8, n_tokens);
            matMulProj(self.pool, layer.up_proj, up_buf, norm, mlp_packed, mlp_q8, n_tokens);
            kernels.siluInPlace(gate_buf);
            mulInPlace(gate_buf, up_buf);

            const down_q8 = maybeQuantizeQ8Row(&self.scratch, gate_buf, n_tokens, inter_dim, layer.down_proj.data == .q8_0);
            const down_packed = maybePack(&self.scratch, gate_buf, n_tokens, inter_dim, needsPackedForTokens(layer.down_proj, n_tokens));
            matMulProj(self.pool, layer.down_proj, proj_out, gate_buf, down_packed, down_q8, n_tokens);
            addInPlace(x, proj_out);
        }

        self.kv.pos = start_pos + n_tokens;

        // 8. Final RMSNorm + lm_head ONLY for the last token
        const last_x = x[(n_tokens - 1) * hidden_dim ..][0..hidden_dim];
        kernels.rmsNorm(last_x, self.scratch.last_norm, self.final_norm.ptr, self.cfg.rms_norm_eps);

        const lm_q8 = maybeQuantizeQ8Row(&self.scratch, self.scratch.last_norm, 1, hidden_dim, self.lm_head.data == .q8_0);
        const lm_packed = maybePack(&self.scratch, self.scratch.last_norm, 1, hidden_dim, needsPackedForTokens(self.lm_head, 1));
        matMulProj(self.pool, self.lm_head, self.scratch.logits, self.scratch.last_norm, lm_packed, lm_q8, 1);

        return self.scratch.logits;
    }

    /// Single-token autoregressive decode step (0 allocations).
    pub fn decodeStep(self: *CausalLm, emb: []const f32) ![]const f32 {
        return self.prefill(emb, 1);
    }

    /// Single-token greedy autoregressive decode step returning the argmax token ID.
    /// Uses 1-pass Metal GPU decoder (persistent GPU KV-cache + GPU argmax -> 4B readback)
    /// when available and weights are GPU-compatible, with transparent CPU fallback.
    pub fn decodeStepArgmax(self: *CausalLm, emb: []const f32) !u32 {
        if (emb.len < self.cfg.hidden_dim) return error.InvalidInput;
        if (self.kv.pos >= self.cfg.max_seq_len) return error.ContextExceeded;

        if (!self.gpu_dec_unsupported and
            self.cfg.head_dim <= 128 and
            self.cfg.n_layers <= metal_gguf.MAX_GPU_DEC_LAYERS)
        {
            if (metal_gguf.global()) |gpu| {
                if (self.gpu_dec == null) {
                    var layer_descs: [metal_gguf.MAX_GPU_DEC_LAYERS]metal_gguf.CausalLmLayerDesc = undefined;
                    var all_ok = true;
                    const lm_head_desc = self.lm_head.toMetalDesc() orelse blk: {
                        all_ok = false;
                        break :blk undefined;
                    };
                    if (all_ok) {
                        for (self.layers, 0..) |l, i| {
                            const qp = l.q_proj.toMetalDesc() orelse {
                                all_ok = false;
                                break;
                            };
                            const kp = l.k_proj.toMetalDesc() orelse {
                                all_ok = false;
                                break;
                            };
                            const vp = l.v_proj.toMetalDesc() orelse {
                                all_ok = false;
                                break;
                            };
                            const op = l.o_proj.toMetalDesc() orelse {
                                all_ok = false;
                                break;
                            };
                            const gp = l.gate_proj.toMetalDesc() orelse {
                                all_ok = false;
                                break;
                            };
                            const up = l.up_proj.toMetalDesc() orelse {
                                all_ok = false;
                                break;
                            };
                            const dp = l.down_proj.toMetalDesc() orelse {
                                all_ok = false;
                                break;
                            };
                            layer_descs[i] = .{
                                .input_norm = l.input_norm,
                                .q_proj = qp,
                                .k_proj = kp,
                                .v_proj = vp,
                                .o_proj = op,
                                .q_norm = l.q_norm,
                                .k_norm = l.k_norm,
                                .post_attn_norm = l.post_attn_norm,
                                .gate_proj = gp,
                                .up_proj = up,
                                .down_proj = dp,
                            };
                        }
                    }
                    if (all_ok) {
                        const gpu_cfg = metal_gguf.CausalLmGpuConfig{
                            .n_layers = self.cfg.n_layers,
                            .hidden_dim = self.cfg.hidden_dim,
                            .intermediate_dim = self.cfg.intermediate_dim,
                            .n_heads = self.cfg.n_heads,
                            .n_kv_heads = self.cfg.n_kv_heads,
                            .head_dim = self.cfg.head_dim,
                            .vocab_size = self.cfg.vocab_size,
                            .max_seq_len = self.cfg.max_seq_len,
                            .rms_norm_eps = self.cfg.rms_norm_eps,
                            .use_qk_norm = self.cfg.use_qk_norm,
                        };
                        self.gpu_dec = gpu.initCausalLmDecodeCtx(
                            gpu_cfg,
                            layer_descs[0..self.cfg.n_layers],
                            self.final_norm,
                            lm_head_desc,
                            self.rope.cos_buf,
                            self.rope.sin_buf,
                        );
                        self.gpu_kv_synced_pos = 0;
                    }
                    if (self.gpu_dec == null) {
                        self.gpu_dec_unsupported = true;
                    }
                }

                if (self.gpu_dec) |*ctx| {
                    var sync_ok = true;
                    if (self.gpu_kv_synced_pos != self.kv.pos) {
                        sync_ok = gpu.syncCausalLmKvToGpu(ctx, self.kv.k_buf, self.kv.v_buf, self.kv.pos);
                        if (sync_ok) self.gpu_kv_synced_pos = self.kv.pos;
                    }
                    if (sync_ok) {
                        if (gpu.runCausalLmDecodeStep(ctx, self.kv.pos, emb[0..self.cfg.hidden_dim])) |tok| {
                            self.kv.pos += 1;
                            self.gpu_kv_synced_pos = self.kv.pos;
                            self.gpu_kv_ahead = true;
                            return tok;
                        }
                    }
                }
            }
        }

        const logits = try self.decodeStep(emb);
        return argmax(logits);
    }

    fn causalGqaAttention(
        self: *const CausalLm,
        layer_idx: usize,
        start_pos: usize,
        n_tokens: usize,
        q_buf: []const f32,
        attn_out: []f32,
    ) void {
        const total_tasks = n_tokens * self.cfg.n_heads;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));

        if (self.pool) |p| {
            if (p.n_workers > 0 and total_tasks > 1) {
                var ctx = AttnCtx{
                    .lm = self,
                    .layer_idx = layer_idx,
                    .start_pos = start_pos,
                    .q_buf = q_buf,
                    .attn_out = attn_out,
                    .scale = scale,
                    .total_tasks = total_tasks,
                    .next_task = .init(0),
                };
                p.dispatch(attnWorker, @ptrCast(&ctx));
                return;
            }
        }

        for (0..total_tasks) |task_idx| {
            const t = task_idx / self.cfg.n_heads;
            const h = task_idx % self.cfg.n_heads;
            self.causalGqaHead(layer_idx, start_pos, t, h, scale, q_buf, attn_out);
        }
    }

    const AttnCtx = struct {
        lm: *const CausalLm,
        layer_idx: usize,
        start_pos: usize,
        q_buf: []const f32,
        attn_out: []f32,
        scale: f32,
        total_tasks: usize,
        next_task: std.atomic.Value(usize),
    };

    fn attnWorker(raw_ctx: *const anyopaque, _: usize, _: usize) void {
        const ctx: *AttnCtx = @ptrCast(@alignCast(@constCast(raw_ctx)));
        const n_heads = ctx.lm.cfg.n_heads;
        while (true) {
            const task_idx = ctx.next_task.fetchAdd(1, .monotonic);
            if (task_idx >= ctx.total_tasks) break;
            const t = task_idx / n_heads;
            const h = task_idx % n_heads;
            ctx.lm.causalGqaHead(ctx.layer_idx, ctx.start_pos, t, h, ctx.scale, ctx.q_buf, ctx.attn_out);
        }
    }

    fn causalGqaHead(
        self: *const CausalLm,
        layer_idx: usize,
        start_pos: usize,
        t: usize,
        h: usize,
        scale: f32,
        q_buf: []const f32,
        attn_out: []f32,
    ) void {
        const head_dim = self.cfg.head_dim;
        const q_dim = self.cfg.qDim();
        const heads_per_kv = self.cfg.n_heads / self.cfg.n_kv_heads;
        const kh = h / heads_per_kv;
        const kv_len = start_pos + t + 1;

        const q_vec = q_buf[t * q_dim + h * head_dim ..][0..head_dim];
        const out_vec = attn_out[t * q_dim + h * head_dim ..][0..head_dim];
        const k_base = self.kv.kHeadConst(layer_idx, kh);
        const v_base = self.kv.vHeadConst(layer_idx, kh);

        @memset(out_vec, 0.0);
        var m: f32 = -std.math.inf(f32);
        var l_sum: f32 = 0.0;

        var k_pos: usize = 0;
        while (k_pos + 4 <= kv_len) : (k_pos += 4) {
            const s0 = kernels.dotF32(q_vec, k_base[k_pos * head_dim ..][0..head_dim]) * scale;
            const s1 = kernels.dotF32(q_vec, k_base[(k_pos + 1) * head_dim ..][0..head_dim]) * scale;
            const s2 = kernels.dotF32(q_vec, k_base[(k_pos + 2) * head_dim ..][0..head_dim]) * scale;
            const s3 = kernels.dotF32(q_vec, k_base[(k_pos + 3) * head_dim ..][0..head_dim]) * scale;

            const m_chunk = @max(@max(s0, s1), @max(s2, s3));
            const m_new = @max(m, m_chunk);

            if (m > -std.math.inf(f32)) {
                const alpha = fastExpScalar(m - m_new);
                scaleInPlace(out_vec, alpha);
                l_sum *= alpha;
            }

            const p4: [4]f32 = kernels.fastExp4(.{ s0 - m_new, s1 - m_new, s2 - m_new, s3 - m_new });
            l_sum += (p4[0] + p4[1]) + (p4[2] + p4[3]);
            kernels.axpyF32(out_vec, v_base[k_pos * head_dim ..][0..head_dim], p4[0]);
            kernels.axpyF32(out_vec, v_base[(k_pos + 1) * head_dim ..][0..head_dim], p4[1]);
            kernels.axpyF32(out_vec, v_base[(k_pos + 2) * head_dim ..][0..head_dim], p4[2]);
            kernels.axpyF32(out_vec, v_base[(k_pos + 3) * head_dim ..][0..head_dim], p4[3]);
            m = m_new;
        }

        if (k_pos < kv_len) {
            const rem = kv_len - k_pos;
            var s_arr: [4]f32 = .{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
            var m_chunk: f32 = -std.math.inf(f32);
            for (0..rem) |j| {
                const s = kernels.dotF32(q_vec, k_base[(k_pos + j) * head_dim ..][0..head_dim]) * scale;
                s_arr[j] = s;
                if (s > m_chunk) m_chunk = s;
            }
            const m_new = @max(m, m_chunk);
            if (m > -std.math.inf(f32)) {
                const alpha = fastExpScalar(m - m_new);
                scaleInPlace(out_vec, alpha);
                l_sum *= alpha;
            }
            var diff: [4]f32 = .{ -88.0, -88.0, -88.0, -88.0 };
            for (0..rem) |j| diff[j] = s_arr[j] - m_new;
            const p4: [4]f32 = kernels.fastExp4(diff);
            for (0..rem) |j| {
                l_sum += p4[j];
                kernels.axpyF32(out_vec, v_base[(k_pos + j) * head_dim ..][0..head_dim], p4[j]);
            }
        }

        const inv_l: f32 = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
        scaleInPlace(out_vec, inv_l);
    }
};

/// Deterministic argmax with lowest-index tie-breaking.
pub fn argmax(logits: []const f32) u32 {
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
// 4. Internal SIMD Helpers
// ============================================================================

inline fn fastExpScalar(x: f32) f32 {
    const v: [4]f32 = kernels.fastExp4(.{ x, 0.0, 0.0, 0.0 });
    return v[0];
}

fn needsPackedForTokens(w: WeightMatrix, n_tokens: usize) bool {
    if (w.willUseGpu(n_tokens)) return false;
    if (n_tokens == 1 and w.data == .q8_0) return false;
    return w.needsPacked();
}

fn maybeQuantizeQ8Row(
    scratch: *CausalLmScratch,
    x: []const f32,
    n_tokens: usize,
    in_dim: usize,
    needed: bool,
) ?[]const gguf.BlockQ8_0 {
    if (n_tokens != 1 or !needed or in_dim % 32 != 0 or scratch.q8_act.len == 0) return null;
    const n_blocks = in_dim / 32;
    kernels.quantizeRowQ8_0(x[0..in_dim], scratch.q8_act.ptr);
    return scratch.q8_act[0..n_blocks];
}

fn matMulProj(
    pool: ?*kernels.ThreadPool,
    w: WeightMatrix,
    out: []f32,
    x: []const f32,
    packed_act: ?[]const PackedAct4,
    q8_act: ?[]const gguf.BlockQ8_0,
    n_tokens: usize,
) void {
    if (n_tokens == 1) {
        if (q8_act) |q8| {
            if (w.data == .q8_0) {
                const w_ptr = w.data.q8_0;
                const n_blocks = w.in_dim / 32;
                const tile: usize = 64;
                if (pool) |p| {
                    if (p.n_workers > 0 and w.out_dim > tile) {
                        const Ctx = struct {
                            w_ptr: [*]align(1) const gguf.BlockQ8_0,
                            q8_ptr: [*]const gguf.BlockQ8_0,
                            out_ptr: [*]f32,
                            n_blocks: usize,
                            out_dim: usize,
                            next_row: std.atomic.Value(usize),
                        };
                        var ctx = Ctx{
                            .w_ptr = w_ptr,
                            .q8_ptr = q8.ptr,
                            .out_ptr = out.ptr,
                            .n_blocks = n_blocks,
                            .out_dim = w.out_dim,
                            .next_row = std.atomic.Value(usize).init(0),
                        };
                        const worker = struct {
                            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                                const c: *Ctx = @ptrCast(@alignCast(@constCast(raw)));
                                while (true) {
                                    const r_start = c.next_row.fetchAdd(tile, .monotonic);
                                    if (r_start >= c.out_dim) break;
                                    const r_end = @min(r_start + tile, c.out_dim);
                                    kernels.matVecQ8_0Range(c.w_ptr, c.q8_ptr, c.out_ptr, c.n_blocks, r_start, r_end);
                                }
                            }
                        }.run;
                        p.dispatch(worker, &ctx);
                        return;
                    }
                }
                kernels.matVecQ8_0Range(w_ptr, q8.ptr, out.ptr, n_blocks, 0, w.out_dim);
                return;
            }
        }
    }
    w.matMul(pool, out, x, packed_act, n_tokens, null);
}

fn maybePack(
    scratch: *CausalLmScratch,
    x: []const f32,
    n_tokens: usize,
    in_dim: usize,
    needed: bool,
) ?[]const PackedAct4 {
    if (!needed or in_dim % 32 != 0 or scratch.packed_act.len == 0) return null;
    const n_chunks = (n_tokens + 3) / 4;
    const n_blocks = in_dim / 32;
    const count = n_chunks * n_blocks;
    kernels.quantizeMatrixPacked4(x.ptr, scratch.packed_act.ptr, n_tokens, in_dim);
    return scratch.packed_act[0..count];
}

fn dequantizeRowQ5_0(src: [*]align(1) const gguf.BlockQ5_0, dst: []f32) void {
    const n_blocks = dst.len / 32;
    const V8f = @Vector(8, f32);
    const V8i = @Vector(8, i8);
    for (0..n_blocks) |b| {
        const blk = src[b];
        const q_arr: [32]i8 = kernels.unpackQ5_0ToI8(blk);
        const s: V8f = @splat(@as(f32, @floatCast(blk.d)));
        const base = b * 32;
        inline for (0..4) |j| {
            const qv: V8i = q_arr[j * 8 ..][0..8].*;
            dst[base + j * 8 ..][0..8].* = @as(V8f, @floatFromInt(qv)) * s;
        }
    }
}

fn addInPlace(dst: []f32, src: []const f32) void {
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 7 < dst.len) : (i += 8) {
        dst[i..][0..8].* = @as(V8, dst[i..][0..8].*) + @as(V8, src[i..][0..8].*);
    }
    while (i < dst.len) : (i += 1) {
        dst[i] += src[i];
    }
}

fn mulInPlace(dst: []f32, src: []const f32) void {
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 7 < dst.len) : (i += 8) {
        dst[i..][0..8].* = @as(V8, dst[i..][0..8].*) * @as(V8, src[i..][0..8].*);
    }
    while (i < dst.len) : (i += 1) {
        dst[i] *= src[i];
    }
}

fn scaleInPlace(dst: []f32, alpha: f32) void {
    const V8 = @Vector(8, f32);
    const av: V8 = @splat(alpha);
    var i: usize = 0;
    while (i + 7 < dst.len) : (i += 8) {
        dst[i..][0..8].* = @as(V8, dst[i..][0..8].*) * av;
    }
    while (i < dst.len) : (i += 1) {
        dst[i] *= alpha;
    }
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

const SyntheticModel = struct {
    allocator: std.mem.Allocator,
    cfg: CausalLmConfig,
    layers: []LayerWeights,
    bufs: std.ArrayList([]f32),
    final_norm: []f32,
    token_embd: WeightMatrix,
    lm_head: WeightMatrix,

    fn init(allocator: std.mem.Allocator, cfg: CausalLmConfig) !SyntheticModel {
        var bufs: std.ArrayList([]f32) = .empty;
        errdefer {
            for (bufs.items) |b| allocator.free(b);
            bufs.deinit(allocator);
        }

        var prng = std.Random.DefaultPrng.init(0x5EED_4B01);
        const rand = prng.random();

        const allocFilled = struct {
            fn f(
                alloc: std.mem.Allocator,
                list: *std.ArrayList([]f32),
                r: std.Random,
                n: usize,
                scale: f32,
                bias: f32,
            ) ![]f32 {
                const s = try alloc.alloc(f32, n);
                errdefer alloc.free(s);
                for (s) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale + bias;
                try list.append(alloc, s);
                return s;
            }
        }.f;

        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const layers = try allocator.alloc(LayerWeights, cfg.n_layers);
        errdefer allocator.free(layers);

        for (layers) |*layer| {
            const in_norm = try allocFilled(allocator, &bufs, rand, cfg.hidden_dim, 0.1, 1.0);
            const qw = try allocFilled(allocator, &bufs, rand, q_dim * cfg.hidden_dim, 0.15, 0.0);
            const kw = try allocFilled(allocator, &bufs, rand, kv_dim * cfg.hidden_dim, 0.15, 0.0);
            const vw = try allocFilled(allocator, &bufs, rand, kv_dim * cfg.hidden_dim, 0.15, 0.0);
            const ow = try allocFilled(allocator, &bufs, rand, cfg.hidden_dim * q_dim, 0.15, 0.0);
            const qn = try allocFilled(allocator, &bufs, rand, cfg.head_dim, 0.1, 1.0);
            const kn = try allocFilled(allocator, &bufs, rand, cfg.head_dim, 0.1, 1.0);
            const post_norm = try allocFilled(allocator, &bufs, rand, cfg.hidden_dim, 0.1, 1.0);
            const gw = try allocFilled(allocator, &bufs, rand, cfg.intermediate_dim * cfg.hidden_dim, 0.15, 0.0);
            const uw = try allocFilled(allocator, &bufs, rand, cfg.intermediate_dim * cfg.hidden_dim, 0.15, 0.0);
            const dw = try allocFilled(allocator, &bufs, rand, cfg.hidden_dim * cfg.intermediate_dim, 0.15, 0.0);

            layer.* = .{
                .input_norm = in_norm,
                .q_proj = .{ .out_dim = q_dim, .in_dim = cfg.hidden_dim, .data = .{ .f32 = qw.ptr } },
                .k_proj = .{ .out_dim = kv_dim, .in_dim = cfg.hidden_dim, .data = .{ .f32 = kw.ptr } },
                .v_proj = .{ .out_dim = kv_dim, .in_dim = cfg.hidden_dim, .data = .{ .f32 = vw.ptr } },
                .o_proj = .{ .out_dim = cfg.hidden_dim, .in_dim = q_dim, .data = .{ .f32 = ow.ptr } },
                .q_norm = qn,
                .k_norm = kn,
                .post_attn_norm = post_norm,
                .gate_proj = .{ .out_dim = cfg.intermediate_dim, .in_dim = cfg.hidden_dim, .data = .{ .f32 = gw.ptr } },
                .up_proj = .{ .out_dim = cfg.intermediate_dim, .in_dim = cfg.hidden_dim, .data = .{ .f32 = uw.ptr } },
                .down_proj = .{ .out_dim = cfg.hidden_dim, .in_dim = cfg.intermediate_dim, .data = .{ .f32 = dw.ptr } },
            };
        }

        const final_norm = try allocFilled(allocator, &bufs, rand, cfg.hidden_dim, 0.1, 1.0);
        const emb_w = try allocFilled(allocator, &bufs, rand, cfg.vocab_size * cfg.hidden_dim, 0.2, 0.0);
        const token_embd = WeightMatrix{
            .out_dim = cfg.vocab_size,
            .in_dim = cfg.hidden_dim,
            .data = .{ .f32 = emb_w.ptr },
        };

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .layers = layers,
            .bufs = bufs,
            .final_norm = final_norm,
            .token_embd = token_embd,
            .lm_head = token_embd, // tied embeddings
        };
    }

    fn deinit(self: *SyntheticModel) void {
        for (self.bufs.items) |b| self.allocator.free(b);
        self.bufs.deinit(self.allocator);
        self.allocator.free(self.layers);
    }
};

test "CausalLm: prefill(4) == 4x decodeStep(1) within 1e-4" {
    const allocator = std.testing.allocator;
    const cfg = CausalLmConfig{
        .n_layers = 2,
        .hidden_dim = 32,
        .intermediate_dim = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .vocab_size = 64,
        .max_seq_len = 16,
    };

    var syn = try SyntheticModel.init(allocator, cfg);
    defer syn.deinit();

    var lm = try CausalLm.init(allocator, cfg, syn.layers, syn.final_norm, syn.token_embd, syn.lm_head, null);
    defer lm.deinit();

    const tokens = [_]u32{ 3, 17, 42, 7 };
    var embs: [4 * 32]f32 = undefined;
    for (tokens, 0..) |tok, i| {
        lm.embedToken(tok, embs[i * 32 ..][0..32]);
    }

    // 1. Prefill all 4 tokens at once
    const prefill_logits = try allocator.dupe(f32, try lm.prefill(&embs, 4));
    defer allocator.free(prefill_logits);
    try std.testing.expectEqual(@as(usize, 4), lm.kv.pos);

    // 2. Reset cache and run 4x decodeStep(1)
    lm.resetCache();
    try std.testing.expectEqual(@as(usize, 0), lm.kv.pos);

    var last_decode_logits: []const f32 = &.{};
    for (0..4) |i| {
        last_decode_logits = try lm.decodeStep(embs[i * 32 ..][0..32]);
    }
    try std.testing.expectEqual(@as(usize, 4), lm.kv.pos);

    var max_abs_diff: f32 = 0.0;
    for (prefill_logits, last_decode_logits) |a, b| {
        const d = @abs(a - b);
        if (d > max_abs_diff) max_abs_diff = d;
    }
    try std.testing.expect(max_abs_diff < 1e-4);
    try std.testing.expectEqual(argmax(prefill_logits), argmax(last_decode_logits));
}

test "CausalLm: ContextExceeded when pos + n_tokens > max_seq_len" {
    const allocator = std.testing.allocator;
    const cfg = CausalLmConfig{
        .n_layers = 2,
        .hidden_dim = 32,
        .intermediate_dim = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .vocab_size = 64,
        .max_seq_len = 16,
    };

    var syn = try SyntheticModel.init(allocator, cfg);
    defer syn.deinit();

    var lm = try CausalLm.init(allocator, cfg, syn.layers, syn.final_norm, syn.token_embd, syn.lm_head, null);
    defer lm.deinit();

    var embs: [17 * 32]f32 = @splat(0.1);
    try std.testing.expectError(error.ContextExceeded, lm.prefill(&embs, 17));

    _ = try lm.prefill(embs[0 .. 16 * 32], 16);
    try std.testing.expectEqual(@as(usize, 16), lm.kv.pos);
    try std.testing.expectError(error.ContextExceeded, lm.decodeStep(embs[0..32]));
}

test "CausalLm: 1 thread == 4 threads bitwise determinism" {
    const allocator = std.testing.allocator;
    const cfg = CausalLmConfig{
        .n_layers = 2,
        .hidden_dim = 32,
        .intermediate_dim = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .vocab_size = 64,
        .max_seq_len = 16,
    };

    var syn = try SyntheticModel.init(allocator, cfg);
    defer syn.deinit();

    var io_threaded: std.Io.Threaded = .init(allocator, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();

    var pool4: kernels.ThreadPool = undefined;
    try pool4.init(io, 4);
    defer pool4.deinit();

    var lm1 = try CausalLm.init(allocator, cfg, syn.layers, syn.final_norm, syn.token_embd, syn.lm_head, null);
    defer lm1.deinit();
    var lm4 = try CausalLm.init(allocator, cfg, syn.layers, syn.final_norm, syn.token_embd, syn.lm_head, &pool4);
    defer lm4.deinit();

    var embs: [5 * 32]f32 = undefined;
    for (0..5) |i| lm1.embedToken(@intCast(i * 7 + 1), embs[i * 32 ..][0..32]);

    const logits1_prefill = try allocator.dupe(f32, try lm1.prefill(embs[0 .. 4 * 32], 4));
    defer allocator.free(logits1_prefill);
    const logits4_prefill = try allocator.dupe(f32, try lm4.prefill(embs[0 .. 4 * 32], 4));
    defer allocator.free(logits4_prefill);
    try std.testing.expectEqualSlices(f32, logits1_prefill, logits4_prefill);

    const logits1_dec = try lm1.decodeStep(embs[4 * 32 ..][0..32]);
    const logits4_dec = try lm4.decodeStep(embs[4 * 32 ..][0..32]);
    try std.testing.expectEqualSlices(f32, logits1_dec, logits4_dec);
}

test "CausalLm: argmax deterministic lowest-index tie-breaking" {
    const tied = [_]f32{ -1.0, 2.5, 2.5, 1.0, 2.5 };
    try std.testing.expectEqual(@as(u32, 1), argmax(&tied));
}

test "CausalLm: Q8_0 1-pass GPU decodeStepArgmax parity vs CPU decodeStep" {
    const allocator = std.testing.allocator;
    const cfg = CausalLmConfig{
        .n_layers = 2,
        .hidden_dim = 64,
        .intermediate_dim = 128,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 32, // q_dim=128 != hidden_dim=64 (matches Qwen3-ASR ratio!)
        .vocab_size = 96,
        .max_seq_len = 16,
    };

    var prng = std.Random.DefaultPrng.init(0xC0DE_8080);
    const rand = prng.random();

    var f32_bufs: std.ArrayList([]f32) = .empty;
    defer {
        for (f32_bufs.items) |b| allocator.free(b);
        f32_bufs.deinit(allocator);
    }
    var q8_bufs: std.ArrayList([]gguf.BlockQ8_0) = .empty;
    defer {
        for (q8_bufs.items) |b| allocator.free(b);
        q8_bufs.deinit(allocator);
    }

    const mkF32 = struct {
        fn f(alloc: std.mem.Allocator, list: *std.ArrayList([]f32), r: std.Random, n: usize, scale: f32, bias: f32) ![]f32 {
            const s = try alloc.alloc(f32, n);
            errdefer alloc.free(s);
            for (s) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale + bias;
            try list.append(alloc, s);
            return s;
        }
    }.f;

    const mkQ8 = struct {
        fn f(alloc: std.mem.Allocator, list: *std.ArrayList([]gguf.BlockQ8_0), r: std.Random, out_d: usize, in_d: usize) !WeightMatrix {
            const n_blocks = in_d / 32;
            const blks = try alloc.alloc(gguf.BlockQ8_0, out_d * n_blocks);
            errdefer alloc.free(blks);
            for (blks) |*blk| {
                blk.d = @floatCast(0.01 + r.float(f32) * 0.02);
                for (&blk.qs) |*q| q.* = @intCast(@as(i32, @intCast(r.intRangeAtMost(u8, 0, 200))) - 100);
            }
            try list.append(alloc, blks);
            return .{ .out_dim = out_d, .in_dim = in_d, .data = .{ .q8_0 = blks.ptr } };
        }
    }.f;

    const layers = try allocator.alloc(LayerWeights, cfg.n_layers);
    defer allocator.free(layers);

    for (layers) |*layer| {
        layer.* = .{
            .input_norm = try mkF32(allocator, &f32_bufs, rand, cfg.hidden_dim, 0.1, 1.0),
            .q_proj = try mkQ8(allocator, &q8_bufs, rand, cfg.qDim(), cfg.hidden_dim),
            .k_proj = try mkQ8(allocator, &q8_bufs, rand, cfg.kvDim(), cfg.hidden_dim),
            .v_proj = try mkQ8(allocator, &q8_bufs, rand, cfg.kvDim(), cfg.hidden_dim),
            .o_proj = try mkQ8(allocator, &q8_bufs, rand, cfg.hidden_dim, cfg.qDim()),
            .q_norm = try mkF32(allocator, &f32_bufs, rand, cfg.head_dim, 0.1, 1.0),
            .k_norm = try mkF32(allocator, &f32_bufs, rand, cfg.head_dim, 0.1, 1.0),
            .post_attn_norm = try mkF32(allocator, &f32_bufs, rand, cfg.hidden_dim, 0.1, 1.0),
            .gate_proj = try mkQ8(allocator, &q8_bufs, rand, cfg.intermediate_dim, cfg.hidden_dim),
            .up_proj = try mkQ8(allocator, &q8_bufs, rand, cfg.intermediate_dim, cfg.hidden_dim),
            .down_proj = try mkQ8(allocator, &q8_bufs, rand, cfg.hidden_dim, cfg.intermediate_dim),
        };
    }

    const final_norm = try mkF32(allocator, &f32_bufs, rand, cfg.hidden_dim, 0.1, 1.0);
    const token_embd = try mkQ8(allocator, &q8_bufs, rand, cfg.vocab_size, cfg.hidden_dim);

    var lm_cpu = try CausalLm.init(allocator, cfg, layers, final_norm, token_embd, token_embd, null);
    defer lm_cpu.deinit();
    var lm_gpu = try CausalLm.init(allocator, cfg, layers, final_norm, token_embd, token_embd, null);
    defer lm_gpu.deinit();

    // Prefill 4 tokens on both
    const prompt = [_]u32{ 2, 19, 55, 7 };
    var embs: [4 * 64]f32 = undefined;
    for (prompt, 0..) |tok, i| lm_cpu.embedToken(tok, embs[i * 64 ..][0..64]);

    const cpu_p = try lm_cpu.prefill(&embs, 4);
    const gpu_p = try lm_gpu.prefill(&embs, 4);
    var tok_cpu = argmax(cpu_p);
    var tok_gpu = argmax(gpu_p);
    try std.testing.expectEqual(tok_cpu, tok_gpu);

    // Run 5 autoregressive decode steps comparing CPU decodeStep vs 1-pass GPU decodeStepArgmax
    var step_emb: [64]f32 = undefined;
    for (0..5) |_| {
        lm_cpu.embedToken(tok_cpu, &step_emb);
        tok_cpu = argmax(try lm_cpu.decodeStep(&step_emb));
        tok_gpu = try lm_gpu.decodeStepArgmax(&step_emb);
        try std.testing.expectEqual(tok_cpu, tok_gpu);
    }
    try std.testing.expectEqual(lm_cpu.kv.pos, lm_gpu.kv.pos);
}
