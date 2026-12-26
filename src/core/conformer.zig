const std = @import("std");
const gguf = @import("gguf.zig");
const kernels = @import("kernels.zig");
const metal_gguf = @import("metal_gguf.zig");

const BlockQ8_0 = gguf.BlockQ8_0;
const BlockQ5_0 = gguf.BlockQ5_0;
const PackedAct4 = kernels.PackedAct4;

// ============================================================================
// 1. WeightMatrix (F32, F16, Q8_0, Q5_0) with Dynamic Tile-Stealing ThreadPool
// ============================================================================

pub const WeightMatrix = struct {
    out_dim: usize,
    in_dim: usize,
    data: Data,

    pub const Data = union(enum) {
        f32: [*]align(1) const f32,
        f16: [*]align(1) const f16,
        q8_0: [*]align(1) const BlockQ8_0,
        q5_0: [*]align(1) const BlockQ5_0,
    };

    pub fn fromTensorView(tv: gguf.TensorView, out_dim: usize, in_dim: usize) !WeightMatrix {
        if (out_dim == 0 or in_dim == 0) return error.InvalidShape;
        const expected_ne = try std.math.mul(usize, out_dim, in_dim);
        const actual_ne = try tv.numElements();
        if (actual_ne != expected_ne) return error.InvalidShape;

        const nbytes = try tv.byteSize();
        if (tv.data.len < nbytes) return error.TruncatedTensorData;

        const data: Data = switch (tv.dtype) {
            .f32 => .{ .f32 = tv.asF32Ptr() },
            .f16 => .{ .f16 = @ptrCast(tv.data.ptr) },
            .q8_0 => blk: {
                if (in_dim % 32 != 0) return error.InvalidShape;
                break :blk .{ .q8_0 = tv.asQ8_0Ptr() };
            },
            .q5_0 => blk: {
                if (in_dim % 32 != 0) return error.InvalidShape;
                break :blk .{ .q5_0 = tv.asQ5_0Ptr() };
            },
            else => return error.UnsupportedDtype,
        };

        return .{
            .out_dim = out_dim,
            .in_dim = in_dim,
            .data = data,
        };
    }

    pub inline fn needsPacked(self: WeightMatrix) bool {
        return self.data == .q8_0 or self.data == .q5_0;
    }

    pub inline fn toMetalDesc(self: WeightMatrix) ?metal_gguf.WeightDesc {
        return switch (self.data) {
            .q8_0 => |p| .{ .kind = .q8_0, .ptr = @ptrCast(p), .out_dim = self.out_dim, .in_dim = self.in_dim },
            .q5_0 => |p| .{ .kind = .q5_0, .ptr = @ptrCast(p), .out_dim = self.out_dim, .in_dim = self.in_dim },
            .f16 => |p| .{ .kind = .f16, .ptr = @ptrCast(p), .out_dim = self.out_dim, .in_dim = self.in_dim },
            .f32 => null,
        };
    }

    pub inline fn willUseGpu(self: WeightMatrix, n_tokens: usize) bool {
        if (self.data == .f32) return false;
        if (n_tokens < 8 or n_tokens *| self.out_dim *| self.in_dim < 2_000_000) return false;
        return metal_gguf.global() != null;
    }

    pub inline fn needsPackedFor(self: WeightMatrix, n_tokens: usize) bool {
        return self.needsPacked() and !self.willUseGpu(n_tokens);
    }

    /// Compute `y_out[t, r] = dot(W[r, :], x_mat[t, :]) + (bias ? bias[r] : 0)`
    /// for `t in 0..n_tokens`, `r in 0..out_dim`.
    /// Uses dynamic tile stealing on `ThreadPool` when `pool != null` (disjoint row tiles
    /// guarantee bit-exact determinism across any thread count).
    pub fn matMul(
        self: WeightMatrix,
        pool: ?*kernels.ThreadPool,
        y_out: []f32,
        x_mat: []const f32,
        x_packed: ?[]const PackedAct4,
        n_tokens: usize,
        bias: ?[]const f32,
    ) void {
        if (n_tokens == 0 or self.out_dim == 0) return;
        std.debug.assert(y_out.len >= n_tokens * self.out_dim);
        std.debug.assert(x_mat.len >= n_tokens * self.in_dim);
        if (bias) |b| std.debug.assert(b.len == self.out_dim);

        // Auto-dispatch large multi-token GEMMs to Apple Silicon Metal simdgroup_matrix GPU
        // (disable at runtime with Z_INFER_CPU=1).
        if (n_tokens >= 8 and n_tokens *| self.out_dim *| self.in_dim >= 2_000_000) {
            if (metal_gguf.global()) |gpu| {
                const ok = switch (self.data) {
                    .q8_0 => |w_ptr| gpu.matMulQ8_0(y_out, w_ptr, x_mat, self.out_dim, self.in_dim, n_tokens, bias),
                    .q5_0 => |w_ptr| gpu.matMulQ5_0(y_out, w_ptr, x_mat, self.out_dim, self.in_dim, n_tokens, bias),
                    .f16 => |w_ptr| gpu.matMulF16(y_out, w_ptr, x_mat, self.out_dim, self.in_dim, n_tokens, bias),
                    .f32 => false,
                };
                if (ok) return;
            }
        }

        self.matMulCpu(pool, y_out, x_mat, x_packed, n_tokens, bias);
    }

    /// CPU-only batched `matMul` (bypasses per-op Metal GPU dispatch).
    /// Ideal for small-batch autoregressive decode (`n_tokens = 1..8`) where per-op GPU
    /// CommandBuffer overhead dominates and bit-exact parity with `n_tokens = 1` is required.
    pub fn matMulCpu(
        self: WeightMatrix,
        pool: ?*kernels.ThreadPool,
        y_out: []f32,
        x_mat: []const f32,
        x_packed: ?[]const PackedAct4,
        n_tokens: usize,
        bias: ?[]const f32,
    ) void {
        if (n_tokens == 0 or self.out_dim == 0) return;
        std.debug.assert(y_out.len >= n_tokens * self.out_dim);
        std.debug.assert(x_mat.len >= n_tokens * self.in_dim);
        if (bias) |b| std.debug.assert(b.len == self.out_dim);

        const tile_rows: usize = 16;
        if (pool) |p| {
            if (p.n_workers > 0 and self.out_dim > tile_rows) {
                var ctx = MatMulCtx{
                    .w = self,
                    .y_out = y_out,
                    .x_mat = x_mat,
                    .x_packed = x_packed,
                    .n_tokens = n_tokens,
                    .bias = bias,
                    .tile_rows = tile_rows,
                    .next_row = .init(0),
                };
                p.dispatch(matMulWorker, @ptrCast(&ctx));
                return;
            }
        }
        self.matMulRange(y_out, x_mat, x_packed, n_tokens, bias, 0, self.out_dim);
    }

    const MatMulCtx = struct {
        w: WeightMatrix,
        y_out: []f32,
        x_mat: []const f32,
        x_packed: ?[]const PackedAct4,
        n_tokens: usize,
        bias: ?[]const f32,
        tile_rows: usize,
        next_row: std.atomic.Value(usize),
    };

    fn matMulWorker(raw_ctx: *const anyopaque, _: usize, _: usize) void {
        const ctx: *MatMulCtx = @ptrCast(@alignCast(@constCast(raw_ctx)));
        const out_dim = ctx.w.out_dim;
        while (true) {
            const r0 = ctx.next_row.fetchAdd(ctx.tile_rows, .monotonic);
            if (r0 >= out_dim) break;
            const r1 = @min(r0 + ctx.tile_rows, out_dim);
            ctx.w.matMulRange(ctx.y_out, ctx.x_mat, ctx.x_packed, ctx.n_tokens, ctx.bias, r0, r1);
        }
    }

    fn matMulRange(
        self: WeightMatrix,
        y_out: []f32,
        x_mat: []const f32,
        x_packed: ?[]const PackedAct4,
        n_tokens: usize,
        bias: ?[]const f32,
        row_start: usize,
        row_end: usize,
    ) void {
        switch (self.data) {
            .f32 => |w_ptr| matMulF32Range(y_out, self.out_dim, w_ptr, x_mat, n_tokens, self.in_dim, row_start, row_end),
            .f16 => |w_ptr| kernels.matMulF16F32Range(y_out, self.out_dim, w_ptr, x_mat, n_tokens, self.in_dim, row_start, row_end),
            .q8_0 => |w_ptr| {
                const n_blocks = self.in_dim / 32;
                if (x_packed) |xp| {
                    kernels.matMulPacked4Range(w_ptr, xp.ptr, y_out.ptr, n_tokens, n_blocks, self.out_dim, row_start, row_end);
                } else {
                    kernels.matMulQ8_0F32Range(w_ptr, x_mat.ptr, y_out.ptr, n_tokens, n_blocks, self.out_dim, row_start, row_end);
                }
            },
            .q5_0 => |w_ptr| {
                if (x_packed) |xp| {
                    kernels.matMulQ5_0Packed4Range(y_out, self.out_dim, w_ptr, xp, n_tokens, self.in_dim, row_start, row_end);
                } else {
                    kernels.matMulQ5_0F32Range(y_out, self.out_dim, w_ptr, x_mat, n_tokens, self.in_dim, row_start, row_end);
                }
            },
        }
        if (bias) |b| {
            const b_slice = b[row_start..row_end];
            for (0..n_tokens) |t| {
                const y_slice = y_out[t * self.out_dim + row_start .. t * self.out_dim + row_end];
                kernels.addBiasInPlace(y_slice, b_slice);
            }
        }
    }
};

fn dotF32Unaligned(w: [*]align(1) const f32, x: []const f32) f32 {
    const V8 = @Vector(8, f32);
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 15 < x.len) : (i += 16) {
        const w0: V8 = @as(*align(1) const V8, @ptrCast(w + i)).*;
        const w1: V8 = @as(*align(1) const V8, @ptrCast(w + i + 8)).*;
        const x0: V8 = x[i..][0..8].*;
        const x1: V8 = x[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8, w0, x0, acc0);
        acc1 = @mulAdd(V8, w1, x1, acc1);
    }
    while (i + 7 < x.len) : (i += 8) {
        const w0: V8 = @as(*align(1) const V8, @ptrCast(w + i)).*;
        const x0: V8 = x[i..][0..8].*;
        acc0 = @mulAdd(V8, w0, x0, acc0);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < x.len) : (i += 1) {
        sum = @mulAdd(f32, w[i], x[i], sum);
    }
    return sum;
}

fn matMulF32Range(
    y_out: []f32,
    y_stride: usize,
    w_mat: [*]align(1) const f32,
    x_mat: []const f32,
    n_tokens: usize,
    in_dim: usize,
    row_start: usize,
    row_end: usize,
) void {
    var r = row_start;
    while (r < row_end) : (r += 1) {
        const w_row = w_mat + r * in_dim;
        for (0..n_tokens) |t| {
            y_out[t * y_stride + r] = dotF32Unaligned(w_row, x_mat[t * in_dim ..][0..in_dim]);
        }
    }
}

// ============================================================================
// 2. ConformerConfig, ConformerBlockWeights, RopeTable, ConformerScratch
// ============================================================================

pub const ConformerConfig = struct {
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    conv_kernel: usize,
    rope_base: f32 = 10000.0,
    ln_eps: f32 = 1e-5,

    pub inline fn headDim(self: ConformerConfig) usize {
        return self.d_model / self.n_heads;
    }
};

pub const ConformerBlockWeights = struct {
    // FF1
    norm_ff1_w: []const f32,
    norm_ff1_b: []const f32,
    ff1_lin1_w: WeightMatrix,
    ff1_lin1_b: ?[]const f32 = null,
    ff1_lin2_w: WeightMatrix,
    ff1_lin2_b: ?[]const f32 = null,

    // MHSA
    norm_attn_w: []const f32,
    norm_attn_b: []const f32,
    attn_q_w: WeightMatrix,
    attn_q_b: ?[]const f32 = null,
    attn_k_w: WeightMatrix,
    attn_k_b: ?[]const f32 = null,
    attn_v_w: WeightMatrix,
    attn_v_b: ?[]const f32 = null,
    attn_out_w: WeightMatrix,
    attn_out_b: ?[]const f32 = null,

    // Conv module
    norm_conv_w: []const f32,
    norm_conv_b: []const f32,
    conv_pw1_w: WeightMatrix,
    conv_pw1_b: ?[]const f32 = null,
    conv_dw_w: []const f32, // [d_model * conv_kernel]
    conv_dw_b: ?[]const f32 = null,
    conv_ln_w: []const f32,
    conv_ln_b: []const f32,
    conv_pw2_w: WeightMatrix,
    conv_pw2_b: ?[]const f32 = null,

    // FF2
    norm_ff2_w: []const f32,
    norm_ff2_b: []const f32,
    ff2_lin1_w: WeightMatrix,
    ff2_lin1_b: ?[]const f32 = null,
    ff2_lin2_w: WeightMatrix,
    ff2_lin2_b: ?[]const f32 = null,

    // Final LayerNorm
    norm_out_w: []const f32,
    norm_out_b: []const f32,
};

/// Precomputed NEOX RoPE cos/sin tables (0 runtime @sin/@cos in forward pass).
pub const RopeTable = struct {
    max_t: usize,
    half_dim: usize,
    cos_buf: []f32,
    sin_buf: []f32,

    pub fn init(allocator: std.mem.Allocator, max_t: usize, head_dim: usize, base: f32) !RopeTable {
        std.debug.assert(head_dim % 2 == 0);
        const half = head_dim / 2;
        const total = try std.math.mul(usize, max_t, half);
        const cos_buf = try allocator.alloc(f32, total);
        errdefer allocator.free(cos_buf);
        const sin_buf = try allocator.alloc(f32, total);
        errdefer allocator.free(sin_buf);

        const inv_dim: f64 = 1.0 / @as(f64, @floatFromInt(head_dim));
        const base_f64: f64 = @floatCast(base);

        // Precompute inverse frequencies once per dim, then fill [t, i]
        for (0..half) |i| {
            const exponent = -@as(f64, @floatFromInt(2 * i)) * inv_dim;
            const inv_freq = std.math.pow(f64, base_f64, exponent);
            for (0..max_t) |t| {
                const angle = @as(f64, @floatFromInt(t)) * inv_freq;
                cos_buf[t * half + i] = @floatCast(@cos(angle));
                sin_buf[t * half + i] = @floatCast(@sin(angle));
            }
        }

        return .{
            .max_t = max_t,
            .half_dim = half,
            .cos_buf = cos_buf,
            .sin_buf = sin_buf,
        };
    }

    pub fn deinit(self: *RopeTable, allocator: std.mem.Allocator) void {
        allocator.free(self.cos_buf);
        allocator.free(self.sin_buf);
        self.cos_buf = &.{};
        self.sin_buf = &.{};
    }

    pub inline fn cosRow(self: *const RopeTable, pos: usize) []const f32 {
        return self.cos_buf[pos * self.half_dim ..][0..self.half_dim];
    }

    pub inline fn sinRow(self: *const RopeTable, pos: usize) []const f32 {
        return self.sin_buf[pos * self.half_dim ..][0..self.half_dim];
    }
};

/// Reusable scratchpad across all Conformer layers (0 per-layer allocations).
pub const ConformerScratch = struct {
    max_t: usize,
    d_model: usize,
    d_ff: usize,
    norm_buf: []f32,
    ff_buf: []f32,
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

    pub fn init(allocator: std.mem.Allocator, max_t: usize, cfg: ConformerConfig) !ConformerScratch {
        const td = try std.math.mul(usize, max_t, cfg.d_model);
        const tff = try std.math.mul(usize, max_t, cfg.d_ff);
        const t2d = try std.math.mul(usize, td, 2);
        const max_in_dim = @max(cfg.d_model, cfg.d_ff);
        const n_chunks = (max_t + 3) / 4;
        const n_packed = n_chunks * (max_in_dim / 32);

        const norm_buf = try allocator.alloc(f32, td);
        errdefer allocator.free(norm_buf);
        const ff_buf = try allocator.alloc(f32, tff);
        errdefer allocator.free(ff_buf);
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
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .norm_buf = norm_buf,
            .ff_buf = ff_buf,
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

    pub fn deinit(self: *ConformerScratch, allocator: std.mem.Allocator) void {
        allocator.free(self.norm_buf);
        allocator.free(self.ff_buf);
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
};

// ============================================================================
// 3. Conformer Block Forward Pass (Macaron FF1 -> RoPE MHSA -> Conv -> FF2 -> LN)
// ============================================================================

fn maybePack(
    scratch: *ConformerScratch,
    x_mat: []const f32,
    n_tokens: usize,
    in_dim: usize,
    needed: bool,
) ?[]const PackedAct4 {
    if (!needed or in_dim % 32 != 0 or scratch.packed_act.len == 0) return null;
    const n_blocks = in_dim / 32;
    const n_chunks = (n_tokens + 3) / 4;
    const count = n_chunks * n_blocks;
    if (count > scratch.packed_act.len) return null;
    kernels.quantizeMatrixPacked4(x_mat.ptr, scratch.packed_act.ptr, n_tokens, in_dim);
    return scratch.packed_act[0..count];
}

fn layerNormRows(
    dst: []f32,
    src: []const f32,
    t_len: usize,
    d_model: usize,
    gamma: []const f32,
    beta: []const f32,
    eps: f32,
) void {
    for (0..t_len) |t| {
        const off = t * d_model;
        kernels.layerNorm(dst[off .. off + d_model], src[off .. off + d_model], gamma, beta, eps);
    }
}

fn addScaledResidual(dst: []f32, src: []const f32, scale: f32) void {
    kernels.axpyF32(dst, src, scale);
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
    kernel_w: []const f32, // [d_model, conv_kernel]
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
                const V8 = @Vector(8, f32);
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
        const V8 = @Vector(8, f32);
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

const AttnCtx = struct {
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

fn attnHeadWorker(raw_ctx: *const anyopaque, _: usize, _: usize) void {
    const ctx: *AttnCtx = @ptrCast(@alignCast(@constCast(raw_ctx)));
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

pub fn forwardConformerBlock(
    x: []f32,
    t_len: usize,
    cfg: ConformerConfig,
    w: *const ConformerBlockWeights,
    rope: *const RopeTable,
    scratch: *ConformerScratch,
    pool: ?*kernels.ThreadPool,
) void {
    if (t_len == 0) return;
    const d_model = cfg.d_model;
    const d_ff = cfg.d_ff;
    const n_heads = cfg.n_heads;
    const head_dim = cfg.headDim();
    const td = t_len * d_model;
    const tff = t_len * d_ff;

    std.debug.assert(t_len <= scratch.max_t);
    std.debug.assert(t_len <= rope.max_t);
    std.debug.assert(x.len >= td);

    // ------------------------------------------------------------------------
    // Step 1: Macaron FF1: x += 0.5 * ff1(ln(x))
    // ------------------------------------------------------------------------
    layerNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, w.norm_ff1_w, w.norm_ff1_b, cfg.ln_eps);
    {
        const packed1 = maybePack(scratch, scratch.norm_buf[0..td], t_len, d_model, w.ff1_lin1_w.needsPacked());
        w.ff1_lin1_w.matMul(pool, scratch.ff_buf[0..tff], scratch.norm_buf[0..td], packed1, t_len, w.ff1_lin1_b);
        kernels.siluInPlace(scratch.ff_buf[0..tff]);
        const packed2 = maybePack(scratch, scratch.ff_buf[0..tff], t_len, d_ff, w.ff1_lin2_w.needsPacked());
        w.ff1_lin2_w.matMul(pool, scratch.proj_out[0..td], scratch.ff_buf[0..tff], packed2, t_len, w.ff1_lin2_b);
        addScaledResidual(x[0..td], scratch.proj_out[0..td], 0.5);
    }

    // ------------------------------------------------------------------------
    // Step 2: MHSA with NEOX RoPE + head-major online softmax Attention
    // ------------------------------------------------------------------------
    layerNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, w.norm_attn_w, w.norm_attn_b, cfg.ln_eps);
    {
        const need_qkv_pack = w.attn_q_w.needsPacked() or w.attn_k_w.needsPacked() or w.attn_v_w.needsPacked();
        const packed_qkv = maybePack(scratch, scratch.norm_buf[0..td], t_len, d_model, need_qkv_pack);
        w.attn_q_w.matMul(pool, scratch.q_buf[0..td], scratch.norm_buf[0..td], packed_qkv, t_len, w.attn_q_b);
        w.attn_k_w.matMul(pool, scratch.k_buf[0..td], scratch.norm_buf[0..td], packed_qkv, t_len, w.attn_k_b);
        w.attn_v_w.matMul(pool, scratch.v_buf[0..td], scratch.norm_buf[0..td], packed_qkv, t_len, w.attn_v_b);

        // Transpose [T, H, Dh] -> head-major [H, T, Dh] and apply NEOX RoPE to Q and K
        const head_stride = t_len * head_dim;
        for (0..t_len) |t| {
            const cos_r = rope.cosRow(t);
            const sin_r = rope.sinRow(t);
            for (0..n_heads) |h| {
                const src_off = t * d_model + h * head_dim;
                const dst_off = h * head_stride + t * head_dim;
                const q_dst = scratch.q_hm[dst_off .. dst_off + head_dim];
                const k_dst = scratch.k_hm[dst_off .. dst_off + head_dim];
                const v_dst = scratch.v_hm[dst_off .. dst_off + head_dim];
                @memcpy(q_dst, scratch.q_buf[src_off .. src_off + head_dim]);
                @memcpy(k_dst, scratch.k_buf[src_off .. src_off + head_dim]);
                @memcpy(v_dst, scratch.v_buf[src_off .. src_off + head_dim]);
                kernels.ropeNeoxInPlace(q_dst, cos_r, sin_r);
                kernels.ropeNeoxInPlace(k_dst, cos_r, sin_r);
            }
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        if (pool) |p| {
            if (p.n_workers > 0 and n_heads > 1) {
                var actx = AttnCtx{
                    .q_hm = scratch.q_hm[0..td],
                    .k_hm = scratch.k_hm[0..td],
                    .v_hm = scratch.v_hm[0..td],
                    .out_hm = scratch.attn_out_hm[0..td],
                    .t_len = t_len,
                    .n_heads = n_heads,
                    .head_dim = head_dim,
                    .scale = scale,
                    .next_head = .init(0),
                };
                p.dispatch(attnHeadWorker, @ptrCast(&actx));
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
                        scale,
                    );
                }
            }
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
                    scale,
                );
            }
        }

        // Transpose head-major [H, T, Dh] back to token-major [T, D] in scratch.norm_buf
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

        const packed_out = maybePack(scratch, scratch.norm_buf[0..td], t_len, d_model, w.attn_out_w.needsPacked());
        w.attn_out_w.matMul(pool, scratch.proj_out[0..td], scratch.norm_buf[0..td], packed_out, t_len, w.attn_out_b);
        addScaledResidual(x[0..td], scratch.proj_out[0..td], 1.0);
    }

    // ------------------------------------------------------------------------
    // Step 3: Conv Module (LN -> PW1 -> GLU -> DWConv1d -> ConvLN -> SiLU -> PW2 + res)
    // ------------------------------------------------------------------------
    layerNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, w.norm_conv_w, w.norm_conv_b, cfg.ln_eps);
    {
        const t2d = t_len * 2 * d_model;
        const packed_pw1 = maybePack(scratch, scratch.norm_buf[0..td], t_len, d_model, w.conv_pw1_w.needsPacked());
        w.conv_pw1_w.matMul(pool, scratch.conv_pw1_buf[0..t2d], scratch.norm_buf[0..td], packed_pw1, t_len, w.conv_pw1_b);
        gluFastExp(scratch.conv_glu_buf[0..td], scratch.conv_pw1_buf[0..t2d], t_len, d_model);
        depthwiseConv1d(scratch.conv_dw_buf[0..td], scratch.conv_glu_buf[0..td], t_len, d_model, w.conv_dw_w, w.conv_dw_b, cfg.conv_kernel);
        layerNormRows(scratch.norm_buf[0..td], scratch.conv_dw_buf[0..td], t_len, d_model, w.conv_ln_w, w.conv_ln_b, cfg.ln_eps);
        kernels.siluInPlace(scratch.norm_buf[0..td]);
        const packed_pw2 = maybePack(scratch, scratch.norm_buf[0..td], t_len, d_model, w.conv_pw2_w.needsPacked());
        w.conv_pw2_w.matMul(pool, scratch.proj_out[0..td], scratch.norm_buf[0..td], packed_pw2, t_len, w.conv_pw2_b);
        addScaledResidual(x[0..td], scratch.proj_out[0..td], 1.0);
    }

    // ------------------------------------------------------------------------
    // Step 4: Macaron FF2: x += 0.5 * ff2(ln(x)) -> norm_out
    // ------------------------------------------------------------------------
    layerNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, w.norm_ff2_w, w.norm_ff2_b, cfg.ln_eps);
    {
        const packed1 = maybePack(scratch, scratch.norm_buf[0..td], t_len, d_model, w.ff2_lin1_w.needsPacked());
        w.ff2_lin1_w.matMul(pool, scratch.ff_buf[0..tff], scratch.norm_buf[0..td], packed1, t_len, w.ff2_lin1_b);
        kernels.siluInPlace(scratch.ff_buf[0..tff]);
        const packed2 = maybePack(scratch, scratch.ff_buf[0..tff], t_len, d_ff, w.ff2_lin2_w.needsPacked());
        w.ff2_lin2_w.matMul(pool, scratch.proj_out[0..td], scratch.ff_buf[0..tff], packed2, t_len, w.ff2_lin2_b);
        addScaledResidual(x[0..td], scratch.proj_out[0..td], 0.5);
    }

    layerNormRows(scratch.norm_buf[0..td], x[0..td], t_len, d_model, w.norm_out_w, w.norm_out_b, cfg.ln_eps);
    @memcpy(x[0..td], scratch.norm_buf[0..td]);
}

// ============================================================================
// 4. Shared DecodeResult, RNN-T Greedy Decoder, and CTC Greedy Decoder
// ============================================================================

pub const DecodeResult = struct {
    tokens: []u32,
    frames: []u32,

    pub fn deinit(self: *DecodeResult, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.frames);
        self.tokens = &.{};
        self.frames = &.{};
    }
};

pub const LstmLayerWeights = struct {
    w_ih: WeightMatrix, // [4*H, H]
    w_hh: WeightMatrix, // [4*H, H]
    b: []const f32, // [4*H] (combined b_ih + b_hh)
};

pub const RnntWeights = struct {
    pred_embed: []const f32, // [pred_vocab * pred_hidden]
    pred_vocab: usize,
    pred_hidden: usize,
    lstm_layers: []const LstmLayerWeights,
    joint_enc_w: WeightMatrix, // [joint_hidden, d_model]
    joint_enc_b: ?[]const f32 = null,
    joint_pred_w: WeightMatrix, // [joint_hidden, pred_hidden]
    joint_pred_b: ?[]const f32 = null,
    joint_out_w: WeightMatrix, // [joint_n_classes, joint_hidden]
    joint_out_b: ?[]const f32 = null,
    blank_id: u32,
    max_symbols_per_step: u32 = 10,
};

inline fn fastSigmoidScalar(x: f32) f32 {
    return 1.0 / (1.0 + kernels.fastExp4(.{ -x, 0.0, 0.0, 0.0 })[0]);
}

fn lstmStepMultiLayer(
    layers: []const LstmLayerWeights,
    input: []const f32,
    h_states: []f32, // [n_layers * H]
    c_states: []f32, // [n_layers * H]
    gates_ih: []f32, // [4 * H]
    gates_hh: []f32, // [4 * H]
    hidden_dim: usize,
) void {
    var cur_in = input;
    for (layers, 0..) |layer, li| {
        const h = h_states[li * hidden_dim ..][0..hidden_dim];
        const c = c_states[li * hidden_dim ..][0..hidden_dim];

        layer.w_ih.matMul(null, gates_ih, cur_in, null, 1, layer.b);
        layer.w_hh.matMul(null, gates_hh, h, null, 1, null);

        // PyTorch gate order: i, f, g, o
        for (0..hidden_dim) |j| {
            const gi = fastSigmoidScalar(gates_ih[j] + gates_hh[j]);
            const gf = fastSigmoidScalar(gates_ih[hidden_dim + j] + gates_hh[hidden_dim + j]);
            const gg = std.math.tanh(gates_ih[2 * hidden_dim + j] + gates_hh[2 * hidden_dim + j]);
            const go = fastSigmoidScalar(gates_ih[3 * hidden_dim + j] + gates_hh[3 * hidden_dim + j]);
            const c_new = gf * c[j] + gi * gg;
            c[j] = c_new;
            h[j] = go * std.math.tanh(c_new);
        }
        cur_in = h;
    }
}

fn argmaxF32(xs: []const f32) u32 {
    std.debug.assert(xs.len > 0);
    var best_i: usize = 0;
    var best_v: f32 = xs[0];
    for (xs[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

pub fn decodeRnntGreedy(
    allocator: std.mem.Allocator,
    enc_out: []const f32,
    t_len: usize,
    d_model: usize,
    w: *const RnntWeights,
) !DecodeResult {
    if (t_len == 0) {
        return .{
            .tokens = try allocator.alloc(u32, 0),
            .frames = try allocator.alloc(u32, 0),
        };
    }
    const pred_h = w.pred_hidden;
    const joint_h = w.joint_enc_w.out_dim;
    const n_classes = w.joint_out_w.out_dim;
    const n_layers = w.lstm_layers.len;

    std.debug.assert(enc_out.len >= t_len * d_model);
    std.debug.assert(w.blank_id < w.pred_vocab);

    // Pre-project all encoder frames: [t_len, joint_h]
    const enc_proj = try allocator.alloc(f32, t_len * joint_h);
    defer allocator.free(enc_proj);
    w.joint_enc_w.matMul(null, enc_proj, enc_out[0 .. t_len * d_model], null, t_len, w.joint_enc_b);

    const h_states = try allocator.alloc(f32, @max(1, n_layers) * pred_h);
    defer allocator.free(h_states);
    @memset(h_states, 0.0);

    const c_states = try allocator.alloc(f32, @max(1, n_layers) * pred_h);
    defer allocator.free(c_states);
    @memset(c_states, 0.0);

    const gates_ih = try allocator.alloc(f32, 4 * pred_h);
    defer allocator.free(gates_ih);
    const gates_hh = try allocator.alloc(f32, 4 * pred_h);
    defer allocator.free(gates_hh);

    const pred_proj = try allocator.alloc(f32, joint_h);
    defer allocator.free(pred_proj);
    const joint_act = try allocator.alloc(f32, joint_h);
    defer allocator.free(joint_act);
    const logits = try allocator.alloc(f32, n_classes);
    defer allocator.free(logits);

    // Warm-start predictor with pred_embed[blank_id] and zero LSTM state
    const blank_embed = w.pred_embed[@as(usize, w.blank_id) * pred_h ..][0..pred_h];
    if (n_layers > 0) {
        lstmStepMultiLayer(w.lstm_layers, blank_embed, h_states, c_states, gates_ih, gates_hh, pred_h);
        const top_h = h_states[(n_layers - 1) * pred_h ..][0..pred_h];
        w.joint_pred_w.matMul(null, pred_proj, top_h, null, 1, w.joint_pred_b);
    } else {
        w.joint_pred_w.matMul(null, pred_proj, blank_embed, null, 1, w.joint_pred_b);
    }

    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(allocator);
    var frames: std.ArrayList(u32) = .empty;
    errdefer frames.deinit(allocator);

    for (0..t_len) |t| {
        const ep = enc_proj[t * joint_h ..][0..joint_h];
        var emitted: u32 = 0;
        while (emitted < w.max_symbols_per_step) {
            // ReLU(enc_proj[t] + pred_proj)
            const V8 = @Vector(8, f32);
            const zero_v: V8 = @splat(0.0);
            var j: usize = 0;
            while (j + 7 < joint_h) : (j += 8) {
                const ev: V8 = ep[j..][0..8].*;
                const pv: V8 = pred_proj[j..][0..8].*;
                joint_act[j..][0..8].* = @max(zero_v, ev + pv);
            }
            while (j < joint_h) : (j += 1) {
                joint_act[j] = @max(@as(f32, 0.0), ep[j] + pred_proj[j]);
            }

            w.joint_out_w.matMul(null, logits, joint_act, null, 1, w.joint_out_b);
            const best_id = argmaxF32(logits);
            if (best_id == w.blank_id) break;

            try tokens.append(allocator, best_id);
            try frames.append(allocator, @intCast(t));
            emitted += 1;

            if (best_id < w.pred_vocab) {
                const tok_embed = w.pred_embed[@as(usize, best_id) * pred_h ..][0..pred_h];
                if (n_layers > 0) {
                    lstmStepMultiLayer(w.lstm_layers, tok_embed, h_states, c_states, gates_ih, gates_hh, pred_h);
                    const top_h = h_states[(n_layers - 1) * pred_h ..][0..pred_h];
                    w.joint_pred_w.matMul(null, pred_proj, top_h, null, 1, w.joint_pred_b);
                } else {
                    w.joint_pred_w.matMul(null, pred_proj, tok_embed, null, 1, w.joint_pred_b);
                }
            }
        }
    }

    return .{
        .tokens = try tokens.toOwnedSlice(allocator),
        .frames = try frames.toOwnedSlice(allocator),
    };
}

pub const CtcWeights = struct {
    w: WeightMatrix, // [vocab_size, d_model]
    b: ?[]const f32 = null,
    blank_id: u32,
};

pub fn decodeCtcGreedy(
    allocator: std.mem.Allocator,
    enc_out: []const f32,
    t_len: usize,
    d_model: usize,
    w: *const CtcWeights,
) !DecodeResult {
    if (t_len == 0) {
        return .{
            .tokens = try allocator.alloc(u32, 0),
            .frames = try allocator.alloc(u32, 0),
        };
    }
    const vocab = w.w.out_dim;
    std.debug.assert(enc_out.len >= t_len * d_model);

    const logits = try allocator.alloc(f32, vocab);
    defer allocator.free(logits);

    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(allocator);
    var frames: std.ArrayList(u32) = .empty;
    errdefer frames.deinit(allocator);

    var prev_id: ?u32 = null;
    for (0..t_len) |t| {
        const frame = enc_out[t * d_model ..][0..d_model];
        w.w.matMul(null, logits, frame, null, 1, w.b);
        const best_id = argmaxF32(logits);
        if (prev_id == null or best_id != prev_id.?) {
            if (best_id != w.blank_id) {
                try tokens.append(allocator, best_id);
                try frames.append(allocator, @intCast(t));
            }
            prev_id = best_id;
        }
    }

    return .{
        .tokens = try tokens.toOwnedSlice(allocator),
        .frames = try frames.toOwnedSlice(allocator),
    };
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

fn makeF32Weight(buf: []const f32, out_dim: usize, in_dim: usize) WeightMatrix {
    return .{
        .out_dim = out_dim,
        .in_dim = in_dim,
        .data = .{ .f32 = buf.ptr },
    };
}

test "WeightMatrix.fromTensorView fail-closed on unsupported dtype and invalid shape" {
    var dummy: [64]u8 = @splat(0);
    const bad_dtype = gguf.TensorView{
        .name = "bad",
        .n_dims = 2,
        .dims = .{ 4, 4, 1, 1 },
        .dtype = .q4_0,
        .data = &dummy,
    };
    try std.testing.expectError(error.UnsupportedDtype, WeightMatrix.fromTensorView(bad_dtype, 4, 4));

    const bad_shape = gguf.TensorView{
        .name = "bad_shape",
        .n_dims = 2,
        .dims = .{ 4, 4, 1, 1 },
        .dtype = .f32,
        .data = &dummy,
    };
    try std.testing.expectError(error.InvalidShape, WeightMatrix.fromTensorView(bad_shape, 4, 5));
}

test "forwardConformerBlock produces finite non-zero delta with 0 leaks" {
    const allocator = std.testing.allocator;
    const cfg = ConformerConfig{
        .d_model = 16,
        .n_heads = 2,
        .d_ff = 32,
        .conv_kernel = 3,
    };
    const t_len: usize = 6;
    const d = cfg.d_model;
    const f = cfg.d_ff;

    var rope = try RopeTable.init(allocator, t_len, cfg.headDim(), cfg.rope_base);
    defer rope.deinit(allocator);
    var scratch = try ConformerScratch.init(allocator, t_len, cfg);
    defer scratch.deinit(allocator);

    const ones_d = try allocator.alloc(f32, d);
    defer allocator.free(ones_d);
    @memset(ones_d, 1.0);
    const zeros_d = try allocator.alloc(f32, d);
    defer allocator.free(zeros_d);
    @memset(zeros_d, 0.0);

    const w_fd = try allocator.alloc(f32, f * d);
    defer allocator.free(w_fd);
    for (w_fd, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.1;

    const w_df = try allocator.alloc(f32, d * f);
    defer allocator.free(w_df);
    for (w_df, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.17) * 0.1;

    const w_dd = try allocator.alloc(f32, d * d);
    defer allocator.free(w_dd);
    for (w_dd, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.23) * 0.1;

    const w_2dd = try allocator.alloc(f32, 2 * d * d);
    defer allocator.free(w_2dd);
    for (w_2dd, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.11) * 0.1;

    const w_dw = try allocator.alloc(f32, d * cfg.conv_kernel);
    defer allocator.free(w_dw);
    for (w_dw, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.31) * 0.2;

    const weights = ConformerBlockWeights{
        .norm_ff1_w = ones_d,
        .norm_ff1_b = zeros_d,
        .ff1_lin1_w = makeF32Weight(w_fd, f, d),
        .ff1_lin2_w = makeF32Weight(w_df, d, f),
        .norm_attn_w = ones_d,
        .norm_attn_b = zeros_d,
        .attn_q_w = makeF32Weight(w_dd, d, d),
        .attn_k_w = makeF32Weight(w_dd, d, d),
        .attn_v_w = makeF32Weight(w_dd, d, d),
        .attn_out_w = makeF32Weight(w_dd, d, d),
        .norm_conv_w = ones_d,
        .norm_conv_b = zeros_d,
        .conv_pw1_w = makeF32Weight(w_2dd, 2 * d, d),
        .conv_dw_w = w_dw,
        .conv_ln_w = ones_d,
        .conv_ln_b = zeros_d,
        .conv_pw2_w = makeF32Weight(w_dd, d, d),
        .norm_ff2_w = ones_d,
        .norm_ff2_b = zeros_d,
        .ff2_lin1_w = makeF32Weight(w_fd, f, d),
        .ff2_lin2_w = makeF32Weight(w_df, d, f),
        .norm_out_w = ones_d,
        .norm_out_b = zeros_d,
    };

    const x_init = try allocator.alloc(f32, t_len * d);
    defer allocator.free(x_init);
    const x = try allocator.alloc(f32, t_len * d);
    defer allocator.free(x);
    for (0..t_len * d) |i| {
        const val = @sin(@as(f32, @floatFromInt(i)) * 0.29 + 0.5);
        x_init[i] = val;
        x[i] = val;
    }

    forwardConformerBlock(x, t_len, cfg, &weights, &rope, &scratch, null);

    var max_delta: f32 = 0.0;
    for (x, x_init) |got, orig| {
        try std.testing.expect(std.math.isFinite(got));
        max_delta = @max(max_delta, @abs(got - orig));
    }
    try std.testing.expect(max_delta > 1e-3);
}

test "decodeRnntGreedy warm-start, non-blank emission + state update, blank advance, max_symbols_per_step cap" {
    const allocator = std.testing.allocator;
    // pred_vocab = 3 (tokens: 0, 1, blank=2), pred_hidden = 2, joint_hidden = 2, d_model = 2
    const pred_embed = [_]f32{
        0.0, 1.0, // token 0 -> shifts state to emit blank on next step
        1.0, 0.0, // token 1 -> keeps emitting token 1 (tests max_symbols_per_step cap)
        0.0, 0.0, // blank (2) -> warm-start
    };
    // 1-layer LSTM with identity-like input gate so h tracks input
    var w_ih: [8 * 2]f32 = @splat(0.0);
    // g gate (rows 4, 5): identity on input
    w_ih[4 * 2 + 0] = 2.0;
    w_ih[5 * 2 + 1] = 2.0;
    const w_hh: [8 * 2]f32 = @splat(0.0);
    // Bias: i gate = +4 (open), f gate = -4 (forget), g = 0, o = +4 (open)
    const lstm_b = [_]f32{ 4.0, 4.0, -4.0, -4.0, 0.0, 0.0, 4.0, 4.0 };

    const lstm_layers = [_]LstmLayerWeights{.{
        .w_ih = makeF32Weight(&w_ih, 8, 2),
        .w_hh = makeF32Weight(&w_hh, 8, 2),
        .b = &lstm_b,
    }};

    // joint_enc_w: identity [2, 2], joint_pred_w: [-2, 0; 0, -2] so emitting token 0 suppresses dim 1
    const joint_enc_w = [_]f32{ 1.0, 0.0, 0.0, 1.0 };
    const joint_pred_w = [_]f32{ 0.0, 0.0, 0.0, -2.0 };
    // joint_out_w [3, 2]:
    //   class 0 = 2 * j[1]
    //   class 1 = 2 * j[0]
    //   class 2 (blank) = 0.5 (via bias)
    const joint_out_w = [_]f32{
        0.0, 2.0,
        2.0, 0.0,
        0.0, 0.0,
    };
    const joint_out_b = [_]f32{ 0.0, 0.0, 0.5 };

    const rnnt = RnntWeights{
        .pred_embed = &pred_embed,
        .pred_vocab = 3,
        .pred_hidden = 2,
        .lstm_layers = &lstm_layers,
        .joint_enc_w = makeF32Weight(&joint_enc_w, 2, 2),
        .joint_pred_w = makeF32Weight(&joint_pred_w, 2, 2),
        .joint_out_w = makeF32Weight(&joint_out_w, 3, 2),
        .joint_out_b = &joint_out_b,
        .blank_id = 2,
        .max_symbols_per_step = 3,
    };

    // Frame 0: [0.0, 1.0] -> emits token 0, state updates so pred_proj[1] < -1 -> ReLU=0 -> blank -> advances
    // Frame 1: [0.0, 0.0] -> blank immediately -> advances
    // Frame 2: [1.0, 0.0] -> emits token 1 repeatedly until max_symbols_per_step (3) cap
    const enc_out = [_]f32{
        0.0, 1.0,
        0.0, 0.0,
        1.0, 0.0,
    };

    var res = try decodeRnntGreedy(allocator, &enc_out, 3, 2, &rnnt);
    defer res.deinit(allocator);

    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 1, 1, 1 }, res.tokens);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 2, 2, 2 }, res.frames);
}

test "decodeCtcGreedy collapses consecutive duplicates and drops blank_id with frame indices" {
    const allocator = std.testing.allocator;
    // 4 classes (0, 1, 2, blank=3), d_model = 4, identity weight matrix
    const w_eye = [_]f32{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    const ctc = CtcWeights{
        .w = makeF32Weight(&w_eye, 4, 4),
        .blank_id = 3,
    };

    // Frame argmax sequence: [3(blank), 1, 1, 3(blank), 1, 2, 2, 0]
    // Expected tokens: [1, 1, 2, 0], frames: [1, 4, 5, 7]
    const enc_out = [_]f32{
        0, 0, 0, 1, // frame 0: blank
        0, 1, 0, 0, // frame 1: 1 (emit)
        0, 1, 0, 0, // frame 2: 1 (duplicate, collapse)
        0, 0, 0, 1, // frame 3: blank
        0, 1, 0, 0, // frame 4: 1 (emit after blank)
        0, 0, 1, 0, // frame 5: 2 (emit)
        0, 0, 1, 0, // frame 6: 2 (duplicate, collapse)
        1, 0, 0, 0, // frame 7: 0 (emit)
    };

    var res = try decodeCtcGreedy(allocator, &enc_out, 8, 4, &ctc);
    defer res.deinit(allocator);

    try std.testing.expectEqualSlices(u32, &[_]u32{ 1, 1, 2, 0 }, res.tokens);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 1, 4, 5, 7 }, res.frames);
}
