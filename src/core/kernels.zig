const std = @import("std");
const gguf = @import("gguf.zig");
pub const BlockQ5_0 = gguf.BlockQ5_0;
const BlockQ8_0 = gguf.BlockQ8_0;

/// Persistent spin-then-futex worker pool with dynamic tile stealing.
/// Zero C dependencies; uses Zig 0.17 `std.Thread` + `std.Io` futex primitives.
pub const ThreadPool = struct {
    pub const JobFn = *const fn (ctx: *const anyopaque, worker_id: usize, n_workers: usize) void;

    io: std.Io,
    n_threads: usize,
    workers: [MaxWorkers]std.Thread = undefined,
    n_workers: usize = 0,

    // Shared dispatch state (cache-line separated to prevent false sharing)
    job_fn: ?JobFn = null,
    job_ctx: ?*const anyopaque = null,
    generation: std.atomic.Value(u32) align(64) = .init(0),
    done_count: std.atomic.Value(u32) align(64) = .init(0),
    sleeping: std.atomic.Value(u32) align(64) = .init(0),
    stop_flag: std.atomic.Value(bool) align(64) = .init(false),
    active_hint: std.atomic.Value(bool) align(64) = .init(false),

    pub const MaxWorkers = 15;

    pub fn init(self: *ThreadPool, io: std.Io, n_threads: usize) !void {
        const clamped = @max(1, @min(n_threads, MaxWorkers + 1));
        self.* = .{
            .io = io,
            .n_threads = clamped,
            .n_workers = clamped - 1,
        };
        var i: usize = 0;
        errdefer {
            self.stop_flag.store(true, .release);
            _ = self.generation.fetchAdd(1, .acq_rel);
            self.io.futexWake(u32, &self.generation.raw, @intCast(i));
            for (self.workers[0..i]) |w| w.join();
            self.n_workers = 0;
        }
        while (i < self.n_workers) : (i += 1) {
            self.workers[i] = try std.Thread.spawn(.{}, workerMain, .{ self, i + 1 });
        }
    }

    pub fn deinit(self: *ThreadPool) void {
        if (self.n_workers == 0) return;
        self.active_hint.store(false, .release);
        self.stop_flag.store(true, .release);
        _ = self.generation.fetchAdd(1, .acq_rel);
        self.io.futexWake(u32, &self.generation.raw, @intCast(self.n_workers));
        for (self.workers[0..self.n_workers]) |w| {
            w.join();
        }
        self.n_workers = 0;
    }

    pub inline fn beginBurst(self: *ThreadPool) void {
        if (self.n_workers > 0) self.active_hint.store(true, .release);
    }

    pub inline fn endBurst(self: *ThreadPool) void {
        if (self.n_workers > 0) self.active_hint.store(false, .release);
    }

    pub fn dispatch(self: *ThreadPool, func: JobFn, ctx: *const anyopaque) void {
        if (self.n_workers == 0) {
            func(ctx, 0, 1);
            return;
        }
        self.job_fn = func;
        self.job_ctx = ctx;
        self.done_count.store(0, .release);
        _ = self.generation.fetchAdd(1, .acq_rel);
        if (self.sleeping.load(.seq_cst) > 0) {
            self.io.futexWake(u32, &self.generation.raw, @intCast(self.n_workers));
        }

        // Main thread participates as worker 0
        func(ctx, 0, self.n_threads);

        const target: u32 = @intCast(self.n_workers);
        while (self.done_count.load(.acquire) < target) {
            std.atomic.spinLoopHint();
        }
    }

    fn workerMain(self: *ThreadPool, worker_id: usize) void {
        var seen_gen: u32 = 0;
        while (true) {
            var spins: u32 = 0;
            const max_spins: u32 = if (self.active_hint.load(.monotonic)) 16_384 else 64;
            var cur_gen = self.generation.load(.acquire);
            while (cur_gen == seen_gen and spins < max_spins) : (spins += 1) {
                std.atomic.spinLoopHint();
                cur_gen = self.generation.load(.acquire);
            }
            if (cur_gen == seen_gen) {
                _ = self.sleeping.fetchAdd(1, .seq_cst);
                cur_gen = self.generation.load(.seq_cst);
                while (cur_gen == seen_gen) {
                    self.io.futexWaitUncancelable(u32, &self.generation.raw, seen_gen);
                    cur_gen = self.generation.load(.acquire);
                }
                _ = self.sleeping.fetchSub(1, .acq_rel);
            }
            if (self.stop_flag.load(.acquire)) return;
            seen_gen = cur_gen;

            const func = self.job_fn.?;
            const ctx = self.job_ctx.?;
            func(ctx, worker_id, self.n_threads);
            _ = self.done_count.fetchAdd(1, .acq_rel);
        }
    }
};

/// Packed 4-token activation block (SoA):
/// - `d` is pre-converted to f32 `@Vector(4, f32)` once during quantization (zero f16->f32 in GEMM!)
/// - `qs` holds 4 tokens' 32-element i8 slices contiguously in 128 bytes (16-byte aligned, 1 M1 cache line!)
pub const PackedAct4 = struct {
    d: @Vector(4, f32),
    qs: [4][32]i8,
};

// ============================================================================
// Pure-Zig @Vector SIMD Kernels (zero inline assembly, zero C dependencies)
// ============================================================================

/// Pure-Zig 32-element i8 dot product -> i32.
/// LLVM lowers this directly to 2x ARM64 NEON `sdot.4s` instructions on Apple M1.
pub inline fn dot32i8(a: @Vector(32, i8), b: @Vector(32, i8)) i32 {
    const prod: @Vector(32, i32) = @as(@Vector(32, i32), a) * @as(@Vector(32, i32), b);
    return @reduce(.Add, prod);
}

/// Quantize a single f32 row into Q8_0 blocks (used for T == 1 dense_2 / dense_3).
pub fn quantizeRowQ8_0(src: []const f32, dst: [*]BlockQ8_0) void {
    const n_blocks = src.len / 32;
    const V8 = @Vector(8, f32);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const base = b * 32;
        const v0: V8 = src[base..][0..8].*;
        const v1: V8 = src[base + 8 ..][0..8].*;
        const v2: V8 = src[base + 16 ..][0..8].*;
        const v3: V8 = src[base + 24 ..][0..8].*;

        const m01 = @max(@abs(v0), @abs(v1));
        const m23 = @max(@abs(v2), @abs(v3));
        const amax = @reduce(.Max, @max(m01, m23));

        const d: f32 = amax / 127.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        const idv: V8 = @splat(id);

        dst[b].d = @floatCast(d);
        const q0: @Vector(8, i8) = @intFromFloat(@round(v0 * idv));
        const q1: @Vector(8, i8) = @intFromFloat(@round(v1 * idv));
        const q2: @Vector(8, i8) = @intFromFloat(@round(v2 * idv));
        const q3: @Vector(8, i8) = @intFromFloat(@round(v3 * idv));
        dst[b].qs[0..8].* = q0;
        dst[b].qs[8..16].* = q1;
        dst[b].qs[16..24].* = q2;
        dst[b].qs[24..32].* = q3;
    }
}

/// Quantize `n_tokens` rows of length `k` (`n_blocks * 32`) directly into packed
/// 4-token blocks `dst[chunk * n_blocks + b]`. Scales are rounded through `f16`
/// (exact Q8_0 parity) and stored as f32 `@Vector(4, f32)` so GEMM does zero f16->f32 on X.
pub fn quantizeMatrixPacked4(
    src: [*]const f32,
    dst: [*]PackedAct4,
    n_tokens: usize,
    k: usize,
) void {
    const n_blocks = k / 32;
    const n_chunks = (n_tokens + 3) / 4;
    const V8 = @Vector(8, f32);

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
                    const m01 = @max(@abs(v0), @abs(v1));
                    const m23 = @max(@abs(v2), @abs(v3));
                    const amax = @reduce(.Max, @max(m01, m23));
                    const d_f32: f32 = amax / 127.0;
                    const id: f32 = if (d_f32 != 0.0) 1.0 / d_f32 else 0.0;
                    const idv: V8 = @splat(id);
                    const d_f16: f16 = @floatCast(d_f32);
                    d_arr[lane] = @floatCast(d_f16);
                    const q0: @Vector(8, i8) = @intFromFloat(@round(v0 * idv));
                    const q1: @Vector(8, i8) = @intFromFloat(@round(v1 * idv));
                    const q2: @Vector(8, i8) = @intFromFloat(@round(v2 * idv));
                    const q3: @Vector(8, i8) = @intFromFloat(@round(v3 * idv));
                    dst_chunk[b].qs[lane][0..8].* = q0;
                    dst_chunk[b].qs[lane][8..16].* = q1;
                    dst_chunk[b].qs[lane][16..24].* = q2;
                    dst_chunk[b].qs[lane][24..32].* = q3;
                } else {
                    dst_chunk[b].qs[lane] = @splat(0);
                }
            }
            dst_chunk[b].d = d_arr;
        }
    }
}

/// Dequantize a Q8_0 row into f32 with an extra multiplier `extra_scale`.
pub fn dequantizeRowQ8_0(src: [*]align(1) const BlockQ8_0, dst: []f32, extra_scale: f32) void {
    const n_blocks = dst.len / 32;
    const V8f = @Vector(8, f32);
    const V8i = @Vector(8, i8);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const blk = src[b];
        const s: V8f = @splat(@as(f32, @floatCast(blk.d)) * extra_scale);
        const base = b * 32;
        const q0: V8i = blk.qs[0..8].*;
        const q1: V8i = blk.qs[8..16].*;
        const q2: V8i = blk.qs[16..24].*;
        const q3: V8i = blk.qs[24..32].*;
        dst[base..][0..8].* = @as(V8f, @floatFromInt(q0)) * s;
        dst[base + 8 ..][0..8].* = @as(V8f, @floatFromInt(q1)) * s;
        dst[base + 16 ..][0..8].* = @as(V8f, @floatFromInt(q2)) * s;
        dst[base + 24 ..][0..8].* = @as(V8f, @floatFromInt(q3)) * s;
    }
}

/// Single Q8_0 x F32 dot product (exact unquantized activation reference path).
pub fn dotQ8_0F32(w: [*]align(1) const BlockQ8_0, x: [*]const f32, n_blocks: usize) f32 {
    const V8f = @Vector(8, f32);
    const V8i = @Vector(8, i8);
    var sum: f32 = 0.0;
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const wb = w[b];
        const base = b * 32;
        const q0: V8i = wb.qs[0..8].*;
        const q1: V8i = wb.qs[8..16].*;
        const q2: V8i = wb.qs[16..24].*;
        const q3: V8i = wb.qs[24..32].*;
        var p: V8f = @as(V8f, @floatFromInt(q0)) * @as(V8f, x[base..][0..8].*);
        p = @mulAdd(V8f, @as(V8f, @floatFromInt(q1)), @as(V8f, x[base + 8 ..][0..8].*), p);
        p = @mulAdd(V8f, @as(V8f, @floatFromInt(q2)), @as(V8f, x[base + 16 ..][0..8].*), p);
        p = @mulAdd(V8f, @as(V8f, @floatFromInt(q3)), @as(V8f, x[base + 24 ..][0..8].*), p);
        sum = @mulAdd(f32, @reduce(.Add, p), @as(f32, @floatCast(wb.d)), sum);
    }
    return sum;
}

pub fn matMulQ8_0F32Range(
    w_base: [*]align(1) const BlockQ8_0,
    x_f32: [*]const f32,
    y_out: [*]f32,
    n_tokens: usize,
    n_blocks: usize,
    y_stride: usize,
    row_start: usize,
    row_end: usize,
) void {
    const k = n_blocks * 32;
    var r = row_start;
    while (r < row_end) : (r += 1) {
        const w = w_base + r * n_blocks;
        for (0..n_tokens) |t| {
            y_out[t * y_stride + r] = dotQ8_0F32(w, x_f32 + t * k, n_blocks);
        }
    }
}

pub fn fusedGegluF32Range(
    w_gate: [*]align(1) const BlockQ8_0,
    w_up: [*]align(1) const BlockQ8_0,
    x_f32: [*]const f32,
    out: [*]f32,
    n_tokens: usize,
    n_blocks: usize,
    n_ff: usize,
    row_start: usize,
    row_end: usize,
) void {
    const k = n_blocks * 32;
    var r = row_start;
    while (r < row_end) : (r += 1) {
        const wg = w_gate + r * n_blocks;
        const wu = w_up + r * n_blocks;
        for (0..n_tokens) |t| {
            const g = dotQ8_0F32(wg, x_f32 + t * k, n_blocks);
            const u = dotQ8_0F32(wu, x_f32 + t * k, n_blocks);
            out[t * n_ff + r] = geluTanh(g) * u;
        }
    }
}

/// Single Q8_0 x Q8_0 dot product across `n_blocks` blocks.
pub inline fn dotQ8_0(w: [*]align(1) const BlockQ8_0, x: [*]const BlockQ8_0, n_blocks: usize) f32 {
    var sum0: f32 = 0.0;
    var sum1: f32 = 0.0;
    var b: usize = 0;
    while (b + 1 < n_blocks) : (b += 2) {
        const wb0 = w[b];
        const xb0 = x[b];
        const wb1 = w[b + 1];
        const xb1 = x[b + 1];
        const p0: f32 = @floatFromInt(dot32i8(wb0.qs, xb0.qs));
        const p1: f32 = @floatFromInt(dot32i8(wb1.qs, xb1.qs));
        sum0 = @mulAdd(f32, p0, @as(f32, @floatCast(wb0.d)) * @as(f32, @floatCast(xb0.d)), sum0);
        sum1 = @mulAdd(f32, p1, @as(f32, @floatCast(wb1.d)) * @as(f32, @floatCast(xb1.d)), sum1);
    }
    if (b < n_blocks) {
        const wb = w[b];
        const xb = x[b];
        const p: f32 = @floatFromInt(dot32i8(wb.qs, xb.qs));
        sum0 = @mulAdd(f32, p, @as(f32, @floatCast(wb.d)) * @as(f32, @floatCast(xb.d)), sum0);
    }
    return sum0 + sum1;
}

/// 4-weight-row x 1-token Q8_0 matvec micro-kernel (for dense_2 / dense_3).
inline fn dot4x1Q8_0(
    w0: [*]align(1) const BlockQ8_0,
    w1: [*]align(1) const BlockQ8_0,
    w2: [*]align(1) const BlockQ8_0,
    w3: [*]align(1) const BlockQ8_0,
    x0: [*]const BlockQ8_0,
    n_blocks: usize,
) @Vector(4, f32) {
    var acc: @Vector(4, f32) = @splat(0.0);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const xb = x0[b];
        const xq: @Vector(32, i8) = xb.qs;
        const xd: @Vector(4, f32) = @splat(@as(f32, @floatCast(xb.d)));
        const wb0 = w0[b];
        const wb1 = w1[b];
        const wb2 = w2[b];
        const wb3 = w3[b];
        const wd: @Vector(4, f32) = .{
            @floatCast(wb0.d),
            @floatCast(wb1.d),
            @floatCast(wb2.d),
            @floatCast(wb3.d),
        };
        const iv: @Vector(4, i32) = .{
            dot32i8(wb0.qs, xq),
            dot32i8(wb1.qs, xq),
            dot32i8(wb2.qs, xq),
            dot32i8(wb3.qs, xq),
        };
        acc = @mulAdd(@Vector(4, f32), @floatFromInt(iv), wd * xd, acc);
    }
    return acc;
}

pub fn matVecQ8_0Range(
    w_base: [*]align(1) const BlockQ8_0,
    x_q8: [*]const BlockQ8_0,
    y_out: [*]f32,
    n_blocks: usize,
    row_start: usize,
    row_end: usize,
) void {
    var r = row_start;
    while (r + 3 < row_end) : (r += 4) {
        const v: [4]f32 = dot4x1Q8_0(
            w_base + r * n_blocks,
            w_base + (r + 1) * n_blocks,
            w_base + (r + 2) * n_blocks,
            w_base + (r + 3) * n_blocks,
            x_q8,
            n_blocks,
        );
        y_out[r] = v[0];
        y_out[r + 1] = v[1];
        y_out[r + 2] = v[2];
        y_out[r + 3] = v[3];
    }
    while (r < row_end) : (r += 1) {
        y_out[r] = dotQ8_0(w_base + r * n_blocks, x_q8, n_blocks);
    }
}

/// Zero-spill 4-weight-row x 4-token Q8_0 GEMM micro-kernel over SoA `PackedAct4`.
/// Reuses each loaded 32-byte token activation across 4 weight rows simultaneously,
/// keeping all accumulators and weights inside the 32 ARM64 NEON registers (0 spills).
inline fn dot4x4Packed4(
    w0: [*]align(1) const BlockQ8_0,
    w1: [*]align(1) const BlockQ8_0,
    w2: [*]align(1) const BlockQ8_0,
    w3: [*]align(1) const BlockQ8_0,
    x_chunk: [*]const PackedAct4,
    n_blocks: usize,
) [4]@Vector(4, f32) {
    var acc0: @Vector(4, f32) = @splat(0.0);
    var acc1: @Vector(4, f32) = @splat(0.0);
    var acc2: @Vector(4, f32) = @splat(0.0);
    var acc3: @Vector(4, f32) = @splat(0.0);

    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const xp = &x_chunk[b];
        const xd = xp.d;
        const xq0: @Vector(32, i8) = xp.qs[0];
        const xq1: @Vector(32, i8) = xp.qs[1];
        const xq2: @Vector(32, i8) = xp.qs[2];
        const xq3: @Vector(32, i8) = xp.qs[3];

        inline for (.{ w0, w1, w2, w3 }, .{ &acc0, &acc1, &acc2, &acc3 }) |wp, acc| {
            const wb = wp[b];
            const wq: @Vector(32, i8) = wb.qs;
            const wd: @Vector(4, f32) = @splat(@as(f32, @floatCast(wb.d)));
            const iv: @Vector(4, i32) = .{
                dot32i8(wq, xq0),
                dot32i8(wq, xq1),
                dot32i8(wq, xq2),
                dot32i8(wq, xq3),
            };
            acc.* = @mulAdd(@Vector(4, f32), @floatFromInt(iv), wd * xd, acc.*);
        }
    }
    return .{ acc0, acc1, acc2, acc3 };
}

/// Zero-spill 2-weight-row x 4-token Q8_0 GEMM micro-kernel over SoA `PackedAct4`.
inline fn dot2x4Packed4(
    w0: [*]align(1) const BlockQ8_0,
    w1: [*]align(1) const BlockQ8_0,
    x_chunk: [*]const PackedAct4,
    n_blocks: usize,
) struct { @Vector(4, f32), @Vector(4, f32) } {
    var acc0: @Vector(4, f32) = @splat(0.0);
    var acc1: @Vector(4, f32) = @splat(0.0);

    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const xp = &x_chunk[b];
        const xd = xp.d;
        const xq0: @Vector(32, i8) = xp.qs[0];
        const xq1: @Vector(32, i8) = xp.qs[1];
        const xq2: @Vector(32, i8) = xp.qs[2];
        const xq3: @Vector(32, i8) = xp.qs[3];

        const wb0 = w0[b];
        const wq0: @Vector(32, i8) = wb0.qs;
        const wd0: @Vector(4, f32) = @splat(@as(f32, @floatCast(wb0.d)));
        const iv0: @Vector(4, i32) = .{
            dot32i8(wq0, xq0),
            dot32i8(wq0, xq1),
            dot32i8(wq0, xq2),
            dot32i8(wq0, xq3),
        };
        acc0 = @mulAdd(@Vector(4, f32), @floatFromInt(iv0), wd0 * xd, acc0);

        const wb1 = w1[b];
        const wq1: @Vector(32, i8) = wb1.qs;
        const wd1: @Vector(4, f32) = @splat(@as(f32, @floatCast(wb1.d)));
        const iv1: @Vector(4, i32) = .{
            dot32i8(wq1, xq0),
            dot32i8(wq1, xq1),
            dot32i8(wq1, xq2),
            dot32i8(wq1, xq3),
        };
        acc1 = @mulAdd(@Vector(4, f32), @floatFromInt(iv1), wd1 * xd, acc1);
    }
    return .{ acc0, acc1 };
}

inline fn dot1x4Packed4(
    w0: [*]align(1) const BlockQ8_0,
    x_chunk: [*]const PackedAct4,
    n_blocks: usize,
) @Vector(4, f32) {
    var acc0: @Vector(4, f32) = @splat(0.0);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const xp = &x_chunk[b];
        const wb0 = w0[b];
        const wq0: @Vector(32, i8) = wb0.qs;
        const wd0: @Vector(4, f32) = @splat(@as(f32, @floatCast(wb0.d)));
        const iv0: @Vector(4, i32) = .{
            dot32i8(wq0, xp.qs[0]),
            dot32i8(wq0, xp.qs[1]),
            dot32i8(wq0, xp.qs[2]),
            dot32i8(wq0, xp.qs[3]),
        };
        acc0 = @mulAdd(@Vector(4, f32), @floatFromInt(iv0), wd0 * xp.d, acc0);
    }
    return acc0;
}

pub fn matMulPacked4Range(
    w_base: [*]align(1) const BlockQ8_0,
    x_packed: [*]const PackedAct4,
    y_out: [*]f32,
    n_tokens: usize,
    n_blocks: usize,
    y_stride: usize,
    row_start: usize,
    row_end: usize,
) void {
    const total_chunks = (n_tokens + 3) / 4;
    var r = row_start;
    while (r + 3 < row_end) : (r += 4) {
        const w0 = w_base + r * n_blocks;
        const w1 = w_base + (r + 1) * n_blocks;
        const w2 = w_base + (r + 2) * n_blocks;
        const w3 = w_base + (r + 3) * n_blocks;
        var c: usize = 0;
        while (c < total_chunks) : (c += 1) {
            const res = dot4x4Packed4(w0, w1, w2, w3, x_packed + c * n_blocks, n_blocks);
            const a0: [4]f32 = res[0];
            const a1: [4]f32 = res[1];
            const a2: [4]f32 = res[2];
            const a3: [4]f32 = res[3];
            const base_t = c * 4;
            if (base_t + 4 <= n_tokens) {
                inline for (0..4) |k| {
                    const dst = y_out + (base_t + k) * y_stride + r;
                    dst[0] = a0[k];
                    dst[1] = a1[k];
                    dst[2] = a2[k];
                    dst[3] = a3[k];
                }
            } else {
                inline for (0..4) |k| {
                    if (base_t + k < n_tokens) {
                        const dst = y_out + (base_t + k) * y_stride + r;
                        dst[0] = a0[k];
                        dst[1] = a1[k];
                        dst[2] = a2[k];
                        dst[3] = a3[k];
                    }
                }
            }
        }
    }
    while (r + 1 < row_end) : (r += 2) {
        const w0 = w_base + r * n_blocks;
        const w1 = w_base + (r + 1) * n_blocks;
        var c: usize = 0;
        while (c < total_chunks) : (c += 1) {
            const res = dot2x4Packed4(w0, w1, x_packed + c * n_blocks, n_blocks);
            const a0: [4]f32 = res[0];
            const a1: [4]f32 = res[1];
            const base_t = c * 4;
            inline for (0..4) |k| {
                if (base_t + k < n_tokens) {
                    y_out[(base_t + k) * y_stride + r] = a0[k];
                    y_out[(base_t + k) * y_stride + r + 1] = a1[k];
                }
            }
        }
    }
    if (r < row_end) {
        const w0 = w_base + r * n_blocks;
        var c: usize = 0;
        while (c < total_chunks) : (c += 1) {
            const a0: [4]f32 = dot1x4Packed4(w0, x_packed + c * n_blocks, n_blocks);
            const base_t = c * 4;
            inline for (0..4) |k| {
                if (base_t + k < n_tokens) y_out[(base_t + k) * y_stride + r] = a0[k];
            }
        }
    }
}

/// Fused GeGLU Gate + Up matmul over SoA `PackedAct4` (2 gate rows + 2 up rows = 4x4 kernel).
pub fn fusedGegluPacked4Range(
    w_gate: [*]align(1) const BlockQ8_0,
    w_up: [*]align(1) const BlockQ8_0,
    x_packed: [*]const PackedAct4,
    out: [*]f32,
    n_tokens: usize,
    n_blocks: usize,
    n_ff: usize,
    row_start: usize,
    row_end: usize,
) void {
    const total_chunks = (n_tokens + 3) / 4;
    var r = row_start;
    while (r + 1 < row_end) : (r += 2) {
        const wg0 = w_gate + r * n_blocks;
        const wg1 = w_gate + (r + 1) * n_blocks;
        const wu0 = w_up + r * n_blocks;
        const wu1 = w_up + (r + 1) * n_blocks;
        var c: usize = 0;
        while (c < total_chunks) : (c += 1) {
            const res = dot4x4Packed4(wg0, wg1, wu0, wu1, x_packed + c * n_blocks, n_blocks);
            const p0: [4]f32 = geluTanh4(res[0]) * res[2];
            const p1: [4]f32 = geluTanh4(res[1]) * res[3];
            const base_t = c * 4;
            if (base_t + 4 <= n_tokens) {
                inline for (0..4) |k| {
                    out[(base_t + k) * n_ff + r] = p0[k];
                    out[(base_t + k) * n_ff + r + 1] = p1[k];
                }
            } else {
                inline for (0..4) |k| {
                    if (base_t + k < n_tokens) {
                        out[(base_t + k) * n_ff + r] = p0[k];
                        out[(base_t + k) * n_ff + r + 1] = p1[k];
                    }
                }
            }
        }
    }
    if (r < row_end) {
        const wg = w_gate + r * n_blocks;
        const wu = w_up + r * n_blocks;
        var c: usize = 0;
        while (c < total_chunks) : (c += 1) {
            const res = dot2x4Packed4(wg, wu, x_packed + c * n_blocks, n_blocks);
            const prod: [4]f32 = geluTanh4(res[0]) * res[1];
            const base_t = c * 4;
            inline for (0..4) |k| {
                if (base_t + k < n_tokens) out[(base_t + k) * n_ff + r] = prod[k];
            }
        }
    }
}

/// Fast branchless SIMD expf for `@Vector(4, f32)` (Cephes/Estrin degree-5 polynomial,
/// max relative error < 3e-7 over [-87, 88]). Zero libc/libm calls.
pub inline fn fastExp4(x_in: @Vector(4, f32)) @Vector(4, f32) {
    const V4 = @Vector(4, f32);
    const V4i = @Vector(4, i32);
    const x = @max(@as(V4, @splat(-87.33654475)), @min(@as(V4, @splat(88.37626266)), x_in));
    const log2e: V4 = @splat(1.4426950408889634);
    const ln2_hi: V4 = @splat(0.693359375);
    const ln2_lo: V4 = @splat(-2.12194440e-4);

    const kf = @floor(x * log2e + @as(V4, @splat(0.5)));
    const r = x - kf * ln2_hi - kf * ln2_lo;

    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    var p: V4 = @splat(1.9875691500e-4);
    p = @mulAdd(V4, p, r, @as(V4, @splat(1.3981999507e-3)));
    p = @mulAdd(V4, p, r, @as(V4, @splat(8.3334519073e-3)));
    p = @mulAdd(V4, p, r, @as(V4, @splat(4.1665795894e-2)));
    p = @mulAdd(V4, p, r, @as(V4, @splat(1.6666665459e-1)));
    p = @mulAdd(V4, p, r, @as(V4, @splat(5.0000001201e-1)));
    p = @mulAdd(V4, p * r, r, r + @as(V4, @splat(1.0)));

    // Multiply by 2^k via IEEE-754 exponent bit manipulation
    const ki: V4i = @intFromFloat(kf);
    const exp_bits: V4i = (ki + @as(V4i, @splat(127))) << @as(@Vector(4, u5), @splat(23));
    const pow2k: V4 = @bitCast(exp_bits);
    return p * pow2k;
}

/// Branchless SIMD PyTorch-tanh GELU for 4 lanes simultaneously using exact identity:
/// 0.5 * x * (1 + tanh(y)) == x / (1 + exp(-2 * y)), y = sqrt(2/pi) * (x + 0.044715 * x^3)
pub inline fn geluTanh4(x: @Vector(4, f32)) @Vector(4, f32) {
    const V4 = @Vector(4, f32);
    const c1: V4 = @splat(1.5957691216057308); // 2 * sqrt(2 / pi)
    const c2: V4 = @splat(0.07135481627260025); // 2 * sqrt(2 / pi) * 0.044715
    const neg_2y = -(x * @mulAdd(V4, x * x, c2, c1));
    return x / (@as(V4, @splat(1.0)) + fastExp4(neg_2y));
}

/// Scalar PyTorch tanh approximation of GELU (for F32 reference path).
pub inline fn geluTanh(x: f32) f32 {
    const kSqrt2OverPi: f32 = 0.7978845608028654;
    const kCoeff: f32 = 0.044715;
    const inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5 * x * (1.0 + std.math.tanh(inner));
}

/// In-place SiLU (Swish): `x[i] = x[i] / (1.0 + exp(-x[i]))` using `fastExp4`
/// (4-wide `@Vector(4, f32)` + scalar tail via `fastExp4`, 0 libc/libm calls).
pub fn siluInPlace(x: []f32) void {
    const V4 = @Vector(4, f32);
    const ones: V4 = @splat(1.0);
    var i: usize = 0;
    while (i + 4 <= x.len) : (i += 4) {
        const v: V4 = x[i..][0..4].*;
        x[i..][0..4].* = v / (ones + fastExp4(-v));
    }
    if (i < x.len) {
        var tail: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        const rem = x.len - i;
        for (0..rem) |k| tail[k] = x[i + k];
        const v: V4 = tail;
        const res: [4]f32 = v / (ones + fastExp4(-v));
        for (0..rem) |k| x[i + k] = res[k];
    }
}

/// Vectorized RMSNorm: dst[i] = src[i] * rsqrt(mean(src^2) + eps) * weight[i]
pub fn rmsNorm(src: []const f32, dst: []f32, weight: [*]align(1) const f32, eps: f32) void {
    const n = src.len;
    const V8 = @Vector(8, f32);
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 15 < n) : (i += 16) {
        const v0: V8 = src[i..][0..8].*;
        const v1: V8 = src[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8, v0, v0, acc0);
        acc1 = @mulAdd(V8, v1, v1, acc1);
    }
    var sum_sq = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) {
        sum_sq = @mulAdd(f32, src[i], src[i], sum_sq);
    }
    const scale: f32 = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(n)) + eps);
    const sv: V8 = @splat(scale);

    i = 0;
    while (i + 7 < n) : (i += 8) {
        const v: V8 = src[i..][0..8].*;
        const w: V8 = @as(*align(1) const V8, @ptrCast(weight + i)).*;
        dst[i..][0..8].* = v * sv * w;
    }
    while (i < n) : (i += 1) {
        dst[i] = src[i] * scale * weight[i];
    }
}

/// Vectorized RMSNorm + Residual Add: residual[i] += rmsNorm(src, weight, eps)[i]
pub fn rmsNormAddResidual(residual: []f32, src: []const f32, weight: [*]align(1) const f32, eps: f32) void {
    const n = src.len;
    const V8 = @Vector(8, f32);
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 15 < n) : (i += 16) {
        const v0: V8 = src[i..][0..8].*;
        const v1: V8 = src[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8, v0, v0, acc0);
        acc1 = @mulAdd(V8, v1, v1, acc1);
    }
    var sum_sq = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) {
        sum_sq = @mulAdd(f32, src[i], src[i], sum_sq);
    }
    const scale: f32 = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(n)) + eps);
    const sv: V8 = @splat(scale);

    i = 0;
    while (i + 7 < n) : (i += 8) {
        const v: V8 = src[i..][0..8].*;
        const w: V8 = @as(*align(1) const V8, @ptrCast(weight + i)).*;
        const r: V8 = residual[i..][0..8].*;
        residual[i..][0..8].* = @mulAdd(V8, v * sv, w, r);
    }
    while (i < n) : (i += 1) {
        residual[i] = @mulAdd(f32, src[i] * scale, weight[i], residual[i]);
    }
}

/// Apply NEOX half-split RoPE in-place to a single head vector of length `head_dim`.
pub fn ropeNeoxInPlace(vec: []f32, cos_row: []const f32, sin_row: []const f32) void {
    const half = vec.len / 2;
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 7 < half) : (i += 8) {
        const x0: V8 = vec[i..][0..8].*;
        const x1: V8 = vec[i + half ..][0..8].*;
        const c: V8 = cos_row[i..][0..8].*;
        const s: V8 = sin_row[i..][0..8].*;
        vec[i..][0..8].* = x0 * c - x1 * s;
        vec[i + half ..][0..8].* = x0 * s + x1 * c;
    }
    while (i < half) : (i += 1) {
        const x0 = vec[i];
        const x1 = vec[i + half];
        const c = cos_row[i];
        const s = sin_row[i];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

pub inline fn dotF32(a: []const f32, b: []const f32) f32 {
    const V8 = @Vector(8, f32);
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 15 < a.len) : (i += 16) {
        const a0: V8 = a[i..][0..8].*;
        const b0: V8 = b[i..][0..8].*;
        const a1: V8 = a[i + 8 ..][0..8].*;
        const b1: V8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8, a0, b0, acc0);
        acc1 = @mulAdd(V8, a1, b1, acc1);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) {
        sum = @mulAdd(f32, a[i], b[i], sum);
    }
    return sum;
}

pub inline fn axpyF32(dst: []f32, src: []const f32, alpha: f32) void {
    const V8 = @Vector(8, f32);
    const av: V8 = @splat(alpha);
    var i: usize = 0;
    while (i + 7 < dst.len) : (i += 8) {
        const d: V8 = dst[i..][0..8].*;
        const s: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = @mulAdd(V8, av, s, d);
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = @mulAdd(f32, alpha, src[i], dst[i]);
    }
}

pub fn l2Normalize(src: []const f32, dst: []f32) void {
    const norm_sq = dotF32(src, src);
    const inv = if (norm_sq > 0.0) 1.0 / @sqrt(norm_sq) else 0.0;
    for (src, 0..) |v, i| {
        dst[i] = v * inv;
    }
}

/// Vectorized LayerNorm (2-pass for numerical stability):
/// out[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i]
pub fn layerNorm(out: []f32, x: []const f32, gamma: []const f32, beta: []const f32, eps: f32) void {
    const n = x.len;
    std.debug.assert(out.len == n and gamma.len == n and beta.len == n);
    if (n == 0) return;

    const V8 = @Vector(8, f32);
    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n));

    // Pass 1: mean
    var sum0: V8 = @splat(0.0);
    var sum1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 15 < n) : (i += 16) {
        sum0 += @as(V8, x[i..][0..8].*);
        sum1 += @as(V8, x[i + 8 ..][0..8].*);
    }
    while (i + 7 < n) : (i += 8) {
        sum0 += @as(V8, x[i..][0..8].*);
    }
    var sum = @reduce(.Add, sum0 + sum1);
    while (i < n) : (i += 1) {
        sum += x[i];
    }
    const mean = sum * inv_n;
    const mean_v: V8 = @splat(mean);

    // Pass 2: variance
    var var0: V8 = @splat(0.0);
    var var1: V8 = @splat(0.0);
    i = 0;
    while (i + 15 < n) : (i += 16) {
        const d0 = @as(V8, x[i..][0..8].*) - mean_v;
        const d1 = @as(V8, x[i + 8 ..][0..8].*) - mean_v;
        var0 = @mulAdd(V8, d0, d0, var0);
        var1 = @mulAdd(V8, d1, d1, var1);
    }
    while (i + 7 < n) : (i += 8) {
        const d0 = @as(V8, x[i..][0..8].*) - mean_v;
        var0 = @mulAdd(V8, d0, d0, var0);
    }
    var var_sum = @reduce(.Add, var0 + var1);
    while (i < n) : (i += 1) {
        const d = x[i] - mean;
        var_sum = @mulAdd(f32, d, d, var_sum);
    }
    const inv_std: f32 = 1.0 / @sqrt(var_sum * inv_n + eps);
    const inv_std_v: V8 = @splat(inv_std);

    // Pass 3: normalize + affine
    i = 0;
    while (i + 7 < n) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        const g: V8 = gamma[i..][0..8].*;
        const b: V8 = beta[i..][0..8].*;
        out[i..][0..8].* = @mulAdd(V8, (v - mean_v) * inv_std_v, g, b);
    }
    while (i < n) : (i += 1) {
        out[i] = @mulAdd(f32, (x[i] - mean) * inv_std, gamma[i], beta[i]);
    }
}

/// Exact erf-based GELU in-place: 0.5 * x * (1 + erf(x / sqrt(2)))
/// Uses Abramowitz & Stegun 7.1.26 rational approximation + `fastExp4`
/// (4-wide `@Vector(4, f32)` + scalar tail via `fastExp4`, 0 libm `expf` calls).
pub fn geluExactInPlace(x: []f32) void {
    const V4 = @Vector(4, f32);
    const inv_sqrt2: f32 = 0.7071067811865475;
    const p_s: f32 = 0.3275911;
    const a1_s: f32 = 0.254829592;
    const a2_s: f32 = -0.284496736;
    const a3_s: f32 = 1.421413741;
    const a4_s: f32 = -1.453152027;
    const a5_s: f32 = 1.061405429;

    const inv_sqrt2_v: V4 = @splat(inv_sqrt2);
    const p_v: V4 = @splat(p_s);
    const a1_v: V4 = @splat(a1_s);
    const a2_v: V4 = @splat(a2_s);
    const a3_v: V4 = @splat(a3_s);
    const a4_v: V4 = @splat(a4_s);
    const a5_v: V4 = @splat(a5_s);
    const one_v: V4 = @splat(1.0);
    const half_v: V4 = @splat(0.5);
    const zero_v: V4 = @splat(0.0);

    var i: usize = 0;
    while (i + 3 < x.len) : (i += 4) {
        const v: V4 = x[i..][0..4].*;
        const z = @abs(v) * inv_sqrt2_v;
        const t = one_v / @mulAdd(V4, p_v, z, one_v);
        var poly = @mulAdd(V4, a5_v, t, a4_v);
        poly = @mulAdd(V4, poly, t, a3_v);
        poly = @mulAdd(V4, poly, t, a2_v);
        poly = @mulAdd(V4, poly, t, a1_v);
        poly *= t;
        const erf_abs = one_v - poly * fastExp4(-(z * z));
        const erf_val = @select(f32, v >= zero_v, erf_abs, -erf_abs);
        x[i..][0..4].* = half_v * v * (one_v + erf_val);
    }
    while (i < x.len) : (i += 1) {
        const v = x[i];
        const z = @abs(v) * inv_sqrt2;
        const t = 1.0 / @mulAdd(f32, p_s, z, 1.0);
        var poly = @mulAdd(f32, a5_s, t, a4_s);
        poly = @mulAdd(f32, poly, t, a3_s);
        poly = @mulAdd(f32, poly, t, a2_s);
        poly = @mulAdd(f32, poly, t, a1_s);
        poly *= t;
        const e4: [4]f32 = fastExp4(.{ -(z * z), 0.0, 0.0, 0.0 });
        const erf_abs = 1.0 - poly * e4[0];
        const erf_val = if (v >= 0.0) erf_abs else -erf_abs;
        x[i] = 0.5 * v * (1.0 + erf_val);
    }
}

/// Numerically stable in-place softmax using `fastExp4` (0 libm `expf` calls).
pub fn softmaxInPlace(x: []f32) void {
    const n = x.len;
    if (n == 0) return;

    const V8 = @Vector(8, f32);
    const V4 = @Vector(4, f32);

    // Pass 1: max reduction
    var max_v: V8 = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + 7 < n) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        max_v = @max(max_v, v);
    }
    var max_val = @reduce(.Max, max_v);
    while (i < n) : (i += 1) {
        if (x[i] > max_val) max_val = x[i];
    }

    // Pass 2: exp(x - max) and sum via fastExp4
    const mv: V4 = @splat(max_val);
    var sum_v: V4 = @splat(0.0);
    i = 0;
    while (i + 3 < n) : (i += 4) {
        const v: V4 = x[i..][0..4].*;
        const e = fastExp4(v - mv);
        x[i..][0..4].* = e;
        sum_v += e;
    }
    var sum = @reduce(.Add, sum_v);
    while (i < n) : (i += 1) {
        const e4: [4]f32 = fastExp4(.{ x[i] - max_val, 0.0, 0.0, 0.0 });
        const e = e4[0];
        x[i] = e;
        sum += e;
    }

    // Pass 3: normalize
    const inv_sum: f32 = if (sum > 0.0) 1.0 / sum else 0.0;
    const inv_v: V8 = @splat(inv_sum);
    i = 0;
    while (i + 7 < n) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        x[i..][0..8].* = v * inv_v;
    }
    while (i < n) : (i += 1) {
        x[i] *= inv_sum;
    }
}

/// Vectorized in-place sigmoid: x[i] = 1 / (1 + exp(-x[i])) using `fastExp4` (0 libm `expf` calls).
pub fn sigmoidInPlace(x: []f32) void {
    const V4 = @Vector(4, f32);
    const one_v: V4 = @splat(1.0);
    var i: usize = 0;
    while (i + 3 < x.len) : (i += 4) {
        const v: V4 = x[i..][0..4].*;
        x[i..][0..4].* = one_v / (one_v + fastExp4(-v));
    }
    while (i < x.len) : (i += 1) {
        const e4: [4]f32 = fastExp4(.{ -x[i], 0.0, 0.0, 0.0 });
        x[i] = 1.0 / (1.0 + e4[0]);
    }
}

/// Branchless SIMD unpack of a GGML Q5_0 block (32 5-bit weights) into `@Vector(32, i8)`.
/// Each lane is exact `((nib | (h << 4)) - 16) ∈ [-16, +15]` for direct use with `dot32i8` (`sdot.4s`).
pub inline fn unpackQ5_0ToI8(blk: BlockQ5_0) @Vector(32, i8) {
    const qs: @Vector(16, u8) = blk.qs;
    const lo_nib: @Vector(16, u8) = qs & @as(@Vector(16, u8), @splat(0x0F));
    const hi_nib: @Vector(16, u8) = qs >> @as(@Vector(16, u3), @splat(4));
    const nibs: @Vector(32, u8) = std.simd.join(lo_nib, hi_nib);

    const qh_bytes = @shuffle(u8, @as(@Vector(4, u8), blk.qh), undefined, @Vector(32, i32){
        0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,
        3, 3, 3, 3, 3, 3, 3, 3,
    });
    const bit_masks: @Vector(32, u8) = .{
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,
    };
    const zero: @Vector(32, u8) = @splat(0);
    const sixteen: @Vector(32, u8) = @splat(16);
    const high_bit = @select(u8, (qh_bytes & bit_masks) != zero, sixteen, zero);
    const combined: @Vector(32, u8) = nibs | high_bit;
    return @bitCast(combined -% sixteen);
}

/// Single Q5_0 x Q8_0 dot product using `unpackQ5_0ToI8` + `dot32i8` (`sdot.4s`).
pub inline fn dotQ5_0Q8_0(w: [*]align(1) const BlockQ5_0, x: [*]const BlockQ8_0, n_blocks: usize) f32 {
    var sum0: f32 = 0.0;
    var sum1: f32 = 0.0;
    var b: usize = 0;
    while (b + 1 < n_blocks) : (b += 2) {
        const wb0 = w[b];
        const xb0 = x[b];
        const wb1 = w[b + 1];
        const xb1 = x[b + 1];
        const p0: f32 = @floatFromInt(dot32i8(unpackQ5_0ToI8(wb0), xb0.qs));
        const p1: f32 = @floatFromInt(dot32i8(unpackQ5_0ToI8(wb1), xb1.qs));
        sum0 = @mulAdd(f32, p0, @as(f32, @floatCast(wb0.d)) * @as(f32, @floatCast(xb0.d)), sum0);
        sum1 = @mulAdd(f32, p1, @as(f32, @floatCast(wb1.d)) * @as(f32, @floatCast(xb1.d)), sum1);
    }
    if (b < n_blocks) {
        const wb = w[b];
        const xb = x[b];
        const p: f32 = @floatFromInt(dot32i8(unpackQ5_0ToI8(wb), xb.qs));
        sum0 = @mulAdd(f32, p, @as(f32, @floatCast(wb.d)) * @as(f32, @floatCast(xb.d)), sum0);
    }
    return sum0 + sum1;
}

/// 4-weight-row x 1-token Q5_0 x Q8_0 matvec micro-kernel.
inline fn dot4x1Q5_0Q8_0(
    w0: [*]align(1) const BlockQ5_0,
    w1: [*]align(1) const BlockQ5_0,
    w2: [*]align(1) const BlockQ5_0,
    w3: [*]align(1) const BlockQ5_0,
    x0: [*]const BlockQ8_0,
    n_blocks: usize,
) @Vector(4, f32) {
    var acc: @Vector(4, f32) = @splat(0.0);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const xb = x0[b];
        const xq: @Vector(32, i8) = xb.qs;
        const xd: @Vector(4, f32) = @splat(@as(f32, @floatCast(xb.d)));
        const wb0 = w0[b];
        const wb1 = w1[b];
        const wb2 = w2[b];
        const wb3 = w3[b];
        const wd: @Vector(4, f32) = .{
            @floatCast(wb0.d),
            @floatCast(wb1.d),
            @floatCast(wb2.d),
            @floatCast(wb3.d),
        };
        const iv: @Vector(4, i32) = .{
            dot32i8(unpackQ5_0ToI8(wb0), xq),
            dot32i8(unpackQ5_0ToI8(wb1), xq),
            dot32i8(unpackQ5_0ToI8(wb2), xq),
            dot32i8(unpackQ5_0ToI8(wb3), xq),
        };
        acc = @mulAdd(@Vector(4, f32), @floatFromInt(iv), wd * xd, acc);
    }
    return acc;
}

/// 4-row register-blocked Q5_0 x Q8_0 GEMV (for Whisper decoder & tied vocab logits).
pub fn matVecQ5_0Q8_0Range(
    y_out: []f32,
    w_blocks: [*]align(1) const BlockQ5_0,
    x_q8: []const BlockQ8_0,
    in_dim: usize,
    row_start: usize,
    row_end: usize,
) void {
    std.debug.assert(in_dim % 32 == 0);
    const n_blocks = in_dim / 32;
    std.debug.assert(x_q8.len >= n_blocks);
    var r = row_start;
    while (r + 3 < row_end) : (r += 4) {
        const v: [4]f32 = dot4x1Q5_0Q8_0(
            w_blocks + r * n_blocks,
            w_blocks + (r + 1) * n_blocks,
            w_blocks + (r + 2) * n_blocks,
            w_blocks + (r + 3) * n_blocks,
            x_q8.ptr,
            n_blocks,
        );
        y_out[r] = v[0];
        y_out[r + 1] = v[1];
        y_out[r + 2] = v[2];
        y_out[r + 3] = v[3];
    }
    while (r < row_end) : (r += 1) {
        y_out[r] = dotQ5_0Q8_0(w_blocks + r * n_blocks, x_q8.ptr, n_blocks);
    }
}

/// 4-weight-row x 4-token Q5_0 GEMM micro-kernel over SoA `PackedAct4`.
/// Unpacks each `BlockQ5_0` once per 4 tokens and uses `dot32i8` (`sdot.4s`).
inline fn dot4x4Q5_0Packed4(
    w0: [*]align(1) const BlockQ5_0,
    w1: [*]align(1) const BlockQ5_0,
    w2: [*]align(1) const BlockQ5_0,
    w3: [*]align(1) const BlockQ5_0,
    x_chunk: [*]const PackedAct4,
    n_blocks: usize,
) [4]@Vector(4, f32) {
    var acc0: @Vector(4, f32) = @splat(0.0);
    var acc1: @Vector(4, f32) = @splat(0.0);
    var acc2: @Vector(4, f32) = @splat(0.0);
    var acc3: @Vector(4, f32) = @splat(0.0);

    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const xp = &x_chunk[b];
        const xd = xp.d;
        const xq0: @Vector(32, i8) = xp.qs[0];
        const xq1: @Vector(32, i8) = xp.qs[1];
        const xq2: @Vector(32, i8) = xp.qs[2];
        const xq3: @Vector(32, i8) = xp.qs[3];

        inline for (.{ w0, w1, w2, w3 }, .{ &acc0, &acc1, &acc2, &acc3 }) |wp, acc| {
            const wb = wp[b];
            const wq = unpackQ5_0ToI8(wb);
            const wd: @Vector(4, f32) = @splat(@as(f32, @floatCast(wb.d)));
            const iv: @Vector(4, i32) = .{
                dot32i8(wq, xq0),
                dot32i8(wq, xq1),
                dot32i8(wq, xq2),
                dot32i8(wq, xq3),
            };
            acc.* = @mulAdd(@Vector(4, f32), @floatFromInt(iv), wd * xd, acc.*);
        }
    }
    return .{ acc0, acc1, acc2, acc3 };
}

inline fn dot2x4Q5_0Packed4(
    w0: [*]align(1) const BlockQ5_0,
    w1: [*]align(1) const BlockQ5_0,
    x_chunk: [*]const PackedAct4,
    n_blocks: usize,
) struct { @Vector(4, f32), @Vector(4, f32) } {
    var acc0: @Vector(4, f32) = @splat(0.0);
    var acc1: @Vector(4, f32) = @splat(0.0);

    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const xp = &x_chunk[b];
        const xd = xp.d;
        const xq0: @Vector(32, i8) = xp.qs[0];
        const xq1: @Vector(32, i8) = xp.qs[1];
        const xq2: @Vector(32, i8) = xp.qs[2];
        const xq3: @Vector(32, i8) = xp.qs[3];

        const wb0 = w0[b];
        const wq0 = unpackQ5_0ToI8(wb0);
        const wd0: @Vector(4, f32) = @splat(@as(f32, @floatCast(wb0.d)));
        const iv0: @Vector(4, i32) = .{
            dot32i8(wq0, xq0),
            dot32i8(wq0, xq1),
            dot32i8(wq0, xq2),
            dot32i8(wq0, xq3),
        };
        acc0 = @mulAdd(@Vector(4, f32), @floatFromInt(iv0), wd0 * xd, acc0);

        const wb1 = w1[b];
        const wq1 = unpackQ5_0ToI8(wb1);
        const wd1: @Vector(4, f32) = @splat(@as(f32, @floatCast(wb1.d)));
        const iv1: @Vector(4, i32) = .{
            dot32i8(wq1, xq0),
            dot32i8(wq1, xq1),
            dot32i8(wq1, xq2),
            dot32i8(wq1, xq3),
        };
        acc1 = @mulAdd(@Vector(4, f32), @floatFromInt(iv1), wd1 * xd, acc1);
    }
    return .{ acc0, acc1 };
}

inline fn dot1x4Q5_0Packed4(
    w0: [*]align(1) const BlockQ5_0,
    x_chunk: [*]const PackedAct4,
    n_blocks: usize,
) @Vector(4, f32) {
    var acc0: @Vector(4, f32) = @splat(0.0);
    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const xp = &x_chunk[b];
        const wb0 = w0[b];
        const wq0 = unpackQ5_0ToI8(wb0);
        const wd0: @Vector(4, f32) = @splat(@as(f32, @floatCast(wb0.d)));
        const iv0: @Vector(4, i32) = .{
            dot32i8(wq0, xp.qs[0]),
            dot32i8(wq0, xp.qs[1]),
            dot32i8(wq0, xp.qs[2]),
            dot32i8(wq0, xp.qs[3]),
        };
        acc0 = @mulAdd(@Vector(4, f32), @floatFromInt(iv0), wd0 * xp.d, acc0);
    }
    return acc0;
}

/// 4-row x 4-token register-blocked Q5_0 x PackedAct4 GEMM using `unpackQ5_0ToI8` + `dot32i8`.
pub fn matMulQ5_0Packed4Range(
    y_out: []f32,
    y_stride: usize,
    w_blocks: [*]align(1) const BlockQ5_0,
    x_packed: []const PackedAct4,
    n_tokens: usize,
    in_dim: usize,
    row_start: usize,
    row_end: usize,
) void {
    std.debug.assert(in_dim % 32 == 0);
    const n_blocks = in_dim / 32;
    const total_chunks = (n_tokens + 3) / 4;
    var r = row_start;
    while (r + 3 < row_end) : (r += 4) {
        const w0 = w_blocks + r * n_blocks;
        const w1 = w_blocks + (r + 1) * n_blocks;
        const w2 = w_blocks + (r + 2) * n_blocks;
        const w3 = w_blocks + (r + 3) * n_blocks;
        var c: usize = 0;
        while (c < total_chunks) : (c += 1) {
            const res = dot4x4Q5_0Packed4(w0, w1, w2, w3, x_packed.ptr + c * n_blocks, n_blocks);
            const a0: [4]f32 = res[0];
            const a1: [4]f32 = res[1];
            const a2: [4]f32 = res[2];
            const a3: [4]f32 = res[3];
            const base_t = c * 4;
            if (base_t + 4 <= n_tokens) {
                inline for (0..4) |k| {
                    const dst = y_out.ptr + (base_t + k) * y_stride + r;
                    dst[0] = a0[k];
                    dst[1] = a1[k];
                    dst[2] = a2[k];
                    dst[3] = a3[k];
                }
            } else {
                inline for (0..4) |k| {
                    if (base_t + k < n_tokens) {
                        const dst = y_out.ptr + (base_t + k) * y_stride + r;
                        dst[0] = a0[k];
                        dst[1] = a1[k];
                        dst[2] = a2[k];
                        dst[3] = a3[k];
                    }
                }
            }
        }
    }
    while (r + 1 < row_end) : (r += 2) {
        const w0 = w_blocks + r * n_blocks;
        const w1 = w_blocks + (r + 1) * n_blocks;
        var c: usize = 0;
        while (c < total_chunks) : (c += 1) {
            const res = dot2x4Q5_0Packed4(w0, w1, x_packed.ptr + c * n_blocks, n_blocks);
            const a0: [4]f32 = res[0];
            const a1: [4]f32 = res[1];
            const base_t = c * 4;
            inline for (0..4) |k| {
                if (base_t + k < n_tokens) {
                    y_out[(base_t + k) * y_stride + r] = a0[k];
                    y_out[(base_t + k) * y_stride + r + 1] = a1[k];
                }
            }
        }
    }
    if (r < row_end) {
        const w0 = w_blocks + r * n_blocks;
        var c: usize = 0;
        while (c < total_chunks) : (c += 1) {
            const a0: [4]f32 = dot1x4Q5_0Packed4(w0, x_packed.ptr + c * n_blocks, n_blocks);
            const base_t = c * 4;
            inline for (0..4) |k| {
                if (base_t + k < n_tokens) y_out[(base_t + k) * y_stride + r] = a0[k];
            }
        }
    }
}

/// Dequantize a single GGML Q5_0 block (32 weights) into `out`.
/// Exact GGML Q5_0 layout: low nibbles + qh[0..15] -> out[0..16], high nibbles + qh[16..31] -> out[16..32].
pub fn dequantBlockQ5_0(blk: BlockQ5_0, out: *[32]f32) void {
    const d: f32 = @floatCast(blk.d);
    const qh: u32 = std.mem.readInt(u32, &blk.qh, .little);
    inline for (0..16) |j| {
        const xh_0: i32 = @intCast(((qh >> @intCast(j)) & 1) << 4);
        const xh_1: i32 = @intCast(((qh >> @intCast(j + 16)) & 1) << 4);
        out[j] = @as(f32, @floatFromInt((@as(i32, blk.qs[j] & 0x0F) | xh_0) - 16)) * d;
        out[j + 16] = @as(f32, @floatFromInt((@as(i32, blk.qs[j] >> 4) | xh_1) - 16)) * d;
    }
}

/// Q5_0 x F32 dot product using @Vector(8, f32) with 2 independent accumulators.
pub fn dotQ5_0F32(blocks: [*]align(1) const BlockQ5_0, x: []const f32) f32 {
    std.debug.assert(x.len % 32 == 0);
    const n_blocks = x.len / 32;
    const V8 = @Vector(8, f32);
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);

    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const blk = blocks[b];
        const d: V8 = @splat(@as(f32, @floatCast(blk.d)));
        const qh: u32 = std.mem.readInt(u32, &blk.qh, .little);
        var q_lo: [16]f32 = undefined;
        var q_hi: [16]f32 = undefined;
        inline for (0..16) |j| {
            const xh_0: i32 = @intCast(((qh >> @intCast(j)) & 1) << 4);
            const xh_1: i32 = @intCast(((qh >> @intCast(j + 16)) & 1) << 4);
            q_lo[j] = @floatFromInt((@as(i32, blk.qs[j] & 0x0F) | xh_0) - 16);
            q_hi[j] = @floatFromInt((@as(i32, blk.qs[j] >> 4) | xh_1) - 16);
        }
        const base = b * 32;
        const x0: V8 = x[base..][0..8].*;
        const x1: V8 = x[base + 8 ..][0..8].*;
        const x2: V8 = x[base + 16 ..][0..8].*;
        const x3: V8 = x[base + 24 ..][0..8].*;

        const w0: V8 = q_lo[0..8].*;
        const w1: V8 = q_lo[8..16].*;
        const w2: V8 = q_hi[0..8].*;
        const w3: V8 = q_hi[8..16].*;

        const p0 = @mulAdd(V8, w0, x0, w2 * x2);
        const p1 = @mulAdd(V8, w1, x1, w3 * x3);
        acc0 = @mulAdd(V8, p0, d, acc0);
        acc1 = @mulAdd(V8, p1, d, acc1);
    }
    return @reduce(.Add, acc0 + acc1);
}

pub fn matMulQ5_0F32Range(
    y_out: []f32,
    y_stride: usize,
    w_blocks: [*]align(1) const BlockQ5_0,
    x_mat: []const f32,
    n_tokens: usize,
    in_dim: usize,
    row_start: usize,
    row_end: usize,
) void {
    std.debug.assert(in_dim % 32 == 0);
    const n_blocks = in_dim / 32;
    var r = row_start;
    while (r < row_end) : (r += 1) {
        const w = w_blocks + r * n_blocks;
        for (0..n_tokens) |t| {
            y_out[t * y_stride + r] = dotQ5_0F32(w, x_mat[t * in_dim ..][0..in_dim]);
        }
    }
}

/// F16 x F32 dot product using @Vector(8, f16) -> @Vector(8, f32) with 2 independent accumulators + scalar tail.
pub fn dotF16F32(w: [*]align(1) const f16, x: []const f32) f32 {
    const V8f = @Vector(8, f32);
    const V8h = @Vector(8, f16);
    var acc0: V8f = @splat(0.0);
    var acc1: V8f = @splat(0.0);
    var i: usize = 0;
    while (i + 15 < x.len) : (i += 16) {
        const h0: V8h = @as(*align(1) const V8h, @ptrCast(w + i)).*;
        const h1: V8h = @as(*align(1) const V8h, @ptrCast(w + i + 8)).*;
        const w0: V8f = @floatCast(h0);
        const w1: V8f = @floatCast(h1);
        const x0: V8f = x[i..][0..8].*;
        const x1: V8f = x[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8f, w0, x0, acc0);
        acc1 = @mulAdd(V8f, w1, x1, acc1);
    }
    while (i + 7 < x.len) : (i += 8) {
        const h0: V8h = @as(*align(1) const V8h, @ptrCast(w + i)).*;
        const w0: V8f = @floatCast(h0);
        const x0: V8f = x[i..][0..8].*;
        acc0 = @mulAdd(V8f, w0, x0, acc0);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < x.len) : (i += 1) {
        sum = @mulAdd(f32, @as(f32, @floatCast(w[i])), x[i], sum);
    }
    return sum;
}

pub fn matMulF16F32Range(
    y_out: []f32,
    y_stride: usize,
    w_mat: [*]align(1) const f16,
    x_mat: []const f32,
    n_tokens: usize,
    in_dim: usize,
    row_start: usize,
    row_end: usize,
) void {
    var r = row_start;
    while (r < row_end) : (r += 1) {
        const w = w_mat + r * in_dim;
        for (0..n_tokens) |t| {
            y_out[t * y_stride + r] = dotF16F32(w, x_mat[t * in_dim ..][0..in_dim]);
        }
    }
}

/// Tanh-approximated GELU in-place: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
/// Uses branchless `geluTanh4` (`fastExp4`, 0 libm `expf` calls) + scalar tail (matching ggml_gelu).
pub fn geluApproxTanhInPlace(x: []f32) void {
    var i: usize = 0;
    while (i + 7 < x.len) : (i += 8) {
        x[i..][0..4].* = geluTanh4(x[i..][0..4].*);
        x[i + 4 ..][0..4].* = geluTanh4(x[i + 4 ..][0..4].*);
    }
    while (i + 3 < x.len) : (i += 4) {
        x[i..][0..4].* = geluTanh4(x[i..][0..4].*);
    }
    while (i < x.len) : (i += 1) {
        x[i] = geluTanh(x[i]);
    }
}

/// Vectorized in-place bias addition: y[i] += bias[i]
pub fn addBiasInPlace(y: []f32, bias: []const f32) void {
    std.debug.assert(y.len == bias.len);
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 7 < y.len) : (i += 8) {
        const yv: V8 = y[i..][0..8].*;
        const bv: V8 = bias[i..][0..8].*;
        y[i..][0..8].* = yv + bv;
    }
    while (i < y.len) : (i += 1) {
        y[i] += bias[i];
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

test "layerNorm zero-mean unit-var and affine (len 13 and 192)" {
    // Non-multiple-of-8 length = 13
    {
        var x: [13]f32 = undefined;
        var gamma: [13]f32 = undefined;
        var beta: [13]f32 = undefined;
        var out: [13]f32 = undefined;
        for (0..13) |i| {
            x[i] = @as(f32, @floatFromInt(i)) * 2.5 - 10.0;
            gamma[i] = 1.0;
            beta[i] = 0.0;
        }
        layerNorm(&out, &x, &gamma, &beta, 1e-5);
        var mean: f32 = 0.0;
        for (out) |v| mean += v;
        mean /= 13.0;
        var variance: f32 = 0.0;
        for (out) |v| variance += (v - mean) * (v - mean);
        variance /= 13.0;
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), mean, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), variance, 1e-4);

        // With affine gamma=2, beta=3
        for (0..13) |i| {
            gamma[i] = 2.0;
            beta[i] = 3.0;
        }
        var out2: [13]f32 = undefined;
        layerNorm(&out2, &x, &gamma, &beta, 1e-5);
        for (0..13) |i| {
            try std.testing.expectApproxEqAbs(out[i] * 2.0 + 3.0, out2[i], 1e-5);
        }
    }

    // Multiple-of-8 length = 192
    {
        var x: [192]f32 = undefined;
        var gamma: [192]f32 = undefined;
        var beta: [192]f32 = undefined;
        var out: [192]f32 = undefined;
        for (0..192) |i| {
            x[i] = @as(f32, @floatFromInt(i)) * 0.1 - 9.5;
            gamma[i] = 1.0;
            beta[i] = 0.0;
        }
        layerNorm(&out, &x, &gamma, &beta, 1e-5);
        var mean: f32 = 0.0;
        for (out) |v| mean += v;
        mean /= 192.0;
        var variance: f32 = 0.0;
        for (out) |v| variance += (v - mean) * (v - mean);
        variance /= 192.0;
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), mean, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), variance, 1e-4);
    }
}

test "geluExactInPlace known values and SIMD+tail lengths" {
    // Exact reference values: 0.5 * x * (1 + erf(x / sqrt(2)))
    // x = -2: -0.045500263896
    // x = -1: -0.158655253931
    // x =  0:  0.0
    // x =  1:  0.841344746069
    // x =  2:  1.954499736104
    const expected = [_]f32{
        -0.045500264,
        -0.15865525,
        0.0,
        0.84134475,
        1.9544997,
    };

    // Test both SIMD lane (indices 0..7) and scalar tail (indices 8..12) with len=13
    var buf: [13]f32 = .{
        -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, 1.0, 2.0,
        -2.0, -1.0, 0.0, 1.0, 2.0,
    };
    geluExactInPlace(&buf);
    for (0..5) |i| {
        try std.testing.expectApproxEqAbs(expected[i], buf[i], 1e-5);
        try std.testing.expectApproxEqAbs(expected[i], buf[8 + i], 1e-5);
    }

    // Also test len = 192
    var buf192: [192]f32 = undefined;
    for (0..192) |i| {
        buf192[i] = switch (i % 5) {
            0 => -2.0,
            1 => -1.0,
            2 => 0.0,
            3 => 1.0,
            else => 2.0,
        };
    }
    geluExactInPlace(&buf192);
    for (0..192) |i| {
        try std.testing.expectApproxEqAbs(expected[i % 5], buf192[i], 1e-5);
    }
}

test "softmaxInPlace sums to 1.0 with large shift +1000.0 (len 13 and 192)" {
    // len = 13 with +1000.0 shift
    {
        var x: [13]f32 = undefined;
        var x_shifted: [13]f32 = undefined;
        for (0..13) |i| {
            const v = @as(f32, @floatFromInt(i)) * 0.3 - 1.5;
            x[i] = v;
            x_shifted[i] = v + 1000.0;
        }
        softmaxInPlace(&x);
        softmaxInPlace(&x_shifted);

        var sum: f32 = 0.0;
        var sum_shifted: f32 = 0.0;
        for (0..13) |i| {
            try std.testing.expect(x_shifted[i] >= 0.0 and x_shifted[i] <= 1.0);
            try std.testing.expectApproxEqAbs(x[i], x_shifted[i], 1e-5);
            sum += x[i];
            sum_shifted += x_shifted[i];
        }
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_shifted, 1e-5);
    }

    // len = 192 with +1000.0 shift
    {
        var x: [192]f32 = undefined;
        for (0..192) |i| {
            x[i] = @as(f32, @floatFromInt(i % 17)) * 0.25 + 1000.0;
        }
        softmaxInPlace(&x);
        var sum: f32 = 0.0;
        for (x) |v| {
            try std.testing.expect(!std.math.isNan(v));
            try std.testing.expect(v > 0.0 and v < 1.0);
            sum += v;
        }
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    }
}

test "sigmoidInPlace known values and SIMD+tail lengths" {
    var x: [13]f32 = .{ -2.0, -1.0, 0.0, 1.0, 2.0, 0.0, 1.0, -1.0, -2.0, -1.0, 0.0, 1.0, 2.0 };
    sigmoidInPlace(&x);
    const expected = [_]f32{
        1.0 / (1.0 + @exp(@as(f32, 2.0))),
        1.0 / (1.0 + @exp(@as(f32, 1.0))),
        0.5,
        1.0 / (1.0 + @exp(@as(f32, -1.0))),
        1.0 / (1.0 + @exp(@as(f32, -2.0))),
    };
    for (0..5) |i| {
        try std.testing.expectApproxEqAbs(expected[i], x[i], 1e-6);
        try std.testing.expectApproxEqAbs(expected[i], x[8 + i], 1e-6);
    }

    var x192: [192]f32 = undefined;
    for (0..192) |i| x192[i] = 0.0;
    sigmoidInPlace(&x192);
    for (x192) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.5), v, 1e-6);
}

test "addBiasInPlace (len 13 and 192)" {
    {
        var y: [13]f32 = undefined;
        var bias: [13]f32 = undefined;
        for (0..13) |i| {
            y[i] = @as(f32, @floatFromInt(i));
            bias[i] = @as(f32, @floatFromInt(i)) * 0.5 + 1.0;
        }
        addBiasInPlace(&y, &bias);
        for (0..13) |i| {
            const expected = @as(f32, @floatFromInt(i)) * 1.5 + 1.0;
            try std.testing.expectApproxEqAbs(expected, y[i], 1e-6);
        }
    }
    {
        var y: [192]f32 = undefined;
        var bias: [192]f32 = undefined;
        for (0..192) |i| {
            y[i] = @as(f32, @floatFromInt(i));
            bias[i] = -0.25;
        }
        addBiasInPlace(&y, &bias);
        for (0..192) |i| {
            try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(i)) - 0.25, y[i], 1e-6);
        }
    }
}

test "dequantBlockQ5_0 and dotQ5_0F32: all 32 positions including -16 and +15" {
    // Construct a block where element i has 5-bit unsigned value i (0..31), so signed value is i - 16 (-16..+15).
    var blk = BlockQ5_0{
        .d = @floatCast(@as(f32, 0.25)),
        .qh = .{ 0, 0, 0, 0 },
        .qs = @splat(0),
    };
    var qh_u32: u32 = 0;
    for (0..16) |j| {
        const v0: u32 = @intCast(j); // 0..15 -> -16..-1
        const v1: u32 = @intCast(j + 16); // 16..31 -> 0..+15
        blk.qs[j] = @intCast((v0 & 0x0F) | ((v1 & 0x0F) << 4));
        if ((v0 & 0x10) != 0) qh_u32 |= (@as(u32, 1) << @intCast(j));
        if ((v1 & 0x10) != 0) qh_u32 |= (@as(u32, 1) << @intCast(j + 16));
    }
    std.mem.writeInt(u32, &blk.qh, qh_u32, .little);

    var out: [32]f32 = undefined;
    dequantBlockQ5_0(blk, &out);
    for (0..32) |i| {
        const expected = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 16)) * 0.25;
        try std.testing.expectApproxEqAbs(expected, out[i], 1e-6);
    }

    // Verify dotQ5_0F32 across 2 blocks against dequantized dotF32
    const blocks = [2]BlockQ5_0{ blk, blk };
    var x: [64]f32 = undefined;
    var ref_w: [64]f32 = undefined;
    for (0..32) |i| {
        ref_w[i] = out[i];
        ref_w[i + 32] = out[i];
    }
    for (0..64) |i| {
        x[i] = @as(f32, @floatFromInt(i)) * 0.1 - 3.0;
    }
    const got = dotQ5_0F32(&blocks, &x);
    const expected_dot = dotF32(&ref_w, &x);
    try std.testing.expectApproxEqAbs(expected_dot, got, 1e-4);

    // Verify matMulQ5_0F32Range
    var y: [4]f32 = @splat(0.0);
    matMulQ5_0F32Range(&y, 2, &blocks, &x, 1, 64, 0, 1);
    try std.testing.expectApproxEqAbs(expected_dot, y[0], 1e-4);
}

test "dotF16F32 and matMulF16F32Range parity" {
    // Non-multiple-of-16 length = 37 (exercises 16-wide, 8-wide, and scalar tail)
    var w_f16: [37]f16 = undefined;
    var w_f32: [37]f32 = undefined;
    var x: [37]f32 = undefined;
    for (0..37) |i| {
        const v: f32 = @as(f32, @floatFromInt(i)) * 0.125 - 2.0;
        w_f16[i] = @floatCast(v);
        w_f32[i] = @floatCast(w_f16[i]);
        x[i] = @as(f32, @floatFromInt(37 - i)) * 0.05 - 0.5;
    }
    const got = dotF16F32(&w_f16, &x);
    const expected = dotF32(&w_f32, &x);
    try std.testing.expectApproxEqAbs(expected, got, 1e-4);

    var y: [2]f32 = .{ 0.0, 0.0 };
    matMulF16F32Range(&y, 1, &w_f16, &x, 1, 37, 0, 1);
    try std.testing.expectApproxEqAbs(expected, y[0], 1e-4);
}

test "geluApproxTanhInPlace at {-2, -1, 0, 1, 2} (SIMD + scalar tail)" {
    const inputs = [_]f32{ -2.0, -1.0, 0.0, 1.0, 2.0 };
    var expected: [5]f32 = undefined;
    for (0..5) |i| expected[i] = geluTanh(inputs[i]);

    // len = 13 exercises both @Vector(8, f32) lane and scalar tail
    var buf: [13]f32 = .{
        -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, 1.0, 2.0,
        -2.0, -1.0, 0.0, 1.0, 2.0,
    };
    geluApproxTanhInPlace(&buf);
    for (0..5) |i| {
        try std.testing.expectApproxEqAbs(expected[i], buf[i], 1e-5);
        try std.testing.expectApproxEqAbs(expected[i], buf[8 + i], 1e-5);
    }
}

test "dequantBlockQ5_0 golden block-0 (encoder.blocks.0.attn.out.weight)" {
    const exps = [8]i32{ 6, -3, 12, -10, 6, 14, 0, 4 };
    const golden = [8]f32{ 0.00490379, -0.0024519, 0.00980759, -0.00817299, 0.00490379, 0.01144218, 0.0, 0.0032692 };

    var blk = BlockQ5_0{
        .d = @as(f16, 0.0008172988891601562),
        .qh = .{ 0x00, 0xf1, 0x2c, 0x18 },
        .qs = @splat(0),
    };
    var qh_lo: u8 = 0;
    for (0..8) |j| {
        const u: u32 = @intCast(exps[j] + 16);
        blk.qs[j] = @intCast(u & 0x0F);
        if (((u >> 4) & 1) != 0) qh_lo |= (@as(u8, 1) << @intCast(j));
    }
    blk.qh[0] = qh_lo;

    var out: [32]f32 = undefined;
    dequantBlockQ5_0(blk, &out);
    for (0..8) |j| {
        try std.testing.expectApproxEqAbs(golden[j], out[j], 1e-7);
    }
}

test "unpackQ5_0ToI8 bit-exact parity with dequantBlockQ5_0 across all 32 lanes" {
    var blk = BlockQ5_0{
        .d = @floatCast(@as(f32, 1.0)),
        .qh = .{ 0, 0, 0, 0 },
        .qs = @splat(0),
    };
    var qh_u32: u32 = 0;
    for (0..16) |j| {
        const v0: u32 = @intCast(j); // 0..15 -> -16..-1
        const v1: u32 = @intCast(j + 16); // 16..31 -> 0..+15
        blk.qs[j] = @intCast((v0 & 0x0F) | ((v1 & 0x0F) << 4));
        if ((v0 & 0x10) != 0) qh_u32 |= (@as(u32, 1) << @intCast(j));
        if ((v1 & 0x10) != 0) qh_u32 |= (@as(u32, 1) << @intCast(j + 16));
    }
    std.mem.writeInt(u32, &blk.qh, qh_u32, .little);

    var deq: [32]f32 = undefined;
    dequantBlockQ5_0(blk, &deq);
    const unpacked: [32]i8 = unpackQ5_0ToI8(blk);
    for (0..32) |i| {
        try std.testing.expectEqual(@as(i8, @intCast(@as(i32, @intCast(i)) - 16)), unpacked[i]);
        try std.testing.expectEqual(@as(f32, @floatFromInt(unpacked[i])), deq[i]);
    }
}

test "matMulQ5_0Packed4Range and matVecQ5_0Q8_0Range parity with matMulQ5_0F32Range" {
    const n_rows: usize = 7; // exercises 4-row + 2-row + 1-row tails
    const n_tokens: usize = 5; // exercises full 4-token chunk + 1-token tail
    const in_dim: usize = 64;
    const n_blocks = in_dim / 32;

    var w_blocks: [n_rows * n_blocks]BlockQ5_0 = undefined;
    for (0..n_rows) |r| {
        for (0..n_blocks) |b| {
            var blk = BlockQ5_0{
                .d = @floatCast(@as(f32, 0.05) + @as(f32, @floatFromInt(r * n_blocks + b)) * 0.01),
                .qh = .{ 0, 0, 0, 0 },
                .qs = @splat(0),
            };
            var qh_u32: u32 = 0;
            for (0..16) |j| {
                const v0: u32 = @intCast((r * 7 + b * 13 + j * 3) % 32);
                const v1: u32 = @intCast((r * 11 + b * 5 + j * 7 + 16) % 32);
                blk.qs[j] = @intCast((v0 & 0x0F) | ((v1 & 0x0F) << 4));
                if ((v0 & 0x10) != 0) qh_u32 |= (@as(u32, 1) << @intCast(j));
                if ((v1 & 0x10) != 0) qh_u32 |= (@as(u32, 1) << @intCast(j + 16));
            }
            std.mem.writeInt(u32, &blk.qh, qh_u32, .little);
            w_blocks[r * n_blocks + b] = blk;
        }
    }

    var x_f32: [n_tokens * in_dim]f32 = undefined;
    for (0..n_tokens) |t| {
        for (0..in_dim) |k| {
            x_f32[t * in_dim + k] = @sin(@as(f32, @floatFromInt(t * in_dim + k)) * 0.17 + 0.3);
        }
    }

    var y_ref: [n_tokens * n_rows]f32 = @splat(0.0);
    matMulQ5_0F32Range(&y_ref, n_rows, &w_blocks, &x_f32, n_tokens, in_dim, 0, n_rows);

    // Packed4 GEMM
    var x_packed: [((n_tokens + 3) / 4) * n_blocks]PackedAct4 = undefined;
    quantizeMatrixPacked4(&x_f32, &x_packed, n_tokens, in_dim);
    var y_packed: [n_tokens * n_rows]f32 = @splat(0.0);
    matMulQ5_0Packed4Range(&y_packed, n_rows, &w_blocks, &x_packed, n_tokens, in_dim, 0, n_rows);

    const cos_packed = dotF32(&y_ref, &y_packed) / (@sqrt(dotF32(&y_ref, &y_ref)) * @sqrt(dotF32(&y_packed, &y_packed)));
    try std.testing.expect(cos_packed >= 0.9995);

    // Q8_0 GEMV (token 0)
    var x_q8: [n_blocks]BlockQ8_0 = undefined;
    quantizeRowQ8_0(x_f32[0..in_dim], &x_q8);
    var y_vec: [n_rows]f32 = @splat(0.0);
    matVecQ5_0Q8_0Range(&y_vec, &w_blocks, &x_q8, in_dim, 0, n_rows);

    const y_ref0 = y_ref[0..n_rows];
    const cos_vec = dotF32(y_ref0, &y_vec) / (@sqrt(dotF32(y_ref0, y_ref0)) * @sqrt(dotF32(&y_vec, &y_vec)));
    try std.testing.expect(cos_vec >= 0.9995);
}

test "fastExp4 matches @exp across [-20.0, 20.0] with rel_err < 1e-4" {
    var x: f32 = -20.0;
    while (x <= 20.0) : (x += 0.25) {
        const v: @Vector(4, f32) = .{ x, x + 0.0625, x + 0.125, x + 0.1875 };
        const got: [4]f32 = fastExp4(v);
        const ref: [4]f32 = @as(@Vector(4, f32), @exp(v));
        for (0..4) |k| {
            const rel_err = @abs(got[k] - ref[k]) / ref[k];
            try std.testing.expect(rel_err < 1e-4);
        }
    }
}

test "siluInPlace matches x / (1 + exp(-x)) within 1e-4 including non-multiple-of-4 tail" {
    var buf = [_]f32{ -2.0, -1.0, 0.0, 1.0, 2.0, -3.5, -0.25, 0.25, 3.5, -5.0, 5.0, -0.5, 1.5 };
    var expected: [buf.len]f32 = undefined;
    for (buf, 0..) |v, idx| {
        expected[idx] = v / (1.0 + @exp(-v));
    }

    siluInPlace(&buf);

    for (buf, expected) |got, exp| {
        try std.testing.expectApproxEqAbs(exp, got, 1e-4);
    }
}

/// 2D convolution over CHW f32 tensors with OIHW weights, optional per-channel bias,
/// and optional exact GELU activation.
/// - Input:  `[in_c, in_h, in_w]`
/// - Output: `[out_c, out_h, out_w]` where
///   `out_h = (in_h + 2 * pad_h - k_h) / stride_h + 1`,
///   `out_w = (in_w + 2 * pad_w - k_w) / stride_w + 1`.
/// - Weight: `[out_c, in_c, k_h, k_w]`
/// - Bias:   optional `[out_c]`
pub fn conv2dF32(
    out: []f32,
    in: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    out_c: usize,
    k_h: usize,
    k_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    apply_gelu: bool,
) void {
    conv2dF32Range(out, in, weight, bias, in_c, in_h, in_w, k_h, k_w, stride_h, stride_w, pad_h, pad_w, apply_gelu, 0, out_c);
}

/// Multi-threaded 2D convolution over `out_c` tiles (16 output channels per tile,
/// dynamic atomic stealing across `pool`). Falls back to single-threaded `conv2dF32`
/// when `pool == null`, `n_workers == 0`, or `out_c <= 16`.
pub fn conv2dF32Parallel(
    pool: ?*ThreadPool,
    out: []f32,
    in: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    out_c: usize,
    k_h: usize,
    k_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    apply_gelu: bool,
) void {
    const tile: usize = 16;
    if (pool) |p| {
        if (p.n_workers > 0 and out_c > tile) {
            const Ctx = struct {
                out: []f32,
                in: []const f32,
                weight: []const f32,
                bias: ?[]const f32,
                in_c: usize,
                in_h: usize,
                in_w: usize,
                out_c: usize,
                k_h: usize,
                k_w: usize,
                stride_h: usize,
                stride_w: usize,
                pad_h: usize,
                pad_w: usize,
                apply_gelu: bool,
                next_oc: std.atomic.Value(usize),
            };
            var ctx = Ctx{
                .out = out,
                .in = in,
                .weight = weight,
                .bias = bias,
                .in_c = in_c,
                .in_h = in_h,
                .in_w = in_w,
                .out_c = out_c,
                .k_h = k_h,
                .k_w = k_w,
                .stride_h = stride_h,
                .stride_w = stride_w,
                .pad_h = pad_h,
                .pad_w = pad_w,
                .apply_gelu = apply_gelu,
                .next_oc = std.atomic.Value(usize).init(0),
            };
            const worker = struct {
                fn run(raw: *const anyopaque, _: usize, _: usize) void {
                    const c: *Ctx = @ptrCast(@alignCast(@constCast(raw)));
                    while (true) {
                        const oc_start = c.next_oc.fetchAdd(tile, .monotonic);
                        if (oc_start >= c.out_c) break;
                        const oc_end = @min(oc_start + tile, c.out_c);
                        conv2dF32Range(
                            c.out,
                            c.in,
                            c.weight,
                            c.bias,
                            c.in_c,
                            c.in_h,
                            c.in_w,
                            c.k_h,
                            c.k_w,
                            c.stride_h,
                            c.stride_w,
                            c.pad_h,
                            c.pad_w,
                            c.apply_gelu,
                            oc_start,
                            oc_end,
                        );
                    }
                }
            }.run;
            p.dispatch(worker, &ctx);
            return;
        }
    }
    conv2dF32Range(out, in, weight, bias, in_c, in_h, in_w, k_h, k_w, stride_h, stride_w, pad_h, pad_w, apply_gelu, 0, out_c);
}

fn conv2dF32Range(
    out: []f32,
    in: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    k_h: usize,
    k_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    apply_gelu: bool,
    oc_start: usize,
    oc_end: usize,
) void {
    std.debug.assert(stride_h > 0 and stride_w > 0);
    std.debug.assert(in_h + 2 * pad_h >= k_h);
    std.debug.assert(in_w + 2 * pad_w >= k_w);

    const out_h = (in_h + 2 * pad_h - k_h) / stride_h + 1;
    const out_w = (in_w + 2 * pad_w - k_w) / stride_w + 1;
    const out_plane_size = out_h * out_w;
    const in_plane_size = in_h * in_w;
    const V8 = @Vector(8, f32);
    const V4 = @Vector(4, f32);

    for (oc_start..oc_end) |oc| {
        const out_plane = out[oc * out_plane_size .. (oc + 1) * out_plane_size];
        const b_val: f32 = if (bias) |b| b[oc] else 0.0;
        @memset(out_plane, b_val);

        for (0..in_c) |ic| {
            const in_plane = in[ic * in_plane_size .. (ic + 1) * in_plane_size];
            const w_ic_base = (oc * in_c + ic) * k_h * k_w;

            for (0..out_h) |oh| {
                const out_row = out_plane[oh * out_w .. (oh + 1) * out_w];
                const h_base = oh * stride_h;

                for (0..k_h) |kh| {
                    const ih_padded = h_base + kh;
                    if (ih_padded < pad_h or ih_padded >= in_h + pad_h) continue;
                    const ih = ih_padded - pad_h;
                    const in_row = in_plane[ih * in_w .. (ih + 1) * in_w];
                    const w_kh_base = w_ic_base + kh * k_w;

                    for (0..k_w) |kw| {
                        const ow_start: usize = if (kw >= pad_w) 0 else (pad_w - kw + stride_w - 1) / stride_w;
                        const ow_end: usize = if (in_w + pad_w <= kw) 0 else @min(out_w, (in_w + pad_w - kw + stride_w - 1) / stride_w);
                        if (ow_start >= ow_end) continue;

                        const w_val = weight[w_kh_base + kw];
                        var ow = ow_start;
                        var iw = ow * stride_w + kw - pad_w;

                        if (stride_w == 1) {
                            const wv8: V8 = @splat(w_val);
                            while (ow + 8 <= ow_end) : ({
                                ow += 8;
                                iw += 8;
                            }) {
                                const inv: V8 = in_row[iw..][0..8].*;
                                const outv: V8 = out_row[ow..][0..8].*;
                                out_row[ow..][0..8].* = @mulAdd(V8, inv, wv8, outv);
                            }
                            const wv4: V4 = @splat(w_val);
                            while (ow + 4 <= ow_end) : ({
                                ow += 4;
                                iw += 4;
                            }) {
                                const inv: V4 = in_row[iw..][0..4].*;
                                const outv: V4 = out_row[ow..][0..4].*;
                                out_row[ow..][0..4].* = @mulAdd(V4, inv, wv4, outv);
                            }
                            while (ow < ow_end) : ({
                                ow += 1;
                                iw += 1;
                            }) {
                                out_row[ow] = @mulAdd(f32, in_row[iw], w_val, out_row[ow]);
                            }
                        } else if (stride_w == 2) {
                            const wv8: V8 = @splat(w_val);
                            while (ow + 8 <= ow_end and iw + 16 <= in_w) : ({
                                ow += 8;
                                iw += 16;
                            }) {
                                const chunk: @Vector(16, f32) = in_row[iw..][0..16].*;
                                const inv: V8 = @shuffle(f32, chunk, undefined, [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 });
                                const outv: V8 = out_row[ow..][0..8].*;
                                out_row[ow..][0..8].* = @mulAdd(V8, inv, wv8, outv);
                            }
                            const wv4: V4 = @splat(w_val);
                            while (ow + 4 <= ow_end and iw + 8 <= in_w) : ({
                                ow += 4;
                                iw += 8;
                            }) {
                                const chunk: V8 = in_row[iw..][0..8].*;
                                const inv: V4 = @shuffle(f32, chunk, undefined, [4]i32{ 0, 2, 4, 6 });
                                const outv: V4 = out_row[ow..][0..4].*;
                                out_row[ow..][0..4].* = @mulAdd(V4, inv, wv4, outv);
                            }
                            while (ow < ow_end) : ({
                                ow += 1;
                                iw += 2;
                            }) {
                                out_row[ow] = @mulAdd(f32, in_row[iw], w_val, out_row[ow]);
                            }
                        } else {
                            while (ow < ow_end) : ({
                                ow += 1;
                                iw += stride_w;
                            }) {
                                out_row[ow] = @mulAdd(f32, in_row[iw], w_val, out_row[ow]);
                            }
                        }
                    }
                }
            }
        }

        if (apply_gelu) {
            geluExactInPlace(out_plane);
        }
    }
}

test "conv2dF32 matches naive reference with stride=2, pad=1, bias, and GELU" {
    const in_c: usize = 3;
    const in_h: usize = 9;
    const in_w: usize = 25; // exercises V8 (stride=2), V4, and scalar tail
    const out_c: usize = 4;
    const k_h: usize = 3;
    const k_w: usize = 3;
    const stride_h: usize = 2;
    const stride_w: usize = 2;
    const pad_h: usize = 1;
    const pad_w: usize = 1;
    const out_h = (in_h + 2 * pad_h - k_h) / stride_h + 1;
    const out_w = (in_w + 2 * pad_w - k_w) / stride_w + 1;

    var in: [in_c * in_h * in_w]f32 = undefined;
    for (&in, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13 + 0.25);
    }

    var weight: [out_c * in_c * k_h * k_w]f32 = undefined;
    for (&weight, 0..) |*v, i| {
        v.* = @cos(@as(f32, @floatFromInt(i)) * 0.21 - 0.4) * 0.3;
    }

    const bias = [out_c]f32{ -0.2, 0.15, 0.0, 0.35 };

    var out: [out_c * out_h * out_w]f32 = undefined;
    conv2dF32(&out, &in, &weight, &bias, in_c, in_h, in_w, out_c, k_h, k_w, stride_h, stride_w, pad_h, pad_w, true);

    var ref: [out_c * out_h * out_w]f32 = undefined;
    for (0..out_c) |oc| {
        for (0..out_h) |oh| {
            for (0..out_w) |ow| {
                var acc: f32 = bias[oc];
                for (0..in_c) |ic| {
                    for (0..k_h) |kh| {
                        const ih_s: isize = @as(isize, @intCast(oh * stride_h + kh)) - @as(isize, @intCast(pad_h));
                        if (ih_s < 0 or ih_s >= @as(isize, @intCast(in_h))) continue;
                        const ih: usize = @intCast(ih_s);
                        for (0..k_w) |kw| {
                            const iw_s: isize = @as(isize, @intCast(ow * stride_w + kw)) - @as(isize, @intCast(pad_w));
                            if (iw_s < 0 or iw_s >= @as(isize, @intCast(in_w))) continue;
                            const iw: usize = @intCast(iw_s);
                            const x_val = in[(ic * in_h + ih) * in_w + iw];
                            const w_val = weight[((oc * in_c + ic) * k_h + kh) * k_w + kw];
                            acc += x_val * w_val;
                        }
                    }
                }
                var tmp = [1]f32{acc};
                geluExactInPlace(&tmp);
                ref[(oc * out_h + oh) * out_w + ow] = tmp[0];
            }
        }
    }

    var max_abs_diff: f32 = 0.0;
    for (out, ref) |g, r| {
        const diff = @abs(g - r);
        if (diff > max_abs_diff) max_abs_diff = diff;
    }
    try std.testing.expect(max_abs_diff < 1e-5);
}
