const std = @import("std");
const gguf = @import("gguf.zig");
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
