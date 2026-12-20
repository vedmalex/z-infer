const std = @import("std");

const Allocator = std.mem.Allocator;

pub const kDims: usize = 256;

pub const Hit = struct {
    row: usize,
    score: f32,
};

pub const ResolvedHit = struct {
    row: usize,
    score: f32,
    entry_id: u64,
    key_slp1: []u8,
    key_iast: []u8,

    pub fn deinit(self: *ResolvedHit, allocator: Allocator) void {
        allocator.free(self.key_slp1);
        allocator.free(self.key_iast);
    }
};

pub const NpyDtype = enum { f16, i8 };

pub const NpyHeader = struct {
    data_offset: usize,
    rows: usize,
    cols: usize,
    dtype: NpyDtype = .f16,
};

pub const SemanticIndexError = error{
    InvalidNpyMagic,
    UnsupportedNpyVersion,
    UnsupportedDtype,
    InvalidNpyShape,
    BufferTooSmall,
    InvalidTopK,
};

/// Parse a NumPy `.npy` v1.0/v2.0 header for a 2D little-endian float16 (`<f2`) array.
pub fn parseNpyHeader(bytes: []const u8) SemanticIndexError!NpyHeader {
    if (bytes.len < 10) return error.BufferTooSmall;
    if (!std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.InvalidNpyMagic;

    const major = bytes[6];
    const minor = bytes[7];
    _ = minor;

    var header_len: usize = 0;
    var header_start: usize = 0;
    if (major == 1) {
        header_len = std.mem.readInt(u16, bytes[8..10], .little);
        header_start = 10;
    } else if (major == 2) {
        if (bytes.len < 12) return error.BufferTooSmall;
        header_len = std.mem.readInt(u32, bytes[8..12], .little);
        header_start = 12;
    } else {
        return error.UnsupportedNpyVersion;
    }

    const data_offset = header_start + header_len;
    if (data_offset > bytes.len) return error.BufferTooSmall;
    const header_text = bytes[header_start..data_offset];

    const dtype: NpyDtype = if (std.mem.indexOf(u8, header_text, "'<f2'") != null or
        std.mem.indexOf(u8, header_text, "\"<f2\"") != null)
        .f16
    else if (std.mem.indexOf(u8, header_text, "'|i1'") != null or
        std.mem.indexOf(u8, header_text, "\"|i1\"") != null)
        .i8
    else
        return error.UnsupportedDtype;

    const shape_key = std.mem.indexOf(u8, header_text, "'shape'") orelse
        std.mem.indexOf(u8, header_text, "\"shape\"") orelse
        return error.InvalidNpyShape;
    const open_paren = std.mem.indexOfScalarPos(u8, header_text, shape_key, '(') orelse return error.InvalidNpyShape;
    const close_paren = std.mem.indexOfScalarPos(u8, header_text, open_paren, ')') orelse return error.InvalidNpyShape;
    const shape_body = header_text[open_paren + 1 .. close_paren];

    var it = std.mem.tokenizeAny(u8, shape_body, ", \t\r\n");
    const rows_str = it.next() orelse return error.InvalidNpyShape;
    const cols_str = it.next() orelse return error.InvalidNpyShape;
    if (it.next() != null) return error.InvalidNpyShape;

    const rows = std.fmt.parseInt(usize, rows_str, 10) catch return error.InvalidNpyShape;
    const cols = std.fmt.parseInt(usize, cols_str, 10) catch return error.InvalidNpyShape;
    if (cols != kDims) return error.InvalidNpyShape;

    const elem_size: usize = switch (dtype) {
        .f16 => @sizeOf(f16),
        .i8 => @sizeOf(i8),
    };
    const required_bytes = rows * cols * elem_size;
    if (data_offset + required_bytes > bytes.len) return error.BufferTooSmall;

    return .{
        .data_offset = data_offset,
        .rows = rows,
        .cols = cols,
        .dtype = dtype,
    };
}

/// Compute dot product of a normalized 256d f32 query against a 256d f16 row using
/// direct 8-wide SIMD f16->f32 widening (`fcvtl`/`fcvtl2` on ARM64 NEON) and
/// 4-accumulator fused multiply-add (`@mulAdd` -> `fmla.4s`) pipelining.
/// Safe on arbitrary alignment (ARM64 `ldp q, q` has zero unaligned penalty; standard
/// NumPy `.npy` headers pad `data_offset` to 64-byte alignment and each 256d f16 row
/// is 512 bytes).
inline fn dotF32F16(query: *const [kDims]f32, row_bytes: [*]const u8) f32 {
    const V8h = @Vector(8, f16);
    const V8f = @Vector(8, f32);
    var acc0: V8f = @splat(0.0);
    var acc1: V8f = @splat(0.0);
    var acc2: V8f = @splat(0.0);
    var acc3: V8f = @splat(0.0);
    var i: usize = 0;
    while (i < kDims) : (i += 32) {
        const q0: V8f = query[i .. i + 8][0..8].*;
        const q1: V8f = query[i + 8 .. i + 16][0..8].*;
        const q2: V8f = query[i + 16 .. i + 24][0..8].*;
        const q3: V8f = query[i + 24 .. i + 32][0..8].*;

        const r0: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(row_bytes + i * 2)).*);
        const r1: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(row_bytes + (i + 8) * 2)).*);
        const r2: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(row_bytes + (i + 16) * 2)).*);
        const r3: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(row_bytes + (i + 24) * 2)).*);

        acc0 = @mulAdd(V8f, q0, r0, acc0);
        acc1 = @mulAdd(V8f, q1, r1, acc1);
        acc2 = @mulAdd(V8f, q2, r2, acc2);
        acc3 = @mulAdd(V8f, q3, r3, acc3);
    }
    return @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
}

inline fn hitBetter(a_score: f32, a_row: usize, b: Hit) bool {
    return a_score > b.score or (a_score == b.score and a_row < b.row);
}

fn insertTopK(buf: []Hit, count: *usize, row: usize, score: f32) void {
    const k = buf.len;
    if (k == 0) return;
    if (count.* < k) {
        var pos = count.*;
        buf[pos] = .{ .row = row, .score = score };
        count.* += 1;
        while (pos > 0 and hitBetter(buf[pos].score, buf[pos].row, buf[pos - 1])) : (pos -= 1) {
            const tmp = buf[pos - 1];
            buf[pos - 1] = buf[pos];
            buf[pos] = tmp;
        }
        return;
    }
    if (!hitBetter(score, row, buf[k - 1])) return;
    var pos = k - 1;
    buf[pos] = .{ .row = row, .score = score };
    while (pos > 0 and hitBetter(buf[pos].score, buf[pos].row, buf[pos - 1])) : (pos -= 1) {
        const tmp = buf[pos - 1];
        buf[pos - 1] = buf[pos];
        buf[pos] = tmp;
    }
}

/// Pure-Zig integer SIMD dot product of quantized 256d i8 query against 256d i8 row.
/// Zero inline assembly: LLVM lowers `@Vector(16, i8)` widening multiply-add to ARM64 NEON
/// `smull`/`smlal` (or `sdot`) / x86 AVX2 `vpmaddubsw` / WASM SIMD128 automatically.
inline fn dotI32I8(query_i8: *const [kDims]i8, row_bytes: [*]const u8) i32 {
    const V16i8 = @Vector(16, i8);
    const V16i16 = @Vector(16, i16);
    const V16i32 = @Vector(16, i32);
    var acc0: V16i32 = @splat(0);
    var acc1: V16i32 = @splat(0);
    var i: usize = 0;
    while (i < kDims) : (i += 32) {
        const q0: V16i16 = @as(V16i8, query_i8[i .. i + 16][0..16].*);
        const q1: V16i16 = @as(V16i8, query_i8[i + 16 .. i + 32][0..16].*);
        const r0: V16i16 = @as(*align(1) const V16i8, @ptrCast(row_bytes + i)).*;
        const r1: V16i16 = @as(*align(1) const V16i8, @ptrCast(row_bytes + i + 16)).*;
        acc0 += @as(V16i32, q0 * r0);
        acc1 += @as(V16i32, q1 * r1);
    }
    return @reduce(.Add, acc0 + acc1);
}

const kI8GlobalScale: f32 = 0.25;

fn scanRowRange(
    data_ptr: [*]const u8,
    dtype: NpyDtype,
    query: *const [kDims]f32,
    query_i8: *const [kDims]i8,
    i8_score_scale: f32,
    start_row: usize,
    end_row: usize,
    hits: []Hit,
    count: *usize,
) void {
    const k = hits.len;
    if (k == 0) return;
    var r = start_row;
    switch (dtype) {
        .f16 => {
            const stride = kDims * @sizeOf(f16);
            var thresh: f32 = if (count.* >= k) hits[k - 1].score else -std.math.inf(f32);
            while (r < end_row) : (r += 1) {
                const s = dotF32F16(query, data_ptr + r * stride);
                if (s >= thresh) {
                    insertTopK(hits, count, r, s);
                    if (count.* >= k) thresh = hits[k - 1].score;
                }
            }
        },
        .i8 => {
            const stride = kDims * @sizeOf(i8);
            var thresh_i32: i32 = if (count.* >= k and i8_score_scale > 0.0)
                @intFromFloat(@floor(hits[k - 1].score / i8_score_scale))
            else
                std.math.minInt(i32);
            while (r < end_row) : (r += 1) {
                const s_i32 = dotI32I8(query_i8, data_ptr + r * stride);
                if (s_i32 >= thresh_i32) {
                    const s: f32 = @as(f32, @floatFromInt(s_i32)) * i8_score_scale;
                    insertTopK(hits, count, r, s);
                    if (count.* >= k and i8_score_scale > 0.0) {
                        thresh_i32 = @intFromFloat(@floor(hits[k - 1].score / i8_score_scale));
                    }
                }
            }
        },
    }
}

/// Exact cosine top-K search over a raw `(rows, 256)` f16 matrix (row-major, little-endian).
/// Assumes both `query` and matrix rows are L2-normalized.
pub fn searchTopKSlice(
    allocator: Allocator,
    data: []const u8,
    rows: usize,
    query: *const [kDims]f32,
    top_k: usize,
    threads: usize,
) ![]Hit {
    return searchTopKSliceTyped(allocator, data, rows, .f16, query, top_k, threads);
}

pub fn searchTopKSliceTyped(
    allocator: Allocator,
    data: []const u8,
    rows: usize,
    dtype: NpyDtype,
    query: *const [kDims]f32,
    top_k: usize,
    threads: usize,
) ![]Hit {
    if (top_k == 0) return error.InvalidTopK;
    const k = @min(top_k, rows);
    if (k == 0) return try allocator.alloc(Hit, 0);

    var query_i8: [kDims]i8 = @splat(0);
    var i8_score_scale: f32 = 0.0;
    if (dtype == .i8) {
        var max_abs: f32 = 0.0;
        for (query.*) |v| {
            const a = @abs(v);
            if (a > max_abs) max_abs = a;
        }
        if (max_abs > 0.0) {
            const inv_q = 127.0 / max_abs;
            for (0..kDims) |idx| {
                const scaled = @round(query[idx] * inv_q);
                query_i8[idx] = @intFromFloat(std.math.clamp(scaled, -127.0, 127.0));
            }
            i8_score_scale = (max_abs / 127.0) * (kI8GlobalScale / 127.0);
        }
    }

    const n_threads = @max(1, @min(if (threads == 0) 4 else threads, @max(1, rows / 4096)));

    if (n_threads == 1) {
        const out = try allocator.alloc(Hit, k);
        var count: usize = 0;
        scanRowRange(data.ptr, dtype, query, &query_i8, i8_score_scale, 0, rows, out, &count);
        return out;
    }

    var next_row = std.atomic.Value(usize).init(0);

    const WorkerCtx = struct {
        data_ptr: [*]const u8,
        dtype: NpyDtype,
        query: *const [kDims]f32,
        query_i8: *const [kDims]i8,
        i8_score_scale: f32,
        total_rows: usize,
        next_row: *std.atomic.Value(usize),
        hits: []Hit,
        count: usize = 0,

        fn run(self: *@This()) void {
            const chunk_rows: usize = 4096;
            while (true) {
                const start = self.next_row.fetchAdd(chunk_rows, .monotonic);
                if (start >= self.total_rows) break;
                const end = @min(self.total_rows, start + chunk_rows);
                scanRowRange(self.data_ptr, self.dtype, self.query, self.query_i8, self.i8_score_scale, start, end, self.hits, &self.count);
            }
        }
    };

    const kStackThreads = 16;
    const kStackHits = 256;

    var stack_hits: [kStackHits]Hit = undefined;
    const total_hits_slots = n_threads * k;
    const heap_hits: ?[]Hit = if (total_hits_slots > kStackHits) try allocator.alloc(Hit, total_hits_slots) else null;
    defer if (heap_hits) |h| allocator.free(h);
    const all_hits: []Hit = heap_hits orelse stack_hits[0..total_hits_slots];

    var stack_ctxs: [kStackThreads]WorkerCtx = undefined;
    const heap_ctxs: ?[]WorkerCtx = if (n_threads > kStackThreads) try allocator.alloc(WorkerCtx, n_threads) else null;
    defer if (heap_ctxs) |c| allocator.free(c);
    const ctxs: []WorkerCtx = heap_ctxs orelse stack_ctxs[0..n_threads];

    const n_workers = n_threads - 1;
    var stack_handles: [kStackThreads - 1]std.Thread = undefined;
    const heap_handles: ?[]std.Thread = if (n_workers > kStackThreads - 1) try allocator.alloc(std.Thread, n_workers) else null;
    defer if (heap_handles) |h| allocator.free(h);
    const handles: []std.Thread = heap_handles orelse stack_handles[0..n_workers];

    for (0..n_threads) |t| {
        ctxs[t] = .{
            .data_ptr = data.ptr,
            .dtype = dtype,
            .query = query,
            .query_i8 = &query_i8,
            .i8_score_scale = i8_score_scale,
            .total_rows = rows,
            .next_row = &next_row,
            .hits = all_hits[t * k .. (t + 1) * k],
        };
    }

    var spawned: usize = 0;
    errdefer {
        for (handles[0..spawned]) |h| h.join();
    }
    for (1..n_threads) |t| {
        handles[t - 1] = try std.Thread.spawn(.{}, WorkerCtx.run, .{&ctxs[t]});
        spawned += 1;
    }
    // Calling thread participates as worker 0 (avoids 1 OS thread spawn + idle wait).
    ctxs[0].run();
    for (handles[0..spawned]) |h| h.join();

    const merged = try allocator.alloc(Hit, k);
    var merged_count: usize = 0;
    for (ctxs) |ctx| {
        for (ctx.hits[0..ctx.count]) |h| {
            insertTopK(merged, &merged_count, h.row, h.score);
        }
    }
    return merged;
}

pub const MappedSemanticIndex = struct {
    file: std.Io.File,
    mapped: []align(std.heap.page_size_min) const u8,
    header: NpyHeader,

    pub fn open(io: std.Io, npy_path: []const u8) !MappedSemanticIndex {
        const file = try std.Io.Dir.cwd().openFile(io, npy_path, .{});
        errdefer file.close(io);
        const stat = try file.stat(io);
        const len: usize = @intCast(stat.size);
        if (len < 10) return error.BufferTooSmall;
        const mapped = try std.posix.mmap(
            null,
            len,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);
        const header = try parseNpyHeader(mapped);
        return .{ .file = file, .mapped = mapped, .header = header };
    }

    pub fn deinit(self: *const MappedSemanticIndex, io: std.Io) void {
        std.posix.munmap(self.mapped);
        self.file.close(io);
    }

    pub fn searchTopK(self: *const MappedSemanticIndex, allocator: Allocator, query: *const [kDims]f32, top_k: usize, threads: usize) ![]Hit {
        return searchTopKSliceTyped(
            allocator,
            self.mapped[self.header.data_offset..],
            self.header.rows,
            self.header.dtype,
            query,
            top_k,
            threads,
        );
    }
};

const IdRecord = struct {
    row: usize = 0,
    entry_id: u64 = 0,
    key_slp1: []const u8 = "",
    key_iast: []const u8 = "",
};

/// Fast prefix parser for canonical `{"row": <N>, ...}` lines in `ids.jsonl`.
fn parseRowPrefix(line: []const u8) ?usize {
    const prefix = "{\"row\":";
    if (!std.mem.startsWith(u8, line, prefix)) return null;
    var p: usize = prefix.len;
    while (p < line.len and (line[p] == ' ' or line[p] == '\t')) : (p += 1) {}
    const start = p;
    while (p < line.len and line[p] >= '0' and line[p] <= '9') : (p += 1) {}
    if (p == start) return null;
    return std.fmt.parseInt(usize, line[start..p], 10) catch null;
}

inline fn lineBoundsAt(mapped: []const u8, offset: usize) struct { start: usize, end: usize } {
    var start = offset;
    while (start > 0 and mapped[start - 1] != '\n') : (start -= 1) {}
    const end = std.mem.indexOfScalarPos(u8, mapped, start, '\n') orelse mapped.len;
    return .{ .start = start, .end = end };
}

/// O(log N) byte-offset binary search on mmap'd `ids.jsonl` sorted monotonically by `"row"`.
fn findRowLineBSearch(mapped: []const u8, target_row: usize) ?[]const u8 {
    if (mapped.len == 0) return null;
    var lo: usize = 0;
    var hi: usize = mapped.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const span = lineBoundsAt(mapped, mid);
        const line = std.mem.trimEnd(u8, mapped[span.start..span.end], "\r");
        const r = parseRowPrefix(line) orelse return null;
        if (r == target_row) return line;
        if (r < target_row) {
            lo = if (span.end < mapped.len) span.end + 1 else mapped.len;
        } else {
            hi = span.start;
        }
    }
    return null;
}

fn fillResolvedFromLine(allocator: Allocator, out: *ResolvedHit, line: []const u8) !void {
    const parsed = try std.json.parseFromSlice(IdRecord, allocator, line, .{
        .ignore_unknown_fields = true,
    });
    defer parsed.deinit();
    const slp1 = try allocator.dupe(u8, parsed.value.key_slp1);
    errdefer allocator.free(slp1);
    const iast = try allocator.dupe(u8, parsed.value.key_iast);
    allocator.free(out.key_slp1);
    allocator.free(out.key_iast);
    out.entry_id = parsed.value.entry_id;
    out.key_slp1 = slp1;
    out.key_iast = iast;
}

/// Resolve a small slice of top-K `Hit`s against `ids.jsonl`.
/// Uses O(K log N) byte-offset binary search when `ids.jsonl` has monotonic `"row"` prefixes,
/// transparently falling back to an optimized single-pass sorted linear scan otherwise.
pub fn resolveHitsFromIdsJsonl(
    io: std.Io,
    allocator: Allocator,
    ids_path: []const u8,
    hits: []const Hit,
) ![]ResolvedHit {
    var resolved = try allocator.alloc(ResolvedHit, hits.len);
    errdefer {
        for (resolved) |*r| r.deinit(allocator);
        allocator.free(resolved);
    }
    for (hits, 0..) |h, i| {
        resolved[i] = .{
            .row = h.row,
            .score = h.score,
            .entry_id = 0,
            .key_slp1 = &.{},
            .key_iast = &.{},
        };
    }
    if (hits.len == 0) return resolved;

    const file = try std.Io.Dir.cwd().openFile(io, ids_path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const len: usize = @intCast(stat.size);
    if (len == 0) return resolved;

    const mapped = try std.posix.mmap(
        null,
        len,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        file.handle,
        0,
    );
    defer std.posix.munmap(mapped);

    // Fast path: O(K log N) binary search over mmap'd ids.jsonl when first line has `"row": 0`.
    var stack_done: [64]bool = undefined;
    const heap_done: ?[]bool = if (hits.len > stack_done.len) try allocator.alloc(bool, hits.len) else null;
    defer if (heap_done) |d| allocator.free(d);
    const done: []bool = heap_done orelse stack_done[0..hits.len];
    @memset(done, false);

    var resolved_count: usize = 0;
    const first_span = lineBoundsAt(mapped, 0);
    const first_line = std.mem.trimEnd(u8, mapped[first_span.start..first_span.end], "\r");
    if (mapped.len >= 4096 and parseRowPrefix(first_line) == 0) {
        for (hits, 0..) |h, i| {
            if (findRowLineBSearch(mapped, h.row)) |line| {
                try fillResolvedFromLine(allocator, &resolved[i], line);
                done[i] = true;
                resolved_count += 1;
            }
        }
        if (resolved_count == hits.len) return resolved;
    }

    // Fallback: sort unresolved hits by row ascending so the linear scan checks a single
    // scalar `next_target_row` instead of iterating over all K hits per line.
    const Target = struct {
        row: usize,
        hit_idx: usize,
        fn lessThan(_: void, a: @This(), b: @This()) bool {
            return a.row < b.row;
        }
    };
    const rem_count = hits.len - resolved_count;
    var stack_targets: [64]Target = undefined;
    const heap_targets: ?[]Target = if (rem_count > stack_targets.len) try allocator.alloc(Target, rem_count) else null;
    defer if (heap_targets) |t| allocator.free(t);
    const targets: []Target = heap_targets orelse stack_targets[0..rem_count];

    var ti: usize = 0;
    for (hits, 0..) |h, i| {
        if (!done[i]) {
            targets[ti] = .{ .row = h.row, .hit_idx = i };
            ti += 1;
        }
    }
    std.mem.sort(Target, targets, {}, Target.lessThan);

    const max_row = targets[targets.len - 1].row;
    var next_t: usize = 0;
    var line_idx: usize = 0;
    var pos: usize = 0;
    while (pos < mapped.len and line_idx <= max_row and next_t < targets.len) {
        const nl = std.mem.indexOfScalarPos(u8, mapped, pos, '\n') orelse mapped.len;
        if (line_idx == targets[next_t].row) {
            const line = std.mem.trimEnd(u8, mapped[pos..nl], "\r");
            while (next_t < targets.len and targets[next_t].row == line_idx) : (next_t += 1) {
                try fillResolvedFromLine(allocator, &resolved[targets[next_t].hit_idx], line);
            }
        }
        pos = if (nl < mapped.len) nl + 1 else mapped.len;
        line_idx += 1;
    }

    return resolved;
}

// ===========================================================================
// Tests (hermetic, no external files or llama.cpp required)
// ===========================================================================

test "semantic_index: parseNpyHeader + exact SIMD top-K search" {
    const allocator = std.testing.allocator;
    const header_dict = "{'descr': '<f2', 'fortran_order': False, 'shape': (4, 256), }";
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);

    try buf.appendSlice(allocator, "\x93NUMPY");
    try buf.append(allocator, 1);
    try buf.append(allocator, 0);
    var hlen_bytes: [2]u8 = undefined;
    std.mem.writeInt(u16, &hlen_bytes, @intCast(header_dict.len), .little);
    try buf.appendSlice(allocator, &hlen_bytes);
    try buf.appendSlice(allocator, header_dict);

    // 4 rows of 256 f16 values: row 2 matches dim 0 = 1.0, row 1 matches dim 0 = 0.5, others 0.0
    var r: usize = 0;
    while (r < 4) : (r += 1) {
        var c: usize = 0;
        while (c < kDims) : (c += 1) {
            const val: f16 = if (c == 0 and r == 2) 1.0 else if (c == 0 and r == 1) 0.5 else 0.0;
            const raw: [2]u8 = @bitCast(val);
            try buf.appendSlice(allocator, &raw);
        }
    }

    const hdr = try parseNpyHeader(buf.items);
    try std.testing.expectEqual(@as(usize, 4), hdr.rows);
    try std.testing.expectEqual(@as(usize, kDims), hdr.cols);

    var query: [kDims]f32 = @splat(0.0);
    query[0] = 1.0;

    const hits = try searchTopKSlice(allocator, buf.items[hdr.data_offset..], hdr.rows, &query, 2, 1);
    defer allocator.free(hits);

    try std.testing.expectEqual(@as(usize, 2), hits.len);
    try std.testing.expectEqual(@as(usize, 2), hits[0].row);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), hits[0].score, 1e-3);
    try std.testing.expectEqual(@as(usize, 1), hits[1].row);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), hits[1].score, 1e-3);
}

test "semantic_index: multi-thread dynamic chunking matches single-thread exactly" {
    const allocator = std.testing.allocator;
    const rows: usize = 9000; // > 2 * 4096 so multiple threads & chunks participate
    const stride = kDims * @sizeOf(f16);
    // Deliberately start at unaligned +1 offset to verify unaligned safety too.
    const raw = try allocator.alloc(u8, rows * stride + 1);
    defer allocator.free(raw);
    @memset(raw, 0);
    const data = raw[1..];

    // Seed several distinctive rows across chunks (including a tie at rows 100 and 5000).
    const planted = [_]struct { row: usize, v0: f16, v1: f16 }{
        .{ .row = 100, .v0 = 0.75, .v1 = 0.0 },
        .{ .row = 5000, .v0 = 0.75, .v1 = 0.0 },
        .{ .row = 8999, .v0 = 0.95, .v1 = 0.1 },
        .{ .row = 4096, .v0 = 0.85, .v1 = 0.0 },
        .{ .row = 4095, .v0 = 0.50, .v1 = 0.25 },
    };
    for (planted) |p| {
        const base = p.row * stride;
        const b0: [2]u8 = @bitCast(p.v0);
        const b1: [2]u8 = @bitCast(p.v1);
        @memcpy(data[base .. base + 2], &b0);
        @memcpy(data[base + 2 .. base + 4], &b1);
    }

    var query: [kDims]f32 = @splat(0.0);
    query[0] = 1.0;
    query[1] = 0.5;

    const h1 = try searchTopKSlice(allocator, data, rows, &query, 5, 1);
    defer allocator.free(h1);
    const h4 = try searchTopKSlice(allocator, data, rows, &query, 5, 4);
    defer allocator.free(h4);

    try std.testing.expectEqual(@as(usize, 5), h1.len);
    try std.testing.expectEqual(@as(usize, 5), h4.len);
    for (0..5) |i| {
        try std.testing.expectEqual(h1[i].row, h4[i].row);
        try std.testing.expectEqual(h1[i].score, h4[i].score);
    }
    // Tie between row 100 and row 5000 must break deterministically in favor of smaller row.
    try std.testing.expectEqual(@as(usize, 8999), h4[0].row);
    try std.testing.expectEqual(@as(usize, 4096), h4[1].row);
    try std.testing.expectEqual(@as(usize, 100), h4[2].row);
    try std.testing.expectEqual(@as(usize, 5000), h4[3].row);
    try std.testing.expectEqual(@as(usize, 4095), h4[4].row);
}

test "semantic_index: findRowLineBSearch resolves boundary and interior rows" {
    const allocator = std.testing.allocator;
    var out_buf: std.Io.Writer.Allocating = .init(allocator);
    defer out_buf.deinit();

    // Generate > 4096 bytes of canonical JSONL lines.
    for (0..120) |r| {
        try out_buf.writer.print(
            "{{\"row\": {d}, \"entry_id\": {d}, \"key_slp1\": \"w{d}\", \"key_iast\": \"i{d}\"}}\n",
            .{ r, r + 1000, r, r },
        );
    }
    const bytes = out_buf.written();
    try std.testing.expect(bytes.len >= 4096);

    for ([_]usize{ 0, 1, 59, 60, 118, 119 }) |target| {
        const line = findRowLineBSearch(bytes, target) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(?usize, target), parseRowPrefix(line));
    }
    try std.testing.expectEqual(@as(?[]const u8, null), findRowLineBSearch(bytes, 120));
}
