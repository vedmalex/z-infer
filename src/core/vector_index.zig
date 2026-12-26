const std = @import("std");
const kernels = @import("kernels.zig");

const Allocator = std.mem.Allocator;

pub const kDims: usize = 256;
pub const kDefaultI8Scale256: f32 = 0.25;
pub const kDefaultI8Scale128: f32 = 0.35;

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
    Overflow,
    InvalidScale,
    SchemaMismatch,
    InvalidMetaJson,
    UnsupportedIndexDtype,
    CrossModalSearchRejected,
};

/// Parse a NumPy `.npy` v1.0/v2.0 header for a 2D `<f2` (f16) or `|i1` (i8) array
/// with `cols == 128` or `cols == 256`, using checked arithmetic against overflow.
pub fn parseNpyHeaderAnyDim(bytes: []const u8) SemanticIndexError!NpyHeader {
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

    const data_offset = std.math.add(usize, header_start, header_len) catch return error.Overflow;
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
    if (cols != 128 and cols != 256) return error.InvalidNpyShape;

    const elem_size: usize = switch (dtype) {
        .f16 => @sizeOf(f16),
        .i8 => @sizeOf(i8),
    };
    const total_elems = std.math.mul(usize, rows, cols) catch return error.Overflow;
    const required_bytes = std.math.mul(usize, total_elems, elem_size) catch return error.Overflow;
    const total_bytes = std.math.add(usize, data_offset, required_bytes) catch return error.Overflow;
    if (total_bytes > bytes.len) return error.BufferTooSmall;

    return .{
        .data_offset = data_offset,
        .rows = rows,
        .cols = cols,
        .dtype = dtype,
    };
}

/// Parse a NumPy `.npy` v1.0/v2.0 header for a 2D little-endian float16 (`<f2`) or int8 (`|i1`) 256d array.
pub fn parseNpyHeader(bytes: []const u8) SemanticIndexError!NpyHeader {
    const hdr = try parseNpyHeaderAnyDim(bytes);
    if (hdr.cols != kDims) return error.InvalidNpyShape;
    return hdr;
}

/// Compute dot product of a normalized `D`-dim f32 query against a `D`-dim f16 row using
/// direct 8-wide SIMD f16->f32 widening (`fcvtl`/`fcvtl2` on ARM64 NEON) and
/// 4-accumulator fused multiply-add (`@mulAdd` -> `fmla.4s`) pipelining.
/// Safe on arbitrary alignment (`D` must be 128 or 256, `D % 32 == 0`).
inline fn dotF32F16Dim(comptime D: usize, query: *const [D]f32, row_bytes: [*]const u8) f32 {
    comptime {
        if ((D != 128 and D != 256) or (D % 32 != 0)) {
            @compileError("dotF32F16Dim supports only D == 128 or D == 256");
        }
    }
    const V8h = @Vector(8, f16);
    const V8f = @Vector(8, f32);
    var acc0: V8f = @splat(0.0);
    var acc1: V8f = @splat(0.0);
    var acc2: V8f = @splat(0.0);
    var acc3: V8f = @splat(0.0);
    var i: usize = 0;
    while (i < D) : (i += 32) {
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

/// Pure-Zig 4-accumulator integer SIMD dot product of quantized `D`-dim i8 query
/// against `D`-dim i8 row via `@Vector(32, i8)` / `kernels.dot32i8`.
/// Zero inline assembly: LLVM lowers directly to ARM64 NEON `sdot.4s` / x86 AVX2 / WASM SIMD128.
inline fn dotI8I8Dim(comptime D: usize, query_i8: *const [D]i8, row_bytes: [*]const u8) i32 {
    comptime {
        if ((D != 128 and D != 256) or (D % 128 != 0)) {
            @compileError("dotI8I8Dim supports only D == 128 or D == 256");
        }
    }
    const V32i8 = @Vector(32, i8);
    var acc0: i32 = 0;
    var acc1: i32 = 0;
    var acc2: i32 = 0;
    var acc3: i32 = 0;
    var i: usize = 0;
    while (i < D) : (i += 128) {
        const q0: V32i8 = query_i8[i .. i + 32][0..32].*;
        const q1: V32i8 = query_i8[i + 32 .. i + 64][0..32].*;
        const q2: V32i8 = query_i8[i + 64 .. i + 96][0..32].*;
        const q3: V32i8 = query_i8[i + 96 .. i + 128][0..32].*;

        const r0: V32i8 = @as(*align(1) const V32i8, @ptrCast(row_bytes + i)).*;
        const r1: V32i8 = @as(*align(1) const V32i8, @ptrCast(row_bytes + i + 32)).*;
        const r2: V32i8 = @as(*align(1) const V32i8, @ptrCast(row_bytes + i + 64)).*;
        const r3: V32i8 = @as(*align(1) const V32i8, @ptrCast(row_bytes + i + 96)).*;

        acc0 += kernels.dot32i8(q0, r0);
        acc1 += kernels.dot32i8(q1, r1);
        acc2 += kernels.dot32i8(q2, r2);
        acc3 += kernels.dot32i8(q3, r3);
    }
    return (acc0 + acc1) + (acc2 + acc3);
}

const kI8GlobalScale: f32 = kDefaultI8Scale256;

/// Fail-closed validation of the i8 quantization scale factor (`[1e-6, 16.0]` finite).
pub fn validateI8Scale(dtype: NpyDtype, i8_scale: f32) SemanticIndexError!void {
    if (dtype == .i8 and (!std.math.isFinite(i8_scale) or i8_scale < 1e-6 or i8_scale > 16.0)) {
        return error.InvalidScale;
    }
}

/// Safely convert a float threshold to `i32` without ever overflowing `@intFromFloat`
/// in `ReleaseSafe` (even for extreme, subnormal, or non-finite values).
pub fn safeThreshI32(min_score: f32, i8_score_scale: f32) i32 {
    if (!(i8_score_scale > 0.0) or !std.math.isFinite(min_score)) return std.math.minInt(i32);
    const scaled = @floor(min_score / i8_score_scale);
    if (!std.math.isFinite(scaled)) {
        return if (scaled > 0.0) std.math.maxInt(i32) else std.math.minInt(i32);
    }
    const min_f: f32 = @floatFromInt(std.math.minInt(i32));
    if (scaled <= min_f) return std.math.minInt(i32);
    if (scaled >= 2147483648.0) return std.math.maxInt(i32);
    return @intFromFloat(scaled);
}

fn scanRowRangeDim(
    comptime D: usize,
    data_ptr: [*]const u8,
    dtype: NpyDtype,
    query: *const [D]f32,
    query_i8: *const [D]i8,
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
            const stride = D * @sizeOf(f16);
            var thresh: f32 = if (count.* >= k) hits[k - 1].score else -std.math.inf(f32);
            while (r < end_row) : (r += 1) {
                const s = dotF32F16Dim(D, query, data_ptr + r * stride);
                if (s >= thresh) {
                    insertTopK(hits, count, r, s);
                    if (count.* >= k) thresh = hits[k - 1].score;
                }
            }
        },
        .i8 => {
            const stride = D * @sizeOf(i8);
            var thresh_i32: i32 = if (count.* >= k)
                safeThreshI32(hits[k - 1].score, i8_score_scale)
            else
                std.math.minInt(i32);
            while (r < end_row) : (r += 1) {
                const s_i32 = dotI8I8Dim(D, query_i8, data_ptr + r * stride);
                if (s_i32 >= thresh_i32) {
                    const s: f32 = @as(f32, @floatFromInt(s_i32)) * i8_score_scale;
                    insertTopK(hits, count, r, s);
                    if (count.* >= k) {
                        thresh_i32 = safeThreshI32(hits[k - 1].score, i8_score_scale);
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
    return searchTopKSliceDim(kDims, allocator, data, rows, dtype, kI8GlobalScale, query, top_k, threads);
}

pub fn searchTopKSliceDim(
    comptime D: usize,
    allocator: Allocator,
    data: []const u8,
    rows: usize,
    dtype: NpyDtype,
    i8_scale: f32,
    query: *const [D]f32,
    top_k: usize,
    threads: usize,
) ![]Hit {
    comptime {
        if ((D != 128 and D != 256) or (D % 32 != 0)) {
            @compileError("searchTopKSliceDim supports only D == 128 or D == 256");
        }
    }
    try validateI8Scale(dtype, i8_scale);
    if (top_k == 0) return error.InvalidTopK;
    const elem_size: usize = switch (dtype) {
        .f16 => @sizeOf(f16),
        .i8 => @sizeOf(i8),
    };
    const required_bytes = std.math.mul(usize, rows, D * elem_size) catch return error.Overflow;
    if (data.len < required_bytes) return error.BufferTooSmall;
    const k = @min(top_k, rows);
    if (k == 0) return try allocator.alloc(Hit, 0);

    var query_i8: [D]i8 = @splat(0);
    var i8_score_scale: f32 = 0.0;
    if (dtype == .i8) {
        var max_abs: f32 = 0.0;
        for (query.*) |v| {
            if (std.math.isFinite(v)) {
                const a = @abs(v);
                if (a > max_abs) max_abs = a;
            }
        }
        if (max_abs > 0.0 and std.math.isFinite(max_abs)) {
            const inv_q = 127.0 / max_abs;
            if (std.math.isFinite(inv_q)) {
                for (0..D) |idx| {
                    const v = query[idx];
                    const scaled = if (std.math.isFinite(v)) @round(v * inv_q) else 0.0;
                    const clamped = if (std.math.isFinite(scaled)) std.math.clamp(scaled, -127.0, 127.0) else 0.0;
                    query_i8[idx] = @intFromFloat(clamped);
                }
                i8_score_scale = (max_abs / 127.0) * (i8_scale / 127.0);
            }
        }
    }

    const n_threads = @max(1, @min(if (threads == 0) 4 else threads, @max(1, rows / 4096)));

    if (n_threads == 1) {
        const out = try allocator.alloc(Hit, k);
        var count: usize = 0;
        scanRowRangeDim(D, data.ptr, dtype, query, &query_i8, i8_score_scale, 0, rows, out, &count);
        return out;
    }

    var next_row = std.atomic.Value(usize).init(0);

    const WorkerCtx = struct {
        data_ptr: [*]const u8,
        dtype: NpyDtype,
        query: *const [D]f32,
        query_i8: *const [D]i8,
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
                scanRowRangeDim(D, self.data_ptr, self.dtype, self.query, self.query_i8, self.i8_score_scale, start, end, self.hits, &self.count);
            }
        }
    };

    const kStackThreads = 16;
    const kStackHits = 256;

    var stack_hits: [kStackHits]Hit = undefined;
    const total_hits_slots = std.math.mul(usize, n_threads, k) catch return error.Overflow;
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

pub const MappedVectorIndex = struct {
    file: std.Io.File,
    mapped: []align(std.heap.page_size_min) const u8,
    header: NpyHeader,
    dims: usize,
    rows: usize,
    dtype: NpyDtype,
    i8_scale: f32,

    pub fn open(io: std.Io, path: []const u8, i8_scale: f32) !MappedVectorIndex {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);
        const stat = try file.stat(io);
        const len = std.math.cast(usize, stat.size) orelse return error.Overflow;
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
        const header = try parseNpyHeaderAnyDim(mapped);
        try validateI8Scale(header.dtype, i8_scale);
        return .{
            .file = file,
            .mapped = mapped,
            .header = header,
            .dims = header.cols,
            .rows = header.rows,
            .dtype = header.dtype,
            .i8_scale = i8_scale,
        };
    }

    pub fn deinit(self: *const MappedVectorIndex, io: std.Io) void {
        std.posix.munmap(self.mapped);
        self.file.close(io);
    }

    pub fn searchTopK128(
        self: *const MappedVectorIndex,
        allocator: Allocator,
        query: *const [128]f32,
        top_k: usize,
        threads: usize,
    ) ![]Hit {
        if (self.dims != 128) return error.InvalidNpyShape;
        return searchTopKSliceDim(
            128,
            allocator,
            self.mapped[self.header.data_offset..],
            self.rows,
            self.dtype,
            self.i8_scale,
            query,
            top_k,
            threads,
        );
    }

    pub fn searchTopK256(
        self: *const MappedVectorIndex,
        allocator: Allocator,
        query: *const [256]f32,
        top_k: usize,
        threads: usize,
    ) ![]Hit {
        if (self.dims != 256) return error.InvalidNpyShape;
        return searchTopKSliceDim(
            256,
            allocator,
            self.mapped[self.header.data_offset..],
            self.rows,
            self.dtype,
            self.i8_scale,
            query,
            top_k,
            threads,
        );
    }
};

pub const PhonEmbedMode = enum { ipa, slp1 };

pub const PhonIndexMeta = struct {
    dims: usize,
    dtype: NpyDtype,
    has_i8: bool,
    has_f16: bool,
    i8_scale: f32,
    rows: usize,
    embed_mode: PhonEmbedMode,
};

pub const kPhonIndexSchemaVersion = "panini-phon-index/v1";

fn parseMetaDtype(s: []const u8) SemanticIndexError!NpyDtype {
    if (std.mem.eql(u8, s, "i8")) return .i8;
    if (std.mem.eql(u8, s, "fp16") or std.mem.eql(u8, s, "f16")) return .f16;
    return error.UnsupportedIndexDtype;
}

/// Format the canonical phonetic index `.npy` filename (`phonetic_{dims}d_i8.npy` or
/// `phonetic_{dims}d_fp16.npy`). Fails closed with `error.InvalidNpyShape` if `dims` is not 128 or 256.
pub fn phonIndexNpyFilename(dims: usize, dtype: NpyDtype, buf: []u8) ![]const u8 {
    if (dims != 128 and dims != 256) return error.InvalidNpyShape;
    const suffix = switch (dtype) {
        .i8 => "i8",
        .f16 => "fp16",
    };
    return std.fmt.bufPrint(buf, "phonetic_{d}d_{s}.npy", .{ dims, suffix });
}

/// Load and strictly validate `<dir_path>/meta.json` (`panini-phon-index/v1`, max 64 KiB).
pub fn loadPhonIndexMeta(
    allocator: Allocator,
    io: std.Io,
    dir_path: []const u8,
    expected_schema_sha256: []const u8,
) !PhonIndexMeta {
    const meta_path = try std.fmt.allocPrint(allocator, "{s}/meta.json", .{dir_path});
    defer allocator.free(meta_path);

    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(io, meta_path, allocator, .limited(64 * 1024));
    defer allocator.free(meta_bytes);

    const RawMeta = struct {
        schema_version: []const u8,
        dims: usize,
        dtype: []const u8,
        available_dtypes: []const []const u8,
        i8_scale: ?f32 = null,
        rows: usize,
        model_schema_sha256: []const u8,
        embed_mode: []const u8,
    };

    const parsed = std.json.parseFromSlice(RawMeta, allocator, meta_bytes, .{
        .ignore_unknown_fields = true,
    }) catch return error.InvalidMetaJson;
    defer parsed.deinit();
    const raw = parsed.value;

    if (!std.mem.eql(u8, raw.schema_version, kPhonIndexSchemaVersion)) {
        return error.SchemaMismatch;
    }
    if (!std.mem.eql(u8, raw.model_schema_sha256, expected_schema_sha256)) {
        return error.SchemaMismatch;
    }
    if (raw.dims != 128 and raw.dims != 256) {
        return error.InvalidNpyShape;
    }
    if (raw.rows == 0) {
        return error.InvalidMetaJson;
    }

    const dtype = try parseMetaDtype(raw.dtype);

    if (raw.available_dtypes.len == 0) {
        return error.InvalidMetaJson;
    }
    var has_i8 = false;
    var has_f16 = false;
    for (raw.available_dtypes) |dt_str| {
        const dt = try parseMetaDtype(dt_str);
        switch (dt) {
            .i8 => has_i8 = true,
            .f16 => has_f16 = true,
        }
    }
    if ((dtype == .i8 and !has_i8) or (dtype == .f16 and !has_f16)) {
        return error.InvalidMetaJson;
    }

    const embed_mode: PhonEmbedMode = if (std.mem.eql(u8, raw.embed_mode, "ipa"))
        .ipa
    else if (std.mem.eql(u8, raw.embed_mode, "slp1"))
        .slp1
    else
        return error.InvalidMetaJson;

    const i8_scale: f32 = if (has_i8) blk: {
        const s = raw.i8_scale orelse return error.InvalidScale;
        try validateI8Scale(.i8, s);
        break :blk s;
    } else (raw.i8_scale orelse 0.0);

    return .{
        .dims = raw.dims,
        .dtype = dtype,
        .has_i8 = has_i8,
        .has_f16 = has_f16,
        .i8_scale = i8_scale,
        .rows = raw.rows,
        .embed_mode = embed_mode,
    };
}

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

fn buildTestNpy(allocator: Allocator, rows: usize, cols: usize, dtype: NpyDtype, payload: []const u8) ![]u8 {
    const descr = switch (dtype) {
        .f16 => "<f2",
        .i8 => "|i1",
    };
    const header_dict = try std.fmt.allocPrint(
        allocator,
        "{{'descr': '{s}', 'fortran_order': False, 'shape': ({d}, {d}), }}",
        .{ descr, rows, cols },
    );
    defer allocator.free(header_dict);

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.appendSlice(allocator, "\x93NUMPY\x01\x00");
    var hlen_bytes: [2]u8 = undefined;
    std.mem.writeInt(u16, &hlen_bytes, @intCast(header_dict.len), .little);
    try buf.appendSlice(allocator, &hlen_bytes);
    try buf.appendSlice(allocator, header_dict);
    try buf.appendSlice(allocator, payload);
    return buf.toOwnedSlice(allocator);
}

test "W17-A vector_index: 128d and 256d i8/f16 search accuracy, brute-force parity, and thread determinism" {
    const allocator = std.testing.allocator;
    inline for (.{ 128, 256 }) |D| {
        const rows: usize = 8192; // >= 2 * 4096 so multi-thread chunking executes
        var prng = std.Random.DefaultPrng.init(0x57313741 + D);
        const rand = prng.random();

        const vecs = try allocator.alloc([D]f32, rows);
        defer allocator.free(vecs);

        var max_abs_coord: f32 = 0.0;
        for (0..rows) |r| {
            var norm_sq: f32 = 0.0;
            for (0..D) |c| {
                const v: f32 = rand.floatNorm(f32);
                vecs[r][c] = v;
                norm_sq += v * v;
            }
            const inv_norm = 1.0 / @sqrt(norm_sq);
            for (0..D) |c| {
                vecs[r][c] *= inv_norm;
                const a = @abs(vecs[r][c]);
                if (a > max_abs_coord) max_abs_coord = a;
            }
        }

        const i8_scale = std.math.clamp(max_abs_coord, 0.25, 1.0);
        const i8_data = try allocator.alloc(u8, rows * D);
        defer allocator.free(i8_data);
        const f16_data = try allocator.alloc(u8, rows * D * 2);
        defer allocator.free(f16_data);

        for (0..rows) |r| {
            for (0..D) |c| {
                const q_f = @round(vecs[r][c] / i8_scale * 127.0);
                const q_i8: i8 = @intFromFloat(std.math.clamp(q_f, -127.0, 127.0));
                i8_data[r * D + c] = @bitCast(q_i8);

                const h: f16 = @floatCast(vecs[r][c]);
                const hb: [2]u8 = @bitCast(h);
                @memcpy(f16_data[(r * D + c) * 2 .. (r * D + c) * 2 + 2], &hb);
            }
        }

        // Test 5 queries including exact brute-force verification on f16 and thread determinism on both
        for (0..5) |qi| {
            const target_row = (qi * 1531 + 17) % rows;
            const query = vecs[target_row];

            const h_f16_t1 = try searchTopKSliceDim(D, allocator, f16_data, rows, .f16, i8_scale, &query, 5, 1);
            defer allocator.free(h_f16_t1);
            const h_f16_t4 = try searchTopKSliceDim(D, allocator, f16_data, rows, .f16, i8_scale, &query, 5, 4);
            defer allocator.free(h_f16_t4);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(h_f16_t1), std.mem.sliceAsBytes(h_f16_t4));
            try std.testing.expectEqual(target_row, h_f16_t1[0].row);

            // Exact scalar brute-force check on f16
            var brute_best_row: usize = 0;
            var brute_best_score: f32 = -std.math.inf(f32);
            for (0..rows) |r| {
                var acc: f32 = 0.0;
                for (0..D) |c| {
                    const h: f16 = @bitCast(f16_data[(r * D + c) * 2 ..][0..2].*);
                    acc += query[c] * @as(f32, @floatCast(h));
                }
                if (acc > brute_best_score or (acc == brute_best_score and r < brute_best_row)) {
                    brute_best_score = acc;
                    brute_best_row = r;
                }
            }
            try std.testing.expectEqual(brute_best_row, h_f16_t1[0].row);
            try std.testing.expectApproxEqAbs(brute_best_score, h_f16_t1[0].score, 1e-4);

            const h_i8_t1 = try searchTopKSliceDim(D, allocator, i8_data, rows, .i8, i8_scale, &query, 5, 1);
            defer allocator.free(h_i8_t1);
            const h_i8_t4 = try searchTopKSliceDim(D, allocator, i8_data, rows, .i8, i8_scale, &query, 5, 4);
            defer allocator.free(h_i8_t4);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(h_i8_t1), std.mem.sliceAsBytes(h_i8_t4));
            try std.testing.expectEqual(target_row, h_i8_t1[0].row);
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), h_i8_t1[0].score, 0.03);
        }
    }
}

test "W17-A vector_index: validateI8Scale, safeThreshI32 extremes, and parseNpyHeaderAnyDim Overflow" {
    const allocator = std.testing.allocator;

    // 1. validateI8Scale fail-closed on invalid values
    const bad_scales = [_]f32{ 0.0, -0.1, 1e-30, 16.5, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (bad_scales) |s| {
        try std.testing.expectError(error.InvalidScale, validateI8Scale(.i8, s));
        // f16 ignores i8_scale
        try validateI8Scale(.f16, s);
    }
    try validateI8Scale(.i8, 1e-6);
    try validateI8Scale(.i8, 0.482421875);
    try validateI8Scale(.i8, 16.0);

    // 2. safeThreshI32 on extreme/non-finite/subnormal values without panic
    try std.testing.expectEqual(std.math.minInt(i32), safeThreshI32(0.5, 0.0));
    try std.testing.expectEqual(std.math.minInt(i32), safeThreshI32(0.5, -1.0));
    try std.testing.expectEqual(std.math.minInt(i32), safeThreshI32(std.math.nan(f32), 0.1));
    try std.testing.expectEqual(std.math.minInt(i32), safeThreshI32(std.math.inf(f32), 0.1));
    try std.testing.expectEqual(std.math.minInt(i32), safeThreshI32(-std.math.inf(f32), 0.1));
    try std.testing.expectEqual(std.math.maxInt(i32), safeThreshI32(1.0, 1e-40));
    try std.testing.expectEqual(std.math.minInt(i32), safeThreshI32(-1.0, 1e-40));
    try std.testing.expectEqual(std.math.maxInt(i32), safeThreshI32(2147483648.0, 1.0));
    try std.testing.expectEqual(std.math.minInt(i32), safeThreshI32(-2147483648.0, 1.0));
    try std.testing.expectEqual(std.math.maxInt(i32), safeThreshI32(1e30, 1.0));
    try std.testing.expectEqual(std.math.minInt(i32), safeThreshI32(-1e30, 1.0));
    try std.testing.expectEqual(@as(i32, 3), safeThreshI32(0.35, 0.1));
    try std.testing.expectEqual(@as(i32, -4), safeThreshI32(-0.35, 0.1));

    // 3. parseNpyHeaderAnyDim Overflow & invalid dims
    {
        const header_dict = "{'descr': '<f2', 'fortran_order': False, 'shape': (18446744073709551615, 128), }";
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);
        try buf.appendSlice(allocator, "\x93NUMPY\x01\x00");
        var hlen: [2]u8 = undefined;
        std.mem.writeInt(u16, &hlen, @intCast(header_dict.len), .little);
        try buf.appendSlice(allocator, &hlen);
        try buf.appendSlice(allocator, header_dict);
        try std.testing.expectError(error.Overflow, parseNpyHeaderAnyDim(buf.items));
    }
    {
        const zeros: [128]u8 = @splat(0);
        const bad_cols = try buildTestNpy(allocator, 2, 64, .i8, &zeros);
        defer allocator.free(bad_cols);
        try std.testing.expectError(error.InvalidNpyShape, parseNpyHeaderAnyDim(bad_cols));
    }

    // 4. phonIndexNpyFilename
    var fname_buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("phonetic_128d_i8.npy", try phonIndexNpyFilename(128, .i8, &fname_buf));
    try std.testing.expectEqualStrings("phonetic_128d_fp16.npy", try phonIndexNpyFilename(128, .f16, &fname_buf));
    try std.testing.expectEqualStrings("phonetic_256d_i8.npy", try phonIndexNpyFilename(256, .i8, &fname_buf));
    try std.testing.expectEqualStrings("phonetic_256d_fp16.npy", try phonIndexNpyFilename(256, .f16, &fname_buf));
    try std.testing.expectError(error.InvalidNpyShape, phonIndexNpyFilename(64, .i8, &fname_buf));
}

fn writeFileBytes(io: std.Io, path: []const u8, content: []const u8) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    try f.writePositionalAll(io, content, 0);
}

test "W17-A vector_index: MappedVectorIndex + loadPhonIndexMeta fail-closed and positive cases" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const tmp_base = if (std.c.getenv("TMPDIR")) |p| std.mem.trimEnd(u8, std.mem.span(p), "/") else "/tmp";
    const tmp_root = try std.fmt.allocPrint(allocator, "{s}/z_infer_target/w17-a_vector_index_test", .{tmp_base});
    defer allocator.free(tmp_root);
    std.Io.Dir.cwd().deleteTree(io, tmp_root) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, tmp_root) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_root);

    const expected_sha = "454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676";
    const meta_path = try std.fmt.allocPrint(allocator, "{s}/meta.json", .{tmp_root});
    defer allocator.free(meta_path);

    // Positive: exact real meta.json format
    const valid_meta =
        \\{
        \\  "schema_version": "panini-phon-index/v1",
        \\  "dims": 128,
        \\  "dtype": "i8",
        \\  "available_dtypes": ["i8"],
        \\  "i8_scale": 0.482421875,
        \\  "rows": 432071,
        \\  "model_schema_sha256": "454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676",
        \\  "embed_mode": "ipa"
        \\}
    ;
    try writeFileBytes(io, meta_path, valid_meta);
    const meta = try loadPhonIndexMeta(allocator, io, tmp_root, expected_sha);
    try std.testing.expectEqual(@as(usize, 128), meta.dims);
    try std.testing.expectEqual(NpyDtype.i8, meta.dtype);
    try std.testing.expect(meta.has_i8);
    try std.testing.expect(!meta.has_f16);
    try std.testing.expectApproxEqAbs(@as(f32, 0.482421875), meta.i8_scale, 1e-7);
    try std.testing.expectEqual(@as(usize, 432071), meta.rows);
    try std.testing.expectEqual(PhonEmbedMode.ipa, meta.embed_mode);

    // Positive: dual dtype with fp16 and slp1 mode
    const dual_meta =
        \\{
        \\  "schema_version": "panini-phon-index/v1",
        \\  "dims": 256,
        \\  "dtype": "fp16",
        \\  "available_dtypes": ["i8", "fp16"],
        \\  "i8_scale": 0.25,
        \\  "rows": 100,
        \\  "model_schema_sha256": "454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676",
        \\  "embed_mode": "slp1"
        \\}
    ;
    try writeFileBytes(io, meta_path, dual_meta);
    const meta2 = try loadPhonIndexMeta(allocator, io, tmp_root, expected_sha);
    try std.testing.expectEqual(@as(usize, 256), meta2.dims);
    try std.testing.expectEqual(NpyDtype.f16, meta2.dtype);
    try std.testing.expect(meta2.has_i8);
    try std.testing.expect(meta2.has_f16);
    try std.testing.expectEqual(PhonEmbedMode.slp1, meta2.embed_mode);

    // Fail-closed: wrong schema_sha256
    try std.testing.expectError(error.SchemaMismatch, loadPhonIndexMeta(allocator, io, tmp_root, "deadbeef"));

    // Fail-closed: wrong schema_version
    try writeFileBytes(io, meta_path,
        \\{"schema_version":"panini-phon-index/v99","dims":128,"dtype":"i8","available_dtypes":["i8"],"i8_scale":0.35,"rows":10,"model_schema_sha256":"454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676","embed_mode":"ipa"}
    );
    try std.testing.expectError(error.SchemaMismatch, loadPhonIndexMeta(allocator, io, tmp_root, expected_sha));

    // Fail-closed: invalid embed_mode
    try writeFileBytes(io, meta_path,
        \\{"schema_version":"panini-phon-index/v1","dims":128,"dtype":"i8","available_dtypes":["i8"],"i8_scale":0.35,"rows":10,"model_schema_sha256":"454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676","embed_mode":"devanagari"}
    );
    try std.testing.expectError(error.InvalidMetaJson, loadPhonIndexMeta(allocator, io, tmp_root, expected_sha));

    // Fail-closed: empty available_dtypes
    try writeFileBytes(io, meta_path,
        \\{"schema_version":"panini-phon-index/v1","dims":128,"dtype":"i8","available_dtypes":[],"i8_scale":0.35,"rows":10,"model_schema_sha256":"454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676","embed_mode":"ipa"}
    );
    try std.testing.expectError(error.InvalidMetaJson, loadPhonIndexMeta(allocator, io, tmp_root, expected_sha));

    // Fail-closed: unsupported dtype in available_dtypes
    try writeFileBytes(io, meta_path,
        \\{"schema_version":"panini-phon-index/v1","dims":128,"dtype":"i8","available_dtypes":["i8","bf16"],"i8_scale":0.35,"rows":10,"model_schema_sha256":"454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676","embed_mode":"ipa"}
    );
    try std.testing.expectError(error.UnsupportedIndexDtype, loadPhonIndexMeta(allocator, io, tmp_root, expected_sha));

    // Fail-closed: invalid i8_scale
    try writeFileBytes(io, meta_path,
        \\{"schema_version":"panini-phon-index/v1","dims":128,"dtype":"i8","available_dtypes":["i8"],"i8_scale":0.0,"rows":10,"model_schema_sha256":"454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676","embed_mode":"ipa"}
    );
    try std.testing.expectError(error.InvalidScale, loadPhonIndexMeta(allocator, io, tmp_root, expected_sha));

    // MappedVectorIndex: 128d i8 round-trip + wrong-dim guard + ids.jsonl with "kind" field
    {
        var payload: [3 * 128]u8 = @splat(0);
        payload[0 * 128 + 0] = @bitCast(@as(i8, 40));
        payload[1 * 128 + 0] = @bitCast(@as(i8, 127));
        payload[2 * 128 + 0] = @bitCast(@as(i8, 80));
        const npy_bytes = try buildTestNpy(allocator, 3, 128, .i8, &payload);
        defer allocator.free(npy_bytes);

        const npy_path = try std.fmt.allocPrint(allocator, "{s}/phonetic_128d_i8.npy", .{tmp_root});
        defer allocator.free(npy_path);
        try writeFileBytes(io, npy_path, npy_bytes);

        // Invalid scale fails closed at open()
        try std.testing.expectError(error.InvalidScale, MappedVectorIndex.open(io, npy_path, 0.0));

        const idx = try MappedVectorIndex.open(io, npy_path, kDefaultI8Scale128);
        defer idx.deinit(io);
        try std.testing.expectEqual(@as(usize, 128), idx.dims);
        try std.testing.expectEqual(@as(usize, 3), idx.rows);
        try std.testing.expectEqual(NpyDtype.i8, idx.dtype);

        var q128: [128]f32 = @splat(0.0);
        q128[0] = 1.0;
        const hits = try idx.searchTopK128(allocator, &q128, 2, 1);
        defer allocator.free(hits);
        try std.testing.expectEqual(@as(usize, 2), hits.len);
        try std.testing.expectEqual(@as(usize, 1), hits[0].row);
        try std.testing.expectEqual(@as(usize, 2), hits[1].row);

        // Calling searchTopK256 on 128d index fails closed
        var q256: [256]f32 = @splat(0.0);
        q256[0] = 1.0;
        try std.testing.expectError(error.InvalidNpyShape, idx.searchTopK256(allocator, &q256, 2, 1));

        // resolveHitsFromIdsJsonl ignores extra "kind" field cleanly
        const ids_path = try std.fmt.allocPrint(allocator, "{s}/ids.jsonl", .{tmp_root});
        defer allocator.free(ids_path);
        try writeFileBytes(
            io,
            ids_path,
            "{\"row\":0,\"entry_id\":10,\"key_slp1\":\"a\",\"key_iast\":\"a\",\"kind\":\"stem\"}\n" ++
                "{\"row\":1,\"entry_id\":20,\"key_slp1\":\"rAma\",\"key_iast\":\"rāma\",\"kind\":\"lemma\"}\n" ++
                "{\"row\":2,\"entry_id\":30,\"key_slp1\":\"rAmaH\",\"key_iast\":\"rāmaḥ\",\"kind\":\"form\"}\n",
        );
        const resolved = try resolveHitsFromIdsJsonl(io, allocator, ids_path, hits);
        defer {
            for (resolved) |*r| r.deinit(allocator);
            allocator.free(resolved);
        }
        try std.testing.expectEqual(@as(u64, 20), resolved[0].entry_id);
        try std.testing.expectEqualStrings("rAma", resolved[0].key_slp1);
        try std.testing.expectEqual(@as(u64, 30), resolved[1].entry_id);
        try std.testing.expectEqualStrings("rAmaH", resolved[1].key_slp1);
    }

    // MappedVectorIndex: 256d f16 round-trip + wrong-dim guard
    {
        var payload: [2 * 256 * 2]u8 = @splat(0);
        const h0: [2]u8 = @bitCast(@as(f16, 0.25));
        const h1: [2]u8 = @bitCast(@as(f16, 0.90));
        @memcpy(payload[0..2], &h0);
        @memcpy(payload[256 * 2 .. 256 * 2 + 2], &h1);
        const npy_bytes = try buildTestNpy(allocator, 2, 256, .f16, &payload);
        defer allocator.free(npy_bytes);

        const npy_path = try std.fmt.allocPrint(allocator, "{s}/phonetic_256d_fp16.npy", .{tmp_root});
        defer allocator.free(npy_path);
        try writeFileBytes(io, npy_path, npy_bytes);

        const idx = try MappedVectorIndex.open(io, npy_path, 0.0);
        defer idx.deinit(io);
        try std.testing.expectEqual(@as(usize, 256), idx.dims);
        try std.testing.expectEqual(NpyDtype.f16, idx.dtype);

        var q256: [256]f32 = @splat(0.0);
        q256[0] = 1.0;
        const hits = try idx.searchTopK256(allocator, &q256, 2, 1);
        defer allocator.free(hits);
        try std.testing.expectEqual(@as(usize, 1), hits[0].row);
        try std.testing.expectApproxEqAbs(@as(f32, 0.90), hits[0].score, 1e-3);

        var q128: [128]f32 = @splat(0.0);
        try std.testing.expectError(error.InvalidNpyShape, idx.searchTopK128(allocator, &q128, 1, 1));
    }
}
