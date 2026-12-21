const std = @import("std");

pub const Dtype = enum {
    f32,
    f16,
    bf16,
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    bool_,

    pub fn parseDtype(s: []const u8) error{UnsupportedDtype}!Dtype {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "I16")) return .i16;
        if (std.mem.eql(u8, s, "U16")) return .u16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "U64")) return .u64;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_;
        return error.UnsupportedDtype;
    }

    pub fn byteWidth(self: Dtype) usize {
        return switch (self) {
            .f32, .i32, .u32 => 4,
            .f16, .bf16, .i16, .u16 => 2,
            .i8, .u8, .bool_ => 1,
            .i64, .u64 => 8,
        };
    }
};

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Dequantizes a single row of MLX affine 8-bit quantized weights into `out[0..in_dim]`.
/// Each `u32` packs 4 little-endian `u8` values; each group of `group_size` elements
/// shares a BF16 scale and BF16 bias: `val = @as(f32, @floatFromInt(q)) * scale + bias`.
pub fn dequantMlxAffine8BitRow(
    out: []f32,
    packed_u32: [*]align(1) const u32,
    scales_bf16: [*]align(1) const u16,
    biases_bf16: [*]align(1) const u16,
    in_dim: usize,
    group_size: usize,
) void {
    std.debug.assert(out.len >= in_dim);
    std.debug.assert(group_size > 0);
    if (in_dim == 0) return;

    const V4 = @Vector(4, f32);
    const n_groups = (in_dim + group_size - 1) / group_size;

    if (group_size % 4 == 0) {
        for (0..n_groups) |g| {
            const g_start = g * group_size;
            const g_end = @min(g_start + group_size, in_dim);
            const scale = bf16ToF32(scales_bf16[g]);
            const bias = bf16ToF32(biases_bf16[g]);
            const scale_v: V4 = @splat(scale);
            const bias_v: V4 = @splat(bias);

            var i = g_start;
            while (i + 4 <= g_end) : (i += 4) {
                const w = packed_u32[i / 4];
                const q_v: V4 = .{
                    @floatFromInt(@as(u8, @truncate(w))),
                    @floatFromInt(@as(u8, @truncate(w >> 8))),
                    @floatFromInt(@as(u8, @truncate(w >> 16))),
                    @floatFromInt(@as(u8, @truncate(w >> 24))),
                };
                const res = @mulAdd(V4, q_v, scale_v, bias_v);
                out[i..][0..4].* = res;
            }
            while (i < g_end) : (i += 1) {
                const w = packed_u32[i / 4];
                const shift: u5 = @intCast((i % 4) * 8);
                const q: u8 = @truncate(w >> shift);
                out[i] = @as(f32, @floatFromInt(q)) * scale + bias;
            }
        }
    } else {
        for (0..n_groups) |g| {
            const g_start = g * group_size;
            const g_end = @min(g_start + group_size, in_dim);
            const scale = bf16ToF32(scales_bf16[g]);
            const bias = bf16ToF32(biases_bf16[g]);
            for (g_start..g_end) |i| {
                const w = packed_u32[i / 4];
                const shift: u5 = @intCast((i % 4) * 8);
                const q: u8 = @truncate(w >> shift);
                out[i] = @as(f32, @floatFromInt(q)) * scale + bias;
            }
        }
    }
}

pub const TensorInfo = struct {
    name: []const u8,
    dtype: Dtype,
    n_dims: u8,
    dims: [4]usize,
    data: []const u8,

    pub fn numElements(self: TensorInfo) error{Overflow}!usize {
        var n: usize = 1;
        var i: u8 = 0;
        while (i < self.n_dims) : (i += 1) {
            n = try std.math.mul(usize, n, self.dims[i]);
        }
        return n;
    }

    pub fn copyToF32(self: TensorInfo, allocator: std.mem.Allocator) ![]f32 {
        const ne = try self.numElements();
        const nbytes = try std.math.mul(usize, ne, self.dtype.byteWidth());
        if (self.data.len < nbytes) return error.TruncatedTensorData;

        switch (self.dtype) {
            .f32 => {
                const out = try allocator.alloc(f32, ne);
                const src: [*]align(1) const f32 = @ptrCast(self.data.ptr);
                for (out, 0..ne) |*dst, i| dst.* = src[i];
                return out;
            },
            .f16 => {
                const out = try allocator.alloc(f32, ne);
                const src: [*]align(1) const f16 = @ptrCast(self.data.ptr);
                for (out, 0..ne) |*dst, i| dst.* = @floatCast(src[i]);
                return out;
            },
            .bf16 => {
                const out = try allocator.alloc(f32, ne);
                const src: [*]align(1) const u16 = @ptrCast(self.data.ptr);
                for (out, 0..ne) |*dst, i| dst.* = bf16ToF32(src[i]);
                return out;
            },
            else => return error.UnsupportedDtype,
        }
    }
};

pub const SafetensorsFile = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    bytes: []const u8,
    mapped: ?[]align(std.heap.page_size_min) const u8 = null,
    owns_mmap: bool = false,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .{},

    pub fn open(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !SafetensorsFile {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const stat = try file.stat(io);
        const file_size: usize = std.math.cast(usize, stat.size) orelse return error.InvalidSafetensorsFile;
        if (file_size < 8) return error.InvalidSafetensorsFile;

        const mapped = try std.posix.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        var sf = try initFromBytes(allocator, mapped);
        sf.mapped = mapped;
        sf.owns_mmap = true;
        return sf;
    }

    pub fn initFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !SafetensorsFile {
        if (bytes.len < 8) return error.InvalidSafetensorsFile;

        const header_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
        const header_len = std.math.cast(usize, header_len_u64) orelse return error.InvalidHeaderLength;
        if (header_len > bytes.len - 8) return error.InvalidHeaderLength;

        const data_start: usize = 8 + header_len;
        const header_bytes = bytes[8..data_start];

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, header_bytes, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidHeaderJson;

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const arena_alloc = arena.allocator();

        var tensors: std.StringHashMapUnmanaged(TensorInfo) = .{};
        errdefer tensors.deinit(allocator);

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;

            if (entry.value_ptr.* != .object) return error.InvalidTensorEntry;
            const obj = entry.value_ptr.*.object;

            const dtype_val = obj.get("dtype") orelse return error.InvalidTensorEntry;
            if (dtype_val != .string) return error.InvalidTensorEntry;
            const dtype = try Dtype.parseDtype(dtype_val.string);

            const shape_val = obj.get("shape") orelse return error.InvalidTensorEntry;
            if (shape_val != .array) return error.InvalidTensorEntry;
            if (shape_val.array.items.len > 4) return error.UnsupportedTensorRank;

            var dims: [4]usize = .{ 0, 0, 0, 0 };
            for (shape_val.array.items, 0..) |dim_v, idx| {
                if (dim_v != .integer or dim_v.integer < 0) return error.InvalidTensorShape;
                dims[idx] = std.math.cast(usize, dim_v.integer) orelse return error.Overflow;
            }
            const n_dims: u8 = @intCast(shape_val.array.items.len);

            const offsets_val = obj.get("data_offsets") orelse return error.InvalidTensorEntry;
            if (offsets_val != .array or offsets_val.array.items.len != 2) return error.InvalidDataOffsets;
            const start_v = offsets_val.array.items[0];
            const end_v = offsets_val.array.items[1];
            if (start_v != .integer or end_v != .integer) return error.InvalidDataOffsets;
            if (start_v.integer < 0 or end_v.integer < 0) return error.InvalidDataOffsets;

            const rel_start = std.math.cast(usize, start_v.integer) orelse return error.InvalidDataOffsets;
            const rel_end = std.math.cast(usize, end_v.integer) orelse return error.InvalidDataOffsets;
            if (rel_start > rel_end) return error.InvalidDataOffsets;
            if (rel_end > bytes.len - data_start) return error.InvalidDataOffsets;

            const name_copy = try arena_alloc.dupe(u8, key);
            const info = TensorInfo{
                .name = name_copy,
                .dtype = dtype,
                .n_dims = n_dims,
                .dims = dims,
                .data = bytes[data_start + rel_start .. data_start + rel_end],
            };
            try tensors.put(allocator, name_copy, info);
        }

        return .{
            .allocator = allocator,
            .arena = arena,
            .bytes = bytes,
            .mapped = null,
            .owns_mmap = false,
            .tensors = tensors,
        };
    }

    pub fn getTensor(self: *const SafetensorsFile, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn requireTensor(self: *const SafetensorsFile, name: []const u8) error{MissingTensor}!TensorInfo {
        return self.tensors.get(name) orelse error.MissingTensor;
    }

    pub fn deinit(self: *SafetensorsFile) void {
        self.tensors.deinit(self.allocator);
        self.arena.deinit();
        if (self.owns_mmap) {
            if (self.mapped) |m| std.posix.munmap(m);
        }
        self.* = undefined;
    }
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    return @truncate(bits >> 16);
}

test "safetensors: synthetic in-memory F32/F16/BF16/U32 + copyToF32 + dequantMlxAffine8BitRow + MissingTensor" {
    const alloc = std.testing.allocator;

    // Build payload:
    // - t_f32: [2] f32 = {1.5, -2.25} (8 bytes, offsets [0, 8])
    // - t_f16: [2] f16 = {0.5, 3.0}   (4 bytes, offsets [8, 12])
    // - t_bf16: [2] bf16 = {2.0, -4.0} (4 bytes, offsets [12, 16])
    // - t_u32: [2] u32 = {0x04030201, 0x08070605} (8 bytes, offsets [16, 24])
    const header_json =
        \\{"__metadata__":{"format":"pt"},"t_f32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"t_f16":{"dtype":"F16","shape":[1,2],"data_offsets":[8,12]},"t_bf16":{"dtype":"BF16","shape":[2],"data_offsets":[12,16]},"t_u32":{"dtype":"U32","shape":[2],"data_offsets":[16,24]}}
    ;

    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(alloc);

    var len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_bytes, header_json.len, .little);
    try buf.appendSlice(alloc, &len_bytes);
    try buf.appendSlice(alloc, header_json);

    // t_f32
    const f32_vals = [_]f32{ 1.5, -2.25 };
    try buf.appendSlice(alloc, std.mem.sliceAsBytes(&f32_vals));

    // t_f16
    const f16_vals = [_]f16{ @floatCast(@as(f32, 0.5)), @floatCast(@as(f32, 3.0)) };
    try buf.appendSlice(alloc, std.mem.sliceAsBytes(&f16_vals));

    // t_bf16
    const bf16_vals = [_]u16{ f32ToBf16(2.0), f32ToBf16(-4.0) };
    try buf.appendSlice(alloc, std.mem.sliceAsBytes(&bf16_vals));

    // t_u32
    const u32_vals = [_]u32{ 0x04030201, 0x08070605 };
    try buf.appendSlice(alloc, std.mem.sliceAsBytes(&u32_vals));

    var sf = try SafetensorsFile.initFromBytes(alloc, buf.items);
    defer sf.deinit();

    try std.testing.expectEqual(@as(usize, 4), sf.tensors.count());
    try std.testing.expect(sf.getTensor("__metadata__") == null);
    try std.testing.expectError(error.MissingTensor, sf.requireTensor("does.not.exist"));

    // F32
    const t_f32 = try sf.requireTensor("t_f32");
    try std.testing.expectEqual(Dtype.f32, t_f32.dtype);
    try std.testing.expectEqual(@as(usize, 2), try t_f32.numElements());
    const f32_out = try t_f32.copyToF32(alloc);
    defer alloc.free(f32_out);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), f32_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.25), f32_out[1], 1e-6);

    // F16
    const t_f16 = try sf.requireTensor("t_f16");
    try std.testing.expectEqual(Dtype.f16, t_f16.dtype);
    try std.testing.expectEqual(@as(u8, 2), t_f16.n_dims);
    try std.testing.expectEqual(@as(usize, 2), try t_f16.numElements());
    const f16_out = try t_f16.copyToF32(alloc);
    defer alloc.free(f16_out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), f16_out[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), f16_out[1], 1e-3);

    // BF16
    const t_bf16 = try sf.requireTensor("t_bf16");
    try std.testing.expectEqual(Dtype.bf16, t_bf16.dtype);
    const bf16_out = try t_bf16.copyToF32(alloc);
    defer alloc.free(bf16_out);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), bf16_out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -4.0), bf16_out[1], 1e-5);

    // U32 + dequantMlxAffine8BitRow (group_size = 4, 2 groups = 8 elements)
    const t_u32 = try sf.requireTensor("t_u32");
    try std.testing.expectEqual(Dtype.u32, t_u32.dtype);
    try std.testing.expectError(error.UnsupportedDtype, t_u32.copyToF32(alloc));

    const scales = [_]u16{ f32ToBf16(0.5), f32ToBf16(2.0) };
    const biases = [_]u16{ f32ToBf16(-1.0), f32ToBf16(10.0) };
    var deq_out: [8]f32 = undefined;
    dequantMlxAffine8BitRow(
        &deq_out,
        @ptrCast(t_u32.data.ptr),
        &scales,
        &biases,
        8,
        4,
    );
    // Group 0: q = {1, 2, 3, 4}, scale = 0.5, bias = -1.0 -> {-0.5, 0.0, 0.5, 1.0}
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), deq_out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), deq_out[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), deq_out[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), deq_out[3], 1e-5);
    // Group 1: q = {5, 6, 7, 8}, scale = 2.0, bias = 10.0 -> {20.0, 22.0, 24.0, 26.0}
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), deq_out[4], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 22.0), deq_out[5], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 24.0), deq_out[6], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 26.0), deq_out[7], 1e-5);
}

test "safetensors: real-file header test on higgs-tts-3-4b-8bit" {
    const path = "/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-8bit/model.safetensors";
    const io = std.testing.io;

    var sf = SafetensorsFile.open(std.testing.allocator, io, path) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer sf.deinit();

    try std.testing.expectEqual(@as(usize, 1433), sf.tensors.count());
    const embed = try sf.requireTensor("backbone.embed_tokens.weight");
    try std.testing.expect(embed.n_dims >= 1);
    try std.testing.expect(embed.data.len > 0);
}
