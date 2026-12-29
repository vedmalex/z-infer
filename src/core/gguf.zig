const std = @import("std");
const metal_gguf = @import("metal_gguf.zig");

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    _,
};

pub const BlockQ4_0 = extern struct {
    d: f16,
    qs: [16]u8,

    comptime {
        std.debug.assert(@sizeOf(BlockQ4_0) == 18);
    }
};

pub const BlockQ5_0 = extern struct {
    d: f16,
    qh: [4]u8,
    qs: [16]u8,

    comptime {
        std.debug.assert(@sizeOf(BlockQ5_0) == 22);
    }
};

pub const BlockQ8_0 = extern struct {
    d: f16,
    qs: [32]i8,

    comptime {
        std.debug.assert(@sizeOf(BlockQ8_0) == 34);
    }
};

pub const TensorView = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64,
    dtype: GgmlType,
    data: []const u8,

    pub fn numElements(self: TensorView) error{ Overflow, InvalidTensorShape }!usize {
        if (self.n_dims == 0) return 1;
        if (self.n_dims > 4) return error.InvalidTensorShape;
        var n: usize = 1;
        var i: u32 = 0;
        while (i < self.n_dims) : (i += 1) {
            if (self.dims[i] == 0) return error.InvalidTensorShape;
            const dim: usize = std.math.cast(usize, self.dims[i]) orelse return error.Overflow;
            n = try std.math.mul(usize, n, dim);
        }
        return n;
    }

    pub fn byteSize(self: TensorView) error{ UnsupportedDtype, InvalidTensorShape, Overflow }!usize {
        const ne = try self.numElements();
        return switch (self.dtype) {
            .f32 => std.math.mul(usize, ne, 4),
            .f16 => std.math.mul(usize, ne, 2),
            .q4_0 => blk: {
                if (self.dims[0] % 32 != 0 or ne % 32 != 0) return error.InvalidTensorShape;
                break :blk std.math.mul(usize, ne / 32, @sizeOf(BlockQ4_0));
            },
            .q5_0 => blk: {
                if (self.dims[0] % 32 != 0 or ne % 32 != 0) return error.InvalidTensorShape;
                break :blk std.math.mul(usize, ne / 32, @sizeOf(BlockQ5_0));
            },
            .q8_0 => blk: {
                if (self.dims[0] % 32 != 0 or ne % 32 != 0) return error.InvalidTensorShape;
                break :blk std.math.mul(usize, ne / 32, @sizeOf(BlockQ8_0));
            },
            else => error.UnsupportedDtype,
        };
    }

    pub fn asF32Ptr(self: TensorView) [*]align(1) const f32 {
        std.debug.assert(self.dtype == .f32);
        return @ptrCast(self.data.ptr);
    }

    pub fn asF16Ptr(self: TensorView) [*]align(1) const f16 {
        std.debug.assert(self.dtype == .f16);
        return @ptrCast(self.data.ptr);
    }

    pub fn asQ4_0Ptr(self: TensorView) [*]align(1) const BlockQ4_0 {
        std.debug.assert(self.dtype == .q4_0);
        return @ptrCast(self.data.ptr);
    }

    pub fn asQ5_0Ptr(self: TensorView) [*]align(1) const BlockQ5_0 {
        std.debug.assert(self.dtype == .q5_0);
        return @ptrCast(self.data.ptr);
    }

    pub fn asQ8_0Ptr(self: TensorView) [*]align(1) const BlockQ8_0 {
        std.debug.assert(self.dtype == .q8_0);
        return @ptrCast(self.data.ptr);
    }

    pub fn copyToF32(self: TensorView, allocator: std.mem.Allocator) ![]f32 {
        const ne = try self.numElements();
        switch (self.dtype) {
            .f32 => {
                const nbytes = try std.math.mul(usize, ne, 4);
                if (self.data.len < nbytes) return error.TruncatedTensorData;
                const out = try allocator.alloc(f32, ne);
                const src = self.asF32Ptr();
                for (out, 0..ne) |*dst, i| dst.* = src[i];
                return out;
            },
            .f16 => {
                const nbytes = try std.math.mul(usize, ne, 2);
                if (self.data.len < nbytes) return error.TruncatedTensorData;
                const out = try allocator.alloc(f32, ne);
                const src = self.asF16Ptr();
                for (out, 0..ne) |*dst, i| dst.* = @floatCast(src[i]);
                return out;
            },
            .q4_0 => {
                const nbytes = try self.byteSize();
                if (self.data.len < nbytes) return error.TruncatedTensorData;
                const out = try allocator.alloc(f32, ne);
                const src = self.asQ4_0Ptr();
                const n_blocks = ne / 32;
                var b: usize = 0;
                while (b < n_blocks) : (b += 1) {
                    const blk = src[b];
                    const d: f32 = @floatCast(blk.d);
                    const base = b * 32;
                    for (0..16) |j| {
                        const lo: i32 = @as(i32, blk.qs[j] & 0x0F) - 8;
                        const hi: i32 = @as(i32, blk.qs[j] >> 4) - 8;
                        out[base + j] = @as(f32, @floatFromInt(lo)) * d;
                        out[base + 16 + j] = @as(f32, @floatFromInt(hi)) * d;
                    }
                }
                return out;
            },
            .q5_0 => {
                const nbytes = try self.byteSize();
                if (self.data.len < nbytes) return error.TruncatedTensorData;
                const out = try allocator.alloc(f32, ne);
                const src = self.asQ5_0Ptr();
                const n_blocks = ne / 32;
                var b: usize = 0;
                while (b < n_blocks) : (b += 1) {
                    const blk = src[b];
                    const d: f32 = @floatCast(blk.d);
                    const qh: u32 = std.mem.readInt(u32, &blk.qh, .little);
                    const base = b * 32;
                    for (0..16) |j| {
                        const xh_0: i32 = @intCast(((qh >> @intCast(j)) & 1) << 4);
                        const xh_1: i32 = @intCast(((qh >> @intCast(j + 16)) & 1) << 4);
                        const lo: i32 = (@as(i32, blk.qs[j] & 0x0F) | xh_0) - 16;
                        const hi: i32 = (@as(i32, blk.qs[j] >> 4) | xh_1) - 16;
                        out[base + j] = @as(f32, @floatFromInt(lo)) * d;
                        out[base + 16 + j] = @as(f32, @floatFromInt(hi)) * d;
                    }
                }
                return out;
            },
            .q8_0 => {
                const nbytes = try self.byteSize();
                if (self.data.len < nbytes) return error.TruncatedTensorData;
                const out = try allocator.alloc(f32, ne);
                const src = self.asQ8_0Ptr();
                const n_blocks = ne / 32;
                var b: usize = 0;
                while (b < n_blocks) : (b += 1) {
                    const blk = src[b];
                    const d: f32 = @floatCast(blk.d);
                    const base = b * 32;
                    for (0..32) |j| {
                        out[base + j] = @as(f32, @floatFromInt(blk.qs[j])) * d;
                    }
                }
                return out;
            },
            else => return error.UnsupportedDtype,
        }
    }
};

pub const MetaValue = union(enum) {
    u32: u32,
    i32: i32,
    u64: u64,
    f32: f32,
    bool: bool,
    string: []const u8,
    string_array: []const []const u8,
    u32_array: []const u32,
};

fn freeMetaValue(allocator: std.mem.Allocator, v: MetaValue) void {
    switch (v) {
        .string_array => |arr| if (arr.len > 0) allocator.free(arr),
        .u32_array => |arr| if (arr.len > 0) allocator.free(arr),
        else => {},
    }
}

fn putMetadata(allocator: std.mem.Allocator, map: *std.StringHashMapUnmanaged(MetaValue), key: []const u8, val: MetaValue) !void {
    const gop = try map.getOrPut(allocator, key);
    if (gop.found_existing) {
        freeMetaValue(allocator, gop.value_ptr.*);
    }
    gop.value_ptr.* = val;
}

pub const GenericGguf = struct {
    allocator: std.mem.Allocator,
    bytes: []const u8,
    mapped: ?[]align(std.heap.page_size_min) const u8 = null,
    owns_mmap: bool = false,
    metadata: std.StringHashMapUnmanaged(MetaValue) = .{},
    tensors: std.StringHashMapUnmanaged(TensorView) = .{},
    tokens: [][]const u8 = &.{},
    has_tokens_array: bool = false,

    pub const OpenOptions = struct {
        register_metal: bool = true,
    };

    pub fn open(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !GenericGguf {
        return openWithOptions(allocator, io, path, .{ .register_metal = true });
    }

    pub fn openWithOptions(allocator: std.mem.Allocator, io: std.Io, path: []const u8, opts: OpenOptions) !GenericGguf {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const stat = try file.stat(io);
        const file_size: usize = @intCast(stat.size);
        if (file_size < 24) return error.InvalidGgufFile;

        const mapped = try std.posix.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        var gguf = try initFromBytes(allocator, mapped);
        gguf.mapped = mapped;
        gguf.owns_mmap = true;
        if (opts.register_metal and file_size >= 4 * 1024 * 1024) {
            metal_gguf.registerMmapRegion(mapped.ptr, file_size);
        }
        return gguf;
    }

    pub fn initFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !GenericGguf {
        if (bytes.len < 24) return error.InvalidGgufFile;

        var r = Cursor{ .buf = bytes, .pos = 0 };

        const magic = try r.readBytes(4);
        if (!std.mem.eql(u8, magic, "GGUF")) return error.InvalidGgufMagic;

        const version = try r.readInt(u32);
        if (version != 3) return error.UnsupportedGgufVersion;

        const n_tensors = try r.readInt(u64);
        const n_kv = try r.readInt(u64);

        var metadata: std.StringHashMapUnmanaged(MetaValue) = .{};
        errdefer {
            var it = metadata.valueIterator();
            while (it.next()) |v| freeMetaValue(allocator, v.*);
            metadata.deinit(allocator);
        }

        var tensors: std.StringHashMapUnmanaged(TensorView) = .{};
        errdefer tensors.deinit(allocator);

        var tokens: [][]const u8 = &.{};
        errdefer if (tokens.len > 0) allocator.free(tokens);
        var has_tokens_array = false;

        var alignment: usize = 32;

        var kv_i: u64 = 0;
        while (kv_i < n_kv) : (kv_i += 1) {
            const key = try r.readString();
            const vtype = try r.readInt(u32);

            switch (vtype) {
                4 => {
                    const val = try r.readInt(u32);
                    if (std.mem.eql(u8, key, "general.alignment") and val > 0 and std.math.isPowerOfTwo(val)) {
                        alignment = @intCast(val);
                    }
                    try putMetadata(allocator, &metadata, key, .{ .u32 = val });
                },
                5 => {
                    const val = try r.readInt(i32);
                    try putMetadata(allocator, &metadata, key, .{ .i32 = val });
                },
                6 => {
                    const val = try r.readF32();
                    try putMetadata(allocator, &metadata, key, .{ .f32 = val });
                },
                7 => {
                    const val = (try r.readInt(u8)) != 0;
                    try putMetadata(allocator, &metadata, key, .{ .bool = val });
                },
                8 => {
                    const val = try r.readString();
                    try putMetadata(allocator, &metadata, key, .{ .string = val });
                },
                9 => {
                    const et = try r.readInt(u32);
                    const len = try r.readInt(u64);
                    if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and et == 8) {
                        if (tokens.len > 0) {
                            allocator.free(tokens);
                            tokens = &.{};
                        }
                        const tok_len = std.math.cast(usize, len) orelse return error.Overflow;
                        const min_bytes = try std.math.mul(usize, tok_len, 8);
                        if (min_bytes > r.buf.len - r.pos) return error.UnexpectedEof;
                        if (tok_len > 0) {
                            tokens = try allocator.alloc([]const u8, tok_len);
                            for (tokens) |*slot| {
                                slot.* = try r.readString();
                            }
                        }
                        has_tokens_array = true;
                    } else if (et == 8) {
                        const arr_len = std.math.cast(usize, len) orelse return error.Overflow;
                        const min_bytes = try std.math.mul(usize, arr_len, 8);
                        if (min_bytes > r.buf.len - r.pos) return error.UnexpectedEof;
                        const arr: [][]const u8 = if (arr_len > 0) try allocator.alloc([]const u8, arr_len) else &.{};
                        errdefer if (arr.len > 0) allocator.free(arr);
                        for (arr) |*slot| {
                            slot.* = try r.readString();
                        }
                        try putMetadata(allocator, &metadata, key, .{ .string_array = arr });
                    } else if (et == 4) {
                        const arr_len = std.math.cast(usize, len) orelse return error.Overflow;
                        const total_bytes = try std.math.mul(usize, arr_len, 4);
                        if (total_bytes > r.buf.len - r.pos) return error.UnexpectedEof;
                        const arr: []u32 = if (arr_len > 0) try allocator.alloc(u32, arr_len) else &.{};
                        errdefer if (arr.len > 0) allocator.free(arr);
                        for (arr) |*slot| {
                            slot.* = try r.readInt(u32);
                        }
                        try putMetadata(allocator, &metadata, key, .{ .u32_array = arr });
                    } else {
                        const fixed_size: usize = switch (et) {
                            0, 1, 7 => 1,
                            2, 3 => 2,
                            4, 5, 6 => 4,
                            10, 11, 12 => 8,
                            else => 0,
                        };
                        if (fixed_size > 0) {
                            const skip_len = try std.math.mul(usize, std.math.cast(usize, len) orelse return error.Overflow, fixed_size);
                            _ = try r.readBytes(skip_len);
                        } else {
                            var j: u64 = 0;
                            while (j < len) : (j += 1) {
                                try r.skipValue(et);
                            }
                        }
                    }
                },
                10 => {
                    const val = try r.readInt(u64);
                    if (std.mem.eql(u8, key, "general.alignment") and val > 0 and std.math.isPowerOfTwo(val)) {
                        alignment = std.math.cast(usize, val) orelse return error.Overflow;
                    }
                    try putMetadata(allocator, &metadata, key, .{ .u64 = val });
                },
                else => try r.skipValue(vtype),
            }
        }

        const RawTensor = struct {
            name: []const u8,
            n_dims: u32,
            dims: [4]u64,
            dtype: GgmlType,
            offset: u64,
        };
        var raw_tensors: std.ArrayList(RawTensor) = .empty;
        defer raw_tensors.deinit(allocator);

        var ti: u64 = 0;
        while (ti < n_tensors) : (ti += 1) {
            const name = try r.readString();
            const n_dims = try r.readInt(u32);
            if (n_dims > 4) return error.TooManyDims;
            var dims: [4]u64 = .{ 1, 1, 1, 1 };
            var d: u32 = 0;
            while (d < n_dims) : (d += 1) {
                dims[d] = try r.readInt(u64);
            }
            const dtype: GgmlType = @enumFromInt(try r.readInt(u32));
            const offset = try r.readInt(u64);
            try raw_tensors.append(allocator, .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .dtype = dtype,
                .offset = offset,
            });
        }

        const data_start = std.mem.alignForward(usize, r.pos, alignment);
        if (data_start > bytes.len) return error.TruncatedGgufFile;

        for (raw_tensors.items) |rt| {
            const off = std.math.cast(usize, rt.offset) orelse return error.Overflow;
            const abs_off = try std.math.add(usize, data_start, off);
            var tv = TensorView{
                .name = rt.name,
                .n_dims = rt.n_dims,
                .dims = rt.dims,
                .dtype = rt.dtype,
                .data = &.{},
            };
            if (tv.byteSize()) |nbytes| {
                const end_off = try std.math.add(usize, abs_off, nbytes);
                if (end_off > bytes.len) return error.TruncatedTensorData;
                tv.data = bytes[abs_off..end_off];
            } else |err| switch (err) {
                error.UnsupportedDtype => {
                    tv.data = &.{};
                },
                else => return err,
            }
            try tensors.put(allocator, rt.name, tv);
        }

        return GenericGguf{
            .allocator = allocator,
            .bytes = bytes,
            .mapped = null,
            .owns_mmap = false,
            .metadata = metadata,
            .tensors = tensors,
            .tokens = tokens,
            .has_tokens_array = has_tokens_array,
        };
    }

    pub fn deinit(self: *GenericGguf) void {
        if (self.tokens.len > 0) self.allocator.free(self.tokens);
        self.tokens = &.{};
        self.has_tokens_array = false;
        var it = self.metadata.valueIterator();
        while (it.next()) |v| freeMetaValue(self.allocator, v.*);
        self.metadata.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        if (self.owns_mmap) {
            if (self.mapped) |m| {
                metal_gguf.unregisterMmapRegionIfReady(m.ptr, m.len);
                std.posix.munmap(m);
            }
            self.mapped = null;
            self.owns_mmap = false;
        }
        self.bytes = &.{};
    }

    /// Lazily register small mmap'd GGUF files (< 4 MiB) with Metal on demand,
    /// without paying Metal shader compilation overhead during CPU-only loads.
    /// Idempotent: duplicate regions are deduplicated inside `metal_gguf`.
    pub fn ensureMetalRegistered(self: *const GenericGguf) void {
        if (self.owns_mmap) {
            if (self.mapped) |m| {
                if (m.len >= 16 * 1024) {
                    metal_gguf.registerMmapRegion(m.ptr, m.len);
                }
            }
        }
    }

    pub fn getString(self: *const GenericGguf, key: []const u8) ?[]const u8 {
        if (self.metadata.get(key)) |v| {
            return switch (v) {
                .string => |s| s,
                else => null,
            };
        }
        return null;
    }

    pub fn getU32(self: *const GenericGguf, key: []const u8, default: u32) u32 {
        if (self.metadata.get(key)) |v| {
            return switch (v) {
                .u32 => |x| x,
                .u64 => |x| std.math.cast(u32, x) orelse default,
                else => default,
            };
        }
        return default;
    }

    pub fn getF32(self: *const GenericGguf, key: []const u8, default: f32) f32 {
        if (self.metadata.get(key)) |v| {
            return switch (v) {
                .f32 => |x| x,
                else => default,
            };
        }
        return default;
    }

    pub fn getU32Opt(self: *const GenericGguf, key: []const u8) ?u32 {
        const v = self.metadata.get(key) orelse return null;
        return switch (v) {
            .u32 => |x| x,
            else => null,
        };
    }

    pub fn getI32Opt(self: *const GenericGguf, key: []const u8) ?i32 {
        const v = self.metadata.get(key) orelse return null;
        return switch (v) {
            .i32 => |x| x,
            else => null,
        };
    }

    pub fn getF32Opt(self: *const GenericGguf, key: []const u8) ?f32 {
        const v = self.metadata.get(key) orelse return null;
        return switch (v) {
            .f32 => |x| x,
            else => null,
        };
    }

    pub fn getBoolOpt(self: *const GenericGguf, key: []const u8) ?bool {
        const v = self.metadata.get(key) orelse return null;
        return switch (v) {
            .bool => |x| x,
            else => null,
        };
    }

    pub fn getU64Opt(self: *const GenericGguf, key: []const u8) ?u64 {
        const v = self.metadata.get(key) orelse return null;
        return switch (v) {
            .u64 => |x| x,
            else => null,
        };
    }

    pub fn getStringArray(self: *const GenericGguf, key: []const u8) ?[]const []const u8 {
        if (self.metadata.get(key)) |v| {
            return switch (v) {
                .string_array => |arr| arr,
                else => null,
            };
        }
        if (self.has_tokens_array and std.mem.eql(u8, key, "tokenizer.ggml.tokens")) {
            return self.tokens;
        }
        return null;
    }

    pub fn getU32Array(self: *const GenericGguf, key: []const u8) ?[]const u32 {
        if (self.metadata.get(key)) |v| {
            return switch (v) {
                .u32_array => |arr| arr,
                else => null,
            };
        }
        return null;
    }

    pub fn getTensor(self: *const GenericGguf, name: []const u8) ?TensorView {
        return self.tensors.get(name);
    }

    pub fn requireTensor(self: *const GenericGguf, name: []const u8) !TensorView {
        const tv = self.tensors.get(name) orelse return error.MissingTensor;
        const nbytes = try tv.byteSize();
        if (nbytes > 0 and tv.data.len < nbytes) return error.TruncatedTensorData;
        return tv;
    }
};

pub const ModelConfig = struct {
    block_count: u32 = 24,
    context_length: u32 = 2048,
    embedding_length: u32 = 768,
    feed_forward_length: u32 = 1152,
    head_count: u32 = 3,
    head_count_kv: u32 = 1,
    key_length: u32 = 256,
    value_length: u32 = 256,
    sliding_window: u32 = 512,
    rope_freq_base: f32 = 1_000_000.0,
    rope_freq_base_swa: f32 = 10_000.0,
    rms_eps: f32 = 1e-6,
    dense_2_in: u32 = 768,
    dense_2_out: u32 = 3072,
    dense_3_in: u32 = 3072,
    dense_3_out: u32 = 768,
    pooling_type: u32 = 1,

    // Tokenizer metadata
    vocab_size: u32 = 0,
    tokens_blob: []const u8 = &.{},
    scores_bytes: []const u8 = &.{},
    token_types_bytes: []const u8 = &.{},
    bos_token_id: u32 = 2,
    eos_token_id: u32 = 1,
    unk_token_id: u32 = 3,
    pad_token_id: u32 = 0,
    add_bos_token: bool = true,
    add_eos_token: bool = true,
    add_space_prefix: bool = false,
};

pub const LayerTensors = struct {
    attn_norm: TensorView = undefined,
    attn_q: TensorView = undefined,
    attn_k: TensorView = undefined,
    attn_v: TensorView = undefined,
    attn_q_norm: TensorView = undefined,
    attn_k_norm: TensorView = undefined,
    attn_output: TensorView = undefined,
    post_attention_norm: TensorView = undefined,
    ffn_norm: TensorView = undefined,
    ffn_gate: TensorView = undefined,
    ffn_up: TensorView = undefined,
    ffn_down: TensorView = undefined,
    post_ffw_norm: TensorView = undefined,
};

pub const MaxLayers = 64;

pub const GgufFile = struct {
    mapped: []align(std.heap.page_size_min) const u8,
    config: ModelConfig,
    token_embd: TensorView,
    output_norm: TensorView,
    dense_2: TensorView,
    dense_3: TensorView,
    layers: [MaxLayers]LayerTensors,

    pub fn open(io: std.Io, path: []const u8) !GgufFile {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const stat = try file.stat(io);
        const file_size: usize = @intCast(stat.size);
        if (file_size < 24) return error.InvalidGgufFile;

        const mapped = try std.posix.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        return parse(mapped);
    }

    pub fn close(self: *GgufFile) void {
        std.posix.munmap(self.mapped);
        self.mapped = &.{};
    }

    fn parse(mapped: []align(std.heap.page_size_min) const u8) !GgufFile {
        var r = Cursor{ .buf = mapped, .pos = 0 };

        const magic = try r.readBytes(4);
        if (!std.mem.eql(u8, magic, "GGUF")) return error.InvalidGgufMagic;

        const version = try r.readInt(u32);
        if (version != 3) return error.UnsupportedGgufVersion;

        const n_tensors = try r.readInt(u64);
        const n_kv = try r.readInt(u64);

        var config = ModelConfig{};
        var alignment: usize = 32;

        var kv_i: u64 = 0;
        while (kv_i < n_kv) : (kv_i += 1) {
            const key = try r.readString();
            const vtype = try r.readInt(u32);

            if (std.mem.eql(u8, key, "general.alignment")) {
                alignment = @intCast(try r.readU32OrU64(vtype));
            } else if (std.mem.eql(u8, key, "gemma-embedding.block_count")) {
                config.block_count = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.context_length")) {
                config.context_length = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.embedding_length")) {
                config.embedding_length = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.feed_forward_length")) {
                config.feed_forward_length = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.attention.head_count")) {
                config.head_count = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.attention.head_count_kv")) {
                config.head_count_kv = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.attention.key_length")) {
                config.key_length = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.attention.value_length")) {
                config.value_length = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.attention.sliding_window")) {
                config.sliding_window = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.rope.freq_base")) {
                config.rope_freq_base = try r.readF32();
            } else if (std.mem.eql(u8, key, "gemma-embedding.rope.freq_base_swa")) {
                config.rope_freq_base_swa = try r.readF32();
            } else if (std.mem.eql(u8, key, "gemma-embedding.attention.layer_norm_rms_epsilon")) {
                config.rms_eps = try r.readF32();
            } else if (std.mem.eql(u8, key, "gemma-embedding.dense_2_feat_in")) {
                config.dense_2_in = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.dense_2_feat_out")) {
                config.dense_2_out = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.dense_3_feat_in")) {
                config.dense_3_in = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.dense_3_feat_out")) {
                config.dense_3_out = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "gemma-embedding.pooling_type")) {
                config.pooling_type = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.bos_token_id")) {
                config.bos_token_id = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id")) {
                config.eos_token_id = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.unknown_token_id")) {
                config.unk_token_id = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.padding_token_id")) {
                config.pad_token_id = try r.readInt(u32);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.add_bos_token")) {
                config.add_bos_token = (try r.readInt(u8)) != 0;
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.add_eos_token")) {
                config.add_eos_token = (try r.readInt(u8)) != 0;
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.add_space_prefix")) {
                config.add_space_prefix = (try r.readInt(u8)) != 0;
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens")) {
                if (vtype != 9) return error.InvalidMetadataType;
                const et = try r.readInt(u32);
                const len = try r.readInt(u64);
                if (et != 8) return error.InvalidMetadataType;
                const start = r.pos;
                var j: u64 = 0;
                while (j < len) : (j += 1) {
                    _ = try r.readString();
                }
                config.vocab_size = @intCast(len);
                config.tokens_blob = mapped[start..r.pos];
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.scores")) {
                if (vtype != 9) return error.InvalidMetadataType;
                const et = try r.readInt(u32);
                const len = try r.readInt(u64);
                if (et != 6) return error.InvalidMetadataType;
                config.scores_bytes = try r.readBytes(@intCast(len * 4));
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.token_type")) {
                if (vtype != 9) return error.InvalidMetadataType;
                const et = try r.readInt(u32);
                const len = try r.readInt(u64);
                if (et != 5) return error.InvalidMetadataType;
                config.token_types_bytes = try r.readBytes(@intCast(len * 4));
            } else {
                try r.skipValue(vtype);
            }
        }

        if (config.block_count > MaxLayers) return error.TooManyLayers;

        // First pass: collect raw tensor metadata
        const RawTensor = struct {
            name: []const u8,
            n_dims: u32,
            dims: [4]u64,
            dtype: GgmlType,
            offset: u64,
        };
        var raw_tensors: [512]RawTensor = undefined;
        if (n_tensors > raw_tensors.len) return error.TooManyTensors;

        var ti: usize = 0;
        while (ti < n_tensors) : (ti += 1) {
            const name = try r.readString();
            const n_dims = try r.readInt(u32);
            if (n_dims > 4) return error.TooManyDims;
            var dims: [4]u64 = .{ 1, 1, 1, 1 };
            var d: u32 = 0;
            while (d < n_dims) : (d += 1) {
                dims[d] = try r.readInt(u64);
            }
            const dtype: GgmlType = @enumFromInt(try r.readInt(u32));
            const offset = try r.readInt(u64);
            raw_tensors[ti] = .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .dtype = dtype,
                .offset = offset,
            };
        }

        const data_start = std.mem.alignForward(usize, r.pos, alignment);
        if (data_start > mapped.len) return error.TruncatedGgufFile;

        var result = GgufFile{
            .mapped = mapped,
            .config = config,
            .token_embd = undefined,
            .output_norm = undefined,
            .dense_2 = undefined,
            .dense_3 = undefined,
            .layers = undefined,
        };

        var found_mask: u8 = 0;
        for (raw_tensors[0..@intCast(n_tensors)]) |rt| {
            const abs_off = data_start + @as(usize, @intCast(rt.offset));
            var tv = TensorView{
                .name = rt.name,
                .n_dims = rt.n_dims,
                .dims = rt.dims,
                .dtype = rt.dtype,
                .data = &.{},
            };
            const nbytes = try tv.byteSize();
            if (abs_off + nbytes > mapped.len) return error.TruncatedTensorData;
            tv.data = mapped[abs_off .. abs_off + nbytes];

            if (std.mem.eql(u8, rt.name, "token_embd.weight")) {
                result.token_embd = tv;
                found_mask |= 1;
            } else if (std.mem.eql(u8, rt.name, "output_norm.weight")) {
                result.output_norm = tv;
                found_mask |= 2;
            } else if (std.mem.eql(u8, rt.name, "dense_2.weight")) {
                result.dense_2 = tv;
                found_mask |= 4;
            } else if (std.mem.eql(u8, rt.name, "dense_3.weight")) {
                result.dense_3 = tv;
                found_mask |= 8;
            } else if (std.mem.startsWith(u8, rt.name, "blk.")) {
                const rest = rt.name[4..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const layer_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch continue;
                if (layer_idx >= config.block_count) continue;
                const field = rest[dot + 1 ..];
                var layer = &result.layers[layer_idx];
                if (std.mem.eql(u8, field, "attn_norm.weight")) {
                    layer.attn_norm = tv;
                } else if (std.mem.eql(u8, field, "attn_q.weight")) {
                    layer.attn_q = tv;
                } else if (std.mem.eql(u8, field, "attn_k.weight")) {
                    layer.attn_k = tv;
                } else if (std.mem.eql(u8, field, "attn_v.weight")) {
                    layer.attn_v = tv;
                } else if (std.mem.eql(u8, field, "attn_q_norm.weight")) {
                    layer.attn_q_norm = tv;
                } else if (std.mem.eql(u8, field, "attn_k_norm.weight")) {
                    layer.attn_k_norm = tv;
                } else if (std.mem.eql(u8, field, "attn_output.weight")) {
                    layer.attn_output = tv;
                } else if (std.mem.eql(u8, field, "post_attention_norm.weight")) {
                    layer.post_attention_norm = tv;
                } else if (std.mem.eql(u8, field, "ffn_norm.weight")) {
                    layer.ffn_norm = tv;
                } else if (std.mem.eql(u8, field, "ffn_gate.weight")) {
                    layer.ffn_gate = tv;
                } else if (std.mem.eql(u8, field, "ffn_up.weight")) {
                    layer.ffn_up = tv;
                } else if (std.mem.eql(u8, field, "ffn_down.weight")) {
                    layer.ffn_down = tv;
                } else if (std.mem.eql(u8, field, "post_ffw_norm.weight")) {
                    layer.post_ffw_norm = tv;
                }
            }
        }

        if (found_mask != 15) return error.MissingRequiredTensor;
        return result;
    }
};

const Cursor = struct {
    buf: []const u8,
    pos: usize,

    fn readBytes(self: *Cursor, n: usize) ![]const u8 {
        if (n > self.buf.len - self.pos) return error.UnexpectedEof;
        const out = self.buf[self.pos .. self.pos + n];
        self.pos += n;
        return out;
    }

    fn readInt(self: *Cursor, comptime T: type) !T {
        const bytes = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, bytes[0..@sizeOf(T)], .little);
    }

    fn readF32(self: *Cursor) !f32 {
        const bits = try self.readInt(u32);
        return @bitCast(bits);
    }

    fn readU32OrU64(self: *Cursor, vtype: u32) !u64 {
        return switch (vtype) {
            4 => try self.readInt(u32),
            10 => try self.readInt(u64),
            else => error.InvalidMetadataType,
        };
    }

    fn readString(self: *Cursor) ![]const u8 {
        const len = try self.readInt(u64);
        const n = std.math.cast(usize, len) orelse return error.Overflow;
        return self.readBytes(n);
    }

    fn skipValue(self: *Cursor, vtype: u32) !void {
        switch (vtype) {
            0, 1, 7 => _ = try self.readBytes(1),
            2, 3 => _ = try self.readBytes(2),
            4, 5, 6 => _ = try self.readBytes(4),
            10, 11, 12 => _ = try self.readBytes(8),
            8 => _ = try self.readString(),
            9 => {
                const et = try self.readInt(u32);
                const len = try self.readInt(u64);
                const fixed_size: usize = switch (et) {
                    0, 1, 7 => 1,
                    2, 3 => 2,
                    4, 5, 6 => 4,
                    10, 11, 12 => 8,
                    else => 0,
                };
                if (fixed_size > 0) {
                    _ = try self.readBytes(@intCast(len * fixed_size));
                } else {
                    var i: u64 = 0;
                    while (i < len) : (i += 1) {
                        try self.skipValue(et);
                    }
                }
            },
            else => return error.UnknownMetadataType,
        }
    }
};

test "TensorView.byteSize: valid dtypes, UnsupportedDtype, InvalidTensorShape, Overflow" {
    const f32_tv = TensorView{ .name = "w", .n_dims = 2, .dims = .{ 4, 8, 1, 1 }, .dtype = .f32, .data = &.{} };
    try std.testing.expectEqual(@as(usize, 128), try f32_tv.byteSize());

    const q4_tv = TensorView{ .name = "q4", .n_dims = 1, .dims = .{ 64, 1, 1, 1 }, .dtype = .q4_0, .data = &.{} };
    try std.testing.expectEqual(@as(usize, 2 * @sizeOf(BlockQ4_0)), try q4_tv.byteSize());

    const bad_q4 = TensorView{ .name = "bad_q4", .n_dims = 1, .dims = .{ 33, 1, 1, 1 }, .dtype = .q4_0, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, bad_q4.byteSize());

    const q5_tv = TensorView{ .name = "q5", .n_dims = 1, .dims = .{ 64, 1, 1, 1 }, .dtype = .q5_0, .data = &.{} };
    try std.testing.expectEqual(@as(usize, 2 * @sizeOf(BlockQ5_0)), try q5_tv.byteSize());

    const bad_q5 = TensorView{ .name = "bad_q5", .n_dims = 1, .dims = .{ 33, 1, 1, 1 }, .dtype = .q5_0, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, bad_q5.byteSize());

    const q8_tv = TensorView{ .name = "q", .n_dims = 1, .dims = .{ 64, 1, 1, 1 }, .dtype = .q8_0, .data = &.{} };
    try std.testing.expectEqual(@as(usize, 2 * @sizeOf(BlockQ8_0)), try q8_tv.byteSize());

    const bad_q8 = TensorView{ .name = "bad_q", .n_dims = 1, .dims = .{ 33, 1, 1, 1 }, .dtype = .q8_0, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, bad_q8.byteSize());

    const bad_dtype = TensorView{ .name = "u", .n_dims = 1, .dims = .{ 32, 1, 1, 1 }, .dtype = .q4_1, .data = &.{} };
    try std.testing.expectError(error.UnsupportedDtype, bad_dtype.byteSize());

    const overflow_tv = TensorView{ .name = "ov", .n_dims = 2, .dims = .{ std.math.maxInt(u64), 2, 1, 1 }, .dtype = .f32, .data = &.{} };
    try std.testing.expectError(error.Overflow, overflow_tv.byteSize());
}

fn appendInt(list: *std.ArrayList(u8), allocator: std.mem.Allocator, comptime T: type, val: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, val, .little);
    try list.appendSlice(allocator, &buf);
}

fn appendString(list: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try appendInt(list, allocator, u64, s.len);
    try list.appendSlice(allocator, s);
}

test "GenericGguf.initFromBytes: metadata, f32/f16 copyToF32, MissingTensor, UnsupportedGgufVersion" {
    const allocator = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    // Header: magic, version=3, n_tensors=2, n_kv=4
    try buf.appendSlice(allocator, "GGUF");
    try appendInt(&buf, allocator, u32, 3);
    try appendInt(&buf, allocator, u64, 2);
    try appendInt(&buf, allocator, u64, 4);

    // KV 0: u32
    try appendString(&buf, allocator, "model.d_model");
    try appendInt(&buf, allocator, u32, 4);
    try appendInt(&buf, allocator, u32, 512);

    // KV 1: f32
    try appendString(&buf, allocator, "model.rope_base");
    try appendInt(&buf, allocator, u32, 6);
    try appendInt(&buf, allocator, u32, @bitCast(@as(f32, 10000.0)));

    // KV 2: string
    try appendString(&buf, allocator, "general.architecture");
    try appendInt(&buf, allocator, u32, 8);
    try appendString(&buf, allocator, "sortformer");

    // KV 3: array of u32 (should be skipped without error)
    try appendString(&buf, allocator, "general.skip_arr");
    try appendInt(&buf, allocator, u32, 9);
    try appendInt(&buf, allocator, u32, 4);
    try appendInt(&buf, allocator, u64, 2);
    try appendInt(&buf, allocator, u32, 11);
    try appendInt(&buf, allocator, u32, 22);

    // Tensor 0: "w_f32", dims=[2], f32, offset=0
    try appendString(&buf, allocator, "w_f32");
    try appendInt(&buf, allocator, u32, 1);
    try appendInt(&buf, allocator, u64, 2);
    try appendInt(&buf, allocator, u32, @intFromEnum(GgmlType.f32));
    try appendInt(&buf, allocator, u64, 0);

    // Tensor 1: "w_f16", dims=[2], f16, offset=32
    try appendString(&buf, allocator, "w_f16");
    try appendInt(&buf, allocator, u32, 1);
    try appendInt(&buf, allocator, u64, 2);
    try appendInt(&buf, allocator, u32, @intFromEnum(GgmlType.f16));
    try appendInt(&buf, allocator, u64, 32);

    // Align to 32 bytes
    const aligned = std.mem.alignForward(usize, buf.items.len, 32);
    try buf.appendNTimes(allocator, 0, aligned - buf.items.len);

    // Data for w_f32 (8 bytes) + 24 bytes padding
    try appendInt(&buf, allocator, u32, @bitCast(@as(f32, 1.5)));
    try appendInt(&buf, allocator, u32, @bitCast(@as(f32, -2.25)));
    try buf.appendNTimes(allocator, 0, 24);

    // Data for w_f16 (4 bytes)
    try appendInt(&buf, allocator, u16, @bitCast(@as(f16, 3.5)));
    try appendInt(&buf, allocator, u16, @bitCast(@as(f16, -0.5)));

    var gguf = try GenericGguf.initFromBytes(allocator, buf.items);
    defer gguf.deinit();

    try std.testing.expectEqual(@as(u32, 512), gguf.getU32("model.d_model", 0));
    try std.testing.expectEqual(@as(u32, 99), gguf.getU32("missing.key", 99));
    try std.testing.expectApproxEqAbs(@as(f32, 10000.0), gguf.getF32("model.rope_base", 0.0), 1e-6);
    try std.testing.expectEqualStrings("sortformer", gguf.metadata.get("general.architecture").?.string);

    const tv32 = try gguf.requireTensor("w_f32");
    const vals32 = try tv32.copyToF32(allocator);
    defer allocator.free(vals32);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), vals32[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.25), vals32[1], 1e-6);

    const tv16 = try gguf.requireTensor("w_f16");
    const vals16 = try tv16.copyToF32(allocator);
    defer allocator.free(vals16);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), vals16[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), vals16[1], 1e-3);

    try std.testing.expectError(error.MissingTensor, gguf.requireTensor("does.not.exist"));

    // UnsupportedGgufVersion check
    var bad_ver = try allocator.dupe(u8, buf.items);
    defer allocator.free(bad_ver);
    std.mem.writeInt(u32, bad_ver[4..8], 2, .little);
    try std.testing.expectError(error.UnsupportedGgufVersion, GenericGguf.initFromBytes(allocator, bad_ver));
}

test "GenericGguf: getString and tokenizer.ggml.tokens array parsing" {
    const allocator = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    // Header: magic, version=3, n_tensors=0, n_kv=3
    try buf.appendSlice(allocator, "GGUF");
    try appendInt(&buf, allocator, u32, 3);
    try appendInt(&buf, allocator, u64, 0);
    try appendInt(&buf, allocator, u64, 3);

    // KV 0: string
    try appendString(&buf, allocator, "general.architecture");
    try appendInt(&buf, allocator, u32, 8);
    try appendString(&buf, allocator, "gigaam");

    // KV 1: u32 (non-string for getString null check)
    try appendString(&buf, allocator, "gigaam.d_model");
    try appendInt(&buf, allocator, u32, 4);
    try appendInt(&buf, allocator, u32, 768);

    // KV 2: tokenizer.ggml.tokens (array of strings)
    try appendString(&buf, allocator, "tokenizer.ggml.tokens");
    try appendInt(&buf, allocator, u32, 9);
    try appendInt(&buf, allocator, u32, 8);
    try appendInt(&buf, allocator, u64, 3);
    try appendString(&buf, allocator, "<unk>");
    try appendString(&buf, allocator, "\xe2\x96\x81привет");
    try appendString(&buf, allocator, "мир");

    const aligned = std.mem.alignForward(usize, buf.items.len, 32);
    try buf.appendNTimes(allocator, 0, aligned - buf.items.len);

    var gguf = try GenericGguf.initFromBytes(allocator, buf.items);
    defer gguf.deinit();

    try std.testing.expectEqualStrings("gigaam", gguf.getString("general.architecture").?);
    try std.testing.expect(gguf.getString("gigaam.d_model") == null);
    try std.testing.expect(gguf.getString("missing.key") == null);

    try std.testing.expectEqual(@as(usize, 3), gguf.tokens.len);
    try std.testing.expectEqualStrings("<unk>", gguf.tokens[0]);
    try std.testing.expectEqualStrings("\xe2\x96\x81привет", gguf.tokens[1]);
    try std.testing.expectEqualStrings("мир", gguf.tokens[2]);
}

test "W17-A gguf: TensorView shape guards (n_dims == 0, dims[i] == 0, q8_0/q5_0 dims[0] % 32 != 0)" {
    // n_dims == 0 or > 4 -> InvalidTensorShape
    const zero_ndims = TensorView{ .name = "z0", .n_dims = 0, .dims = .{ 4, 1, 1, 1 }, .dtype = .f32, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, zero_ndims.numElements());
    try std.testing.expectError(error.InvalidTensorShape, zero_ndims.byteSize());

    const five_ndims = TensorView{ .name = "z5", .n_dims = 5, .dims = .{ 2, 2, 2, 2 }, .dtype = .f32, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, five_ndims.numElements());
    try std.testing.expectError(error.InvalidTensorShape, five_ndims.byteSize());

    // dims[i] == 0 -> InvalidTensorShape
    const zero_dim0 = TensorView{ .name = "d0", .n_dims = 2, .dims = .{ 0, 8, 1, 1 }, .dtype = .f32, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, zero_dim0.numElements());
    try std.testing.expectError(error.InvalidTensorShape, zero_dim0.byteSize());

    const zero_dim1 = TensorView{ .name = "d1", .n_dims = 2, .dims = .{ 8, 0, 1, 1 }, .dtype = .f16, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, zero_dim1.numElements());
    try std.testing.expectError(error.InvalidTensorShape, zero_dim1.byteSize());

    // dims = [16, 2] => ne = 32, but dims[0] % 32 != 0 -> MUST fail closed for both q8_0 and q5_0!
    const bad_q8_ne0 = TensorView{ .name = "bad_q8_ne0", .n_dims = 2, .dims = .{ 16, 2, 1, 1 }, .dtype = .q8_0, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, bad_q8_ne0.byteSize());

    const bad_q5_ne0 = TensorView{ .name = "bad_q5_ne0", .n_dims = 2, .dims = .{ 16, 2, 1, 1 }, .dtype = .q5_0, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, bad_q5_ne0.byteSize());

    // Valid [32, 2] passes for both q8_0 and q5_0
    const ok_q8 = TensorView{ .name = "ok_q8", .n_dims = 2, .dims = .{ 32, 2, 1, 1 }, .dtype = .q8_0, .data = &.{} };
    try std.testing.expectEqual(@as(usize, 2 * @sizeOf(BlockQ8_0)), try ok_q8.byteSize());

    const ok_q5 = TensorView{ .name = "ok_q5", .n_dims = 2, .dims = .{ 32, 2, 1, 1 }, .dtype = .q5_0, .data = &.{} };
    try std.testing.expectEqual(@as(usize, 2 * @sizeOf(BlockQ5_0)), try ok_q5.byteSize());
}

test "W17-A gguf: asF16Ptr, copyToF32 on q8_0, and GenericGguf optional getters" {
    const allocator = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    // Header: magic, version=3, n_tensors=2 (f16 + q8_0), n_kv=5 (u32, i32, f32, bool, u64)
    try buf.appendSlice(allocator, "GGUF");
    try appendInt(&buf, allocator, u32, 3);
    try appendInt(&buf, allocator, u64, 2);
    try appendInt(&buf, allocator, u64, 5);

    // KV 0: u32
    try appendString(&buf, allocator, "panini.d_model");
    try appendInt(&buf, allocator, u32, 4);
    try appendInt(&buf, allocator, u32, 256);

    // KV 1: i32
    try appendString(&buf, allocator, "panini.offset");
    try appendInt(&buf, allocator, u32, 5);
    try appendInt(&buf, allocator, i32, -42);

    // KV 2: f32
    try appendString(&buf, allocator, "panini.eps");
    try appendInt(&buf, allocator, u32, 6);
    try appendInt(&buf, allocator, u32, @bitCast(@as(f32, 1e-5)));

    // KV 3: bool
    try appendString(&buf, allocator, "panini.flag");
    try appendInt(&buf, allocator, u32, 7);
    try buf.append(allocator, 1);

    // KV 4: u64 (must NOT be returned by getU32Opt!)
    try appendString(&buf, allocator, "panini.big_u64");
    try appendInt(&buf, allocator, u32, 10);
    try appendInt(&buf, allocator, u64, 123);

    // Tensor 0: "w_f16", dims=[4], f16, offset=0 (8 bytes -> padded to 32)
    try appendString(&buf, allocator, "w_f16");
    try appendInt(&buf, allocator, u32, 1);
    try appendInt(&buf, allocator, u64, 4);
    try appendInt(&buf, allocator, u32, @intFromEnum(GgmlType.f16));
    try appendInt(&buf, allocator, u64, 0);

    // Tensor 1: "w_q8", dims=[32, 2], q8_0, offset=32 (2 * 34 = 68 bytes)
    try appendString(&buf, allocator, "w_q8");
    try appendInt(&buf, allocator, u32, 2);
    try appendInt(&buf, allocator, u64, 32);
    try appendInt(&buf, allocator, u64, 2);
    try appendInt(&buf, allocator, u32, @intFromEnum(GgmlType.q8_0));
    try appendInt(&buf, allocator, u64, 32);

    // Align to 32 bytes
    const aligned = std.mem.alignForward(usize, buf.items.len, 32);
    try buf.appendNTimes(allocator, 0, aligned - buf.items.len);

    // Data for w_f16 (4 x f16 = 8 bytes) + 24 bytes padding
    const f16_vals = [_]f16{ 1.25, -0.5, 0.0, 4.75 };
    for (f16_vals) |v| {
        try appendInt(&buf, allocator, u16, @bitCast(v));
    }
    try buf.appendNTimes(allocator, 0, 24);

    // Data for w_q8: 2 BlockQ8_0 blocks
    var blk0 = BlockQ8_0{ .d = @floatCast(@as(f32, 0.5)), .qs = undefined };
    var blk1 = BlockQ8_0{ .d = @floatCast(@as(f32, 0.25)), .qs = undefined };
    for (0..32) |j| {
        blk0.qs[j] = @intCast(@as(i32, @intCast(j)) - 16);
        blk1.qs[j] = @intCast(31 - @as(i32, @intCast(j)));
    }
    try buf.appendSlice(allocator, std.mem.asBytes(&blk0));
    try buf.appendSlice(allocator, std.mem.asBytes(&blk1));

    var g = try GenericGguf.initFromBytes(allocator, buf.items);
    defer g.deinit();

    // ensureMetalRegistered must be safe no-op when not mmap'd
    g.ensureMetalRegistered();

    // Optional getters: strict type match
    try std.testing.expectEqual(@as(?u32, 256), g.getU32Opt("panini.d_model"));
    try std.testing.expectEqual(@as(?u32, null), g.getU32Opt("panini.big_u64"));
    try std.testing.expectEqual(@as(?u32, null), g.getU32Opt("panini.offset"));
    try std.testing.expectEqual(@as(?u32, null), g.getU32Opt("missing"));

    try std.testing.expectEqual(@as(?i32, -42), g.getI32Opt("panini.offset"));
    try std.testing.expectEqual(@as(?i32, null), g.getI32Opt("panini.d_model"));
    try std.testing.expectEqual(@as(?i32, null), g.getI32Opt("missing"));

    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), g.getF32Opt("panini.eps").?, 1e-9);
    try std.testing.expectEqual(@as(?f32, null), g.getF32Opt("panini.d_model"));
    try std.testing.expectEqual(@as(?f32, null), g.getF32Opt("missing"));

    try std.testing.expectEqual(@as(?bool, true), g.getBoolOpt("panini.flag"));
    try std.testing.expectEqual(@as(?bool, null), g.getBoolOpt("panini.d_model"));
    try std.testing.expectEqual(@as(?bool, null), g.getBoolOpt("missing"));

    try std.testing.expectEqual(@as(?u64, 123), g.getU64Opt("panini.big_u64"));
    try std.testing.expectEqual(@as(?u64, null), g.getU64Opt("panini.d_model"));
    try std.testing.expectEqual(@as(?u64, null), g.getU64Opt("missing"));

    // Existing getU32 still casts u64 for backward compatibility
    try std.testing.expectEqual(@as(u32, 123), g.getU32("panini.big_u64", 0));

    // asF16Ptr check
    const tv_f16 = try g.requireTensor("w_f16");
    const f16_ptr = tv_f16.asF16Ptr();
    for (f16_vals, 0..) |expected, idx| {
        try std.testing.expectEqual(expected, f16_ptr[idx]);
    }

    // copyToF32 on q8_0
    const tv_q8 = try g.requireTensor("w_q8");
    const deq = try tv_q8.copyToF32(allocator);
    defer allocator.free(deq);
    try std.testing.expectEqual(@as(usize, 64), deq.len);
    for (0..32) |j| {
        const exp0: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(j)) - 16)) * 0.5;
        const exp1: f32 = @as(f32, @floatFromInt(31 - @as(i32, @intCast(j)))) * 0.25;
        try std.testing.expectApproxEqAbs(exp0, deq[j], 1e-5);
        try std.testing.expectApproxEqAbs(exp1, deq[32 + j], 1e-5);
    }

    // copyToF32 on truncated q8_0 fails closed with TruncatedTensorData
    var trunc_q8 = tv_q8;
    trunc_q8.data = tv_q8.data[0 .. tv_q8.data.len - 1];
    try std.testing.expectError(error.TruncatedTensorData, trunc_q8.copyToF32(allocator));
}

test "W19-A1 gguf: BlockQ4_0 and BlockQ5_0 byteSize, asQ4_0Ptr, copyToF32, and shape guards" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 18), @sizeOf(BlockQ4_0));

    // dims[0] % 32 != 0 fails closed for q4_0 even if ne % 32 == 0
    const bad_q4_ne0 = TensorView{ .name = "bad_q4_ne0", .n_dims = 2, .dims = .{ 16, 2, 1, 1 }, .dtype = .q4_0, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, bad_q4_ne0.byteSize());

    // Build a Q4_0 block covering all 16 nibble values (0..15 -> -8..+7) in both lo and hi halves
    var blk_q4 = BlockQ4_0{
        .d = @floatCast(@as(f32, 0.25)),
        .qs = undefined,
    };
    for (0..16) |j| {
        const lo: u8 = @intCast(j); // 0..15 -> -8..+7
        const hi: u8 = @intCast(15 - j); // 15..0 -> +7..-8
        blk_q4.qs[j] = lo | (hi << 4);
    }

    const q4_bytes = std.mem.asBytes(&blk_q4);
    const tv_q4 = TensorView{
        .name = "w_q4",
        .n_dims = 1,
        .dims = .{ 32, 1, 1, 1 },
        .dtype = .q4_0,
        .data = q4_bytes,
    };
    try std.testing.expectEqual(@as(usize, 18), try tv_q4.byteSize());
    try std.testing.expectEqual(blk_q4.qs[7], tv_q4.asQ4_0Ptr()[0].qs[7]);

    const deq_q4 = try tv_q4.copyToF32(allocator);
    defer allocator.free(deq_q4);
    try std.testing.expectEqual(@as(usize, 32), deq_q4.len);
    for (0..16) |j| {
        const exp_lo: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(j)) - 8)) * 0.25;
        const exp_hi: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(15 - j)) - 8)) * 0.25;
        try std.testing.expectApproxEqAbs(exp_lo, deq_q4[j], 1e-6);
        try std.testing.expectApproxEqAbs(exp_hi, deq_q4[16 + j], 1e-6);
    }

    var trunc_q4 = tv_q4;
    trunc_q4.data = q4_bytes[0 .. q4_bytes.len - 1];
    try std.testing.expectError(error.TruncatedTensorData, trunc_q4.copyToF32(allocator));

    // Build a Q5_0 block covering all 32 values (-16..+15) and verify copyToF32
    var blk_q5 = BlockQ5_0{
        .d = @floatCast(@as(f32, 0.5)),
        .qh = .{ 0, 0, 0, 0 },
        .qs = @splat(0),
    };
    var qh_u32: u32 = 0;
    for (0..16) |j| {
        const v0: u32 = @intCast(j); // 0..15 -> -16..-1
        const v1: u32 = @intCast(j + 16); // 16..31 -> 0..+15
        blk_q5.qs[j] = @intCast((v0 & 0x0F) | ((v1 & 0x0F) << 4));
        if ((v0 & 0x10) != 0) qh_u32 |= (@as(u32, 1) << @intCast(j));
        if ((v1 & 0x10) != 0) qh_u32 |= (@as(u32, 1) << @intCast(j + 16));
    }
    std.mem.writeInt(u32, &blk_q5.qh, qh_u32, .little);

    const q5_bytes = std.mem.asBytes(&blk_q5);
    const tv_q5 = TensorView{
        .name = "w_q5",
        .n_dims = 1,
        .dims = .{ 32, 1, 1, 1 },
        .dtype = .q5_0,
        .data = q5_bytes,
    };
    const deq_q5 = try tv_q5.copyToF32(allocator);
    defer allocator.free(deq_q5);
    for (0..32) |i| {
        const exp: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 16)) * 0.5;
        try std.testing.expectApproxEqAbs(exp, deq_q5[i], 1e-6);
    }

    var trunc_q5 = tv_q5;
    trunc_q5.data = q5_bytes[0 .. q5_bytes.len - 1];
    try std.testing.expectError(error.TruncatedTensorData, trunc_q5.copyToF32(allocator));
}

test "W19-A1 gguf: getStringArray and getU32Array parsing, unaligned LE decode, and 0 leaks" {
    const allocator = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    // Header: magic, version=3, n_tensors=0, n_kv=6
    try buf.appendSlice(allocator, "GGUF");
    try appendInt(&buf, allocator, u32, 3);
    try appendInt(&buf, allocator, u64, 0);
    try appendInt(&buf, allocator, u64, 6);

    // KV 0: 1-byte string key to force subsequent u32_array to an unaligned byte offset
    try appendString(&buf, allocator, "a");
    try appendInt(&buf, allocator, u32, 8);
    try appendString(&buf, allocator, "x");

    // KV 1: string_array (merges)
    try appendString(&buf, allocator, "tokenizer.ggml.merges");
    try appendInt(&buf, allocator, u32, 9);
    try appendInt(&buf, allocator, u32, 8);
    try appendInt(&buf, allocator, u64, 3);
    try appendString(&buf, allocator, "a b");
    try appendString(&buf, allocator, "c d");
    try appendString(&buf, allocator, "п р");

    // KV 2: u32_array (unaligned offset in buffer)
    try appendString(&buf, allocator, "qwen3_tts.speakers.ids");
    try appendInt(&buf, allocator, u32, 9);
    try appendInt(&buf, allocator, u32, 4);
    try appendInt(&buf, allocator, u64, 4);
    try appendInt(&buf, allocator, u32, 3001);
    try appendInt(&buf, allocator, u32, 3002);
    try appendInt(&buf, allocator, u32, 0xDEADBEEF);
    try appendInt(&buf, allocator, u32, 42);

    // KV 3: empty string_array
    try appendString(&buf, allocator, "empty.strings");
    try appendInt(&buf, allocator, u32, 9);
    try appendInt(&buf, allocator, u32, 8);
    try appendInt(&buf, allocator, u64, 0);

    // KV 4: empty u32_array
    try appendString(&buf, allocator, "empty.u32s");
    try appendInt(&buf, allocator, u32, 9);
    try appendInt(&buf, allocator, u32, 4);
    try appendInt(&buf, allocator, u64, 0);

    // KV 5: duplicate key overwriting u32_array -> must not leak old slice
    try appendString(&buf, allocator, "qwen3_tts.speakers.ids");
    try appendInt(&buf, allocator, u32, 9);
    try appendInt(&buf, allocator, u32, 4);
    try appendInt(&buf, allocator, u64, 2);
    try appendInt(&buf, allocator, u32, 2069);
    try appendInt(&buf, allocator, u32, 3007);

    const aligned = std.mem.alignForward(usize, buf.items.len, 32);
    try buf.appendNTimes(allocator, 0, aligned - buf.items.len);

    var g = try GenericGguf.initFromBytes(allocator, buf.items);
    defer g.deinit();

    const merges = g.getStringArray("tokenizer.ggml.merges").?;
    try std.testing.expectEqual(@as(usize, 3), merges.len);
    try std.testing.expectEqualStrings("a b", merges[0]);
    try std.testing.expectEqualStrings("c d", merges[1]);
    try std.testing.expectEqualStrings("п р", merges[2]);

    const spk_ids = g.getU32Array("qwen3_tts.speakers.ids").?;
    try std.testing.expectEqualSlices(u32, &[_]u32{ 2069, 3007 }, spk_ids);

    try std.testing.expectEqual(@as(usize, 0), g.getStringArray("empty.strings").?.len);
    try std.testing.expectEqual(@as(usize, 0), g.getU32Array("empty.u32s").?.len);

    // Type mismatch & missing keys return null
    try std.testing.expect(g.getStringArray("qwen3_tts.speakers.ids") == null);
    try std.testing.expect(g.getU32Array("tokenizer.ggml.merges") == null);
    try std.testing.expect(g.getStringArray("missing") == null);
    try std.testing.expect(g.getU32Array("missing") == null);

    // Truncated GGUF mid-array must fail closed with 0 leaks
    try std.testing.expectError(error.UnexpectedEof, GenericGguf.initFromBytes(allocator, buf.items[0..80]));
}
