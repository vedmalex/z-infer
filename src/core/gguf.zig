const std = @import("std");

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

    pub fn numElements(self: TensorView) error{Overflow}!usize {
        var n: usize = 1;
        var i: u32 = 0;
        while (i < self.n_dims) : (i += 1) {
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
            .q8_0 => blk: {
                if (ne % 32 != 0) return error.InvalidTensorShape;
                break :blk std.math.mul(usize, ne / 32, @sizeOf(BlockQ8_0));
            },
            else => error.UnsupportedDtype,
        };
    }

    pub fn asF32Ptr(self: TensorView) [*]align(1) const f32 {
        std.debug.assert(self.dtype == .f32);
        return @ptrCast(self.data.ptr);
    }

    pub fn asQ8_0Ptr(self: TensorView) [*]align(1) const BlockQ8_0 {
        std.debug.assert(self.dtype == .q8_0);
        return @ptrCast(self.data.ptr);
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
        if (self.pos + n > self.buf.len) return error.UnexpectedEof;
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
        return self.readBytes(@intCast(len));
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

    const q8_tv = TensorView{ .name = "q", .n_dims = 1, .dims = .{ 64, 1, 1, 1 }, .dtype = .q8_0, .data = &.{} };
    try std.testing.expectEqual(@as(usize, 2 * @sizeOf(BlockQ8_0)), try q8_tv.byteSize());

    const bad_q8 = TensorView{ .name = "bad_q", .n_dims = 1, .dims = .{ 33, 1, 1, 1 }, .dtype = .q8_0, .data = &.{} };
    try std.testing.expectError(error.InvalidTensorShape, bad_q8.byteSize());

    const bad_dtype = TensorView{ .name = "u", .n_dims = 1, .dims = .{ 32, 1, 1, 1 }, .dtype = .q4_0, .data = &.{} };
    try std.testing.expectError(error.UnsupportedDtype, bad_dtype.byteSize());

    const overflow_tv = TensorView{ .name = "ov", .n_dims = 2, .dims = .{ std.math.maxInt(u64), 2, 1, 1 }, .dtype = .f32, .data = &.{} };
    try std.testing.expectError(error.Overflow, overflow_tv.byteSize());
}
