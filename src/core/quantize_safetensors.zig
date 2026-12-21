const std = @import("std");
const safetensors = @import("safetensors.zig");

pub const QuantizeStats = struct {
    total_tensors: usize,
    quantized_tensors: usize,
    src_bytes: u64,
    dst_bytes: u64,
};

const GROUP_SIZE: usize = 64;

const SrcBits = enum(u8) {
    b4 = 4,
    b6 = 6,
    b8 = 8,
};

const OutputEntry = union(enum) {
    passthrough: safetensors.TensorInfo,
    quantized_triplet: struct {
        weight: safetensors.TensorInfo,
        scales: safetensors.TensorInfo,
        biases: safetensors.TensorInfo,
        src_bits: SrcBits,
        rows: usize,
        cols: usize,
        n_groups: usize,
    },
};

pub inline fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    // Preserve NaN as quiet NaN
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    // Round to nearest even
    const rounding_bias: u32 = 0x0000_7FFF + ((bits >> 16) & 1);
    return @truncate((bits +% rounding_bias) >> 16);
}

fn dtypeToString(dt: safetensors.Dtype) []const u8 {
    return switch (dt) {
        .f32 => "F32",
        .f16 => "F16",
        .bf16 => "BF16",
        .i8 => "I8",
        .u8 => "U8",
        .i16 => "I16",
        .u16 => "U16",
        .i32 => "I32",
        .u32 => "U32",
        .i64 => "I64",
        .u64 => "U64",
        .bool_ => "BOOL",
    };
}

fn readScalarAsF32(info: safetensors.TensorInfo, idx: usize) f32 {
    return switch (info.dtype) {
        .bf16 => {
            const ptr: [*]align(1) const u16 = @ptrCast(info.data.ptr);
            return safetensors.bf16ToF32(ptr[idx]);
        },
        .f16 => {
            const ptr: [*]align(1) const f16 = @ptrCast(info.data.ptr);
            return @floatCast(ptr[idx]);
        },
        .f32 => {
            const ptr: [*]align(1) const f32 = @ptrCast(info.data.ptr);
            return ptr[idx];
        },
        else => 0.0,
    };
}

fn detectSrcBits(packed_cols: usize, cols: usize) ?SrcBits {
    if (cols == 0 or (cols % GROUP_SIZE) != 0) return null;
    if (packed_cols * 8 == cols) return .b4;
    if (packed_cols * 4 == cols) return .b8;
    if (packed_cols * 16 == cols * 3) return .b6;
    return null;
}

fn appendJsonEscaped(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try buf.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try buf.appendSlice(allocator, "\\\""),
            '\\' => try buf.appendSlice(allocator, "\\\\"),
            '\n' => try buf.appendSlice(allocator, "\\n"),
            '\r' => try buf.appendSlice(allocator, "\\r"),
            '\t' => try buf.appendSlice(allocator, "\\t"),
            else => try buf.append(allocator, c),
        }
    }
    try buf.append(allocator, '"');
}

fn appendTensorHeader(
    buf: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    is_first: *bool,
    name: []const u8,
    dtype: safetensors.Dtype,
    dims: []const usize,
    start_off: u64,
    end_off: u64,
) !void {
    if (!is_first.*) {
        try buf.append(allocator, ',');
    }
    is_first.* = false;

    try appendJsonEscaped(buf, allocator, name);
    try buf.appendSlice(allocator, ":{\"dtype\":\"");
    try buf.appendSlice(allocator, dtypeToString(dtype));
    try buf.appendSlice(allocator, "\",\"shape\":[");

    var num_buf: [32]u8 = undefined;
    for (dims, 0..) |d, i| {
        if (i > 0) try buf.append(allocator, ',');
        const s = std.fmt.bufPrint(&num_buf, "{d}", .{d}) catch unreachable;
        try buf.appendSlice(allocator, s);
    }

    try buf.appendSlice(allocator, "],\"data_offsets\":[");
    const s_start = std.fmt.bufPrint(&num_buf, "{d}", .{start_off}) catch unreachable;
    try buf.appendSlice(allocator, s_start);
    try buf.append(allocator, ',');
    const s_end = std.fmt.bufPrint(&num_buf, "{d}", .{end_off}) catch unreachable;
    try buf.appendSlice(allocator, s_end);
    try buf.appendSlice(allocator, "]}");
}

fn copyFileIfExists(io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    const src_file = std.Io.Dir.cwd().openFile(io, src_path, .{ .mode = .read_only }) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer src_file.close(io);

    const stat = try src_file.stat(io);
    const size: usize = std.math.cast(usize, stat.size) orelse return error.FileTooBig;

    const dst_file = try std.Io.Dir.cwd().createFile(io, dst_path, .{ .truncate = true });
    defer dst_file.close(io);

    if (size == 0) return;

    const mapped = try std.posix.mmap(
        null,
        size,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        src_file.handle,
        0,
    );
    defer std.posix.munmap(mapped);

    var wbuf: [16384]u8 = undefined;
    var writer = dst_file.writer(io, &wbuf);
    try writer.interface.writeAll(mapped);
    try writer.interface.flush();
}

fn dequantGroup64(
    out: *[GROUP_SIZE]f32,
    packed_row: [*]align(1) const u32,
    g: usize,
    src_bits: SrcBits,
    src_scale: f32,
    src_bias: f32,
) void {
    switch (src_bits) {
        .b4 => {
            const base = g * 8; // 64 * 4 / 32 = 8 u32s
            for (0..8) |w_i| {
                const word = packed_row[base + w_i];
                inline for (0..8) |j| {
                    const q: u32 = (word >> @as(u5, @intCast(j * 4))) & 0xF;
                    out[w_i * 8 + j] = @as(f32, @floatFromInt(q)) * src_scale + src_bias;
                }
            }
        },
        .b8 => {
            const base = g * 16; // 64 * 8 / 32 = 16 u32s
            for (0..16) |w_i| {
                const word = packed_row[base + w_i];
                inline for (0..4) |j| {
                    const q: u32 = (word >> @as(u5, @intCast(j * 8))) & 0xFF;
                    out[w_i * 4 + j] = @as(f32, @floatFromInt(q)) * src_scale + src_bias;
                }
            }
        },
        .b6 => {
            const base = g * 12; // 64 * 6 / 32 = 12 u32s
            for (0..GROUP_SIZE) |k| {
                const bit_pos = k * 6;
                const w_idx = base + (bit_pos / 32);
                const bit_off: u5 = @intCast(bit_pos % 32);
                const q: u32 = if (bit_off <= 26)
                    (packed_row[w_idx] >> bit_off) & 0x3F
                else blk: {
                    const lo = packed_row[w_idx] >> bit_off;
                    const hi_shift: u5 = @intCast(32 - @as(u6, bit_off));
                    const hi = packed_row[w_idx + 1] << hi_shift;
                    break :blk (lo | hi) & 0x3F;
                };
                out[k] = @as(f32, @floatFromInt(q)) * src_scale + src_bias;
            }
        },
    }
}

/// Requantizes an MLX affine safetensors directory (4-bit / 6-bit / 8-bit) to 2-bit (group_size = 64)
/// for all `backbone.layers.*.weight` linear projections, copying all other tensors byte-for-byte.
pub fn quantizeDirTo2Bit(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_dir: []const u8,
    dst_dir: []const u8,
) !QuantizeStats {
    return quantizeDir(allocator, io, src_dir, dst_dir, 2);
}

/// Requantizes an MLX affine safetensors directory (4-bit / 6-bit / 8-bit) to `target_bits` (2 or 3, group_size = 64)
/// for all `backbone.layers.*.weight` linear projections, copying all other tensors byte-for-byte.
pub fn quantizeDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_dir: []const u8,
    dst_dir: []const u8,
    target_bits: u8,
) !QuantizeStats {
    if (target_bits != 2 and target_bits != 3) return error.UnsupportedTargetBits;

    try std.Io.Dir.cwd().createDirPath(io, dst_dir);

    const aux_files = [_][]const u8{
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    };
    for (aux_files) |fname| {
        const src_p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ src_dir, fname });
        defer allocator.free(src_p);
        const dst_p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dst_dir, fname });
        defer allocator.free(dst_p);
        try copyFileIfExists(io, src_p, dst_p);
    }

    const src_st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{src_dir});
    defer allocator.free(src_st_path);
    const dst_st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dst_dir});
    defer allocator.free(dst_st_path);

    var sf = try safetensors.SafetensorsFile.open(allocator, io, src_st_path);
    defer sf.deinit();

    const src_bytes: u64 = @intCast(sf.bytes.len);

    // Collect and sort all tensor names for deterministic output.
    var names = std.ArrayList([]const u8).empty;
    defer names.deinit(allocator);
    try names.ensureTotalCapacity(allocator, sf.tensors.count());

    var it = sf.tensors.iterator();
    while (it.next()) |entry| {
        names.appendAssumeCapacity(entry.key_ptr.*);
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);

    // Track scales/biases consumed by a quantized_triplet so we don't emit them twice.
    var consumed = std.StringHashMapUnmanaged(void){};
    defer consumed.deinit(allocator);

    var entries = std.ArrayList(OutputEntry).empty;
    defer entries.deinit(allocator);

    var quantized_tensors: usize = 0;

    // First identify all quantizable backbone.layers.*.weight triplets.
    for (names.items) |name| {
        if (!std.mem.startsWith(u8, name, "backbone.layers.")) continue;
        if (!std.mem.endsWith(u8, name, ".weight")) continue;

        const w_info = sf.tensors.get(name) orelse continue;
        if (w_info.dtype != .u32 or w_info.n_dims != 2) continue;

        const prefix = name[0 .. name.len - ".weight".len];
        const scales_name = try std.fmt.allocPrint(allocator, "{s}.scales", .{prefix});
        defer allocator.free(scales_name);
        const biases_name = try std.fmt.allocPrint(allocator, "{s}.biases", .{prefix});
        defer allocator.free(biases_name);

        const s_info = sf.tensors.get(scales_name) orelse continue;
        const b_info = sf.tensors.get(biases_name) orelse continue;

        if (s_info.n_dims != 2 or b_info.n_dims != 2) continue;
        const rows = w_info.dims[0];
        const packed_cols = w_info.dims[1];
        const n_groups = s_info.dims[1];
        if (s_info.dims[0] != rows or b_info.dims[0] != rows or b_info.dims[1] != n_groups) continue;

        const cols = n_groups * GROUP_SIZE;
        const src_bits = detectSrcBits(packed_cols, cols) orelse continue;

        try consumed.put(allocator, w_info.name, {});
        try consumed.put(allocator, s_info.name, {});
        try consumed.put(allocator, b_info.name, {});

        try entries.append(allocator, .{
            .quantized_triplet = .{
                .weight = w_info,
                .scales = s_info,
                .biases = b_info,
                .src_bits = src_bits,
                .rows = rows,
                .cols = cols,
                .n_groups = n_groups,
            },
        });
        quantized_tensors += 1;
    }

    // Add all remaining tensors as byte-for-byte passthrough.
    for (names.items) |name| {
        if (consumed.contains(name)) continue;
        const info = sf.tensors.get(name) orelse continue;
        try entries.append(allocator, .{ .passthrough = info });
    }

    // Build JSON header with exact offsets.
    var header = std.ArrayList(u8).empty;
    defer header.deinit(allocator);
    try header.append(allocator, '{');

    var is_first = true;
    var cur_off: u64 = 0;

    for (entries.items) |entry| {
        switch (entry) {
            .passthrough => |info| {
                const len: u64 = @intCast(info.data.len);
                try appendTensorHeader(
                    &header,
                    allocator,
                    &is_first,
                    info.name,
                    info.dtype,
                    info.dims[0..info.n_dims],
                    cur_off,
                    cur_off + len,
                );
                cur_off += len;
            },
            .quantized_triplet => |q| {
                const w_cols_out = (q.cols * target_bits) / 32;
                const w_len: u64 = @as(u64, q.rows) * @as(u64, w_cols_out) * 4;
                const sb_len: u64 = @as(u64, q.rows) * @as(u64, q.n_groups) * 2;

                const w_dims = [_]usize{ q.rows, w_cols_out };
                const sb_dims = [_]usize{ q.rows, q.n_groups };

                try appendTensorHeader(&header, allocator, &is_first, q.weight.name, .u32, &w_dims, cur_off, cur_off + w_len);
                cur_off += w_len;

                try appendTensorHeader(&header, allocator, &is_first, q.scales.name, .bf16, &sb_dims, cur_off, cur_off + sb_len);
                cur_off += sb_len;

                try appendTensorHeader(&header, allocator, &is_first, q.biases.name, .bf16, &sb_dims, cur_off, cur_off + sb_len);
                cur_off += sb_len;
            },
        }
    }
    try header.append(allocator, '}');

    // Write output safetensors file in streaming fashion.
    const dst_file = try std.Io.Dir.cwd().createFile(io, dst_st_path, .{ .truncate = true });
    defer dst_file.close(io);

    var wbuf: [65536]u8 = undefined;
    var writer = dst_file.writer(io, &wbuf);

    var header_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &header_len_bytes, @intCast(header.items.len), .little);
    try writer.interface.writeAll(&header_len_bytes);
    try writer.interface.writeAll(header.items);

    for (entries.items) |entry| {
        switch (entry) {
            .passthrough => |info| {
                try writer.interface.writeAll(info.data);
            },
            .quantized_triplet => |q| {
                const w_cols_out = (q.cols * target_bits) / 32;
                const row_w_out = try allocator.alloc(u32, w_cols_out);
                defer allocator.free(row_w_out);
                const row_w_bytes = std.mem.sliceAsBytes(row_w_out);

                const total_sb = q.rows * q.n_groups;
                const scales_out = try allocator.alloc(u16, total_sb);
                defer allocator.free(scales_out);
                const biases_out = try allocator.alloc(u16, total_sb);
                defer allocator.free(biases_out);

                const src_packed: [*]align(1) const u32 = @ptrCast(q.weight.data.ptr);
                const src_packed_cols = q.weight.dims[1];
                const max_q: f32 = if (target_bits == 2) 3.0 else 7.0;

                var w_buf: [GROUP_SIZE]f32 = undefined;

                for (0..q.rows) |r| {
                    const row_packed = src_packed + r * src_packed_cols;
                    const sb_row_off = r * q.n_groups;

                    for (0..q.n_groups) |g| {
                        const src_scale = readScalarAsF32(q.scales, sb_row_off + g);
                        const src_bias = readScalarAsF32(q.biases, sb_row_off + g);

                        dequantGroup64(&w_buf, row_packed, g, q.src_bits, src_scale, src_bias);

                        var min_v: f32 = w_buf[0];
                        var max_v: f32 = w_buf[0];
                        for (w_buf[1..]) |v| {
                            if (v < min_v) min_v = v;
                            if (v > max_v) max_v = v;
                        }

                        const new_scale: f32 = if (max_v > min_v) (max_v - min_v) / max_q else 0.0;
                        const new_bias: f32 = min_v;
                        const inv_scale: f32 = if (new_scale > 0.0) 1.0 / new_scale else 0.0;

                        scales_out[sb_row_off + g] = f32ToBf16(new_scale);
                        biases_out[sb_row_off + g] = f32ToBf16(new_bias);

                        if (target_bits == 2) {
                            for (0..4) |c| {
                                var word: u32 = 0;
                                inline for (0..16) |i| {
                                    const v = w_buf[c * 16 + i];
                                    const q2: u32 = if (inv_scale > 0.0) blk: {
                                        const scaled = @round((v - new_bias) * inv_scale);
                                        const clamped = std.math.clamp(scaled, 0.0, 3.0);
                                        break :blk @intFromFloat(clamped);
                                    } else 0;
                                    word |= q2 << @as(u5, @intCast(2 * i));
                                }
                                row_w_out[g * 4 + c] = word;
                            }
                        } else {
                            // 3-bit: 64 weights -> 24 bytes (6 u32 words), 8 weights per 3 bytes.
                            const dst_group = row_w_bytes[g * 24 ..][0..24];
                            for (0..8) |blk_i| {
                                var v24: u32 = 0;
                                inline for (0..8) |j| {
                                    const v = w_buf[blk_i * 8 + j];
                                    const q3: u32 = if (inv_scale > 0.0) blk: {
                                        const scaled = @round((v - new_bias) * inv_scale);
                                        const clamped = std.math.clamp(scaled, 0.0, 7.0);
                                        break :blk @intFromFloat(clamped);
                                    } else 0;
                                    v24 |= q3 << @as(u5, @intCast(3 * j));
                                }
                                dst_group[blk_i * 3 + 0] = @truncate(v24);
                                dst_group[blk_i * 3 + 1] = @truncate(v24 >> 8);
                                dst_group[blk_i * 3 + 2] = @truncate(v24 >> 16);
                            }
                        }
                    }

                    try writer.interface.writeAll(row_w_bytes);
                }

                try writer.interface.writeAll(std.mem.sliceAsBytes(scales_out));
                try writer.interface.writeAll(std.mem.sliceAsBytes(biases_out));
            },
        }
    }

    try writer.interface.flush();

    const dst_bytes: u64 = 8 + @as(u64, @intCast(header.items.len)) + cur_off;

    return .{
        .total_tensors = sf.tensors.count(),
        .quantized_tensors = quantized_tensors,
        .src_bytes = src_bytes,
        .dst_bytes = dst_bytes,
    };
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "quantizeDirTo2Bit: synthetic 4-bit linear + BF16 norm roundtrip" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const tmp_root = "/tmp/z_infer_target/w7b_test";
    const src_dir = "/tmp/z_infer_target/w7b_test/src";
    const dst_dir = "/tmp/z_infer_target/w7b_test/dst";

    // Clean any stale dir from previous runs and ensure cleanup on exit (Rule 7).
    std.Io.Dir.cwd().deleteTree(io, tmp_root) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, tmp_root) catch {};

    try std.Io.Dir.cwd().createDirPath(io, src_dir);

    // Write a synthetic config.json to verify auxiliary file copy.
    {
        const cfg = try std.Io.Dir.cwd().createFile(io, src_dir ++ "/config.json", .{ .truncate = true });
        defer cfg.close(io);
        var wbuf: [256]u8 = undefined;
        var w = cfg.writer(io, &wbuf);
        try w.interface.writeAll("{\"quantization\":{\"bits\":4,\"group_size\":64}}");
        try w.interface.flush();
    }

    // Build synthetic model.safetensors:
    // - backbone.layers.0.self_attn.q_proj.weight: [2, 16] U32 (4-bit -> cols = 128, n_groups = 2)
    // - backbone.layers.0.self_attn.q_proj.scales: [2, 2] BF16
    // - backbone.layers.0.self_attn.q_proj.biases: [2, 2] BF16
    // - backbone.norm.weight: [128] BF16 (passthrough)
    const rows: usize = 2;
    const cols: usize = 128;
    const n_groups: usize = cols / GROUP_SIZE; // 2
    const packed_cols_4bit: usize = cols / 8; // 16

    var w_data: [rows * packed_cols_4bit]u32 = undefined;
    for (&w_data, 0..) |*word, idx| {
        // Pack 8 distinct 4-bit values 0..15
        var v: u32 = 0;
        for (0..8) |j| {
            const q: u32 = @intCast((idx + j) & 0xF);
            v |= q << @as(u5, @intCast(j * 4));
        }
        word.* = v;
    }

    const s_data = [_]u16{
        f32ToBf16(0.1),  f32ToBf16(0.2),
        f32ToBf16(0.05), f32ToBf16(0.15),
    };
    const b_data = [_]u16{
        f32ToBf16(-0.5), f32ToBf16(-1.0),
        f32ToBf16(-0.2), f32ToBf16(-0.8),
    };
    var norm_data: [cols]u16 = undefined;
    for (&norm_data, 0..) |*v, i| {
        v.* = f32ToBf16(1.0 + @as(f32, @floatFromInt(i)) * 0.01);
    }

    const w_bytes = std.mem.sliceAsBytes(&w_data);
    const s_bytes = std.mem.sliceAsBytes(&s_data);
    const b_bytes = std.mem.sliceAsBytes(&b_data);
    const norm_bytes = std.mem.sliceAsBytes(&norm_data);

    const o0: usize = 0;
    const o1: usize = o0 + w_bytes.len;
    const o2: usize = o1 + s_bytes.len;
    const o3: usize = o2 + b_bytes.len;
    const o4: usize = o3 + norm_bytes.len;

    const header_json = try std.fmt.allocPrint(
        alloc,
        "{{\"backbone.layers.0.self_attn.q_proj.weight\":{{\"dtype\":\"U32\",\"shape\":[2,16],\"data_offsets\":[{d},{d}]}}," ++
            "\"backbone.layers.0.self_attn.q_proj.scales\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[{d},{d}]}}," ++
            "\"backbone.layers.0.self_attn.q_proj.biases\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[{d},{d}]}}," ++
            "\"backbone.norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}}}",
        .{ o0, o1, o1, o2, o2, o3, o3, o4 },
    );
    defer alloc.free(header_json);

    {
        const f = try std.Io.Dir.cwd().createFile(io, src_dir ++ "/model.safetensors", .{ .truncate = true });
        defer f.close(io);
        var wbuf: [4096]u8 = undefined;
        var w = f.writer(io, &wbuf);
        var hlen: [8]u8 = undefined;
        std.mem.writeInt(u64, &hlen, @intCast(header_json.len), .little);
        try w.interface.writeAll(&hlen);
        try w.interface.writeAll(header_json);
        try w.interface.writeAll(w_bytes);
        try w.interface.writeAll(s_bytes);
        try w.interface.writeAll(b_bytes);
        try w.interface.writeAll(norm_bytes);
        try w.interface.flush();
    }

    const stats = try quantizeDirTo2Bit(alloc, io, src_dir, dst_dir);
    try std.testing.expectEqual(@as(usize, 4), stats.total_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.quantized_tensors);
    try std.testing.expect(stats.dst_bytes < stats.src_bytes);

    // Re-open output safetensors and verify shapes and passthrough bytes.
    var sf = try safetensors.SafetensorsFile.open(alloc, io, dst_dir ++ "/model.safetensors");
    defer sf.deinit();

    try std.testing.expectEqual(@as(usize, 4), sf.tensors.count());

    const out_w = try sf.requireTensor("backbone.layers.0.self_attn.q_proj.weight");
    try std.testing.expectEqual(safetensors.Dtype.u32, out_w.dtype);
    try std.testing.expectEqual(@as(u8, 2), out_w.n_dims);
    try std.testing.expectEqual(rows, out_w.dims[0]);
    try std.testing.expectEqual(cols / 16, out_w.dims[1]);
    try std.testing.expectEqual(rows * (cols / 16) * 4, out_w.data.len);

    const out_s = try sf.requireTensor("backbone.layers.0.self_attn.q_proj.scales");
    try std.testing.expectEqual(safetensors.Dtype.bf16, out_s.dtype);
    try std.testing.expectEqual(rows, out_s.dims[0]);
    try std.testing.expectEqual(n_groups, out_s.dims[1]);

    const out_b = try sf.requireTensor("backbone.layers.0.self_attn.q_proj.biases");
    try std.testing.expectEqual(safetensors.Dtype.bf16, out_b.dtype);
    try std.testing.expectEqual(rows, out_b.dims[0]);
    try std.testing.expectEqual(n_groups, out_b.dims[1]);

    const out_norm = try sf.requireTensor("backbone.norm.weight");
    try std.testing.expectEqual(safetensors.Dtype.bf16, out_norm.dtype);
    try std.testing.expectEqualSlices(u8, norm_bytes, out_norm.data);
}

test "quantizeDir: target_bits == 3 synthetic 4-bit linear + BF16 norm roundtrip" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const tmp_root = "/tmp/z_infer_target/w7b_test_3bit";
    const src_dir = "/tmp/z_infer_target/w7b_test_3bit/src";
    const dst_dir = "/tmp/z_infer_target/w7b_test_3bit/dst";

    std.Io.Dir.cwd().deleteTree(io, tmp_root) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, tmp_root) catch {};

    try std.Io.Dir.cwd().createDirPath(io, src_dir);

    const rows: usize = 2;
    const cols: usize = 128;
    const n_groups: usize = cols / GROUP_SIZE; // 2
    const packed_cols_4bit: usize = cols / 8; // 16
    const packed_cols_3bit: usize = (cols * 3) / 32; // 12

    var w_data: [rows * packed_cols_4bit]u32 = undefined;
    for (&w_data, 0..) |*word, idx| {
        var v: u32 = 0;
        for (0..8) |j| {
            const q: u32 = @intCast((idx + j) & 0xF);
            v |= q << @as(u5, @intCast(j * 4));
        }
        word.* = v;
    }

    const s_data = [_]u16{
        f32ToBf16(0.1),  f32ToBf16(0.2),
        f32ToBf16(0.05), f32ToBf16(0.15),
    };
    const b_data = [_]u16{
        f32ToBf16(-0.5), f32ToBf16(-1.0),
        f32ToBf16(-0.2), f32ToBf16(-0.8),
    };
    var norm_data: [cols]u16 = undefined;
    for (&norm_data, 0..) |*v, i| {
        v.* = f32ToBf16(1.0 + @as(f32, @floatFromInt(i)) * 0.01);
    }

    const w_bytes = std.mem.sliceAsBytes(&w_data);
    const s_bytes = std.mem.sliceAsBytes(&s_data);
    const b_bytes = std.mem.sliceAsBytes(&b_data);
    const norm_bytes = std.mem.sliceAsBytes(&norm_data);

    const o0: usize = 0;
    const o1: usize = o0 + w_bytes.len;
    const o2: usize = o1 + s_bytes.len;
    const o3: usize = o2 + b_bytes.len;
    const o4: usize = o3 + norm_bytes.len;

    const header_json = try std.fmt.allocPrint(
        alloc,
        "{{\"backbone.layers.0.self_attn.q_proj.weight\":{{\"dtype\":\"U32\",\"shape\":[2,16],\"data_offsets\":[{d},{d}]}}," ++
            "\"backbone.layers.0.self_attn.q_proj.scales\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[{d},{d}]}}," ++
            "\"backbone.layers.0.self_attn.q_proj.biases\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[{d},{d}]}}," ++
            "\"backbone.norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}}}",
        .{ o0, o1, o1, o2, o2, o3, o3, o4 },
    );
    defer alloc.free(header_json);

    {
        const f = try std.Io.Dir.cwd().createFile(io, src_dir ++ "/model.safetensors", .{ .truncate = true });
        defer f.close(io);
        var wbuf: [4096]u8 = undefined;
        var w = f.writer(io, &wbuf);
        var hlen: [8]u8 = undefined;
        std.mem.writeInt(u64, &hlen, @intCast(header_json.len), .little);
        try w.interface.writeAll(&hlen);
        try w.interface.writeAll(header_json);
        try w.interface.writeAll(w_bytes);
        try w.interface.writeAll(s_bytes);
        try w.interface.writeAll(b_bytes);
        try w.interface.writeAll(norm_bytes);
        try w.interface.flush();
    }

    const stats = try quantizeDir(alloc, io, src_dir, dst_dir, 3);
    try std.testing.expectEqual(@as(usize, 4), stats.total_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.quantized_tensors);
    try std.testing.expect(stats.dst_bytes < stats.src_bytes);

    var sf = try safetensors.SafetensorsFile.open(alloc, io, dst_dir ++ "/model.safetensors");
    defer sf.deinit();

    const out_w = try sf.requireTensor("backbone.layers.0.self_attn.q_proj.weight");
    try std.testing.expectEqual(safetensors.Dtype.u32, out_w.dtype);
    try std.testing.expectEqual(@as(u8, 2), out_w.n_dims);
    try std.testing.expectEqual(rows, out_w.dims[0]);
    try std.testing.expectEqual(packed_cols_3bit, out_w.dims[1]);
    try std.testing.expectEqual(rows * packed_cols_3bit * 4, out_w.data.len);

    const out_s = try sf.requireTensor("backbone.layers.0.self_attn.q_proj.scales");
    const out_b = try sf.requireTensor("backbone.layers.0.self_attn.q_proj.biases");
    try std.testing.expectEqual(n_groups, out_s.dims[1]);
    try std.testing.expectEqual(n_groups, out_b.dims[1]);

    // Verify dequantized 3-bit values are within expected quantization error of original 4-bit values
    const s_out_ptr: [*]align(1) const u16 = @ptrCast(out_s.data.ptr);
    const b_out_ptr: [*]align(1) const u16 = @ptrCast(out_b.data.ptr);
    for (0..rows) |r| {
        for (0..n_groups) |g| {
            var orig: [GROUP_SIZE]f32 = undefined;
            dequantGroup64(
                &orig,
                @as([*]const u32, &w_data) + r * packed_cols_4bit,
                g,
                .b4,
                safetensors.bf16ToF32(s_data[r * n_groups + g]),
                safetensors.bf16ToF32(b_data[r * n_groups + g]),
            );
            const sc = safetensors.bf16ToF32(s_out_ptr[r * n_groups + g]);
            const bi = safetensors.bf16ToF32(b_out_ptr[r * n_groups + g]);
            const grp_bytes = out_w.data[(r * packed_cols_3bit * 4) + g * 24 ..][0..24];
            for (0..8) |blk_i| {
                const v24: u32 = @as(u32, grp_bytes[blk_i * 3]) |
                    (@as(u32, grp_bytes[blk_i * 3 + 1]) << 8) |
                    (@as(u32, grp_bytes[blk_i * 3 + 2]) << 16);
                for (0..8) |j| {
                    const q3: f32 = @floatFromInt((v24 >> @as(u5, @intCast(3 * j))) & 0x7);
                    const rec = q3 * sc + bi;
                    const err = @abs(rec - orig[blk_i * 8 + j]);
                    try std.testing.expect(err <= sc * 0.6 + 0.02);
                }
            }
        }
    }

    const out_norm = try sf.requireTensor("backbone.norm.weight");
    try std.testing.expectEqualSlices(u8, norm_bytes, out_norm.data);
}
