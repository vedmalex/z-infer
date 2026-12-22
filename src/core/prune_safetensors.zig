const std = @import("std");
const safetensors = @import("safetensors.zig");

pub const GROUP_SIZE: usize = 64;

pub const PruneMode = enum {
    /// Drop whole 64-channel groups of down_proj (and corresponding 64-row blocks of gate_proj/up_proj).
    /// Zero re-quantization loss; prune_ratio = 0% is 100% bit-for-bit identical.
    group_aligned,
    /// Select top-d_ff_l individual channels (d_ff_l % 64 == 0).
    /// gate_proj/up_proj rows are copied without re-quantization; down_proj columns are dequantized
    /// to f32, repacked into dense 64-channel groups, and re-quantized in MLX affine (BF16 scale/bias)
    /// at the original bit-width ({2, 3, 4, 8}).
    channel_repack,
};

pub const LayerPruneSpec = struct {
    layer_idx: usize,
    /// Sorted ascending channel indices to keep. Length must be > 0, <= orig_d_ff, and % 64 == 0.
    keep_channels: []const usize,
};

pub const PruneStats = struct {
    total_tensors: usize,
    pruned_layers: usize,
    src_bytes: u64,
    dst_bytes: u64,
};

pub inline fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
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

pub fn detectBits(packed_cols: usize, cols: usize) !u8 {
    if (cols == 0 or (cols % GROUP_SIZE) != 0) return error.InvalidPruneShape;
    if (packed_cols * 16 == cols) return 2;
    if (packed_cols * 32 == cols * 3) return 3;
    if (packed_cols * 8 == cols) return 4;
    if (packed_cols * 4 == cols) return 8;
    return error.UnsupportedBitWidth;
}

pub fn wordsPerGroup(bits: u8) !usize {
    return switch (bits) {
        2 => 4,
        3 => 6,
        4 => 8,
        8 => 16,
        else => error.UnsupportedBitWidth,
    };
}

/// Dequantize a single 64-element MLX affine group into `out[0..64]`.
pub fn dequantGroup64(
    out: *[GROUP_SIZE]f32,
    packed_row: [*]align(1) const u32,
    g: usize,
    bits: u8,
    scale: f32,
    bias: f32,
) void {
    switch (bits) {
        2 => {
            const base = g * 4;
            for (0..4) |w_i| {
                const word = packed_row[base + w_i];
                inline for (0..16) |j| {
                    const q: u32 = (word >> @as(u5, @intCast(j * 2))) & 0x3;
                    out[w_i * 16 + j] = @as(f32, @floatFromInt(q)) * scale + bias;
                }
            }
        },
        3 => {
            const base = g * 6;
            for (0..GROUP_SIZE) |k| {
                const bit_pos = k * 3;
                const w_idx = base + (bit_pos / 32);
                const bit_off: u5 = @intCast(bit_pos % 32);
                const q: u32 = if (bit_off <= 29)
                    (packed_row[w_idx] >> bit_off) & 0x7
                else blk: {
                    const lo_bits: u5 = @intCast(32 - @as(usize, bit_off));
                    const lo = packed_row[w_idx] >> bit_off;
                    const hi = packed_row[w_idx + 1] << lo_bits;
                    break :blk (lo | hi) & 0x7;
                };
                out[k] = @as(f32, @floatFromInt(q)) * scale + bias;
            }
        },
        4 => {
            const base = g * 8;
            for (0..8) |w_i| {
                const word = packed_row[base + w_i];
                inline for (0..8) |j| {
                    const q: u32 = (word >> @as(u5, @intCast(j * 4))) & 0xF;
                    out[w_i * 8 + j] = @as(f32, @floatFromInt(q)) * scale + bias;
                }
            }
        },
        8 => {
            const base = g * 16;
            for (0..16) |w_i| {
                const word = packed_row[base + w_i];
                inline for (0..4) |j| {
                    const q: u32 = (word >> @as(u5, @intCast(j * 8))) & 0xFF;
                    out[w_i * 4 + j] = @as(f32, @floatFromInt(q)) * scale + bias;
                }
            }
        },
        else => unreachable,
    }
}

/// Quantize a single 64-element f32 group into MLX affine format (BF16 scale/bias + packed u32).
pub fn quantizeGroup64(
    vals: *const [GROUP_SIZE]f32,
    bits: u8,
    out_words: []u32,
    out_scale_bf16: *u16,
    out_bias_bf16: *u16,
) void {
    var vmin: f32 = vals[0];
    var vmax: f32 = vals[0];
    for (vals[1..]) |v| {
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const qmax_u32: u32 = (@as(u32, 1) << @as(u5, @intCast(bits))) - 1;
    const qmax_f: f32 = @floatFromInt(qmax_u32);

    const span = vmax - vmin;
    const raw_scale: f32 = if (span > 0.0) span / qmax_f else 0.0;
    const scale_bf16 = f32ToBf16(raw_scale);
    const bias_bf16 = f32ToBf16(vmin);
    out_scale_bf16.* = scale_bf16;
    out_bias_bf16.* = bias_bf16;

    const eff_scale = safetensors.bf16ToF32(scale_bf16);
    const eff_bias = safetensors.bf16ToF32(bias_bf16);
    const inv_scale: f32 = if (eff_scale > 0.0) 1.0 / eff_scale else 0.0;

    @memset(out_words, 0);
    for (0..GROUP_SIZE) |k| {
        const q_f = @round((vals[k] - eff_bias) * inv_scale);
        const q_clamped = std.math.clamp(q_f, 0.0, qmax_f);
        const q: u32 = @intFromFloat(q_clamped);

        switch (bits) {
            2 => {
                const w_i = k / 16;
                const shift: u5 = @intCast((k % 16) * 2);
                out_words[w_i] |= (q & 0x3) << shift;
            },
            3 => {
                const bit_pos = k * 3;
                const w_i = bit_pos / 32;
                const bit_off: u5 = @intCast(bit_pos % 32);
                out_words[w_i] |= (q & 0x7) << bit_off;
                if (bit_off > 29) {
                    const lo_bits: u5 = @intCast(32 - @as(usize, bit_off));
                    out_words[w_i + 1] |= (q & 0x7) >> lo_bits;
                }
            },
            4 => {
                const w_i = k / 8;
                const shift: u5 = @intCast((k % 8) * 4);
                out_words[w_i] |= (q & 0xF) << shift;
            },
            8 => {
                const w_i = k / 4;
                const shift: u5 = @intCast((k % 4) * 8);
                out_words[w_i] |= (q & 0xFF) << shift;
            },
            else => unreachable,
        }
    }
}

/// Select `target_d_ff` channel indices (sorted ascending) given per-channel `importance` scores.
pub fn selectKeepChannels(
    allocator: std.mem.Allocator,
    importance: []const f32,
    target_d_ff: usize,
    mode: PruneMode,
) ![]usize {
    const orig_d_ff = importance.len;
    if (orig_d_ff == 0 or (orig_d_ff % GROUP_SIZE) != 0) return error.InvalidPruneShape;
    if (target_d_ff == 0 or target_d_ff > orig_d_ff or (target_d_ff % GROUP_SIZE) != 0) {
        return error.InvalidPruneShape;
    }

    const out = try allocator.alloc(usize, target_d_ff);
    errdefer allocator.free(out);

    const IdxScore = struct {
        idx: usize,
        score: f32,
        fn lessThanDesc(_: void, a: @This(), b: @This()) bool {
            if (a.score != b.score) return a.score > b.score;
            return a.idx < b.idx;
        }
    };

    switch (mode) {
        .group_aligned => {
            const n_groups = orig_d_ff / GROUP_SIZE;
            const keep_groups = target_d_ff / GROUP_SIZE;
            const g_scores = try allocator.alloc(IdxScore, n_groups);
            defer allocator.free(g_scores);

            for (0..n_groups) |g| {
                var sum: f32 = 0.0;
                for (0..GROUP_SIZE) |k| {
                    sum += importance[g * GROUP_SIZE + k];
                }
                g_scores[g] = .{ .idx = g, .score = sum };
            }
            std.mem.sort(IdxScore, g_scores, {}, IdxScore.lessThanDesc);

            const kept_g = try allocator.alloc(usize, keep_groups);
            defer allocator.free(kept_g);
            for (0..keep_groups) |i| kept_g[i] = g_scores[i].idx;
            std.mem.sort(usize, kept_g, {}, std.sort.asc(usize));

            for (kept_g, 0..) |g, gi| {
                for (0..GROUP_SIZE) |k| {
                    out[gi * GROUP_SIZE + k] = g * GROUP_SIZE + k;
                }
            }
        },
        .channel_repack => {
            const c_scores = try allocator.alloc(IdxScore, orig_d_ff);
            defer allocator.free(c_scores);
            for (importance, 0..) |sc, c| {
                c_scores[c] = .{ .idx = c, .score = sc };
            }
            std.mem.sort(IdxScore, c_scores, {}, IdxScore.lessThanDesc);

            for (0..target_d_ff) |i| out[i] = c_scores[i].idx;
            std.mem.sort(usize, out, {}, std.sort.asc(usize));
        },
    }

    return out;
}

fn validateKeepChannels(keep: []const usize, orig_d_ff: usize, mode: PruneMode) !void {
    if (keep.len == 0 or keep.len > orig_d_ff or (keep.len % GROUP_SIZE) != 0) {
        return error.InvalidPruneShape;
    }
    for (keep, 0..) |ch, i| {
        if (ch >= orig_d_ff) return error.InvalidPruneShape;
        if (i > 0 and ch <= keep[i - 1]) return error.InvalidPruneShape;
    }
    if (mode == .group_aligned) {
        const n_keep_groups = keep.len / GROUP_SIZE;
        for (0..n_keep_groups) |gi| {
            const base = keep[gi * GROUP_SIZE];
            if ((base % GROUP_SIZE) != 0) return error.UnalignedGroupSelection;
            for (1..GROUP_SIZE) |k| {
                if (keep[gi * GROUP_SIZE + k] != base + k) return error.UnalignedGroupSelection;
            }
        }
    }
}

const FfnRole = enum {
    gate_weight,
    gate_scales,
    gate_biases,
    up_weight,
    up_scales,
    up_biases,
    down_weight,
    down_scales,
    down_biases,
};

const ParsedFfnTensor = struct {
    layer_idx: usize,
    role: FfnRole,
};

fn parseFfnTensorName(name: []const u8) ?ParsedFfnTensor {
    const prefix = "backbone.layers.";
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const rest = name[prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
    const suffix = rest[dot + 1 ..];

    const role: FfnRole = if (std.mem.eql(u8, suffix, "mlp.gate_proj.weight"))
        .gate_weight
    else if (std.mem.eql(u8, suffix, "mlp.gate_proj.scales"))
        .gate_scales
    else if (std.mem.eql(u8, suffix, "mlp.gate_proj.biases"))
        .gate_biases
    else if (std.mem.eql(u8, suffix, "mlp.up_proj.weight"))
        .up_weight
    else if (std.mem.eql(u8, suffix, "mlp.up_proj.scales"))
        .up_scales
    else if (std.mem.eql(u8, suffix, "mlp.up_proj.biases"))
        .up_biases
    else if (std.mem.eql(u8, suffix, "mlp.down_proj.weight"))
        .down_weight
    else if (std.mem.eql(u8, suffix, "mlp.down_proj.scales"))
        .down_scales
    else if (std.mem.eql(u8, suffix, "mlp.down_proj.biases"))
        .down_biases
    else
        return null;

    return .{ .layer_idx = layer_idx, .role = role };
}

fn findSpec(specs: []const LayerPruneSpec, layer_idx: usize) ?LayerPruneSpec {
    for (specs) |sp| {
        if (sp.layer_idx == layer_idx) return sp;
    }
    return null;
}

const OutputTensor = struct {
    name: []const u8,
    dtype: safetensors.Dtype,
    dims: [4]usize,
    n_dims: usize,
    data: []const u8,
    owned: bool,
};

fn dtypeByteSize(dt: safetensors.Dtype) usize {
    return switch (dt) {
        .i8, .u8, .bool_ => 1,
        .f16, .bf16, .i16, .u16 => 2,
        .f32, .i32, .u32 => 4,
        .i64, .u64 => 8,
    };
}

fn buildPrunedRowsTensor(
    allocator: std.mem.Allocator,
    info: safetensors.TensorInfo,
    keep_channels: []const usize,
) ![]u8 {
    if (info.n_dims != 2) return error.InvalidPruneShape;
    const orig_rows = info.dims[0];
    const cols = info.dims[1];
    const elem_bytes = dtypeByteSize(info.dtype);
    const row_bytes = cols * elem_bytes;
    if (info.data.len < orig_rows * row_bytes) return error.TruncatedTensorData;

    const out = try allocator.alloc(u8, keep_channels.len * row_bytes);
    for (keep_channels, 0..) |src_row, dst_row| {
        const src_off = src_row * row_bytes;
        const dst_off = dst_row * row_bytes;
        @memcpy(out[dst_off .. dst_off + row_bytes], info.data[src_off .. src_off + row_bytes]);
    }
    return out;
}

const PrunedDownTriplet = struct {
    weight: ?[]u8,
    scales: ?[]u8,
    biases: ?[]u8,
    out_packed_cols: usize,
    out_n_groups: usize,
};

fn buildPrunedDownProj(
    allocator: std.mem.Allocator,
    w_info: safetensors.TensorInfo,
    s_info: safetensors.TensorInfo,
    b_info: safetensors.TensorInfo,
    keep_channels: []const usize,
    mode: PruneMode,
) !PrunedDownTriplet {
    if (w_info.n_dims != 2 or s_info.n_dims != 2 or b_info.n_dims != 2) return error.InvalidPruneShape;
    if (w_info.dtype != .u32 or s_info.dtype != .bf16 or b_info.dtype != .bf16) return error.UnexpectedTensorDtype;

    const rows = w_info.dims[0];
    const orig_packed_cols = w_info.dims[1];
    const orig_n_groups = s_info.dims[1];
    const orig_d_ff = orig_n_groups * GROUP_SIZE;

    if (s_info.dims[0] != rows or b_info.dims[0] != rows or b_info.dims[1] != orig_n_groups) {
        return error.InvalidPruneShape;
    }

    try validateKeepChannels(keep_channels, orig_d_ff, mode);
    const bits = try detectBits(orig_packed_cols, orig_d_ff);
    const wpg = try wordsPerGroup(bits);

    const out_d_ff = keep_channels.len;
    const out_n_groups = out_d_ff / GROUP_SIZE;
    const out_packed_cols = out_n_groups * wpg;

    const out_w_bytes = try allocator.alloc(u8, rows * out_packed_cols * @sizeOf(u32));
    errdefer allocator.free(out_w_bytes);
    const out_s_bytes = try allocator.alloc(u8, rows * out_n_groups * @sizeOf(u16));
    errdefer allocator.free(out_s_bytes);
    const out_b_bytes = try allocator.alloc(u8, rows * out_n_groups * @sizeOf(u16));
    errdefer allocator.free(out_b_bytes);

    const src_w: [*]align(1) const u32 = @ptrCast(w_info.data.ptr);
    const src_s: [*]align(1) const u16 = @ptrCast(s_info.data.ptr);
    const src_b: [*]align(1) const u16 = @ptrCast(b_info.data.ptr);

    const dst_w: [*]align(1) u32 = @ptrCast(out_w_bytes.ptr);
    const dst_s: [*]align(1) u16 = @ptrCast(out_s_bytes.ptr);
    const dst_b: [*]align(1) u16 = @ptrCast(out_b_bytes.ptr);

    switch (mode) {
        .group_aligned => {
            const wpg_bytes = wpg * @sizeOf(u32);
            for (0..rows) |r| {
                const src_w_row = r * orig_packed_cols;
                const dst_w_row = r * out_packed_cols;
                const src_g_row = r * orig_n_groups;
                const dst_g_row = r * out_n_groups;

                for (0..out_n_groups) |dst_g| {
                    const src_g = keep_channels[dst_g * GROUP_SIZE] / GROUP_SIZE;
                    const src_off = (src_w_row + src_g * wpg) * @sizeOf(u32);
                    const dst_off = (dst_w_row + dst_g * wpg) * @sizeOf(u32);
                    @memcpy(out_w_bytes[dst_off .. dst_off + wpg_bytes], w_info.data[src_off .. src_off + wpg_bytes]);
                    dst_s[dst_g_row + dst_g] = src_s[src_g_row + src_g];
                    dst_b[dst_g_row + dst_g] = src_b[src_g_row + src_g];
                }
            }
        },
        .channel_repack => {
            const row_f32 = try allocator.alloc(f32, orig_d_ff);
            defer allocator.free(row_f32);
            var group_vals: [GROUP_SIZE]f32 = undefined;
            var group_words_buf: [16]u32 = undefined;

            for (0..rows) |r| {
                const src_w_row = src_w + r * orig_packed_cols;
                const src_g_row = r * orig_n_groups;
                for (0..orig_n_groups) |g| {
                    const sc = safetensors.bf16ToF32(src_s[src_g_row + g]);
                    const bi = safetensors.bf16ToF32(src_b[src_g_row + g]);
                    dequantGroup64(row_f32[g * GROUP_SIZE ..][0..GROUP_SIZE], src_w_row, g, bits, sc, bi);
                }

                const dst_w_row = dst_w + r * out_packed_cols;
                const dst_g_row = r * out_n_groups;
                for (0..out_n_groups) |dst_g| {
                    for (0..GROUP_SIZE) |k| {
                        group_vals[k] = row_f32[keep_channels[dst_g * GROUP_SIZE + k]];
                    }
                    var sc_bf16: u16 = 0;
                    var bi_bf16: u16 = 0;
                    quantizeGroup64(&group_vals, bits, group_words_buf[0..wpg], &sc_bf16, &bi_bf16);
                    for (0..wpg) |wi| {
                        dst_w_row[dst_g * wpg + wi] = group_words_buf[wi];
                    }
                    dst_s[dst_g_row + dst_g] = sc_bf16;
                    dst_b[dst_g_row + dst_g] = bi_bf16;
                }
            }
        },
    }

    return .{
        .weight = out_w_bytes,
        .scales = out_s_bytes,
        .biases = out_b_bytes,
        .out_packed_cols = out_packed_cols,
        .out_n_groups = out_n_groups,
    };
}

/// Offline structured FFN pruner for MLX affine quantized safetensors checkpoints.
pub fn pruneSafetensorsFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    dst_path: []const u8,
    layer_specs: []const LayerPruneSpec,
    mode: PruneMode,
) !PruneStats {
    var sf = try safetensors.SafetensorsFile.open(allocator, io, src_path);
    defer sf.deinit();

    var outputs: std.ArrayList(OutputTensor) = .empty;
    defer {
        for (outputs.items) |item| {
            if (item.owned) allocator.free(item.data);
        }
        outputs.deinit(allocator);
    }

    // Track down_proj triplets per pruned layer so we process each down_proj once.
    var down_cache = std.AutoHashMap(usize, PrunedDownTriplet).init(allocator);
    defer {
        var cache_it = down_cache.valueIterator();
        while (cache_it.next()) |t| {
            if (t.weight) |w| allocator.free(w);
            if (t.scales) |s| allocator.free(s);
            if (t.biases) |b| allocator.free(b);
        }
        down_cache.deinit();
    }
    var pruned_layer_mask: u64 = 0;

    var name_buf: [256]u8 = undefined;
    var it = sf.tensors.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        const info = entry.value_ptr.*;

        if (parseFfnTensorName(name)) |parsed| {
            if (findSpec(layer_specs, parsed.layer_idx)) |spec| {
                if (parsed.layer_idx >= 64) return error.TooManyLayers;
                pruned_layer_mask |= (@as(u64, 1) << @intCast(parsed.layer_idx));
                switch (parsed.role) {
                    .gate_weight, .gate_scales, .gate_biases, .up_weight, .up_scales, .up_biases => {
                        if (info.n_dims != 2) return error.InvalidPruneShape;
                        try validateKeepChannels(spec.keep_channels, info.dims[0], mode);
                        const pruned_data = try buildPrunedRowsTensor(allocator, info, spec.keep_channels);
                        errdefer allocator.free(pruned_data);
                        try outputs.append(allocator, .{
                            .name = name,
                            .dtype = info.dtype,
                            .dims = .{ spec.keep_channels.len, info.dims[1], 0, 0 },
                            .n_dims = 2,
                            .data = pruned_data,
                            .owned = true,
                        });
                        continue;
                    },
                    .down_weight, .down_scales, .down_biases => {
                        const triplet_ptr = down_cache.getPtr(parsed.layer_idx) orelse blk: {
                            const w_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.down_proj.weight", .{parsed.layer_idx});
                            const w_info = try sf.requireTensor(w_name);
                            const s_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.down_proj.scales", .{parsed.layer_idx});
                            const s_info = try sf.requireTensor(s_name);
                            const b_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.down_proj.biases", .{parsed.layer_idx});
                            const b_info = try sf.requireTensor(b_name);
                            const t = try buildPrunedDownProj(allocator, w_info, s_info, b_info, spec.keep_channels, mode);
                            errdefer {
                                if (t.weight) |w| allocator.free(w);
                                if (t.scales) |s| allocator.free(s);
                                if (t.biases) |b| allocator.free(b);
                            }
                            try down_cache.put(parsed.layer_idx, t);
                            break :blk down_cache.getPtr(parsed.layer_idx).?;
                        };
                        const data_slice: []const u8 = switch (parsed.role) {
                            .down_weight => triplet_ptr.weight orelse return error.InvalidPruneShape,
                            .down_scales => triplet_ptr.scales orelse return error.InvalidPruneShape,
                            .down_biases => triplet_ptr.biases orelse return error.InvalidPruneShape,
                            else => unreachable,
                        };
                        const cols_dim: usize = switch (parsed.role) {
                            .down_weight => triplet_ptr.out_packed_cols,
                            .down_scales, .down_biases => triplet_ptr.out_n_groups,
                            else => unreachable,
                        };
                        try outputs.append(allocator, .{
                            .name = name,
                            .dtype = info.dtype,
                            .dims = .{ info.dims[0], cols_dim, 0, 0 },
                            .n_dims = 2,
                            .data = data_slice,
                            .owned = true,
                        });
                        switch (parsed.role) {
                            .down_weight => triplet_ptr.weight = null,
                            .down_scales => triplet_ptr.scales = null,
                            .down_biases => triplet_ptr.biases = null,
                            else => unreachable,
                        }
                        continue;
                    },
                }
            }
        }

        // Passthrough tensor
        try outputs.append(allocator, .{
            .name = name,
            .dtype = info.dtype,
            .dims = info.dims,
            .n_dims = info.n_dims,
            .data = info.data,
            .owned = false,
        });
    }

    // Build safetensors JSON header
    var hdr_buf: std.ArrayList(u8) = .empty;
    defer hdr_buf.deinit(allocator);

    try hdr_buf.append(allocator, '{');
    var is_first = true;
    var cur_off: u64 = 0;
    for (outputs.items) |item| {
        const end_off = cur_off + item.data.len;
        try appendTensorHeader(&hdr_buf, allocator, &is_first, item.name, item.dtype, item.dims[0..item.n_dims], cur_off, end_off);
        cur_off = end_off;
    }
    try hdr_buf.append(allocator, '}');

    // Pad header to 8-byte alignment
    while ((hdr_buf.items.len % 8) != 0) {
        try hdr_buf.append(allocator, ' ');
    }

    const dst_file = try std.Io.Dir.cwd().createFile(io, dst_path, .{ .truncate = true });
    defer dst_file.close(io);

    var wbuf: [16384]u8 = undefined;
    var writer = dst_file.writer(io, &wbuf);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr_buf.items.len, .little);
    try writer.interface.writeAll(&len_le);
    try writer.interface.writeAll(hdr_buf.items);
    for (outputs.items) |item| {
        try writer.interface.writeAll(item.data);
    }
    try writer.interface.flush();

    return .{
        .total_tensors = outputs.items.len,
        .pruned_layers = @popCount(pruned_layer_mask),
        .src_bytes = if (sf.mapped) |m| m.len else 0,
        .dst_bytes = 8 + hdr_buf.items.len + cur_off,
    };
}

// ============================================================================
// Tests: Multi-seed (50 seeds) property & roundtrip tests across {2, 3, 4, 8}-bit
// ============================================================================

fn writeTestSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    tensors: []const struct {
        name: []const u8,
        dtype: safetensors.Dtype,
        dims: []const usize,
        data: []const u8,
    },
) !void {
    var hdr_buf: std.ArrayList(u8) = .empty;
    defer hdr_buf.deinit(allocator);
    try hdr_buf.append(allocator, '{');
    var is_first = true;
    var cur_off: u64 = 0;
    for (tensors) |t| {
        const end_off = cur_off + t.data.len;
        try appendTensorHeader(&hdr_buf, allocator, &is_first, t.name, t.dtype, t.dims, cur_off, end_off);
        cur_off = end_off;
    }
    try hdr_buf.append(allocator, '}');
    while ((hdr_buf.items.len % 8) != 0) try hdr_buf.append(allocator, ' ');

    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    var wbuf: [8192]u8 = undefined;
    var writer = f.writer(io, &wbuf);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr_buf.items.len, .little);
    try writer.interface.writeAll(&len_le);
    try writer.interface.writeAll(hdr_buf.items);
    for (tensors) |t| try writer.interface.writeAll(t.data);
    try writer.interface.flush();
}

fn makeRandomQuantizedMatrix(
    allocator: std.mem.Allocator,
    rng: std.Random,
    rows: usize,
    cols: usize,
    bits: u8,
) !struct { weight: []u8, scales: []u8, biases: []u8 } {
    const n_groups = cols / GROUP_SIZE;
    const wpg = try wordsPerGroup(bits);
    const packed_cols = n_groups * wpg;

    const w_bytes = try allocator.alloc(u8, rows * packed_cols * @sizeOf(u32));
    errdefer allocator.free(w_bytes);
    const s_bytes = try allocator.alloc(u8, rows * n_groups * @sizeOf(u16));
    errdefer allocator.free(s_bytes);
    const b_bytes = try allocator.alloc(u8, rows * n_groups * @sizeOf(u16));
    errdefer allocator.free(b_bytes);

    const w_u32: [*]align(1) u32 = @ptrCast(w_bytes.ptr);
    const s_u16: [*]align(1) u16 = @ptrCast(s_bytes.ptr);
    const b_u16: [*]align(1) u16 = @ptrCast(b_bytes.ptr);

    var g_vals: [GROUP_SIZE]f32 = undefined;
    var g_words: [16]u32 = undefined;
    for (0..rows) |r| {
        for (0..n_groups) |g| {
            for (0..GROUP_SIZE) |k| {
                g_vals[k] = rng.float(f32) * 2.0 - 1.0;
            }
            var sc: u16 = 0;
            var bi: u16 = 0;
            quantizeGroup64(&g_vals, bits, g_words[0..wpg], &sc, &bi);
            for (0..wpg) |wi| {
                w_u32[r * packed_cols + g * wpg + wi] = g_words[wi];
            }
            s_u16[r * n_groups + g] = sc;
            b_u16[r * n_groups + g] = bi;
        }
    }

    return .{ .weight = w_bytes, .scales = s_bytes, .biases = b_bytes };
}

fn dequantFullMatrix(
    allocator: std.mem.Allocator,
    w_info: safetensors.TensorInfo,
    s_info: safetensors.TensorInfo,
    b_info: safetensors.TensorInfo,
) ![]f32 {
    const rows = w_info.dims[0];
    const packed_cols = w_info.dims[1];
    const n_groups = s_info.dims[1];
    const cols = n_groups * GROUP_SIZE;
    const bits = try detectBits(packed_cols, cols);

    const out = try allocator.alloc(f32, rows * cols);
    const src_w: [*]align(1) const u32 = @ptrCast(w_info.data.ptr);
    const src_s: [*]align(1) const u16 = @ptrCast(s_info.data.ptr);
    const src_b: [*]align(1) const u16 = @ptrCast(b_info.data.ptr);

    for (0..rows) |r| {
        for (0..n_groups) |g| {
            const sc = safetensors.bf16ToF32(src_s[r * n_groups + g]);
            const bi = safetensors.bf16ToF32(src_b[r * n_groups + g]);
            dequantGroup64(out[r * cols + g * GROUP_SIZE ..][0..GROUP_SIZE], src_w + r * packed_cols, g, bits, sc, bi);
        }
    }
    return out;
}

fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

test "prune_safetensors: 50-seed multi-bit property and identity roundtrip" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const bit_widths = [_]u8{ 2, 3, 4, 8 };

    const tmp_root = if (std.c.getenv("TMPDIR")) |p| std.mem.trimEnd(u8, std.mem.span(p), "/") else "/tmp";
    const tmp_dir = try std.fmt.allocPrint(alloc, "{s}/z_infer_target/w11-f", .{tmp_root});
    defer alloc.free(tmp_dir);
    try std.Io.Dir.cwd().createDirPath(io, tmp_dir);

    const src_path = try std.fmt.allocPrint(alloc, "{s}/prune_src.safetensors", .{tmp_dir});
    defer alloc.free(src_path);
    const dst_a_path = try std.fmt.allocPrint(alloc, "{s}/prune_dst_a.safetensors", .{tmp_dir});
    defer alloc.free(dst_a_path);
    const dst_b_path = try std.fmt.allocPrint(alloc, "{s}/prune_dst_b.safetensors", .{tmp_dir});
    defer alloc.free(dst_b_path);
    defer std.Io.Dir.cwd().deleteFile(io, src_path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, dst_a_path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, dst_b_path) catch {};

    for (1..51) |seed_i| {
        var prng = std.Random.DefaultPrng.init(@as(u64, seed_i) *% 0x9E37_79B9_7F4A_7C15);
        const rng = prng.random();

        const bits = bit_widths[seed_i % bit_widths.len];
        const d_model: usize = 64;
        const orig_groups: usize = 1 + (rng.uintLessThan(usize, 4)); // 1..4 groups => 64..256
        const orig_d_ff: usize = orig_groups * GROUP_SIZE;
        const keep_groups: usize = 1 + (rng.uintLessThan(usize, orig_groups)); // 1..orig_groups
        const target_d_ff: usize = keep_groups * GROUP_SIZE;

        const gate = try makeRandomQuantizedMatrix(alloc, rng, orig_d_ff, d_model, bits);
        defer {
            alloc.free(gate.weight);
            alloc.free(gate.scales);
            alloc.free(gate.biases);
        }
        const up = try makeRandomQuantizedMatrix(alloc, rng, orig_d_ff, d_model, bits);
        defer {
            alloc.free(up.weight);
            alloc.free(up.scales);
            alloc.free(up.biases);
        }
        const down = try makeRandomQuantizedMatrix(alloc, rng, d_model, orig_d_ff, bits);
        defer {
            alloc.free(down.weight);
            alloc.free(down.scales);
            alloc.free(down.biases);
        }

        const wpg = try wordsPerGroup(bits);
        const d_model_groups = d_model / GROUP_SIZE;
        const d_model_packed = d_model_groups * wpg;
        const orig_ff_packed = orig_groups * wpg;

        try writeTestSafetensors(alloc, io, src_path, &.{
            .{ .name = "backbone.layers.0.mlp.gate_proj.weight", .dtype = .u32, .dims = &.{ orig_d_ff, d_model_packed }, .data = gate.weight },
            .{ .name = "backbone.layers.0.mlp.gate_proj.scales", .dtype = .bf16, .dims = &.{ orig_d_ff, d_model_groups }, .data = gate.scales },
            .{ .name = "backbone.layers.0.mlp.gate_proj.biases", .dtype = .bf16, .dims = &.{ orig_d_ff, d_model_groups }, .data = gate.biases },
            .{ .name = "backbone.layers.0.mlp.up_proj.weight", .dtype = .u32, .dims = &.{ orig_d_ff, d_model_packed }, .data = up.weight },
            .{ .name = "backbone.layers.0.mlp.up_proj.scales", .dtype = .bf16, .dims = &.{ orig_d_ff, d_model_groups }, .data = up.scales },
            .{ .name = "backbone.layers.0.mlp.up_proj.biases", .dtype = .bf16, .dims = &.{ orig_d_ff, d_model_groups }, .data = up.biases },
            .{ .name = "backbone.layers.0.mlp.down_proj.weight", .dtype = .u32, .dims = &.{ d_model, orig_ff_packed }, .data = down.weight },
            .{ .name = "backbone.layers.0.mlp.down_proj.scales", .dtype = .bf16, .dims = &.{ d_model, orig_groups }, .data = down.scales },
            .{ .name = "backbone.layers.0.mlp.down_proj.biases", .dtype = .bf16, .dims = &.{ d_model, orig_groups }, .data = down.biases },
        });

        const importance = try alloc.alloc(f32, orig_d_ff);
        defer alloc.free(importance);
        for (importance) |*v| v.* = rng.float(f32);

        // 1. Identity check (prune_ratio = 0%, target_d_ff == orig_d_ff)
        const id_keep = try selectKeepChannels(alloc, importance, orig_d_ff, .group_aligned);
        defer alloc.free(id_keep);
        _ = try pruneSafetensorsFile(alloc, io, src_path, dst_a_path, &.{.{ .layer_idx = 0, .keep_channels = id_keep }}, .group_aligned);
        _ = try pruneSafetensorsFile(alloc, io, src_path, dst_b_path, &.{.{ .layer_idx = 0, .keep_channels = id_keep }}, .channel_repack);

        {
            var sf_orig = try safetensors.SafetensorsFile.open(alloc, io, src_path);
            defer sf_orig.deinit();
            var sf_a = try safetensors.SafetensorsFile.open(alloc, io, dst_a_path);
            defer sf_a.deinit();
            var sf_b = try safetensors.SafetensorsFile.open(alloc, io, dst_b_path);
            defer sf_b.deinit();

            // Mode A identity: 100% bit-for-bit identical
            const dw_orig = try sf_orig.requireTensor("backbone.layers.0.mlp.down_proj.weight");
            const dw_a = try sf_a.requireTensor("backbone.layers.0.mlp.down_proj.weight");
            try std.testing.expectEqualSlices(u8, dw_orig.data, dw_a.data);

            const ds_orig = try sf_orig.requireTensor("backbone.layers.0.mlp.down_proj.scales");
            const ds_a = try sf_a.requireTensor("backbone.layers.0.mlp.down_proj.scales");
            try std.testing.expectEqualSlices(u8, ds_orig.data, ds_a.data);

            const db_orig = try sf_orig.requireTensor("backbone.layers.0.mlp.down_proj.biases");
            const db_a = try sf_a.requireTensor("backbone.layers.0.mlp.down_proj.biases");
            try std.testing.expectEqualSlices(u8, db_orig.data, db_a.data);

            // Mode B identity: cos >= 0.999
            const orig_f32 = try dequantFullMatrix(alloc, dw_orig, ds_orig, db_orig);
            defer alloc.free(orig_f32);
            const dw_b = try sf_b.requireTensor("backbone.layers.0.mlp.down_proj.weight");
            const ds_b = try sf_b.requireTensor("backbone.layers.0.mlp.down_proj.scales");
            const db_b = try sf_b.requireTensor("backbone.layers.0.mlp.down_proj.biases");
            const b_f32 = try dequantFullMatrix(alloc, dw_b, ds_b, db_b);
            defer alloc.free(b_f32);

            const cos_id = cosineSimilarity(orig_f32, b_f32);
            try std.testing.expect(cos_id >= 0.999);
        }

        // 2. Arbitrary target_d_ff % 64 == 0 in both Mode A and Mode B
        const keep_a = try selectKeepChannels(alloc, importance, target_d_ff, .group_aligned);
        defer alloc.free(keep_a);
        const keep_b = try selectKeepChannels(alloc, importance, target_d_ff, .channel_repack);
        defer alloc.free(keep_b);

        _ = try pruneSafetensorsFile(alloc, io, src_path, dst_a_path, &.{.{ .layer_idx = 0, .keep_channels = keep_a }}, .group_aligned);
        _ = try pruneSafetensorsFile(alloc, io, src_path, dst_b_path, &.{.{ .layer_idx = 0, .keep_channels = keep_b }}, .channel_repack);

        {
            var sf_orig = try safetensors.SafetensorsFile.open(alloc, io, src_path);
            defer sf_orig.deinit();
            var sf_a = try safetensors.SafetensorsFile.open(alloc, io, dst_a_path);
            defer sf_a.deinit();
            var sf_b = try safetensors.SafetensorsFile.open(alloc, io, dst_b_path);
            defer sf_b.deinit();

            const dw_orig = try sf_orig.requireTensor("backbone.layers.0.mlp.down_proj.weight");
            const ds_orig = try sf_orig.requireTensor("backbone.layers.0.mlp.down_proj.scales");
            const db_orig = try sf_orig.requireTensor("backbone.layers.0.mlp.down_proj.biases");
            const orig_f32 = try dequantFullMatrix(alloc, dw_orig, ds_orig, db_orig);
            defer alloc.free(orig_f32);

            // Check Mode A shapes and exact column values
            const gw_a = try sf_a.requireTensor("backbone.layers.0.mlp.gate_proj.weight");
            try std.testing.expectEqual(target_d_ff, gw_a.dims[0]);
            const dw_a = try sf_a.requireTensor("backbone.layers.0.mlp.down_proj.weight");
            const ds_a = try sf_a.requireTensor("backbone.layers.0.mlp.down_proj.scales");
            const db_a = try sf_a.requireTensor("backbone.layers.0.mlp.down_proj.biases");
            try std.testing.expectEqual(keep_groups, ds_a.dims[1]);
            const a_f32 = try dequantFullMatrix(alloc, dw_a, ds_a, db_a);
            defer alloc.free(a_f32);

            for (0..d_model) |r| {
                for (keep_a, 0..) |ch, c_out| {
                    try std.testing.expectEqual(orig_f32[r * orig_d_ff + ch], a_f32[r * target_d_ff + c_out]);
                }
            }

            // Check Mode B shapes and cosine similarity against reference gathered columns
            const gw_b = try sf_b.requireTensor("backbone.layers.0.mlp.gate_proj.weight");
            try std.testing.expectEqual(target_d_ff, gw_b.dims[0]);
            const dw_b = try sf_b.requireTensor("backbone.layers.0.mlp.down_proj.weight");
            const ds_b = try sf_b.requireTensor("backbone.layers.0.mlp.down_proj.scales");
            const db_b = try sf_b.requireTensor("backbone.layers.0.mlp.down_proj.biases");
            try std.testing.expectEqual(keep_groups, ds_b.dims[1]);
            const b_f32 = try dequantFullMatrix(alloc, dw_b, ds_b, db_b);
            defer alloc.free(b_f32);

            const ref_b = try alloc.alloc(f32, d_model * target_d_ff);
            defer alloc.free(ref_b);
            for (0..d_model) |r| {
                for (keep_b, 0..) |ch, c_out| {
                    ref_b[r * target_d_ff + c_out] = orig_f32[r * orig_d_ff + ch];
                }
            }
            const cos_b = cosineSimilarity(ref_b, b_f32);
            // For 2-bit repacking of random uniform values, quantization noise is larger than 4/8-bit,
            // while for 4/8-bit cos is >= 0.999.
            const min_cos: f64 = if (bits >= 4) 0.99 else if (bits == 3) 0.97 else 0.90;
            try std.testing.expect(cos_b >= min_cos);
        }
    }
}
