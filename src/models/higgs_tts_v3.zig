const std = @import("std");
const safetensors = @import("../core/safetensors.zig");
const hf_tokenizer = @import("../core/hf_tokenizer.zig");
const dac_decoder = @import("../core/dac_decoder.zig");
const kernels = @import("../core/kernels.zig");
const conformer = @import("../core/conformer.zig");
const metal = @import("../core/metal.zig");
pub const higgs_tts_ablation = @import("higgs_tts_ablation.zig");
pub const higgs_tts_mlp_reuse = @import("higgs_tts_mlp_reuse.zig");

pub const NUM_CODEBOOKS: usize = 8;
pub const AUDIO_VOCAB_SIZE: usize = 1026;
pub const BOC_ID: u32 = 1024;
pub const EOC_ID: u32 = 1025;
pub const MAX_ACOUSTIC_CODE: u32 = 1023;
pub const DEFAULT_GROUP_SIZE: usize = 64;
pub const PREFILL_CHUNK: usize = 16;
pub const MAX_BATCH: usize = 8;

/// Automatically select safe GPU batch size from host physical RAM:
/// <= 16 GiB -> 4 (avoids swap on 16 GiB Apple Silicon); >= 24 GiB -> 8 (full MAX_BATCH).
pub fn autoBatchLimit() usize {
    if (@import("builtin").os.tag == .macos) {
        var mem_bytes: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("hw.memsize", &mem_bytes, &len, null, 0) == 0) {
            if (mem_bytes >= 24 * 1024 * 1024 * 1024) return MAX_BATCH;
        }
    }
    return 4;
}

/// Per-group (64-element) symmetric int8 quantized activation block for `sdot.4s` SIMD.
pub const QuantizedGroup64 = struct {
    qs: [64]i8,
    qs_even: [32]i8, // qs[0], qs[2], ..., qs[62] for zero-shuffle 4-bit sdot
    qs_odd: [32]i8, // qs[1], qs[3], ..., qs[63] for zero-shuffle 4-bit sdot
    scale: f32,
    sum: f32,
};

/// Quantize `x[0..n_groups*64]` into `QuantizedGroup64` blocks.
pub fn quantizeXGroup64(x: []const f32, out_groups: []QuantizedGroup64) void {
    const n_groups = x.len / 64;
    std.debug.assert(out_groups.len >= n_groups);
    const V8 = @Vector(8, f32);

    for (0..n_groups) |g| {
        const base = g * 64;
        const v0: V8 = x[base..][0..8].*;
        const v1: V8 = x[base + 8 ..][0..8].*;
        const v2: V8 = x[base + 16 ..][0..8].*;
        const v3: V8 = x[base + 24 ..][0..8].*;
        const v4: V8 = x[base + 32 ..][0..8].*;
        const v5: V8 = x[base + 40 ..][0..8].*;
        const v6: V8 = x[base + 48 ..][0..8].*;
        const v7: V8 = x[base + 56 ..][0..8].*;

        const m01 = @max(@abs(v0), @abs(v1));
        const m23 = @max(@abs(v2), @abs(v3));
        const m45 = @max(@abs(v4), @abs(v5));
        const m67 = @max(@abs(v6), @abs(v7));
        const amax = @reduce(.Max, @max(@max(m01, m23), @max(m45, m67)));

        const sum_v = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
        const sum = @reduce(.Add, sum_v);

        const scale: f32 = amax / 127.0;
        const inv_scale: f32 = if (scale != 0.0) 1.0 / scale else 0.0;
        const idv: V8 = @splat(inv_scale);

        out_groups[g].scale = scale;
        out_groups[g].sum = sum;
        const V8i8 = @Vector(8, i8);
        out_groups[g].qs[0..8].* = @as(V8i8, @intFromFloat(@round(v0 * idv)));
        out_groups[g].qs[8..16].* = @as(V8i8, @intFromFloat(@round(v1 * idv)));
        out_groups[g].qs[16..24].* = @as(V8i8, @intFromFloat(@round(v2 * idv)));
        out_groups[g].qs[24..32].* = @as(V8i8, @intFromFloat(@round(v3 * idv)));
        out_groups[g].qs[32..40].* = @as(V8i8, @intFromFloat(@round(v4 * idv)));
        out_groups[g].qs[40..48].* = @as(V8i8, @intFromFloat(@round(v5 * idv)));
        out_groups[g].qs[48..56].* = @as(V8i8, @intFromFloat(@round(v6 * idv)));
        out_groups[g].qs[56..64].* = @as(V8i8, @intFromFloat(@round(v7 * idv)));

        // Pre-split even/odd indices once per group so 4-bit sdot needs 0 shuffles in the inner loop.
        const q_lo: @Vector(32, i8) = out_groups[g].qs[0..32].*;
        const q_hi: @Vector(32, i8) = out_groups[g].qs[32..64].*;
        const even_mask = [32]i32{
            0,             2,             4,             6,             8,             10,            12,            14,
            16,            18,            20,            22,            24,            26,            28,            30,
            ~@as(i32, 0),  ~@as(i32, 2),  ~@as(i32, 4),  ~@as(i32, 6),  ~@as(i32, 8),  ~@as(i32, 10), ~@as(i32, 12), ~@as(i32, 14),
            ~@as(i32, 16), ~@as(i32, 18), ~@as(i32, 20), ~@as(i32, 22), ~@as(i32, 24), ~@as(i32, 26), ~@as(i32, 28), ~@as(i32, 30),
        };
        const odd_mask = [32]i32{
            1,             3,             5,             7,             9,             11,            13,            15,
            17,            19,            21,            23,            25,            27,            29,            31,
            ~@as(i32, 1),  ~@as(i32, 3),  ~@as(i32, 5),  ~@as(i32, 7),  ~@as(i32, 9),  ~@as(i32, 11), ~@as(i32, 13), ~@as(i32, 15),
            ~@as(i32, 17), ~@as(i32, 19), ~@as(i32, 21), ~@as(i32, 23), ~@as(i32, 25), ~@as(i32, 27), ~@as(i32, 29), ~@as(i32, 31),
        };
        out_groups[g].qs_even = @shuffle(i8, q_lo, q_hi, even_mask);
        out_groups[g].qs_odd = @shuffle(i8, q_lo, q_hi, odd_mask);
    }
}

pub const HiggsV3Config = struct {
    n_layers: usize = 36,
    hidden_size: usize = 2560,
    intermediate_size: usize = 9728,
    n_heads: usize = 32,
    n_kv_heads: usize = 8,
    head_dim: usize = 128,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1_000_000.0,
    vocab_size: usize = 151_936,
    num_codebooks: usize = NUM_CODEBOOKS,
    audio_vocab_size: usize = AUDIO_VOCAB_SIZE,
    group_size: usize = DEFAULT_GROUP_SIZE,
};

pub const SynthesizeOptions = struct {
    max_frames: usize = 500,
    temperature: f32 = 0.8,
    top_k: usize = 50,
    seed: u64 = 42,
    ref_text: ?[]const u8 = null,
    ref_codes: ?[]const [NUM_CODEBOOKS]u32 = null,
    voice_cache_path: ?[]const u8 = null,
    use_gpu: bool = false,
    stage_timings: ?*metal.profile.StageTimings = null,
    ablation: higgs_tts_ablation.AblationConfig = .{},
    mlp_reuse: higgs_tts_mlp_reuse.MlpReuseConfig = .{},
    fresh_only: bool = false,
};

/// Pure-Zig loader for NumPy `.npy` (v1/v2) 2D `[T, 8]` int32/uint32/int64 reference voice codes.
pub fn loadRefCodesNpy(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) ![][NUM_CODEBOOKS]u32 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);

    const stat = try file.stat(io);
    const file_size: usize = std.math.cast(usize, stat.size) orelse return error.InvalidNpy;
    if (file_size < 16) return error.InvalidNpy;

    const buf = try allocator.alloc(u8, file_size);
    defer allocator.free(buf);
    const n_read = try file.readPositionalAll(io, buf, 0);
    if (n_read != file_size) return error.InvalidNpy;

    if (!std.mem.eql(u8, buf[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const major = buf[6];
    const header_len: usize = if (major == 1)
        std.mem.readInt(u16, buf[8..10], .little)
    else if (major == 2)
        std.mem.readInt(u32, buf[8..12], .little)
    else
        return error.UnsupportedNpyVersion;
    const data_offset: usize = (if (major == 1) @as(usize, 10) else @as(usize, 12)) + header_len;
    if (data_offset > file_size) return error.InvalidNpy;

    const header = buf[(if (major == 1) @as(usize, 10) else @as(usize, 12))..data_offset];
    const is_i4 = std.mem.indexOf(u8, header, "'<i4'") != null or std.mem.indexOf(u8, header, "'<u4'") != null;
    const is_i8 = std.mem.indexOf(u8, header, "'<i8'") != null or std.mem.indexOf(u8, header, "'<u8'") != null;
    if (!is_i4 and !is_i8) return error.UnsupportedNpyDtype;

    const elem_size: usize = if (is_i4) 4 else 8;
    const payload = buf[data_offset..];
    const total_elems = payload.len / elem_size;
    if (total_elems == 0 or total_elems % NUM_CODEBOOKS != 0) return error.InvalidNpyShape;
    const n_frames = total_elems / NUM_CODEBOOKS;

    const out = try allocator.alloc([NUM_CODEBOOKS]u32, n_frames);
    errdefer allocator.free(out);

    for (0..n_frames) |t| {
        for (0..NUM_CODEBOOKS) |cb| {
            const off = (t * NUM_CODEBOOKS + cb) * elem_size;
            const raw: u32 = if (is_i4)
                @intCast(@max(@as(i32, 0), std.mem.readInt(i32, payload[off..][0..4], .little)))
            else
                @intCast(@max(@as(i64, 0), std.mem.readInt(i64, payload[off..][0..8], .little)));
            out[t][cb] = raw;
        }
    }
    return out;
}

pub const SynthesizeResult = struct {
    pcm: []f32,
    sample_rate: u32,
    n_frames: usize,

    pub fn deinit(self: *SynthesizeResult, allocator: std.mem.Allocator) void {
        allocator.free(self.pcm);
        self.pcm = &.{};
        self.n_frames = 0;
    }
};

/// Optional zero-overhead observer for real forward pass telemetry and teacher-forcing
/// code injection (`higgs_tts_analyze.zig`, Wave 11 W11-C).
/// When `observer == null`, hot paths incur zero extra copies or GPU synchronizations.
pub const ForwardObserver = struct {
    ctx: *anyopaque,
    on_prompt_ready: ?*const fn (ctx: *anyopaque, prefix_len: usize, total_prompt_len: usize) void = null,
    on_layer_attn: ?*const fn (ctx: *anyopaque, layer_idx: usize, h_in: []const f32, delta_attn: []const f32) void = null,
    on_layer_mlp: ?*const fn (
        ctx: *anyopaque,
        layer_idx: usize,
        h_mid: []const f32,
        x_post_ln: []const f32,
        ffn_act: []const f32,
        delta_mlp: []const f32,
    ) void = null,
    on_layer_out: ?*const fn (ctx: *anyopaque, layer_idx: usize, h_out: []const f32) void = null,
    on_step_logits: ?*const fn (
        ctx: *anyopaque,
        step: usize,
        logits: []const f32,
        eos_seen: bool,
        tail_steps_left: usize,
    ) void = null,
    /// Optional code injection for teacher forcing.
    /// Called at each decode step after `on_step_logits`.
    /// Returns the `[8]u32` delayed codes to feed into `accumulateAudioFeedback` (and record),
    /// or `null` to stop decoding immediately.
    inject_codes: ?*const fn (
        ctx: *anyopaque,
        step: usize,
        sampled: [NUM_CODEBOOKS]u32,
    ) ?[NUM_CODEBOOKS]u32 = null,
    on_step_codes: ?*const fn (
        ctx: *anyopaque,
        step: usize,
        codes: [NUM_CODEBOOKS]u32,
        eos_seen: bool,
    ) void = null,
    /// Skip DAC audio decoding (returns empty PCM) when only telemetry/codes are needed.
    skip_dac: bool = false,
};

/// Zero-copy MLX affine 4-bit / 8-bit quantized linear layer.
/// Stores pointers directly into the mmap'd safetensors buffer.
/// Weight packing:
///   - `bits == 8`: 4 little-endian u8 values per u32.
///   - `bits == 4`: 8 little-endian 4-bit nibbles per u32.
/// Per-group dequantization: `w = @as(f32, @floatFromInt(q)) * scale + bias`.
pub const MlxAffineLinear = struct {
    weight_u32: [*]align(1) const u32,
    scales_bf16: [*]align(1) const u16,
    biases_bf16: [*]align(1) const u16,
    rows: usize,
    cols: usize,
    bits: u8 = 8,
    group_size: usize = DEFAULT_GROUP_SIZE,

    pub fn initFromSafetensors(
        sf: *const safetensors.SafetensorsFile,
        base_name: []const u8,
        expected_rows: usize,
        expected_cols: usize,
        group_size: usize,
    ) !MlxAffineLinear {
        std.debug.assert(expected_cols % 4 == 0);
        std.debug.assert(expected_cols % group_size == 0);

        var name_buf: [256]u8 = undefined;

        const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{base_name});
        const w_info = try sf.requireTensor(w_name);
        if (w_info.dtype != .u32) return error.UnexpectedTensorDtype;
        if (w_info.n_dims != 2 or w_info.dims[0] != expected_rows) {
            return error.UnexpectedTensorShape;
        }
        const packed_cols = w_info.dims[1];
        const bits: u8 = if (expected_cols % 32 == 0 and packed_cols * 32 == expected_cols)
            1
        else if (expected_cols % 16 == 0 and packed_cols * 16 == expected_cols)
            2
        else if (packed_cols * 32 == expected_cols * 3)
            3
        else if (expected_cols % 8 == 0 and packed_cols * 8 == expected_cols)
            4
        else if (packed_cols * 32 == expected_cols * 6)
            6
        else if (expected_cols % 4 == 0 and packed_cols * 4 == expected_cols)
            8
        else
            return error.UnexpectedTensorShape;

        if (w_info.data.len < expected_rows * packed_cols * @sizeOf(u32)) {
            return error.TruncatedTensorData;
        }

        const n_groups = expected_cols / group_size;

        const s_name = try std.fmt.bufPrint(&name_buf, "{s}.scales", .{base_name});
        const s_info = try sf.requireTensor(s_name);
        if (s_info.dtype != .bf16) return error.UnexpectedTensorDtype;
        if (s_info.n_dims != 2 or s_info.dims[0] != expected_rows or s_info.dims[1] != n_groups) {
            return error.UnexpectedTensorShape;
        }
        if (s_info.data.len < expected_rows * n_groups * @sizeOf(u16)) {
            return error.TruncatedTensorData;
        }

        const b_name = try std.fmt.bufPrint(&name_buf, "{s}.biases", .{base_name});
        const b_info = try sf.requireTensor(b_name);
        if (b_info.dtype != .bf16) return error.UnexpectedTensorDtype;
        if (b_info.n_dims != 2 or b_info.dims[0] != expected_rows or b_info.dims[1] != n_groups) {
            return error.UnexpectedTensorShape;
        }
        if (b_info.data.len < expected_rows * n_groups * @sizeOf(u16)) {
            return error.TruncatedTensorData;
        }

        return .{
            .weight_u32 = @ptrCast(w_info.data.ptr),
            .scales_bf16 = @ptrCast(s_info.data.ptr),
            .biases_bf16 = @ptrCast(b_info.data.ptr),
            .rows = expected_rows,
            .cols = expected_cols,
            .bits = bits,
            .group_size = group_size,
        };
    }

    inline fn unpack8x1(p: u32) @Vector(8, f32) {
        return .{
            @floatFromInt(p & 0x1),
            @floatFromInt((p >> 1) & 0x1),
            @floatFromInt((p >> 2) & 0x1),
            @floatFromInt((p >> 3) & 0x1),
            @floatFromInt((p >> 4) & 0x1),
            @floatFromInt((p >> 5) & 0x1),
            @floatFromInt((p >> 6) & 0x1),
            @floatFromInt((p >> 7) & 0x1),
        };
    }

    inline fn unpack8x2(p: u32) @Vector(8, f32) {
        return .{
            @floatFromInt(p & 0x3),
            @floatFromInt((p >> 2) & 0x3),
            @floatFromInt((p >> 4) & 0x3),
            @floatFromInt((p >> 6) & 0x3),
            @floatFromInt((p >> 8) & 0x3),
            @floatFromInt((p >> 10) & 0x3),
            @floatFromInt((p >> 12) & 0x3),
            @floatFromInt((p >> 14) & 0x3),
        };
    }

    inline fn unpack8x3(bp: [*]const u8) @Vector(8, f32) {
        const v: u32 = @as(u32, bp[0]) | (@as(u32, bp[1]) << 8) | (@as(u32, bp[2]) << 16);
        return .{
            @floatFromInt(v & 0x7),
            @floatFromInt((v >> 3) & 0x7),
            @floatFromInt((v >> 6) & 0x7),
            @floatFromInt((v >> 9) & 0x7),
            @floatFromInt((v >> 12) & 0x7),
            @floatFromInt((v >> 15) & 0x7),
            @floatFromInt((v >> 18) & 0x7),
            @floatFromInt((v >> 21) & 0x7),
        };
    }

    inline fn unpack8x4(p: u32) @Vector(8, f32) {
        return .{
            @floatFromInt(p & 0xF),
            @floatFromInt((p >> 4) & 0xF),
            @floatFromInt((p >> 8) & 0xF),
            @floatFromInt((p >> 12) & 0xF),
            @floatFromInt((p >> 16) & 0xF),
            @floatFromInt((p >> 20) & 0xF),
            @floatFromInt((p >> 24) & 0xF),
            @floatFromInt((p >> 28) & 0xF),
        };
    }

    inline fn unpack8x6(bp: [*]const u8) @Vector(8, f32) {
        const b0 = bp[0];
        const b1 = bp[1];
        const b2 = bp[2];
        const b3 = bp[3];
        const b4 = bp[4];
        const b5 = bp[5];
        return .{
            @floatFromInt(b0 & 0x3F),
            @floatFromInt(((b0 >> 6) | (b1 << 2)) & 0x3F),
            @floatFromInt(((b1 >> 4) | (b2 << 4)) & 0x3F),
            @floatFromInt((b2 >> 2) & 0x3F),
            @floatFromInt(b3 & 0x3F),
            @floatFromInt(((b3 >> 6) | (b4 << 2)) & 0x3F),
            @floatFromInt(((b4 >> 4) | (b5 << 4)) & 0x3F),
            @floatFromInt((b5 >> 2) & 0x3F),
        };
    }

    inline fn unpack8x8(p0: u32, p1: u32) @Vector(8, f32) {
        return .{
            @floatFromInt(@as(u8, @truncate(p0))),
            @floatFromInt(@as(u8, @truncate(p0 >> 8))),
            @floatFromInt(@as(u8, @truncate(p0 >> 16))),
            @floatFromInt(@as(u8, @truncate(p0 >> 24))),
            @floatFromInt(@as(u8, @truncate(p1))),
            @floatFromInt(@as(u8, @truncate(p1 >> 8))),
            @floatFromInt(@as(u8, @truncate(p1 >> 16))),
            @floatFromInt(@as(u8, @truncate(p1 >> 24))),
        };
    }

    /// On-the-fly SIMD `@Vector(8, f32)` dequantize + dot product for a single row.
    pub inline fn dotRow(self: *const MlxAffineLinear, row: usize, x: []const f32) f32 {
        std.debug.assert(row < self.rows);
        std.debug.assert(x.len >= self.cols);

        const V8 = @Vector(8, f32);
        const n_groups = self.cols / self.group_size;
        const s_row = self.scales_bf16 + row * n_groups;
        const b_row = self.biases_bf16 + row * n_groups;

        var acc0: V8 = @splat(0.0);
        var acc1: V8 = @splat(0.0);

        if (self.bits == 1) {
            const packed_stride = self.cols / 32;
            const w_row = self.weight_u32 + row * packed_stride;

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 32 <= g_end) : (i += 32) {
                    const word = w_row[i / 32];
                    const w0 = @mulAdd(V8, unpack8x1(word), scale_v, bias_v);
                    acc0 = @mulAdd(V8, w0, @as(V8, x[i..][0..8].*), acc0);

                    const w1 = @mulAdd(V8, unpack8x1(word >> 8), scale_v, bias_v);
                    acc1 = @mulAdd(V8, w1, @as(V8, x[i + 8 ..][0..8].*), acc1);

                    const w2 = @mulAdd(V8, unpack8x1(word >> 16), scale_v, bias_v);
                    acc0 = @mulAdd(V8, w2, @as(V8, x[i + 16 ..][0..8].*), acc0);

                    const w3 = @mulAdd(V8, unpack8x1(word >> 24), scale_v, bias_v);
                    acc1 = @mulAdd(V8, w3, @as(V8, x[i + 24 ..][0..8].*), acc1);
                }
            }
        } else if (self.bits == 2) {
            const packed_stride = self.cols / 16;
            const w_row = self.weight_u32 + row * packed_stride;

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 16 <= g_end) : (i += 16) {
                    const word = w_row[i / 16];
                    const w0 = @mulAdd(V8, unpack8x2(word), scale_v, bias_v);
                    const x0: V8 = x[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);

                    const w1 = @mulAdd(V8, unpack8x2(word >> 16), scale_v, bias_v);
                    const x1: V8 = x[i + 8 ..][0..8].*;
                    acc1 = @mulAdd(V8, w1, x1, acc1);
                }
            }
        } else if (self.bits == 3) {
            const packed_stride = (self.cols * 3) / 32;
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + row * packed_stride);

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 16 <= g_end) : (i += 16) {
                    const bp = w_bytes + (i * 3) / 8;
                    const w0 = @mulAdd(V8, unpack8x3(bp), scale_v, bias_v);
                    const x0: V8 = x[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);

                    const w1 = @mulAdd(V8, unpack8x3(bp + 3), scale_v, bias_v);
                    const x1: V8 = x[i + 8 ..][0..8].*;
                    acc1 = @mulAdd(V8, w1, x1, acc1);
                }
                while (i + 8 <= g_end) : (i += 8) {
                    const bp = w_bytes + (i * 3) / 8;
                    const w0 = @mulAdd(V8, unpack8x3(bp), scale_v, bias_v);
                    const x0: V8 = x[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);
                }
            }
        } else if (self.bits == 4) {
            const packed_stride = self.cols / 8;
            const w_row = self.weight_u32 + row * packed_stride;

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 16 <= g_end) : (i += 16) {
                    const w0 = @mulAdd(V8, unpack8x4(w_row[i / 8]), scale_v, bias_v);
                    const x0: V8 = x[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);

                    const w1 = @mulAdd(V8, unpack8x4(w_row[i / 8 + 1]), scale_v, bias_v);
                    const x1: V8 = x[i + 8 ..][0..8].*;
                    acc1 = @mulAdd(V8, w1, x1, acc1);
                }
                while (i + 8 <= g_end) : (i += 8) {
                    const w0 = @mulAdd(V8, unpack8x4(w_row[i / 8]), scale_v, bias_v);
                    const x0: V8 = x[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);
                }
            }
        } else if (self.bits == 6) {
            const packed_stride = (self.cols * 6) / 32;
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + row * packed_stride);

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 16 <= g_end) : (i += 16) {
                    const bp = w_bytes + (i * 3) / 4;
                    const w0 = @mulAdd(V8, unpack8x6(bp), scale_v, bias_v);
                    const x0: V8 = x[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);

                    const w1 = @mulAdd(V8, unpack8x6(bp + 6), scale_v, bias_v);
                    const x1: V8 = x[i + 8 ..][0..8].*;
                    acc1 = @mulAdd(V8, w1, x1, acc1);
                }
                while (i + 8 <= g_end) : (i += 8) {
                    const bp = w_bytes + (i * 3) / 4;
                    const w0 = @mulAdd(V8, unpack8x6(bp), scale_v, bias_v);
                    const x0: V8 = x[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);
                }
            }
        } else {
            const packed_stride = self.cols / 4;
            const w_row = self.weight_u32 + row * packed_stride;

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 16 <= g_end) : (i += 16) {
                    const w0 = @mulAdd(V8, unpack8x8(w_row[i / 4], w_row[i / 4 + 1]), scale_v, bias_v);
                    const x0: V8 = x[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);

                    const w1 = @mulAdd(V8, unpack8x8(w_row[i / 4 + 2], w_row[i / 4 + 3]), scale_v, bias_v);
                    const x1: V8 = x[i + 8 ..][0..8].*;
                    acc1 = @mulAdd(V8, w1, x1, acc1);
                }
                while (i + 8 <= g_end) : (i += 8) {
                    const w0 = @mulAdd(V8, unpack8x8(w_row[i / 4], w_row[i / 4 + 1]), scale_v, bias_v);
                    const x0: V8 = x[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);
                }
            }
        }

        return @reduce(.Add, acc0 + acc1);
    }

    /// 4-row SIMD unrolled dequantize + dot product: reads `x` once per 4 weight rows.
    pub inline fn dot4Rows(self: *const MlxAffineLinear, row0: usize, x: []const f32, out4: *[4]f32) void {
        std.debug.assert(row0 + 4 <= self.rows);
        std.debug.assert(x.len >= self.cols);

        const V8 = @Vector(8, f32);
        const n_groups = self.cols / self.group_size;

        const s0 = self.scales_bf16 + row0 * n_groups;
        const s1 = self.scales_bf16 + (row0 + 1) * n_groups;
        const s2 = self.scales_bf16 + (row0 + 2) * n_groups;
        const s3 = self.scales_bf16 + (row0 + 3) * n_groups;

        const b0 = self.biases_bf16 + row0 * n_groups;
        const b1 = self.biases_bf16 + (row0 + 1) * n_groups;
        const b2 = self.biases_bf16 + (row0 + 2) * n_groups;
        const b3 = self.biases_bf16 + (row0 + 3) * n_groups;

        var acc0: V8 = @splat(0.0);
        var acc1: V8 = @splat(0.0);
        var acc2: V8 = @splat(0.0);
        var acc3: V8 = @splat(0.0);

        if (self.bits == 1) {
            const packed_stride = self.cols / 32;
            const w0 = self.weight_u32 + row0 * packed_stride;
            const w1 = self.weight_u32 + (row0 + 1) * packed_stride;
            const w2 = self.weight_u32 + (row0 + 2) * packed_stride;
            const w3 = self.weight_u32 + (row0 + 3) * packed_stride;

            for (0..n_groups) |g| {
                const sv0: V8 = @splat(safetensors.bf16ToF32(s0[g]));
                const sv1: V8 = @splat(safetensors.bf16ToF32(s1[g]));
                const sv2: V8 = @splat(safetensors.bf16ToF32(s2[g]));
                const sv3: V8 = @splat(safetensors.bf16ToF32(s3[g]));

                const bv0: V8 = @splat(safetensors.bf16ToF32(b0[g]));
                const bv1: V8 = @splat(safetensors.bf16ToF32(b1[g]));
                const bv2: V8 = @splat(safetensors.bf16ToF32(b2[g]));
                const bv3: V8 = @splat(safetensors.bf16ToF32(b3[g]));

                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 32 <= g_end) : (i += 32) {
                    const wi = i / 32;
                    const p0 = w0[wi];
                    const p1 = w1[wi];
                    const p2 = w2[wi];
                    const p3 = w3[wi];
                    inline for (0..4) |k| {
                        const xk: V8 = x[i + k * 8 ..][0..8].*;
                        const sh: u5 = @intCast(k * 8);
                        acc0 = @mulAdd(V8, @mulAdd(V8, unpack8x1(p0 >> sh), sv0, bv0), xk, acc0);
                        acc1 = @mulAdd(V8, @mulAdd(V8, unpack8x1(p1 >> sh), sv1, bv1), xk, acc1);
                        acc2 = @mulAdd(V8, @mulAdd(V8, unpack8x1(p2 >> sh), sv2, bv2), xk, acc2);
                        acc3 = @mulAdd(V8, @mulAdd(V8, unpack8x1(p3 >> sh), sv3, bv3), xk, acc3);
                    }
                }
            }
        } else if (self.bits == 2) {
            const packed_stride = self.cols / 16;
            const w0 = self.weight_u32 + row0 * packed_stride;
            const w1 = self.weight_u32 + (row0 + 1) * packed_stride;
            const w2 = self.weight_u32 + (row0 + 2) * packed_stride;
            const w3 = self.weight_u32 + (row0 + 3) * packed_stride;

            for (0..n_groups) |g| {
                const sv0: V8 = @splat(safetensors.bf16ToF32(s0[g]));
                const sv1: V8 = @splat(safetensors.bf16ToF32(s1[g]));
                const sv2: V8 = @splat(safetensors.bf16ToF32(s2[g]));
                const sv3: V8 = @splat(safetensors.bf16ToF32(s3[g]));

                const bv0: V8 = @splat(safetensors.bf16ToF32(b0[g]));
                const bv1: V8 = @splat(safetensors.bf16ToF32(b1[g]));
                const bv2: V8 = @splat(safetensors.bf16ToF32(b2[g]));
                const bv3: V8 = @splat(safetensors.bf16ToF32(b3[g]));

                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 16 <= g_end) : (i += 16) {
                    const x_lo: V8 = x[i..][0..8].*;
                    const x_hi: V8 = x[i + 8 ..][0..8].*;
                    const wi = i / 16;
                    const p0 = w0[wi];
                    const p1 = w1[wi];
                    const p2 = w2[wi];
                    const p3 = w3[wi];
                    acc0 = @mulAdd(V8, @mulAdd(V8, unpack8x2(p0), sv0, bv0), x_lo, acc0);
                    acc1 = @mulAdd(V8, @mulAdd(V8, unpack8x2(p1), sv1, bv1), x_lo, acc1);
                    acc2 = @mulAdd(V8, @mulAdd(V8, unpack8x2(p2), sv2, bv2), x_lo, acc2);
                    acc3 = @mulAdd(V8, @mulAdd(V8, unpack8x2(p3), sv3, bv3), x_lo, acc3);

                    acc0 = @mulAdd(V8, @mulAdd(V8, unpack8x2(p0 >> 16), sv0, bv0), x_hi, acc0);
                    acc1 = @mulAdd(V8, @mulAdd(V8, unpack8x2(p1 >> 16), sv1, bv1), x_hi, acc1);
                    acc2 = @mulAdd(V8, @mulAdd(V8, unpack8x2(p2 >> 16), sv2, bv2), x_hi, acc2);
                    acc3 = @mulAdd(V8, @mulAdd(V8, unpack8x2(p3 >> 16), sv3, bv3), x_hi, acc3);
                }
            }
        } else if (self.bits == 3) {
            const packed_stride = (self.cols * 3) / 32;
            const w0: [*]const u8 = @ptrCast(self.weight_u32 + row0 * packed_stride);
            const w1: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 1) * packed_stride);
            const w2: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 2) * packed_stride);
            const w3: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 3) * packed_stride);

            for (0..n_groups) |g| {
                const sv0: V8 = @splat(safetensors.bf16ToF32(s0[g]));
                const sv1: V8 = @splat(safetensors.bf16ToF32(s1[g]));
                const sv2: V8 = @splat(safetensors.bf16ToF32(s2[g]));
                const sv3: V8 = @splat(safetensors.bf16ToF32(s3[g]));

                const bv0: V8 = @splat(safetensors.bf16ToF32(b0[g]));
                const bv1: V8 = @splat(safetensors.bf16ToF32(b1[g]));
                const bv2: V8 = @splat(safetensors.bf16ToF32(b2[g]));
                const bv3: V8 = @splat(safetensors.bf16ToF32(b3[g]));

                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 8 <= g_end) : (i += 8) {
                    const xv: V8 = x[i..][0..8].*;
                    const boff = (i * 3) / 8;
                    acc0 = @mulAdd(V8, @mulAdd(V8, unpack8x3(w0 + boff), sv0, bv0), xv, acc0);
                    acc1 = @mulAdd(V8, @mulAdd(V8, unpack8x3(w1 + boff), sv1, bv1), xv, acc1);
                    acc2 = @mulAdd(V8, @mulAdd(V8, unpack8x3(w2 + boff), sv2, bv2), xv, acc2);
                    acc3 = @mulAdd(V8, @mulAdd(V8, unpack8x3(w3 + boff), sv3, bv3), xv, acc3);
                }
            }
        } else if (self.bits == 4) {
            const packed_stride = self.cols / 8;
            const w0 = self.weight_u32 + row0 * packed_stride;
            const w1 = self.weight_u32 + (row0 + 1) * packed_stride;
            const w2 = self.weight_u32 + (row0 + 2) * packed_stride;
            const w3 = self.weight_u32 + (row0 + 3) * packed_stride;

            for (0..n_groups) |g| {
                const sv0: V8 = @splat(safetensors.bf16ToF32(s0[g]));
                const sv1: V8 = @splat(safetensors.bf16ToF32(s1[g]));
                const sv2: V8 = @splat(safetensors.bf16ToF32(s2[g]));
                const sv3: V8 = @splat(safetensors.bf16ToF32(s3[g]));

                const bv0: V8 = @splat(safetensors.bf16ToF32(b0[g]));
                const bv1: V8 = @splat(safetensors.bf16ToF32(b1[g]));
                const bv2: V8 = @splat(safetensors.bf16ToF32(b2[g]));
                const bv3: V8 = @splat(safetensors.bf16ToF32(b3[g]));

                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 8 <= g_end) : (i += 8) {
                    const xv: V8 = x[i..][0..8].*;
                    const wi = i / 8;
                    acc0 = @mulAdd(V8, @mulAdd(V8, unpack8x4(w0[wi]), sv0, bv0), xv, acc0);
                    acc1 = @mulAdd(V8, @mulAdd(V8, unpack8x4(w1[wi]), sv1, bv1), xv, acc1);
                    acc2 = @mulAdd(V8, @mulAdd(V8, unpack8x4(w2[wi]), sv2, bv2), xv, acc2);
                    acc3 = @mulAdd(V8, @mulAdd(V8, unpack8x4(w3[wi]), sv3, bv3), xv, acc3);
                }
            }
        } else if (self.bits == 6) {
            const packed_stride = (self.cols * 6) / 32;
            const w0: [*]const u8 = @ptrCast(self.weight_u32 + row0 * packed_stride);
            const w1: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 1) * packed_stride);
            const w2: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 2) * packed_stride);
            const w3: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 3) * packed_stride);

            for (0..n_groups) |g| {
                const sv0: V8 = @splat(safetensors.bf16ToF32(s0[g]));
                const sv1: V8 = @splat(safetensors.bf16ToF32(s1[g]));
                const sv2: V8 = @splat(safetensors.bf16ToF32(s2[g]));
                const sv3: V8 = @splat(safetensors.bf16ToF32(s3[g]));

                const bv0: V8 = @splat(safetensors.bf16ToF32(b0[g]));
                const bv1: V8 = @splat(safetensors.bf16ToF32(b1[g]));
                const bv2: V8 = @splat(safetensors.bf16ToF32(b2[g]));
                const bv3: V8 = @splat(safetensors.bf16ToF32(b3[g]));

                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 8 <= g_end) : (i += 8) {
                    const xv: V8 = x[i..][0..8].*;
                    const boff = (i * 3) / 4;
                    acc0 = @mulAdd(V8, @mulAdd(V8, unpack8x6(w0 + boff), sv0, bv0), xv, acc0);
                    acc1 = @mulAdd(V8, @mulAdd(V8, unpack8x6(w1 + boff), sv1, bv1), xv, acc1);
                    acc2 = @mulAdd(V8, @mulAdd(V8, unpack8x6(w2 + boff), sv2, bv2), xv, acc2);
                    acc3 = @mulAdd(V8, @mulAdd(V8, unpack8x6(w3 + boff), sv3, bv3), xv, acc3);
                }
            }
        } else {
            const packed_stride = self.cols / 4;
            const w0 = self.weight_u32 + row0 * packed_stride;
            const w1 = self.weight_u32 + (row0 + 1) * packed_stride;
            const w2 = self.weight_u32 + (row0 + 2) * packed_stride;
            const w3 = self.weight_u32 + (row0 + 3) * packed_stride;

            for (0..n_groups) |g| {
                const sv0: V8 = @splat(safetensors.bf16ToF32(s0[g]));
                const sv1: V8 = @splat(safetensors.bf16ToF32(s1[g]));
                const sv2: V8 = @splat(safetensors.bf16ToF32(s2[g]));
                const sv3: V8 = @splat(safetensors.bf16ToF32(s3[g]));

                const bv0: V8 = @splat(safetensors.bf16ToF32(b0[g]));
                const bv1: V8 = @splat(safetensors.bf16ToF32(b1[g]));
                const bv2: V8 = @splat(safetensors.bf16ToF32(b2[g]));
                const bv3: V8 = @splat(safetensors.bf16ToF32(b3[g]));

                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;

                var i = g_start;
                while (i + 8 <= g_end) : (i += 8) {
                    const xv: V8 = x[i..][0..8].*;
                    const wi = i / 4;
                    acc0 = @mulAdd(V8, @mulAdd(V8, unpack8x8(w0[wi], w0[wi + 1]), sv0, bv0), xv, acc0);
                    acc1 = @mulAdd(V8, @mulAdd(V8, unpack8x8(w1[wi], w1[wi + 1]), sv1, bv1), xv, acc1);
                    acc2 = @mulAdd(V8, @mulAdd(V8, unpack8x8(w2[wi], w2[wi + 1]), sv2, bv2), xv, acc2);
                    acc3 = @mulAdd(V8, @mulAdd(V8, unpack8x8(w3[wi], w3[wi + 1]), sv3, bv3), xv, acc3);
                }
            }
        }

        out4[0] = @reduce(.Add, acc0);
        out4[1] = @reduce(.Add, acc1);
        out4[2] = @reduce(.Add, acc2);
        out4[3] = @reduce(.Add, acc3);
    }

    const INTERLEAVE_16_MASK: @Vector(32, i32) = .{
        0,  -1,  1,  -2,  2,  -3,  3,  -4,
        4,  -5,  5,  -6,  6,  -7,  7,  -8,
        8,  -9,  9,  -10, 10, -11, 11, -12,
        12, -13, 13, -14, 14, -15, 15, -16,
    };

    inline fn unpack32x1ToI8(bytes_ptr: [*]const u8) @Vector(32, i8) {
        const w: u32 = std.mem.readInt(u32, bytes_ptr[0..4], .little);
        var out: [32]i8 = undefined;
        inline for (0..32) |k| {
            out[k] = @intCast((w >> @as(u5, @intCast(k))) & 1);
        }
        return out;
    }

    inline fn unpack32x4ToI8(bytes_ptr: [*]const u8) @Vector(32, i8) {
        const raw: @Vector(16, u8) = bytes_ptr[0..16].*;
        const lo: @Vector(16, u8) = raw & @as(@Vector(16, u8), @splat(0x0F));
        const hi: @Vector(16, u8) = raw >> @as(@Vector(16, u3), @splat(4));
        const interleaved: @Vector(32, u8) = @shuffle(u8, lo, hi, INTERLEAVE_16_MASK);
        return @bitCast(interleaved);
    }

    inline fn unpack32x2ToI8(bytes_ptr: [*]const u8) @Vector(32, i8) {
        const raw: @Vector(8, u8) = bytes_ptr[0..8].*;
        const mask2: @Vector(8, u8) = @splat(0x03);
        const v0: @Vector(8, u8) = raw & mask2;
        const v1: @Vector(8, u8) = (raw >> @as(@Vector(8, u3), @splat(2))) & mask2;
        const v2: @Vector(8, u8) = (raw >> @as(@Vector(8, u3), @splat(4))) & mask2;
        const v3: @Vector(8, u8) = raw >> @as(@Vector(8, u3), @splat(6));
        const p01: @Vector(16, u8) = @shuffle(u8, v0, v1, [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 });
        const p23: @Vector(16, u8) = @shuffle(u8, v2, v3, [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 });
        const out: @Vector(32, u8) = @shuffle(u8, p01, p23, [32]i32{
            0,  1,  -1,  -2,  2,  3,  -3,  -4,
            4,  5,  -5,  -6,  6,  7,  -7,  -8,
            8,  9,  -9,  -10, 10, 11, -11, -12,
            12, 13, -13, -14, 14, 15, -15, -16,
        });
        return @bitCast(out);
    }

    inline fn unpack32x3ToI8(bp: [*]const u8) @Vector(32, i8) {
        var out: [32]i8 = undefined;
        inline for (0..4) |k| {
            const v: u32 = @as(u32, bp[k * 3]) | (@as(u32, bp[k * 3 + 1]) << 8) | (@as(u32, bp[k * 3 + 2]) << 16);
            out[k * 8 + 0] = @intCast(v & 0x7);
            out[k * 8 + 1] = @intCast((v >> 3) & 0x7);
            out[k * 8 + 2] = @intCast((v >> 6) & 0x7);
            out[k * 8 + 3] = @intCast((v >> 9) & 0x7);
            out[k * 8 + 4] = @intCast((v >> 12) & 0x7);
            out[k * 8 + 5] = @intCast((v >> 15) & 0x7);
            out[k * 8 + 6] = @intCast((v >> 18) & 0x7);
            out[k * 8 + 7] = @intCast((v >> 21) & 0x7);
        }
        return out;
    }

    inline fn unpack32x6ToI8(bp: [*]const u8) @Vector(32, i8) {
        var out: [32]i8 = undefined;
        inline for (0..8) |k| {
            const b0 = bp[k * 3];
            const b1 = bp[k * 3 + 1];
            const b2 = bp[k * 3 + 2];
            out[k * 4 + 0] = @intCast(b0 & 0x3F);
            out[k * 4 + 1] = @intCast(((b0 >> 6) | (b1 << 2)) & 0x3F);
            out[k * 4 + 2] = @intCast(((b1 >> 4) | (b2 << 4)) & 0x3F);
            out[k * 4 + 3] = @intCast((b2 >> 2) & 0x3F);
        }
        return out;
    }

    inline fn unpack32x8CenteredToI8(bytes_ptr: [*]const u8) @Vector(32, i8) {
        const raw: @Vector(32, u8) = bytes_ptr[0..32].*;
        const centered: @Vector(32, u8) = raw ^ @as(@Vector(32, u8), @splat(0x80));
        return @bitCast(centered);
    }

    /// Integer `sdot.4s` single-row dot product against pre-quantized `x_q` (`group_size == 64`).
    pub inline fn dotRowQuantized(self: *const MlxAffineLinear, row: usize, x_q: []const QuantizedGroup64) f32 {
        std.debug.assert(row < self.rows);
        std.debug.assert(self.group_size == 64);

        const n_groups = self.cols / 64;
        const s_row = self.scales_bf16 + row * n_groups;
        const b_row = self.biases_bf16 + row * n_groups;
        var acc: f32 = 0.0;

        if (self.bits == 1) {
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + row * (self.cols / 32));
            for (0..n_groups) |g| {
                const sw = safetensors.bf16ToF32(s_row[g]);
                const bw = safetensors.bf16ToF32(b_row[g]);
                const xg = &x_q[g];
                const wb = w_bytes + g * 8;

                const w_lo = unpack32x1ToI8(wb);
                const w_hi = unpack32x1ToI8(wb + 4);
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;

                const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                acc += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
            }
        } else if (self.bits == 2) {
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + row * (self.cols / 16));
            for (0..n_groups) |g| {
                const sw = safetensors.bf16ToF32(s_row[g]);
                const bw = safetensors.bf16ToF32(b_row[g]);
                const xg = &x_q[g];
                const wb = w_bytes + g * 16;

                const w_lo = unpack32x2ToI8(wb);
                const w_hi = unpack32x2ToI8(wb + 8);
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;

                const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                acc += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
            }
        } else if (self.bits == 3) {
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + row * ((self.cols * 3) / 32));
            for (0..n_groups) |g| {
                const sw = safetensors.bf16ToF32(s_row[g]);
                const bw = safetensors.bf16ToF32(b_row[g]);
                const xg = &x_q[g];
                const wb = w_bytes + g * 24;

                const w_lo = unpack32x3ToI8(wb);
                const w_hi = unpack32x3ToI8(wb + 12);
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;

                const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                acc += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
            }
        } else if (self.bits == 4) {
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + row * (self.cols / 8));
            for (0..n_groups) |g| {
                const sw = safetensors.bf16ToF32(s_row[g]);
                const bw = safetensors.bf16ToF32(b_row[g]);
                const xg = &x_q[g];
                const wb = w_bytes + g * 32;

                const raw32: @Vector(32, u8) = wb[0..32].*;
                const w_even: @Vector(32, i8) = @bitCast(raw32 & @as(@Vector(32, u8), @splat(0x0F)));
                const w_odd: @Vector(32, i8) = @bitCast(raw32 >> @as(@Vector(32, u8), @splat(4)));
                const x_even: @Vector(32, i8) = xg.qs_even;
                const x_odd: @Vector(32, i8) = xg.qs_odd;

                const dot_i32 = kernels.dot32i8(w_even, x_even) + kernels.dot32i8(w_odd, x_odd);
                acc += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
            }
        } else if (self.bits == 6) {
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + row * ((self.cols * 6) / 32));
            for (0..n_groups) |g| {
                const sw = safetensors.bf16ToF32(s_row[g]);
                const bw = safetensors.bf16ToF32(b_row[g]);
                const xg = &x_q[g];
                const wb = w_bytes + g * 48;

                const w_lo = unpack32x6ToI8(wb);
                const w_hi = unpack32x6ToI8(wb + 24);
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;

                const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                acc += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
            }
        } else {
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + row * (self.cols / 4));
            for (0..n_groups) |g| {
                const sw = safetensors.bf16ToF32(s_row[g]);
                const bw = safetensors.bf16ToF32(b_row[g]);
                const xg = &x_q[g];
                const wb = w_bytes + g * 64;

                const w_lo = unpack32x8CenteredToI8(wb);
                const w_hi = unpack32x8CenteredToI8(wb + 32);
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;

                const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                acc += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + (bw + 128.0 * sw) * xg.sum;
            }
        }
        return acc;
    }

    /// 4-row unrolled integer `sdot.4s` dot product: reads `x_q` once per 4 weight rows.
    pub inline fn dot4RowsQuantized(self: *const MlxAffineLinear, row0: usize, x_q: []const QuantizedGroup64, out4: *[4]f32) void {
        std.debug.assert(row0 + 4 <= self.rows);
        std.debug.assert(self.group_size == 64);

        const n_groups = self.cols / 64;
        const s0 = self.scales_bf16 + row0 * n_groups;
        const s1 = self.scales_bf16 + (row0 + 1) * n_groups;
        const s2 = self.scales_bf16 + (row0 + 2) * n_groups;
        const s3 = self.scales_bf16 + (row0 + 3) * n_groups;

        const b0 = self.biases_bf16 + row0 * n_groups;
        const b1 = self.biases_bf16 + (row0 + 1) * n_groups;
        const b2 = self.biases_bf16 + (row0 + 2) * n_groups;
        const b3 = self.biases_bf16 + (row0 + 3) * n_groups;

        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;

        if (self.bits == 1) {
            const stride = self.cols / 32;
            const w0: [*]const u8 = @ptrCast(self.weight_u32 + row0 * stride);
            const w1: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 1) * stride);
            const w2: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 2) * stride);
            const w3: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 3) * stride);

            for (0..n_groups) |g| {
                const xg = &x_q[g];
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                const xs = xg.scale;
                const xsum = xg.sum;
                const off = g * 8;

                const d0 = kernels.dot32i8(unpack32x1ToI8(w0 + off), x_lo) + kernels.dot32i8(unpack32x1ToI8(w0 + off + 4), x_hi);
                const d1 = kernels.dot32i8(unpack32x1ToI8(w1 + off), x_lo) + kernels.dot32i8(unpack32x1ToI8(w1 + off + 4), x_hi);
                const d2 = kernels.dot32i8(unpack32x1ToI8(w2 + off), x_lo) + kernels.dot32i8(unpack32x1ToI8(w2 + off + 4), x_hi);
                const d3 = kernels.dot32i8(unpack32x1ToI8(w3 + off), x_lo) + kernels.dot32i8(unpack32x1ToI8(w3 + off + 4), x_hi);

                acc0 += @as(f32, @floatFromInt(d0)) * (safetensors.bf16ToF32(s0[g]) * xs) + safetensors.bf16ToF32(b0[g]) * xsum;
                acc1 += @as(f32, @floatFromInt(d1)) * (safetensors.bf16ToF32(s1[g]) * xs) + safetensors.bf16ToF32(b1[g]) * xsum;
                acc2 += @as(f32, @floatFromInt(d2)) * (safetensors.bf16ToF32(s2[g]) * xs) + safetensors.bf16ToF32(b2[g]) * xsum;
                acc3 += @as(f32, @floatFromInt(d3)) * (safetensors.bf16ToF32(s3[g]) * xs) + safetensors.bf16ToF32(b3[g]) * xsum;
            }
        } else if (self.bits == 2) {
            const stride = self.cols / 16;
            const w0: [*]const u8 = @ptrCast(self.weight_u32 + row0 * stride);
            const w1: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 1) * stride);
            const w2: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 2) * stride);
            const w3: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 3) * stride);

            for (0..n_groups) |g| {
                const xg = &x_q[g];
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                const xs = xg.scale;
                const xsum = xg.sum;
                const off = g * 16;

                const d0 = kernels.dot32i8(unpack32x2ToI8(w0 + off), x_lo) + kernels.dot32i8(unpack32x2ToI8(w0 + off + 8), x_hi);
                const d1 = kernels.dot32i8(unpack32x2ToI8(w1 + off), x_lo) + kernels.dot32i8(unpack32x2ToI8(w1 + off + 8), x_hi);
                const d2 = kernels.dot32i8(unpack32x2ToI8(w2 + off), x_lo) + kernels.dot32i8(unpack32x2ToI8(w2 + off + 8), x_hi);
                const d3 = kernels.dot32i8(unpack32x2ToI8(w3 + off), x_lo) + kernels.dot32i8(unpack32x2ToI8(w3 + off + 8), x_hi);

                acc0 += @as(f32, @floatFromInt(d0)) * (safetensors.bf16ToF32(s0[g]) * xs) + safetensors.bf16ToF32(b0[g]) * xsum;
                acc1 += @as(f32, @floatFromInt(d1)) * (safetensors.bf16ToF32(s1[g]) * xs) + safetensors.bf16ToF32(b1[g]) * xsum;
                acc2 += @as(f32, @floatFromInt(d2)) * (safetensors.bf16ToF32(s2[g]) * xs) + safetensors.bf16ToF32(b2[g]) * xsum;
                acc3 += @as(f32, @floatFromInt(d3)) * (safetensors.bf16ToF32(s3[g]) * xs) + safetensors.bf16ToF32(b3[g]) * xsum;
            }
        } else if (self.bits == 3) {
            const stride = (self.cols * 3) / 32;
            const w0: [*]const u8 = @ptrCast(self.weight_u32 + row0 * stride);
            const w1: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 1) * stride);
            const w2: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 2) * stride);
            const w3: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 3) * stride);

            for (0..n_groups) |g| {
                const xg = &x_q[g];
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                const xs = xg.scale;
                const xsum = xg.sum;
                const off = g * 24;

                const d0 = kernels.dot32i8(unpack32x3ToI8(w0 + off), x_lo) + kernels.dot32i8(unpack32x3ToI8(w0 + off + 12), x_hi);
                const d1 = kernels.dot32i8(unpack32x3ToI8(w1 + off), x_lo) + kernels.dot32i8(unpack32x3ToI8(w1 + off + 12), x_hi);
                const d2 = kernels.dot32i8(unpack32x3ToI8(w2 + off), x_lo) + kernels.dot32i8(unpack32x3ToI8(w2 + off + 12), x_hi);
                const d3 = kernels.dot32i8(unpack32x3ToI8(w3 + off), x_lo) + kernels.dot32i8(unpack32x3ToI8(w3 + off + 12), x_hi);

                acc0 += @as(f32, @floatFromInt(d0)) * (safetensors.bf16ToF32(s0[g]) * xs) + safetensors.bf16ToF32(b0[g]) * xsum;
                acc1 += @as(f32, @floatFromInt(d1)) * (safetensors.bf16ToF32(s1[g]) * xs) + safetensors.bf16ToF32(b1[g]) * xsum;
                acc2 += @as(f32, @floatFromInt(d2)) * (safetensors.bf16ToF32(s2[g]) * xs) + safetensors.bf16ToF32(b2[g]) * xsum;
                acc3 += @as(f32, @floatFromInt(d3)) * (safetensors.bf16ToF32(s3[g]) * xs) + safetensors.bf16ToF32(b3[g]) * xsum;
            }
        } else if (self.bits == 4) {
            const stride = self.cols / 8;
            const w0: [*]const u8 = @ptrCast(self.weight_u32 + row0 * stride);
            const w1: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 1) * stride);
            const w2: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 2) * stride);
            const w3: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 3) * stride);

            for (0..n_groups) |g| {
                const xg = &x_q[g];
                const x_even: @Vector(32, i8) = xg.qs_even;
                const x_odd: @Vector(32, i8) = xg.qs_odd;
                const xs = xg.scale;
                const xsum = xg.sum;
                const off = g * 32;
                const mask4: @Vector(32, u8) = @splat(0x0F);
                const shift4: @Vector(32, u8) = @splat(4);

                const r0: @Vector(32, u8) = (w0 + off)[0..32].*;
                const r1: @Vector(32, u8) = (w1 + off)[0..32].*;
                const r2: @Vector(32, u8) = (w2 + off)[0..32].*;
                const r3: @Vector(32, u8) = (w3 + off)[0..32].*;

                const d0 = kernels.dot32i8(@bitCast(r0 & mask4), x_even) + kernels.dot32i8(@bitCast(r0 >> shift4), x_odd);
                const d1 = kernels.dot32i8(@bitCast(r1 & mask4), x_even) + kernels.dot32i8(@bitCast(r1 >> shift4), x_odd);
                const d2 = kernels.dot32i8(@bitCast(r2 & mask4), x_even) + kernels.dot32i8(@bitCast(r2 >> shift4), x_odd);
                const d3 = kernels.dot32i8(@bitCast(r3 & mask4), x_even) + kernels.dot32i8(@bitCast(r3 >> shift4), x_odd);

                acc0 += @as(f32, @floatFromInt(d0)) * (safetensors.bf16ToF32(s0[g]) * xs) + safetensors.bf16ToF32(b0[g]) * xsum;
                acc1 += @as(f32, @floatFromInt(d1)) * (safetensors.bf16ToF32(s1[g]) * xs) + safetensors.bf16ToF32(b1[g]) * xsum;
                acc2 += @as(f32, @floatFromInt(d2)) * (safetensors.bf16ToF32(s2[g]) * xs) + safetensors.bf16ToF32(b2[g]) * xsum;
                acc3 += @as(f32, @floatFromInt(d3)) * (safetensors.bf16ToF32(s3[g]) * xs) + safetensors.bf16ToF32(b3[g]) * xsum;
            }
        } else if (self.bits == 6) {
            const stride = (self.cols * 6) / 32;
            const w0: [*]const u8 = @ptrCast(self.weight_u32 + row0 * stride);
            const w1: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 1) * stride);
            const w2: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 2) * stride);
            const w3: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 3) * stride);

            for (0..n_groups) |g| {
                const xg = &x_q[g];
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                const xs = xg.scale;
                const xsum = xg.sum;
                const off = g * 48;

                const d0 = kernels.dot32i8(unpack32x6ToI8(w0 + off), x_lo) + kernels.dot32i8(unpack32x6ToI8(w0 + off + 24), x_hi);
                const d1 = kernels.dot32i8(unpack32x6ToI8(w1 + off), x_lo) + kernels.dot32i8(unpack32x6ToI8(w1 + off + 24), x_hi);
                const d2 = kernels.dot32i8(unpack32x6ToI8(w2 + off), x_lo) + kernels.dot32i8(unpack32x6ToI8(w2 + off + 24), x_hi);
                const d3 = kernels.dot32i8(unpack32x6ToI8(w3 + off), x_lo) + kernels.dot32i8(unpack32x6ToI8(w3 + off + 24), x_hi);

                acc0 += @as(f32, @floatFromInt(d0)) * (safetensors.bf16ToF32(s0[g]) * xs) + safetensors.bf16ToF32(b0[g]) * xsum;
                acc1 += @as(f32, @floatFromInt(d1)) * (safetensors.bf16ToF32(s1[g]) * xs) + safetensors.bf16ToF32(b1[g]) * xsum;
                acc2 += @as(f32, @floatFromInt(d2)) * (safetensors.bf16ToF32(s2[g]) * xs) + safetensors.bf16ToF32(b2[g]) * xsum;
                acc3 += @as(f32, @floatFromInt(d3)) * (safetensors.bf16ToF32(s3[g]) * xs) + safetensors.bf16ToF32(b3[g]) * xsum;
            }
        } else {
            const stride = self.cols / 4;
            const w0: [*]const u8 = @ptrCast(self.weight_u32 + row0 * stride);
            const w1: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 1) * stride);
            const w2: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 2) * stride);
            const w3: [*]const u8 = @ptrCast(self.weight_u32 + (row0 + 3) * stride);

            for (0..n_groups) |g| {
                const xg = &x_q[g];
                const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                const xs = xg.scale;
                const xsum = xg.sum;
                const off = g * 64;

                const d0 = kernels.dot32i8(unpack32x8CenteredToI8(w0 + off), x_lo) + kernels.dot32i8(unpack32x8CenteredToI8(w0 + off + 32), x_hi);
                const d1 = kernels.dot32i8(unpack32x8CenteredToI8(w1 + off), x_lo) + kernels.dot32i8(unpack32x8CenteredToI8(w1 + off + 32), x_hi);
                const d2 = kernels.dot32i8(unpack32x8CenteredToI8(w2 + off), x_lo) + kernels.dot32i8(unpack32x8CenteredToI8(w2 + off + 32), x_hi);
                const d3 = kernels.dot32i8(unpack32x8CenteredToI8(w3 + off), x_lo) + kernels.dot32i8(unpack32x8CenteredToI8(w3 + off + 32), x_hi);

                const sw0 = safetensors.bf16ToF32(s0[g]);
                const sw1 = safetensors.bf16ToF32(s1[g]);
                const sw2 = safetensors.bf16ToF32(s2[g]);
                const sw3 = safetensors.bf16ToF32(s3[g]);

                acc0 += @as(f32, @floatFromInt(d0)) * (sw0 * xs) + (safetensors.bf16ToF32(b0[g]) + 128.0 * sw0) * xsum;
                acc1 += @as(f32, @floatFromInt(d1)) * (sw1 * xs) + (safetensors.bf16ToF32(b1[g]) + 128.0 * sw1) * xsum;
                acc2 += @as(f32, @floatFromInt(d2)) * (sw2 * xs) + (safetensors.bf16ToF32(b2[g]) + 128.0 * sw2) * xsum;
                acc3 += @as(f32, @floatFromInt(d3)) * (sw3 * xs) + (safetensors.bf16ToF32(b3[g]) + 128.0 * sw3) * xsum;
            }
        }

        out4[0] = acc0;
        out4[1] = acc1;
        out4[2] = acc2;
        out4[3] = acc3;
    }

    const MatVecCtx = struct {
        linear: *const MlxAffineLinear,
        x: []const f32,
        x_q: ?[]const QuantizedGroup64,
        out: []f32,
        next_row: std.atomic.Value(usize),
    };

    const TILE_ROWS: usize = 64;
    const MAX_STACK_GROUPS: usize = 256; // Covers cols <= 16384

    fn computeRowRange(
        linear: *const MlxAffineLinear,
        start: usize,
        end: usize,
        x: []const f32,
        x_q_opt: ?[]const QuantizedGroup64,
        out: []f32,
    ) void {
        var r = start;
        if (x_q_opt) |x_q| {
            while (r + 4 <= end) : (r += 4) {
                linear.dot4RowsQuantized(r, x_q, out[r..][0..4]);
            }
            while (r < end) : (r += 1) {
                out[r] = linear.dotRowQuantized(r, x_q);
            }
        } else {
            while (r + 4 <= end) : (r += 4) {
                linear.dot4Rows(r, x, out[r..][0..4]);
            }
            while (r < end) : (r += 1) {
                out[r] = linear.dotRow(r, x);
            }
        }
    }

    fn matVecWorker(ctx_ptr: *const anyopaque, _: usize, _: usize) void {
        const ctx: *MatVecCtx = @constCast(@ptrCast(@alignCast(ctx_ptr)));
        const rows = ctx.linear.rows;
        while (true) {
            const start = ctx.next_row.fetchAdd(TILE_ROWS, .monotonic);
            if (start >= rows) break;
            const end = @min(start + TILE_ROWS, rows);
            computeRowRange(ctx.linear, start, end, ctx.x, ctx.x_q, ctx.out);
        }
    }

    /// Parallel matrix-vector multiply with dynamic 16-row tile stealing.
    /// Uses integer `sdot.4s` SIMD when `group_size == 64` and `cols <= 16384`.
    pub fn matVecParallel(
        self: *const MlxAffineLinear,
        pool: *kernels.ThreadPool,
        x: []const f32,
        out: []f32,
    ) void {
        std.debug.assert(out.len >= self.rows);
        std.debug.assert(x.len >= self.cols);

        var x_q_stack: [MAX_STACK_GROUPS]QuantizedGroup64 = undefined;
        const n_groups = self.cols / 64;
        const x_q_slice: ?[]const QuantizedGroup64 = if (self.group_size == 64 and n_groups <= MAX_STACK_GROUPS) blk: {
            quantizeXGroup64(x[0..self.cols], x_q_stack[0..n_groups]);
            break :blk x_q_stack[0..n_groups];
        } else null;

        var ctx = MatVecCtx{
            .linear = self,
            .x = x,
            .x_q = x_q_slice,
            .out = out,
            .next_row = .init(0),
        };
        pool.dispatch(matVecWorker, &ctx);
    }

    const MatVec2Ctx = struct {
        w0: *const MlxAffineLinear,
        w1: *const MlxAffineLinear,
        x: []const f32,
        x_q: ?[]const QuantizedGroup64,
        out0: []f32,
        out1: []f32,
        next_row: std.atomic.Value(usize),
    };

    fn matVec2Worker(ctx_ptr: *const anyopaque, _: usize, _: usize) void {
        const ctx: *MatVec2Ctx = @constCast(@ptrCast(@alignCast(ctx_ptr)));
        const r0 = ctx.w0.rows;
        const total = r0 + ctx.w1.rows;
        while (true) {
            const start = ctx.next_row.fetchAdd(TILE_ROWS, .monotonic);
            if (start >= total) break;
            const end = @min(start + TILE_ROWS, total);
            if (start < r0) {
                computeRowRange(ctx.w0, start, @min(end, r0), ctx.x, ctx.x_q, ctx.out0);
            }
            if (end > r0) {
                const s1 = if (start > r0) start - r0 else 0;
                computeRowRange(ctx.w1, s1, end - r0, ctx.x, ctx.x_q, ctx.out1);
            }
        }
    }

    /// Fused 2-matrix parallel matvec sharing one `x` quantization and one ThreadPool dispatch.
    pub fn matVec2Parallel(
        pool: *kernels.ThreadPool,
        w0: *const MlxAffineLinear,
        w1: *const MlxAffineLinear,
        x: []const f32,
        out0: []f32,
        out1: []f32,
    ) void {
        std.debug.assert(w0.cols == w1.cols and w0.group_size == w1.group_size);
        std.debug.assert(x.len >= w0.cols);
        std.debug.assert(out0.len >= w0.rows and out1.len >= w1.rows);

        var x_q_stack: [MAX_STACK_GROUPS]QuantizedGroup64 = undefined;
        const n_groups = w0.cols / 64;
        const x_q_slice: ?[]const QuantizedGroup64 = if (w0.group_size == 64 and n_groups <= MAX_STACK_GROUPS) blk: {
            quantizeXGroup64(x[0..w0.cols], x_q_stack[0..n_groups]);
            break :blk x_q_stack[0..n_groups];
        } else null;

        var ctx = MatVec2Ctx{
            .w0 = w0,
            .w1 = w1,
            .x = x,
            .x_q = x_q_slice,
            .out0 = out0,
            .out1 = out1,
            .next_row = .init(0),
        };
        pool.dispatch(matVec2Worker, &ctx);
    }

    const MatVec3Ctx = struct {
        w0: *const MlxAffineLinear,
        w1: *const MlxAffineLinear,
        w2: *const MlxAffineLinear,
        x: []const f32,
        x_q: ?[]const QuantizedGroup64,
        out0: []f32,
        out1: []f32,
        out2: []f32,
        next_row: std.atomic.Value(usize),
    };

    fn matVec3Worker(ctx_ptr: *const anyopaque, _: usize, _: usize) void {
        const ctx: *MatVec3Ctx = @constCast(@ptrCast(@alignCast(ctx_ptr)));
        const r0 = ctx.w0.rows;
        const r01 = r0 + ctx.w1.rows;
        const total = r01 + ctx.w2.rows;
        while (true) {
            const start = ctx.next_row.fetchAdd(TILE_ROWS, .monotonic);
            if (start >= total) break;
            const end = @min(start + TILE_ROWS, total);
            if (start < r0) {
                computeRowRange(ctx.w0, start, @min(end, r0), ctx.x, ctx.x_q, ctx.out0);
            }
            if (start < r01 and end > r0) {
                const s1 = if (start > r0) start - r0 else 0;
                computeRowRange(ctx.w1, s1, @min(end, r01) - r0, ctx.x, ctx.x_q, ctx.out1);
            }
            if (end > r01) {
                const s2 = if (start > r01) start - r01 else 0;
                computeRowRange(ctx.w2, s2, end - r01, ctx.x, ctx.x_q, ctx.out2);
            }
        }
    }

    /// Fused 3-matrix parallel matvec sharing one `x` quantization and one ThreadPool dispatch.
    pub fn matVec3Parallel(
        pool: *kernels.ThreadPool,
        w0: *const MlxAffineLinear,
        w1: *const MlxAffineLinear,
        w2: *const MlxAffineLinear,
        x: []const f32,
        out0: []f32,
        out1: []f32,
        out2: []f32,
    ) void {
        std.debug.assert(w0.cols == w1.cols and w0.cols == w2.cols);
        std.debug.assert(w0.group_size == w1.group_size and w0.group_size == w2.group_size);
        std.debug.assert(x.len >= w0.cols);
        std.debug.assert(out0.len >= w0.rows and out1.len >= w1.rows and out2.len >= w2.rows);

        var x_q_stack: [MAX_STACK_GROUPS]QuantizedGroup64 = undefined;
        const n_groups = w0.cols / 64;
        const x_q_slice: ?[]const QuantizedGroup64 = if (w0.group_size == 64 and n_groups <= MAX_STACK_GROUPS) blk: {
            quantizeXGroup64(x[0..w0.cols], x_q_stack[0..n_groups]);
            break :blk x_q_stack[0..n_groups];
        } else null;

        var ctx = MatVec3Ctx{
            .w0 = w0,
            .w1 = w1,
            .w2 = w2,
            .x = x,
            .x_q = x_q_slice,
            .out0 = out0,
            .out1 = out1,
            .out2 = out2,
            .next_row = .init(0),
        };
        pool.dispatch(matVec3Worker, &ctx);
    }

    const MatMulBatchCtx = struct {
        linear: *const MlxAffineLinear,
        x_q: []const QuantizedGroup64, // [batch_size * n_groups]
        out_batch: []f32, // [batch_size * rows]
        batch_size: usize,
        n_groups: usize,
        next_row: std.atomic.Value(usize),
    };

    fn matMulBatchWorker(ctx_ptr: *const anyopaque, _: usize, _: usize) void {
        const ctx: *MatMulBatchCtx = @constCast(@ptrCast(@alignCast(ctx_ptr)));
        const linear = ctx.linear;
        const rows = linear.rows;
        const n_groups = ctx.n_groups;
        const B = ctx.batch_size;
        std.debug.assert(B <= PREFILL_CHUNK);

        while (true) {
            const start = ctx.next_row.fetchAdd(TILE_ROWS, .monotonic);
            if (start >= rows) break;
            const end = @min(start + TILE_ROWS, rows);

            if (linear.bits == 1) {
                const stride = linear.cols / 32;
                for (start..end) |r| {
                    const s_row = linear.scales_bf16 + r * n_groups;
                    const b_row = linear.biases_bf16 + r * n_groups;
                    const w_bytes: [*]const u8 = @ptrCast(linear.weight_u32 + r * stride);

                    var acc: [PREFILL_CHUNK]f32 = @splat(0.0);
                    for (0..n_groups) |g| {
                        const sw = safetensors.bf16ToF32(s_row[g]);
                        const bw = safetensors.bf16ToF32(b_row[g]);
                        const wb = w_bytes + g * 8;
                        const w_lo = unpack32x1ToI8(wb);
                        const w_hi = unpack32x1ToI8(wb + 4);

                        for (0..B) |b| {
                            const xg = &ctx.x_q[b * n_groups + g];
                            const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                            const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                            const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                            acc[b] += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
                        }
                    }
                    for (0..B) |b| {
                        ctx.out_batch[b * rows + r] = acc[b];
                    }
                }
            } else if (linear.bits == 2) {
                const stride = linear.cols / 16;
                for (start..end) |r| {
                    const s_row = linear.scales_bf16 + r * n_groups;
                    const b_row = linear.biases_bf16 + r * n_groups;
                    const w_bytes: [*]const u8 = @ptrCast(linear.weight_u32 + r * stride);

                    var acc: [PREFILL_CHUNK]f32 = @splat(0.0);
                    for (0..n_groups) |g| {
                        const sw = safetensors.bf16ToF32(s_row[g]);
                        const bw = safetensors.bf16ToF32(b_row[g]);
                        const wb = w_bytes + g * 16;
                        const w_lo = unpack32x2ToI8(wb);
                        const w_hi = unpack32x2ToI8(wb + 8);

                        for (0..B) |b| {
                            const xg = &ctx.x_q[b * n_groups + g];
                            const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                            const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                            const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                            acc[b] += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
                        }
                    }
                    for (0..B) |b| {
                        ctx.out_batch[b * rows + r] = acc[b];
                    }
                }
            } else if (linear.bits == 3) {
                const stride = (linear.cols * 3) / 32;
                for (start..end) |r| {
                    const s_row = linear.scales_bf16 + r * n_groups;
                    const b_row = linear.biases_bf16 + r * n_groups;
                    const w_bytes: [*]const u8 = @ptrCast(linear.weight_u32 + r * stride);

                    var acc: [PREFILL_CHUNK]f32 = @splat(0.0);
                    for (0..n_groups) |g| {
                        const sw = safetensors.bf16ToF32(s_row[g]);
                        const bw = safetensors.bf16ToF32(b_row[g]);
                        const wb = w_bytes + g * 24;
                        const w_lo = unpack32x3ToI8(wb);
                        const w_hi = unpack32x3ToI8(wb + 12);

                        for (0..B) |b| {
                            const xg = &ctx.x_q[b * n_groups + g];
                            const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                            const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                            const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                            acc[b] += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
                        }
                    }
                    for (0..B) |b| {
                        ctx.out_batch[b * rows + r] = acc[b];
                    }
                }
            } else if (linear.bits == 4) {
                const stride = linear.cols / 8;
                for (start..end) |r| {
                    const s_row = linear.scales_bf16 + r * n_groups;
                    const b_row = linear.biases_bf16 + r * n_groups;
                    const w_bytes: [*]const u8 = @ptrCast(linear.weight_u32 + r * stride);

                    var acc: [PREFILL_CHUNK]f32 = @splat(0.0);
                    for (0..n_groups) |g| {
                        const sw = safetensors.bf16ToF32(s_row[g]);
                        const bw = safetensors.bf16ToF32(b_row[g]);
                        const wb = w_bytes + g * 32;
                        const raw32: @Vector(32, u8) = wb[0..32].*;
                        const w_even: @Vector(32, i8) = @bitCast(raw32 & @as(@Vector(32, u8), @splat(0x0F)));
                        const w_odd: @Vector(32, i8) = @bitCast(raw32 >> @as(@Vector(32, u8), @splat(4)));

                        for (0..B) |b| {
                            const xg = &ctx.x_q[b * n_groups + g];
                            const x_even: @Vector(32, i8) = xg.qs_even;
                            const x_odd: @Vector(32, i8) = xg.qs_odd;
                            const dot_i32 = kernels.dot32i8(w_even, x_even) + kernels.dot32i8(w_odd, x_odd);
                            acc[b] += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
                        }
                    }
                    for (0..B) |b| {
                        ctx.out_batch[b * rows + r] = acc[b];
                    }
                }
            } else if (linear.bits == 6) {
                const stride = (linear.cols * 6) / 32;
                for (start..end) |r| {
                    const s_row = linear.scales_bf16 + r * n_groups;
                    const b_row = linear.biases_bf16 + r * n_groups;
                    const w_bytes: [*]const u8 = @ptrCast(linear.weight_u32 + r * stride);

                    var acc: [PREFILL_CHUNK]f32 = @splat(0.0);
                    for (0..n_groups) |g| {
                        const sw = safetensors.bf16ToF32(s_row[g]);
                        const bw = safetensors.bf16ToF32(b_row[g]);
                        const wb = w_bytes + g * 48;
                        const w_lo = unpack32x6ToI8(wb);
                        const w_hi = unpack32x6ToI8(wb + 24);

                        for (0..B) |b| {
                            const xg = &ctx.x_q[b * n_groups + g];
                            const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                            const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                            const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                            acc[b] += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + bw * xg.sum;
                        }
                    }
                    for (0..B) |b| {
                        ctx.out_batch[b * rows + r] = acc[b];
                    }
                }
            } else {
                const stride = linear.cols / 4;
                for (start..end) |r| {
                    const s_row = linear.scales_bf16 + r * n_groups;
                    const b_row = linear.biases_bf16 + r * n_groups;
                    const w_bytes: [*]const u8 = @ptrCast(linear.weight_u32 + r * stride);

                    var acc: [PREFILL_CHUNK]f32 = @splat(0.0);
                    for (0..n_groups) |g| {
                        const sw = safetensors.bf16ToF32(s_row[g]);
                        const bw = safetensors.bf16ToF32(b_row[g]);
                        const eff_bias = bw + 128.0 * sw;
                        const wb = w_bytes + g * 64;
                        const w_lo = unpack32x8CenteredToI8(wb);
                        const w_hi = unpack32x8CenteredToI8(wb + 32);

                        for (0..B) |b| {
                            const xg = &ctx.x_q[b * n_groups + g];
                            const x_lo: @Vector(32, i8) = xg.qs[0..32].*;
                            const x_hi: @Vector(32, i8) = xg.qs[32..64].*;
                            const dot_i32 = kernels.dot32i8(w_lo, x_lo) + kernels.dot32i8(w_hi, x_hi);
                            acc[b] += @as(f32, @floatFromInt(dot_i32)) * (sw * xg.scale) + eff_bias * xg.sum;
                        }
                    }
                    for (0..B) |b| {
                        ctx.out_batch[b * rows + r] = acc[b];
                    }
                }
            }
        }
    }

    /// Batched matrix-matrix multiply `[B, cols] x [rows, cols]^T -> [B, rows]` (`B <= PREFILL_CHUNK`).
    /// Reads and unpacks each weight row ONCE across all `B` tokens.
    pub fn matMulBatch(
        self: *const MlxAffineLinear,
        pool: *kernels.ThreadPool,
        x_batch: []const f32,
        out_batch: []f32,
        batch_size: usize,
        x_quant_buf: []QuantizedGroup64,
    ) void {
        if (batch_size == 0) return;
        if (batch_size == 1 or self.group_size != 64) {
            for (0..batch_size) |b| {
                self.matVecParallel(
                    pool,
                    x_batch[b * self.cols ..][0..self.cols],
                    out_batch[b * self.rows ..][0..self.rows],
                );
            }
            return;
        }
        std.debug.assert(batch_size <= PREFILL_CHUNK);
        const n_groups = self.cols / 64;
        std.debug.assert(x_quant_buf.len >= batch_size * n_groups);

        for (0..batch_size) |b| {
            quantizeXGroup64(
                x_batch[b * self.cols ..][0..self.cols],
                x_quant_buf[b * n_groups ..][0..n_groups],
            );
        }

        var ctx = MatMulBatchCtx{
            .linear = self,
            .x_q = x_quant_buf[0 .. batch_size * n_groups],
            .out_batch = out_batch,
            .batch_size = batch_size,
            .n_groups = n_groups,
            .next_row = .init(0),
        };
        pool.dispatch(matMulBatchWorker, &ctx);
    }

    /// Dequantizes a single embedding row into `out[0..self.cols]`.
    pub fn lookupRow(self: *const MlxAffineLinear, token_id: usize, out: []f32) void {
        std.debug.assert(token_id < self.rows);
        std.debug.assert(out.len >= self.cols);

        const n_groups = self.cols / self.group_size;
        if (self.bits == 1) {
            const V8 = @Vector(8, f32);
            const packed_stride = self.cols / 32;
            const w_row = self.weight_u32 + token_id * packed_stride;
            const s_row = self.scales_bf16 + token_id * n_groups;
            const b_row = self.biases_bf16 + token_id * n_groups;

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;
                var i = g_start;
                while (i + 32 <= g_end) : (i += 32) {
                    const word = w_row[i / 32];
                    out[i..][0..8].* = @mulAdd(V8, unpack8x1(word), scale_v, bias_v);
                    out[i + 8 ..][0..8].* = @mulAdd(V8, unpack8x1(word >> 8), scale_v, bias_v);
                    out[i + 16 ..][0..8].* = @mulAdd(V8, unpack8x1(word >> 16), scale_v, bias_v);
                    out[i + 24 ..][0..8].* = @mulAdd(V8, unpack8x1(word >> 24), scale_v, bias_v);
                }
            }
        } else if (self.bits == 2) {
            const V8 = @Vector(8, f32);
            const packed_stride = self.cols / 16;
            const w_row = self.weight_u32 + token_id * packed_stride;
            const s_row = self.scales_bf16 + token_id * n_groups;
            const b_row = self.biases_bf16 + token_id * n_groups;

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;
                var i = g_start;
                while (i + 16 <= g_end) : (i += 16) {
                    const word = w_row[i / 16];
                    out[i..][0..8].* = @mulAdd(V8, unpack8x2(word), scale_v, bias_v);
                    out[i + 8 ..][0..8].* = @mulAdd(V8, unpack8x2(word >> 16), scale_v, bias_v);
                }
            }
        } else if (self.bits == 3) {
            const V8 = @Vector(8, f32);
            const packed_stride = (self.cols * 3) / 32;
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + token_id * packed_stride);
            const s_row = self.scales_bf16 + token_id * n_groups;
            const b_row = self.biases_bf16 + token_id * n_groups;

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;
                var i = g_start;
                while (i + 8 <= g_end) : (i += 8) {
                    out[i..][0..8].* = @mulAdd(V8, unpack8x3(w_bytes + (i * 3) / 8), scale_v, bias_v);
                }
            }
        } else if (self.bits == 4) {
            const V8 = @Vector(8, f32);
            const packed_stride = self.cols / 8;
            const w_row = self.weight_u32 + token_id * packed_stride;
            const s_row = self.scales_bf16 + token_id * n_groups;
            const b_row = self.biases_bf16 + token_id * n_groups;

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;
                var i = g_start;
                while (i + 8 <= g_end) : (i += 8) {
                    out[i..][0..8].* = @mulAdd(V8, unpack8x4(w_row[i / 8]), scale_v, bias_v);
                }
            }
        } else if (self.bits == 6) {
            const V8 = @Vector(8, f32);
            const packed_stride = (self.cols * 6) / 32;
            const w_bytes: [*]const u8 = @ptrCast(self.weight_u32 + token_id * packed_stride);
            const s_row = self.scales_bf16 + token_id * n_groups;
            const b_row = self.biases_bf16 + token_id * n_groups;

            for (0..n_groups) |g| {
                const scale_v: V8 = @splat(safetensors.bf16ToF32(s_row[g]));
                const bias_v: V8 = @splat(safetensors.bf16ToF32(b_row[g]));
                const g_start = g * self.group_size;
                const g_end = g_start + self.group_size;
                var i = g_start;
                while (i + 8 <= g_end) : (i += 8) {
                    out[i..][0..8].* = @mulAdd(V8, unpack8x6(w_bytes + (i * 3) / 4), scale_v, bias_v);
                }
            }
        } else {
            const packed_stride = self.cols / 4;
            safetensors.dequantMlxAffine8BitRow(
                out[0..self.cols],
                self.weight_u32 + token_id * packed_stride,
                self.scales_bf16 + token_id * n_groups,
                self.biases_bf16 + token_id * n_groups,
                self.cols,
                self.group_size,
            );
        }
    }
};

pub const TransformerLayer = struct {
    input_layernorm: []f32, // [2560]
    q_proj: MlxAffineLinear, // [4096, 2560]
    k_proj: MlxAffineLinear, // [1024, 2560]
    v_proj: MlxAffineLinear, // [1024, 2560]
    o_proj: MlxAffineLinear, // [2560, 4096]
    q_norm: []f32, // [128]
    k_norm: []f32, // [128]
    post_attention_layernorm: []f32, // [2560]
    gate_proj: MlxAffineLinear, // [d_ff_l, 2560]
    up_proj: MlxAffineLinear, // [d_ff_l, 2560]
    down_proj: MlxAffineLinear, // [2560, d_ff_l]
    intermediate_size: usize,

    fn loadTensorF32(
        sf: *const safetensors.SafetensorsFile,
        allocator: std.mem.Allocator,
        name: []const u8,
        expected_elems: usize,
    ) ![]f32 {
        const info = try sf.requireTensor(name);
        const ne = try info.numElements();
        if (ne != expected_elems) return error.UnexpectedTensorShape;
        return try info.copyToF32(allocator);
    }

    fn init(
        allocator: std.mem.Allocator,
        sf: *const safetensors.SafetensorsFile,
        layer_idx: usize,
        cfg: HiggsV3Config,
    ) !TransformerLayer {
        var name_buf: [256]u8 = undefined;

        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        const in_ln_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.input_layernorm.weight", .{layer_idx});
        const input_layernorm = try loadTensorF32(sf, allocator, in_ln_name, cfg.hidden_size);
        errdefer allocator.free(input_layernorm);

        const q_norm_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.q_norm.weight", .{layer_idx});
        const q_norm = try loadTensorF32(sf, allocator, q_norm_name, cfg.head_dim);
        errdefer allocator.free(q_norm);

        const k_norm_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.k_norm.weight", .{layer_idx});
        const k_norm = try loadTensorF32(sf, allocator, k_norm_name, cfg.head_dim);
        errdefer allocator.free(k_norm);

        const post_ln_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.post_attention_layernorm.weight", .{layer_idx});
        const post_attention_layernorm = try loadTensorF32(sf, allocator, post_ln_name, cfg.hidden_size);
        errdefer allocator.free(post_attention_layernorm);

        const q_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.q_proj", .{layer_idx});
        const q_proj = try MlxAffineLinear.initFromSafetensors(sf, q_proj_name, q_dim, cfg.hidden_size, cfg.group_size);

        const k_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.k_proj", .{layer_idx});
        const k_proj = try MlxAffineLinear.initFromSafetensors(sf, k_proj_name, kv_dim, cfg.hidden_size, cfg.group_size);

        const v_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.v_proj", .{layer_idx});
        const v_proj = try MlxAffineLinear.initFromSafetensors(sf, v_proj_name, kv_dim, cfg.hidden_size, cfg.group_size);

        const o_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.o_proj", .{layer_idx});
        const o_proj = try MlxAffineLinear.initFromSafetensors(sf, o_proj_name, cfg.hidden_size, q_dim, cfg.group_size);

        const gate_w_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.gate_proj.weight", .{layer_idx});
        const gate_w_info = try sf.requireTensor(gate_w_name);
        if (gate_w_info.n_dims != 2) return error.UnexpectedTensorShape;
        const d_ff_l = gate_w_info.dims[0];
        if (d_ff_l == 0 or d_ff_l > cfg.intermediate_size or (d_ff_l % cfg.group_size) != 0) {
            return error.UnexpectedTensorShape;
        }

        const gate_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.gate_proj", .{layer_idx});
        const gate_proj = try MlxAffineLinear.initFromSafetensors(sf, gate_proj_name, d_ff_l, cfg.hidden_size, cfg.group_size);

        const up_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.up_proj", .{layer_idx});
        const up_proj = try MlxAffineLinear.initFromSafetensors(sf, up_proj_name, d_ff_l, cfg.hidden_size, cfg.group_size);

        const down_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.down_proj", .{layer_idx});
        const down_proj = try MlxAffineLinear.initFromSafetensors(sf, down_proj_name, cfg.hidden_size, d_ff_l, cfg.group_size);

        return .{
            .input_layernorm = input_layernorm,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .o_proj = o_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .post_attention_layernorm = post_attention_layernorm,
            .gate_proj = gate_proj,
            .up_proj = up_proj,
            .down_proj = down_proj,
            .intermediate_size = d_ff_l,
        };
    }

    fn deinit(self: *TransformerLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.input_layernorm);
        allocator.free(self.q_norm);
        allocator.free(self.k_norm);
        allocator.free(self.post_attention_layernorm);
    }
};

/// KV cache laid out as `[n_layers][n_kv_heads][max_seq][head_dim]` in `f16` for -50% RAM/bandwidth.
pub const KvCache = struct {
    k: []f16,
    v: []f16,
    n_layers: usize,
    n_kv_heads: usize,
    max_seq: usize,
    head_dim: usize,
    owned: bool = true,

    pub fn init(allocator: std.mem.Allocator, cfg: HiggsV3Config, max_seq: usize) !KvCache {
        const total = cfg.n_layers * cfg.n_kv_heads * max_seq * cfg.head_dim;
        const k = try allocator.alloc(f16, total);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f16, total);
        errdefer allocator.free(v);
        return .{
            .k = k,
            .v = v,
            .n_layers = cfg.n_layers,
            .n_kv_heads = cfg.n_kv_heads,
            .max_seq = max_seq,
            .head_dim = cfg.head_dim,
            .owned = true,
        };
    }

    fn initFromSlices(k: []f16, v: []f16, cfg: HiggsV3Config, max_seq: usize) KvCache {
        return .{
            .k = k,
            .v = v,
            .n_layers = cfg.n_layers,
            .n_kv_heads = cfg.n_kv_heads,
            .max_seq = max_seq,
            .head_dim = cfg.head_dim,
            .owned = false,
        };
    }

    pub fn deinit(self: *KvCache, allocator: std.mem.Allocator) void {
        if (self.owned) {
            allocator.free(self.k);
            allocator.free(self.v);
        }
        self.* = undefined;
    }

    inline fn headBase(self: *const KvCache, layer: usize, kv_head: usize) usize {
        return ((layer * self.n_kv_heads + kv_head) * self.max_seq) * self.head_dim;
    }

    pub inline fn kAt(self: *KvCache, layer: usize, kv_head: usize, pos: usize) []f16 {
        const off = self.headBase(layer, kv_head) + pos * self.head_dim;
        return self.k[off .. off + self.head_dim];
    }

    pub inline fn vAt(self: *KvCache, layer: usize, kv_head: usize, pos: usize) []f16 {
        const off = self.headBase(layer, kv_head) + pos * self.head_dim;
        return self.v[off .. off + self.head_dim];
    }
};

/// On-disk binary cache (`*.vcache`) for the prefilled reference-voice KV prefix.
/// Format (little-endian):
///   - `magic: [8]u8 = "ZINFVC01"`
///   - `version: u32 = 1`
///   - `bits: u32`
///   - `n_layers: u32`, `n_kv_heads: u32`, `head_dim: u32`, `prefix_len: u32`
///   - `k_data`: `n_layers * n_kv_heads * prefix_len * head_dim` `f16` values
///   - `v_data`: `n_layers * n_kv_heads * prefix_len * head_dim` `f16` values
pub const VoicePrefixCache = struct {
    pub const MAGIC: [8]u8 = "ZINFVC01".*;
    pub const VERSION: u32 = 2;
    pub const HEADER_SIZE: usize = 40;

    pub const Header = struct {
        bits: u32,
        n_layers: u32,
        n_kv_heads: u32,
        head_dim: u32,
        prefix_len: u32,
        geom_hash: u64,
    };

    /// Compute deterministic FNV-1a 64-bit signature of model config + ordered per-layer FFN geometry.
    pub fn computeGeomHash(cfg: HiggsV3Config, layer_inter_sizes: []const usize) u64 {
        var h: u64 = 14695981039346656037;
        const fields = [_]u64{
            cfg.n_layers,
            cfg.hidden_size,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.group_size,
            layer_inter_sizes.len,
        };
        for (fields) |v| {
            const bytes: [8]u8 = @bitCast(v);
            for (bytes) |b| {
                h ^= b;
                h *%= 1099511628211;
            }
        }
        for (layer_inter_sizes) |d_ff| {
            const v: u64 = @intCast(d_ff);
            const bytes: [8]u8 = @bitCast(v);
            for (bytes) |b| {
                h ^= b;
                h *%= 1099511628211;
            }
        }
        return h;
    }

    pub fn readHeader(
        io: std.Io,
        path: []const u8,
        expected_bits: u32,
        cfg: HiggsV3Config,
        expected_geom_hash: u64,
    ) !Header {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const stat = try file.stat(io);
        const file_size: usize = std.math.cast(usize, stat.size) orelse return error.InvalidVoiceCache;
        if (file_size < HEADER_SIZE) return error.InvalidVoiceCache;

        var hdr_buf: [HEADER_SIZE]u8 = undefined;
        const n_read = try file.readPositionalAll(io, &hdr_buf, 0);
        if (n_read != HEADER_SIZE) return error.InvalidVoiceCache;

        if (!std.mem.eql(u8, hdr_buf[0..8], &MAGIC)) return error.InvalidVoiceCache;
        const version = std.mem.readInt(u32, hdr_buf[8..12], .little);
        if (version != VERSION) return error.InvalidVoiceCache;

        const bits = std.mem.readInt(u32, hdr_buf[12..16], .little);
        const n_layers = std.mem.readInt(u32, hdr_buf[16..20], .little);
        const n_kv_heads = std.mem.readInt(u32, hdr_buf[20..24], .little);
        const head_dim = std.mem.readInt(u32, hdr_buf[24..28], .little);
        const prefix_len = std.mem.readInt(u32, hdr_buf[28..32], .little);
        const geom_hash = std.mem.readInt(u64, hdr_buf[32..40], .little);

        if (bits != expected_bits or
            n_layers != cfg.n_layers or
            n_kv_heads != cfg.n_kv_heads or
            head_dim != cfg.head_dim or
            prefix_len == 0 or
            geom_hash != expected_geom_hash)
        {
            return error.InvalidVoiceCache;
        }

        const kv_elems: usize = @as(usize, n_layers) * @as(usize, n_kv_heads) * @as(usize, prefix_len) * @as(usize, head_dim);
        const expected_size: usize = HEADER_SIZE + 2 * kv_elems * @sizeOf(f16);
        if (file_size != expected_size) return error.InvalidVoiceCache;

        return .{
            .bits = bits,
            .n_layers = n_layers,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .prefix_len = prefix_len,
            .geom_hash = geom_hash,
        };
    }

    pub fn loadIntoKv(
        io: std.Io,
        path: []const u8,
        kv: *KvCache,
        prefix_len: usize,
    ) !void {
        std.debug.assert(prefix_len <= kv.max_seq);
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const slice_elems = prefix_len * kv.head_dim;
        const slice_bytes = slice_elems * @sizeOf(f16);
        var offset: u64 = HEADER_SIZE;

        for (0..kv.n_layers) |l| {
            for (0..kv.n_kv_heads) |kvh| {
                const base = kv.headBase(l, kvh);
                const dst = std.mem.sliceAsBytes(kv.k[base .. base + slice_elems]);
                const n = try file.readPositionalAll(io, dst, offset);
                if (n != slice_bytes) return error.InvalidVoiceCache;
                offset += slice_bytes;
            }
        }
        for (0..kv.n_layers) |l| {
            for (0..kv.n_kv_heads) |kvh| {
                const base = kv.headBase(l, kvh);
                const dst = std.mem.sliceAsBytes(kv.v[base .. base + slice_elems]);
                const n = try file.readPositionalAll(io, dst, offset);
                if (n != slice_bytes) return error.InvalidVoiceCache;
                offset += slice_bytes;
            }
        }
    }

    pub fn saveFromKv(
        io: std.Io,
        path: []const u8,
        bits: u32,
        geom_hash: u64,
        kv: *const KvCache,
        prefix_len: usize,
    ) !void {
        std.debug.assert(prefix_len <= kv.max_seq);
        const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
        defer file.close(io);

        var hdr_buf: [HEADER_SIZE]u8 = undefined;
        @memcpy(hdr_buf[0..8], &MAGIC);
        std.mem.writeInt(u32, hdr_buf[8..12], VERSION, .little);
        std.mem.writeInt(u32, hdr_buf[12..16], bits, .little);
        std.mem.writeInt(u32, hdr_buf[16..20], @intCast(kv.n_layers), .little);
        std.mem.writeInt(u32, hdr_buf[20..24], @intCast(kv.n_kv_heads), .little);
        std.mem.writeInt(u32, hdr_buf[24..28], @intCast(kv.head_dim), .little);
        std.mem.writeInt(u32, hdr_buf[28..32], @intCast(prefix_len), .little);
        std.mem.writeInt(u64, hdr_buf[32..40], geom_hash, .little);

        var offset: u64 = 0;
        try file.writePositionalAll(io, &hdr_buf, offset);
        offset += HEADER_SIZE;

        const slice_elems = prefix_len * kv.head_dim;
        const slice_bytes = slice_elems * @sizeOf(f16);
        for (0..kv.n_layers) |l| {
            for (0..kv.n_kv_heads) |kvh| {
                const base = kv.headBase(l, kvh);
                const src = std.mem.sliceAsBytes(kv.k[base .. base + slice_elems]);
                try file.writePositionalAll(io, src, offset);
                offset += slice_bytes;
            }
        }
        for (0..kv.n_layers) |l| {
            for (0..kv.n_kv_heads) |kvh| {
                const base = kv.headBase(l, kvh);
                const src = std.mem.sliceAsBytes(kv.v[base .. base + slice_elems]);
                try file.writePositionalAll(io, src, offset);
                offset += slice_bytes;
            }
        }
    }
};

pub const ScratchBuffers = struct {
    hidden: []f32,
    norm_buf: []f32,
    q_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    attn_out: []f32,
    proj_out: []f32,
    gate_buf: []f32,
    up_buf: []f32,
    scores: []f32,
    logits: []f32,

    pub fn init(allocator: std.mem.Allocator, cfg: HiggsV3Config, max_seq: usize) !ScratchBuffers {
        return initWithMaxIntermediate(allocator, cfg, cfg.intermediate_size, max_seq);
    }

    pub fn initWithMaxIntermediate(
        allocator: std.mem.Allocator,
        cfg: HiggsV3Config,
        max_intermediate_size: usize,
        max_seq: usize,
    ) !ScratchBuffers {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        const hidden = try allocator.alloc(f32, cfg.hidden_size);
        errdefer allocator.free(hidden);
        const norm_buf = try allocator.alloc(f32, cfg.hidden_size);
        errdefer allocator.free(norm_buf);
        const q_buf = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(attn_out);
        const proj_out = try allocator.alloc(f32, cfg.hidden_size);
        errdefer allocator.free(proj_out);
        const gate_buf = try allocator.alloc(f32, max_intermediate_size);
        errdefer allocator.free(gate_buf);
        const up_buf = try allocator.alloc(f32, max_intermediate_size);
        errdefer allocator.free(up_buf);
        const scores = try allocator.alloc(f32, max_seq);
        errdefer allocator.free(scores);
        const logits = try allocator.alloc(f32, cfg.num_codebooks * cfg.audio_vocab_size);
        errdefer allocator.free(logits);

        return .{
            .hidden = hidden,
            .norm_buf = norm_buf,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .proj_out = proj_out,
            .gate_buf = gate_buf,
            .up_buf = up_buf,
            .scores = scores,
            .logits = logits,
        };
    }

    pub fn deinit(self: *ScratchBuffers, allocator: std.mem.Allocator) void {
        allocator.free(self.hidden);
        allocator.free(self.norm_buf);
        allocator.free(self.q_buf);
        allocator.free(self.k_buf);
        allocator.free(self.v_buf);
        allocator.free(self.attn_out);
        allocator.free(self.proj_out);
        allocator.free(self.gate_buf);
        allocator.free(self.up_buf);
        allocator.free(self.scores);
        allocator.free(self.logits);
        self.* = undefined;
    }
};

const PrefillBatchScratch = struct {
    hidden_batch: []f32, // [PREFILL_CHUNK * hidden_size]
    norm_batch: []f32, // [PREFILL_CHUNK * hidden_size]
    q_batch: []f32, // [PREFILL_CHUNK * q_dim]
    k_batch: []f32, // [PREFILL_CHUNK * kv_dim]
    v_batch: []f32, // [PREFILL_CHUNK * kv_dim]
    attn_batch: []f32, // [PREFILL_CHUNK * q_dim]
    proj_batch: []f32, // [PREFILL_CHUNK * hidden_size]
    gate_batch: []f32, // [PREFILL_CHUNK * intermediate_size]
    up_batch: []f32, // [PREFILL_CHUNK * intermediate_size]
    x_quant: []QuantizedGroup64, // [PREFILL_CHUNK * max_groups]

    fn init(allocator: std.mem.Allocator, cfg: HiggsV3Config, max_intermediate_size: usize) !PrefillBatchScratch {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const max_cols = @max(@max(cfg.hidden_size, q_dim), max_intermediate_size);
        const max_groups = max_cols / 64;

        const hidden_batch = try allocator.alloc(f32, PREFILL_CHUNK * cfg.hidden_size);
        errdefer allocator.free(hidden_batch);
        const norm_batch = try allocator.alloc(f32, PREFILL_CHUNK * cfg.hidden_size);
        errdefer allocator.free(norm_batch);
        const q_batch = try allocator.alloc(f32, PREFILL_CHUNK * q_dim);
        errdefer allocator.free(q_batch);
        const k_batch = try allocator.alloc(f32, PREFILL_CHUNK * kv_dim);
        errdefer allocator.free(k_batch);
        const v_batch = try allocator.alloc(f32, PREFILL_CHUNK * kv_dim);
        errdefer allocator.free(v_batch);
        const attn_batch = try allocator.alloc(f32, PREFILL_CHUNK * q_dim);
        errdefer allocator.free(attn_batch);
        const proj_batch = try allocator.alloc(f32, PREFILL_CHUNK * cfg.hidden_size);
        errdefer allocator.free(proj_batch);
        const gate_batch = try allocator.alloc(f32, PREFILL_CHUNK * max_intermediate_size);
        errdefer allocator.free(gate_batch);
        const up_batch = try allocator.alloc(f32, PREFILL_CHUNK * max_intermediate_size);
        errdefer allocator.free(up_batch);
        const x_quant = try allocator.alloc(QuantizedGroup64, PREFILL_CHUNK * max_groups);
        errdefer allocator.free(x_quant);

        return .{
            .hidden_batch = hidden_batch,
            .norm_batch = norm_batch,
            .q_batch = q_batch,
            .k_batch = k_batch,
            .v_batch = v_batch,
            .attn_batch = attn_batch,
            .proj_batch = proj_batch,
            .gate_batch = gate_batch,
            .up_batch = up_batch,
            .x_quant = x_quant,
        };
    }

    fn deinit(self: *PrefillBatchScratch, allocator: std.mem.Allocator) void {
        allocator.free(self.hidden_batch);
        allocator.free(self.norm_batch);
        allocator.free(self.q_batch);
        allocator.free(self.k_batch);
        allocator.free(self.v_batch);
        allocator.free(self.attn_batch);
        allocator.free(self.proj_batch);
        allocator.free(self.gate_batch);
        allocator.free(self.up_batch);
        allocator.free(self.x_quant);
        self.* = undefined;
    }
};

const MetalRuntime = struct {
    ctx: *metal.MetalContext,
    owns_ctx: bool = false,
    ctx_allocator: ?std.mem.Allocator = null,
    weights_buf: *anyopaque,
    base_addr: usize,
    mm_embed_off: usize,
    max_seq: usize,

    hidden_buf: *anyopaque,
    norm_buf: *anyopaque,
    q_buf: *anyopaque,
    k_buf: *anyopaque,
    v_buf: *anyopaque,
    attn_buf: *anyopaque,
    proj_buf: *anyopaque,
    gate_buf: *anyopaque,
    up_buf: *anyopaque,
    logits_buf: *anyopaque,
    kv_k_buf: *anyopaque,
    kv_v_buf: *anyopaque,
    cos_buf: *anyopaque,
    sin_buf: *anyopaque,
    norms_buf: *anyopaque,
    mlp_cache_buf: ?*anyopaque = null,

    hidden_slice: []f32,
    logits_slice: []f32,
    kv_k_slice: []f16,
    kv_v_slice: []f16,

    layer_norm_stride_bytes: usize,
    q_norm_rel_bytes: usize,
    k_norm_rel_bytes: usize,
    post_ln_rel_bytes: usize,
    final_norm_off_bytes: usize,

    fn sliceF32(ctx: *const metal.MetalContext, buf: *anyopaque, len: usize) ![]f32 {
        const ptr = ctx.bufferContents(buf) orelse return error.BufferCreationFailed;
        const fptr: [*]f32 = @ptrCast(@alignCast(ptr));
        return fptr[0..len];
    }

    fn sliceF16(ctx: *const metal.MetalContext, buf: *anyopaque, len: usize) ![]f16 {
        const ptr = ctx.bufferContents(buf) orelse return error.BufferCreationFailed;
        const hptr: [*]f16 = @ptrCast(@alignCast(ptr));
        return hptr[0..len];
    }

    fn init(
        allocator: std.mem.Allocator,
        model: *const HiggsTtsV3,
        rope: *const conformer.RopeTable,
        max_seq: usize,
    ) !MetalRuntime {
        const ctx = try allocator.create(metal.MetalContext);
        errdefer allocator.destroy(ctx);
        ctx.* = try metal.MetalContext.init(allocator);
        errdefer ctx.deinit();

        var rt = try initWithCtx(ctx, model, rope, max_seq, false);
        rt.owns_ctx = true;
        rt.ctx_allocator = allocator;
        return rt;
    }

    fn initWithCtx(
        ctx: *metal.MetalContext,
        model: *const HiggsTtsV3,
        rope: *const conformer.RopeTable,
        max_seq: usize,
        enable_mlp_reuse: bool,
    ) !MetalRuntime {
        const cfg = model.config;

        const mapped = model.sf.mapped orelse return error.BufferCreationFailed;
        const page_size = std.heap.pageSize();
        const aligned_len = std.mem.alignForward(usize, mapped.len, page_size);
        const weights_buf = ctx.createSharedBufferNoCopy(@constCast(@ptrCast(mapped.ptr)), aligned_len) catch
            try ctx.createSharedBufferNoCopy(@constCast(@ptrCast(mapped.ptr)), mapped.len);
        errdefer ctx.releaseBuffer(weights_buf);

        const base_addr = @intFromPtr(mapped.ptr);
        const mm_embed_off = @intFromPtr(model.multimodal_embed_bf16) - base_addr;

        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const logits_len = cfg.num_codebooks * cfg.audio_vocab_size;
        const kv_total = cfg.n_layers * cfg.n_kv_heads * max_seq * cfg.head_dim;

        const hidden_buf = try ctx.createSharedBuffer(cfg.hidden_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(hidden_buf);
        const norm_buf = try ctx.createSharedBuffer(cfg.hidden_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(norm_buf);
        const q_buf = try ctx.createSharedBuffer(q_dim * @sizeOf(f32));
        errdefer ctx.releaseBuffer(q_buf);
        const k_buf = try ctx.createSharedBuffer(kv_dim * @sizeOf(f32));
        errdefer ctx.releaseBuffer(k_buf);
        const v_buf = try ctx.createSharedBuffer(kv_dim * @sizeOf(f32));
        errdefer ctx.releaseBuffer(v_buf);
        const attn_buf = try ctx.createSharedBuffer(q_dim * @sizeOf(f32));
        errdefer ctx.releaseBuffer(attn_buf);
        const proj_buf = try ctx.createSharedBuffer(cfg.hidden_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(proj_buf);
        const gate_buf = try ctx.createSharedBuffer(model.max_intermediate_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(gate_buf);
        const up_buf = try ctx.createSharedBuffer(model.max_intermediate_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(up_buf);
        const logits_buf = try ctx.createSharedBuffer(logits_len * @sizeOf(f32));
        errdefer ctx.releaseBuffer(logits_buf);
        const kv_k_buf = try ctx.createSharedBuffer(kv_total * @sizeOf(f16));
        errdefer ctx.releaseBuffer(kv_k_buf);
        const kv_v_buf = try ctx.createSharedBuffer(kv_total * @sizeOf(f16));
        errdefer ctx.releaseBuffer(kv_v_buf);
        const cos_buf = try ctx.createSharedBufferWithBytes(rope.cos_buf.ptr, rope.cos_buf.len * @sizeOf(f32));
        errdefer ctx.releaseBuffer(cos_buf);
        const sin_buf = try ctx.createSharedBufferWithBytes(rope.sin_buf.ptr, rope.sin_buf.len * @sizeOf(f32));
        errdefer ctx.releaseBuffer(sin_buf);

        // Pack all layer norms + final_norm into a single shared Metal buffer
        const layer_norm_elems = 2 * cfg.hidden_size + 2 * cfg.head_dim;
        const total_norm_elems = cfg.n_layers * layer_norm_elems + cfg.hidden_size;
        const norms_buf = try ctx.createSharedBuffer(total_norm_elems * @sizeOf(f32));
        errdefer ctx.releaseBuffer(norms_buf);

        const norms_slice = try sliceF32(ctx, norms_buf, total_norm_elems);
        for (model.layers, 0..) |*layer, l| {
            var off = l * layer_norm_elems;
            @memcpy(norms_slice[off .. off + cfg.hidden_size], layer.input_layernorm);
            off += cfg.hidden_size;
            @memcpy(norms_slice[off .. off + cfg.head_dim], layer.q_norm);
            off += cfg.head_dim;
            @memcpy(norms_slice[off .. off + cfg.head_dim], layer.k_norm);
            off += cfg.head_dim;
            @memcpy(norms_slice[off .. off + cfg.hidden_size], layer.post_attention_layernorm);
        }
        const final_norm_start = cfg.n_layers * layer_norm_elems;
        @memcpy(norms_slice[final_norm_start .. final_norm_start + cfg.hidden_size], model.final_norm);

        const mlp_cache_buf: ?*anyopaque = if (enable_mlp_reuse)
            try ctx.createSharedBuffer(cfg.n_layers * cfg.hidden_size * @sizeOf(f32))
        else
            null;
        errdefer if (mlp_cache_buf) |b| ctx.releaseBuffer(b);

        return .{
            .ctx = ctx,
            .owns_ctx = false,
            .ctx_allocator = null,
            .weights_buf = weights_buf,
            .base_addr = base_addr,
            .mm_embed_off = mm_embed_off,
            .max_seq = max_seq,
            .hidden_buf = hidden_buf,
            .norm_buf = norm_buf,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_buf = attn_buf,
            .proj_buf = proj_buf,
            .gate_buf = gate_buf,
            .up_buf = up_buf,
            .logits_buf = logits_buf,
            .kv_k_buf = kv_k_buf,
            .kv_v_buf = kv_v_buf,
            .cos_buf = cos_buf,
            .sin_buf = sin_buf,
            .norms_buf = norms_buf,
            .mlp_cache_buf = mlp_cache_buf,
            .hidden_slice = try sliceF32(ctx, hidden_buf, cfg.hidden_size),
            .logits_slice = try sliceF32(ctx, logits_buf, logits_len),
            .kv_k_slice = try sliceF16(ctx, kv_k_buf, kv_total),
            .kv_v_slice = try sliceF16(ctx, kv_v_buf, kv_total),
            .layer_norm_stride_bytes = layer_norm_elems * @sizeOf(f32),
            .q_norm_rel_bytes = cfg.hidden_size * @sizeOf(f32),
            .k_norm_rel_bytes = (cfg.hidden_size + cfg.head_dim) * @sizeOf(f32),
            .post_ln_rel_bytes = (cfg.hidden_size + 2 * cfg.head_dim) * @sizeOf(f32),
            .final_norm_off_bytes = final_norm_start * @sizeOf(f32),
        };
    }

    fn deinit(self: *MetalRuntime) void {
        if (self.mlp_cache_buf) |b| self.ctx.releaseBuffer(b);
        self.ctx.releaseBuffer(self.norms_buf);
        self.ctx.releaseBuffer(self.sin_buf);
        self.ctx.releaseBuffer(self.cos_buf);
        self.ctx.releaseBuffer(self.kv_v_buf);
        self.ctx.releaseBuffer(self.kv_k_buf);
        self.ctx.releaseBuffer(self.logits_buf);
        self.ctx.releaseBuffer(self.up_buf);
        self.ctx.releaseBuffer(self.gate_buf);
        self.ctx.releaseBuffer(self.proj_buf);
        self.ctx.releaseBuffer(self.attn_buf);
        self.ctx.releaseBuffer(self.v_buf);
        self.ctx.releaseBuffer(self.k_buf);
        self.ctx.releaseBuffer(self.q_buf);
        self.ctx.releaseBuffer(self.norm_buf);
        self.ctx.releaseBuffer(self.hidden_buf);
        self.ctx.releaseBuffer(self.weights_buf);
        if (self.owns_ctx) {
            self.ctx.deinit();
            self.ctx_allocator.?.destroy(self.ctx);
        }
        self.* = undefined;
    }

    inline fn offsets(self: *const MetalRuntime, lin: *const MlxAffineLinear) struct { w: usize, s: usize, b: usize } {
        return .{
            .w = @intFromPtr(lin.weight_u32) - self.base_addr,
            .s = @intFromPtr(lin.scales_bf16) - self.base_addr,
            .b = @intFromPtr(lin.biases_bf16) - self.base_addr,
        };
    }
};

const MetalBatchRuntime = struct {
    ctx: *metal.MetalContext,
    owns_ctx: bool = false,
    ctx_allocator: ?std.mem.Allocator = null,
    weights_buf: *anyopaque,
    base_addr: usize,
    mm_embed_off: usize,
    max_seq: usize,
    batch_size: usize,
    hidden_size: usize,
    logits_len: usize,
    kv_slot_stride: usize,

    hidden_buf: *anyopaque,
    norm_buf: *anyopaque,
    q_buf: *anyopaque,
    k_buf: *anyopaque,
    v_buf: *anyopaque,
    attn_buf: *anyopaque,
    proj_buf: *anyopaque,
    gate_buf: *anyopaque,
    up_buf: *anyopaque,
    logits_buf: *anyopaque,
    kv_k_buf: *anyopaque,
    kv_v_buf: *anyopaque,
    cos_buf: *anyopaque,
    sin_buf: *anyopaque,
    norms_buf: *anyopaque,
    mlp_cache_buf: ?*anyopaque = null,

    hidden_slice: []f32,
    logits_slice: []f32,
    kv_k_slice: []f16,
    kv_v_slice: []f16,

    layer_norm_stride_bytes: usize,
    q_norm_rel_bytes: usize,
    k_norm_rel_bytes: usize,
    post_ln_rel_bytes: usize,
    final_norm_off_bytes: usize,

    fn init(
        allocator: std.mem.Allocator,
        model: *const HiggsTtsV3,
        rope: *const conformer.RopeTable,
        max_seq: usize,
        batch_size: usize,
    ) !MetalBatchRuntime {
        const ctx = try allocator.create(metal.MetalContext);
        errdefer allocator.destroy(ctx);
        ctx.* = try metal.MetalContext.init(allocator);
        errdefer ctx.deinit();

        var rt = try initWithCtx(ctx, model, rope, max_seq, batch_size, false);
        rt.owns_ctx = true;
        rt.ctx_allocator = allocator;
        return rt;
    }

    fn initWithCtx(
        ctx: *metal.MetalContext,
        model: *const HiggsTtsV3,
        rope: *const conformer.RopeTable,
        max_seq: usize,
        batch_size: usize,
        enable_mlp_reuse: bool,
    ) !MetalBatchRuntime {
        std.debug.assert(batch_size >= 1 and batch_size <= MAX_BATCH);
        const cfg = model.config;

        const mapped = model.sf.mapped orelse return error.BufferCreationFailed;
        const page_size = std.heap.pageSize();
        const aligned_len = std.mem.alignForward(usize, mapped.len, page_size);
        const weights_buf = ctx.createSharedBufferNoCopy(@constCast(@ptrCast(mapped.ptr)), aligned_len) catch
            try ctx.createSharedBufferNoCopy(@constCast(@ptrCast(mapped.ptr)), mapped.len);
        errdefer ctx.releaseBuffer(weights_buf);

        const base_addr = @intFromPtr(mapped.ptr);
        const mm_embed_off = @intFromPtr(model.multimodal_embed_bf16) - base_addr;

        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const logits_len = cfg.num_codebooks * cfg.audio_vocab_size;
        const kv_slot_stride = cfg.n_layers * cfg.n_kv_heads * max_seq * cfg.head_dim;

        const hidden_buf = try ctx.createSharedBuffer(batch_size * cfg.hidden_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(hidden_buf);
        const norm_buf = try ctx.createSharedBuffer(batch_size * cfg.hidden_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(norm_buf);
        const q_buf = try ctx.createSharedBuffer(batch_size * q_dim * @sizeOf(f32));
        errdefer ctx.releaseBuffer(q_buf);
        const k_buf = try ctx.createSharedBuffer(batch_size * kv_dim * @sizeOf(f32));
        errdefer ctx.releaseBuffer(k_buf);
        const v_buf = try ctx.createSharedBuffer(batch_size * kv_dim * @sizeOf(f32));
        errdefer ctx.releaseBuffer(v_buf);
        const attn_buf = try ctx.createSharedBuffer(batch_size * q_dim * @sizeOf(f32));
        errdefer ctx.releaseBuffer(attn_buf);
        const proj_buf = try ctx.createSharedBuffer(batch_size * cfg.hidden_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(proj_buf);
        const gate_buf = try ctx.createSharedBuffer(batch_size * model.max_intermediate_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(gate_buf);
        const up_buf = try ctx.createSharedBuffer(batch_size * model.max_intermediate_size * @sizeOf(f32));
        errdefer ctx.releaseBuffer(up_buf);
        const logits_buf = try ctx.createSharedBuffer(batch_size * logits_len * @sizeOf(f32));
        errdefer ctx.releaseBuffer(logits_buf);
        const kv_k_buf = try ctx.createSharedBuffer(batch_size * kv_slot_stride * @sizeOf(f16));
        errdefer ctx.releaseBuffer(kv_k_buf);
        const kv_v_buf = try ctx.createSharedBuffer(batch_size * kv_slot_stride * @sizeOf(f16));
        errdefer ctx.releaseBuffer(kv_v_buf);
        const cos_buf = try ctx.createSharedBufferWithBytes(rope.cos_buf.ptr, rope.cos_buf.len * @sizeOf(f32));
        errdefer ctx.releaseBuffer(cos_buf);
        const sin_buf = try ctx.createSharedBufferWithBytes(rope.sin_buf.ptr, rope.sin_buf.len * @sizeOf(f32));
        errdefer ctx.releaseBuffer(sin_buf);

        const layer_norm_elems = 2 * cfg.hidden_size + 2 * cfg.head_dim;
        const total_norm_elems = cfg.n_layers * layer_norm_elems + cfg.hidden_size;
        const norms_buf = try ctx.createSharedBuffer(total_norm_elems * @sizeOf(f32));
        errdefer ctx.releaseBuffer(norms_buf);

        const norms_slice = try MetalRuntime.sliceF32(ctx, norms_buf, total_norm_elems);
        for (model.layers, 0..) |*layer, l| {
            var off = l * layer_norm_elems;
            @memcpy(norms_slice[off .. off + cfg.hidden_size], layer.input_layernorm);
            off += cfg.hidden_size;
            @memcpy(norms_slice[off .. off + cfg.head_dim], layer.q_norm);
            off += cfg.head_dim;
            @memcpy(norms_slice[off .. off + cfg.head_dim], layer.k_norm);
            off += cfg.head_dim;
            @memcpy(norms_slice[off .. off + cfg.hidden_size], layer.post_attention_layernorm);
        }
        const final_norm_start = cfg.n_layers * layer_norm_elems;
        @memcpy(norms_slice[final_norm_start .. final_norm_start + cfg.hidden_size], model.final_norm);

        const mlp_cache_buf: ?*anyopaque = if (enable_mlp_reuse)
            try ctx.createSharedBuffer(cfg.n_layers * batch_size * cfg.hidden_size * @sizeOf(f32))
        else
            null;
        errdefer if (mlp_cache_buf) |b| ctx.releaseBuffer(b);

        return .{
            .ctx = ctx,
            .owns_ctx = false,
            .ctx_allocator = null,
            .weights_buf = weights_buf,
            .base_addr = base_addr,
            .mm_embed_off = mm_embed_off,
            .max_seq = max_seq,
            .batch_size = batch_size,
            .hidden_size = cfg.hidden_size,
            .logits_len = logits_len,
            .kv_slot_stride = kv_slot_stride,
            .hidden_buf = hidden_buf,
            .norm_buf = norm_buf,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_buf = attn_buf,
            .proj_buf = proj_buf,
            .gate_buf = gate_buf,
            .up_buf = up_buf,
            .logits_buf = logits_buf,
            .kv_k_buf = kv_k_buf,
            .kv_v_buf = kv_v_buf,
            .cos_buf = cos_buf,
            .sin_buf = sin_buf,
            .norms_buf = norms_buf,
            .mlp_cache_buf = mlp_cache_buf,
            .hidden_slice = try MetalRuntime.sliceF32(ctx, hidden_buf, batch_size * cfg.hidden_size),
            .logits_slice = try MetalRuntime.sliceF32(ctx, logits_buf, batch_size * logits_len),
            .kv_k_slice = try MetalRuntime.sliceF16(ctx, kv_k_buf, batch_size * kv_slot_stride),
            .kv_v_slice = try MetalRuntime.sliceF16(ctx, kv_v_buf, batch_size * kv_slot_stride),
            .layer_norm_stride_bytes = layer_norm_elems * @sizeOf(f32),
            .q_norm_rel_bytes = cfg.hidden_size * @sizeOf(f32),
            .k_norm_rel_bytes = (cfg.hidden_size + cfg.head_dim) * @sizeOf(f32),
            .post_ln_rel_bytes = (cfg.hidden_size + 2 * cfg.head_dim) * @sizeOf(f32),
            .final_norm_off_bytes = final_norm_start * @sizeOf(f32),
        };
    }

    fn deinit(self: *MetalBatchRuntime) void {
        if (self.mlp_cache_buf) |b| self.ctx.releaseBuffer(b);
        self.ctx.releaseBuffer(self.norms_buf);
        self.ctx.releaseBuffer(self.sin_buf);
        self.ctx.releaseBuffer(self.cos_buf);
        self.ctx.releaseBuffer(self.kv_v_buf);
        self.ctx.releaseBuffer(self.kv_k_buf);
        self.ctx.releaseBuffer(self.logits_buf);
        self.ctx.releaseBuffer(self.up_buf);
        self.ctx.releaseBuffer(self.gate_buf);
        self.ctx.releaseBuffer(self.proj_buf);
        self.ctx.releaseBuffer(self.attn_buf);
        self.ctx.releaseBuffer(self.v_buf);
        self.ctx.releaseBuffer(self.k_buf);
        self.ctx.releaseBuffer(self.q_buf);
        self.ctx.releaseBuffer(self.norm_buf);
        self.ctx.releaseBuffer(self.hidden_buf);
        self.ctx.releaseBuffer(self.weights_buf);
        if (self.owns_ctx) {
            self.ctx.deinit();
            self.ctx_allocator.?.destroy(self.ctx);
        }
        self.* = undefined;
    }

    inline fn offsets(self: *const MetalBatchRuntime, lin: *const MlxAffineLinear) struct { w: usize, s: usize, b: usize } {
        return .{
            .w = @intFromPtr(lin.weight_u32) - self.base_addr,
            .s = @intFromPtr(lin.scales_bf16) - self.base_addr,
            .b = @intFromPtr(lin.biases_bf16) - self.base_addr,
        };
    }

    inline fn hiddenSlot(self: *MetalBatchRuntime, b: usize) []f32 {
        return self.hidden_slice[b * self.hidden_size ..][0..self.hidden_size];
    }

    inline fn logitsSlot(self: *MetalBatchRuntime, b: usize) []f32 {
        return self.logits_slice[b * self.logits_len ..][0..self.logits_len];
    }

    inline fn kvKSlot(self: *MetalBatchRuntime, b: usize) []f16 {
        return self.kv_k_slice[b * self.kv_slot_stride ..][0..self.kv_slot_stride];
    }

    inline fn kvVSlot(self: *MetalBatchRuntime, b: usize) []f16 {
        return self.kv_v_slice[b * self.kv_slot_stride ..][0..self.kv_slot_stride];
    }
};

pub const HiggsTtsV3 = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    config: HiggsV3Config,
    sf: safetensors.SafetensorsFile,
    tokenizer: hf_tokenizer.HfTokenizer,
    dac: dac_decoder.DacDecoder,
    pool: *kernels.ThreadPool,

    embed_tokens: MlxAffineLinear,
    layers: []TransformerLayer,
    max_intermediate_size: usize,
    final_norm: []f32, // [2560]
    multimodal_embed_bf16: [*]align(1) const u16, // [8208, 2560]
    cached_metal_ctx: ?*metal.MetalContext = null,
    metal_ctx_state: std.atomic.Value(u8) = std.atomic.Value(u8).init(0), // 0=uninit, 1=initing, 2=ready

    fn getOrInitMetalCtx(self: *HiggsTtsV3) !*metal.MetalContext {
        if (self.metal_ctx_state.load(.acquire) == 2) {
            return self.cached_metal_ctx.?;
        }
        while (true) {
            if (self.metal_ctx_state.cmpxchgStrong(0, 1, .acq_rel, .acquire)) |prev| {
                if (prev == 2) return self.cached_metal_ctx.?;
                std.atomic.spinLoopHint();
            } else {
                const c = self.allocator.create(metal.MetalContext) catch |err| {
                    self.metal_ctx_state.store(0, .release);
                    return err;
                };
                c.* = metal.MetalContext.init(self.allocator) catch |err| {
                    self.allocator.destroy(c);
                    self.metal_ctx_state.store(0, .release);
                    return err;
                };
                self.cached_metal_ctx = c;
                self.metal_ctx_state.store(2, .release);
                return c;
            }
        }
    }

    pub fn computeGeomHash(self: *const HiggsTtsV3) u64 {
        var inter_sizes: [64]usize = undefined;
        const n = @min(self.layers.len, inter_sizes.len);
        for (0..n) |i| inter_sizes[i] = self.layers[i].intermediate_size;
        return VoicePrefixCache.computeGeomHash(self.config, inter_sizes[0..n]);
    }

    pub fn initFromDir(
        allocator: std.mem.Allocator,
        io: std.Io,
        model_dir: []const u8,
        threads: usize,
    ) !HiggsTtsV3 {
        var cfg = HiggsV3Config{};

        const model_path = try std.fs.path.join(allocator, &.{ model_dir, "model.safetensors" });
        defer allocator.free(model_path);

        const tok_path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
        defer allocator.free(tok_path);

        var sf = try safetensors.SafetensorsFile.open(allocator, io, model_path);
        errdefer sf.deinit();

        // Auto-detect layer count from safetensors (supports distilled 12L/18L and 36L models).
        var detected_layers: usize = 0;
        var probe_buf: [128]u8 = undefined;
        while (detected_layers < 64) : (detected_layers += 1) {
            const probe_name = std.fmt.bufPrint(&probe_buf, "backbone.layers.{d}.input_layernorm.weight", .{detected_layers}) catch break;
            if (sf.getTensor(probe_name) == null) break;
        }
        if (detected_layers > 0) {
            cfg.n_layers = detected_layers;
        }

        var tokenizer = try hf_tokenizer.HfTokenizer.initFromFile(allocator, io, tok_path);
        errdefer tokenizer.deinit();

        var dac = try dac_decoder.DacDecoder.initFromSafetensors(allocator, &sf);
        errdefer dac.deinit();

        const embed_tokens = try MlxAffineLinear.initFromSafetensors(
            &sf,
            "backbone.embed_tokens",
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.group_size,
        );

        const layers = try allocator.alloc(TransformerLayer, cfg.n_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (0..loaded_layers) |i| layers[i].deinit(allocator);
            allocator.free(layers);
        }

        var max_inter: usize = 0;
        for (0..cfg.n_layers) |i| {
            layers[i] = try TransformerLayer.init(allocator, &sf, i, cfg);
            if (layers[i].intermediate_size > max_inter) max_inter = layers[i].intermediate_size;
            loaded_layers += 1;
        }

        const norm_info = try sf.requireTensor("backbone.norm.weight");
        if ((try norm_info.numElements()) != cfg.hidden_size) return error.UnexpectedTensorShape;
        const final_norm = try norm_info.copyToF32(allocator);
        errdefer allocator.free(final_norm);

        const mm_rows = cfg.num_codebooks * cfg.audio_vocab_size;
        const mm_info = sf.getTensor("multimodal_embedding.weight") orelse
            try sf.requireTensor("tied.embedding.modality_embeddings.0.embedding.weight");
        if (mm_info.dtype != .bf16) return error.UnexpectedTensorDtype;
        if (mm_info.n_dims != 2 or mm_info.dims[0] != mm_rows or mm_info.dims[1] != cfg.hidden_size) {
            return error.UnexpectedTensorShape;
        }
        if (mm_info.data.len < mm_rows * cfg.hidden_size * @sizeOf(u16)) {
            return error.TruncatedTensorData;
        }
        const multimodal_embed_bf16: [*]align(1) const u16 = @ptrCast(mm_info.data.ptr);

        const pool = try allocator.create(kernels.ThreadPool);
        errdefer allocator.destroy(pool);
        try pool.init(io, threads);

        return .{
            .allocator = allocator,
            .io = io,
            .config = cfg,
            .sf = sf,
            .tokenizer = tokenizer,
            .dac = dac,
            .pool = pool,
            .embed_tokens = embed_tokens,
            .layers = layers,
            .max_intermediate_size = max_inter,
            .final_norm = final_norm,
            .multimodal_embed_bf16 = multimodal_embed_bf16,
            .cached_metal_ctx = null,
        };
    }

    pub fn deinit(self: *HiggsTtsV3) void {
        if (self.cached_metal_ctx) |c| {
            c.deinit();
            self.allocator.destroy(c);
            self.cached_metal_ctx = null;
        }
        self.metal_ctx_state.store(0, .release);
        self.pool.deinit();
        self.allocator.destroy(self.pool);
        self.allocator.free(self.final_norm);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.dac.deinit();
        self.tokenizer.deinit();
        self.sf.deinit();
        self.* = undefined;
    }

    fn forwardStep(
        self: *HiggsTtsV3,
        pos: usize,
        rope: *const conformer.RopeTable,
        kv: *KvCache,
        s: *ScratchBuffers,
    ) void {
        self.forwardStepObservedWithAblation(pos, rope, kv, s, null, .{});
    }

    pub fn forwardStepObserved(
        self: *HiggsTtsV3,
        pos: usize,
        rope: *const conformer.RopeTable,
        kv: *KvCache,
        s: *ScratchBuffers,
        observer: ?*ForwardObserver,
    ) void {
        self.forwardStepObservedWithAblation(pos, rope, kv, s, observer, .{});
    }

    pub fn forwardStepObservedWithAblation(
        self: *HiggsTtsV3,
        pos: usize,
        rope: *const conformer.RopeTable,
        kv: *KvCache,
        s: *ScratchBuffers,
        observer: ?*ForwardObserver,
        ablation: higgs_tts_ablation.AblationConfig,
    ) void {
        self.forwardStepObservedWithMlpReuse(pos, rope, kv, s, observer, ablation, null, null, 0, false);
    }

    pub fn forwardStepObservedWithMlpReuse(
        self: *HiggsTtsV3,
        pos: usize,
        rope: *const conformer.RopeTable,
        kv: *KvCache,
        s: *ScratchBuffers,
        observer: ?*ForwardObserver,
        ablation: higgs_tts_ablation.AblationConfig,
        mlp_reuse_state: ?*higgs_tts_mlp_reuse.MlpReuseState,
        mlp_cache: ?[][]f32,
        step: u32,
        eos_seen: bool,
    ) void {
        const cfg = self.config;
        const head_dim = cfg.head_dim;
        const n_heads = cfg.n_heads;
        const n_kv_heads = cfg.n_kv_heads;
        const gqa_ratio = n_heads / n_kv_heads;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const cos_row = rope.cosRow(pos);
        const sin_row = rope.sinRow(pos);
        const seq_len = pos + 1;
        const ab_active = ablation.isActive();

        for (self.layers, 0..) |*layer, layer_idx| {
            if (ab_active and ablation.shouldSkipLayer(layer_idx)) {
                if (observer) |obs| {
                    if (obs.on_layer_out) |cb| cb(obs.ctx, layer_idx, s.hidden);
                }
                continue;
            }
            // 1. Input RMSNorm
            kernels.rmsNorm(s.hidden, s.norm_buf, layer.input_layernorm.ptr, cfg.rms_norm_eps);

            // 2. Q, K, V projections (CPU fused 3-way)
            MlxAffineLinear.matVec3Parallel(self.pool, &layer.q_proj, &layer.k_proj, &layer.v_proj, s.norm_buf, s.q_buf, s.k_buf, s.v_buf);

            // 3. Per-head Q/K RMSNorm + NEOX RoPE
            for (0..n_heads) |h| {
                const q_head = s.q_buf[h * head_dim ..][0..head_dim];
                kernels.rmsNorm(q_head, q_head, layer.q_norm.ptr, cfg.rms_norm_eps);
                kernels.ropeNeoxInPlace(q_head, cos_row, sin_row);
            }
            for (0..n_kv_heads) |kvh| {
                const k_head = s.k_buf[kvh * head_dim ..][0..head_dim];
                kernels.rmsNorm(k_head, k_head, layer.k_norm.ptr, cfg.rms_norm_eps);
                kernels.ropeNeoxInPlace(k_head, cos_row, sin_row);

                // Write K, V to f16 KV cache
                const k_dst = kv.kAt(layer_idx, kvh, pos);
                const v_dst = kv.vAt(layer_idx, kvh, pos);
                const v_head = s.v_buf[kvh * head_dim ..][0..head_dim];
                const V8f32 = @Vector(8, f32);
                const V8f16 = @Vector(8, f16);
                var d: usize = 0;
                while (d + 8 <= head_dim) : (d += 8) {
                    const kv_vec: V8f32 = k_head[d..][0..8].*;
                    const kv_f16: V8f16 = @floatCast(kv_vec);
                    k_dst[d..][0..8].* = kv_f16;
                    const vv_vec: V8f32 = v_head[d..][0..8].*;
                    const vv_f16: V8f16 = @floatCast(vv_vec);
                    v_dst[d..][0..8].* = vv_f16;
                }
            }

            // 4. Grouped-Query Attention (4 Q heads per KV head)
            for (0..n_heads) |h| {
                const kvh = h / gqa_ratio;
                const q_head = s.q_buf[h * head_dim ..][0..head_dim];
                const out_head = s.attn_out[h * head_dim ..][0..head_dim];

                var max_score: f32 = -std.math.inf(f32);
                for (0..seq_len) |t| {
                    const k_t = kv.kAt(layer_idx, kvh, t);
                    const sc = dotF32F16(q_head, k_t) * attn_scale;
                    s.scores[t] = sc;
                    if (sc > max_score) max_score = sc;
                }

                var sum_exp: f32 = 0.0;
                for (0..seq_len) |t| {
                    const e = @exp(s.scores[t] - max_score);
                    s.scores[t] = e;
                    sum_exp += e;
                }
                const inv_sum = 1.0 / sum_exp;

                @memset(out_head, 0.0);
                const V8f32 = @Vector(8, f32);
                const V8f16 = @Vector(8, f16);
                for (0..seq_len) |t| {
                    const prob = s.scores[t] * inv_sum;
                    const pv: V8f32 = @splat(prob);
                    const v_t = kv.vAt(layer_idx, kvh, t);
                    var d: usize = 0;
                    while (d + 8 <= head_dim) : (d += 8) {
                        const acc: V8f32 = out_head[d..][0..8].*;
                        const vh: V8f16 = v_t[d..][0..8].*;
                        const vv: V8f32 = @floatCast(vh);
                        out_head[d..][0..8].* = @mulAdd(V8f32, pv, vv, acc);
                    }
                }
            }

            // 5. Output projection + residual
            layer.o_proj.matVecParallel(self.pool, s.attn_out, s.proj_out);
            if (observer) |obs| {
                if (obs.on_layer_attn) |cb| cb(obs.ctx, layer_idx, s.hidden, s.proj_out);
            }
            addInPlace(s.hidden, s.proj_out);

            if (ab_active and ablation.shouldSkipMlp(layer_idx)) {
                if (observer) |obs| {
                    if (obs.on_layer_out) |cb| cb(obs.ctx, layer_idx, s.hidden);
                }
                continue;
            }

            if (mlp_reuse_state) |mrs| {
                if (mlp_cache) |cache| {
                    if (mrs.shouldReuse(0, layer_idx, step, eos_seen, false)) {
                        addInPlace(s.hidden, cache[layer_idx]);
                        mrs.recordReuse(0, layer_idx);
                        if (observer) |obs| {
                            if (obs.on_layer_out) |cb| cb(obs.ctx, layer_idx, s.hidden);
                        }
                        continue;
                    }
                }
            }

            // 6. Post-attention RMSNorm + SwiGLU MLP + residual
            const d_ff = layer.intermediate_size;
            const gate_slice = s.gate_buf[0..d_ff];
            const up_slice = s.up_buf[0..d_ff];
            kernels.rmsNorm(s.hidden, s.norm_buf, layer.post_attention_layernorm.ptr, cfg.rms_norm_eps);
            MlxAffineLinear.matVec2Parallel(self.pool, &layer.gate_proj, &layer.up_proj, s.norm_buf, gate_slice, up_slice);
            kernels.siluInPlace(gate_slice);
            mulInPlace(gate_slice, up_slice);
            layer.down_proj.matVecParallel(self.pool, gate_slice, s.proj_out);
            if (mlp_reuse_state) |mrs| {
                if (mlp_cache) |cache| {
                    @memcpy(cache[layer_idx], s.proj_out);
                    mrs.recordCompute(0, layer_idx);
                }
            }
            if (observer) |obs| {
                if (obs.on_layer_mlp) |cb| cb(obs.ctx, layer_idx, s.hidden, s.norm_buf, gate_slice, s.proj_out);
            }
            addInPlace(s.hidden, s.proj_out);
            if (observer) |obs| {
                if (obs.on_layer_out) |cb| cb(obs.ctx, layer_idx, s.hidden);
            }
        }
    }

    /// Full-step single-CommandBuffer Apple Metal GPU decode:
    /// encodes all 36 transformer layers + `final_norm` + `audioHead` (`bf16_matvec`)
    /// into ONE `MTLCommandBuffer` (1 `commit` + 1 `waitUntilCompleted` per frame).
    /// Expects input hidden state in `gpu.hidden_slice`; writes output logits to `gpu.logits_slice`.
    fn forwardStepAndAudioHeadGpu(
        self: *HiggsTtsV3,
        pos: usize,
        gpu: *MetalRuntime,
    ) !void {
        try self.forwardStepAndAudioHeadGpuObserved(pos, gpu, null, .{}, null, 0, false);
    }

    fn forwardStepAndAudioHeadGpuObserved(
        self: *HiggsTtsV3,
        pos: usize,
        gpu: *MetalRuntime,
        observer: ?*ForwardObserver,
        ablation: higgs_tts_ablation.AblationConfig,
        mlp_reuse_state: ?*higgs_tts_mlp_reuse.MlpReuseState,
        step: u32,
        eos_seen: bool,
    ) !void {
        const cfg = self.config;
        const hidden_u32: u32 = @intCast(cfg.hidden_size);
        const n_heads_u32: u32 = @intCast(cfg.n_heads);
        const n_kv_heads_u32: u32 = @intCast(cfg.n_kv_heads);
        const head_dim_u32: u32 = @intCast(cfg.head_dim);
        const max_seq_u32: u32 = @intCast(gpu.max_seq);
        const pos_u32: u32 = @intCast(pos);
        const seq_len_u32: u32 = pos_u32 + 1;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const mm_rows_u32: u32 = @intCast(cfg.num_codebooks * cfg.audio_vocab_size);
        const ab_active = ablation.isActive();

        if (observer == null) {
            const pass = try gpu.ctx.beginCommandPass();
            const enc = pass.encoder;

            for (self.layers, 0..) |*layer, layer_idx| {
                if (ab_active and ablation.shouldSkipLayer(layer_idx)) continue;
                const norm_base = layer_idx * gpu.layer_norm_stride_bytes;
                const qo = gpu.offsets(&layer.q_proj);
                const ko = gpu.offsets(&layer.k_proj);
                const vo = gpu.offsets(&layer.v_proj);
                const oo = gpu.offsets(&layer.o_proj);
                const go = gpu.offsets(&layer.gate_proj);
                const uo = gpu.offsets(&layer.up_proj);
                const do = gpu.offsets(&layer.down_proj);

                // 1. Input RMSNorm
                gpu.ctx.encodeRmsNorm(enc, gpu.hidden_buf, gpu.norms_buf, norm_base, gpu.norm_buf, hidden_u32, cfg.rms_norm_eps);

                // 2. Q, K, V projections
                try gpu.ctx.encodeMatVec(enc, layer.q_proj.bits, gpu.weights_buf, qo.w, gpu.weights_buf, qo.s, gpu.weights_buf, qo.b, gpu.norm_buf, gpu.q_buf, @intCast(layer.q_proj.rows), @intCast(layer.q_proj.cols));
                try gpu.ctx.encodeMatVec(enc, layer.k_proj.bits, gpu.weights_buf, ko.w, gpu.weights_buf, ko.s, gpu.weights_buf, ko.b, gpu.norm_buf, gpu.k_buf, @intCast(layer.k_proj.rows), @intCast(layer.k_proj.cols));
                try gpu.ctx.encodeMatVec(enc, layer.v_proj.bits, gpu.weights_buf, vo.w, gpu.weights_buf, vo.s, gpu.weights_buf, vo.b, gpu.norm_buf, gpu.v_buf, @intCast(layer.v_proj.rows), @intCast(layer.v_proj.cols));

                // 3. Per-head Q/K RMSNorm + NEOX RoPE + f16 KV cache write
                gpu.ctx.encodeQkNormRopeKvWrite(
                    enc,
                    gpu.q_buf,
                    gpu.k_buf,
                    gpu.v_buf,
                    gpu.norms_buf,
                    norm_base + gpu.q_norm_rel_bytes,
                    gpu.norms_buf,
                    norm_base + gpu.k_norm_rel_bytes,
                    gpu.cos_buf,
                    gpu.sin_buf,
                    gpu.kv_k_buf,
                    gpu.kv_v_buf,
                    n_heads_u32,
                    n_kv_heads_u32,
                    head_dim_u32,
                    @intCast(layer_idx),
                    max_seq_u32,
                    pos_u32,
                    cfg.rms_norm_eps,
                );

                // 4. Grouped-Query Attention (online softmax over f16 KV cache)
                gpu.ctx.encodeGqaAttention(
                    enc,
                    gpu.q_buf,
                    gpu.kv_k_buf,
                    gpu.kv_v_buf,
                    gpu.attn_buf,
                    n_heads_u32,
                    n_kv_heads_u32,
                    head_dim_u32,
                    @intCast(layer_idx),
                    max_seq_u32,
                    seq_len_u32,
                    attn_scale,
                );

                // 5. Output projection + residual
                try gpu.ctx.encodeMatVec(enc, layer.o_proj.bits, gpu.weights_buf, oo.w, gpu.weights_buf, oo.s, gpu.weights_buf, oo.b, gpu.attn_buf, gpu.proj_buf, @intCast(layer.o_proj.rows), @intCast(layer.o_proj.cols));
                gpu.ctx.encodeAddResidual(enc, gpu.hidden_buf, gpu.proj_buf, hidden_u32);

                if (ab_active and ablation.shouldSkipMlp(layer_idx)) continue;

                if (mlp_reuse_state) |mrs| {
                    if (gpu.mlp_cache_buf) |cache_buf| {
                        if (mrs.shouldReuse(0, layer_idx, step, eos_seen, false)) {
                            const cache_off = layer_idx * cfg.hidden_size * @sizeOf(f32);
                            gpu.ctx.encodeAddResidualOffset(enc, gpu.hidden_buf, 0, cache_buf, cache_off, hidden_u32);
                            mrs.recordReuse(0, layer_idx);
                            continue;
                        }
                    }
                }

                // 6. Post-attention RMSNorm + SwiGLU MLP + residual
                const inter_u32: u32 = @intCast(layer.intermediate_size);
                gpu.ctx.encodeRmsNorm(enc, gpu.hidden_buf, gpu.norms_buf, norm_base + gpu.post_ln_rel_bytes, gpu.norm_buf, hidden_u32, cfg.rms_norm_eps);
                try gpu.ctx.encodeMatVec(enc, layer.gate_proj.bits, gpu.weights_buf, go.w, gpu.weights_buf, go.s, gpu.weights_buf, go.b, gpu.norm_buf, gpu.gate_buf, @intCast(layer.gate_proj.rows), @intCast(layer.gate_proj.cols));
                try gpu.ctx.encodeMatVec(enc, layer.up_proj.bits, gpu.weights_buf, uo.w, gpu.weights_buf, uo.s, gpu.weights_buf, uo.b, gpu.norm_buf, gpu.up_buf, @intCast(layer.up_proj.rows), @intCast(layer.up_proj.cols));
                gpu.ctx.encodeSwiglu(enc, gpu.gate_buf, gpu.up_buf, inter_u32);
                try gpu.ctx.encodeMatVec(enc, layer.down_proj.bits, gpu.weights_buf, do.w, gpu.weights_buf, do.s, gpu.weights_buf, do.b, gpu.gate_buf, gpu.proj_buf, @intCast(layer.down_proj.rows), @intCast(layer.down_proj.cols));
                if (mlp_reuse_state) |mrs| {
                    if (gpu.mlp_cache_buf) |cache_buf| {
                        const cache_off = layer_idx * cfg.hidden_size * @sizeOf(f32);
                        gpu.ctx.encodeCopyF32Offset(enc, cache_buf, cache_off, gpu.proj_buf, 0, hidden_u32);
                        mrs.recordCompute(0, layer_idx);
                    }
                }
                gpu.ctx.encodeAddResidual(enc, gpu.hidden_buf, gpu.proj_buf, hidden_u32);
            }

            // 7. Final RMSNorm + BF16 Audio Head
            gpu.ctx.encodeRmsNorm(enc, gpu.hidden_buf, gpu.norms_buf, gpu.final_norm_off_bytes, gpu.norm_buf, hidden_u32, cfg.rms_norm_eps);
            gpu.ctx.encodeBf16MatVec(enc, gpu.weights_buf, gpu.mm_embed_off, gpu.norm_buf, gpu.logits_buf, mm_rows_u32, hidden_u32);

            gpu.ctx.endCommandPass(pass);
            return;
        }

        // Observed GPU path: read shared-memory buffers at layer boundaries before scratch overwrite.
        const obs = observer.?;
        const norm_slice = try MetalRuntime.sliceF32(gpu.ctx, gpu.norm_buf, cfg.hidden_size);
        const proj_slice = try MetalRuntime.sliceF32(gpu.ctx, gpu.proj_buf, cfg.hidden_size);
        const gate_full = try MetalRuntime.sliceF32(gpu.ctx, gpu.gate_buf, self.max_intermediate_size);

        for (self.layers, 0..) |*layer, layer_idx| {
            if (ab_active and ablation.shouldSkipLayer(layer_idx)) {
                if (obs.on_layer_out) |cb| cb(obs.ctx, layer_idx, gpu.hidden_slice);
                continue;
            }
            const norm_base = layer_idx * gpu.layer_norm_stride_bytes;
            const qo = gpu.offsets(&layer.q_proj);
            const ko = gpu.offsets(&layer.k_proj);
            const vo = gpu.offsets(&layer.v_proj);
            const oo = gpu.offsets(&layer.o_proj);
            const go = gpu.offsets(&layer.gate_proj);
            const uo = gpu.offsets(&layer.up_proj);
            const do = gpu.offsets(&layer.down_proj);

            // Pass A: Attention up to o_proj (before residual add, so hidden_slice == h_in, proj_slice == delta_attn)
            {
                const pass = try gpu.ctx.beginCommandPass();
                const enc = pass.encoder;
                gpu.ctx.encodeRmsNorm(enc, gpu.hidden_buf, gpu.norms_buf, norm_base, gpu.norm_buf, hidden_u32, cfg.rms_norm_eps);
                try gpu.ctx.encodeMatVec(enc, layer.q_proj.bits, gpu.weights_buf, qo.w, gpu.weights_buf, qo.s, gpu.weights_buf, qo.b, gpu.norm_buf, gpu.q_buf, @intCast(layer.q_proj.rows), @intCast(layer.q_proj.cols));
                try gpu.ctx.encodeMatVec(enc, layer.k_proj.bits, gpu.weights_buf, ko.w, gpu.weights_buf, ko.s, gpu.weights_buf, ko.b, gpu.norm_buf, gpu.k_buf, @intCast(layer.k_proj.rows), @intCast(layer.k_proj.cols));
                try gpu.ctx.encodeMatVec(enc, layer.v_proj.bits, gpu.weights_buf, vo.w, gpu.weights_buf, vo.s, gpu.weights_buf, vo.b, gpu.norm_buf, gpu.v_buf, @intCast(layer.v_proj.rows), @intCast(layer.v_proj.cols));
                gpu.ctx.encodeQkNormRopeKvWrite(
                    enc,
                    gpu.q_buf,
                    gpu.k_buf,
                    gpu.v_buf,
                    gpu.norms_buf,
                    norm_base + gpu.q_norm_rel_bytes,
                    gpu.norms_buf,
                    norm_base + gpu.k_norm_rel_bytes,
                    gpu.cos_buf,
                    gpu.sin_buf,
                    gpu.kv_k_buf,
                    gpu.kv_v_buf,
                    n_heads_u32,
                    n_kv_heads_u32,
                    head_dim_u32,
                    @intCast(layer_idx),
                    max_seq_u32,
                    pos_u32,
                    cfg.rms_norm_eps,
                );
                gpu.ctx.encodeGqaAttention(
                    enc,
                    gpu.q_buf,
                    gpu.kv_k_buf,
                    gpu.kv_v_buf,
                    gpu.attn_buf,
                    n_heads_u32,
                    n_kv_heads_u32,
                    head_dim_u32,
                    @intCast(layer_idx),
                    max_seq_u32,
                    seq_len_u32,
                    attn_scale,
                );
                try gpu.ctx.encodeMatVec(enc, layer.o_proj.bits, gpu.weights_buf, oo.w, gpu.weights_buf, oo.s, gpu.weights_buf, oo.b, gpu.attn_buf, gpu.proj_buf, @intCast(layer.o_proj.rows), @intCast(layer.o_proj.cols));
                gpu.ctx.endCommandPass(pass);
            }
            if (obs.on_layer_attn) |cb| cb(obs.ctx, layer_idx, gpu.hidden_slice, proj_slice);

            if (ab_active and ablation.shouldSkipMlp(layer_idx)) {
                const pass = try gpu.ctx.beginCommandPass();
                const enc = pass.encoder;
                gpu.ctx.encodeAddResidual(enc, gpu.hidden_buf, gpu.proj_buf, hidden_u32);
                gpu.ctx.endCommandPass(pass);
                if (obs.on_layer_out) |cb| cb(obs.ctx, layer_idx, gpu.hidden_slice);
                continue;
            }

            if (mlp_reuse_state) |mrs| {
                if (gpu.mlp_cache_buf) |cache_buf| {
                    if (mrs.shouldReuse(0, layer_idx, step, eos_seen, false)) {
                        const cache_off = layer_idx * cfg.hidden_size * @sizeOf(f32);
                        const pass = try gpu.ctx.beginCommandPass();
                        const enc = pass.encoder;
                        gpu.ctx.encodeAddResidual(enc, gpu.hidden_buf, gpu.proj_buf, hidden_u32);
                        gpu.ctx.encodeAddResidualOffset(enc, gpu.hidden_buf, 0, cache_buf, cache_off, hidden_u32);
                        gpu.ctx.endCommandPass(pass);
                        mrs.recordReuse(0, layer_idx);
                        if (obs.on_layer_out) |cb| cb(obs.ctx, layer_idx, gpu.hidden_slice);
                        continue;
                    }
                }
            }

            // Pass B: Residual add + post_ln + gate/up/swiglu + down_proj (before MLP residual add)
            {
                const inter_u32: u32 = @intCast(layer.intermediate_size);
                const pass = try gpu.ctx.beginCommandPass();
                const enc = pass.encoder;
                gpu.ctx.encodeAddResidual(enc, gpu.hidden_buf, gpu.proj_buf, hidden_u32);
                gpu.ctx.encodeRmsNorm(enc, gpu.hidden_buf, gpu.norms_buf, norm_base + gpu.post_ln_rel_bytes, gpu.norm_buf, hidden_u32, cfg.rms_norm_eps);
                try gpu.ctx.encodeMatVec(enc, layer.gate_proj.bits, gpu.weights_buf, go.w, gpu.weights_buf, go.s, gpu.weights_buf, go.b, gpu.norm_buf, gpu.gate_buf, @intCast(layer.gate_proj.rows), @intCast(layer.gate_proj.cols));
                try gpu.ctx.encodeMatVec(enc, layer.up_proj.bits, gpu.weights_buf, uo.w, gpu.weights_buf, uo.s, gpu.weights_buf, uo.b, gpu.norm_buf, gpu.up_buf, @intCast(layer.up_proj.rows), @intCast(layer.up_proj.cols));
                gpu.ctx.encodeSwiglu(enc, gpu.gate_buf, gpu.up_buf, inter_u32);
                try gpu.ctx.encodeMatVec(enc, layer.down_proj.bits, gpu.weights_buf, do.w, gpu.weights_buf, do.s, gpu.weights_buf, do.b, gpu.gate_buf, gpu.proj_buf, @intCast(layer.down_proj.rows), @intCast(layer.down_proj.cols));
                gpu.ctx.endCommandPass(pass);
            }
            if (obs.on_layer_mlp) |cb| cb(obs.ctx, layer_idx, gpu.hidden_slice, norm_slice, gate_full[0..layer.intermediate_size], proj_slice);

            // Pass C: MLP residual add (hidden_slice == h_out)
            {
                const pass = try gpu.ctx.beginCommandPass();
                const enc = pass.encoder;
                if (mlp_reuse_state) |mrs| {
                    if (gpu.mlp_cache_buf) |cache_buf| {
                        const cache_off = layer_idx * cfg.hidden_size * @sizeOf(f32);
                        gpu.ctx.encodeCopyF32Offset(enc, cache_buf, cache_off, gpu.proj_buf, 0, hidden_u32);
                        mrs.recordCompute(0, layer_idx);
                    }
                }
                gpu.ctx.encodeAddResidual(enc, gpu.hidden_buf, gpu.proj_buf, hidden_u32);
                gpu.ctx.endCommandPass(pass);
            }
            if (obs.on_layer_out) |cb| cb(obs.ctx, layer_idx, gpu.hidden_slice);
        }

        // Final RMSNorm + BF16 Audio Head
        {
            const pass = try gpu.ctx.beginCommandPass();
            const enc = pass.encoder;
            gpu.ctx.encodeRmsNorm(enc, gpu.hidden_buf, gpu.norms_buf, gpu.final_norm_off_bytes, gpu.norm_buf, hidden_u32, cfg.rms_norm_eps);
            gpu.ctx.encodeBf16MatVec(enc, gpu.weights_buf, gpu.mm_embed_off, gpu.norm_buf, gpu.logits_buf, mm_rows_u32, hidden_u32);
            gpu.ctx.endCommandPass(pass);
        }
    }

    /// W11-B Level 2 split-pass GPU kernel profiler for a single decode step at `pos`.
    /// Dispatches the 6 operation groups in separate command buffers to measure GPU time
    /// per group (`attn_qkv_o`, `mlp_gemv`, `gqa_attn`, `qk_norm_rope_kv`, `elem_norm_swiglu`,
    /// `audio_head`), plus a single-CB reference run on the same `pos`.
    pub fn profileStepSplitGpu(
        self: *HiggsTtsV3,
        pos: usize,
        gpu: *MetalRuntime,
    ) !metal.profile.GpuKernelBreakdown {
        const cfg = self.config;
        const hidden_u32: u32 = @intCast(cfg.hidden_size);
        const n_heads_u32: u32 = @intCast(cfg.n_heads);
        const n_kv_heads_u32: u32 = @intCast(cfg.n_kv_heads);
        const head_dim_u32: u32 = @intCast(cfg.head_dim);
        const max_seq_u32: u32 = @intCast(gpu.max_seq);
        const pos_u32: u32 = @intCast(pos);
        const seq_len_u32: u32 = pos_u32 + 1;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const mm_rows_u32: u32 = @intCast(cfg.num_codebooks * cfg.audio_vocab_size);

        const prev_prof = gpu.ctx.profile_enabled;
        gpu.ctx.profile_enabled = true;
        defer gpu.ctx.profile_enabled = prev_prof;

        // Reference single-CB pass
        try self.forwardStepAndAudioHeadGpuObserved(pos, gpu, null, .{}, null, 0, false);
        var br = metal.profile.GpuKernelBreakdown{
            .single_cb_gpu_ms = gpu.ctx.last_cb_timings.gpu_exec_ms,
        };

        for (self.layers, 0..) |*layer, layer_idx| {
            const norm_base = layer_idx * gpu.layer_norm_stride_bytes;
            const qo = gpu.offsets(&layer.q_proj);
            const ko = gpu.offsets(&layer.k_proj);
            const vo = gpu.offsets(&layer.v_proj);
            const oo = gpu.offsets(&layer.o_proj);
            const go = gpu.offsets(&layer.gate_proj);
            const uo = gpu.offsets(&layer.up_proj);
            const do = gpu.offsets(&layer.down_proj);

            // elem_norm_swiglu: input RMSNorm
            {
                const p = try gpu.ctx.beginCommandPass();
                gpu.ctx.encodeRmsNorm(p.encoder, gpu.hidden_buf, gpu.norms_buf, norm_base, gpu.norm_buf, hidden_u32, cfg.rms_norm_eps);
                gpu.ctx.endCommandPass(p);
                br.elem_norm_swiglu_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
            // attn_qkv_o: Q, K, V projections
            {
                const p = try gpu.ctx.beginCommandPass();
                try gpu.ctx.encodeMatVec(p.encoder, layer.q_proj.bits, gpu.weights_buf, qo.w, gpu.weights_buf, qo.s, gpu.weights_buf, qo.b, gpu.norm_buf, gpu.q_buf, @intCast(layer.q_proj.rows), @intCast(layer.q_proj.cols));
                try gpu.ctx.encodeMatVec(p.encoder, layer.k_proj.bits, gpu.weights_buf, ko.w, gpu.weights_buf, ko.s, gpu.weights_buf, ko.b, gpu.norm_buf, gpu.k_buf, @intCast(layer.k_proj.rows), @intCast(layer.k_proj.cols));
                try gpu.ctx.encodeMatVec(p.encoder, layer.v_proj.bits, gpu.weights_buf, vo.w, gpu.weights_buf, vo.s, gpu.weights_buf, vo.b, gpu.norm_buf, gpu.v_buf, @intCast(layer.v_proj.rows), @intCast(layer.v_proj.cols));
                gpu.ctx.endCommandPass(p);
                br.attn_qkv_o_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
            // qk_norm_rope_kv
            {
                const p = try gpu.ctx.beginCommandPass();
                gpu.ctx.encodeQkNormRopeKvWrite(
                    p.encoder,
                    gpu.q_buf,
                    gpu.k_buf,
                    gpu.v_buf,
                    gpu.norms_buf,
                    norm_base + gpu.q_norm_rel_bytes,
                    gpu.norms_buf,
                    norm_base + gpu.k_norm_rel_bytes,
                    gpu.cos_buf,
                    gpu.sin_buf,
                    gpu.kv_k_buf,
                    gpu.kv_v_buf,
                    n_heads_u32,
                    n_kv_heads_u32,
                    head_dim_u32,
                    @intCast(layer_idx),
                    max_seq_u32,
                    pos_u32,
                    cfg.rms_norm_eps,
                );
                gpu.ctx.endCommandPass(p);
                br.qk_norm_rope_kv_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
            // gqa_attn
            {
                const p = try gpu.ctx.beginCommandPass();
                gpu.ctx.encodeGqaAttention(
                    p.encoder,
                    gpu.q_buf,
                    gpu.kv_k_buf,
                    gpu.kv_v_buf,
                    gpu.attn_buf,
                    n_heads_u32,
                    n_kv_heads_u32,
                    head_dim_u32,
                    @intCast(layer_idx),
                    max_seq_u32,
                    seq_len_u32,
                    attn_scale,
                );
                gpu.ctx.endCommandPass(p);
                br.gqa_attn_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
            // attn_qkv_o: O projection
            {
                const p = try gpu.ctx.beginCommandPass();
                try gpu.ctx.encodeMatVec(p.encoder, layer.o_proj.bits, gpu.weights_buf, oo.w, gpu.weights_buf, oo.s, gpu.weights_buf, oo.b, gpu.attn_buf, gpu.proj_buf, @intCast(layer.o_proj.rows), @intCast(layer.o_proj.cols));
                gpu.ctx.endCommandPass(p);
                br.attn_qkv_o_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
            // elem_norm_swiglu: residual + post-attention RMSNorm
            {
                const p = try gpu.ctx.beginCommandPass();
                gpu.ctx.encodeAddResidual(p.encoder, gpu.hidden_buf, gpu.proj_buf, hidden_u32);
                gpu.ctx.encodeRmsNorm(p.encoder, gpu.hidden_buf, gpu.norms_buf, norm_base + gpu.post_ln_rel_bytes, gpu.norm_buf, hidden_u32, cfg.rms_norm_eps);
                gpu.ctx.endCommandPass(p);
                br.elem_norm_swiglu_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
            // mlp_gemv: gate + up
            {
                const p = try gpu.ctx.beginCommandPass();
                try gpu.ctx.encodeMatVec(p.encoder, layer.gate_proj.bits, gpu.weights_buf, go.w, gpu.weights_buf, go.s, gpu.weights_buf, go.b, gpu.norm_buf, gpu.gate_buf, @intCast(layer.gate_proj.rows), @intCast(layer.gate_proj.cols));
                try gpu.ctx.encodeMatVec(p.encoder, layer.up_proj.bits, gpu.weights_buf, uo.w, gpu.weights_buf, uo.s, gpu.weights_buf, uo.b, gpu.norm_buf, gpu.up_buf, @intCast(layer.up_proj.rows), @intCast(layer.up_proj.cols));
                gpu.ctx.endCommandPass(p);
                br.mlp_gemv_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
            // elem_norm_swiglu: SwiGLU
            {
                const inter_u32: u32 = @intCast(layer.intermediate_size);
                const p = try gpu.ctx.beginCommandPass();
                gpu.ctx.encodeSwiglu(p.encoder, gpu.gate_buf, gpu.up_buf, inter_u32);
                gpu.ctx.endCommandPass(p);
                br.elem_norm_swiglu_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
            // mlp_gemv: down
            {
                const p = try gpu.ctx.beginCommandPass();
                try gpu.ctx.encodeMatVec(p.encoder, layer.down_proj.bits, gpu.weights_buf, do.w, gpu.weights_buf, do.s, gpu.weights_buf, do.b, gpu.gate_buf, gpu.proj_buf, @intCast(layer.down_proj.rows), @intCast(layer.down_proj.cols));
                gpu.ctx.endCommandPass(p);
                br.mlp_gemv_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
            // elem_norm_swiglu: post-MLP residual
            {
                const p = try gpu.ctx.beginCommandPass();
                gpu.ctx.encodeAddResidual(p.encoder, gpu.hidden_buf, gpu.proj_buf, hidden_u32);
                gpu.ctx.endCommandPass(p);
                br.elem_norm_swiglu_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
                br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
            }
        }

        // elem_norm_swiglu: final RMSNorm
        {
            const p = try gpu.ctx.beginCommandPass();
            gpu.ctx.encodeRmsNorm(p.encoder, gpu.hidden_buf, gpu.norms_buf, gpu.final_norm_off_bytes, gpu.norm_buf, hidden_u32, cfg.rms_norm_eps);
            gpu.ctx.endCommandPass(p);
            br.elem_norm_swiglu_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
            br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
        }
        // audio_head: BF16 matvec
        {
            const p = try gpu.ctx.beginCommandPass();
            gpu.ctx.encodeBf16MatVec(p.encoder, gpu.weights_buf, gpu.mm_embed_off, gpu.norm_buf, gpu.logits_buf, mm_rows_u32, hidden_u32);
            gpu.ctx.endCommandPass(p);
            br.audio_head_ms += gpu.ctx.last_cb_timings.gpu_exec_ms;
            br.cpu_submit_overhead_ms += gpu.ctx.last_cb_timings.cpu_submit_ms;
        }

        return br;
    }

    /// Batched (`B ∈ 1..8`) single-CommandBuffer Apple Metal GPU decode:
    /// reads all model weights ONCE across all `B` tracks, running 36 layers + `final_norm` + `audioHead`.
    fn forwardStepAndAudioHeadBatchGpu(
        self: *HiggsTtsV3,
        pos_arr: [MAX_BATCH]u32,
        gpu: *MetalBatchRuntime,
        ablation: higgs_tts_ablation.AblationConfig,
        mlp_reuse_state: ?*higgs_tts_mlp_reuse.MlpReuseState,
        step: u32,
        eos_seen_arr: [MAX_BATCH]bool,
        finished_arr: [MAX_BATCH]bool,
    ) !void {
        const cfg = self.config;
        const batch_u32: u32 = @intCast(gpu.batch_size);
        const hidden_u32: u32 = @intCast(cfg.hidden_size);
        const n_heads_u32: u32 = @intCast(cfg.n_heads);
        const n_kv_heads_u32: u32 = @intCast(cfg.n_kv_heads);
        const head_dim_u32: u32 = @intCast(cfg.head_dim);
        const max_seq_u32: u32 = @intCast(gpu.max_seq);
        const kv_slot_stride_u32: u32 = @intCast(gpu.kv_slot_stride);
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const mm_rows_u32: u32 = @intCast(cfg.num_codebooks * cfg.audio_vocab_size);
        const ab_active = ablation.isActive();

        var seq_len_arr: [MAX_BATCH]u32 = @splat(0);
        for (0..gpu.batch_size) |b| {
            seq_len_arr[b] = pos_arr[b] + 1;
        }

        const pass = try gpu.ctx.beginCommandPass();
        const enc = pass.encoder;

        for (self.layers, 0..) |*layer, layer_idx| {
            if (ab_active and ablation.shouldSkipLayer(layer_idx)) continue;
            const norm_base = layer_idx * gpu.layer_norm_stride_bytes;
            const qo = gpu.offsets(&layer.q_proj);
            const ko = gpu.offsets(&layer.k_proj);
            const vo = gpu.offsets(&layer.v_proj);
            const oo = gpu.offsets(&layer.o_proj);
            const go = gpu.offsets(&layer.gate_proj);
            const uo = gpu.offsets(&layer.up_proj);
            const do = gpu.offsets(&layer.down_proj);

            // 1. Input RMSNorm (batched)
            gpu.ctx.encodeRmsNormBatch(enc, gpu.hidden_buf, gpu.norms_buf, norm_base, gpu.norm_buf, hidden_u32, batch_u32, cfg.rms_norm_eps);

            // 2. Q, K, V projections (batched — 1 weight read across all B tracks)
            try gpu.ctx.encodeMatVecBatch(enc, layer.q_proj.bits, gpu.weights_buf, qo.w, gpu.weights_buf, qo.s, gpu.weights_buf, qo.b, gpu.norm_buf, gpu.q_buf, @intCast(layer.q_proj.rows), @intCast(layer.q_proj.cols), batch_u32);
            try gpu.ctx.encodeMatVecBatch(enc, layer.k_proj.bits, gpu.weights_buf, ko.w, gpu.weights_buf, ko.s, gpu.weights_buf, ko.b, gpu.norm_buf, gpu.k_buf, @intCast(layer.k_proj.rows), @intCast(layer.k_proj.cols), batch_u32);
            try gpu.ctx.encodeMatVecBatch(enc, layer.v_proj.bits, gpu.weights_buf, vo.w, gpu.weights_buf, vo.s, gpu.weights_buf, vo.b, gpu.norm_buf, gpu.v_buf, @intCast(layer.v_proj.rows), @intCast(layer.v_proj.cols), batch_u32);

            // 3. Per-head Q/K RMSNorm + NEOX RoPE + f16 KV cache write (independent pos[b])
            gpu.ctx.encodeQkNormRopeKvWriteBatch(
                enc,
                gpu.q_buf,
                gpu.k_buf,
                gpu.v_buf,
                gpu.norms_buf,
                norm_base + gpu.q_norm_rel_bytes,
                gpu.norms_buf,
                norm_base + gpu.k_norm_rel_bytes,
                gpu.cos_buf,
                gpu.sin_buf,
                gpu.kv_k_buf,
                gpu.kv_v_buf,
                n_heads_u32,
                n_kv_heads_u32,
                head_dim_u32,
                @intCast(layer_idx),
                max_seq_u32,
                batch_u32,
                kv_slot_stride_u32,
                pos_arr,
                cfg.rms_norm_eps,
            );

            // 4. Grouped-Query Attention (independent seq_len[b] and KV slot per track)
            gpu.ctx.encodeGqaAttentionBatch(
                enc,
                gpu.q_buf,
                gpu.kv_k_buf,
                gpu.kv_v_buf,
                gpu.attn_buf,
                n_heads_u32,
                n_kv_heads_u32,
                head_dim_u32,
                @intCast(layer_idx),
                max_seq_u32,
                batch_u32,
                kv_slot_stride_u32,
                seq_len_arr,
                attn_scale,
            );

            // 5. Output projection + residual
            try gpu.ctx.encodeMatVecBatch(enc, layer.o_proj.bits, gpu.weights_buf, oo.w, gpu.weights_buf, oo.s, gpu.weights_buf, oo.b, gpu.attn_buf, gpu.proj_buf, @intCast(layer.o_proj.rows), @intCast(layer.o_proj.cols), batch_u32);
            gpu.ctx.encodeAddResidual(enc, gpu.hidden_buf, gpu.proj_buf, batch_u32 * hidden_u32);

            if (ab_active and ablation.shouldSkipMlp(layer_idx)) continue;

            if (mlp_reuse_state) |mrs| {
                if (gpu.mlp_cache_buf) |cache_buf| {
                    var all_reuse = true;
                    for (0..gpu.batch_size) |b| {
                        if (!mrs.shouldReuse(b, layer_idx, step, eos_seen_arr[b], finished_arr[b])) {
                            all_reuse = false;
                            break;
                        }
                    }
                    if (all_reuse) {
                        const layer_cache_off = layer_idx * gpu.batch_size * cfg.hidden_size * @sizeOf(f32);
                        gpu.ctx.encodeAddResidualOffset(enc, gpu.hidden_buf, 0, cache_buf, layer_cache_off, batch_u32 * hidden_u32);
                        for (0..gpu.batch_size) |b| mrs.recordReuse(b, layer_idx);
                        continue;
                    }
                }
            }

            // 6. Post-attention RMSNorm + SwiGLU MLP + residual
            const inter_u32: u32 = @intCast(layer.intermediate_size);
            gpu.ctx.encodeRmsNormBatch(enc, gpu.hidden_buf, gpu.norms_buf, norm_base + gpu.post_ln_rel_bytes, gpu.norm_buf, hidden_u32, batch_u32, cfg.rms_norm_eps);
            try gpu.ctx.encodeMatVecBatch(enc, layer.gate_proj.bits, gpu.weights_buf, go.w, gpu.weights_buf, go.s, gpu.weights_buf, go.b, gpu.norm_buf, gpu.gate_buf, @intCast(layer.gate_proj.rows), @intCast(layer.gate_proj.cols), batch_u32);
            try gpu.ctx.encodeMatVecBatch(enc, layer.up_proj.bits, gpu.weights_buf, uo.w, gpu.weights_buf, uo.s, gpu.weights_buf, uo.b, gpu.norm_buf, gpu.up_buf, @intCast(layer.up_proj.rows), @intCast(layer.up_proj.cols), batch_u32);
            gpu.ctx.encodeSwiglu(enc, gpu.gate_buf, gpu.up_buf, batch_u32 * inter_u32);
            try gpu.ctx.encodeMatVecBatch(enc, layer.down_proj.bits, gpu.weights_buf, do.w, gpu.weights_buf, do.s, gpu.weights_buf, do.b, gpu.gate_buf, gpu.proj_buf, @intCast(layer.down_proj.rows), @intCast(layer.down_proj.cols), batch_u32);
            if (mlp_reuse_state) |mrs| {
                if (gpu.mlp_cache_buf) |cache_buf| {
                    const layer_cache_off = layer_idx * gpu.batch_size * cfg.hidden_size * @sizeOf(f32);
                    gpu.ctx.encodeCopyF32Offset(enc, cache_buf, layer_cache_off, gpu.proj_buf, 0, batch_u32 * hidden_u32);
                    for (0..gpu.batch_size) |b| mrs.recordCompute(b, layer_idx);
                }
            }
            gpu.ctx.encodeAddResidual(enc, gpu.hidden_buf, gpu.proj_buf, batch_u32 * hidden_u32);
        }

        // 7. Final RMSNorm + BF16 Audio Head (batched)
        gpu.ctx.encodeRmsNormBatch(enc, gpu.hidden_buf, gpu.norms_buf, gpu.final_norm_off_bytes, gpu.norm_buf, hidden_u32, batch_u32, cfg.rms_norm_eps);
        gpu.ctx.encodeBf16MatVecBatch(enc, gpu.weights_buf, gpu.mm_embed_off, gpu.norm_buf, gpu.logits_buf, mm_rows_u32, hidden_u32, batch_u32);

        gpu.ctx.endCommandPass(pass);
    }

    /// Batched prefill forward pass for `batch_size <= PREFILL_CHUNK` tokens starting at `start_pos`.
    /// Reads each quantized weight matrix ONCE per chunk (up to 16x less weight bandwidth).
    fn forwardPrefillBatch(
        self: *HiggsTtsV3,
        start_pos: usize,
        batch_size: usize,
        rope: *const conformer.RopeTable,
        kv: *KvCache,
        bs: *PrefillBatchScratch,
        scores: []f32,
        ablation: higgs_tts_ablation.AblationConfig,
    ) void {
        const cfg = self.config;
        const hidden_size = cfg.hidden_size;
        const head_dim = cfg.head_dim;
        const n_heads = cfg.n_heads;
        const n_kv_heads = cfg.n_kv_heads;
        const q_dim = n_heads * head_dim;
        const kv_dim = n_kv_heads * head_dim;
        const gqa_ratio = n_heads / n_kv_heads;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const ab_active = ablation.isActive();

        for (self.layers, 0..) |*layer, layer_idx| {
            if (ab_active and ablation.shouldSkipLayer(layer_idx)) continue;
            // 1. Input RMSNorm for all B tokens
            for (0..batch_size) |b| {
                const h_b = bs.hidden_batch[b * hidden_size ..][0..hidden_size];
                const n_b = bs.norm_batch[b * hidden_size ..][0..hidden_size];
                kernels.rmsNorm(h_b, n_b, layer.input_layernorm.ptr, cfg.rms_norm_eps);
            }

            // 2. Batched Q, K, V projections
            layer.q_proj.matMulBatch(self.pool, bs.norm_batch, bs.q_batch, batch_size, bs.x_quant);
            layer.k_proj.matMulBatch(self.pool, bs.norm_batch, bs.k_batch, batch_size, bs.x_quant);
            layer.v_proj.matMulBatch(self.pool, bs.norm_batch, bs.v_batch, batch_size, bs.x_quant);

            // 3. Per-head Q/K RMSNorm + NEOX RoPE + write f16 KV cache
            for (0..batch_size) |b| {
                const pos = start_pos + b;
                const cos_row = rope.cosRow(pos);
                const sin_row = rope.sinRow(pos);
                const q_b = bs.q_batch[b * q_dim ..][0..q_dim];
                const k_b = bs.k_batch[b * kv_dim ..][0..kv_dim];
                const v_b = bs.v_batch[b * kv_dim ..][0..kv_dim];

                for (0..n_heads) |h| {
                    const q_head = q_b[h * head_dim ..][0..head_dim];
                    kernels.rmsNorm(q_head, q_head, layer.q_norm.ptr, cfg.rms_norm_eps);
                    kernels.ropeNeoxInPlace(q_head, cos_row, sin_row);
                }
                for (0..n_kv_heads) |kvh| {
                    const k_head = k_b[kvh * head_dim ..][0..head_dim];
                    kernels.rmsNorm(k_head, k_head, layer.k_norm.ptr, cfg.rms_norm_eps);
                    kernels.ropeNeoxInPlace(k_head, cos_row, sin_row);

                    const k_dst = kv.kAt(layer_idx, kvh, pos);
                    const v_dst = kv.vAt(layer_idx, kvh, pos);
                    const v_head = v_b[kvh * head_dim ..][0..head_dim];
                    const V8f32 = @Vector(8, f32);
                    const V8f16 = @Vector(8, f16);
                    var d: usize = 0;
                    while (d + 8 <= head_dim) : (d += 8) {
                        const kv_vec: V8f32 = k_head[d..][0..8].*;
                        k_dst[d..][0..8].* = @as(V8f16, @floatCast(kv_vec));
                        const vv_vec: V8f32 = v_head[d..][0..8].*;
                        v_dst[d..][0..8].* = @as(V8f16, @floatCast(vv_vec));
                    }
                }
            }

            // 4. Causal GQA Attention for each b in 0..batch_size (sees 0 .. start_pos + b)
            for (0..batch_size) |b| {
                const seq_len = start_pos + b + 1;
                const q_b = bs.q_batch[b * q_dim ..][0..q_dim];
                const attn_b = bs.attn_batch[b * q_dim ..][0..q_dim];

                for (0..n_heads) |h| {
                    const kvh = h / gqa_ratio;
                    const q_head = q_b[h * head_dim ..][0..head_dim];
                    const out_head = attn_b[h * head_dim ..][0..head_dim];

                    var max_score: f32 = -std.math.inf(f32);
                    for (0..seq_len) |t| {
                        const k_t = kv.kAt(layer_idx, kvh, t);
                        const sc = dotF32F16(q_head, k_t) * attn_scale;
                        scores[t] = sc;
                        if (sc > max_score) max_score = sc;
                    }

                    var sum_exp: f32 = 0.0;
                    for (0..seq_len) |t| {
                        const e = @exp(scores[t] - max_score);
                        scores[t] = e;
                        sum_exp += e;
                    }
                    const inv_sum = 1.0 / sum_exp;

                    @memset(out_head, 0.0);
                    const V8f32 = @Vector(8, f32);
                    const V8f16 = @Vector(8, f16);
                    for (0..seq_len) |t| {
                        const pv: V8f32 = @splat(scores[t] * inv_sum);
                        const v_t = kv.vAt(layer_idx, kvh, t);
                        var d: usize = 0;
                        while (d + 8 <= head_dim) : (d += 8) {
                            const acc: V8f32 = out_head[d..][0..8].*;
                            const vh: V8f16 = v_t[d..][0..8].*;
                            out_head[d..][0..8].* = @mulAdd(V8f32, pv, @as(V8f32, @floatCast(vh)), acc);
                        }
                    }
                }
            }

            // 5. Batched o_proj + residual
            layer.o_proj.matMulBatch(self.pool, bs.attn_batch, bs.proj_batch, batch_size, bs.x_quant);
            addInPlace(bs.hidden_batch[0 .. batch_size * hidden_size], bs.proj_batch[0 .. batch_size * hidden_size]);

            if (ab_active and ablation.shouldSkipMlp(layer_idx)) continue;

            // 6. Post-attention RMSNorm + batched SwiGLU MLP + residual
            for (0..batch_size) |b| {
                const h_b = bs.hidden_batch[b * hidden_size ..][0..hidden_size];
                const n_b = bs.norm_batch[b * hidden_size ..][0..hidden_size];
                kernels.rmsNorm(h_b, n_b, layer.post_attention_layernorm.ptr, cfg.rms_norm_eps);
            }
            const mlp_elems = batch_size * layer.intermediate_size;
            layer.gate_proj.matMulBatch(self.pool, bs.norm_batch, bs.gate_batch[0..mlp_elems], batch_size, bs.x_quant);
            layer.up_proj.matMulBatch(self.pool, bs.norm_batch, bs.up_batch[0..mlp_elems], batch_size, bs.x_quant);

            kernels.siluInPlace(bs.gate_batch[0..mlp_elems]);
            mulInPlace(bs.gate_batch[0..mlp_elems], bs.up_batch[0..mlp_elems]);

            layer.down_proj.matMulBatch(self.pool, bs.gate_batch[0..mlp_elems], bs.proj_batch, batch_size, bs.x_quant);
            addInPlace(bs.hidden_batch[0 .. batch_size * hidden_size], bs.proj_batch[0 .. batch_size * hidden_size]);
        }
    }

    const AudioHeadCtx = struct {
        embed_bf16: [*]align(1) const u16,
        hidden: []const f32,
        logits: []f32,
        rows: usize,
        cols: usize,
        next_row: std.atomic.Value(usize),
    };

    fn audioHeadWorker(ctx_ptr: *const anyopaque, _: usize, _: usize) void {
        const ctx: *AudioHeadCtx = @constCast(@ptrCast(@alignCast(ctx_ptr)));
        const V8 = @Vector(8, f32);
        const TILE: usize = 32;

        while (true) {
            const start = ctx.next_row.fetchAdd(TILE, .monotonic);
            if (start >= ctx.rows) break;
            const end = @min(start + TILE, ctx.rows);
            var r = start;
            while (r + 4 <= end) : (r += 4) {
                const r0 = ctx.embed_bf16 + r * ctx.cols;
                const r1 = ctx.embed_bf16 + (r + 1) * ctx.cols;
                const r2 = ctx.embed_bf16 + (r + 2) * ctx.cols;
                const r3 = ctx.embed_bf16 + (r + 3) * ctx.cols;

                var acc0: V8 = @splat(0.0);
                var acc1: V8 = @splat(0.0);
                var acc2: V8 = @splat(0.0);
                var acc3: V8 = @splat(0.0);

                var i: usize = 0;
                while (i + 8 <= ctx.cols) : (i += 8) {
                    const xv: V8 = ctx.hidden[i..][0..8].*;
                    acc0 = @mulAdd(V8, loadBf16x8(r0 + i), xv, acc0);
                    acc1 = @mulAdd(V8, loadBf16x8(r1 + i), xv, acc1);
                    acc2 = @mulAdd(V8, loadBf16x8(r2 + i), xv, acc2);
                    acc3 = @mulAdd(V8, loadBf16x8(r3 + i), xv, acc3);
                }

                ctx.logits[r] = @reduce(.Add, acc0);
                ctx.logits[r + 1] = @reduce(.Add, acc1);
                ctx.logits[r + 2] = @reduce(.Add, acc2);
                ctx.logits[r + 3] = @reduce(.Add, acc3);
            }
            while (r < end) : (r += 1) {
                const row_ptr = ctx.embed_bf16 + r * ctx.cols;
                var acc0: V8 = @splat(0.0);
                var acc1: V8 = @splat(0.0);
                var i: usize = 0;
                while (i + 16 <= ctx.cols) : (i += 16) {
                    const x0: V8 = ctx.hidden[i..][0..8].*;
                    const x1: V8 = ctx.hidden[i + 8 ..][0..8].*;
                    acc0 = @mulAdd(V8, loadBf16x8(row_ptr + i), x0, acc0);
                    acc1 = @mulAdd(V8, loadBf16x8(row_ptr + i + 8), x1, acc1);
                }
                while (i + 8 <= ctx.cols) : (i += 8) {
                    const x0: V8 = ctx.hidden[i..][0..8].*;
                    acc0 = @mulAdd(V8, loadBf16x8(row_ptr + i), x0, acc0);
                }
                ctx.logits[r] = @reduce(.Add, acc0 + acc1);
            }
        }
    }

    fn computeAudioLogits(self: *HiggsTtsV3, hidden: []const f32, logits: []f32) void {
        const rows = self.config.num_codebooks * self.config.audio_vocab_size;
        var ctx = AudioHeadCtx{
            .embed_bf16 = self.multimodal_embed_bf16,
            .hidden = hidden,
            .logits = logits,
            .rows = rows,
            .cols = self.config.hidden_size,
            .next_row = .init(0),
        };
        self.pool.dispatch(audioHeadWorker, &ctx);
    }

    fn accumulateAudioFeedback(self: *const HiggsTtsV3, codes: [NUM_CODEBOOKS]u32, out_hidden: []f32) void {
        const cols = self.config.hidden_size;
        @memset(out_hidden[0..cols], 0.0);
        const V8 = @Vector(8, f32);

        for (0..NUM_CODEBOOKS) |cb| {
            const row_idx = cb * AUDIO_VOCAB_SIZE + @as(usize, codes[cb]);
            const row_ptr = self.multimodal_embed_bf16 + row_idx * cols;
            var i: usize = 0;
            while (i + 8 <= cols) : (i += 8) {
                const w = loadBf16x8(row_ptr + i);
                const cur: V8 = out_hidden[i..][0..8].*;
                out_hidden[i..][0..8].* = cur + w;
            }
        }
    }

    fn isMetalSupportedBits(b: u8) bool {
        return b == 1 or b == 2 or b == 3 or b == 4 or b == 8;
    }

    fn allLayersMetalSupported(self: *const HiggsTtsV3) bool {
        for (self.layers) |*layer| {
            if (!isMetalSupportedBits(layer.q_proj.bits) or
                !isMetalSupportedBits(layer.k_proj.bits) or
                !isMetalSupportedBits(layer.v_proj.bits) or
                !isMetalSupportedBits(layer.o_proj.bits) or
                !isMetalSupportedBits(layer.gate_proj.bits) or
                !isMetalSupportedBits(layer.up_proj.bits) or
                !isMetalSupportedBits(layer.down_proj.bits))
            {
                return false;
            }
        }
        return true;
    }

    pub fn synthesize(
        self: *HiggsTtsV3,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: SynthesizeOptions,
    ) !SynthesizeResult {
        return self.synthesizeWithObserver(allocator, text, opts, null);
    }

    pub fn synthesizeWithObserver(
        self: *HiggsTtsV3,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: SynthesizeOptions,
        observer: ?*ForwardObserver,
    ) !SynthesizeResult {
        try opts.ablation.validate(self.layers.len);
        try opts.mlp_reuse.validate(self.layers.len);
        try higgs_tts_ablation.validateVoiceCacheOptions(opts.ablation, opts.fresh_only, opts.voice_cache_path);

        const timings = opts.stage_timings;
        const t_total_start: std.Io.Timestamp = if (timings != null) std.Io.Clock.awake.now(self.io) else undefined;
        if (timings) |st| st.* = .{};

        const mid_gate_bits: u32 = if (self.layers.len > 4)
            self.layers[4].gate_proj.bits
        else
            self.layers[0].gate_proj.bits;
        const model_bits: u32 = @as(u32, self.layers[0].q_proj.bits) | (mid_gate_bits << 8);
        const geom_hash = self.computeGeomHash();
        var cache_hit = false;
        var cached_prefix_len: usize = 0;
        const allow_vcache = !opts.fresh_only and !opts.ablation.isActive();

        if (allow_vcache) {
            if (opts.voice_cache_path) |cache_path| {
                if (VoicePrefixCache.readHeader(self.io, cache_path, model_bits, self.config, geom_hash)) |hdr| {
                    cache_hit = true;
                    cached_prefix_len = hdr.prefix_len;
                } else |err| switch (err) {
                    error.FileNotFound => {},
                    else => return err,
                }
            }
        }

        const use_ref = (!cache_hit) and (opts.ref_text != null and opts.ref_codes != null and opts.ref_codes.?.len > 0);
        const ref_already_delayed = if (use_ref) (opts.ref_codes.?[0][1] == BOC_ID) else false;

        var prefix_tokens: []u32 = &.{};
        defer if (prefix_tokens.len > 0) allocator.free(prefix_tokens);
        var suffix_tokens: []u32 = &.{};
        defer if (suffix_tokens.len > 0) allocator.free(suffix_tokens);

        var ref_delayed_len: usize = 0;
        if (cache_hit) {
            const suffix_str = try std.fmt.allocPrint(
                allocator,
                "<|text|>{s}<|audio|>",
                .{text},
            );
            defer allocator.free(suffix_str);
            suffix_tokens = try self.tokenizer.encode(allocator, suffix_str);
        } else if (use_ref) {
            const prefix_str = try std.fmt.allocPrint(
                allocator,
                "<|tts|><|ref_text|>{s}<|ref_audio|>",
                .{opts.ref_text.?},
            );
            defer allocator.free(prefix_str);
            prefix_tokens = try self.tokenizer.encode(allocator, prefix_str);

            const suffix_str = try std.fmt.allocPrint(
                allocator,
                "<|text|>{s}<|audio|>",
                .{text},
            );
            defer allocator.free(suffix_str);
            suffix_tokens = try self.tokenizer.encode(allocator, suffix_str);
            ref_delayed_len = if (ref_already_delayed)
                opts.ref_codes.?.len
            else
                opts.ref_codes.?.len + NUM_CODEBOOKS;
        } else {
            const prompt = try std.fmt.allocPrint(
                allocator,
                "<|tts|><|text|>{s}<|audio|>",
                .{text},
            );
            defer allocator.free(prompt);
            suffix_tokens = try self.tokenizer.encode(allocator, prompt);
        }

        const prefix_len = if (cache_hit) cached_prefix_len else (prefix_tokens.len + ref_delayed_len);
        const total_prompt_len = prefix_len + suffix_tokens.len;
        if (total_prompt_len == 0) return error.EmptyPrompt;
        if (observer) |obs| {
            if (obs.on_prompt_ready) |cb| cb(obs.ctx, prefix_len, total_prompt_len);
        }

        const max_decode_steps = opts.max_frames + NUM_CODEBOOKS;
        const max_seq = total_prompt_len + max_decode_steps + 1;

        var rope = try conformer.RopeTable.init(allocator, max_seq, self.config.head_dim, self.config.rope_theta);
        defer rope.deinit(allocator);

        var gpu_rt: ?MetalRuntime = null;
        defer if (gpu_rt) |*g| g.deinit();
        if (opts.use_gpu and self.allLayersMetalSupported()) {
            const mctx = try self.getOrInitMetalCtx();
            gpu_rt = try MetalRuntime.initWithCtx(mctx, self, &rope, max_seq, opts.mlp_reuse.isActive());
        }
        const gpu_ptr: ?*MetalRuntime = if (gpu_rt != null) &gpu_rt.? else null;

        const mlp_reuse_active = opts.mlp_reuse.isActive();
        var mlp_reuse_state = higgs_tts_mlp_reuse.MlpReuseState.init(opts.mlp_reuse);
        var cpu_mlp_cache_flat: []f32 = &.{};
        defer if (cpu_mlp_cache_flat.len > 0) allocator.free(cpu_mlp_cache_flat);
        var cpu_mlp_cache_slices: [][]f32 = &.{};
        defer if (cpu_mlp_cache_slices.len > 0) allocator.free(cpu_mlp_cache_slices);
        if (mlp_reuse_active and gpu_ptr == null) {
            cpu_mlp_cache_flat = try allocator.alloc(f32, self.layers.len * self.config.hidden_size);
            @memset(cpu_mlp_cache_flat, 0.0);
            cpu_mlp_cache_slices = try allocator.alloc([]f32, self.layers.len);
            for (0..self.layers.len) |l| {
                cpu_mlp_cache_slices[l] = cpu_mlp_cache_flat[l * self.config.hidden_size ..][0..self.config.hidden_size];
            }
        }

        var kv = if (gpu_ptr) |g|
            KvCache.initFromSlices(g.kv_k_slice, g.kv_v_slice, self.config, max_seq)
        else
            try KvCache.init(allocator, self.config, max_seq);
        defer kv.deinit(allocator);

        var scratch = try ScratchBuffers.initWithMaxIntermediate(allocator, self.config, self.max_intermediate_size, max_seq);
        defer scratch.deinit(allocator);

        var batch_scratch = try PrefillBatchScratch.init(allocator, self.config, self.max_intermediate_size);
        defer batch_scratch.deinit(allocator);

        self.pool.beginBurst();
        defer self.pool.endBurst();

        // 1. Batched prefill (chunks of PREFILL_CHUNK = 16)
        const hidden_size = self.config.hidden_size;
        var pos: usize = 0;
        var last_chunk: usize = 0;

        if (cache_hit) {
            try VoicePrefixCache.loadIntoKv(self.io, opts.voice_cache_path.?, &kv, prefix_len);
            pos = prefix_len;
        } else if (use_ref) {
            // Prefill reference voice prefix (`prefix_tokens + ref_codes`) first
            while (pos < prefix_len) {
                const chunk = @min(PREFILL_CHUNK, prefix_len - pos);
                for (0..chunk) |b| {
                    const g_idx = pos + b;
                    const dst = batch_scratch.hidden_batch[b * hidden_size ..][0..hidden_size];
                    if (g_idx < prefix_tokens.len) {
                        self.embed_tokens.lookupRow(@as(usize, prefix_tokens[g_idx]), dst);
                    } else {
                        const rc = opts.ref_codes.?;
                        const t = g_idx - prefix_tokens.len;
                        if (ref_already_delayed) {
                            self.accumulateAudioFeedback(rc[t], dst);
                        } else {
                            var delayed_frame: [NUM_CODEBOOKS]u32 = undefined;
                            for (0..NUM_CODEBOOKS) |cb| {
                                if (t < cb) {
                                    delayed_frame[cb] = BOC_ID;
                                } else if (t - cb < rc.len) {
                                    delayed_frame[cb] = rc[t - cb][cb];
                                } else {
                                    delayed_frame[cb] = EOC_ID;
                                }
                            }
                            self.accumulateAudioFeedback(delayed_frame, dst);
                        }
                    }
                }
                self.forwardPrefillBatch(pos, chunk, &rope, &kv, &batch_scratch, scratch.scores, opts.ablation);
                last_chunk = chunk;
                pos += chunk;
            }
            if (allow_vcache) {
                if (opts.voice_cache_path) |cache_path| {
                    try VoicePrefixCache.saveFromKv(self.io, cache_path, model_bits, geom_hash, &kv, prefix_len);
                }
            }
        }
        const t_vcache_end: std.Io.Timestamp = if (timings) |st| blk: {
            const now = std.Io.Clock.awake.now(self.io);
            st.vcache_load_ms = @as(f64, @floatFromInt(t_total_start.durationTo(now).nanoseconds)) / 1e6;
            break :blk now;
        } else undefined;

        // Prefill suffix tokens (`<|text|>{text}<|audio|>`)
        while (pos < total_prompt_len) {
            const chunk = @min(PREFILL_CHUNK, total_prompt_len - pos);
            for (0..chunk) |b| {
                const s_idx = (pos + b) - prefix_len;
                const dst = batch_scratch.hidden_batch[b * hidden_size ..][0..hidden_size];
                self.embed_tokens.lookupRow(@as(usize, suffix_tokens[s_idx]), dst);
            }
            self.forwardPrefillBatch(pos, chunk, &rope, &kv, &batch_scratch, scratch.scores, opts.ablation);
            last_chunk = chunk;
            pos += chunk;
        }
        // Copy final prompt token's hidden state for first autoregressive step
        @memcpy(
            scratch.hidden,
            batch_scratch.hidden_batch[(last_chunk - 1) * hidden_size ..][0..hidden_size],
        );
        if (timings) |st| {
            const now = std.Io.Clock.awake.now(self.io);
            st.suffix_prefill_ms = @as(f64, @floatFromInt(t_vcache_end.durationTo(now).nanoseconds)) / 1e6;
        }

        // 2. Autoregressive audio decode with MusicGen delay pattern [0, 1, ..., 7]
        var prng = std.Random.DefaultPrng.init(opts.seed);
        const rng = prng.random();

        var raw_codes: std.ArrayList([NUM_CODEBOOKS]u32) = .empty;
        defer raw_codes.deinit(allocator);
        try raw_codes.ensureTotalCapacity(allocator, max_decode_steps);

        var eos_seen = false;
        var tail_steps_left: usize = 0;
        mlp_reuse_state.setPrefill(false);

        for (0..max_decode_steps) |step| {
            mlp_reuse_state.setStep(@intCast(step));
            const t_step_host_start: std.Io.Timestamp = if (timings != null) std.Io.Clock.awake.now(self.io) else undefined;
            const step_logits: []f32 = if (gpu_ptr != null and step > 0)
                gpu_ptr.?.logits_slice
            else blk: {
                kernels.rmsNorm(scratch.hidden, scratch.norm_buf, self.final_norm.ptr, self.config.rms_norm_eps);
                self.computeAudioLogits(scratch.norm_buf, scratch.logits);
                break :blk scratch.logits;
            };

            if (observer) |obs| {
                if (obs.on_step_logits) |cb| cb(obs.ctx, step, step_logits, eos_seen, tail_steps_left);
            }

            var c: [NUM_CODEBOOKS]u32 = undefined;
            for (0..NUM_CODEBOOKS) |cb| {
                if (eos_seen) {
                    const lock_until = NUM_CODEBOOKS - tail_steps_left;
                    if (cb < lock_until) {
                        c[cb] = EOC_ID;
                    } else {
                        const cb_logits = step_logits[cb * AUDIO_VOCAB_SIZE ..][0..AUDIO_VOCAB_SIZE];
                        cb_logits[BOC_ID] = -std.math.inf(f32);
                        cb_logits[EOC_ID] = -std.math.inf(f32);
                        c[cb] = sampleCodebook(cb_logits, opts.temperature, opts.top_k, rng);
                    }
                } else if (step < cb) {
                    c[cb] = BOC_ID;
                } else {
                    const cb_logits = step_logits[cb * AUDIO_VOCAB_SIZE ..][0..AUDIO_VOCAB_SIZE];
                    cb_logits[BOC_ID] = -std.math.inf(f32);
                    if (cb > 0) cb_logits[EOC_ID] = -std.math.inf(f32);
                    c[cb] = sampleCodebook(cb_logits, opts.temperature, opts.top_k, rng);
                }
            }

            const has_injector = if (observer) |obs| obs.inject_codes != null else false;
            if (observer) |obs| {
                if (obs.inject_codes) |inj| {
                    if (inj(obs.ctx, step, c)) |injected| {
                        c = injected;
                    } else {
                        if (timings) |st| {
                            const now = std.Io.Clock.awake.now(self.io);
                            st.decode_host_sample_ms += @as(f64, @floatFromInt(t_step_host_start.durationTo(now).nanoseconds)) / 1e6;
                        }
                        break;
                    }
                }
                if (obs.on_step_codes) |cb| cb(obs.ctx, step, c, eos_seen);
            }

            try raw_codes.append(allocator, c);

            if (!has_injector) {
                if (!eos_seen) {
                    if (c[0] == EOC_ID or step + 1 >= opts.max_frames) {
                        eos_seen = true;
                        tail_steps_left = NUM_CODEBOOKS - 1;
                    }
                } else {
                    if (tail_steps_left == 0) {
                        if (timings) |st| {
                            const now = std.Io.Clock.awake.now(self.io);
                            st.decode_host_sample_ms += @as(f64, @floatFromInt(t_step_host_start.durationTo(now).nanoseconds)) / 1e6;
                        }
                        break;
                    }
                    tail_steps_left -= 1;
                }
            }

            if (step + 1 < max_decode_steps) {
                const mrs_ptr: ?*higgs_tts_mlp_reuse.MlpReuseState = if (mlp_reuse_active) &mlp_reuse_state else null;
                if (gpu_ptr) |g| {
                    self.accumulateAudioFeedback(c, g.hidden_slice);
                    const t_gpu_start: std.Io.Timestamp = if (timings) |st| blk: {
                        const now = std.Io.Clock.awake.now(self.io);
                        st.decode_host_sample_ms += @as(f64, @floatFromInt(t_step_host_start.durationTo(now).nanoseconds)) / 1e6;
                        break :blk now;
                    } else undefined;
                    try self.forwardStepAndAudioHeadGpuObserved(total_prompt_len + step, g, observer, opts.ablation, mrs_ptr, @intCast(step), eos_seen);
                    if (timings) |st| {
                        const now = std.Io.Clock.awake.now(self.io);
                        st.decode_gpu_ms += @as(f64, @floatFromInt(t_gpu_start.durationTo(now).nanoseconds)) / 1e6;
                        st.gpu_steps += 1;
                    }
                } else {
                    self.accumulateAudioFeedback(c, scratch.hidden);
                    const t_gpu_start: std.Io.Timestamp = if (timings) |st| blk: {
                        const now = std.Io.Clock.awake.now(self.io);
                        st.decode_host_sample_ms += @as(f64, @floatFromInt(t_step_host_start.durationTo(now).nanoseconds)) / 1e6;
                        break :blk now;
                    } else undefined;
                    const cache_opt: ?[][]f32 = if (cpu_mlp_cache_slices.len > 0) cpu_mlp_cache_slices else null;
                    self.forwardStepObservedWithMlpReuse(total_prompt_len + step, &rope, &kv, &scratch, observer, opts.ablation, mrs_ptr, cache_opt, @intCast(step), eos_seen);
                    if (timings) |st| {
                        const now = std.Io.Clock.awake.now(self.io);
                        st.decode_gpu_ms += @as(f64, @floatFromInt(t_gpu_start.durationTo(now).nanoseconds)) / 1e6;
                        st.gpu_steps += 1;
                    }
                }
            } else if (timings) |st| {
                const now = std.Io.Clock.awake.now(self.io);
                st.decode_host_sample_ms += @as(f64, @floatFromInt(t_step_host_start.durationTo(now).nanoseconds)) / 1e6;
            }
        }
        const t_dac_start: std.Io.Timestamp = if (timings != null) std.Io.Clock.awake.now(self.io) else undefined;

        // 3. Remove delay pattern shift and keep only frames where all 8 codebooks are in 0..1023
        // (matching `revert_delay_pattern` in `higgs_max_engine.py:151` — prevents EOC/BOC tail pop).
        const max_frames_out: usize = if (raw_codes.items.len >= NUM_CODEBOOKS)
            raw_codes.items.len - (NUM_CODEBOOKS - 1)
        else
            0;

        var aligned_list: std.ArrayList([NUM_CODEBOOKS]u32) = .empty;
        defer aligned_list.deinit(allocator);
        try aligned_list.ensureTotalCapacity(allocator, max_frames_out);

        for (0..max_frames_out) |f| {
            var frame: [NUM_CODEBOOKS]u32 = undefined;
            var all_valid = true;
            for (0..NUM_CODEBOOKS) |cb| {
                const raw = raw_codes.items[f + cb][cb];
                if (raw > MAX_ACOUSTIC_CODE) {
                    all_valid = false;
                    break;
                }
                frame[cb] = raw;
            }
            if (all_valid) {
                aligned_list.appendAssumeCapacity(frame);
            }
        }
        const n_frames = aligned_list.items.len;

        if (observer) |obs| {
            if (obs.skip_dac) {
                if (timings) |st| {
                    const now = std.Io.Clock.awake.now(self.io);
                    st.total_ms = @as(f64, @floatFromInt(t_total_start.durationTo(now).nanoseconds)) / 1e6;
                    st.n_frames = n_frames;
                }
                return .{
                    .pcm = &.{},
                    .sample_rate = dac_decoder.SAMPLE_RATE,
                    .n_frames = n_frames,
                };
            }
        }

        // 4. Decode audio tokens to 24kHz PCM via BosonDacDecoder
        const pcm = try self.dac.decode(allocator, aligned_list.items);

        // Apply 5 ms linear fade-in / fade-out (120 samples @ 24 kHz) to eliminate edge pops.
        const fade_samples: usize = @min(120, pcm.len / 2);
        for (0..fade_samples) |i| {
            const gain = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(fade_samples));
            pcm[i] *= gain;
            pcm[pcm.len - 1 - i] *= gain;
        }

        if (timings) |st| {
            const now = std.Io.Clock.awake.now(self.io);
            st.dac_decode_ms = @as(f64, @floatFromInt(t_dac_start.durationTo(now).nanoseconds)) / 1e6;
            st.total_ms = @as(f64, @floatFromInt(t_total_start.durationTo(now).nanoseconds)) / 1e6;
            st.n_frames = n_frames;
        }

        return .{
            .pcm = pcm,
            .sample_rate = dac_decoder.SAMPLE_RATE,
            .n_frames = n_frames,
        };
    }

    /// Batched synthesis (`B = 1..4` per GPU chunk): shares 1 weight read across all tracks in a chunk
    /// on Apple Metal GPU. Falls back to sequential `synthesize` when `!opts.use_gpu` or Metal is unsupported.
    pub fn synthesizeBatch(
        self: *HiggsTtsV3,
        allocator: std.mem.Allocator,
        texts: []const []const u8,
        opts: SynthesizeOptions,
    ) ![]SynthesizeResult {
        try opts.ablation.validate(self.layers.len);
        try opts.mlp_reuse.validate(self.layers.len);
        try higgs_tts_ablation.validateVoiceCacheOptions(opts.ablation, opts.fresh_only, opts.voice_cache_path);
        if (texts.len == 0) return allocator.alloc(SynthesizeResult, 0);

        const results = try allocator.alloc(SynthesizeResult, texts.len);
        var done_count: usize = 0;
        errdefer {
            for (0..done_count) |i| results[i].deinit(allocator);
            allocator.free(results);
        }

        if (texts.len == 1 or !opts.use_gpu or !self.allLayersMetalSupported()) {
            for (texts, 0..) |text, i| {
                var item_opts = opts;
                item_opts.seed = opts.seed +% @as(u64, i);
                results[i] = try self.synthesize(allocator, text, item_opts);
                done_count += 1;
            }
            return results;
        }

        const batch_limit = autoBatchLimit();
        var offset: usize = 0;
        while (offset < texts.len) {
            const chunk_len = @min(batch_limit, texts.len - offset);
            if (chunk_len == 1) {
                var item_opts = opts;
                item_opts.seed = opts.seed +% @as(u64, offset);
                results[offset] = try self.synthesize(allocator, texts[offset], item_opts);
                done_count += 1;
            } else {
                var chunk_opts = opts;
                chunk_opts.seed = opts.seed +% @as(u64, offset);
                try self.synthesizeBatchChunkGpu(allocator, texts[offset .. offset + chunk_len], chunk_opts, results[offset .. offset + chunk_len]);
                done_count += chunk_len;
            }
            offset += chunk_len;
        }

        return results;
    }

    fn synthesizeBatchChunkGpu(
        self: *HiggsTtsV3,
        allocator: std.mem.Allocator,
        texts: []const []const u8,
        opts: SynthesizeOptions,
        out_results: []SynthesizeResult,
    ) !void {
        const B = texts.len;
        std.debug.assert(B >= 2 and B <= MAX_BATCH);

        try opts.ablation.validate(self.layers.len);
        try opts.mlp_reuse.validate(self.layers.len);
        try higgs_tts_ablation.validateVoiceCacheOptions(opts.ablation, opts.fresh_only, opts.voice_cache_path);

        const timings = opts.stage_timings;
        const t_total_start: std.Io.Timestamp = if (timings != null) std.Io.Clock.awake.now(self.io) else undefined;
        if (timings) |st| st.* = .{};

        const mid_gate_bits: u32 = if (self.layers.len > 4)
            self.layers[4].gate_proj.bits
        else
            self.layers[0].gate_proj.bits;
        const model_bits: u32 = @as(u32, self.layers[0].q_proj.bits) | (mid_gate_bits << 8);
        const geom_hash = self.computeGeomHash();
        var cache_hit = false;
        var cached_prefix_len: usize = 0;
        const allow_vcache = !opts.fresh_only and !opts.ablation.isActive();

        if (allow_vcache) {
            if (opts.voice_cache_path) |cache_path| {
                if (VoicePrefixCache.readHeader(self.io, cache_path, model_bits, self.config, geom_hash)) |hdr| {
                    cache_hit = true;
                    cached_prefix_len = hdr.prefix_len;
                } else |err| switch (err) {
                    error.FileNotFound => {},
                    else => return err,
                }
            }
        }

        const use_ref = (!cache_hit) and (opts.ref_text != null and opts.ref_codes != null and opts.ref_codes.?.len > 0);
        const ref_already_delayed = if (use_ref) (opts.ref_codes.?[0][1] == BOC_ID) else false;

        var prefix_tokens: []u32 = &.{};
        defer if (prefix_tokens.len > 0) allocator.free(prefix_tokens);

        var ref_delayed_len: usize = 0;
        if (use_ref) {
            const prefix_str = try std.fmt.allocPrint(
                allocator,
                "<|tts|><|ref_text|>{s}<|ref_audio|>",
                .{opts.ref_text.?},
            );
            defer allocator.free(prefix_str);
            prefix_tokens = try self.tokenizer.encode(allocator, prefix_str);
            ref_delayed_len = if (ref_already_delayed)
                opts.ref_codes.?.len
            else
                opts.ref_codes.?.len + NUM_CODEBOOKS;
        }

        var suffix_tokens: [MAX_BATCH][]u32 = @splat(&.{});
        defer for (0..B) |b| {
            if (suffix_tokens[b].len > 0) allocator.free(suffix_tokens[b]);
        };

        const prefix_len = if (cache_hit) cached_prefix_len else (prefix_tokens.len + ref_delayed_len);
        var prompt_lens: [MAX_BATCH]usize = @splat(0);
        var max_prompt_len: usize = 0;

        for (0..B) |b| {
            const suffix_str = if (cache_hit or use_ref)
                try std.fmt.allocPrint(allocator, "<|text|>{s}<|audio|>", .{texts[b]})
            else
                try std.fmt.allocPrint(allocator, "<|tts|><|text|>{s}<|audio|>", .{texts[b]});
            defer allocator.free(suffix_str);
            suffix_tokens[b] = try self.tokenizer.encode(allocator, suffix_str);
            if (suffix_tokens[b].len == 0) return error.EmptyPrompt;
            prompt_lens[b] = prefix_len + suffix_tokens[b].len;
            if (prompt_lens[b] == 0) return error.EmptyPrompt;
            if (prompt_lens[b] > max_prompt_len) max_prompt_len = prompt_lens[b];
        }

        const max_decode_steps = opts.max_frames + NUM_CODEBOOKS;
        const max_seq = max_prompt_len + max_decode_steps + 1;

        var rope = try conformer.RopeTable.init(allocator, max_seq, self.config.head_dim, self.config.rope_theta);
        defer rope.deinit(allocator);

        const mctx = try self.getOrInitMetalCtx();
        var gpu = try MetalBatchRuntime.initWithCtx(mctx, self, &rope, max_seq, B, opts.mlp_reuse.isActive());
        defer gpu.deinit();

        var scratch = try ScratchBuffers.initWithMaxIntermediate(allocator, self.config, self.max_intermediate_size, max_seq);
        defer scratch.deinit(allocator);

        var batch_scratch = try PrefillBatchScratch.init(allocator, self.config, self.max_intermediate_size);
        defer batch_scratch.deinit(allocator);

        self.pool.beginBurst();
        defer self.pool.endBurst();

        const hidden_size = self.config.hidden_size;

        // 1. Load or prefill shared voice prefix once into slot 0, then copy to slots 1..B-1
        var kv0 = KvCache.initFromSlices(gpu.kvKSlot(0), gpu.kvVSlot(0), self.config, max_seq);
        if (cache_hit) {
            try VoicePrefixCache.loadIntoKv(self.io, opts.voice_cache_path.?, &kv0, prefix_len);
        } else if (use_ref) {
            var pos: usize = 0;
            while (pos < prefix_len) {
                const chunk = @min(PREFILL_CHUNK, prefix_len - pos);
                for (0..chunk) |c_idx| {
                    const g_idx = pos + c_idx;
                    const dst = batch_scratch.hidden_batch[c_idx * hidden_size ..][0..hidden_size];
                    if (g_idx < prefix_tokens.len) {
                        self.embed_tokens.lookupRow(@as(usize, prefix_tokens[g_idx]), dst);
                    } else {
                        const rc = opts.ref_codes.?;
                        const t = g_idx - prefix_tokens.len;
                        if (ref_already_delayed) {
                            self.accumulateAudioFeedback(rc[t], dst);
                        } else {
                            var delayed_frame: [NUM_CODEBOOKS]u32 = undefined;
                            for (0..NUM_CODEBOOKS) |cb| {
                                if (t < cb) {
                                    delayed_frame[cb] = BOC_ID;
                                } else if (t - cb < rc.len) {
                                    delayed_frame[cb] = rc[t - cb][cb];
                                } else {
                                    delayed_frame[cb] = EOC_ID;
                                }
                            }
                            self.accumulateAudioFeedback(delayed_frame, dst);
                        }
                    }
                }
                self.forwardPrefillBatch(pos, chunk, &rope, &kv0, &batch_scratch, scratch.scores, opts.ablation);
                pos += chunk;
            }
            if (allow_vcache) {
                if (opts.voice_cache_path) |cache_path| {
                    try VoicePrefixCache.saveFromKv(self.io, cache_path, model_bits, geom_hash, &kv0, prefix_len);
                }
            }
        }

        if (prefix_len > 0) {
            const copy_elems = prefix_len * self.config.head_dim;
            for (1..B) |b| {
                var kv_b = KvCache.initFromSlices(gpu.kvKSlot(b), gpu.kvVSlot(b), self.config, max_seq);
                for (0..self.config.n_layers) |l| {
                    for (0..self.config.n_kv_heads) |kvh| {
                        const src_k = kv0.kAt(l, kvh, 0)[0..copy_elems];
                        const dst_k = kv_b.kAt(l, kvh, 0)[0..copy_elems];
                        @memcpy(dst_k, src_k);
                        const src_v = kv0.vAt(l, kvh, 0)[0..copy_elems];
                        const dst_v = kv_b.vAt(l, kvh, 0)[0..copy_elems];
                        @memcpy(dst_v, src_v);
                    }
                }
            }
        }
        const t_vcache_end: std.Io.Timestamp = if (timings) |st| blk: {
            const now = std.Io.Clock.awake.now(self.io);
            st.vcache_load_ms = @as(f64, @floatFromInt(t_total_start.durationTo(now).nanoseconds)) / 1e6;
            break :blk now;
        } else undefined;

        // 2. Lockstep batched GPU suffix prefill across all B tracks
        var max_suf_len: usize = 0;
        for (0..B) |b| {
            if (suffix_tokens[b].len > max_suf_len) max_suf_len = suffix_tokens[b].len;
        }

        const step0_logits = try allocator.alloc(f32, B * gpu.logits_len);
        defer allocator.free(step0_logits);

        for (0..max_suf_len) |t| {
            var pos_arr: [MAX_BATCH]u32 = @splat(0);
            for (0..B) |b| {
                const s_idx = @min(t, suffix_tokens[b].len - 1);
                self.embed_tokens.lookupRow(@as(usize, suffix_tokens[b][s_idx]), gpu.hiddenSlot(b));
                pos_arr[b] = @intCast(prefix_len + s_idx);
            }
            try self.forwardStepAndAudioHeadBatchGpu(pos_arr, &gpu, opts.ablation, null, 0, @splat(false), @splat(false));
            for (0..B) |b| {
                if (t == suffix_tokens[b].len - 1) {
                    @memcpy(step0_logits[b * gpu.logits_len ..][0..gpu.logits_len], gpu.logitsSlot(b));
                }
            }
        }
        for (0..B) |b| {
            @memcpy(gpu.logitsSlot(b), step0_logits[b * gpu.logits_len ..][0..gpu.logits_len]);
        }
        if (timings) |st| {
            const now = std.Io.Clock.awake.now(self.io);
            st.suffix_prefill_ms = @as(f64, @floatFromInt(t_vcache_end.durationTo(now).nanoseconds)) / 1e6;
        }

        // 3. Unified batched autoregressive decode loop
        var prngs: [MAX_BATCH]std.Random.DefaultPrng = undefined;
        var raw_codes: [MAX_BATCH]std.ArrayList([NUM_CODEBOOKS]u32) = @splat(.empty);
        defer for (0..B) |b| raw_codes[b].deinit(allocator);

        for (0..B) |b| {
            prngs[b] = std.Random.DefaultPrng.init(opts.seed +% @as(u64, b));
            try raw_codes[b].ensureTotalCapacity(allocator, max_decode_steps);
        }

        var eos_seen: [MAX_BATCH]bool = @splat(false);
        var tail_steps_left: [MAX_BATCH]usize = @splat(0);
        var finished: [MAX_BATCH]bool = @splat(false);
        var cur_codes: [MAX_BATCH][NUM_CODEBOOKS]u32 = undefined;

        const mlp_reuse_active = opts.mlp_reuse.isActive();
        var mlp_reuse_state = higgs_tts_mlp_reuse.MlpReuseState.init(opts.mlp_reuse);
        mlp_reuse_state.setPrefill(false);

        for (0..max_decode_steps) |step| {
            mlp_reuse_state.setStep(@intCast(step));
            const t_step_host_start: std.Io.Timestamp = if (timings != null) std.Io.Clock.awake.now(self.io) else undefined;
            var all_finished = true;
            for (0..B) |b| {
                if (finished[b]) continue;
                all_finished = false;

                const rng = prngs[b].random();
                const step_logits = gpu.logitsSlot(b);

                var c: [NUM_CODEBOOKS]u32 = undefined;
                for (0..NUM_CODEBOOKS) |cb| {
                    if (eos_seen[b]) {
                        const lock_until = NUM_CODEBOOKS - tail_steps_left[b];
                        if (cb < lock_until) {
                            c[cb] = EOC_ID;
                        } else {
                            const cb_logits = step_logits[cb * AUDIO_VOCAB_SIZE ..][0..AUDIO_VOCAB_SIZE];
                            cb_logits[BOC_ID] = -std.math.inf(f32);
                            cb_logits[EOC_ID] = -std.math.inf(f32);
                            c[cb] = sampleCodebook(cb_logits, opts.temperature, opts.top_k, rng);
                        }
                    } else if (step < cb) {
                        c[cb] = BOC_ID;
                    } else {
                        const cb_logits = step_logits[cb * AUDIO_VOCAB_SIZE ..][0..AUDIO_VOCAB_SIZE];
                        cb_logits[BOC_ID] = -std.math.inf(f32);
                        if (cb > 0) cb_logits[EOC_ID] = -std.math.inf(f32);
                        c[cb] = sampleCodebook(cb_logits, opts.temperature, opts.top_k, rng);
                    }
                }

                cur_codes[b] = c;
                try raw_codes[b].append(allocator, c);

                if (!eos_seen[b]) {
                    if (c[0] == EOC_ID or step + 1 >= opts.max_frames) {
                        eos_seen[b] = true;
                        tail_steps_left[b] = NUM_CODEBOOKS - 1;
                    }
                } else {
                    if (tail_steps_left[b] == 0) {
                        finished[b] = true;
                    } else {
                        tail_steps_left[b] -= 1;
                    }
                }
            }

            // Re-check if all tracks finished on this step
            all_finished = true;
            for (0..B) |b| {
                if (!finished[b]) {
                    all_finished = false;
                    break;
                }
            }
            if (all_finished) {
                if (timings) |st| {
                    const now = std.Io.Clock.awake.now(self.io);
                    st.decode_host_sample_ms += @as(f64, @floatFromInt(t_step_host_start.durationTo(now).nanoseconds)) / 1e6;
                }
                break;
            }

            if (step + 1 < max_decode_steps) {
                var pos_arr: [MAX_BATCH]u32 = @splat(0);
                for (0..B) |b| {
                    if (!finished[b]) {
                        self.accumulateAudioFeedback(cur_codes[b], gpu.hiddenSlot(b));
                        pos_arr[b] = @intCast(prompt_lens[b] + step);
                    } else {
                        pos_arr[b] = @intCast(prompt_lens[b]);
                    }
                }
                const t_gpu_start: std.Io.Timestamp = if (timings) |st| blk: {
                    const now = std.Io.Clock.awake.now(self.io);
                    st.decode_host_sample_ms += @as(f64, @floatFromInt(t_step_host_start.durationTo(now).nanoseconds)) / 1e6;
                    break :blk now;
                } else undefined;
                const mrs_ptr: ?*higgs_tts_mlp_reuse.MlpReuseState = if (mlp_reuse_active) &mlp_reuse_state else null;
                try self.forwardStepAndAudioHeadBatchGpu(pos_arr, &gpu, opts.ablation, mrs_ptr, @intCast(step), eos_seen, finished);
                if (timings) |st| {
                    const now = std.Io.Clock.awake.now(self.io);
                    st.decode_gpu_ms += @as(f64, @floatFromInt(t_gpu_start.durationTo(now).nanoseconds)) / 1e6;
                    st.gpu_steps += 1;
                }
            } else if (timings) |st| {
                const now = std.Io.Clock.awake.now(self.io);
                st.decode_host_sample_ms += @as(f64, @floatFromInt(t_step_host_start.durationTo(now).nanoseconds)) / 1e6;
            }
        }
        const t_dac_start: std.Io.Timestamp = if (timings != null) std.Io.Clock.awake.now(self.io) else undefined;

        // 4. Revert delay pattern + parallel DAC decode + 5 ms fade-in/out per track
        const DacDecodeCtx = struct {
            dac: *const dac_decoder.DacDecoder,
            allocator: std.mem.Allocator,
            raw_codes: *const [MAX_BATCH]std.ArrayList([NUM_CODEBOOKS]u32),
            B: usize,
            next_track: std.atomic.Value(usize),
            track_pcm: [MAX_BATCH]?[]f32,
            track_n_frames: [MAX_BATCH]usize,
            track_err: [MAX_BATCH]?anyerror,
        };

        const dacDecodeWorker = struct {
            fn run(ctx_ptr: *const anyopaque, _: usize, _: usize) void {
                const ctx: *DacDecodeCtx = @constCast(@ptrCast(@alignCast(ctx_ptr)));
                while (true) {
                    const b = ctx.next_track.fetchAdd(1, .monotonic);
                    if (b >= ctx.B) break;

                    const raw = ctx.raw_codes[b].items;
                    const max_frames_out: usize = if (raw.len >= NUM_CODEBOOKS)
                        raw.len - (NUM_CODEBOOKS - 1)
                    else
                        0;

                    var aligned_list: std.ArrayList([NUM_CODEBOOKS]u32) = .empty;
                    defer aligned_list.deinit(ctx.allocator);
                    aligned_list.ensureTotalCapacity(ctx.allocator, max_frames_out) catch |err| {
                        ctx.track_err[b] = err;
                        continue;
                    };

                    for (0..max_frames_out) |f| {
                        var frame: [NUM_CODEBOOKS]u32 = undefined;
                        var all_valid = true;
                        for (0..NUM_CODEBOOKS) |cb| {
                            const code = raw[f + cb][cb];
                            if (code > MAX_ACOUSTIC_CODE) {
                                all_valid = false;
                                break;
                            }
                            frame[cb] = code;
                        }
                        if (all_valid) {
                            aligned_list.appendAssumeCapacity(frame);
                        }
                    }

                    const n_frames = aligned_list.items.len;
                    const pcm = ctx.dac.decode(ctx.allocator, aligned_list.items) catch |err| {
                        ctx.track_err[b] = err;
                        continue;
                    };

                    const fade_samples: usize = @min(120, pcm.len / 2);
                    for (0..fade_samples) |i| {
                        const gain = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(fade_samples));
                        pcm[i] *= gain;
                        pcm[pcm.len - 1 - i] *= gain;
                    }

                    ctx.track_pcm[b] = pcm;
                    ctx.track_n_frames[b] = n_frames;
                }
            }
        }.run;

        var dac_ctx = DacDecodeCtx{
            .dac = &self.dac,
            .allocator = allocator,
            .raw_codes = &raw_codes,
            .B = B,
            .next_track = .init(0),
            .track_pcm = @splat(null),
            .track_n_frames = @splat(0),
            .track_err = @splat(null),
        };
        self.pool.dispatch(dacDecodeWorker, &dac_ctx);

        var first_err: ?anyerror = null;
        for (0..B) |b| {
            if (dac_ctx.track_err[b]) |err| {
                if (first_err == null) first_err = err;
            }
        }
        if (first_err) |err| {
            for (0..B) |b| {
                if (dac_ctx.track_pcm[b]) |pcm| allocator.free(pcm);
            }
            return err;
        }

        var total_frames: usize = 0;
        for (0..B) |b| {
            out_results[b] = .{
                .pcm = dac_ctx.track_pcm[b].?,
                .sample_rate = dac_decoder.SAMPLE_RATE,
                .n_frames = dac_ctx.track_n_frames[b],
            };
            total_frames += dac_ctx.track_n_frames[b];
        }
        if (timings) |st| {
            const now = std.Io.Clock.awake.now(self.io);
            st.dac_decode_ms = @as(f64, @floatFromInt(t_dac_start.durationTo(now).nanoseconds)) / 1e6;
            st.total_ms = @as(f64, @floatFromInt(t_total_start.durationTo(now).nanoseconds)) / 1e6;
            st.n_frames = total_frames;
        }
    }
};

inline fn loadBf16x8(ptr: [*]align(1) const u16) @Vector(8, f32) {
    const raw: @Vector(8, u16) = ptr[0..8].*;
    const shifted: @Vector(8, u32) = @as(@Vector(8, u32), raw) << @splat(16);
    return @bitCast(shifted);
}

inline fn dotF32F16(a: []const f32, b: []const f16) f32 {
    const V8f32 = @Vector(8, f32);
    const V8f16 = @Vector(8, f16);
    var acc0: V8f32 = @splat(0.0);
    var acc1: V8f32 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) {
        const a0: V8f32 = a[i..][0..8].*;
        const b0_h: V8f16 = b[i..][0..8].*;
        const b0: V8f32 = @floatCast(b0_h);
        acc0 = @mulAdd(V8f32, a0, b0, acc0);

        const a1: V8f32 = a[i + 8 ..][0..8].*;
        const b1_h: V8f16 = b[i + 8 ..][0..8].*;
        const b1: V8f32 = @floatCast(b1_h);
        acc1 = @mulAdd(V8f32, a1, b1, acc1);
    }
    while (i + 8 <= a.len) : (i += 8) {
        const a0: V8f32 = a[i..][0..8].*;
        const b0_h: V8f16 = b[i..][0..8].*;
        const b0: V8f32 = @floatCast(b0_h);
        acc0 = @mulAdd(V8f32, a0, b0, acc0);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) {
        sum += a[i] * @as(f32, @floatCast(b[i]));
    }
    return sum;
}

fn addInPlace(dst: []f32, src: []const f32) void {
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const a: V8 = dst[i..][0..8].*;
        const b: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = a + b;
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i];
}

fn mulInPlace(dst: []f32, src: []const f32) void {
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const a: V8 = dst[i..][0..8].*;
        const b: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = a * b;
    }
    while (i < dst.len) : (i += 1) dst[i] *= src[i];
}

const ScoredToken = struct {
    id: u32,
    val: f32,
};

fn sampleCodebook(logits: []const f32, temperature: f32, top_k: usize, rng: std.Random) u32 {
    if (temperature <= 0.0) {
        var best_id: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, idx| {
            if (v > best_val) {
                best_val = v;
                best_id = @intCast(idx);
            }
        }
        return best_id;
    }

    var items: [AUDIO_VOCAB_SIZE]ScoredToken = undefined;
    const inv_temp: f32 = 1.0 / temperature;
    for (logits, 0..) |v, idx| {
        items[idx] = .{ .id = @intCast(idx), .val = v * inv_temp };
    }

    const k: usize = if (top_k > 0 and top_k < logits.len) top_k else logits.len;
    if (k < logits.len) {
        std.mem.sort(ScoredToken, items[0..logits.len], {}, struct {
            fn greaterThan(_: void, a: ScoredToken, b: ScoredToken) bool {
                return a.val > b.val;
            }
        }.greaterThan);
    }

    const candidates = items[0..k];
    var max_v: f32 = -std.math.inf(f32);
    for (candidates) |it| {
        if (it.val > max_v) max_v = it.val;
    }

    var sum_exp: f32 = 0.0;
    for (candidates) |*it| {
        const p = @exp(it.val - max_v);
        it.val = p;
        sum_exp += p;
    }

    const r = rng.float(f32) * sum_exp;
    var cdf: f32 = 0.0;
    for (candidates) |it| {
        cdf += it.val;
        if (r <= cdf) return it.id;
    }
    return candidates[k - 1].id;
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    return @truncate(bits >> 16);
}

test "higgs_tts_v3: MlxAffineLinear 8-bit SIMD matVecParallel vs scalar dequantMlxAffine8BitRow" {
    const alloc = std.testing.allocator;
    const rows: usize = 66;
    const cols: usize = 128;
    const group_size: usize = 64;
    const n_groups = cols / group_size;
    const packed_cols = cols / 4;

    const weights = try alloc.alloc(u32, rows * packed_cols);
    defer alloc.free(weights);
    const scales = try alloc.alloc(u16, rows * n_groups);
    defer alloc.free(scales);
    const biases = try alloc.alloc(u16, rows * n_groups);
    defer alloc.free(biases);
    const x = try alloc.alloc(f32, cols);
    defer alloc.free(x);
    const out_simd = try alloc.alloc(f32, rows);
    defer alloc.free(out_simd);
    const deq_row = try alloc.alloc(f32, cols);
    defer alloc.free(deq_row);

    var prng = std.Random.DefaultPrng.init(12345);
    const rng = prng.random();

    for (weights) |*w| w.* = rng.int(u32);
    for (scales) |*s| s.* = f32ToBf16((rng.float(f32) - 0.5) * 0.005);
    for (biases) |*b| b.* = f32ToBf16((rng.float(f32) - 0.5) * 0.01);
    for (x) |*xv| xv.* = (rng.float(f32) - 0.5) * 1.0;

    const linear = MlxAffineLinear{
        .weight_u32 = weights.ptr,
        .scales_bf16 = scales.ptr,
        .biases_bf16 = biases.ptr,
        .rows = rows,
        .cols = cols,
        .bits = 8,
        .group_size = group_size,
    };

    var r: usize = 0;
    while (r + 4 <= rows) : (r += 4) {
        linear.dot4Rows(r, x, out_simd[r..][0..4]);
    }
    while (r < rows) : (r += 1) {
        out_simd[r] = linear.dotRow(r, x);
    }

    var max_diff: f32 = 0.0;
    for (0..rows) |row| {
        linear.lookupRow(row, deq_row);
        var ref_sum: f32 = 0.0;
        for (0..cols) |c| {
            ref_sum += deq_row[c] * x[c];
        }
        const diff = @abs(out_simd[row] - ref_sum);
        if (diff > max_diff) max_diff = diff;
    }

    try std.testing.expect(max_diff < 1e-5);
}

test "higgs_tts_v3: MlxAffineLinear 4-bit SIMD dot4Rows vs scalar reference" {
    const alloc = std.testing.allocator;
    const rows: usize = 66;
    const cols: usize = 128;
    const group_size: usize = 64;
    const n_groups = cols / group_size;
    const packed_cols = cols / 8;

    const weights = try alloc.alloc(u32, rows * packed_cols);
    defer alloc.free(weights);
    const scales = try alloc.alloc(u16, rows * n_groups);
    defer alloc.free(scales);
    const biases = try alloc.alloc(u16, rows * n_groups);
    defer alloc.free(biases);
    const x = try alloc.alloc(f32, cols);
    defer alloc.free(x);
    const out_simd = try alloc.alloc(f32, rows);
    defer alloc.free(out_simd);
    const deq_row = try alloc.alloc(f32, cols);
    defer alloc.free(deq_row);

    var prng = std.Random.DefaultPrng.init(67890);
    const rng = prng.random();

    for (weights) |*w| w.* = rng.int(u32);
    for (scales) |*s| s.* = f32ToBf16((rng.float(f32) - 0.5) * 0.05);
    for (biases) |*b| b.* = f32ToBf16((rng.float(f32) - 0.5) * 0.1);
    for (x) |*xv| xv.* = (rng.float(f32) - 0.5) * 1.0;

    const linear = MlxAffineLinear{
        .weight_u32 = weights.ptr,
        .scales_bf16 = scales.ptr,
        .biases_bf16 = biases.ptr,
        .rows = rows,
        .cols = cols,
        .bits = 4,
        .group_size = group_size,
    };

    var r: usize = 0;
    while (r + 4 <= rows) : (r += 4) {
        linear.dot4Rows(r, x, out_simd[r..][0..4]);
    }
    while (r < rows) : (r += 1) {
        out_simd[r] = linear.dotRow(r, x);
    }

    var max_diff: f32 = 0.0;
    for (0..rows) |row| {
        linear.lookupRow(row, deq_row);
        var ref_sum: f32 = 0.0;
        for (0..n_groups) |g| {
            const scale = safetensors.bf16ToF32(scales[row * n_groups + g]);
            const bias = safetensors.bf16ToF32(biases[row * n_groups + g]);
            const g_start = g * group_size;
            for (0..group_size) |k| {
                const c = g_start + k;
                const word = weights[row * packed_cols + c / 8];
                const shift: u5 = @intCast((c % 8) * 4);
                const nibble: f32 = @floatFromInt((word >> shift) & 0xF);
                const w_val = nibble * scale + bias;
                try std.testing.expectApproxEqAbs(w_val, deq_row[c], 1e-6);
                ref_sum += w_val * x[c];
            }
        }
        const diff = @abs(out_simd[row] - ref_sum);
        if (diff > max_diff) max_diff = diff;
    }

    try std.testing.expect(max_diff < 1e-5);
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    return dot / (@sqrt(na) * @sqrt(nb));
}

test "higgs_tts_v3: MlxAffineLinear quantized i8 sdot vs f32 reference (1/2/3/4/6/8-bit) and matMulBatch" {
    const alloc = std.testing.allocator;
    const rows: usize = 66;
    const cols: usize = 256;
    const group_size: usize = 64;
    const n_groups = cols / group_size;
    const B: usize = 4;

    const pool = try alloc.create(kernels.ThreadPool);
    defer alloc.destroy(pool);
    try pool.init(std.testing.io, 2);
    defer pool.deinit();

    inline for ([_]u8{ 1, 2, 3, 4, 6, 8 }) |bits| {
        const packed_cols = (cols * bits) / 32;
        const weights = try alloc.alloc(u32, rows * packed_cols);
        defer alloc.free(weights);
        const scales = try alloc.alloc(u16, rows * n_groups);
        defer alloc.free(scales);
        const biases = try alloc.alloc(u16, rows * n_groups);
        defer alloc.free(biases);

        const x_batch = try alloc.alloc(f32, B * cols);
        defer alloc.free(x_batch);
        const out_ref = try alloc.alloc(f32, rows);
        defer alloc.free(out_ref);
        const out_vec = try alloc.alloc(f32, B * rows);
        defer alloc.free(out_vec);
        const out_batch = try alloc.alloc(f32, B * rows);
        defer alloc.free(out_batch);
        const x_quant = try alloc.alloc(QuantizedGroup64, B * n_groups);
        defer alloc.free(x_quant);

        var prng = std.Random.DefaultPrng.init(10000 + @as(u64, bits) * 1111);
        const rng = prng.random();

        for (weights) |*w| w.* = rng.int(u32);
        for (scales) |*s| s.* = f32ToBf16((rng.float(f32) - 0.5) * 0.02);
        for (biases) |*b| b.* = f32ToBf16((rng.float(f32) - 0.5) * 0.05);
        for (x_batch) |*xv| xv.* = (rng.float(f32) - 0.5) * 2.0;

        const linear = MlxAffineLinear{
            .weight_u32 = weights.ptr,
            .scales_bf16 = scales.ptr,
            .biases_bf16 = biases.ptr,
            .rows = rows,
            .cols = cols,
            .bits = bits,
            .group_size = group_size,
        };

        // 1. Compare matVecParallel (quantized i8 sdot) vs f32 dotRow reference
        for (0..B) |b| {
            const x_b = x_batch[b * cols ..][0..cols];
            const y_b = out_vec[b * rows ..][0..rows];
            linear.matVecParallel(pool, x_b, y_b);

            if (b == 0) {
                for (0..rows) |r| {
                    out_ref[r] = linear.dotRow(r, x_b);
                }
                const cos = cosineSim(y_b, out_ref);
                try std.testing.expect(cos >= 0.9995);
            }
        }

        // 2. Compare matMulBatch (B=4) vs 4x matVecParallel
        linear.matMulBatch(pool, x_batch, out_batch, B, x_quant);
        var max_diff: f32 = 0.0;
        for (out_batch, out_vec) |ob, ov| {
            const d = @abs(ob - ov);
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff < 1e-4);
    }
}

test "higgs_tts_v3: VoicePrefixCache save/load roundtrip and bits validation" {
    const alloc = std.testing.allocator;
    const cfg = HiggsV3Config{
        .n_layers = 2,
        .n_kv_heads = 2,
        .head_dim = 16,
    };
    const max_seq: usize = 8;
    const prefix_len: usize = 5;

    const full_geom = VoicePrefixCache.computeGeomHash(cfg, &.{ 9728, 9728 });
    const pruned_geom = VoicePrefixCache.computeGeomHash(cfg, &.{ 9728, 7680 });
    try std.testing.expect(full_geom != pruned_geom);

    var kv_src = try KvCache.init(alloc, cfg, max_seq);
    defer kv_src.deinit(alloc);
    for (kv_src.k, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 97)) - 48);
    for (kv_src.v, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast((i * 3) % 89)) - 44);

    const cache_path = "/tmp/z_infer_test_voice_prefix_cache.vcache";
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, cache_path) catch {};

    try VoicePrefixCache.saveFromKv(std.testing.io, cache_path, 6, full_geom, &kv_src, prefix_len);

    // Mismatched bits must fail closed
    try std.testing.expectError(
        error.InvalidVoiceCache,
        VoicePrefixCache.readHeader(std.testing.io, cache_path, 4, cfg, full_geom),
    );

    // Mismatched layer geometry (e.g. unpruned cache loaded into pruned model) must fail closed
    try std.testing.expectError(
        error.InvalidVoiceCache,
        VoicePrefixCache.readHeader(std.testing.io, cache_path, 6, cfg, pruned_geom),
    );

    const hdr = try VoicePrefixCache.readHeader(std.testing.io, cache_path, 6, cfg, full_geom);
    try std.testing.expectEqual(@as(u32, 6), hdr.bits);
    try std.testing.expectEqual(@as(u32, prefix_len), hdr.prefix_len);
    try std.testing.expectEqual(full_geom, hdr.geom_hash);

    var kv_dst = try KvCache.init(alloc, cfg, max_seq);
    defer kv_dst.deinit(alloc);
    @memset(kv_dst.k, 0);
    @memset(kv_dst.v, 0);

    try VoicePrefixCache.loadIntoKv(std.testing.io, cache_path, &kv_dst, prefix_len);

    for (0..cfg.n_layers) |l| {
        for (0..cfg.n_kv_heads) |kvh| {
            for (0..prefix_len) |p| {
                try std.testing.expectEqualSlices(f16, kv_src.kAt(l, kvh, p), kv_dst.kAt(l, kvh, p));
                try std.testing.expectEqualSlices(f16, kv_src.vAt(l, kvh, p), kv_dst.vAt(l, kvh, p));
            }
        }
    }

    // Legacy VERSION 1 cache must fail closed with error.InvalidVoiceCache
    const v1_path = "/tmp/z_infer_test_voice_prefix_cache_v1.vcache";
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, v1_path) catch {};
    {
        const f = try std.Io.Dir.cwd().createFile(std.testing.io, v1_path, .{ .truncate = true });
        defer f.close(std.testing.io);
        var v1_hdr: [32]u8 = undefined;
        @memcpy(v1_hdr[0..8], &VoicePrefixCache.MAGIC);
        std.mem.writeInt(u32, v1_hdr[8..12], 1, .little);
        std.mem.writeInt(u32, v1_hdr[12..16], 6, .little);
        std.mem.writeInt(u32, v1_hdr[16..20], @intCast(cfg.n_layers), .little);
        std.mem.writeInt(u32, v1_hdr[20..24], @intCast(cfg.n_kv_heads), .little);
        std.mem.writeInt(u32, v1_hdr[24..28], @intCast(cfg.head_dim), .little);
        std.mem.writeInt(u32, v1_hdr[28..32], @intCast(prefix_len), .little);
        try f.writePositionalAll(std.testing.io, &v1_hdr, 0);
    }
    try std.testing.expectError(
        error.InvalidVoiceCache,
        VoicePrefixCache.readHeader(std.testing.io, v1_path, 6, cfg, full_geom),
    );
}

test "higgs_tts_v3: initFromDir on real Higgs Audio v3 4B 6-bit checkpoint" {
    const model_dir = "/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-6bit";
    const model_path = model_dir ++ "/model.safetensors";

    // Skip gracefully if checkpoint is not present on disk
    const file = std.Io.Dir.cwd().openFile(std.testing.io, model_path, .{ .mode = .read_only }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    file.close(std.testing.io);

    var model = try HiggsTtsV3.initFromDir(std.testing.allocator, std.testing.io, model_dir, 4);
    defer model.deinit();

    try std.testing.expectEqual(@as(u8, 6), model.embed_tokens.bits);
    try std.testing.expectEqual(@as(usize, 36), model.layers.len);
    try std.testing.expectEqual(@as(u8, 6), model.layers[0].q_proj.bits);
    try std.testing.expectEqual(@as(usize, 2560), model.final_norm.len);
}

test "higgs_tts_v3: initFromDir on real Higgs Audio v3 4B 4-bit checkpoint" {
    const model_dir = "/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-4bit";
    const model_path = model_dir ++ "/model.safetensors";

    // Skip gracefully if checkpoint is not present on disk
    const file = std.Io.Dir.cwd().openFile(std.testing.io, model_path, .{ .mode = .read_only }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    file.close(std.testing.io);

    var model = try HiggsTtsV3.initFromDir(std.testing.allocator, std.testing.io, model_dir, 4);
    defer model.deinit();

    try std.testing.expectEqual(@as(u8, 4), model.embed_tokens.bits);
    try std.testing.expectEqual(@as(usize, 36), model.layers.len);
    try std.testing.expectEqual(@as(u8, 4), model.layers[0].q_proj.bits);
    try std.testing.expectEqual(@as(usize, 2560), model.final_norm.len);
}

test "higgs_tts_v3: initFromDir on real Higgs Audio v3 4B 8-bit checkpoint" {
    const model_dir = "/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-8bit";
    const model_path = model_dir ++ "/model.safetensors";

    // Skip gracefully if checkpoint is not present on disk
    const file = std.Io.Dir.cwd().openFile(std.testing.io, model_path, .{ .mode = .read_only }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    file.close(std.testing.io);

    var model = try HiggsTtsV3.initFromDir(std.testing.allocator, std.testing.io, model_dir, 4);
    defer model.deinit();

    try std.testing.expectEqual(@as(usize, 36), model.layers.len);
    try std.testing.expectEqual(@as(usize, 2560), model.final_norm.len);
}

test "higgs_tts_v3: forwardStepAndAudioHeadGpu parity vs CPU on real 4-bit checkpoint" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;

    const model_dir = "/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-4bit";
    const model_path = model_dir ++ "/model.safetensors";

    const file = std.Io.Dir.cwd().openFile(std.testing.io, model_path, .{ .mode = .read_only }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    file.close(std.testing.io);

    const alloc = std.testing.allocator;
    var model = try HiggsTtsV3.initFromDir(alloc, std.testing.io, model_dir, 4);
    defer model.deinit();

    const max_seq: usize = 8;
    var rope = try conformer.RopeTable.init(alloc, max_seq, model.config.head_dim, model.config.rope_theta);
    defer rope.deinit(alloc);

    var gpu = try MetalRuntime.init(alloc, &model, &rope, max_seq);
    defer gpu.deinit();

    var kv_cpu = try KvCache.init(alloc, model.config, max_seq);
    defer kv_cpu.deinit(alloc);
    @memset(kv_cpu.k, 0);
    @memset(kv_cpu.v, 0);
    @memset(gpu.kv_k_slice, 0);
    @memset(gpu.kv_v_slice, 0);

    var scratch = try ScratchBuffers.init(alloc, model.config, max_seq);
    defer scratch.deinit(alloc);

    // Run 2 consecutive steps (pos=0, pos=1) to verify KV cache write + multi-token GQA attention + audioHead
    const codes0 = [NUM_CODEBOOKS]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const codes1 = [NUM_CODEBOOKS]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };

    model.accumulateAudioFeedback(codes0, scratch.hidden);
    @memcpy(gpu.hidden_slice, scratch.hidden);
    model.forwardStep(0, &rope, &kv_cpu, &scratch);
    try model.forwardStepAndAudioHeadGpu(0, &gpu);

    model.accumulateAudioFeedback(codes1, scratch.hidden);
    @memcpy(gpu.hidden_slice, scratch.hidden);
    model.forwardStep(1, &rope, &kv_cpu, &scratch);
    kernels.rmsNorm(scratch.hidden, scratch.norm_buf, model.final_norm.ptr, model.config.rms_norm_eps);
    model.computeAudioLogits(scratch.norm_buf, scratch.logits);

    try model.forwardStepAndAudioHeadGpu(1, &gpu);

    const cos = cosineSim(gpu.logits_slice, scratch.logits);
    try std.testing.expect(cos >= 0.999);
}

test "higgs_tts_v3: forwardStepAndAudioHeadBatchGpu (B=2) parity vs single-stream on real 4-bit checkpoint" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;

    const model_dir = "/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-4bit";
    const model_path = model_dir ++ "/model.safetensors";

    const file = std.Io.Dir.cwd().openFile(std.testing.io, model_path, .{ .mode = .read_only }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    file.close(std.testing.io);

    const alloc = std.testing.allocator;
    var model = try HiggsTtsV3.initFromDir(alloc, std.testing.io, model_dir, 4);
    defer model.deinit();

    const max_seq: usize = 8;
    var rope = try conformer.RopeTable.init(alloc, max_seq, model.config.head_dim, model.config.rope_theta);
    defer rope.deinit(alloc);

    var gpu_batch = try MetalBatchRuntime.init(alloc, &model, &rope, max_seq, 2);
    defer gpu_batch.deinit();
    @memset(gpu_batch.kv_k_slice, 0);
    @memset(gpu_batch.kv_v_slice, 0);

    var gpu0 = try MetalRuntime.init(alloc, &model, &rope, max_seq);
    defer gpu0.deinit();
    @memset(gpu0.kv_k_slice, 0);
    @memset(gpu0.kv_v_slice, 0);

    var gpu1 = try MetalRuntime.init(alloc, &model, &rope, max_seq);
    defer gpu1.deinit();
    @memset(gpu1.kv_k_slice, 0);
    @memset(gpu1.kv_v_slice, 0);

    // Track 0 and Track 1 with distinct codes across 2 steps
    const t0_c0 = [NUM_CODEBOOKS]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const t0_c1 = [NUM_CODEBOOKS]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const t1_c0 = [NUM_CODEBOOKS]u32{ 100, 110, 120, 130, 140, 150, 160, 170 };
    const t1_c1 = [NUM_CODEBOOKS]u32{ 101, 112, 123, 134, 145, 156, 167, 178 };

    // Step 0
    model.accumulateAudioFeedback(t0_c0, gpu0.hidden_slice);
    model.accumulateAudioFeedback(t1_c0, gpu1.hidden_slice);
    @memcpy(gpu_batch.hiddenSlot(0), gpu0.hidden_slice);
    @memcpy(gpu_batch.hiddenSlot(1), gpu1.hidden_slice);

    try model.forwardStepAndAudioHeadGpu(0, &gpu0);
    try model.forwardStepAndAudioHeadGpu(0, &gpu1);
    try model.forwardStepAndAudioHeadBatchGpu(@splat(0), &gpu_batch, .{}, null, 0, @splat(false), @splat(false));

    // Step 1
    model.accumulateAudioFeedback(t0_c1, gpu0.hidden_slice);
    model.accumulateAudioFeedback(t1_c1, gpu1.hidden_slice);
    @memcpy(gpu_batch.hiddenSlot(0), gpu0.hidden_slice);
    @memcpy(gpu_batch.hiddenSlot(1), gpu1.hidden_slice);

    try model.forwardStepAndAudioHeadGpu(1, &gpu0);
    try model.forwardStepAndAudioHeadGpu(1, &gpu1);
    try model.forwardStepAndAudioHeadBatchGpu(.{ 1, 1, 0, 0, 0, 0, 0, 0 }, &gpu_batch, .{}, null, 1, @splat(false), @splat(false));

    const cos0 = cosineSim(gpu_batch.logitsSlot(0), gpu0.logits_slice);
    const cos1 = cosineSim(gpu_batch.logitsSlot(1), gpu1.logits_slice);
    try std.testing.expect(cos0 >= 0.999);
    try std.testing.expect(cos1 >= 0.999);
}

const TestSynthLinear = struct {
    weights: []u32,
    scales: []u16,
    biases: []u16,
    lin: MlxAffineLinear,

    fn init(allocator: std.mem.Allocator, rows: usize, cols: usize, seed: u64) !TestSynthLinear {
        const group_size: usize = 64;
        const words_per_row = cols / 8;
        const groups_per_row = cols / group_size;

        const weights = try allocator.alloc(u32, rows * words_per_row);
        errdefer allocator.free(weights);
        const scales = try allocator.alloc(u16, rows * groups_per_row);
        errdefer allocator.free(scales);
        const biases = try allocator.alloc(u16, rows * groups_per_row);
        errdefer allocator.free(biases);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (weights) |*w| w.* = rng.int(u32);
        const scale_bf16: u16 = @truncate(@as(u32, @bitCast(@as(f32, 0.02))) >> 16);
        const bias_bf16: u16 = @truncate(@as(u32, @bitCast(@as(f32, -0.15))) >> 16);
        @memset(scales, scale_bf16);
        @memset(biases, bias_bf16);

        return .{
            .weights = weights,
            .scales = scales,
            .biases = biases,
            .lin = .{
                .weight_u32 = @ptrCast(weights.ptr),
                .scales_bf16 = @ptrCast(scales.ptr),
                .biases_bf16 = @ptrCast(biases.ptr),
                .rows = rows,
                .cols = cols,
                .group_size = group_size,
                .bits = 4,
            },
        };
    }

    fn deinit(self: *TestSynthLinear, allocator: std.mem.Allocator) void {
        allocator.free(self.weights);
        allocator.free(self.scales);
        allocator.free(self.biases);
    }
};

test "higgs_tts_v3: mlp_reuse stride=1 parity and stride=2 KV invariant" {
    const allocator = std.testing.allocator;
    const cfg = HiggsV3Config{
        .n_layers = 2,
        .hidden_size = 64,
        .intermediate_size = 64,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 32,
        .group_size = 64,
        .vocab_size = 16,
        .num_codebooks = 8,
        .audio_vocab_size = 16,
    };

    var q0 = try TestSynthLinear.init(allocator, 64, 64, 101);
    defer q0.deinit(allocator);
    var k0 = try TestSynthLinear.init(allocator, 64, 64, 102);
    defer k0.deinit(allocator);
    var v0 = try TestSynthLinear.init(allocator, 64, 64, 103);
    defer v0.deinit(allocator);
    var o0 = try TestSynthLinear.init(allocator, 64, 64, 104);
    defer o0.deinit(allocator);
    var gate0 = try TestSynthLinear.init(allocator, 64, 64, 105);
    defer gate0.deinit(allocator);
    var up0 = try TestSynthLinear.init(allocator, 64, 64, 106);
    defer up0.deinit(allocator);
    var down0 = try TestSynthLinear.init(allocator, 64, 64, 107);
    defer down0.deinit(allocator);

    var q1 = try TestSynthLinear.init(allocator, 64, 64, 201);
    defer q1.deinit(allocator);
    var k1 = try TestSynthLinear.init(allocator, 64, 64, 202);
    defer k1.deinit(allocator);
    var v1 = try TestSynthLinear.init(allocator, 64, 64, 203);
    defer v1.deinit(allocator);
    var o1 = try TestSynthLinear.init(allocator, 64, 64, 204);
    defer o1.deinit(allocator);
    var gate1 = try TestSynthLinear.init(allocator, 64, 64, 205);
    defer gate1.deinit(allocator);
    var up1 = try TestSynthLinear.init(allocator, 64, 64, 206);
    defer up1.deinit(allocator);
    var down1 = try TestSynthLinear.init(allocator, 64, 64, 207);
    defer down1.deinit(allocator);

    const ones64 = try allocator.alloc(f32, 64);
    defer allocator.free(ones64);
    @memset(ones64, 1.0);
    const ones32 = try allocator.alloc(f32, 32);
    defer allocator.free(ones32);
    @memset(ones32, 1.0);

    var layers = [2]TransformerLayer{
        .{
            .input_layernorm = ones64,
            .post_attention_layernorm = ones64,
            .q_norm = ones32,
            .k_norm = ones32,
            .q_proj = q0.lin,
            .k_proj = k0.lin,
            .v_proj = v0.lin,
            .o_proj = o0.lin,
            .gate_proj = gate0.lin,
            .up_proj = up0.lin,
            .down_proj = down0.lin,
            .intermediate_size = 64,
        },
        .{
            .input_layernorm = ones64,
            .post_attention_layernorm = ones64,
            .q_norm = ones32,
            .k_norm = ones32,
            .q_proj = q1.lin,
            .k_proj = k1.lin,
            .v_proj = v1.lin,
            .o_proj = o1.lin,
            .gate_proj = gate1.lin,
            .up_proj = up1.lin,
            .down_proj = down1.lin,
            .intermediate_size = 64,
        },
    };

    var pool: kernels.ThreadPool = undefined;
    try pool.init(std.testing.io, 1);
    defer pool.deinit();

    var model: HiggsTtsV3 = undefined;
    model.config = cfg;
    model.layers = &layers;
    model.max_intermediate_size = 64;
    model.pool = &pool;

    const max_seq: usize = 4;
    var rope = try conformer.RopeTable.init(allocator, max_seq, cfg.head_dim, cfg.rope_theta);
    defer rope.deinit(allocator);

    // 1. Baseline (null mlp_reuse_state) vs stride=1 (must be bit-for-bit identical)
    var kv_base = try KvCache.init(allocator, cfg, max_seq);
    defer kv_base.deinit(allocator);
    var s_base = try ScratchBuffers.init(allocator, cfg, max_seq);
    defer s_base.deinit(allocator);

    var kv_s1 = try KvCache.init(allocator, cfg, max_seq);
    defer kv_s1.deinit(allocator);
    var s_s1 = try ScratchBuffers.init(allocator, cfg, max_seq);
    defer s_s1.deinit(allocator);

    var mrs_s1 = higgs_tts_mlp_reuse.MlpReuseState.init(.{ .reuse_layer_mask = 0b11, .stride = 1 });
    mrs_s1.setPrefill(false);
    const cache_s1_flat = try allocator.alloc(f32, 2 * cfg.hidden_size);
    defer allocator.free(cache_s1_flat);
    var cache_s1 = [2][]f32{ cache_s1_flat[0..64], cache_s1_flat[64..128] };

    for (0..3) |step| {
        for (0..cfg.hidden_size) |i| {
            const v = @sin(@as(f32, @floatFromInt(i + 1 + step * 7)) * 0.19);
            s_base.hidden[i] = v;
            s_s1.hidden[i] = v;
        }
        model.forwardStepObservedWithMlpReuse(step, &rope, &kv_base, &s_base, null, .{}, null, null, @intCast(step), false);
        model.forwardStepObservedWithMlpReuse(step, &rope, &kv_s1, &s_s1, null, .{}, &mrs_s1, &cache_s1, @intCast(step), false);
        try std.testing.expectEqualSlices(f32, s_base.hidden, s_s1.hidden);
    }

    // 2. stride=2: KV is written on every step even when MLP delta is reused
    var kv_s2 = try KvCache.init(allocator, cfg, max_seq);
    defer kv_s2.deinit(allocator);
    @memset(kv_s2.k, 0);
    @memset(kv_s2.v, 0);
    var s_s2 = try ScratchBuffers.init(allocator, cfg, max_seq);
    defer s_s2.deinit(allocator);

    var mrs_s2 = higgs_tts_mlp_reuse.MlpReuseState.init(.{
        .reuse_layer_mask = 0b11,
        .stride = 2,
        .max_reuse_stride = 3,
    });
    mrs_s2.setPrefill(false);
    const cache_s2_flat = try allocator.alloc(f32, 2 * cfg.hidden_size);
    defer allocator.free(cache_s2_flat);
    var cache_s2 = [2][]f32{ cache_s2_flat[0..64], cache_s2_flat[64..128] };

    // Step 0: both layers compute MLP and populate cache
    for (0..cfg.hidden_size) |i| s_s2.hidden[i] = @sin(@as(f32, @floatFromInt(i + 1)) * 0.19);
    model.forwardStepObservedWithMlpReuse(0, &rope, &kv_s2, &s_s2, null, .{}, &mrs_s2, &cache_s2, 0, false);
    try std.testing.expect(mrs_s2.has_cache[0][0]);
    try std.testing.expect(mrs_s2.has_cache[0][1]);
    try std.testing.expectEqual(@as(u32, 0), mrs_s2.stale_steps[0][0]);
    try std.testing.expectEqual(@as(u32, 0), mrs_s2.stale_steps[0][1]);

    // Step 1: layer 0 reuses ((1+0)%2 == 1), layer 1 computes ((1+1)%2 == 0)
    for (0..cfg.hidden_size) |i| s_s2.hidden[i] = @sin(@as(f32, @floatFromInt(i + 8)) * 0.19);
    model.forwardStepObservedWithMlpReuse(1, &rope, &kv_s2, &s_s2, null, .{}, &mrs_s2, &cache_s2, 1, false);
    try std.testing.expectEqual(@as(u32, 1), mrs_s2.stale_steps[0][0]);
    try std.testing.expectEqual(@as(u32, 0), mrs_s2.stale_steps[0][1]);

    // KV invariant: layer 0 KV at pos=1 MUST have been written (non-zero) despite MLP reuse
    var kv0_pos1_nonzero = false;
    for (kv_s2.kAt(0, 0, 1)) |val| {
        if (@as(f32, @floatCast(val)) != 0.0) {
            kv0_pos1_nonzero = true;
            break;
        }
    }
    try std.testing.expect(kv0_pos1_nonzero);

    // Step 2: layer 0 recomputes (stale -> 0), layer 1 reuses (stale -> 1)
    for (0..cfg.hidden_size) |i| s_s2.hidden[i] = @sin(@as(f32, @floatFromInt(i + 15)) * 0.19);
    model.forwardStepObservedWithMlpReuse(2, &rope, &kv_s2, &s_s2, null, .{}, &mrs_s2, &cache_s2, 2, false);
    try std.testing.expectEqual(@as(u32, 0), mrs_s2.stale_steps[0][0]);
    try std.testing.expectEqual(@as(u32, 1), mrs_s2.stale_steps[0][1]);

    // KV invariant: layer 1 KV at pos=2 MUST have been written (non-zero) despite MLP reuse
    var kv1_pos2_nonzero = false;
    for (kv_s2.kAt(1, 0, 2)) |val| {
        if (@as(f32, @floatCast(val)) != 0.0) {
            kv1_pos2_nonzero = true;
            break;
        }
    }
    try std.testing.expect(kv1_pos2_nonzero);
}

test "higgs_tts_v3: mixed-geometry per-layer intermediate_size (128 vs 64)" {
    const allocator = std.testing.allocator;
    const cfg = HiggsV3Config{
        .n_layers = 2,
        .hidden_size = 64,
        .intermediate_size = 128,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 32,
        .group_size = 64,
        .vocab_size = 16,
        .num_codebooks = 8,
        .audio_vocab_size = 16,
    };

    // Layer 0: intermediate_size = 128; Layer 1: intermediate_size = 64
    var q0 = try TestSynthLinear.init(allocator, 64, 64, 301);
    defer q0.deinit(allocator);
    var k0 = try TestSynthLinear.init(allocator, 64, 64, 302);
    defer k0.deinit(allocator);
    var v0 = try TestSynthLinear.init(allocator, 64, 64, 303);
    defer v0.deinit(allocator);
    var o0 = try TestSynthLinear.init(allocator, 64, 64, 304);
    defer o0.deinit(allocator);
    var gate0 = try TestSynthLinear.init(allocator, 128, 64, 305);
    defer gate0.deinit(allocator);
    var up0 = try TestSynthLinear.init(allocator, 128, 64, 306);
    defer up0.deinit(allocator);
    var down0 = try TestSynthLinear.init(allocator, 64, 128, 307);
    defer down0.deinit(allocator);

    var q1 = try TestSynthLinear.init(allocator, 64, 64, 401);
    defer q1.deinit(allocator);
    var k1 = try TestSynthLinear.init(allocator, 64, 64, 402);
    defer k1.deinit(allocator);
    var v1 = try TestSynthLinear.init(allocator, 64, 64, 403);
    defer v1.deinit(allocator);
    var o1 = try TestSynthLinear.init(allocator, 64, 64, 404);
    defer o1.deinit(allocator);
    var gate1 = try TestSynthLinear.init(allocator, 64, 64, 405);
    defer gate1.deinit(allocator);
    var up1 = try TestSynthLinear.init(allocator, 64, 64, 406);
    defer up1.deinit(allocator);
    var down1 = try TestSynthLinear.init(allocator, 64, 64, 407);
    defer down1.deinit(allocator);

    const ones64 = try allocator.alloc(f32, 64);
    defer allocator.free(ones64);
    @memset(ones64, 1.0);
    const ones32 = try allocator.alloc(f32, 32);
    defer allocator.free(ones32);
    @memset(ones32, 1.0);

    var layers = [2]TransformerLayer{
        .{
            .input_layernorm = ones64,
            .post_attention_layernorm = ones64,
            .q_norm = ones32,
            .k_norm = ones32,
            .q_proj = q0.lin,
            .k_proj = k0.lin,
            .v_proj = v0.lin,
            .o_proj = o0.lin,
            .gate_proj = gate0.lin,
            .up_proj = up0.lin,
            .down_proj = down0.lin,
            .intermediate_size = 128,
        },
        .{
            .input_layernorm = ones64,
            .post_attention_layernorm = ones64,
            .q_norm = ones32,
            .k_norm = ones32,
            .q_proj = q1.lin,
            .k_proj = k1.lin,
            .v_proj = v1.lin,
            .o_proj = o1.lin,
            .gate_proj = gate1.lin,
            .up_proj = up1.lin,
            .down_proj = down1.lin,
            .intermediate_size = 64,
        },
    };

    var pool: kernels.ThreadPool = undefined;
    try pool.init(std.testing.io, 1);
    defer pool.deinit();

    var model: HiggsTtsV3 = undefined;
    model.config = cfg;
    model.layers = &layers;
    model.max_intermediate_size = 128;
    model.pool = &pool;

    const max_seq: usize = 4;
    var rope = try conformer.RopeTable.init(allocator, max_seq, cfg.head_dim, cfg.rope_theta);
    defer rope.deinit(allocator);

    var kv = try KvCache.init(allocator, cfg, max_seq);
    defer kv.deinit(allocator);
    var scratch = try ScratchBuffers.initWithMaxIntermediate(allocator, cfg, 128, max_seq);
    defer scratch.deinit(allocator);

    for (0..2) |pos| {
        for (0..cfg.hidden_size) |i| {
            scratch.hidden[i] = @cos(@as(f32, @floatFromInt(i + 1 + pos * 5)) * 0.13);
        }
        model.forwardStep(pos, &rope, &kv, &scratch);
        var any_nonzero = false;
        for (scratch.hidden) |v| {
            try std.testing.expect(std.math.isFinite(v));
            if (v != 0.0) any_nonzero = true;
        }
        try std.testing.expect(any_nonzero);
    }

    // Mixed geometry hash must differ from uniform [128, 128]
    const mixed_hash = model.computeGeomHash();
    const uniform_hash = VoicePrefixCache.computeGeomHash(cfg, &[_]usize{ 128, 128 });
    try std.testing.expect(mixed_hash != uniform_hash);
}

test {
    _ = @import("higgs_tts_analyze.zig");
    _ = @import("higgs_tts_ablation.zig");
    _ = @import("higgs_tts_mlp_reuse.zig");
    _ = @import("../core/prune_safetensors.zig");
}
