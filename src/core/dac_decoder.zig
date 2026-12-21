const std = @import("std");
const safetensors = @import("safetensors.zig");

pub const NUM_CODEBOOKS: usize = 8;
pub const CODEBOOK_SIZE: usize = 1024;
pub const CODEBOOK_DIM: usize = 64;
pub const RVQ_OUT_DIM: usize = 1024;
pub const DECODER_IN_DIM: usize = 256;
pub const DECODER_INIT_CH: usize = 1024;
pub const NUM_BLOCKS: usize = 5;
pub const HOP_LENGTH: usize = 960;
pub const SAMPLE_RATE: u32 = 24000;

pub const BlockSpec = struct {
    in_ch: usize,
    out_ch: usize,
    kernel_size: usize,
    stride: usize,
};

/// Exact Higgs Audio v3 BosonDacDecoder upsampling schedule: 8 * 5 * 4 * 2 * 3 = 960.
pub const BLOCK_SPECS: [NUM_BLOCKS]BlockSpec = .{
    .{ .in_ch = 1024, .out_ch = 512, .kernel_size = 16, .stride = 8 },
    .{ .in_ch = 512, .out_ch = 256, .kernel_size = 10, .stride = 5 },
    .{ .in_ch = 256, .out_ch = 128, .kernel_size = 8, .stride = 4 },
    .{ .in_ch = 128, .out_ch = 64, .kernel_size = 4, .stride = 2 },
    .{ .in_ch = 64, .out_ch = 32, .kernel_size = 6, .stride = 3 },
};

pub const RES_UNIT_DILATIONS: [3]usize = .{ 1, 3, 9 };

pub const QuantizerLayer = struct {
    embed: []f32, // [1024, 64]
    project_out_weight: []f32, // [1024, 64]
    project_out_bias: []f32, // [1024]

    pub fn deinit(self: *QuantizerLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.embed);
        allocator.free(self.project_out_weight);
        allocator.free(self.project_out_bias);
    }
};

pub const Conv1dWeights = struct {
    weight: []f32, // [out_ch, in_ch, kernel_size]
    bias: []f32, // [out_ch]
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,

    pub fn deinit(self: *Conv1dWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        allocator.free(self.bias);
    }
};

pub const ConvTranspose1dWeights = struct {
    weight: []f32, // [in_ch, out_ch, kernel_size]
    bias: []f32, // [out_ch]
    in_ch: usize,
    out_ch: usize,
    kernel_size: usize,
    stride: usize,

    pub fn deinit(self: *ConvTranspose1dWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        allocator.free(self.bias);
    }
};

pub const ResUnitWeights = struct {
    snake1_alpha: []f32, // [C]
    conv1: Conv1dWeights, // [C, C, 7]
    snake2_alpha: []f32, // [C]
    conv2: Conv1dWeights, // [C, C, 1]
    dilation: usize,

    pub fn deinit(self: *ResUnitWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.snake1_alpha);
        self.conv1.deinit(allocator);
        allocator.free(self.snake2_alpha);
        self.conv2.deinit(allocator);
    }
};

pub const DecoderBlockWeights = struct {
    snake1_alpha: []f32, // [in_ch]
    conv_t1: ConvTranspose1dWeights, // [in_ch, out_ch, kernel_size]
    res_units: [3]ResUnitWeights,

    pub fn deinit(self: *DecoderBlockWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.snake1_alpha);
        self.conv_t1.deinit(allocator);
        for (&self.res_units) |*ru| ru.deinit(allocator);
    }
};

pub const DacDecoder = struct {
    allocator: std.mem.Allocator,
    quantizers: [NUM_CODEBOOKS]QuantizerLayer,
    fc2_weight: []f32, // [256, 1024]
    fc2_bias: []f32, // [256]
    conv1: Conv1dWeights, // [1024, 256, 7]
    blocks: [NUM_BLOCKS]DecoderBlockWeights,
    final_snake_alpha: []f32, // [32]
    conv2: Conv1dWeights, // [1, 32, 7]

    const PREFIX = "tied.embedding.modality_embeddings.0.model.";

    fn loadTensorF32(
        sf: *const safetensors.SafetensorsFile,
        allocator: std.mem.Allocator,
        name: []const u8,
        expected_elems: usize,
    ) ![]f32 {
        const info = try sf.requireTensor(name);
        const ne = try info.numElements();
        if (ne != expected_elems) return error.UnexpectedTensorShape;
        if (info.dtype == .bf16) {
            if (info.data.len < ne * 2) return error.InvalidTensorData;
            const out = try allocator.alloc(f32, ne);
            const src: [*]align(1) const u16 = @ptrCast(info.data.ptr);
            const V8u16 = @Vector(8, u16);
            const V8u32 = @Vector(8, u32);
            const shift: V8u32 = @splat(16);
            var i: usize = 0;
            while (i + 8 <= ne) : (i += 8) {
                const bits16: V8u16 = src[i..][0..8].*;
                const bits32: V8u32 = @as(V8u32, bits16) << shift;
                out[i..][0..8].* = @bitCast(bits32);
            }
            while (i < ne) : (i += 1) {
                out[i] = safetensors.bf16ToF32(src[i]);
            }
            return out;
        }
        return try info.copyToF32(allocator);
    }

    fn loadConv1d(
        sf: *const safetensors.SafetensorsFile,
        allocator: std.mem.Allocator,
        base_name: []const u8,
        out_ch: usize,
        in_ch: usize,
        kernel_size: usize,
    ) !Conv1dWeights {
        var name_buf: [256]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{base_name});
        const weight = try loadTensorF32(sf, allocator, w_name, out_ch * in_ch * kernel_size);
        errdefer allocator.free(weight);

        const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{base_name});
        const bias = try loadTensorF32(sf, allocator, b_name, out_ch);
        errdefer allocator.free(bias);

        return .{
            .weight = weight,
            .bias = bias,
            .out_ch = out_ch,
            .in_ch = in_ch,
            .kernel_size = kernel_size,
        };
    }

    fn loadConvTranspose1d(
        sf: *const safetensors.SafetensorsFile,
        allocator: std.mem.Allocator,
        base_name: []const u8,
        in_ch: usize,
        out_ch: usize,
        kernel_size: usize,
        stride: usize,
    ) !ConvTranspose1dWeights {
        var name_buf: [256]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{base_name});
        const weight = try loadTensorF32(sf, allocator, w_name, in_ch * out_ch * kernel_size);
        errdefer allocator.free(weight);

        const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{base_name});
        const bias = try loadTensorF32(sf, allocator, b_name, out_ch);
        errdefer allocator.free(bias);

        return .{
            .weight = weight,
            .bias = bias,
            .in_ch = in_ch,
            .out_ch = out_ch,
            .kernel_size = kernel_size,
            .stride = stride,
        };
    }

    pub fn initFromSafetensors(allocator: std.mem.Allocator, sf: *const safetensors.SafetensorsFile) !DacDecoder {
        var name_buf: [256]u8 = undefined;

        var quantizers: [NUM_CODEBOOKS]QuantizerLayer = undefined;
        var loaded_q: usize = 0;
        errdefer {
            for (0..loaded_q) |i| quantizers[i].deinit(allocator);
        }

        for (0..NUM_CODEBOOKS) |cb| {
            const embed_name = try std.fmt.bufPrint(
                &name_buf,
                "{s}quantizer.quantizers.{d}.codebook.embed",
                .{ PREFIX, cb },
            );
            const embed = try loadTensorF32(sf, allocator, embed_name, CODEBOOK_SIZE * CODEBOOK_DIM);
            errdefer allocator.free(embed);

            const pw_name = try std.fmt.bufPrint(
                &name_buf,
                "{s}quantizer.quantizers.{d}.project_out.weight",
                .{ PREFIX, cb },
            );
            const pw = try loadTensorF32(sf, allocator, pw_name, RVQ_OUT_DIM * CODEBOOK_DIM);
            errdefer allocator.free(pw);

            const pb_name = try std.fmt.bufPrint(
                &name_buf,
                "{s}quantizer.quantizers.{d}.project_out.bias",
                .{ PREFIX, cb },
            );
            const pb = try loadTensorF32(sf, allocator, pb_name, RVQ_OUT_DIM);
            errdefer allocator.free(pb);

            quantizers[cb] = .{
                .embed = embed,
                .project_out_weight = pw,
                .project_out_bias = pb,
            };
            loaded_q += 1;
        }

        const fc2_weight = try loadTensorF32(sf, allocator, PREFIX ++ "fc2.weight", DECODER_IN_DIM * RVQ_OUT_DIM);
        errdefer allocator.free(fc2_weight);
        const fc2_bias = try loadTensorF32(sf, allocator, PREFIX ++ "fc2.bias", DECODER_IN_DIM);
        errdefer allocator.free(fc2_bias);

        var conv1 = try loadConv1d(sf, allocator, PREFIX ++ "acoustic_decoder.conv1", DECODER_INIT_CH, DECODER_IN_DIM, 7);
        errdefer conv1.deinit(allocator);

        var blocks: [NUM_BLOCKS]DecoderBlockWeights = undefined;
        var loaded_blocks: usize = 0;
        errdefer {
            for (0..loaded_blocks) |i| blocks[i].deinit(allocator);
        }

        for (0..NUM_BLOCKS) |b| {
            const spec = BLOCK_SPECS[b];
            const s1_name = try std.fmt.bufPrint(
                &name_buf,
                "{s}acoustic_decoder.block.{d}.snake1.alpha",
                .{ PREFIX, b },
            );
            const snake1_alpha = try loadTensorF32(sf, allocator, s1_name, spec.in_ch);
            errdefer allocator.free(snake1_alpha);

            var ct_buf: [256]u8 = undefined;
            const ct_base = try std.fmt.bufPrint(
                &ct_buf,
                "{s}acoustic_decoder.block.{d}.conv_t1",
                .{ PREFIX, b },
            );
            var conv_t1 = try loadConvTranspose1d(
                sf,
                allocator,
                ct_base,
                spec.in_ch,
                spec.out_ch,
                spec.kernel_size,
                spec.stride,
            );
            errdefer conv_t1.deinit(allocator);

            var res_units: [3]ResUnitWeights = undefined;
            var loaded_ru: usize = 0;
            errdefer {
                for (0..loaded_ru) |ri| res_units[ri].deinit(allocator);
            }

            for (0..3) |ri| {
                const ru_idx = ri + 1;
                const rs1_name = try std.fmt.bufPrint(
                    &name_buf,
                    "{s}acoustic_decoder.block.{d}.res_unit{d}.snake1.alpha",
                    .{ PREFIX, b, ru_idx },
                );
                const rs1 = try loadTensorF32(sf, allocator, rs1_name, spec.out_ch);
                errdefer allocator.free(rs1);

                var c1_buf: [256]u8 = undefined;
                const c1_base = try std.fmt.bufPrint(
                    &c1_buf,
                    "{s}acoustic_decoder.block.{d}.res_unit{d}.conv1",
                    .{ PREFIX, b, ru_idx },
                );
                var rc1 = try loadConv1d(sf, allocator, c1_base, spec.out_ch, spec.out_ch, 7);
                errdefer rc1.deinit(allocator);

                const rs2_name = try std.fmt.bufPrint(
                    &name_buf,
                    "{s}acoustic_decoder.block.{d}.res_unit{d}.snake2.alpha",
                    .{ PREFIX, b, ru_idx },
                );
                const rs2 = try loadTensorF32(sf, allocator, rs2_name, spec.out_ch);
                errdefer allocator.free(rs2);

                var c2_buf: [256]u8 = undefined;
                const c2_base = try std.fmt.bufPrint(
                    &c2_buf,
                    "{s}acoustic_decoder.block.{d}.res_unit{d}.conv2",
                    .{ PREFIX, b, ru_idx },
                );
                var rc2 = try loadConv1d(sf, allocator, c2_base, spec.out_ch, spec.out_ch, 1);
                errdefer rc2.deinit(allocator);

                res_units[ri] = .{
                    .snake1_alpha = rs1,
                    .conv1 = rc1,
                    .snake2_alpha = rs2,
                    .conv2 = rc2,
                    .dilation = RES_UNIT_DILATIONS[ri],
                };
                loaded_ru += 1;
            }

            blocks[b] = .{
                .snake1_alpha = snake1_alpha,
                .conv_t1 = conv_t1,
                .res_units = res_units,
            };
            loaded_blocks += 1;
        }

        const final_snake_alpha = try loadTensorF32(sf, allocator, PREFIX ++ "acoustic_decoder.snake1.alpha", 32);
        errdefer allocator.free(final_snake_alpha);

        var conv2 = try loadConv1d(sf, allocator, PREFIX ++ "acoustic_decoder.conv2", 1, 32, 7);
        errdefer conv2.deinit(allocator);

        return .{
            .allocator = allocator,
            .quantizers = quantizers,
            .fc2_weight = fc2_weight,
            .fc2_bias = fc2_bias,
            .conv1 = conv1,
            .blocks = blocks,
            .final_snake_alpha = final_snake_alpha,
            .conv2 = conv2,
        };
    }

    pub fn deinit(self: *DacDecoder) void {
        for (&self.quantizers) |*q| q.deinit(self.allocator);
        self.allocator.free(self.fc2_weight);
        self.allocator.free(self.fc2_bias);
        self.conv1.deinit(self.allocator);
        for (&self.blocks) |*b| b.deinit(self.allocator);
        self.allocator.free(self.final_snake_alpha);
        self.conv2.deinit(self.allocator);
        self.* = undefined;
    }

    /// Decode RVQ audio codes `[T][8]u32` (values `0..1023`) into 24 kHz mono PCM `[]f32` (`len = T * 960`).
    /// Strictly `f32` compute to avoid `fp16` overflow.
    pub fn decode(self: *const DacDecoder, allocator: std.mem.Allocator, codes: []const [NUM_CODEBOOKS]u32) ![]f32 {
        const T = codes.len;
        if (T == 0) return try allocator.alloc(f32, 0);

        const out_samples = T * HOP_LENGTH;
        // Max intermediate activation size is at block.4 output: 32 * (T * 960) = 30720 * T floats.
        const max_buf_elems = 32 * out_samples;
        const buf_a = try allocator.alloc(f32, max_buf_elems);
        defer allocator.free(buf_a);
        const buf_b = try allocator.alloc(f32, max_buf_elems);
        defer allocator.free(buf_b);
        const res_buf = try allocator.alloc(f32, max_buf_elems);
        defer allocator.free(res_buf);

        // 1. RVQ Dequantize: codes [T][8] -> quantized [RVQ_OUT_DIM, T] in buf_a
        const rvq_out = buf_a[0 .. RVQ_OUT_DIM * T];
        @memset(rvq_out, 0.0);

        for (0..T) |t| {
            for (0..NUM_CODEBOOKS) |cb| {
                const code = codes[t][cb];
                if (code >= CODEBOOK_SIZE) return error.InvalidCodebookIndex;
                const q = &self.quantizers[cb];
                const emb = q.embed[code * CODEBOOK_DIM ..][0..CODEBOOK_DIM];
                for (0..RVQ_OUT_DIM) |oc| {
                    const w_row = q.project_out_weight[oc * CODEBOOK_DIM ..][0..CODEBOOK_DIM];
                    rvq_out[oc * T + t] += dotF32(w_row, emb) + q.project_out_bias[oc];
                }
            }
        }

        // 2. fc2: [RVQ_OUT_DIM, T] (buf_a) -> [DECODER_IN_DIM, T] (buf_b)
        const fc2_out = buf_b[0 .. DECODER_IN_DIM * T];
        for (0..DECODER_IN_DIM) |oc| {
            const w_row = self.fc2_weight[oc * RVQ_OUT_DIM ..][0..RVQ_OUT_DIM];
            const b = self.fc2_bias[oc];
            for (0..T) |t| {
                var sum: f32 = b;
                for (0..RVQ_OUT_DIM) |ic| {
                    sum += w_row[ic] * rvq_out[ic * T + t];
                }
                fc2_out[oc * T + t] = sum;
            }
        }

        // 3. acoustic_decoder.conv1: [256, T] (buf_b) -> [1024, T] (buf_a)
        var cur_len: usize = T;
        var cur_ch: usize = DECODER_INIT_CH;
        conv1d(buf_a[0 .. cur_ch * cur_len], fc2_out, &self.conv1, cur_len, 1);

        var cur_buf = buf_a;
        var next_buf = buf_b;

        // 4. 5 upsampling blocks
        for (&self.blocks) |*blk| {
            // snake1 (in-place on cur_buf)
            snake1dInPlace(cur_buf[0 .. cur_ch * cur_len], blk.snake1_alpha, cur_ch, cur_len);

            // conv_t1: [in_ch, cur_len] -> [out_ch, cur_len * stride]
            const new_len = cur_len * blk.conv_t1.stride;
            const new_ch = blk.conv_t1.out_ch;
            convTranspose1d(
                next_buf[0 .. new_ch * new_len],
                cur_buf[0 .. cur_ch * cur_len],
                &blk.conv_t1,
                cur_len,
            );

            // Swap ping-pong buffers
            const tmp = cur_buf;
            cur_buf = next_buf;
            next_buf = tmp;
            cur_len = new_len;
            cur_ch = new_ch;

            // 3 Residual Units: x = x + conv2(snake2(conv1(snake1(x))))
            const elems = cur_ch * cur_len;
            for (&blk.res_units) |*ru| {
                snake1d(res_buf[0..elems], cur_buf[0..elems], ru.snake1_alpha, cur_ch, cur_len);
                conv1d(next_buf[0..elems], res_buf[0..elems], &ru.conv1, cur_len, ru.dilation);
                snake1dInPlace(next_buf[0..elems], ru.snake2_alpha, cur_ch, cur_len);
                conv1d(res_buf[0..elems], next_buf[0..elems], &ru.conv2, cur_len, 1);
                addInPlace(cur_buf[0..elems], res_buf[0..elems]);
            }
        }

        // 5. Final snake1 -> conv2 -> tanh
        snake1dInPlace(cur_buf[0 .. cur_ch * cur_len], self.final_snake_alpha, cur_ch, cur_len);

        const pcm = try allocator.alloc(f32, out_samples);
        errdefer allocator.free(pcm);

        conv1d(pcm, cur_buf[0 .. cur_ch * cur_len], &self.conv2, cur_len, 1);
        for (pcm) |*v| {
            v.* = std.math.tanh(v.*);
        }
        return pcm;
    }
};

// ---------------------------------------------------------------------------
// SIMD Kernels (f32, channel-major [C, T])
// ---------------------------------------------------------------------------

inline fn dotF32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    const V8 = @Vector(8, f32);
    var acc: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const va: V8 = a[i..][0..8].*;
        const vb: V8 = b[i..][0..8].*;
        acc = @mulAdd(V8, va, vb, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline fn addInPlace(dst: []f32, src: []const f32) void {
    std.debug.assert(dst.len == src.len);
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const vd: V8 = dst[i..][0..8].*;
        const vs: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = vd + vs;
    }
    while (i < dst.len) : (i += 1) {
        dst[i] += src[i];
    }
}

pub const SNAKE_EPS: f32 = 1e-9;

/// Snake1d activation: `x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)`.
pub fn snake1d(out: []f32, in: []const f32, alpha: []const f32, channels: usize, length: usize) void {
    std.debug.assert(out.len == channels * length);
    std.debug.assert(in.len == channels * length);
    std.debug.assert(alpha.len == channels);

    const V8 = @Vector(8, f32);
    for (0..channels) |c| {
        const a = alpha[c];
        const inv_a: f32 = 1.0 / (a + SNAKE_EPS);
        const va: V8 = @splat(a);
        const vinv_a: V8 = @splat(inv_a);

        const base = c * length;
        const src_row = in[base .. base + length];
        const dst_row = out[base .. base + length];

        var t: usize = 0;
        while (t + 8 <= length) : (t += 8) {
            const vx: V8 = src_row[t..][0..8].*;
            const s = @sin(va * vx);
            dst_row[t..][0..8].* = @mulAdd(V8, s * s, vinv_a, vx);
        }
        while (t < length) : (t += 1) {
            const x = src_row[t];
            const s = @sin(a * x);
            dst_row[t] = x + inv_a * s * s;
        }
    }
}

pub fn snake1dInPlace(buf: []f32, alpha: []const f32, channels: usize, length: usize) void {
    snake1d(buf, buf, alpha, channels, length);
}

/// 1D Convolution with symmetric padding `pad = ((kernel_size - 1) * dilation) / 2`.
/// Layout: channel-major `[C, T]`.
pub fn conv1d(
    out: []f32,
    in: []const f32,
    w: *const Conv1dWeights,
    length: usize,
    dilation: usize,
) void {
    const out_ch = w.out_ch;
    const in_ch = w.in_ch;
    const k = w.kernel_size;
    const pad: isize = @intCast(((k - 1) * dilation) / 2);
    const len_i: isize = @intCast(length);
    const V8 = @Vector(8, f32);

    for (0..out_ch) |oc| {
        const out_row = out[oc * length ..][0..length];
        @memset(out_row, w.bias[oc]);

        for (0..in_ch) |ic| {
            const in_row = in[ic * length ..][0..length];
            const w_base = (oc * in_ch + ic) * k;

            for (0..k) |ki| {
                const weight_val = w.weight[w_base + ki];
                if (weight_val == 0.0) continue;

                const offset: isize = @as(isize, @intCast(ki * dilation)) - pad;
                // Valid output t where 0 <= t + offset < length
                const t_start_i = @max(@as(isize, 0), -offset);
                const t_end_i = @min(len_i, len_i - offset);
                if (t_start_i >= t_end_i) continue;

                const t_start: usize = @intCast(t_start_i);
                const t_end: usize = @intCast(t_end_i);
                const in_start: usize = @intCast(t_start_i + offset);

                const vw: V8 = @splat(weight_val);
                var t = t_start;
                var s = in_start;
                while (t + 8 <= t_end) : ({
                    t += 8;
                    s += 8;
                }) {
                    const vd: V8 = out_row[t..][0..8].*;
                    const vs: V8 = in_row[s..][0..8].*;
                    out_row[t..][0..8].* = @mulAdd(V8, vs, vw, vd);
                }
                while (t < t_end) : ({
                    t += 1;
                    s += 1;
                }) {
                    out_row[t] += in_row[s] * weight_val;
                }
            }
        }
    }
}

/// 1D Transposed Convolution for DAC upsampling (`kernel_size = 2 * stride`, `L_out = L_in * stride`).
/// `padding = (stride + 1) / 2`, `output_padding = stride % 2`.
/// Layout: channel-major `[C, T]`.
pub fn convTranspose1d(
    out: []f32,
    in: []const f32,
    w: *const ConvTranspose1dWeights,
    in_len: usize,
) void {
    const in_ch = w.in_ch;
    const out_ch = w.out_ch;
    const k = w.kernel_size;
    const stride = w.stride;
    const out_len = in_len * stride;
    const pad: isize = @intCast((stride + 1) / 2);
    const out_len_i: isize = @intCast(out_len);

    for (0..out_ch) |oc| {
        const out_row = out[oc * out_len ..][0..out_len];
        @memset(out_row, w.bias[oc]);

        for (0..in_ch) |ic| {
            const in_row = in[ic * in_len ..][0..in_len];
            const w_base = (ic * out_ch + oc) * k;

            for (0..in_len) |t_in| {
                const x = in_row[t_in];
                if (x == 0.0) continue;
                const base_pos: isize = @as(isize, @intCast(t_in * stride)) - pad;

                for (0..k) |ki| {
                    const pos = base_pos + @as(isize, @intCast(ki));
                    if (pos >= 0 and pos < out_len_i) {
                        out_row[@intCast(pos)] += x * w.weight[w_base + ki];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "dac_decoder: snake1d known values" {
    const alpha = [_]f32{ 1.0, 2.0 };
    const half_pi: f32 = std.math.pi / 2.0;
    // 2 channels x 4 timesteps
    var x = [_]f32{
        0.0, half_pi, -half_pi, std.math.pi,
        0.0, half_pi / 2.0, 0.25, -0.5,
    };
    var y: [8]f32 = undefined;
    snake1d(&y, &x, &alpha, 2, 4);

    // Channel 0 (alpha=1):
    // x=0 -> 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 1e-6);
    // x=pi/2 -> pi/2 + 1 * sin^2(pi/2) = pi/2 + 1
    try std.testing.expectApproxEqAbs(half_pi + 1.0, y[1], 1e-5);
    // x=-pi/2 -> -pi/2 + 1
    try std.testing.expectApproxEqAbs(-half_pi + 1.0, y[2], 1e-5);
    // x=pi -> pi + 0 = pi
    try std.testing.expectApproxEqAbs(std.math.pi, y[3], 1e-5);

    // Channel 1 (alpha=2):
    // x=0 -> 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[4], 1e-6);
    // x=pi/4 -> pi/4 + 0.5 * sin^2(pi/2) = pi/4 + 0.5
    try std.testing.expectApproxEqAbs(half_pi / 2.0 + 0.5, y[5], 1e-5);
}

test "dac_decoder: convTranspose1d matches PyTorch reference" {
    // stride=2, k=4, pad=(2+1)/2=1, L_in=2 -> L_out=4
    // t = t_in * 2 + ki - 1
    // t_in=0 (x=1): ki=1->t=0 (w[1]=2), ki=2->t=1 (w[2]=3), ki=3->t=2 (w[3]=4)
    // t_in=1 (x=2): ki=0->t=1 (w[0]=1), ki=1->t=2 (w[1]=2), ki=2->t=3 (w[2]=3)
    var w_data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var b_data = [_]f32{0.5};
    const w = ConvTranspose1dWeights{
        .weight = &w_data,
        .bias = &b_data,
        .in_ch = 1,
        .out_ch = 1,
        .kernel_size = 4,
        .stride = 2,
    };
    const x = [_]f32{ 1.0, 2.0 };
    var out: [4]f32 = undefined;
    convTranspose1d(&out, &x, &w, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.5), out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 8.5), out[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 6.5), out[3], 1e-6);
}

test "dac_decoder: real higgs-tts-3-4b-8bit Stage 1 weights load + 2-frame decode" {
    const path = "/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-8bit/model.safetensors";
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var sf = safetensors.SafetensorsFile.open(alloc, io, path) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer sf.deinit();

    var dec = try DacDecoder.initFromSafetensors(alloc, &sf);
    defer dec.deinit();

    const codes = [_][NUM_CODEBOOKS]u32{
        .{ 10, 20, 30, 40, 50, 60, 70, 80 },
        .{ 100, 200, 300, 400, 500, 600, 700, 800 },
    };

    const pcm = try dec.decode(alloc, &codes);
    defer alloc.free(pcm);

    try std.testing.expectEqual(@as(usize, 2 * HOP_LENGTH), pcm.len);
    for (pcm) |sample| {
        try std.testing.expect(std.math.isFinite(sample));
        try std.testing.expect(@abs(sample) <= 1.0);
    }
}
