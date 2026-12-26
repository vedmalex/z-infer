//! Mimi 24 kHz neural audio codec (Encoder + Decoder) for Pocket-TTS.
//! Pure Zig 0.17.1 implementation with `@Vector(8, f32)` SIMD kernels.
//!
//! Architecture (gabrione/pocket-tts-phonemes-multilang, 87 `mimi.*` tensors):
//! - Sample rate: 24,000 Hz, frame rate: 12.5 Hz (frame_size = 1920 samples, latent dim = 32)
//! - Encoder: SEANetEncoder (ratios [4, 5, 6], hop=120, 200 Hz) -> 2-layer Causal Transformer (d=512, 8h, ctx=250) -> ConvDownsample1d (stride=16, replicate pad)
//! - Decoder: DummyQuantizer (32 -> 512) -> ConvTrUpsample1d (stride=16, depthwise) -> 2-layer Causal Transformer -> SEANetDecoder (ratios [6, 5, 4])

const std = @import("std");
const st = @import("../core/safetensors.zig");

const V8 = @Vector(8, f32);

pub const SAMPLE_RATE: usize = 24000;
pub const FRAME_SIZE: usize = 1920; // 24000 / 12.5
pub const LATENT_DIM: usize = 32;
pub const MODEL_DIM: usize = 512;
pub const NUM_HEADS: usize = 8;
pub const HEAD_DIM: usize = 64;
pub const FFN_DIM: usize = 2048;
pub const CONTEXT_LEN: usize = 250;
pub const ROPE_MAX_PERIOD: f32 = 10000.0;

pub const PadMode = enum {
    constant,
    replicate,
};

/// Conv1d weights stored in `[out_c, k, in_c]` layout for contiguous SIMD dot products over `in_c`.
const Conv1dLayer = struct {
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    pad_mode: PadMode,
    weight: []f32, // [out_c, k, in_c]
    bias: ?[]f32, // [out_c]

    fn load(
        allocator: std.mem.Allocator,
        sf: *const st.SafetensorsFile,
        w_name: []const u8,
        b_name: ?[]const u8,
        stride: usize,
        pad_mode: PadMode,
    ) !Conv1dLayer {
        const wt = try sf.requireTensor(w_name);
        if (wt.n_dims != 3) return error.InvalidTensorShape;
        const out_c = wt.dims[0];
        const in_c = wt.dims[1];
        const k = wt.dims[2];
        const raw = try wt.copyToF32(allocator);
        defer allocator.free(raw);

        // Transpose [out_c, in_c, k] -> [out_c, k, in_c]
        const weight = try allocator.alloc(f32, out_c * k * in_c);
        errdefer allocator.free(weight);
        for (0..out_c) |oc| {
            for (0..in_c) |ic| {
                for (0..k) |ki| {
                    weight[(oc * k + ki) * in_c + ic] = raw[(oc * in_c + ic) * k + ki];
                }
            }
        }

        const bias: ?[]f32 = if (b_name) |bn| blk: {
            const bt = try sf.requireTensor(bn);
            break :blk try bt.copyToF32(allocator);
        } else null;

        return .{
            .in_c = in_c,
            .out_c = out_c,
            .k = k,
            .stride = stride,
            .pad_mode = pad_mode,
            .weight = weight,
            .bias = bias,
        };
    }

    fn deinit(self: *Conv1dLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        if (self.bias) |b| allocator.free(b);
    }
};

/// ConvTranspose1d weights stored in `[k, in_c, out_c]` layout (or `[k, out_c]` for depthwise)
/// for contiguous SIMD FMA accumulation over `out_c` and sequential `ic` traversal.
const ConvTr1dLayer = struct {
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    depthwise: bool,
    weight: []f32, // [k, in_c, out_c] if !depthwise, [k, out_c] if depthwise
    bias: ?[]f32, // [out_c]

    fn load(
        allocator: std.mem.Allocator,
        sf: *const st.SafetensorsFile,
        w_name: []const u8,
        b_name: ?[]const u8,
        stride: usize,
        depthwise: bool,
    ) !ConvTr1dLayer {
        const wt = try sf.requireTensor(w_name);
        if (wt.n_dims != 3) return error.InvalidTensorShape;
        const in_c = wt.dims[0];
        const out_c_raw = wt.dims[1];
        const k = wt.dims[2];
        const raw = try wt.copyToF32(allocator);
        defer allocator.free(raw);

        const out_c = if (depthwise) in_c else out_c_raw;
        const weight = try allocator.alloc(f32, if (depthwise) k * out_c else in_c * k * out_c);
        errdefer allocator.free(weight);

        if (depthwise) {
            // raw is [out_c, 1, k] -> [k, out_c]
            for (0..out_c) |c| {
                for (0..k) |ki| {
                    weight[ki * out_c + c] = raw[c * k + ki];
                }
            }
        } else {
            // raw is [in_c, out_c, k] -> [k, in_c, out_c]
            for (0..in_c) |ic| {
                for (0..out_c) |oc| {
                    for (0..k) |ki| {
                        weight[(ki * in_c + ic) * out_c + oc] = raw[(ic * out_c + oc) * k + ki];
                    }
                }
            }
        }

        const bias: ?[]f32 = if (b_name) |bn| blk: {
            const bt = try sf.requireTensor(bn);
            break :blk try bt.copyToF32(allocator);
        } else null;

        return .{
            .in_c = in_c,
            .out_c = out_c,
            .k = k,
            .stride = stride,
            .depthwise = depthwise,
            .weight = weight,
            .bias = bias,
        };
    }

    fn deinit(self: *ConvTr1dLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        if (self.bias) |b| allocator.free(b);
    }
};

const ResBlock = struct {
    conv1: Conv1dLayer,
    conv2: Conv1dLayer,

    fn load(
        allocator: std.mem.Allocator,
        sf: *const st.SafetensorsFile,
        prefix: []const u8,
    ) !ResBlock {
        var buf1: [128]u8 = undefined;
        var buf2: [128]u8 = undefined;
        const w1 = std.fmt.bufPrint(&buf1, "{s}.block.1.conv.weight", .{prefix}) catch unreachable;
        const b1 = std.fmt.bufPrint(&buf2, "{s}.block.1.conv.bias", .{prefix}) catch unreachable;
        var conv1 = try Conv1dLayer.load(allocator, sf, w1, b1, 1, .constant);
        errdefer conv1.deinit(allocator);

        const w2 = std.fmt.bufPrint(&buf1, "{s}.block.3.conv.weight", .{prefix}) catch unreachable;
        const b2 = std.fmt.bufPrint(&buf2, "{s}.block.3.conv.bias", .{prefix}) catch unreachable;
        const conv2 = try Conv1dLayer.load(allocator, sf, w2, b2, 1, .constant);
        return .{ .conv1 = conv1, .conv2 = conv2 };
    }

    fn deinit(self: *ResBlock, allocator: std.mem.Allocator) void {
        self.conv1.deinit(allocator);
        self.conv2.deinit(allocator);
    }
};

const TransformerLayer = struct {
    norm1_w: []f32, // [512]
    norm1_b: []f32, // [512]
    in_proj_w: []f32, // [1536, 512]
    out_proj_w: []f32, // [512, 512]
    ls1: []f32, // [512]
    norm2_w: []f32, // [512]
    norm2_b: []f32, // [512]
    linear1_w: []f32, // [2048, 512]
    linear2_w: []f32, // [512, 2048]
    ls2: []f32, // [512]

    fn load(
        allocator: std.mem.Allocator,
        sf: *const st.SafetensorsFile,
        prefix: []const u8,
    ) !TransformerLayer {
        var buf: [160]u8 = undefined;
        const norm1_w = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.norm1.weight", .{prefix}) catch unreachable)).copyToF32(allocator);
        errdefer allocator.free(norm1_w);
        const norm1_b = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.norm1.bias", .{prefix}) catch unreachable)).copyToF32(allocator);
        errdefer allocator.free(norm1_b);
        const in_proj_w = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.self_attn.in_proj.weight", .{prefix}) catch unreachable)).copyToF32(allocator);
        errdefer allocator.free(in_proj_w);
        const out_proj_w = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.self_attn.out_proj.weight", .{prefix}) catch unreachable)).copyToF32(allocator);
        errdefer allocator.free(out_proj_w);
        const ls1 = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.layer_scale_1.scale", .{prefix}) catch unreachable)).copyToF32(allocator);
        errdefer allocator.free(ls1);
        const norm2_w = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.norm2.weight", .{prefix}) catch unreachable)).copyToF32(allocator);
        errdefer allocator.free(norm2_w);
        const norm2_b = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.norm2.bias", .{prefix}) catch unreachable)).copyToF32(allocator);
        errdefer allocator.free(norm2_b);
        const linear1_w = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.linear1.weight", .{prefix}) catch unreachable)).copyToF32(allocator);
        errdefer allocator.free(linear1_w);
        const linear2_w = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.linear2.weight", .{prefix}) catch unreachable)).copyToF32(allocator);
        errdefer allocator.free(linear2_w);
        const ls2 = try (try sf.requireTensor(std.fmt.bufPrint(&buf, "{s}.layer_scale_2.scale", .{prefix}) catch unreachable)).copyToF32(allocator);

        return .{
            .norm1_w = norm1_w,
            .norm1_b = norm1_b,
            .in_proj_w = in_proj_w,
            .out_proj_w = out_proj_w,
            .ls1 = ls1,
            .norm2_w = norm2_w,
            .norm2_b = norm2_b,
            .linear1_w = linear1_w,
            .linear2_w = linear2_w,
            .ls2 = ls2,
        };
    }

    fn deinit(self: *TransformerLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.norm1_w);
        allocator.free(self.norm1_b);
        allocator.free(self.in_proj_w);
        allocator.free(self.out_proj_w);
        allocator.free(self.ls1);
        allocator.free(self.norm2_w);
        allocator.free(self.norm2_b);
        allocator.free(self.linear1_w);
        allocator.free(self.linear2_w);
        allocator.free(self.ls2);
    }
};

pub const MimiModel = struct {
    allocator: std.mem.Allocator,

    // Encoder SEANet
    enc_conv0: Conv1dLayer, // 1 -> 64, k=7, s=1
    enc_res1: ResBlock, // 64
    enc_down3: Conv1dLayer, // 64 -> 128, k=8, s=4
    enc_res4: ResBlock, // 128
    enc_down6: Conv1dLayer, // 128 -> 256, k=10, s=5
    enc_res7: ResBlock, // 256
    enc_down9: Conv1dLayer, // 256 -> 512, k=12, s=6
    enc_conv11: Conv1dLayer, // 512 -> 512, k=3, s=1

    // Encoder Transformer + Downsample
    enc_tr: [2]TransformerLayer,
    downsample: Conv1dLayer, // 512 -> 32, k=32, s=16, replicate, no bias

    // Quantizer + Upsample + Decoder Transformer
    quant_proj: []f32, // [512, 32]
    upsample: ConvTr1dLayer, // 512 -> 512, k=32, s=16, depthwise, no bias
    dec_tr: [2]TransformerLayer,

    // Decoder SEANet
    dec_conv0: Conv1dLayer, // 512 -> 512, k=7, s=1
    dec_up2: ConvTr1dLayer, // 512 -> 256, k=12, s=6
    dec_res3: ResBlock, // 256
    dec_up5: ConvTr1dLayer, // 256 -> 128, k=10, s=5
    dec_res6: ResBlock, // 128
    dec_up8: ConvTr1dLayer, // 128 -> 64, k=8, s=4
    dec_res9: ResBlock, // 64
    dec_conv11: Conv1dLayer, // 64 -> 1, k=3, s=1

    pub fn loadFromSafetensors(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile) !MimiModel {
        var enc_conv0 = try Conv1dLayer.load(allocator, sf, "mimi.encoder.model.0.conv.weight", "mimi.encoder.model.0.conv.bias", 1, .constant);
        errdefer enc_conv0.deinit(allocator);
        var enc_res1 = try ResBlock.load(allocator, sf, "mimi.encoder.model.1");
        errdefer enc_res1.deinit(allocator);
        var enc_down3 = try Conv1dLayer.load(allocator, sf, "mimi.encoder.model.3.conv.weight", "mimi.encoder.model.3.conv.bias", 4, .constant);
        errdefer enc_down3.deinit(allocator);
        var enc_res4 = try ResBlock.load(allocator, sf, "mimi.encoder.model.4");
        errdefer enc_res4.deinit(allocator);
        var enc_down6 = try Conv1dLayer.load(allocator, sf, "mimi.encoder.model.6.conv.weight", "mimi.encoder.model.6.conv.bias", 5, .constant);
        errdefer enc_down6.deinit(allocator);
        var enc_res7 = try ResBlock.load(allocator, sf, "mimi.encoder.model.7");
        errdefer enc_res7.deinit(allocator);
        var enc_down9 = try Conv1dLayer.load(allocator, sf, "mimi.encoder.model.9.conv.weight", "mimi.encoder.model.9.conv.bias", 6, .constant);
        errdefer enc_down9.deinit(allocator);
        var enc_conv11 = try Conv1dLayer.load(allocator, sf, "mimi.encoder.model.11.conv.weight", "mimi.encoder.model.11.conv.bias", 1, .constant);
        errdefer enc_conv11.deinit(allocator);

        var enc_tr0 = try TransformerLayer.load(allocator, sf, "mimi.encoder_transformer.transformer.layers.0");
        errdefer enc_tr0.deinit(allocator);
        var enc_tr1 = try TransformerLayer.load(allocator, sf, "mimi.encoder_transformer.transformer.layers.1");
        errdefer enc_tr1.deinit(allocator);

        var downsample = try Conv1dLayer.load(allocator, sf, "mimi.downsample.conv.conv.weight", null, 16, .replicate);
        errdefer downsample.deinit(allocator);

        const quant_proj = try (try sf.requireTensor("mimi.quantizer.output_proj.weight")).copyToF32(allocator);
        errdefer allocator.free(quant_proj);

        var upsample = try ConvTr1dLayer.load(allocator, sf, "mimi.upsample.convtr.convtr.weight", null, 16, true);
        errdefer upsample.deinit(allocator);

        var dec_tr0 = try TransformerLayer.load(allocator, sf, "mimi.decoder_transformer.transformer.layers.0");
        errdefer dec_tr0.deinit(allocator);
        var dec_tr1 = try TransformerLayer.load(allocator, sf, "mimi.decoder_transformer.transformer.layers.1");
        errdefer dec_tr1.deinit(allocator);

        var dec_conv0 = try Conv1dLayer.load(allocator, sf, "mimi.decoder.model.0.conv.weight", "mimi.decoder.model.0.conv.bias", 1, .constant);
        errdefer dec_conv0.deinit(allocator);
        var dec_up2 = try ConvTr1dLayer.load(allocator, sf, "mimi.decoder.model.2.convtr.weight", "mimi.decoder.model.2.convtr.bias", 6, false);
        errdefer dec_up2.deinit(allocator);
        var dec_res3 = try ResBlock.load(allocator, sf, "mimi.decoder.model.3");
        errdefer dec_res3.deinit(allocator);
        var dec_up5 = try ConvTr1dLayer.load(allocator, sf, "mimi.decoder.model.5.convtr.weight", "mimi.decoder.model.5.convtr.bias", 5, false);
        errdefer dec_up5.deinit(allocator);
        var dec_res6 = try ResBlock.load(allocator, sf, "mimi.decoder.model.6");
        errdefer dec_res6.deinit(allocator);
        var dec_up8 = try ConvTr1dLayer.load(allocator, sf, "mimi.decoder.model.8.convtr.weight", "mimi.decoder.model.8.convtr.bias", 4, false);
        errdefer dec_up8.deinit(allocator);
        var dec_res9 = try ResBlock.load(allocator, sf, "mimi.decoder.model.9");
        errdefer dec_res9.deinit(allocator);
        const dec_conv11 = try Conv1dLayer.load(allocator, sf, "mimi.decoder.model.11.conv.weight", "mimi.decoder.model.11.conv.bias", 1, .constant);

        return .{
            .allocator = allocator,
            .enc_conv0 = enc_conv0,
            .enc_res1 = enc_res1,
            .enc_down3 = enc_down3,
            .enc_res4 = enc_res4,
            .enc_down6 = enc_down6,
            .enc_res7 = enc_res7,
            .enc_down9 = enc_down9,
            .enc_conv11 = enc_conv11,
            .enc_tr = .{ enc_tr0, enc_tr1 },
            .downsample = downsample,
            .quant_proj = quant_proj,
            .upsample = upsample,
            .dec_tr = .{ dec_tr0, dec_tr1 },
            .dec_conv0 = dec_conv0,
            .dec_up2 = dec_up2,
            .dec_res3 = dec_res3,
            .dec_up5 = dec_up5,
            .dec_res6 = dec_res6,
            .dec_up8 = dec_up8,
            .dec_res9 = dec_res9,
            .dec_conv11 = dec_conv11,
        };
    }

    pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !MimiModel {
        var sf = try st.SafetensorsFile.open(allocator, io, path);
        defer sf.deinit();
        return loadFromSafetensors(allocator, &sf);
    }

    pub fn deinit(self: *MimiModel) void {
        const a = self.allocator;
        self.enc_conv0.deinit(a);
        self.enc_res1.deinit(a);
        self.enc_down3.deinit(a);
        self.enc_res4.deinit(a);
        self.enc_down6.deinit(a);
        self.enc_res7.deinit(a);
        self.enc_down9.deinit(a);
        self.enc_conv11.deinit(a);
        self.enc_tr[0].deinit(a);
        self.enc_tr[1].deinit(a);
        self.downsample.deinit(a);
        a.free(self.quant_proj);
        self.upsample.deinit(a);
        self.dec_tr[0].deinit(a);
        self.dec_tr[1].deinit(a);
        self.dec_conv0.deinit(a);
        self.dec_up2.deinit(a);
        self.dec_res3.deinit(a);
        self.dec_up5.deinit(a);
        self.dec_res6.deinit(a);
        self.dec_up8.deinit(a);
        self.dec_res9.deinit(a);
        self.dec_conv11.deinit(a);
        self.* = undefined;
    }

    /// Encodes mono 24 kHz PCM waveform to `[T_latent, 32]` latents at 12.5 Hz.
    /// Caller owns the returned slice.
    pub fn encodeToLatent(self: *const MimiModel, allocator: std.mem.Allocator, wav_24k: []const f32) ![]f32 {
        if (wav_24k.len == 0) return error.EmptyInput;

        // pad_for_conv1d(wav, frame_size=1920, stride=1920, padding_total=0)
        const n_frames = (wav_24k.len + FRAME_SIZE - 1) / FRAME_SIZE;
        const padded_len = n_frames * FRAME_SIZE;

        const wav_pad = try allocator.alloc(f32, padded_len);
        defer allocator.free(wav_pad);
        @memcpy(wav_pad[0..wav_24k.len], wav_24k);
        if (padded_len > wav_24k.len) {
            @memset(wav_pad[wav_24k.len..], 0.0);
        }

        // SEANet Encoder (all tensors in [T, C] layout)
        const x0 = try conv1dAlloc(allocator, &self.enc_conv0, wav_pad, padded_len);
        defer allocator.free(x0);
        try resBlockInPlace(allocator, &self.enc_res1, x0, padded_len);

        eluInPlace(x0);
        const t3 = padded_len / 4;
        const x3 = try conv1dAlloc(allocator, &self.enc_down3, x0, padded_len);
        defer allocator.free(x3);
        try resBlockInPlace(allocator, &self.enc_res4, x3, t3);

        eluInPlace(x3);
        const t6 = t3 / 5;
        const x6 = try conv1dAlloc(allocator, &self.enc_down6, x3, t3);
        defer allocator.free(x6);
        try resBlockInPlace(allocator, &self.enc_res7, x6, t6);

        eluInPlace(x6);
        const t9 = t6 / 6;
        const x9 = try conv1dAlloc(allocator, &self.enc_down9, x6, t6);
        defer allocator.free(x9);

        eluInPlace(x9);
        const x11 = try conv1dAlloc(allocator, &self.enc_conv11, x9, t9);
        defer allocator.free(x11);

        // Encoder Transformer (2 layers, [t9, 512])
        try runTransformer(allocator, &self.enc_tr, x11, t9);

        // Downsample 200 Hz -> 12.5 Hz (stride=16, replicate pad) -> [n_frames, 32]
        return conv1dAlloc(allocator, &self.downsample, x11, t9);
    }

    /// Decodes `[n_frames, 32]` latents (12.5 Hz) to mono 24 kHz PCM (`n_frames * 1920` samples).
    /// Caller owns the returned slice.
    pub fn decodeFromLatent(self: *const MimiModel, allocator: std.mem.Allocator, latents: []const f32, n_frames: usize) ![]f32 {
        if (n_frames == 0) return error.EmptyInput;
        if (latents.len < n_frames * LATENT_DIM) return error.InvalidInputLength;

        // 1. DummyQuantizer: Linear(32 -> 512, no bias) -> [n_frames, 512]
        const q_out = try allocator.alloc(f32, n_frames * MODEL_DIM);
        defer allocator.free(q_out);
        linearBatch(q_out, latents[0 .. n_frames * LATENT_DIM], self.quant_proj, n_frames, LATENT_DIM, MODEL_DIM);

        // 2. ConvTrUpsample1d (stride=16, depthwise) -> [n_frames * 16, 512]
        const t_up = n_frames * 16;
        const up_out = try convTr1dAlloc(allocator, &self.upsample, q_out, n_frames);
        defer allocator.free(up_out);

        // 3. Decoder Transformer (2 layers, [t_up, 512])
        try runTransformer(allocator, &self.dec_tr, up_out, t_up);

        // 4. SEANet Decoder
        const d0 = try conv1dAlloc(allocator, &self.dec_conv0, up_out, t_up);
        defer allocator.free(d0);

        eluInPlace(d0);
        const t2 = t_up * 6;
        const d2 = try convTr1dAlloc(allocator, &self.dec_up2, d0, t_up);
        defer allocator.free(d2);
        try resBlockInPlace(allocator, &self.dec_res3, d2, t2);

        eluInPlace(d2);
        const t5 = t2 * 5;
        const d5 = try convTr1dAlloc(allocator, &self.dec_up5, d2, t2);
        defer allocator.free(d5);
        try resBlockInPlace(allocator, &self.dec_res6, d5, t5);

        eluInPlace(d5);
        const t8 = t5 * 4;
        const d8 = try convTr1dAlloc(allocator, &self.dec_up8, d5, t5);
        defer allocator.free(d8);
        try resBlockInPlace(allocator, &self.dec_res9, d8, t8);

        eluInPlace(d8);
        return conv1dAlloc(allocator, &self.dec_conv11, d8, t8);
    }
};

// ---------------------------------------------------------------------------
// Parallelism Helper (zero heap allocations, capped at min(cpu_count, 6))
// ---------------------------------------------------------------------------

const MAX_THREADS: usize = 6;

fn getThreadCount() usize {
    const cpu = std.Thread.getCpuCount() catch 1;
    return @max(1, @min(cpu, MAX_THREADS));
}

fn parallelFor(
    n_items: usize,
    min_per_thread: usize,
    ctx: anytype,
    comptime worker: fn (@TypeOf(ctx), usize, usize) void,
) void {
    if (n_items == 0) return;
    const max_t = getThreadCount();
    if (max_t <= 1 or n_items <= min_per_thread) {
        worker(ctx, 0, n_items);
        return;
    }
    const n_threads = @min(max_t, (n_items + min_per_thread - 1) / min_per_thread);
    if (n_threads <= 1) {
        worker(ctx, 0, n_items);
        return;
    }

    const chunk = (n_items + n_threads - 1) / n_threads;
    var threads: [MAX_THREADS - 1]std.Thread = undefined;
    var spawned: usize = 0;

    for (0..n_threads - 1) |t_idx| {
        const start = t_idx * chunk;
        if (start >= n_items) break;
        const end = @min(start + chunk, n_items);
        if (std.Thread.spawn(.{}, worker, .{ ctx, start, end })) |th| {
            threads[spawned] = th;
            spawned += 1;
        } else |_| {
            // Fallback: run remaining range on calling thread
            worker(ctx, start, n_items);
            for (threads[0..spawned]) |th| th.join();
            return;
        }
    }

    const last_start = spawned * chunk;
    if (last_start < n_items) {
        worker(ctx, last_start, n_items);
    }
    for (threads[0..spawned]) |th| th.join();
}

// ---------------------------------------------------------------------------
// SIMD Kernels (@Vector(8, f32))
// ---------------------------------------------------------------------------

inline fn dotSimd(a: [*]const f32, b: [*]const f32, n: usize) f32 {
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var acc2: V8 = @splat(0.0);
    var acc3: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        acc0 = @mulAdd(V8, a[i..][0..8].*, b[i..][0..8].*, acc0);
        acc1 = @mulAdd(V8, a[i + 8 ..][0..8].*, b[i + 8 ..][0..8].*, acc1);
        acc2 = @mulAdd(V8, a[i + 16 ..][0..8].*, b[i + 16 ..][0..8].*, acc2);
        acc3 = @mulAdd(V8, a[i + 24 ..][0..8].*, b[i + 24 ..][0..8].*, acc3);
    }
    while (i + 8 <= n) : (i += 8) {
        acc0 = @mulAdd(V8, a[i..][0..8].*, b[i..][0..8].*, acc0);
    }
    var sum = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// Fused 4-row dot product accumulation: `acc[0..4] += x[0..n] . w[0..4][0..n]`.
inline fn dot4Accum(
    x: [*]const f32,
    w0: [*]const f32,
    w1: [*]const f32,
    w2: [*]const f32,
    w3: [*]const f32,
    n: usize,
    acc0: *V8,
    acc1: *V8,
    acc2: *V8,
    acc3: *V8,
    tail0: *f32,
    tail1: *f32,
    tail2: *f32,
    tail3: *f32,
) void {
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const xv: V8 = x[i..][0..8].*;
        acc0.* = @mulAdd(V8, xv, w0[i..][0..8].*, acc0.*);
        acc1.* = @mulAdd(V8, xv, w1[i..][0..8].*, acc1.*);
        acc2.* = @mulAdd(V8, xv, w2[i..][0..8].*, acc2.*);
        acc3.* = @mulAdd(V8, xv, w3[i..][0..8].*, acc3.*);
    }
    while (i < n) : (i += 1) {
        const xv = x[i];
        tail0.* += xv * w0[i];
        tail1.* += xv * w1[i];
        tail2.* += xv * w2[i];
        tail3.* += xv * w3[i];
    }
}

fn eluInPlace(x: []f32) void {
    const Ctx = struct {
        data: []f32,
        fn run(self: @This(), start: usize, end: usize) void {
            for (self.data[start..end]) |*v| {
                if (v.* < 0.0) {
                    v.* = @exp(v.*) - 1.0;
                }
            }
        }
    };
    parallelFor(x.len, 65536, Ctx{ .data = x }, Ctx.run);
}

inline fn geluTanh(x: f32) f32 {
    const k: f32 = 0.7978845608028654; // sqrt(2 / pi)
    const inner = k * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std.math.tanh(inner));
}

/// StreamingConv1d (stateless fresh state) in `[T, C]` layout.
fn conv1dAlloc(allocator: std.mem.Allocator, layer: *const Conv1dLayer, x: []const f32, t_in: usize) ![]f32 {
    const t_out = t_in / layer.stride;
    const out = try allocator.alloc(f32, t_out * layer.out_c);
    errdefer allocator.free(out);

    const Ctx = struct {
        layer: *const Conv1dLayer,
        x: []const f32,
        out: []f32,

        fn run(self: @This(), t_start: usize, t_end: usize) void {
            const l = self.layer;
            const in_c = l.in_c;
            const out_c = l.out_c;
            const k = l.k;
            const s = l.stride;
            const tp = k - s; // left padding
            const w = l.weight;
            const w_oc_stride = k * in_c;

            if (in_c == 1) {
                for (t_start..t_end) |to| {
                    const dst = self.out[to * out_c ..][0..out_c];
                    const base_p = to * s;
                    if (base_p >= tp) {
                        const x_base = self.x.ptr + (base_p - tp);
                        for (0..out_c) |oc| {
                            var sum: f32 = if (l.bias) |b| b[oc] else 0.0;
                            const w_row = w[oc * k ..][0..k];
                            for (0..k) |ki| {
                                sum += x_base[ki] * w_row[ki];
                            }
                            dst[oc] = sum;
                        }
                    } else {
                        for (0..out_c) |oc| {
                            var sum: f32 = if (l.bias) |b| b[oc] else 0.0;
                            const w_row = w[oc * k ..][0..k];
                            for (0..k) |ki| {
                                const p = base_p + ki;
                                if (p < tp) {
                                    if (l.pad_mode == .replicate) {
                                        sum += self.x[0] * w_row[ki];
                                    }
                                } else {
                                    sum += self.x[p - tp] * w_row[ki];
                                }
                            }
                            dst[oc] = sum;
                        }
                    }
                }
                return;
            }

            // General path: in_c is multiple of 8 (32, 64, 128, 256, 512)
            for (t_start..t_end) |to| {
                const dst = self.out[to * out_c ..][0..out_c];
                const base_p = to * s;
                const no_pad = base_p >= tp;

                var oc: usize = 0;
                while (oc + 4 <= out_c) : (oc += 4) {
                    var acc0: V8 = @splat(0.0);
                    var acc1: V8 = @splat(0.0);
                    var acc2: V8 = @splat(0.0);
                    var acc3: V8 = @splat(0.0);
                    var t0: f32 = if (l.bias) |b| b[oc] else 0.0;
                    var t1: f32 = if (l.bias) |b| b[oc + 1] else 0.0;
                    var t2: f32 = if (l.bias) |b| b[oc + 2] else 0.0;
                    var t3: f32 = if (l.bias) |b| b[oc + 3] else 0.0;

                    const w0 = w.ptr + oc * w_oc_stride;
                    const w1 = w0 + w_oc_stride;
                    const w2 = w1 + w_oc_stride;
                    const w3 = w2 + w_oc_stride;

                    if (no_pad) {
                        const ti_base = base_p - tp;
                        for (0..k) |ki| {
                            const x_ptr = self.x.ptr + (ti_base + ki) * in_c;
                            const k_off = ki * in_c;
                            dot4Accum(x_ptr, w0 + k_off, w1 + k_off, w2 + k_off, w3 + k_off, in_c, &acc0, &acc1, &acc2, &acc3, &t0, &t1, &t2, &t3);
                        }
                    } else {
                        for (0..k) |ki| {
                            const p = base_p + ki;
                            const ti: usize = if (p < tp) blk: {
                                if (l.pad_mode == .constant) continue;
                                break :blk 0;
                            } else p - tp;
                            const x_ptr = self.x.ptr + ti * in_c;
                            const k_off = ki * in_c;
                            dot4Accum(x_ptr, w0 + k_off, w1 + k_off, w2 + k_off, w3 + k_off, in_c, &acc0, &acc1, &acc2, &acc3, &t0, &t1, &t2, &t3);
                        }
                    }
                    dst[oc] = t0 + @reduce(.Add, acc0);
                    dst[oc + 1] = t1 + @reduce(.Add, acc1);
                    dst[oc + 2] = t2 + @reduce(.Add, acc2);
                    dst[oc + 3] = t3 + @reduce(.Add, acc3);
                }
                while (oc < out_c) : (oc += 1) {
                    var sum: f32 = if (l.bias) |b| b[oc] else 0.0;
                    const w_ptr = w.ptr + oc * w_oc_stride;
                    for (0..k) |ki| {
                        const p = base_p + ki;
                        const ti: usize = if (p < tp) blk: {
                            if (l.pad_mode == .constant) continue;
                            break :blk 0;
                        } else p - tp;
                        sum += dotSimd(self.x.ptr + ti * in_c, w_ptr + ki * in_c, in_c);
                    }
                    dst[oc] = sum;
                }
            }
        }
    };

    const work_per_t = layer.k * layer.in_c * layer.out_c;
    const min_t: usize = @max(1, 250_000 / @max(1, work_per_t));
    parallelFor(t_out, min_t, Ctx{ .layer = layer, .x = x, .out = out }, Ctx.run);
    return out;
}

/// StreamingConvTranspose1d (stateless fresh state: truncates last K-S samples) in `[T, C]` layout.
/// Uses gather-style parallelization over `t_out` with 32-channel (4x V8) register blocking.
fn convTr1dAlloc(allocator: std.mem.Allocator, layer: *const ConvTr1dLayer, x: []const f32, t_in: usize) ![]f32 {
    const t_out = t_in * layer.stride;
    const out_c = layer.out_c;

    const out = try allocator.alloc(f32, t_out * out_c);
    errdefer allocator.free(out);

    if (layer.depthwise) {
        // Depthwise: weight is [k, out_c]; x is [t_in, out_c]
        if (layer.bias) |b| {
            for (0..t_out) |to| {
                @memcpy(out[to * out_c ..][0..out_c], b);
            }
        } else {
            @memset(out, 0.0);
        }
        const k = layer.k;
        const s = layer.stride;
        for (0..t_in) |ti| {
            const x_row = x.ptr + ti * out_c;
            const base_t = ti * s;
            for (0..k) |ki| {
                const to = base_t + ki;
                if (to >= t_out) break;
                const y_row = out.ptr + to * out_c;
                const w_row = layer.weight.ptr + ki * out_c;
                var c: usize = 0;
                while (c + 8 <= out_c) : (c += 8) {
                    const xv: V8 = x_row[c..][0..8].*;
                    const wv: V8 = w_row[c..][0..8].*;
                    const yv: V8 = y_row[c..][0..8].*;
                    y_row[c..][0..8].* = @mulAdd(V8, xv, wv, yv);
                }
                while (c < out_c) : (c += 1) {
                    y_row[c] += x_row[c] * w_row[c];
                }
            }
        }
        return out;
    }

    // Standard ConvTranspose1d: weight is [k, in_c, out_c]
    const Ctx = struct {
        layer: *const ConvTr1dLayer,
        x: []const f32,
        out: []f32,

        fn run(self: @This(), t_start: usize, t_end: usize) void {
            const l = self.layer;
            const in_c = l.in_c;
            const oc_n = l.out_c;
            const k = l.k;
            const s = l.stride;
            const w_k_stride = in_c * oc_n;
            const bias = l.bias;

            for (t_start..t_end) |to| {
                const y_row = self.out.ptr + to * oc_n;
                const q = to / s;
                const rem = to % s;

                // 32-channel (4 x V8) register-blocked loop
                var c: usize = 0;
                while (c + 32 <= oc_n) : (c += 32) {
                    var y0: V8 = if (bias) |b| b[c..][0..8].* else @splat(0.0);
                    var y1: V8 = if (bias) |b| b[c + 8 ..][0..8].* else @splat(0.0);
                    var y2: V8 = if (bias) |b| b[c + 16 ..][0..8].* else @splat(0.0);
                    var y3: V8 = if (bias) |b| b[c + 24 ..][0..8].* else @splat(0.0);

                    var m: usize = 0;
                    while (rem + m * s < k and m <= q) : (m += 1) {
                        const ti = q - m;
                        const ki = rem + m * s;
                        const x_row = self.x.ptr + ti * in_c;
                        var w_ptr = l.weight.ptr + ki * w_k_stride + c;
                        for (0..in_c) |ic| {
                            const xv: V8 = @splat(x_row[ic]);
                            y0 = @mulAdd(V8, xv, w_ptr[0..8].*, y0);
                            y1 = @mulAdd(V8, xv, w_ptr[8..16].*, y1);
                            y2 = @mulAdd(V8, xv, w_ptr[16..24].*, y2);
                            y3 = @mulAdd(V8, xv, w_ptr[24..32].*, y3);
                            w_ptr += oc_n;
                        }
                    }

                    y_row[c..][0..8].* = y0;
                    y_row[c + 8 ..][0..8].* = y1;
                    y_row[c + 16 ..][0..8].* = y2;
                    y_row[c + 24 ..][0..8].* = y3;
                }

                // Remaining 8-channel chunks
                while (c + 8 <= oc_n) : (c += 8) {
                    var y0: V8 = if (bias) |b| b[c..][0..8].* else @splat(0.0);
                    var m: usize = 0;
                    while (rem + m * s < k and m <= q) : (m += 1) {
                        const ti = q - m;
                        const ki = rem + m * s;
                        const x_row = self.x.ptr + ti * in_c;
                        var w_ptr = l.weight.ptr + ki * w_k_stride + c;
                        for (0..in_c) |ic| {
                            const xv: V8 = @splat(x_row[ic]);
                            y0 = @mulAdd(V8, xv, w_ptr[0..8].*, y0);
                            w_ptr += oc_n;
                        }
                    }
                    y_row[c..][0..8].* = y0;
                }

                // Scalar tail
                while (c < oc_n) : (c += 1) {
                    var acc: f32 = if (bias) |b| b[c] else 0.0;
                    var m: usize = 0;
                    while (rem + m * s < k and m <= q) : (m += 1) {
                        const ti = q - m;
                        const ki = rem + m * s;
                        const x_row = self.x.ptr + ti * in_c;
                        var w_ptr = l.weight.ptr + ki * w_k_stride + c;
                        for (0..in_c) |ic| {
                            acc += x_row[ic] * w_ptr[0];
                            w_ptr += oc_n;
                        }
                    }
                    y_row[c] = acc;
                }
            }
        }
    };

    const work_per_t = (layer.k / layer.stride) * layer.in_c * out_c;
    const min_t: usize = @max(1, 250_000 / @max(1, work_per_t));
    parallelFor(t_out, min_t, Ctx{ .layer = layer, .x = x, .out = out }, Ctx.run);
    return out;
}

fn resBlockInPlace(allocator: std.mem.Allocator, block: *const ResBlock, x: []f32, t: usize) !void {
    const tmp = try allocator.dupe(f32, x);
    defer allocator.free(tmp);
    eluInPlace(tmp);

    const h = try conv1dAlloc(allocator, &block.conv1, tmp, t);
    defer allocator.free(h);
    eluInPlace(h);

    const v = try conv1dAlloc(allocator, &block.conv2, h, t);
    defer allocator.free(v);

    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const xv: V8 = x[i..][0..8].*;
        const vv: V8 = v[i..][0..8].*;
        x[i..][0..8].* = xv + vv;
    }
    while (i < x.len) : (i += 1) {
        x[i] += v[i];
    }
}

/// Matrix-matrix multiply `out[T, N] = x[T, K] @ w[N, K]^T` (no bias).
fn linearBatch(out: []f32, x: []const f32, w: []const f32, t: usize, k: usize, n: usize) void {
    const Ctx = struct {
        out: []f32,
        x: []const f32,
        w: []const f32,
        k: usize,
        n: usize,

        fn run(self: @This(), t_start: usize, t_end: usize) void {
            const kk = self.k;
            const nn = self.n;
            for (t_start..t_end) |ti| {
                const x_row = self.x.ptr + ti * kk;
                const y_row = self.out.ptr + ti * nn;
                var j: usize = 0;
                while (j + 4 <= nn) : (j += 4) {
                    var acc0: V8 = @splat(0.0);
                    var acc1: V8 = @splat(0.0);
                    var acc2: V8 = @splat(0.0);
                    var acc3: V8 = @splat(0.0);
                    var t0: f32 = 0.0;
                    var t1: f32 = 0.0;
                    var t2: f32 = 0.0;
                    var t3: f32 = 0.0;
                    dot4Accum(
                        x_row,
                        self.w.ptr + j * kk,
                        self.w.ptr + (j + 1) * kk,
                        self.w.ptr + (j + 2) * kk,
                        self.w.ptr + (j + 3) * kk,
                        kk,
                        &acc0,
                        &acc1,
                        &acc2,
                        &acc3,
                        &t0,
                        &t1,
                        &t2,
                        &t3,
                    );
                    y_row[j] = t0 + @reduce(.Add, acc0);
                    y_row[j + 1] = t1 + @reduce(.Add, acc1);
                    y_row[j + 2] = t2 + @reduce(.Add, acc2);
                    y_row[j + 3] = t3 + @reduce(.Add, acc3);
                }
                while (j < nn) : (j += 1) {
                    y_row[j] = dotSimd(x_row, self.w.ptr + j * kk, kk);
                }
            }
        }
    };

    const work_per_t = k * n;
    const min_t: usize = @max(1, 250_000 / @max(1, work_per_t));
    parallelFor(t, min_t, Ctx{ .out = out, .x = x, .w = w, .k = k, .n = n }, Ctx.run);
}

fn layerNormBatch(out: []f32, x: []const f32, w: []const f32, b: []const f32, t: usize, d: usize) void {
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(d));
    for (0..t) |ti| {
        const xr = x.ptr + ti * d;
        const yr = out.ptr + ti * d;

        var sum_v: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= d) : (i += 8) {
            sum_v += xr[i..][0..8].*;
        }
        const mean = @reduce(.Add, sum_v) * inv_d;
        const mean_v: V8 = @splat(mean);

        var var_v: V8 = @splat(0.0);
        i = 0;
        while (i + 8 <= d) : (i += 8) {
            const diff = @as(V8, xr[i..][0..8].*) - mean_v;
            var_v = @mulAdd(V8, diff, diff, var_v);
        }
        const variance = @reduce(.Add, var_v) * inv_d;
        const inv_std: V8 = @splat(1.0 / @sqrt(variance + 1e-5));

        i = 0;
        while (i + 8 <= d) : (i += 8) {
            const xv: V8 = xr[i..][0..8].*;
            const wv: V8 = w[i..][0..8].*;
            const bv: V8 = b[i..][0..8].*;
            yr[i..][0..8].* = @mulAdd(V8, (xv - mean_v) * inv_std, wv, bv);
        }
    }
}

/// Applies interleaved RoPE in-place to `q` and `k` of shape `[T, H, D]`.
fn applyRopeInPlace(q: []f32, k: []f32, t: usize) void {
    const half = HEAD_DIM / 2;
    var freqs: [half]f32 = undefined;
    const log_scale = -@log(ROPE_MAX_PERIOD) * 2.0 / @as(f32, @floatFromInt(HEAD_DIM));
    for (0..half) |d| {
        freqs[d] = @exp(@as(f32, @floatFromInt(d)) * log_scale);
    }

    for (0..t) |ti| {
        const tf: f32 = @floatFromInt(ti);
        var cos_t: [half]f32 = undefined;
        var sin_t: [half]f32 = undefined;
        for (0..half) |d| {
            const angle = freqs[d] * tf;
            cos_t[d] = @cos(angle);
            sin_t[d] = @sin(angle);
        }

        for (0..NUM_HEADS) |h| {
            const base = (ti * NUM_HEADS + h) * HEAD_DIM;
            for (0..half) |d| {
                const c = cos_t[d];
                const s = sin_t[d];
                const qr = q[base + 2 * d];
                const qi = q[base + 2 * d + 1];
                q[base + 2 * d] = qr * c - qi * s;
                q[base + 2 * d + 1] = qr * s + qi * c;

                const kr = k[base + 2 * d];
                const ki = k[base + 2 * d + 1];
                k[base + 2 * d] = kr * c - ki * s;
                k[base + 2 * d + 1] = kr * s + ki * c;
            }
        }
    }
}

fn runTransformer(allocator: std.mem.Allocator, layers: *const [2]TransformerLayer, x: []f32, t: usize) !void {
    const norm_buf = try allocator.alloc(f32, t * MODEL_DIM);
    defer allocator.free(norm_buf);
    const qkv_buf = try allocator.alloc(f32, t * 3 * MODEL_DIM);
    defer allocator.free(qkv_buf);
    const q_buf = try allocator.alloc(f32, t * MODEL_DIM);
    defer allocator.free(q_buf);
    const k_buf = try allocator.alloc(f32, t * MODEL_DIM);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, t * MODEL_DIM);
    defer allocator.free(v_buf);
    const attn_buf = try allocator.alloc(f32, t * MODEL_DIM);
    defer allocator.free(attn_buf);
    const proj_buf = try allocator.alloc(f32, t * MODEL_DIM);
    defer allocator.free(proj_buf);
    const ffn_buf = try allocator.alloc(f32, t * FFN_DIM);
    defer allocator.free(ffn_buf);
    const scores = try allocator.alloc(f32, CONTEXT_LEN);
    defer allocator.free(scores);

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));

    for (layers) |*layer| {
        // --- Self-Attention block ---
        layerNormBatch(norm_buf, x, layer.norm1_w, layer.norm1_b, t, MODEL_DIM);
        linearBatch(qkv_buf, norm_buf, layer.in_proj_w, t, MODEL_DIM, 3 * MODEL_DIM);

        // Split [T, 3 * 512] -> Q, K, V [T, 512]
        for (0..t) |ti| {
            const src = qkv_buf[ti * 3 * MODEL_DIM ..];
            @memcpy(q_buf[ti * MODEL_DIM ..][0..MODEL_DIM], src[0..MODEL_DIM]);
            @memcpy(k_buf[ti * MODEL_DIM ..][0..MODEL_DIM], src[MODEL_DIM .. 2 * MODEL_DIM]);
            @memcpy(v_buf[ti * MODEL_DIM ..][0..MODEL_DIM], src[2 * MODEL_DIM .. 3 * MODEL_DIM]);
        }

        applyRopeInPlace(q_buf, k_buf, t);

        // Causal sliding-window attention (context = 250)
        for (0..t) |tq| {
            const k_start: usize = if (tq >= CONTEXT_LEN) tq + 1 - CONTEXT_LEN else 0;
            const k_len = tq + 1 - k_start;

            for (0..NUM_HEADS) |h| {
                const q_ptr = q_buf.ptr + (tq * NUM_HEADS + h) * HEAD_DIM;
                var max_s: f32 = -std.math.inf(f32);
                for (0..k_len) |j| {
                    const tk = k_start + j;
                    const k_ptr = k_buf.ptr + (tk * NUM_HEADS + h) * HEAD_DIM;
                    const sc = dotSimd(q_ptr, k_ptr, HEAD_DIM) * attn_scale;
                    scores[j] = sc;
                    if (sc > max_s) max_s = sc;
                }

                var sum_exp: f32 = 0.0;
                for (0..k_len) |j| {
                    const e = @exp(scores[j] - max_s);
                    scores[j] = e;
                    sum_exp += e;
                }
                const inv_sum = 1.0 / sum_exp;

                const out_ptr = attn_buf.ptr + (tq * NUM_HEADS + h) * HEAD_DIM;
                @memset(out_ptr[0..HEAD_DIM], 0.0);
                for (0..k_len) |j| {
                    const tk = k_start + j;
                    const v_ptr = v_buf.ptr + (tk * NUM_HEADS + h) * HEAD_DIM;
                    const wv: V8 = @splat(scores[j] * inv_sum);
                    var d: usize = 0;
                    while (d < HEAD_DIM) : (d += 8) {
                        const vv: V8 = v_ptr[d..][0..8].*;
                        const ov: V8 = out_ptr[d..][0..8].*;
                        out_ptr[d..][0..8].* = @mulAdd(V8, wv, vv, ov);
                    }
                }
            }
        }

        linearBatch(proj_buf, attn_buf, layer.out_proj_w, t, MODEL_DIM, MODEL_DIM);
        addScaledResidual(x, proj_buf, layer.ls1, t, MODEL_DIM);

        // --- FFN block ---
        layerNormBatch(norm_buf, x, layer.norm2_w, layer.norm2_b, t, MODEL_DIM);
        linearBatch(ffn_buf, norm_buf, layer.linear1_w, t, MODEL_DIM, FFN_DIM);
        for (ffn_buf) |*v| v.* = geluTanh(v.*);
        linearBatch(proj_buf, ffn_buf, layer.linear2_w, t, FFN_DIM, MODEL_DIM);
        addScaledResidual(x, proj_buf, layer.ls2, t, MODEL_DIM);
    }
}

fn addScaledResidual(x: []f32, update: []const f32, scale: []const f32, t: usize, d: usize) void {
    for (0..t) |ti| {
        const xr = x.ptr + ti * d;
        const ur = update.ptr + ti * d;
        var i: usize = 0;
        while (i + 8 <= d) : (i += 8) {
            const xv: V8 = xr[i..][0..8].*;
            const uv: V8 = ur[i..][0..8].*;
            const sv: V8 = scale[i..][0..8].*;
            xr[i..][0..8].* = @mulAdd(V8, uv, sv, xv);
        }
    }
}

// ---------------------------------------------------------------------------
// Parity & Unit Tests
// ---------------------------------------------------------------------------

fn cosineSim(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xd: f64 = x;
        const yd: f64 = y;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn maxAbsErr(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const e = @abs(x - y);
        if (e > m) m = e;
    }
    return m;
}

test "mimi: parity against pocket-tts reference fixture (encode + decode)" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const tmpdir = std.c.getenv("TMPDIR") orelse return;
    const tmp_slice = std.mem.span(tmpdir);

    const model_path = try std.fmt.allocPrint(alloc, "{s}/z_infer_target/tts-eval-py/models/pocket-ipa/model.safetensors", .{tmp_slice});
    defer alloc.free(model_path);
    const fixture_path = try std.fmt.allocPrint(alloc, "{s}/z_infer_target/w13-fixtures/mimi_parity.safetensors", .{tmp_slice});
    defer alloc.free(fixture_path);

    var mimi = MimiModel.loadFromFile(alloc, io, model_path) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer mimi.deinit();

    var fix = st.SafetensorsFile.open(alloc, io, fixture_path) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer fix.deinit();

    const wav_1s = try (try fix.requireTensor("wav_1s")).copyToF32(alloc);
    defer alloc.free(wav_1s);
    const ref_latents = try (try fix.requireTensor("latents")).copyToF32(alloc);
    defer alloc.free(ref_latents);
    const ref_recon = try (try fix.requireTensor("recon")).copyToF32(alloc);
    defer alloc.free(ref_recon);

    // 1. Encode
    const t0 = std.Io.Clock.awake.now(io);
    const got_latents = try mimi.encodeToLatent(alloc, wav_1s);
    defer alloc.free(got_latents);
    const t1 = std.Io.Clock.awake.now(io);

    try std.testing.expectEqual(ref_latents.len, got_latents.len);
    const lat_cos = cosineSim(got_latents, ref_latents);
    const lat_mae = maxAbsErr(got_latents, ref_latents);

    // 2. Decode
    const n_frames = ref_latents.len / LATENT_DIM;
    const t2 = std.Io.Clock.awake.now(io);
    const got_recon = try mimi.decodeFromLatent(alloc, ref_latents, n_frames);
    defer alloc.free(got_recon);
    const t3 = std.Io.Clock.awake.now(io);

    try std.testing.expectEqual(ref_recon.len, got_recon.len);
    const rec_cos = cosineSim(got_recon, ref_recon);
    const rec_mae = maxAbsErr(got_recon, ref_recon);

    const enc_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
    const dec_ms = @as(f64, @floatFromInt(t2.durationTo(t3).nanoseconds)) / 1e6;
    std.debug.print(
        "\n[mimi parity] latents: cos={d:.6}, max_abs_err={d:.6} (encode {d:.1} ms)\n" ++
            "[mimi parity] recon:   cos={d:.6}, max_abs_err={d:.6} (decode {d:.1} ms)\n",
        .{ lat_cos, lat_mae, enc_ms, rec_cos, rec_mae, dec_ms },
    );

    try std.testing.expect(lat_cos >= 0.999);
    try std.testing.expect(rec_cos >= 0.999);
}
