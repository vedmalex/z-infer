//! Pure-Zig Vocos 24 kHz Neural Vocoder (`charactr/vocos-mel-24khz`).
//!
//! Architecture:
//! - Mel Frontend: 24 kHz, n_fft=1024, hop=256, n_mels=100, HTK (norm=none),
//!   center reflect padding, magnitude spectrum, ln(max(x, 1e-7)).
//! - Backbone: Conv1d(100->512, k=7, pad=3) -> LayerNorm(eps=1e-6)
//!   -> 8x ConvNeXt(dwconv 512 k=7 pad=3 -> LN -> pwconv1 512->1536 -> exact GELU
//!      -> pwconv2 1536->512 -> * gamma + residual)
//!   -> final_layer_norm(eps=1e-6)
//! - Head: Linear(512->1026) -> mag = min(exp(x[0..513]), 100.0), phase = x[513..1026]
//!   -> iSTFT(n_fft=1024, hop=256, periodic Hann, center=True) -> PCM 24 kHz.
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const audio = @import("../core/audio.zig");
const safetensors = @import("../core/safetensors.zig");

pub const SAMPLE_RATE: u32 = 24000;
pub const N_FFT: usize = 1024;
pub const HOP_LENGTH: usize = 256;
pub const N_BINS: usize = N_FFT / 2 + 1; // 513
pub const N_MELS: usize = 100;
pub const DIM: usize = 512;
pub const INTERMEDIATE_DIM: usize = 1536;
pub const NUM_LAYERS: usize = 8;
pub const KERNEL_SIZE: usize = 7;
pub const PAD: usize = 3;
pub const LN_EPS: f32 = 1e-6;

pub const MelSpectrogram = struct {
    /// Channel-major `[N_MELS, n_frames]`, indexed as `data[m * n_frames + t]`.
    data: []f32,
    n_mels: usize,
    n_frames: usize,

    pub fn deinit(self: *MelSpectrogram, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        self.data = &.{};
        self.n_frames = 0;
    }
};

const ConvNeXtBlock = struct {
    /// Transposed to `[KERNEL_SIZE, DIM]` for contiguous SIMD over `DIM`.
    dwconv_weight: []f32,
    dwconv_bias: []f32,
    norm_weight: []f32,
    norm_bias: []f32,
    /// `[INTERMEDIATE_DIM, DIM]`
    pwconv1_weight: []f32,
    pwconv1_bias: []f32,
    /// `[DIM, INTERMEDIATE_DIM]`
    pwconv2_weight: []f32,
    pwconv2_bias: []f32,
    gamma: []f32,

    fn deinit(self: *ConvNeXtBlock, allocator: std.mem.Allocator) void {
        allocator.free(self.dwconv_weight);
        allocator.free(self.dwconv_bias);
        allocator.free(self.norm_weight);
        allocator.free(self.norm_bias);
        allocator.free(self.pwconv1_weight);
        allocator.free(self.pwconv1_bias);
        allocator.free(self.pwconv2_weight);
        allocator.free(self.pwconv2_bias);
        allocator.free(self.gamma);
    }
};

pub const Vocos = struct {
    allocator: std.mem.Allocator,

    /// `[DIM, N_MELS, KERNEL_SIZE]`
    embed_weight: []f32,
    embed_bias: []f32,
    norm_weight: []f32,
    norm_bias: []f32,

    blocks: [NUM_LAYERS]ConvNeXtBlock,

    final_norm_weight: []f32,
    final_norm_bias: []f32,

    /// `[N_BINS * 2, DIM]` = `[1026, 512]`
    head_weight: []f32,
    head_bias: []f32,

    /// `[N_FFT]` periodic Hann window
    istft_window: [N_FFT]f32,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Vocos {
        var sf = try safetensors.SafetensorsFile.open(allocator, io, path);
        defer sf.deinit();
        return loadFromSafetensors(allocator, &sf);
    }

    pub fn loadFromSafetensors(allocator: std.mem.Allocator, sf: *const safetensors.SafetensorsFile) !Vocos {
        var self: Vocos = undefined;
        self.allocator = allocator;

        self.embed_weight = try loadTensorF32(allocator, sf, "backbone.embed.weight", DIM * N_MELS * KERNEL_SIZE);
        errdefer allocator.free(self.embed_weight);
        self.embed_bias = try loadTensorF32(allocator, sf, "backbone.embed.bias", DIM);
        errdefer allocator.free(self.embed_bias);
        self.norm_weight = try loadTensorF32(allocator, sf, "backbone.norm.weight", DIM);
        errdefer allocator.free(self.norm_weight);
        self.norm_bias = try loadTensorF32(allocator, sf, "backbone.norm.bias", DIM);
        errdefer allocator.free(self.norm_bias);

        var loaded_blocks: usize = 0;
        errdefer {
            for (0..loaded_blocks) |b| self.blocks[b].deinit(allocator);
        }

        var name_buf: [128]u8 = undefined;
        for (0..NUM_LAYERS) |i| {
            const dw_name = try std.fmt.bufPrint(&name_buf, "backbone.convnext.{d}.dwconv.weight", .{i});
            const dw_raw = try loadTensorF32(allocator, sf, dw_name, DIM * KERNEL_SIZE);
            defer allocator.free(dw_raw);

            // Transpose [DIM, KERNEL_SIZE] -> [KERNEL_SIZE, DIM] for contiguous SIMD
            const dw_t = try allocator.alloc(f32, KERNEL_SIZE * DIM);
            errdefer allocator.free(dw_t);
            for (0..DIM) |c| {
                for (0..KERNEL_SIZE) |k| {
                    dw_t[k * DIM + c] = dw_raw[c * KERNEL_SIZE + k];
                }
            }

            const dwb_name = try std.fmt.bufPrint(&name_buf, "backbone.convnext.{d}.dwconv.bias", .{i});
            const dw_bias = try loadTensorF32(allocator, sf, dwb_name, DIM);
            errdefer allocator.free(dw_bias);

            const nw_name = try std.fmt.bufPrint(&name_buf, "backbone.convnext.{d}.norm.weight", .{i});
            const norm_w = try loadTensorF32(allocator, sf, nw_name, DIM);
            errdefer allocator.free(norm_w);

            const nb_name = try std.fmt.bufPrint(&name_buf, "backbone.convnext.{d}.norm.bias", .{i});
            const norm_b = try loadTensorF32(allocator, sf, nb_name, DIM);
            errdefer allocator.free(norm_b);

            const pw1w_name = try std.fmt.bufPrint(&name_buf, "backbone.convnext.{d}.pwconv1.weight", .{i});
            const pw1_w = try loadTensorF32(allocator, sf, pw1w_name, INTERMEDIATE_DIM * DIM);
            errdefer allocator.free(pw1_w);

            const pw1b_name = try std.fmt.bufPrint(&name_buf, "backbone.convnext.{d}.pwconv1.bias", .{i});
            const pw1_b = try loadTensorF32(allocator, sf, pw1b_name, INTERMEDIATE_DIM);
            errdefer allocator.free(pw1_b);

            const pw2w_name = try std.fmt.bufPrint(&name_buf, "backbone.convnext.{d}.pwconv2.weight", .{i});
            const pw2_w = try loadTensorF32(allocator, sf, pw2w_name, DIM * INTERMEDIATE_DIM);
            errdefer allocator.free(pw2_w);

            const pw2b_name = try std.fmt.bufPrint(&name_buf, "backbone.convnext.{d}.pwconv2.bias", .{i});
            const pw2_b = try loadTensorF32(allocator, sf, pw2b_name, DIM);
            errdefer allocator.free(pw2_b);

            const g_name = try std.fmt.bufPrint(&name_buf, "backbone.convnext.{d}.gamma", .{i});
            const gamma = try loadTensorF32(allocator, sf, g_name, DIM);
            errdefer allocator.free(gamma);

            self.blocks[i] = .{
                .dwconv_weight = dw_t,
                .dwconv_bias = dw_bias,
                .norm_weight = norm_w,
                .norm_bias = norm_b,
                .pwconv1_weight = pw1_w,
                .pwconv1_bias = pw1_b,
                .pwconv2_weight = pw2_w,
                .pwconv2_bias = pw2_b,
                .gamma = gamma,
            };
            loaded_blocks = i + 1;
        }

        self.final_norm_weight = try loadTensorF32(allocator, sf, "backbone.final_layer_norm.weight", DIM);
        errdefer allocator.free(self.final_norm_weight);
        self.final_norm_bias = try loadTensorF32(allocator, sf, "backbone.final_layer_norm.bias", DIM);
        errdefer allocator.free(self.final_norm_bias);

        self.head_weight = try loadTensorF32(allocator, sf, "head.out.weight", (N_BINS * 2) * DIM);
        errdefer allocator.free(self.head_weight);
        self.head_bias = try loadTensorF32(allocator, sf, "head.out.bias", N_BINS * 2);
        errdefer allocator.free(self.head_bias);

        if (sf.tensors.get("head.istft.window")) |t| {
            const win = try t.copyToF32(allocator);
            defer allocator.free(win);
            if (win.len != N_FFT) return error.InvalidTensorShape;
            @memcpy(&self.istft_window, win);
        } else {
            self.istft_window = comptimeHannWindow();
        }

        return self;
    }

    pub fn deinit(self: *Vocos) void {
        self.allocator.free(self.embed_weight);
        self.allocator.free(self.embed_bias);
        self.allocator.free(self.norm_weight);
        self.allocator.free(self.norm_bias);
        for (&self.blocks) |*b| b.deinit(self.allocator);
        self.allocator.free(self.final_norm_weight);
        self.allocator.free(self.final_norm_bias);
        self.allocator.free(self.head_weight);
        self.allocator.free(self.head_bias);
    }

    /// Extract Vocos 24 kHz log-mel spectrogram `[100, T]` (channel-major) from mono 24 kHz PCM.
    pub fn extractMel(allocator: std.mem.Allocator, samples_24k: []const f32) !MelSpectrogram {
        var lm = try audio.computeLogMel(allocator, samples_24k, audio.MelConfig.vocos24k(null));
        defer lm.deinit(allocator);

        const n_frames = lm.n_frames;
        const out = try allocator.alloc(f32, N_MELS * n_frames);
        errdefer allocator.free(out);

        // Transpose [n_frames, N_MELS] -> [N_MELS, n_frames]
        for (0..n_frames) |t| {
            const src_row = lm.data[t * N_MELS .. (t + 1) * N_MELS];
            for (0..N_MELS) |m| {
                out[m * n_frames + t] = src_row[m];
            }
        }

        return .{
            .data = out,
            .n_mels = N_MELS,
            .n_frames = n_frames,
        };
    }

    /// Decode channel-major log-mel spectrogram `[100, n_frames]` into mono 24 kHz PCM `[]f32`.
    pub fn decode(self: *const Vocos, allocator: std.mem.Allocator, mel: []const f32, n_frames: usize) ![]f32 {
        if (n_frames == 0) return try allocator.alloc(f32, 0);
        if (mel.len != N_MELS * n_frames) return error.InvalidMelShape;

        // 1. backbone.embed: Conv1d(100 -> 512, k=7, pad=3) -> [T, 512]
        var x = try allocator.alloc(f32, n_frames * DIM);
        defer allocator.free(x);
        var buf = try allocator.alloc(f32, n_frames * DIM);
        defer allocator.free(buf);

        // Transpose mel [100, T] -> [T, 100] for cache-friendly conv1d
        const mel_t = try allocator.alloc(f32, n_frames * N_MELS);
        defer allocator.free(mel_t);
        for (0..N_MELS) |c| {
            const src_c = mel[c * n_frames .. (c + 1) * n_frames];
            for (0..n_frames) |t| {
                mel_t[t * N_MELS + c] = src_c[t];
            }
        }

        for (0..n_frames) |t| {
            const out_row = x[t * DIM .. (t + 1) * DIM];
            @memcpy(out_row, self.embed_bias);
            for (0..DIM) |oc| {
                const w_oc = self.embed_weight[oc * N_MELS * KERNEL_SIZE .. (oc + 1) * N_MELS * KERNEL_SIZE];
                var acc: f32 = out_row[oc];
                for (0..KERNEL_SIZE) |k| {
                    const t_in: isize = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - @as(isize, PAD);
                    if (t_in < 0 or t_in >= @as(isize, @intCast(n_frames))) continue;
                    const in_row = mel_t[@as(usize, @intCast(t_in)) * N_MELS ..][0..N_MELS];
                    for (0..N_MELS) |ic| {
                        acc += in_row[ic] * w_oc[ic * KERNEL_SIZE + k];
                    }
                }
                out_row[oc] = acc;
            }
        }

        // 2. backbone.norm: LayerNorm(512, eps=1e-6)
        layerNormInPlace(x, n_frames, self.norm_weight, self.norm_bias);

        // 3. 8x ConvNeXt blocks
        var mid: [INTERMEDIATE_DIM]f32 = undefined;
        var out_tmp: [DIM]f32 = undefined;
        for (&self.blocks) |*blk| {
            // 3a. Depthwise Conv1d(512, k=7, pad=3): x -> buf
            for (0..n_frames) |t| {
                const dst = buf[t * DIM .. (t + 1) * DIM];
                @memcpy(dst, blk.dwconv_bias);
                for (0..KERNEL_SIZE) |k| {
                    const t_in: isize = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - @as(isize, PAD);
                    if (t_in < 0 or t_in >= @as(isize, @intCast(n_frames))) continue;
                    const src = x[@as(usize, @intCast(t_in)) * DIM ..][0..DIM];
                    const wk = blk.dwconv_weight[k * DIM .. (k + 1) * DIM];
                    var c: usize = 0;
                    while (c < DIM) : (c += 8) {
                        const dv: @Vector(8, f32) = dst[c..][0..8].*;
                        const sv: @Vector(8, f32) = src[c..][0..8].*;
                        const wv: @Vector(8, f32) = wk[c..][0..8].*;
                        dst[c..][0..8].* = @mulAdd(@Vector(8, f32), sv, wv, dv);
                    }
                }
            }

            // 3b. LayerNorm + pwconv1 + exact GELU + pwconv2 + gamma + residual
            for (0..n_frames) |t| {
                const h = buf[t * DIM .. (t + 1) * DIM];
                layerNormVec(h, blk.norm_weight, blk.norm_bias);

                // pwconv1: [512] -> [1536] + exact GELU
                linearSimd(h, blk.pwconv1_weight, blk.pwconv1_bias, &mid);
                for (&mid) |*v| {
                    v.* = geluExact(v.*);
                }

                // pwconv2: [1536] -> [512]
                linearSimd(&mid, blk.pwconv2_weight, blk.pwconv2_bias, &out_tmp);

                // x[t] += gamma * out_tmp
                const res = x[t * DIM .. (t + 1) * DIM];
                var c: usize = 0;
                while (c < DIM) : (c += 8) {
                    const rv: @Vector(8, f32) = res[c..][0..8].*;
                    const gv: @Vector(8, f32) = blk.gamma[c..][0..8].*;
                    const ov: @Vector(8, f32) = out_tmp[c..][0..8].*;
                    res[c..][0..8].* = @mulAdd(@Vector(8, f32), gv, ov, rv);
                }
            }
        }

        // 4. backbone.final_layer_norm
        layerNormInPlace(x, n_frames, self.final_norm_weight, self.final_norm_bias);

        // 5. head.out (512 -> 1026) + iSTFT (n_fft=1024, hop=256, center=True)
        return try istftFromFeatures(
            allocator,
            x,
            n_frames,
            self.head_weight,
            self.head_bias,
            &self.istft_window,
        );
    }
};

fn loadTensorF32(
    allocator: std.mem.Allocator,
    sf: *const safetensors.SafetensorsFile,
    name: []const u8,
    expected_len: usize,
) ![]f32 {
    const t = sf.tensors.get(name) orelse return error.MissingTensor;
    const data = try t.copyToF32(allocator);
    if (data.len != expected_len) {
        allocator.free(data);
        return error.InvalidTensorShape;
    }
    return data;
}

fn comptimeHannWindow() [N_FFT]f32 {
    @setEvalBranchQuota(10000);
    var win: [N_FFT]f32 = undefined;
    const n_f: f64 = @floatFromInt(N_FFT);
    for (0..N_FFT) |i| {
        win[i] = @floatCast(0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / n_f));
    }
    return win;
}

inline fn erfApprox(x: f32) f32 {
    const sign: f32 = if (x < 0.0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const poly = t * (0.254829592 +
        t * (-0.284496736 +
        t * (1.421413741 +
        t * (-1.453152027 +
        t * 1.061405429))));
    return sign * (1.0 - poly * @exp(-ax * ax));
}

inline fn geluExact(x: f32) f32 {
    const inv_sqrt2: f32 = 0.7071067811865475;
    return 0.5 * x * (1.0 + erfApprox(x * inv_sqrt2));
}

fn layerNormVec(v: []f32, weight: []const f32, bias: []const f32) void {
    const n = v.len;
    var sum_v: @Vector(8, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        sum_v += v[i..][0..8].*;
    }
    var mean: f32 = @reduce(.Add, sum_v);
    while (i < n) : (i += 1) mean += v[i];
    mean /= @as(f32, @floatFromInt(n));

    const mean_v: @Vector(8, f32) = @splat(mean);
    var var_v: @Vector(8, f32) = @splat(0.0);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const d = v[i..][0..8].* - mean_v;
        var_v += d * d;
    }
    var variance: f32 = @reduce(.Add, var_v);
    while (i < n) : (i += 1) {
        const d = v[i] - mean;
        variance += d * d;
    }
    variance /= @as(f32, @floatFromInt(n));

    const inv_std: f32 = 1.0 / @sqrt(variance + LN_EPS);
    const inv_std_v: @Vector(8, f32) = @splat(inv_std);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const xv: @Vector(8, f32) = v[i..][0..8].*;
        const wv: @Vector(8, f32) = weight[i..][0..8].*;
        const bv: @Vector(8, f32) = bias[i..][0..8].*;
        v[i..][0..8].* = @mulAdd(@Vector(8, f32), (xv - mean_v) * inv_std_v, wv, bv);
    }
    while (i < n) : (i += 1) {
        v[i] = (v[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

fn layerNormInPlace(x: []f32, n_frames: usize, weight: []const f32, bias: []const f32) void {
    for (0..n_frames) |t| {
        layerNormVec(x[t * DIM .. (t + 1) * DIM], weight, bias);
    }
}

fn linearSimd(in: []const f32, weight: []const f32, bias: []const f32, out: []f32) void {
    const in_dim = in.len;
    const out_dim = out.len;
    for (0..out_dim) |o| {
        const w_row = weight[o * in_dim .. (o + 1) * in_dim];
        var acc0: @Vector(8, f32) = @splat(0.0);
        var acc1: @Vector(8, f32) = @splat(0.0);
        var i: usize = 0;
        while (i + 16 <= in_dim) : (i += 16) {
            const x0: @Vector(8, f32) = in[i..][0..8].*;
            const w0: @Vector(8, f32) = w_row[i..][0..8].*;
            const x1: @Vector(8, f32) = in[i + 8 ..][0..8].*;
            const w1: @Vector(8, f32) = w_row[i + 8 ..][0..8].*;
            acc0 = @mulAdd(@Vector(8, f32), x0, w0, acc0);
            acc1 = @mulAdd(@Vector(8, f32), x1, w1, acc1);
        }
        while (i + 8 <= in_dim) : (i += 8) {
            const x0: @Vector(8, f32) = in[i..][0..8].*;
            const w0: @Vector(8, f32) = w_row[i..][0..8].*;
            acc0 = @mulAdd(@Vector(8, f32), x0, w0, acc0);
        }
        var sum: f32 = bias[o] + @reduce(.Add, acc0 + acc1);
        while (i < in_dim) : (i += 1) {
            sum += in[i] * w_row[i];
        }
        out[o] = sum;
    }
}

fn istftFromFeatures(
    allocator: std.mem.Allocator,
    x: []const f32,
    n_frames: usize,
    head_weight: []const f32,
    head_bias: []const f32,
    window: *const [N_FFT]f32,
) ![]f32 {
    const pad: usize = N_FFT / 2; // 512
    if (n_frames <= 1) {
        // With center=True, output_len = (n_frames - 1) * HOP_LENGTH = 0 for n_frames <= 1.
        return try allocator.alloc(f32, 0);
    }

    const full_len: usize = (n_frames - 1) * HOP_LENGTH + N_FFT;
    const out_len: usize = full_len - 2 * pad; // (n_frames - 1) * HOP_LENGTH

    const signal = try allocator.alloc(f32, full_len);
    defer allocator.free(signal);
    @memset(signal, 0.0);

    const win_env = try allocator.alloc(f32, full_len);
    defer allocator.free(win_env);
    @memset(win_env, 0.0);

    var win_sq: [N_FFT]f32 = undefined;
    for (0..N_FFT) |i| {
        win_sq[i] = window[i] * window[i];
    }

    var logits: [N_BINS * 2]f32 = undefined;
    var spec: [N_BINS]audio.Complex = undefined;
    var time_frame: [N_FFT]f32 = undefined;

    for (0..n_frames) |t| {
        const feat = x[t * DIM .. (t + 1) * DIM];
        linearSimd(feat, head_weight, head_bias, &logits);

        for (0..N_BINS) |k| {
            // Vocos ISTFTHead: mag = clip(exp(x[k]), max=1e2)
            const mag: f32 = @min(@exp(@min(logits[k], 10.0)), 100.0);
            const phase: f32 = logits[N_BINS + k];
            spec[k] = .{
                .re = mag * @cos(phase),
                .im = mag * @sin(phase),
            };
        }

        try audio.irfft(&spec, &time_frame);

        const offset = t * HOP_LENGTH;
        var i: usize = 0;
        while (i < N_FFT) : (i += 8) {
            const sv: @Vector(8, f32) = signal[offset + i ..][0..8].*;
            const tv: @Vector(8, f32) = time_frame[i..][0..8].*;
            const wv: @Vector(8, f32) = window[i..][0..8].*;
            signal[offset + i ..][0..8].* = @mulAdd(@Vector(8, f32), tv, wv, sv);

            const ev: @Vector(8, f32) = win_env[offset + i ..][0..8].*;
            const wsqv: @Vector(8, f32) = win_sq[i..][0..8].*;
            win_env[offset + i ..][0..8].* = ev + wsqv;
        }
    }

    const out = try allocator.alloc(f32, out_len);
    errdefer allocator.free(out);
    for (0..out_len) |i| {
        const env = win_env[pad + i];
        out[i] = if (env > 1e-11) signal[pad + i] / env else 0.0;
    }
    return out;
}

/// Pure iSTFT helper for unit testing (takes `[n_frames, N_BINS]` complex spectra).
pub fn istftCenter(
    allocator: std.mem.Allocator,
    specs: []const audio.Complex,
    n_frames: usize,
    window: *const [N_FFT]f32,
) ![]f32 {
    if (n_frames <= 1) return try allocator.alloc(f32, 0);
    if (specs.len != n_frames * N_BINS) return error.InvalidLength;

    const pad: usize = N_FFT / 2;
    const full_len: usize = (n_frames - 1) * HOP_LENGTH + N_FFT;
    const out_len: usize = full_len - 2 * pad;

    const signal = try allocator.alloc(f32, full_len);
    defer allocator.free(signal);
    @memset(signal, 0.0);

    const win_env = try allocator.alloc(f32, full_len);
    defer allocator.free(win_env);
    @memset(win_env, 0.0);

    var time_frame: [N_FFT]f32 = undefined;
    for (0..n_frames) |t| {
        try audio.irfft(specs[t * N_BINS .. (t + 1) * N_BINS], &time_frame);
        const offset = t * HOP_LENGTH;
        for (0..N_FFT) |i| {
            signal[offset + i] += time_frame[i] * window[i];
            win_env[offset + i] += window[i] * window[i];
        }
    }

    const out = try allocator.alloc(f32, out_len);
    errdefer allocator.free(out);
    for (0..out_len) |i| {
        const env = win_env[pad + i];
        out[i] = if (env > 1e-11) signal[pad + i] / env else 0.0;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "Vocos: T=0 and T=1 iSTFT edge cases do not panic or produce NaN" {
    const allocator = std.testing.allocator;
    const win = comptimeHannWindow();

    const out0 = try istftCenter(allocator, &.{}, 0, &win);
    defer allocator.free(out0);
    try std.testing.expectEqual(@as(usize, 0), out0.len);

    var spec1: [N_BINS]audio.Complex = undefined;
    for (&spec1) |*c| c.* = .{ .re = 1.0, .im = 0.0 };
    const out1 = try istftCenter(allocator, &spec1, 1, &win);
    defer allocator.free(out1);
    try std.testing.expectEqual(@as(usize, 0), out1.len);
}

test "Vocos: exact GELU accuracy" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), geluExact(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.84134475), geluExact(1.0), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -0.15865525), geluExact(-1.0), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.9959502), geluExact(3.0), 1e-4);
}

test "Vocos: parity against PyTorch fixture (mel max_abs_err < 1e-4, recon cos >= 0.999)" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const tmpdir = std.c.getenv("TMPDIR");
    const tmp_slice: []const u8 = if (tmpdir) |p| std.mem.span(p) else "/tmp";
    const trimmed = std.mem.trimEnd(u8, tmp_slice, "/");

    const model_path = try std.fmt.allocPrint(allocator, "{s}/z_infer_target/w12-fixtures/vocos_24khz.safetensors", .{trimmed});
    defer allocator.free(model_path);
    const fixture_path = try std.fmt.allocPrint(allocator, "{s}/z_infer_target/w12-fixtures/vocos_parity.safetensors", .{trimmed});
    defer allocator.free(fixture_path);

    var fix = safetensors.SafetensorsFile.open(allocator, io, fixture_path) catch |err| {
        if (err == error.FileNotFound) return error.SkipZigTest;
        return err;
    };
    defer fix.deinit();

    const wav_t = fix.tensors.get("wav_1s") orelse return error.MissingTensor;
    const mel_ref_t = fix.tensors.get("mel") orelse return error.MissingTensor;
    const recon_ref_t = fix.tensors.get("recon") orelse return error.MissingTensor;

    const wav = try wav_t.copyToF32(allocator);
    defer allocator.free(wav);
    const mel_ref = try mel_ref_t.copyToF32(allocator);
    defer allocator.free(mel_ref);
    const recon_ref = try recon_ref_t.copyToF32(allocator);
    defer allocator.free(recon_ref);

    // 1. Mel parity
    var mel_got = try Vocos.extractMel(allocator, wav);
    defer mel_got.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 100), mel_got.n_mels);
    try std.testing.expectEqual(@as(usize, 94), mel_got.n_frames);
    try std.testing.expectEqual(mel_ref.len, mel_got.data.len);

    var max_mel_err: f32 = 0.0;
    for (mel_got.data, mel_ref) |a, b| {
        max_mel_err = @max(max_mel_err, @abs(a - b));
    }
    std.debug.print("\n[Vocos Parity] mel max_abs_err = {e:.4}\n", .{max_mel_err});
    try std.testing.expect(max_mel_err < 1e-4);

    // 2. Vocos decode parity
    var vocos = Vocos.load(allocator, io, model_path) catch |err| {
        if (err == error.FileNotFound) return error.SkipZigTest;
        return err;
    };
    defer vocos.deinit();

    const recon_got = try vocos.decode(allocator, mel_ref, mel_got.n_frames);
    defer allocator.free(recon_got);

    try std.testing.expectEqual(recon_ref.len, recon_got.len);

    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var max_wav_err: f32 = 0.0;
    for (recon_got, recon_ref) |a, b| {
        try std.testing.expect(std.math.isFinite(a));
        dot += @as(f64, a) * @as(f64, b);
        na += @as(f64, a) * @as(f64, a);
        nb += @as(f64, b) * @as(f64, b);
        max_wav_err = @max(max_wav_err, @abs(a - b));
    }
    const cos_sim = dot / (@sqrt(na) * @sqrt(nb));
    std.debug.print("[Vocos Parity] recon cos = {d:.6}, max_abs_err = {e:.4}\n", .{ cos_sim, max_wav_err });
    try std.testing.expect(cos_sim >= 0.999);
}
