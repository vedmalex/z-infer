const std = @import("std");

const Allocator = std.mem.Allocator;

pub const SAMPLE_RATE: u32 = 16000;
pub const WINDOW_SIZE: usize = 512;
pub const CONTEXT_SIZE: usize = 64;
pub const STFT_N_FFT: usize = 256;
pub const STFT_HOP: usize = 128;
pub const STFT_BINS: usize = 129; // 258 / 2
const STFT_BINS_PAD: usize = 136; // 129 rounded up to multiple of 8
pub const LSTM_HIDDEN: usize = 128;
pub const GGML_MAGIC: u32 = 0x67676d6c; // "lmgg"

pub const Error = error{
    InvalidMagic,
    UnsupportedModelType,
    InvalidHeader,
    UnexpectedEof,
    UnsupportedDtype,
    MissingTensor,
    InvalidTensorShape,
};

pub const VadOptions = struct {
    threshold: f32 = 0.5,
    neg_threshold: f32 = 0.35,
    min_speech_ms: u32 = 250,
    min_silence_ms: u32 = 100,
    speech_pad_ms: u32 = 30,
    max_speech_ms: u32 = 0, // 0 = unlimited
};

pub const SpeechSegment = struct {
    start_sample: usize,
    end_sample: usize,
    start_ms: u64,
    end_ms: u64,
};

fn samplesToMs(samples: usize) u64 {
    return (@as(u64, @intCast(samples)) * 1000) / SAMPLE_RATE;
}

fn msToSamples(ms: u32) usize {
    return (@as(usize, ms) * SAMPLE_RATE) / 1000;
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn sigmoidV4(x: @Vector(4, f32)) @Vector(4, f32) {
    const V4 = @Vector(4, f32);
    const one: V4 = @splat(1.0);
    return one / (one + @exp(-x));
}

inline fn tanhV4(x: @Vector(4, f32)) @Vector(4, f32) {
    const V4 = @Vector(4, f32);
    const one: V4 = @splat(1.0);
    const neg_two: V4 = @splat(-2.0);
    const zero: V4 = @splat(0.0);
    const e = @exp(neg_two * @abs(x));
    const mag = (one - e) / (one + e);
    return @select(f32, x < zero, -mag, mag);
}

fn repackConv1dK3(
    allocator: Allocator,
    raw: []const f32,
    comptime out_ch: usize,
    comptime in_ch: usize,
    comptime in_ch_pad: usize,
) Allocator.Error![]f32 {
    const repacked = try allocator.alloc(f32, out_ch * 3 * in_ch_pad);
    @memset(repacked, 0.0);
    for (0..out_ch) |oc| {
        for (0..in_ch) |ic| {
            const src_base = (oc * in_ch + ic) * 3;
            inline for (0..3) |k| {
                repacked[(oc * 3 + k) * in_ch_pad + ic] = raw[src_base + k];
            }
        }
    }
    return repacked;
}

fn repackConv1dK1Center(
    allocator: Allocator,
    raw: []const f32,
    comptime out_ch: usize,
    comptime in_ch: usize,
) Allocator.Error![]f32 {
    const repacked = try allocator.alloc(f32, out_ch * in_ch);
    for (0..out_ch) |oc| {
        for (0..in_ch) |ic| {
            repacked[oc * in_ch + ic] = raw[(oc * in_ch + ic) * 3 + 1];
        }
    }
    return repacked;
}

const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    fn readU32(self: *Reader) Error!u32 {
        if (self.pos + 4 > self.data.len) return Error.UnexpectedEof;
        const v = std.mem.readInt(u32, self.data[self.pos..][0..4], .little);
        self.pos += 4;
        return v;
    }

    fn readBytes(self: *Reader, len: usize) Error![]const u8 {
        if (self.pos + len > self.data.len) return Error.UnexpectedEof;
        const s = self.data[self.pos .. self.pos + len];
        self.pos += len;
        return s;
    }

    fn readTensorF32(self: *Reader, allocator: Allocator, n_elems: usize, ftype: u32) (Error || Allocator.Error)![]f32 {
        const out = try allocator.alloc(f32, n_elems);
        errdefer allocator.free(out);

        switch (ftype) {
            0 => {
                // float32
                const n_bytes = n_elems * 4;
                const raw = try self.readBytes(n_bytes);
                for (0..n_elems) |i| {
                    const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                    out[i] = @bitCast(bits);
                }
            },
            1 => {
                // float16 -> float32
                const n_bytes = n_elems * 2;
                const raw = try self.readBytes(n_bytes);
                for (0..n_elems) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    const h: f16 = @bitCast(bits);
                    out[i] = @floatCast(h);
                }
            },
            else => return Error.UnsupportedDtype,
        }
        return out;
    }
};

pub const SileroVad = struct {
    allocator: Allocator,

    // Weights (all converted to f32 and repacked on load; ~1.1 MB total)
    stft_basis: []f32, // [258, 256]
    enc0_w: []f32, // [128, 3, 136]
    enc0_b: []f32, // [128]
    enc1_w: []f32, // [64, 3, 128]
    enc1_b: []f32, // [64]
    enc2_w: []f32, // [64, 3, 64]
    enc2_b: []f32, // [64]
    enc3_w: []f32, // [128, 64] (k=1 only; in_t=1, out_t=1)
    enc3_b: []f32, // [128]
    lstm_w: []f32, // [512, 256] (row-wise concat of w_ih[512,128] and w_hh[512,128])
    lstm_b: []f32, // [512] (pre-fused b_ih + b_hh)
    final_w: []f32, // [128]
    final_b: f32,

    // Streaming state
    context: [CONTEXT_SIZE]f32 = @splat(0.0),
    h: [LSTM_HIDDEN]f32 = @splat(0.0),
    c: [LSTM_HIDDEN]f32 = @splat(0.0),

    pub fn initFromGgml(allocator: Allocator, io: std.Io, path: []const u8) !SileroVad {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const stat = try file.stat(io);
        if (stat.size == 0 or stat.size > 64 * 1024 * 1024) return Error.InvalidHeader;

        const mapped = try std.posix.mmap(
            null,
            @intCast(stat.size),
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        defer std.posix.munmap(mapped);

        return initFromBytes(allocator, mapped);
    }

    pub fn initFromBytes(allocator: Allocator, bytes: []const u8) !SileroVad {
        var r = Reader{ .data = bytes };

        // 1. Magic
        const magic = try r.readU32();
        if (magic != GGML_MAGIC) return Error.InvalidMagic;

        // 2. Model type
        const type_len = try r.readU32();
        if (type_len == 0 or type_len > 64) return Error.InvalidHeader;
        const model_type = try r.readBytes(type_len);
        if (!std.mem.eql(u8, model_type, "silero-16k")) return Error.UnsupportedModelType;

        // 3. Version (major, minor, patch)
        _ = try r.readU32();
        _ = try r.readU32();
        _ = try r.readU32();

        // 4. Architecture params
        const window_size = try r.readU32();
        const context_size = try r.readU32();
        const n_encoder_layers = try r.readU32();
        if (window_size != WINDOW_SIZE or context_size != CONTEXT_SIZE or n_encoder_layers != 4) {
            return Error.InvalidHeader;
        }

        const expected_in = [4]u32{ 129, 128, 64, 64 };
        const expected_out = [4]u32{ 128, 64, 64, 128 };
        for (0..4) |i| {
            const in_c = try r.readU32();
            const out_c = try r.readU32();
            const k = try r.readU32();
            if (in_c != expected_in[i] or out_c != expected_out[i] or k != 3) {
                return Error.InvalidHeader;
            }
        }

        const lstm_in = try r.readU32();
        const lstm_hid = try r.readU32();
        const final_in = try r.readU32();
        const final_out = try r.readU32();
        if (lstm_in != LSTM_HIDDEN or lstm_hid != LSTM_HIDDEN or final_in != LSTM_HIDDEN or final_out != 1) {
            return Error.InvalidHeader;
        }

        // 5. Load tensors
        var stft_basis: ?[]f32 = null;
        var enc0_w: ?[]f32 = null;
        var enc0_b: ?[]f32 = null;
        var enc1_w: ?[]f32 = null;
        var enc1_b: ?[]f32 = null;
        var enc2_w: ?[]f32 = null;
        var enc2_b: ?[]f32 = null;
        var enc3_w: ?[]f32 = null;
        var enc3_b: ?[]f32 = null;
        var lstm_w_ih: ?[]f32 = null;
        var lstm_w_hh: ?[]f32 = null;
        var lstm_b_ih: ?[]f32 = null;
        var lstm_b_hh: ?[]f32 = null;
        var final_w: ?[]f32 = null;
        var final_b: ?f32 = null;

        errdefer {
            if (stft_basis) |p| allocator.free(p);
            if (enc0_w) |p| allocator.free(p);
            if (enc0_b) |p| allocator.free(p);
            if (enc1_w) |p| allocator.free(p);
            if (enc1_b) |p| allocator.free(p);
            if (enc2_w) |p| allocator.free(p);
            if (enc2_b) |p| allocator.free(p);
            if (enc3_w) |p| allocator.free(p);
            if (enc3_b) |p| allocator.free(p);
            if (lstm_w_ih) |p| allocator.free(p);
            if (lstm_w_hh) |p| allocator.free(p);
            if (lstm_b_ih) |p| allocator.free(p);
            if (lstm_b_hh) |p| allocator.free(p);
            if (final_w) |p| allocator.free(p);
        }

        while (r.pos < r.data.len) {
            const n_dims = try r.readU32();
            const name_len = try r.readU32();
            const ftype = try r.readU32();

            if (n_dims > 4 or name_len == 0 or name_len > 256) return Error.InvalidHeader;

            var n_elems: usize = 1;
            for (0..n_dims) |_| {
                const d = try r.readU32();
                if (d == 0) return Error.InvalidTensorShape;
                n_elems = std.math.mul(usize, n_elems, @intCast(d)) catch return Error.InvalidTensorShape;
            }

            const name = try r.readBytes(name_len);
            const data = try r.readTensorF32(allocator, n_elems, ftype);

            if (std.mem.eql(u8, name, "_model.stft.forward_basis_buffer")) {
                if (n_elems != 258 * 256) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (stft_basis) |old| allocator.free(old);
                stft_basis = data;
            } else if (std.mem.eql(u8, name, "_model.encoder.0.reparam_conv.weight")) {
                if (n_elems != 128 * 129 * 3) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (enc0_w) |old| allocator.free(old);
                enc0_w = data;
            } else if (std.mem.eql(u8, name, "_model.encoder.0.reparam_conv.bias")) {
                if (n_elems != 128) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (enc0_b) |old| allocator.free(old);
                enc0_b = data;
            } else if (std.mem.eql(u8, name, "_model.encoder.1.reparam_conv.weight")) {
                if (n_elems != 64 * 128 * 3) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (enc1_w) |old| allocator.free(old);
                enc1_w = data;
            } else if (std.mem.eql(u8, name, "_model.encoder.1.reparam_conv.bias")) {
                if (n_elems != 64) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (enc1_b) |old| allocator.free(old);
                enc1_b = data;
            } else if (std.mem.eql(u8, name, "_model.encoder.2.reparam_conv.weight")) {
                if (n_elems != 64 * 64 * 3) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (enc2_w) |old| allocator.free(old);
                enc2_w = data;
            } else if (std.mem.eql(u8, name, "_model.encoder.2.reparam_conv.bias")) {
                if (n_elems != 64) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (enc2_b) |old| allocator.free(old);
                enc2_b = data;
            } else if (std.mem.eql(u8, name, "_model.encoder.3.reparam_conv.weight")) {
                if (n_elems != 128 * 64 * 3) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (enc3_w) |old| allocator.free(old);
                enc3_w = data;
            } else if (std.mem.eql(u8, name, "_model.encoder.3.reparam_conv.bias")) {
                if (n_elems != 128) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (enc3_b) |old| allocator.free(old);
                enc3_b = data;
            } else if (std.mem.eql(u8, name, "_model.decoder.rnn.weight_ih")) {
                if (n_elems != 512 * 128) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (lstm_w_ih) |old| allocator.free(old);
                lstm_w_ih = data;
            } else if (std.mem.eql(u8, name, "_model.decoder.rnn.weight_hh")) {
                if (n_elems != 512 * 128) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (lstm_w_hh) |old| allocator.free(old);
                lstm_w_hh = data;
            } else if (std.mem.eql(u8, name, "_model.decoder.rnn.bias_ih")) {
                if (n_elems != 512) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (lstm_b_ih) |old| allocator.free(old);
                lstm_b_ih = data;
            } else if (std.mem.eql(u8, name, "_model.decoder.rnn.bias_hh")) {
                if (n_elems != 512) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (lstm_b_hh) |old| allocator.free(old);
                lstm_b_hh = data;
            } else if (std.mem.eql(u8, name, "_model.decoder.decoder.2.weight")) {
                if (n_elems != 128) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                if (final_w) |old| allocator.free(old);
                final_w = data;
            } else if (std.mem.eql(u8, name, "_model.decoder.decoder.2.bias")) {
                if (n_elems != 1) {
                    allocator.free(data);
                    return Error.InvalidTensorShape;
                }
                final_b = data[0];
                allocator.free(data);
            } else {
                // Unknown extra tensor: skip safely
                allocator.free(data);
            }
        }

        const raw_enc0_w = enc0_w orelse return Error.MissingTensor;
        const raw_enc1_w = enc1_w orelse return Error.MissingTensor;
        const raw_enc2_w = enc2_w orelse return Error.MissingTensor;
        const raw_enc3_w = enc3_w orelse return Error.MissingTensor;
        const raw_lstm_w_ih = lstm_w_ih orelse return Error.MissingTensor;
        const raw_lstm_w_hh = lstm_w_hh orelse return Error.MissingTensor;
        const raw_lstm_b_ih = lstm_b_ih orelse return Error.MissingTensor;
        const raw_lstm_b_hh = lstm_b_hh orelse return Error.MissingTensor;

        const final_stft_basis = stft_basis orelse return Error.MissingTensor;
        const final_enc0_b = enc0_b orelse return Error.MissingTensor;
        const final_enc1_b = enc1_b orelse return Error.MissingTensor;
        const final_enc2_b = enc2_b orelse return Error.MissingTensor;
        const final_enc3_b = enc3_b orelse return Error.MissingTensor;
        const final_final_w = final_w orelse return Error.MissingTensor;
        const final_final_b = final_b orelse return Error.MissingTensor;

        // Repack Conv1d weights to [out_ch][3][in_ch_pad] (and [128][64] for enc3 k=1)
        const repacked_enc0_w = try repackConv1dK3(allocator, raw_enc0_w, 128, STFT_BINS, STFT_BINS_PAD);
        errdefer allocator.free(repacked_enc0_w);

        const repacked_enc1_w = try repackConv1dK3(allocator, raw_enc1_w, 64, 128, 128);
        errdefer allocator.free(repacked_enc1_w);

        const repacked_enc2_w = try repackConv1dK3(allocator, raw_enc2_w, 64, 64, 64);
        errdefer allocator.free(repacked_enc2_w);

        const repacked_enc3_w = try repackConv1dK1Center(allocator, raw_enc3_w, 128, 64);
        errdefer allocator.free(repacked_enc3_w);

        // Concatenate LSTM w_ih + w_hh row-wise into [512][256] and pre-fuse b_ih + b_hh
        const fused_lstm_w = try allocator.alloc(f32, 4 * LSTM_HIDDEN * 2 * LSTM_HIDDEN);
        errdefer allocator.free(fused_lstm_w);
        for (0..4 * LSTM_HIDDEN) |g| {
            const dst = fused_lstm_w[g * 2 * LSTM_HIDDEN ..][0 .. 2 * LSTM_HIDDEN];
            @memcpy(dst[0..LSTM_HIDDEN], raw_lstm_w_ih[g * LSTM_HIDDEN ..][0..LSTM_HIDDEN]);
            @memcpy(dst[LSTM_HIDDEN..][0..LSTM_HIDDEN], raw_lstm_w_hh[g * LSTM_HIDDEN ..][0..LSTM_HIDDEN]);
        }

        const fused_lstm_b = try allocator.alloc(f32, 4 * LSTM_HIDDEN);
        errdefer allocator.free(fused_lstm_b);
        for (0..4 * LSTM_HIDDEN) |g| {
            fused_lstm_b[g] = raw_lstm_b_ih[g] + raw_lstm_b_hh[g];
        }

        // All fallible allocations succeeded; free raw tensors that were repacked/fused
        allocator.free(raw_enc0_w);
        allocator.free(raw_enc1_w);
        allocator.free(raw_enc2_w);
        allocator.free(raw_enc3_w);
        allocator.free(raw_lstm_w_ih);
        allocator.free(raw_lstm_w_hh);
        allocator.free(raw_lstm_b_ih);
        allocator.free(raw_lstm_b_hh);

        return .{
            .allocator = allocator,
            .stft_basis = final_stft_basis,
            .enc0_w = repacked_enc0_w,
            .enc0_b = final_enc0_b,
            .enc1_w = repacked_enc1_w,
            .enc1_b = final_enc1_b,
            .enc2_w = repacked_enc2_w,
            .enc2_b = final_enc2_b,
            .enc3_w = repacked_enc3_w,
            .enc3_b = final_enc3_b,
            .lstm_w = fused_lstm_w,
            .lstm_b = fused_lstm_b,
            .final_w = final_final_w,
            .final_b = final_final_b,
        };
    }

    pub fn deinit(self: *SileroVad) void {
        self.allocator.free(self.stft_basis);
        self.allocator.free(self.enc0_w);
        self.allocator.free(self.enc0_b);
        self.allocator.free(self.enc1_w);
        self.allocator.free(self.enc1_b);
        self.allocator.free(self.enc2_w);
        self.allocator.free(self.enc2_b);
        self.allocator.free(self.enc3_w);
        self.allocator.free(self.enc3_b);
        self.allocator.free(self.lstm_w);
        self.allocator.free(self.lstm_b);
        self.allocator.free(self.final_w);
        self.* = undefined;
    }

    pub fn resetState(self: *SileroVad) void {
        self.context = @splat(0.0);
        self.h = @splat(0.0);
        self.c = @splat(0.0);
    }

    /// Run Conv1d with kernel_size=3, padding=1, stride=S, followed by bias + ReLU.
    /// Input layout: time-major padded [in_t][in_ch_pad], Output layout: [out_t][out_ch].
    /// Weight layout: [out_ch][3][in_ch_pad].
    fn conv1dK3Pad1Relu(
        comptime in_ch_pad: usize,
        comptime out_ch: usize,
        comptime in_t: usize,
        comptime stride: usize,
        input: *const [in_t][in_ch_pad]f32,
        weight: []const f32,
        bias: []const f32,
        output: *[((in_t + 2 - 3) / stride + 1)][out_ch]f32,
    ) void {
        comptime {
            std.debug.assert(in_ch_pad % 8 == 0);
            std.debug.assert(out_ch % 4 == 0);
        }
        const V8 = @Vector(8, f32);
        const out_t = (in_t + 2 - 3) / stride + 1;
        inline for (0..out_t) |ot| {
            var oc: usize = 0;
            while (oc < out_ch) : (oc += 4) {
                var acc0: V8 = @splat(0.0);
                var acc1: V8 = @splat(0.0);
                var acc2: V8 = @splat(0.0);
                var acc3: V8 = @splat(0.0);

                inline for (0..3) |k| {
                    const it: isize = @as(isize, @intCast(ot * stride)) + @as(isize, @intCast(k)) - 1;
                    if (comptime it >= 0 and it < @as(isize, @intCast(in_t))) {
                        const in_row = &input[@intCast(it)];
                        const w0 = weight[((oc + 0) * 3 + k) * in_ch_pad ..][0..in_ch_pad];
                        const w1 = weight[((oc + 1) * 3 + k) * in_ch_pad ..][0..in_ch_pad];
                        const w2 = weight[((oc + 2) * 3 + k) * in_ch_pad ..][0..in_ch_pad];
                        const w3 = weight[((oc + 3) * 3 + k) * in_ch_pad ..][0..in_ch_pad];

                        var ic: usize = 0;
                        while (ic < in_ch_pad) : (ic += 8) {
                            const vx: V8 = in_row[ic..][0..8].*;
                            acc0 += vx * @as(V8, w0[ic..][0..8].*);
                            acc1 += vx * @as(V8, w1[ic..][0..8].*);
                            acc2 += vx * @as(V8, w2[ic..][0..8].*);
                            acc3 += vx * @as(V8, w3[ic..][0..8].*);
                        }
                    }
                }

                output[ot][oc + 0] = @max(0.0, bias[oc + 0] + @reduce(.Add, acc0));
                output[ot][oc + 1] = @max(0.0, bias[oc + 1] + @reduce(.Add, acc1));
                output[ot][oc + 2] = @max(0.0, bias[oc + 2] + @reduce(.Add, acc2));
                output[ot][oc + 3] = @max(0.0, bias[oc + 3] + @reduce(.Add, acc3));
            }
        }
    }

    /// Specialized Conv1d for enc3 (in_t=1, out_t=1, k=1 only) with bias + ReLU.
    fn conv1dK1Relu(
        comptime in_ch: usize,
        comptime out_ch: usize,
        input: *const [in_ch]f32,
        weight: []const f32,
        bias: []const f32,
        output: *[out_ch]f32,
    ) void {
        comptime {
            std.debug.assert(in_ch % 8 == 0);
            std.debug.assert(out_ch % 4 == 0);
        }
        const V8 = @Vector(8, f32);
        var oc: usize = 0;
        while (oc < out_ch) : (oc += 4) {
            var acc0: V8 = @splat(0.0);
            var acc1: V8 = @splat(0.0);
            var acc2: V8 = @splat(0.0);
            var acc3: V8 = @splat(0.0);

            const w0 = weight[(oc + 0) * in_ch ..][0..in_ch];
            const w1 = weight[(oc + 1) * in_ch ..][0..in_ch];
            const w2 = weight[(oc + 2) * in_ch ..][0..in_ch];
            const w3 = weight[(oc + 3) * in_ch ..][0..in_ch];

            var ic: usize = 0;
            while (ic < in_ch) : (ic += 8) {
                const vx: V8 = input[ic..][0..8].*;
                acc0 += vx * @as(V8, w0[ic..][0..8].*);
                acc1 += vx * @as(V8, w1[ic..][0..8].*);
                acc2 += vx * @as(V8, w2[ic..][0..8].*);
                acc3 += vx * @as(V8, w3[ic..][0..8].*);
            }

            output[oc + 0] = @max(0.0, bias[oc + 0] + @reduce(.Add, acc0));
            output[oc + 1] = @max(0.0, bias[oc + 1] + @reduce(.Add, acc1));
            output[oc + 2] = @max(0.0, bias[oc + 2] + @reduce(.Add, acc2));
            output[oc + 3] = @max(0.0, bias[oc + 3] + @reduce(.Add, acc3));
        }
    }

    /// Process a single 512-sample (32 ms @ 16 kHz) PCM chunk and return speech probability in [0, 1].
    pub fn processChunk(self: *SileroVad, pcm_512: *const [WINDOW_SIZE]f32) f32 {
        const V8 = @Vector(8, f32);
        const V4 = @Vector(4, f32);

        // 1. Context (64) + chunk (512) + right reflection pad (64) = 640 samples
        var padded: [CONTEXT_SIZE + WINDOW_SIZE + CONTEXT_SIZE]f32 = undefined;
        @memcpy(padded[0..CONTEXT_SIZE], &self.context);
        @memcpy(padded[CONTEXT_SIZE .. CONTEXT_SIZE + WINDOW_SIZE], pcm_512);
        // Right reflection padding (matches torch.nn.functional.pad(x, (0, 64), mode='reflect'))
        const src_end = CONTEXT_SIZE + WINDOW_SIZE; // 576
        for (0..CONTEXT_SIZE) |i| {
            padded[src_end + i] = padded[src_end - 2 - i];
        }
        // Save last 64 samples of current chunk as next context
        @memcpy(&self.context, pcm_512[WINDOW_SIZE - CONTEXT_SIZE .. WINDOW_SIZE]);

        // 2. Fused 4-frame STFT via forward_basis_buffer [258, 256], stride 128 -> time-major padded [4][136]
        var mag: [4][STFT_BINS_PAD]f32 = undefined;
        inline for (0..4) |t| {
            @memset(mag[t][STFT_BINS..STFT_BINS_PAD], 0.0);
        }
        const f0_slice = padded[0 * STFT_HOP ..][0..STFT_N_FFT];
        const f1_slice = padded[1 * STFT_HOP ..][0..STFT_N_FFT];
        const f2_slice = padded[2 * STFT_HOP ..][0..STFT_N_FFT];
        const f3_slice = padded[3 * STFT_HOP ..][0..STFT_N_FFT];

        for (0..STFT_BINS) |bin| {
            const basis_re = self.stft_basis[bin * STFT_N_FFT ..][0..STFT_N_FFT];
            const basis_im = self.stft_basis[(STFT_BINS + bin) * STFT_N_FFT ..][0..STFT_N_FFT];

            var re0: V8 = @splat(0.0);
            var re1: V8 = @splat(0.0);
            var re2: V8 = @splat(0.0);
            var re3: V8 = @splat(0.0);
            var im0: V8 = @splat(0.0);
            var im1: V8 = @splat(0.0);
            var im2: V8 = @splat(0.0);
            var im3: V8 = @splat(0.0);

            var i: usize = 0;
            while (i < STFT_N_FFT) : (i += 8) {
                const br: V8 = basis_re[i..][0..8].*;
                const bi: V8 = basis_im[i..][0..8].*;
                const x0: V8 = f0_slice[i..][0..8].*;
                const x1: V8 = f1_slice[i..][0..8].*;
                const x2: V8 = f2_slice[i..][0..8].*;
                const x3: V8 = f3_slice[i..][0..8].*;

                re0 += br * x0;
                im0 += bi * x0;
                re1 += br * x1;
                im1 += bi * x1;
                re2 += br * x2;
                im2 += bi * x2;
                re3 += br * x3;
                im3 += bi * x3;
            }

            const sr0 = @reduce(.Add, re0);
            const si0 = @reduce(.Add, im0);
            mag[0][bin] = @sqrt(sr0 * sr0 + si0 * si0);

            const sr1 = @reduce(.Add, re1);
            const si1 = @reduce(.Add, im1);
            mag[1][bin] = @sqrt(sr1 * sr1 + si1 * si1);

            const sr2 = @reduce(.Add, re2);
            const si2 = @reduce(.Add, im2);
            mag[2][bin] = @sqrt(sr2 * sr2 + si2 * si2);

            const sr3 = @reduce(.Add, re3);
            const si3 = @reduce(.Add, im3);
            mag[3][bin] = @sqrt(sr3 * sr3 + si3 * si3);
        }

        // 3. 4 Encoder Conv1d blocks (time-major padded [T][C_pad])
        var enc0: [4][128]f32 = undefined;
        conv1dK3Pad1Relu(STFT_BINS_PAD, 128, 4, 1, &mag, self.enc0_w, self.enc0_b, &enc0);

        var enc1: [2][64]f32 = undefined;
        conv1dK3Pad1Relu(128, 64, 4, 2, &enc0, self.enc1_w, self.enc1_b, &enc1);

        var enc2: [1][64]f32 = undefined;
        conv1dK3Pad1Relu(64, 64, 2, 2, &enc1, self.enc2_w, self.enc2_b, &enc2);

        var enc3: [128]f32 = undefined;
        conv1dK1Relu(64, 128, &enc2[0], self.enc3_w, self.enc3_b, &enc3);

        // 4. Stateful LSTM(128) with PyTorch gate order (i, f, g, o)
        var xh: [2 * LSTM_HIDDEN]f32 = undefined;
        @memcpy(xh[0..LSTM_HIDDEN], &enc3);
        @memcpy(xh[LSTM_HIDDEN..][0..LSTM_HIDDEN], &self.h);

        var gates: [4 * LSTM_HIDDEN]f32 = undefined;
        var g: usize = 0;
        while (g < 4 * LSTM_HIDDEN) : (g += 4) {
            var acc0: V8 = @splat(0.0);
            var acc1: V8 = @splat(0.0);
            var acc2: V8 = @splat(0.0);
            var acc3: V8 = @splat(0.0);

            const w0 = self.lstm_w[(g + 0) * (2 * LSTM_HIDDEN) ..][0 .. 2 * LSTM_HIDDEN];
            const w1 = self.lstm_w[(g + 1) * (2 * LSTM_HIDDEN) ..][0 .. 2 * LSTM_HIDDEN];
            const w2 = self.lstm_w[(g + 2) * (2 * LSTM_HIDDEN) ..][0 .. 2 * LSTM_HIDDEN];
            const w3 = self.lstm_w[(g + 3) * (2 * LSTM_HIDDEN) ..][0 .. 2 * LSTM_HIDDEN];

            var k: usize = 0;
            while (k < 2 * LSTM_HIDDEN) : (k += 8) {
                const vx: V8 = xh[k..][0..8].*;
                acc0 += vx * @as(V8, w0[k..][0..8].*);
                acc1 += vx * @as(V8, w1[k..][0..8].*);
                acc2 += vx * @as(V8, w2[k..][0..8].*);
                acc3 += vx * @as(V8, w3[k..][0..8].*);
            }

            gates[g + 0] = self.lstm_b[g + 0] + @reduce(.Add, acc0);
            gates[g + 1] = self.lstm_b[g + 1] + @reduce(.Add, acc1);
            gates[g + 2] = self.lstm_b[g + 2] + @reduce(.Add, acc2);
            gates[g + 3] = self.lstm_b[g + 3] + @reduce(.Add, acc3);
        }

        var j: usize = 0;
        while (j < LSTM_HIDDEN) : (j += 4) {
            const i_t = sigmoidV4(gates[j..][0..4].*);
            const f_t = sigmoidV4(gates[LSTM_HIDDEN + j ..][0..4].*);
            const g_t = tanhV4(gates[2 * LSTM_HIDDEN + j ..][0..4].*);
            const o_t = sigmoidV4(gates[3 * LSTM_HIDDEN + j ..][0..4].*);
            const c_prev: V4 = self.c[j..][0..4].*;
            const c_new = f_t * c_prev + i_t * g_t;
            self.c[j..][0..4].* = c_new;
            self.h[j..][0..4].* = o_t * tanhV4(c_new);
        }

        // 5. Final Conv (ReLU -> 1x1 conv 128->1 -> sigmoid)
        var acc_v: V8 = @splat(0.0);
        const zero_v: V8 = @splat(0.0);
        var f_i: usize = 0;
        while (f_i < LSTM_HIDDEN) : (f_i += 8) {
            const vh: V8 = self.h[f_i..][0..8].*;
            const vw: V8 = self.final_w[f_i..][0..8].*;
            acc_v += vw * @max(zero_v, vh);
        }
        return sigmoid(self.final_b + @reduce(.Add, acc_v));
    }

    /// Detect speech segments in a 16 kHz mono f32 PCM buffer.
    pub fn detectSegments(
        self: *SileroVad,
        allocator: Allocator,
        pcm_16k: []const f32,
        opts: VadOptions,
    ) ![]SpeechSegment {
        self.resetState();

        var seg = Segmenter.init(opts);
        var out: std.ArrayList(SpeechSegment) = .empty;
        errdefer out.deinit(allocator);

        var offset: usize = 0;
        while (offset + WINDOW_SIZE <= pcm_16k.len) : (offset += WINDOW_SIZE) {
            const p = self.processChunk(pcm_16k[offset..][0..WINDOW_SIZE]);
            if (seg.pushProb(p, WINDOW_SIZE)) |s| {
                try out.append(allocator, clampSegment(s, pcm_16k.len));
            }
        }
        if (offset < pcm_16k.len) {
            const avail = pcm_16k.len - offset;
            var tail: [WINDOW_SIZE]f32 = @splat(0.0);
            @memcpy(tail[0..avail], pcm_16k[offset..]);
            const p = self.processChunk(&tail);
            if (seg.pushProb(p, avail)) |s| {
                try out.append(allocator, clampSegment(s, pcm_16k.len));
            }
        }

        if (seg.flush()) |s| {
            try out.append(allocator, clampSegment(s, pcm_16k.len));
        }

        return out.toOwnedSlice(allocator);
    }
};

fn clampSegment(seg: SpeechSegment, total_samples: usize) SpeechSegment {
    const start = @min(seg.start_sample, total_samples);
    const end = @min(seg.end_sample, total_samples);
    return .{
        .start_sample = start,
        .end_sample = end,
        .start_ms = samplesToMs(start),
        .end_ms = samplesToMs(end),
    };
}

/// Streaming hysteresis segmenter for Silero VAD probabilities.
pub const Segmenter = struct {
    opts: VadOptions,
    min_speech_samples: usize,
    min_silence_samples: usize,
    speech_pad_samples: usize,
    max_speech_samples: usize,

    triggered: bool = false,
    speech_start: usize = 0,
    temp_end: ?usize = null,
    current_sample: usize = 0,

    pub fn init(opts: VadOptions) Segmenter {
        return .{
            .opts = opts,
            .min_speech_samples = msToSamples(opts.min_speech_ms),
            .min_silence_samples = msToSamples(opts.min_silence_ms),
            .speech_pad_samples = msToSamples(opts.speech_pad_ms),
            .max_speech_samples = if (opts.max_speech_ms > 0) msToSamples(opts.max_speech_ms) else 0,
        };
    }

    pub fn reset(self: *Segmenter) void {
        self.triggered = false;
        self.speech_start = 0;
        self.temp_end = null;
        self.current_sample = 0;
    }

    /// Feed one chunk's speech probability and sample count.
    /// Returns a completed `SpeechSegment` when a speech region ends.
    pub fn pushProb(self: *Segmenter, prob: f32, chunk_samples: usize) ?SpeechSegment {
        const chunk_start = self.current_sample;
        const chunk_end = chunk_start + chunk_samples;
        self.current_sample = chunk_end;

        var emitted: ?SpeechSegment = null;

        if (prob >= self.opts.threshold) {
            if (!self.triggered) {
                self.triggered = true;
                self.speech_start = chunk_start;
                self.temp_end = null;
            } else {
                self.temp_end = null;
            }
        } else if (prob < self.opts.neg_threshold and self.triggered) {
            if (self.temp_end == null) {
                self.temp_end = chunk_start;
            }
            const silence_dur = chunk_end - self.temp_end.?;
            if (silence_dur >= self.min_silence_samples) {
                emitted = self.finishSegment(self.speech_start, self.temp_end.?);
                self.triggered = false;
                self.temp_end = null;
                return emitted;
            }
        }

        if (self.triggered and self.max_speech_samples > 0) {
            if (chunk_end - self.speech_start >= self.max_speech_samples) {
                emitted = self.finishSegment(self.speech_start, chunk_end);
                self.speech_start = chunk_end;
                self.temp_end = null;
            }
        }

        return emitted;
    }

    /// Flush any open speech segment at end-of-stream.
    pub fn flush(self: *Segmenter) ?SpeechSegment {
        if (!self.triggered) return null;
        const end = self.temp_end orelse self.current_sample;
        const emitted = self.finishSegment(self.speech_start, end);
        self.triggered = false;
        self.temp_end = null;
        return emitted;
    }

    fn finishSegment(self: *const Segmenter, raw_start: usize, raw_end: usize) ?SpeechSegment {
        if (raw_end <= raw_start) return null;
        if (raw_end - raw_start < self.min_speech_samples) return null;

        const padded_start = raw_start -| self.speech_pad_samples;
        const padded_end = raw_end + self.speech_pad_samples;
        return .{
            .start_sample = padded_start,
            .end_sample = padded_end,
            .start_ms = samplesToMs(padded_start),
            .end_ms = samplesToMs(padded_end),
        };
    }
};

// ============================================================================
// Tests
// ============================================================================

test "Segmenter hysteresis, min_speech_ms, min_silence_ms, speech_pad_ms" {
    // 512 samples = 32 ms @ 16 kHz.
    // min_speech_ms = 96 ms (3 chunks), min_silence_ms = 64 ms (2 chunks), speech_pad_ms = 32 ms (1 chunk).
    var seg = Segmenter.init(.{
        .threshold = 0.5,
        .neg_threshold = 0.35,
        .min_speech_ms = 96,
        .min_silence_ms = 64,
        .speech_pad_ms = 32,
    });

    // 2 chunks of silence
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.1, 512));
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.2, 512));

    // Short spike (1 chunk >= 0.5) followed by 2 chunks < 0.35 -> filtered out by min_speech_ms
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.8, 512));
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.1, 512));
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.1, 512));

    // Real speech: starts at chunk 5 (sample 2560), dips to 0.4 (hysteresis keeps it active!),
    // brief silence of 1 chunk (32 ms < 64 ms) merged, then continues, then 2 chunks of silence closes it.
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.9, 512)); // chunk 5: 2560..3072
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.4, 512)); // chunk 6: hysteresis zone
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.1, 512)); // chunk 7: 32ms silence (<64ms)
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.8, 512)); // chunk 8: speech resumes
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.pushProb(0.1, 512)); // chunk 9: silence starts at 4608
    const s = seg.pushProb(0.1, 512) orelse return error.TestExpectedEqual; // chunk 10: 64ms silence reached

    // raw_start = 2560, raw_end = 4608; pad = 512 -> [2048, 5120]
    try std.testing.expectEqual(@as(usize, 2048), s.start_sample);
    try std.testing.expectEqual(@as(usize, 5120), s.end_sample);
    try std.testing.expectEqual(@as(u64, 128), s.start_ms);
    try std.testing.expectEqual(@as(u64, 320), s.end_ms);
    try std.testing.expectEqual(@as(?SpeechSegment, null), seg.flush());
}

test "SileroVad real-weights v6.2.0: silence vs voiced speech + state reset determinism" {
    const model_path = "/Users/vedmalex/work/AI/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin";
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var vad = try SileroVad.initFromGgml(std.testing.allocator, io, model_path);
    defer vad.deinit();

    // 1. Silence -> p < 0.05
    const silence: [WINDOW_SIZE]f32 = @splat(0.0);
    var p_sil: f32 = 1.0;
    for (0..8) |_| {
        p_sil = vad.processChunk(&silence);
    }
    try std.testing.expect(p_sil < 0.05);

    // 2. Real speech (whisper.cpp samples/jfk.wav: 16kHz 16-bit mono PCM) -> p > 0.5 & segments detected
    const jfk_path = "/Users/vedmalex/work/AI/whisper.cpp/samples/jfk.wav";
    const jfk_file = try std.Io.Dir.cwd().openFile(io, jfk_path, .{ .mode = .read_only });
    defer jfk_file.close(io);
    const jfk_stat = try jfk_file.stat(io);
    const jfk_bytes = try std.testing.allocator.alloc(u8, @intCast(jfk_stat.size));
    defer std.testing.allocator.free(jfk_bytes);
    _ = try jfk_file.readPositionalAll(io, jfk_bytes, 0);

    // Find "data" chunk in WAV
    var data_off: usize = 12;
    var data_len: usize = 0;
    while (data_off + 8 <= jfk_bytes.len) {
        const chunk_id = jfk_bytes[data_off .. data_off + 4];
        const chunk_sz = std.mem.readInt(u32, jfk_bytes[data_off + 4 ..][0..4], .little);
        if (std.mem.eql(u8, chunk_id, "data")) {
            data_off += 8;
            data_len = @min(@as(usize, chunk_sz), jfk_bytes.len - data_off);
            break;
        }
        data_off += 8 + chunk_sz;
    }
    const n_samples = data_len / 2;
    const pcm = try std.testing.allocator.alloc(f32, n_samples);
    defer std.testing.allocator.free(pcm);
    for (0..n_samples) |i| {
        const s = std.mem.readInt(i16, jfk_bytes[data_off + i * 2 ..][0..2], .little);
        pcm[i] = @as(f32, @floatFromInt(s)) / 32768.0;
    }

    vad.resetState();
    var p_max: f32 = 0.0;
    var chunk: [WINDOW_SIZE]f32 = undefined;
    var off: usize = 0;
    while (off + WINDOW_SIZE <= pcm.len) : (off += WINDOW_SIZE) {
        @memcpy(&chunk, pcm[off .. off + WINDOW_SIZE]);
        const p = vad.processChunk(&chunk);
        if (p > p_max) p_max = p;
    }
    try std.testing.expect(p_max > 0.5);

    const segs = try vad.detectSegments(std.testing.allocator, pcm, .{});
    defer std.testing.allocator.free(segs);
    const expected_segs = [_][2]u64{
        .{ 322, 2270 },
        .{ 3266, 3870 },
        .{ 3938, 4446 },
        .{ 5378, 7678 },
        .{ 8162, 10622 },
    };
    try std.testing.expectEqual(expected_segs.len, segs.len);
    for (expected_segs, segs) |exp, got| {
        try std.testing.expectEqual(exp[0], got.start_ms);
        try std.testing.expectEqual(exp[1], got.end_ms);
    }

    // 3. State reset determinism: identical input after resetState() yields bit-exact probability
    vad.resetState();
    const p1 = vad.processChunk(&chunk);
    const p2 = vad.processChunk(&silence);

    vad.resetState();
    const p1_repeat = vad.processChunk(&chunk);
    const p2_repeat = vad.processChunk(&silence);

    try std.testing.expectEqual(p1, p1_repeat);
    try std.testing.expectEqual(p2, p2_repeat);
}
