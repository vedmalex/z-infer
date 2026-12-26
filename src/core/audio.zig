//! Pure-Zig Audio DSP: WAV/PCM decoder, 16 kHz resampler, radix-2 + mixed-radix (400) RFFT,
//! STFT, and Log-Mel filterbank (NeMo 128-mel and Whisper 80/128-mel presets).
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");

// ---------------------------------------------------------------------------
// 1. WAV / PCM Decoder
// ---------------------------------------------------------------------------

pub const WavError = error{
    NotRiffWave,
    UnsupportedFormat,
    TruncatedData,
};

pub const WavAudio = struct {
    samples: []f32,
    sample_rate: u32,
    channels: u16,

    pub fn deinit(self: *WavAudio, allocator: std.mem.Allocator) void {
        allocator.free(self.samples);
        self.samples = &.{};
    }
};

const KSDATAFORMAT_SUBTYPE_TAIL = [14]u8{
    0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x80, 0x00,
    0x00, 0xaa, 0x00, 0x38,
    0x9b, 0x71,
};

const SampleEncoding = enum {
    pcm16,
    pcm24,
    float32,
};

/// Decode a RIFF/WAVE byte buffer into mono f32 samples in [-1.0, 1.0].
/// Supports arbitrary chunk ordering (`fmt `, `data`, skipping `LIST`/`JUNK`/`fact`/unknown),
/// PCM 16-bit, PCM 24-bit, IEEE float 32-bit, and WAVE_FORMAT_EXTENSIBLE (0xFFFE).
pub fn decodeWav(allocator: std.mem.Allocator, bytes: []const u8) (WavError || std.mem.Allocator.Error)!WavAudio {
    if (bytes.len < 12) return error.NotRiffWave;
    if (!std.mem.eql(u8, bytes[0..4], "RIFF") or !std.mem.eql(u8, bytes[8..12], "WAVE")) {
        return error.NotRiffWave;
    }

    var has_fmt = false;
    var encoding: SampleEncoding = .pcm16;
    var num_channels: u16 = 0;
    var sample_rate: u32 = 0;
    var data_chunk: ?[]const u8 = null;

    var pos: usize = 12;
    while (pos + 8 <= bytes.len) {
        const chunk_id = bytes[pos .. pos + 4];
        const chunk_size: usize = std.mem.readInt(u32, bytes[pos + 4 ..][0..4], .little);
        const data_start = pos + 8;

        if (chunk_size > bytes.len - data_start) {
            return error.TruncatedData;
        }

        const chunk_data = bytes[data_start .. data_start + chunk_size];

        if (std.mem.eql(u8, chunk_id, "fmt ")) {
            if (chunk_data.len < 16) return error.TruncatedData;

            var audio_format = std.mem.readInt(u16, chunk_data[0..2], .little);
            num_channels = std.mem.readInt(u16, chunk_data[2..4], .little);
            sample_rate = std.mem.readInt(u32, chunk_data[4..8], .little);
            const bits_per_sample = std.mem.readInt(u16, chunk_data[14..16], .little);

            if (num_channels == 0 or sample_rate == 0) {
                return error.UnsupportedFormat;
            }

            if (audio_format == 0xFFFE) {
                if (chunk_data.len < 40) return error.TruncatedData;
                const sub_format = std.mem.readInt(u16, chunk_data[24..26], .little);
                if (!std.mem.eql(u8, chunk_data[26..40], &KSDATAFORMAT_SUBTYPE_TAIL)) {
                    return error.UnsupportedFormat;
                }
                audio_format = sub_format;
            }

            encoding = if (audio_format == 1 and bits_per_sample == 16)
                .pcm16
            else if (audio_format == 1 and bits_per_sample == 24)
                .pcm24
            else if (audio_format == 3 and bits_per_sample == 32)
                .float32
            else
                return error.UnsupportedFormat;

            has_fmt = true;
        } else if (std.mem.eql(u8, chunk_id, "data")) {
            data_chunk = chunk_data;
        }

        const pad: usize = chunk_size & 1;
        const advance = chunk_size + pad;
        if (advance > bytes.len - data_start) {
            pos = bytes.len;
        } else {
            pos = data_start + advance;
        }
    }

    if (!has_fmt or data_chunk == null) {
        return error.TruncatedData;
    }

    const raw = data_chunk.?;
    const bytes_per_sample: usize = switch (encoding) {
        .pcm16 => 2,
        .pcm24 => 3,
        .float32 => 4,
    };
    const frame_bytes = @as(usize, num_channels) * bytes_per_sample;
    if (frame_bytes == 0 or (raw.len % frame_bytes) != 0) {
        return error.TruncatedData;
    }

    const num_frames = raw.len / frame_bytes;
    const samples = try allocator.alloc(f32, num_frames);
    errdefer allocator.free(samples);

    if (encoding == .pcm16 and num_channels == 1) {
        const scale: @Vector(8, f32) = @splat(1.0 / 32768.0);
        var f: usize = 0;
        while (f + 8 <= num_frames) : (f += 8) {
            const base = f * 2;
            const v_i16: @Vector(8, i16) = .{
                std.mem.readInt(i16, raw[base + 0 ..][0..2], .little),
                std.mem.readInt(i16, raw[base + 2 ..][0..2], .little),
                std.mem.readInt(i16, raw[base + 4 ..][0..2], .little),
                std.mem.readInt(i16, raw[base + 6 ..][0..2], .little),
                std.mem.readInt(i16, raw[base + 8 ..][0..2], .little),
                std.mem.readInt(i16, raw[base + 10 ..][0..2], .little),
                std.mem.readInt(i16, raw[base + 12 ..][0..2], .little),
                std.mem.readInt(i16, raw[base + 14 ..][0..2], .little),
            };
            const v_f32: @Vector(8, f32) = @floatFromInt(v_i16);
            samples[f..][0..8].* = v_f32 * scale;
        }
        while (f < num_frames) : (f += 1) {
            const s = std.mem.readInt(i16, raw[f * 2 ..][0..2], .little);
            samples[f] = @as(f32, @floatFromInt(s)) * (1.0 / 32768.0);
        }
    } else {
        const inv_ch: f32 = 1.0 / @as(f32, @floatFromInt(num_channels));
        var offset: usize = 0;
        for (0..num_frames) |f| {
            var sum: f32 = 0.0;
            for (0..num_channels) |_| {
                const val: f32 = switch (encoding) {
                    .pcm16 => blk: {
                        const s = std.mem.readInt(i16, raw[offset..][0..2], .little);
                        break :blk @as(f32, @floatFromInt(s)) / 32768.0;
                    },
                    .pcm24 => blk: {
                        const b0: u32 = raw[offset];
                        const b1: u32 = raw[offset + 1];
                        const b2: u32 = raw[offset + 2];
                        const packed_u24: u32 = b0 | (b1 << 8) | (b2 << 16);
                        const signed: i32 = @as(i32, @bitCast(packed_u24 << 8)) >> 8;
                        break :blk @as(f32, @floatFromInt(signed)) / 8388608.0;
                    },
                    .float32 => blk: {
                        const bits = std.mem.readInt(u32, raw[offset..][0..4], .little);
                        const v: f32 = @bitCast(bits);
                        break :blk std.math.clamp(v, -1.0, 1.0);
                    },
                };
                sum += val;
                offset += bytes_per_sample;
            }
            samples[f] = sum * inv_ch;
        }
    }

    return .{
        .samples = samples,
        .sample_rate = sample_rate,
        .channels = num_channels,
    };
}

/// Encode mono f32 samples in [-1.0, 1.0] into a 16-bit PCM RIFF/WAVE byte buffer.
pub fn encodeWavPcm16(allocator: std.mem.Allocator, samples: []const f32, sample_rate: u32) ![]u8 {
    const data_bytes: u32 = std.math.cast(u32, samples.len * 2) orelse return error.Overflow;
    const total_bytes: usize = 44 + @as(usize, data_bytes);
    const buf = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(buf);

    @memcpy(buf[0..4], "RIFF");
    std.mem.writeInt(u32, buf[4..8], 36 + data_bytes, .little);
    @memcpy(buf[8..12], "WAVE");
    @memcpy(buf[12..16], "fmt ");
    std.mem.writeInt(u32, buf[16..20], 16, .little); // PCM fmt chunk size
    std.mem.writeInt(u16, buf[20..22], 1, .little); // PCM format
    std.mem.writeInt(u16, buf[22..24], 1, .little); // mono
    std.mem.writeInt(u32, buf[24..28], sample_rate, .little);
    std.mem.writeInt(u32, buf[28..32], sample_rate * 2, .little); // byte rate
    std.mem.writeInt(u16, buf[32..34], 2, .little); // block align
    std.mem.writeInt(u16, buf[34..36], 16, .little); // bits per sample
    @memcpy(buf[36..40], "data");
    std.mem.writeInt(u32, buf[40..44], data_bytes, .little);

    for (samples, 0..) |s, idx| {
        const clamped = std.math.clamp(s, -1.0, 1.0);
        const scaled = clamped * 32767.0;
        const v: i16 = @intFromFloat(std.math.clamp(scaled, -32768.0, 32767.0));
        std.mem.writeInt(i16, buf[44 + idx * 2 ..][0..2], v, .little);
    }
    return buf;
}

/// Write mono f32 samples in [-1.0, 1.0] as a 16-bit PCM WAV file.
pub fn writeWavFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, samples: []const f32, sample_rate: u32) !void {
    const bytes = try encodeWavPcm16(allocator, samples, sample_rate);
    defer allocator.free(bytes);

    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var wbuf: [4096]u8 = undefined;
    var writer = file.writer(io, &wbuf);
    try writer.interface.writeAll(bytes);
    try writer.interface.flush();
}

/// Read and decode a WAV file from disk using zero-copy mmap.
pub fn readWavFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !WavAudio {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);

    const stat = try file.stat(io);
    const file_size: usize = @intCast(stat.size);
    if (file_size < 12) return error.NotRiffWave;

    const mapped = try std.posix.mmap(
        null,
        file_size,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        file.handle,
        0,
    );
    defer std.posix.munmap(mapped);

    return decodeWav(allocator, mapped);
}

// ---------------------------------------------------------------------------
// 2. Resampler -> 16 kHz
// ---------------------------------------------------------------------------

/// Resample mono f32 audio from `src_rate` to 16000 Hz.
/// Uses Hann-windowed sinc low-pass anti-aliasing when downsampling,
/// and linear interpolation when upsampling.
pub fn resampleTo16k(allocator: std.mem.Allocator, samples: []const f32, src_rate: u32) ![]f32 {
    if (src_rate == 0) return error.UnsupportedFormat;
    if (samples.len == 0) return try allocator.alloc(f32, 0);
    if (src_rate == 16000) return try allocator.dupe(f32, samples);

    const dst_rate: f64 = 16000.0;
    const src_f: f64 = @floatFromInt(src_rate);
    const ratio: f64 = src_f / dst_rate;
    const out_len: usize = @max(1, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(samples.len)) / ratio))));

    const out = try allocator.alloc(f32, out_len);
    errdefer allocator.free(out);

    if (src_rate > 16000) {
        // Downsampling: precomputed polyphase Hann-windowed sinc FIR table (0 runtime trig in sample loop)
        const cutoff: f64 = 0.45 / ratio;
        const radius_u: usize = @min(@as(usize, 24), @as(usize, @intFromFloat(@ceil(3.0 * ratio))));
        const radius_i: isize = @intCast(radius_u);
        const radius_f: f64 = @floatFromInt(radius_i);
        const taps: usize = 2 * radius_u + 1;
        const n_in: isize = @intCast(samples.len);

        const g = std.math.gcd(src_rate, @as(u32, 16000));
        const exact_phases: usize = 16000 / g;
        const is_exact = exact_phases <= 256;
        const num_phases: usize = if (is_exact) exact_phases else 64;
        const table_phases: usize = if (is_exact) num_phases else num_phases + 1;
        const step_num: usize = src_rate / g;

        const raw_table = try allocator.alloc(f32, table_phases * taps);
        defer allocator.free(raw_table);
        const norm_table = try allocator.alloc(f32, table_phases * taps);
        defer allocator.free(norm_table);

        for (0..table_phases) |p| {
            const frac: f64 = @as(f64, @floatFromInt(p)) / @as(f64, @floatFromInt(num_phases));
            const row_raw = raw_table[p * taps .. (p + 1) * taps];
            const row_norm = norm_table[p * taps .. (p + 1) * taps];
            var w_sum: f64 = 0.0;
            for (0..taps) |t_idx| {
                const k: isize = @as(isize, @intCast(t_idx)) - radius_i;
                const d = @as(f64, @floatFromInt(k)) - frac;
                var w: f64 = 0.0;
                if (@abs(d) <= radius_f) {
                    const win = 0.5 * (1.0 + @cos(std.math.pi * d / radius_f));
                    const x = 2.0 * std.math.pi * cutoff * d;
                    const sinc = if (@abs(x) < 1e-12) 1.0 else @sin(x) / x;
                    w = win * sinc;
                }
                row_raw[t_idx] = @floatCast(w);
                w_sum += w;
            }
            const inv_sum: f32 = if (w_sum > 0.0) @floatCast(1.0 / w_sum) else 0.0;
            for (0..taps) |t_idx| {
                row_norm[t_idx] = row_raw[t_idx] * inv_sum;
            }
        }

        const num_phases_f: f64 = @floatFromInt(num_phases);
        for (0..out_len) |i| {
            var center_idx: isize = undefined;
            var phase_idx: usize = undefined;
            if (is_exact) {
                const num = i * step_num;
                center_idx = @intCast(num / exact_phases);
                phase_idx = num % exact_phases;
            } else {
                const center: f64 = @as(f64, @floatFromInt(i)) * ratio;
                const c_floor = @floor(center);
                center_idx = @intFromFloat(c_floor);
                phase_idx = @intFromFloat(@round((center - c_floor) * num_phases_f));
            }

            if (center_idx >= radius_i and center_idx + radius_i < n_in) {
                const base: usize = @intCast(center_idx - radius_i);
                const w_row = norm_table[phase_idx * taps .. (phase_idx + 1) * taps];
                const s_slice = samples[base .. base + taps];

                var acc_v: @Vector(4, f32) = @splat(0.0);
                var t_idx: usize = 0;
                while (t_idx + 4 <= taps) : (t_idx += 4) {
                    const sv: @Vector(4, f32) = s_slice[t_idx..][0..4].*;
                    const wv: @Vector(4, f32) = w_row[t_idx..][0..4].*;
                    acc_v += sv * wv;
                }
                var acc: f32 = @reduce(.Add, acc_v);
                while (t_idx < taps) : (t_idx += 1) {
                    acc += s_slice[t_idx] * w_row[t_idx];
                }
                out[i] = acc;
            } else {
                const w_row = raw_table[phase_idx * taps .. (phase_idx + 1) * taps];
                var acc: f32 = 0.0;
                var w_sum: f32 = 0.0;
                for (0..taps) |t_idx| {
                    const idx = center_idx + @as(isize, @intCast(t_idx)) - radius_i;
                    if (idx < 0 or idx >= n_in) continue;
                    const w = w_row[t_idx];
                    acc += w * samples[@intCast(idx)];
                    w_sum += w;
                }
                out[i] = if (w_sum > 0.0) acc / w_sum else 0.0;
            }
        }
    } else {
        // Upsampling: linear interpolation
        const last_idx = samples.len - 1;
        for (0..out_len) |i| {
            const pos = @as(f64, @floatFromInt(i)) * ratio;
            const idx0: usize = @min(last_idx, @as(usize, @intFromFloat(@floor(pos))));
            const idx1: usize = @min(last_idx, idx0 + 1);
            const frac: f32 = @floatCast(pos - @floor(pos));
            out[i] = samples[idx0] * (1.0 - frac) + samples[idx1] * frac;
        }
    }

    return out;
}

// ---------------------------------------------------------------------------
// 3. Pure-Zig RFFT (Radix-2 Cooley-Tukey + Exact Mixed-Radix 400 = 16 x 25)
// ---------------------------------------------------------------------------

pub const Complex = struct {
    re: f32,
    im: f32,

    pub inline fn add(a: Complex, b: Complex) Complex {
        return .{ .re = a.re + b.re, .im = a.im + b.im };
    }

    pub inline fn sub(a: Complex, b: Complex) Complex {
        return .{ .re = a.re - b.re, .im = a.im - b.im };
    }

    pub inline fn mul(a: Complex, b: Complex) Complex {
        return .{
            .re = a.re * b.re - a.im * b.im,
            .im = a.re * b.im + a.im * b.re,
        };
    }

    pub inline fn magSq(a: Complex) f32 {
        return a.re * a.re + a.im * a.im;
    }
};

/// Contiguous per-stage comptime twiddle table for all radix-2 FFTs up to N = 1024.
/// Stage `len` (with `half = len >> 1`) reads `re[half .. len]` and `im[half .. len]`.
const RADIX2_TWIDDLE_MAX_N: usize = 1024;

const Radix2Twiddles = struct {
    re: [RADIX2_TWIDDLE_MAX_N]f32,
    im: [RADIX2_TWIDDLE_MAX_N]f32,
};

const RADIX2_TWIDDLES: Radix2Twiddles = blk: {
    @setEvalBranchQuota(100000);
    var tw: Radix2Twiddles = undefined;
    tw.re[0] = 1.0;
    tw.im[0] = 0.0;
    var len: usize = 2;
    while (len <= RADIX2_TWIDDLE_MAX_N) : (len <<= 1) {
        const half = len >> 1;
        const step: f64 = -2.0 * std.math.pi / @as(f64, @floatFromInt(len));
        for (0..half) |k| {
            const angle = step * @as(f64, @floatFromInt(k));
            tw.re[half + k] = @floatCast(@cos(angle));
            tw.im[half + k] = @floatCast(@sin(angle));
        }
    }
    break :blk tw;
};

/// Comptime twiddle tables for exact 400-point RFFT (16 x 25) in SoA layout.
const Rfft400Twiddles = struct {
    tw16x25_re: [16][25]f32,
    tw16x25_im: [16][25]f32,
    tw25_re: [13][25]f32,
    tw25_im: [13][25]f32,
};

const RFFT400_TWIDDLES: Rfft400Twiddles = blk: {
    @setEvalBranchQuota(100000);
    var tw: Rfft400Twiddles = undefined;
    for (0..16) |k1| {
        for (0..25) |n2| {
            const angle: f64 = -2.0 * std.math.pi * @as(f64, @floatFromInt(k1 * n2)) / 400.0;
            tw.tw16x25_re[k1][n2] = @floatCast(@cos(angle));
            tw.tw16x25_im[k1][n2] = @floatCast(@sin(angle));
        }
    }
    for (0..13) |k2| {
        for (0..25) |n2| {
            const angle: f64 = -2.0 * std.math.pi * @as(f64, @floatFromInt(k2 * n2)) / 25.0;
            tw.tw25_re[k2][n2] = @floatCast(@cos(angle));
            tw.tw25_im[k2][n2] = @floatCast(@sin(angle));
        }
    }
    break :blk tw;
};

/// Comptime twiddle tables for exact 320-point RFFT (64 x 5) in SoA layout.
const Rfft320Twiddles = struct {
    tw64x5_re: [64][5]f32,
    tw64x5_im: [64][5]f32,
    tw5_re: [3][5]f32,
    tw5_im: [3][5]f32,
};

const RFFT320_TWIDDLES: Rfft320Twiddles = blk: {
    @setEvalBranchQuota(100000);
    var tw: Rfft320Twiddles = undefined;
    for (0..64) |k1| {
        for (0..5) |n2| {
            const angle: f64 = -2.0 * std.math.pi * @as(f64, @floatFromInt(k1 * n2)) / 320.0;
            tw.tw64x5_re[k1][n2] = @floatCast(@cos(angle));
            tw.tw64x5_im[k1][n2] = @floatCast(@sin(angle));
        }
    }
    for (0..3) |k2| {
        for (0..5) |n2| {
            const angle: f64 = -2.0 * std.math.pi * @as(f64, @floatFromInt(k2 * n2)) / 5.0;
            tw.tw5_re[k2][n2] = @floatCast(@cos(angle));
            tw.tw5_im[k2][n2] = @floatCast(@sin(angle));
        }
    }
    break :blk tw;
};

/// In-place radix-2 Cooley-Tukey FFT on SoA `(re, im)` slices whose length is a power of two.
/// Uses comptime twiddle tables for `n <= 1024` and `@Vector(4, f32)` butterflies when `half >= 4`.
fn fftRadix2SoA(re: []f32, im: []f32) void {
    const n = re.len;
    std.debug.assert(n > 0 and (n & (n - 1)) == 0 and im.len == n);

    // Bit-reversal permutation
    var j: usize = 0;
    for (1..n) |i| {
        var bit: usize = n >> 1;
        while (j & bit != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            const tmp_r = re[i];
            re[i] = re[j];
            re[j] = tmp_r;
            const tmp_i = im[i];
            im[i] = im[j];
            im[j] = tmp_i;
        }
    }

    // Iterative Cooley-Tukey butterflies
    var len: usize = 2;
    while (len <= n) : (len <<= 1) {
        const half = len >> 1;
        if (len <= RADIX2_TWIDDLE_MAX_N) {
            const tw_re = RADIX2_TWIDDLES.re[half..len];
            const tw_im = RADIX2_TWIDDLES.im[half..len];

            var start: usize = 0;
            while (start < n) : (start += len) {
                if (half >= 4) {
                    var k: usize = 0;
                    while (k < half) : (k += 4) {
                        const wr: @Vector(4, f32) = tw_re[k..][0..4].*;
                        const wi: @Vector(4, f32) = tw_im[k..][0..4].*;
                        const ur: @Vector(4, f32) = re[start + k ..][0..4].*;
                        const ui: @Vector(4, f32) = im[start + k ..][0..4].*;
                        const vr: @Vector(4, f32) = re[start + k + half ..][0..4].*;
                        const vi: @Vector(4, f32) = im[start + k + half ..][0..4].*;

                        const tr = vr * wr - vi * wi;
                        const ti = vr * wi + vi * wr;

                        re[start + k ..][0..4].* = ur + tr;
                        im[start + k ..][0..4].* = ui + ti;
                        re[start + k + half ..][0..4].* = ur - tr;
                        im[start + k + half ..][0..4].* = ui - ti;
                    }
                } else {
                    for (0..half) |k| {
                        const wr = tw_re[k];
                        const wi = tw_im[k];
                        const ur = re[start + k];
                        const ui = im[start + k];
                        const vr = re[start + k + half];
                        const vi = im[start + k + half];

                        const tr = vr * wr - vi * wi;
                        const ti = vr * wi + vi * wr;

                        re[start + k] = ur + tr;
                        im[start + k] = ui + ti;
                        re[start + k + half] = ur - tr;
                        im[start + k + half] = ui - ti;
                    }
                }
            }
        } else {
            const angle_step: f64 = -2.0 * std.math.pi / @as(f64, @floatFromInt(len));
            const wr_step: f64 = @cos(angle_step);
            const wi_step: f64 = @sin(angle_step);

            var start: usize = 0;
            while (start < n) : (start += len) {
                var wr: f64 = 1.0;
                var wi: f64 = 0.0;
                for (0..half) |k| {
                    const wr_f: f32 = @floatCast(wr);
                    const wi_f: f32 = @floatCast(wi);
                    const ur = re[start + k];
                    const ui = im[start + k];
                    const vr = re[start + k + half];
                    const vi = im[start + k + half];

                    const tr = vr * wr_f - vi * wi_f;
                    const ti = vr * wi_f + vi * wr_f;

                    re[start + k] = ur + tr;
                    im[start + k] = ui + ti;
                    re[start + k + half] = ur - tr;
                    im[start + k + half] = ui - ti;

                    const next_wr = wr * wr_step - wi * wi_step;
                    const next_wi = wr * wi_step + wi * wr_step;
                    wr = next_wr;
                    wi = next_wi;
                }
            }
        }
    }
}

/// Exact 400-point RFFT using mixed-radix Cooley-Tukey decomposition 400 = 16 x 25.
/// Uses comptime SoA twiddle tables and SIMD `@Vector(4, f32)` with 0 runtime `@cos`/`@sin`.
fn rfft400(input: *const [400]f32, out: []Complex) void {
    const N1: usize = 16;
    const N2: usize = 25;

    // Step 1: 25 radix-2 FFTs of length 16 along stride-25 columns
    var t_re: [N1][N2]f32 = undefined;
    var t_im: [N1][N2]f32 = undefined;
    var col_re: [N1]f32 = undefined;
    var col_im: [N1]f32 = undefined;

    for (0..N2) |n2| {
        for (0..N1) |n1| {
            col_re[n1] = input[n1 * N2 + n2];
            col_im[n1] = 0.0;
        }
        fftRadix2SoA(&col_re, &col_im);
        for (0..N1) |k1| {
            // Step 2: Multiply by comptime twiddle factor exp(-2*pi*i * k1 * n2 / 400)
            const wr = RFFT400_TWIDDLES.tw16x25_re[k1][n2];
            const wi = RFFT400_TWIDDLES.tw16x25_im[k1][n2];
            const cr = col_re[k1];
            const ci = col_im[k1];
            t_re[k1][n2] = cr * wr - ci * wi;
            t_im[k1][n2] = cr * wi + ci * wr;
        }
    }

    // Step 3: 16 DFTs of length 25 along n2 -> X[k1 + 16 * k2] for k <= 200.
    for (0..N1) |k1| {
        for (0..13) |k2| {
            const k = k1 + N1 * k2;
            if (k > 200) break;

            var acc_re_v: @Vector(4, f32) = @splat(0.0);
            var acc_im_v: @Vector(4, f32) = @splat(0.0);
            var n2: usize = 0;
            while (n2 < 24) : (n2 += 4) {
                const vr: @Vector(4, f32) = t_re[k1][n2..][0..4].*;
                const vi: @Vector(4, f32) = t_im[k1][n2..][0..4].*;
                const cr: @Vector(4, f32) = RFFT400_TWIDDLES.tw25_re[k2][n2..][0..4].*;
                const ci: @Vector(4, f32) = RFFT400_TWIDDLES.tw25_im[k2][n2..][0..4].*;
                acc_re_v += vr * cr - vi * ci;
                acc_im_v += vr * ci + vi * cr;
            }
            const vr24 = t_re[k1][24];
            const vi24 = t_im[k1][24];
            const cr24 = RFFT400_TWIDDLES.tw25_re[k2][24];
            const ci24 = RFFT400_TWIDDLES.tw25_im[k2][24];

            out[k] = .{
                .re = @reduce(.Add, acc_re_v) + (vr24 * cr24 - vi24 * ci24),
                .im = @reduce(.Add, acc_im_v) + (vr24 * ci24 + vi24 * cr24),
            };
        }
    }
}

/// Exact 320-point RFFT using mixed-radix Cooley-Tukey decomposition 320 = 64 x 5.
/// Uses comptime SoA twiddle tables and SIMD `@Vector(4, f32)` with 0 runtime `@cos`/`@sin`.
fn rfft320(input: []const f32, out: []Complex) void {
    std.debug.assert(input.len == 320 and out.len == 161);
    const N1: usize = 64;
    const N2: usize = 5;

    // Step 1: 5 radix-2 FFTs of length 64 along stride-5 columns
    var t_re: [N1][N2]f32 = undefined;
    var t_im: [N1][N2]f32 = undefined;
    var col_re: [N1]f32 = undefined;
    var col_im: [N1]f32 = undefined;

    for (0..N2) |n2| {
        for (0..N1) |n1| {
            col_re[n1] = input[n1 * N2 + n2];
            col_im[n1] = 0.0;
        }
        fftRadix2SoA(&col_re, &col_im);
        for (0..N1) |k1| {
            // Step 2: Multiply by comptime twiddle factor exp(-2*pi*i * k1 * n2 / 320)
            const wr = RFFT320_TWIDDLES.tw64x5_re[k1][n2];
            const wi = RFFT320_TWIDDLES.tw64x5_im[k1][n2];
            const cr = col_re[k1];
            const ci = col_im[k1];
            t_re[k1][n2] = cr * wr - ci * wi;
            t_im[k1][n2] = cr * wi + ci * wr;
        }
    }

    // Step 3: 64 DFTs of length 5 along n2 -> X[k1 + 64 * k2] for k <= 160.
    for (0..N1) |k1| {
        for (0..3) |k2| {
            const k = k1 + N1 * k2;
            if (k > 160) break;

            const vr: @Vector(4, f32) = t_re[k1][0..4].*;
            const vi: @Vector(4, f32) = t_im[k1][0..4].*;
            const cr: @Vector(4, f32) = RFFT320_TWIDDLES.tw5_re[k2][0..4].*;
            const ci: @Vector(4, f32) = RFFT320_TWIDDLES.tw5_im[k2][0..4].*;

            const acc_re_v = vr * cr - vi * ci;
            const acc_im_v = vr * ci + vi * cr;

            const vr4 = t_re[k1][4];
            const vi4 = t_im[k1][4];
            const cr4 = RFFT320_TWIDDLES.tw5_re[k2][4];
            const ci4 = RFFT320_TWIDDLES.tw5_im[k2][4];

            out[k] = .{
                .re = @reduce(.Add, acc_re_v) + (vr4 * cr4 - vi4 * ci4),
                .im = @reduce(.Add, acc_im_v) + (vr4 * ci4 + vi4 * cr4),
            };
        }
    }
}

/// Real-to-complex FFT: `input` of length `N` -> `out` of length `N / 2 + 1`.
/// Uses radix-2 Cooley-Tukey for powers of two (<= 4096 stack-allocated),
/// exact mixed-radix `64 x 5` for `N == 320`, `16 x 25` for `N == 400`, and direct DFT fallback otherwise.
pub fn rfft(input: []const f32, out: []Complex) !void {
    const n = input.len;
    if (n == 0 or out.len != n / 2 + 1) return error.InvalidLength;

    if (n == 320) {
        rfft320(input, out);
        return;
    }

    if (n == 400) {
        rfft400(input[0..400], out);
        return;
    }

    if ((n & (n - 1)) == 0 and n <= 4096) {
        var re_buf: [4096]f32 = undefined;
        var im_buf: [4096]f32 = undefined;
        @memcpy(re_buf[0..n], input);
        @memset(im_buf[0..n], 0.0);
        fftRadix2SoA(re_buf[0..n], im_buf[0..n]);
        for (0 .. n / 2 + 1) |k| {
            out[k] = .{ .re = re_buf[k], .im = im_buf[k] };
        }
        return;
    }

    // Direct DFT fallback for arbitrary sizes
    const n_bins = n / 2 + 1;
    const inv_n: f64 = -2.0 * std.math.pi / @as(f64, @floatFromInt(n));
    for (0..n_bins) |k| {
        var re: f64 = 0.0;
        var im: f64 = 0.0;
        const wk = inv_n * @as(f64, @floatFromInt(k));
        for (0..n) |i| {
            const a = wk * @as(f64, @floatFromInt(i));
            const x: f64 = input[i];
            re += x * @cos(a);
            im += x * @sin(a);
        }
        out[k] = .{ .re = @floatCast(re), .im = @floatCast(im) };
    }
}

/// Inverse real-to-complex FFT: `spec` of length `N / 2 + 1` -> `out` of length `N`.
/// Uses Hermitian symmetry + conjugate `fftRadix2SoA` for powers of two (<= 4096 stack-allocated).
pub fn irfft(spec: []const Complex, out: []f32) !void {
    const n = out.len;
    if (n == 0 or (n & 1) != 0 or spec.len != n / 2 + 1) return error.InvalidLength;

    const half = n / 2;
    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n));

    if ((n & (n - 1)) == 0 and n <= 4096) {
        var re_buf: [4096]f32 = undefined;
        var im_buf: [4096]f32 = undefined;

        re_buf[0] = spec[0].re;
        im_buf[0] = -spec[0].im;
        for (1..half) |k| {
            re_buf[k] = spec[k].re;
            im_buf[k] = -spec[k].im;
            re_buf[n - k] = spec[k].re;
            im_buf[n - k] = spec[k].im;
        }
        re_buf[half] = spec[half].re;
        im_buf[half] = -spec[half].im;

        fftRadix2SoA(re_buf[0..n], im_buf[0..n]);

        const scale_v: @Vector(8, f32) = @splat(inv_n);
        var i: usize = 0;
        while (i + 8 <= n) : (i += 8) {
            const rv: @Vector(8, f32) = re_buf[i..][0..8].*;
            out[i..][0..8].* = rv * scale_v;
        }
        while (i < n) : (i += 1) {
            out[i] = re_buf[i] * inv_n;
        }
        return;
    }

    // Direct IDFT fallback
    const two_pi_over_n: f64 = 2.0 * std.math.pi / @as(f64, @floatFromInt(n));
    const inv_n_f64: f64 = 1.0 / @as(f64, @floatFromInt(n));
    for (0..n) |i| {
        var sum: f64 = spec[0].re;
        for (1..half) |k| {
            const a = two_pi_over_n * @as(f64, @floatFromInt(k * i));
            sum += 2.0 * (@as(f64, spec[k].re) * @cos(a) - @as(f64, spec[k].im) * @sin(a));
        }
        if ((i & 1) == 0) {
            sum += spec[half].re;
        } else {
            sum -= spec[half].re;
        }
        out[i] = @floatCast(sum * inv_n_f64);
    }
}

// ---------------------------------------------------------------------------
// 4. STFT + Log-Mel Filterbank
// ---------------------------------------------------------------------------

pub const PadMode = enum {
    center_zero,
    center_reflect,
    none,
};

pub const SpectrumMode = enum {
    power,
    magnitude,
};

pub const LogMode = enum {
    add_guard,
    clamp_min,
};

pub const FilterbankSource = union(enum) {
    computed_slaney,
    computed_htk,
    external: []const f32,
};

pub const MelConfig = struct {
    sample_rate: u32 = 16000,
    n_fft: usize = 512,
    win_len: usize = 400,
    hop_len: usize = 160,
    n_mels: usize = 128,
    f_min: f32 = 0.0,
    f_max: f32 = 8000.0,
    preemph: f32 = 0.97,
    pad_mode: PadMode = .center_zero,
    spectrum: SpectrumMode = .power,
    log_guard: f32 = 5.960464477539063e-8,
    log_mode: LogMode = .add_guard,
    fb_source: FilterbankSource = .computed_slaney,

    /// Exact NeMo FilterbankFeatures 128-mel preset matching `diarize_max_engine.py`.
    pub fn nemo128(external_fb: ?[]const f32) MelConfig {
        return .{
            .sample_rate = 16000,
            .n_fft = 512,
            .win_len = 400,
            .hop_len = 160,
            .n_mels = 128,
            .f_min = 0.0,
            .f_max = 8000.0,
            .preemph = 0.97,
            .pad_mode = .center_zero,
            .spectrum = .power,
            .log_guard = 5.960464477539063e-8,
            .fb_source = if (external_fb) |fb| .{ .external = fb } else .computed_slaney,
        };
    }

    /// Whisper 80-mel preset (`n_fft=400`, `hop_len=160`, Slaney mel).
    pub fn whisper80() MelConfig {
        return .{
            .sample_rate = 16000,
            .n_fft = 400,
            .win_len = 400,
            .hop_len = 160,
            .n_mels = 80,
            .f_min = 0.0,
            .f_max = 8000.0,
            .preemph = 0.0,
            .pad_mode = .center_zero,
            .spectrum = .power,
            .log_guard = 1e-10,
            .fb_source = .computed_slaney,
        };
    }

    /// Whisper 128-mel preset (`n_fft=400`, `hop_len=160`, Slaney mel).
    pub fn whisper128() MelConfig {
        var cfg = whisper80();
        cfg.n_mels = 128;
        return cfg;
    }

    /// Vocos 24 kHz 100-mel preset (`n_fft=1024`, `hop_len=256`, HTK mel without Slaney norm,
    /// reflect center padding, magnitude spectrum, `ln(max(x, 1e-7))`).
    pub fn vocos24k(external_fb: ?[]const f32) MelConfig {
        return .{
            .sample_rate = 24000,
            .n_fft = 1024,
            .win_len = 1024,
            .hop_len = 256,
            .n_mels = 100,
            .f_min = 0.0,
            .f_max = 12000.0,
            .preemph = 0.0,
            .pad_mode = .center_reflect,
            .spectrum = .magnitude,
            .log_guard = 1e-7,
            .log_mode = .clamp_min,
            .fb_source = if (external_fb) |fb| .{ .external = fb } else .computed_htk,
        };
    }
};

pub const LogMelResult = struct {
    /// Row-major `[n_frames * n_mels]`
    data: []f32,
    n_frames: usize,
    n_mels: usize,

    pub fn deinit(self: *LogMelResult, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        self.data = &.{};
        self.n_frames = 0;
    }
};

fn hzToMelSlaney(hz: f64) f64 {
    const f_sp: f64 = 200.0 / 3.0;
    const min_log_hz: f64 = 1000.0;
    const min_log_mel: f64 = min_log_hz / f_sp;
    const logstep: f64 = @log(6.4) / 27.0;
    if (hz >= min_log_hz) {
        return min_log_mel + @log(hz / min_log_hz) / logstep;
    }
    return hz / f_sp;
}

fn melToHzSlaney(mel: f64) f64 {
    const f_sp: f64 = 200.0 / 3.0;
    const min_log_hz: f64 = 1000.0;
    const min_log_mel: f64 = min_log_hz / f_sp;
    const logstep: f64 = @log(6.4) / 27.0;
    if (mel >= min_log_mel) {
        return min_log_hz * @exp(logstep * (mel - min_log_mel));
    }
    return mel * f_sp;
}

fn hzToMelHtk(hz: f64) f64 {
    return 2595.0 * std.math.log10(1.0 + hz / 700.0);
}

fn melToHzHtk(mel: f64) f64 {
    return 700.0 * (std.math.pow(f64, 10.0, mel / 2595.0) - 1.0);
}

/// Build a `[n_mels, n_fft/2 + 1]` triangular mel filterbank.
pub fn buildMelFilterbank(
    allocator: std.mem.Allocator,
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
    htk: bool,
) ![]f32 {
    const n_bins = n_fft / 2 + 1;
    const fb = try allocator.alloc(f32, n_mels * n_bins);
    @memset(fb, 0.0);
    errdefer allocator.free(fb);

    const mel_min = if (htk) hzToMelHtk(f_min) else hzToMelSlaney(f_min);
    const mel_max = if (htk) hzToMelHtk(f_max) else hzToMelSlaney(f_max);

    const n_pts = n_mels + 2;
    const mel_freqs = try allocator.alloc(f64, n_pts);
    defer allocator.free(mel_freqs);

    for (0..n_pts) |i| {
        const m = mel_min + (mel_max - mel_min) * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_pts - 1));
        mel_freqs[i] = if (htk) melToHzHtk(m) else melToHzSlaney(m);
    }

    const sr_f: f64 = @floatFromInt(sample_rate);
    const n_fft_f: f64 = @floatFromInt(n_fft);

    for (0..n_mels) |m| {
        const f_left = mel_freqs[m];
        const f_center = mel_freqs[m + 1];
        const f_right = mel_freqs[m + 2];

        const enorm: f64 = if (htk) 1.0 else 2.0 / @max(1e-12, f_right - f_left);

        for (0..n_bins) |k| {
            const freq = sr_f * @as(f64, @floatFromInt(k)) / n_fft_f;
            var w: f64 = 0.0;
            if (freq >= f_left and freq <= f_center and f_center > f_left) {
                w = (freq - f_left) / (f_center - f_left);
            } else if (freq > f_center and freq <= f_right and f_right > f_center) {
                w = (f_right - freq) / (f_right - f_center);
            }
            fb[m * n_bins + k] = @floatCast(w * enorm);
        }
    }

    return fb;
}

/// Compute STFT + Log-Mel spectrogram -> row-major `[n_frames, n_mels]`.
pub fn computeLogMel(
    allocator: std.mem.Allocator,
    pcm_16k: []const f32,
    cfg: MelConfig,
) !LogMelResult {
    if (cfg.n_fft == 0 or cfg.win_len == 0 or cfg.win_len > cfg.n_fft or cfg.hop_len == 0 or cfg.n_mels == 0) {
        return error.InvalidConfig;
    }

    if (pcm_16k.len == 0) {
        return .{
            .data = try allocator.alloc(f32, 0),
            .n_frames = 0,
            .n_mels = cfg.n_mels,
        };
    }

    const n_bins = cfg.n_fft / 2 + 1;

    // Resolve or build filterbank
    var owned_fb: ?[]f32 = null;
    defer if (owned_fb) |buf| allocator.free(buf);

    const fb: []const f32 = switch (cfg.fb_source) {
        .external => |ext| blk: {
            if (ext.len != cfg.n_mels * n_bins) return error.InvalidFilterbank;
            break :blk ext;
        },
        .computed_slaney => blk: {
            owned_fb = try buildMelFilterbank(allocator, cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, cfg.f_max, false);
            break :blk owned_fb.?;
        },
        .computed_htk => blk: {
            owned_fb = try buildMelFilterbank(allocator, cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, cfg.f_max, true);
            break :blk owned_fb.?;
        },
    };

    // Pre-emphasis + padding
    const pad: usize = switch (cfg.pad_mode) {
        .center_zero, .center_reflect => cfg.n_fft / 2,
        .none => 0,
    };
    const padded_len = pcm_16k.len + 2 * pad;
    const x_pad = try allocator.alloc(f32, padded_len);
    defer allocator.free(x_pad);
    @memset(x_pad, 0.0);

    if (cfg.preemph > 0.0) {
        x_pad[pad] = pcm_16k[0];
        for (1..pcm_16k.len) |i| {
            x_pad[pad + i] = pcm_16k[i] - cfg.preemph * pcm_16k[i - 1];
        }
    } else {
        @memcpy(x_pad[pad .. pad + pcm_16k.len], pcm_16k);
    }

    if (cfg.pad_mode == .center_reflect and pad > 0) {
        const n_in = pcm_16k.len;
        const center = x_pad[pad .. pad + n_in];
        if (n_in == 1) {
            @memset(x_pad[0..pad], center[0]);
            @memset(x_pad[pad + 1 .. padded_len], center[0]);
        } else {
            const period = 2 * (n_in - 1);
            for (0..pad) |i| {
                const dist = pad - i;
                const rem = dist % period;
                const src_idx = if (rem < n_in) rem else period - rem;
                x_pad[i] = center[src_idx];
            }
            for (0..pad) |i| {
                const dist = (n_in - 1) + (i + 1);
                const rem = dist % period;
                const src_idx = if (rem < n_in) rem else period - rem;
                x_pad[pad + n_in + i] = center[src_idx];
            }
        }
    }

    if (padded_len < cfg.n_fft) {
        return .{
            .data = try allocator.alloc(f32, 0),
            .n_frames = 0,
            .n_mels = cfg.n_mels,
        };
    }

    const n_frames = 1 + (padded_len - cfg.n_fft) / cfg.hop_len;

    // Precompute per-mel non-zero bin span [start, end) for sparse filterbank matmul
    const MelSpan = struct { start: u16, end: u16 };
    var stack_spans: [256]MelSpan = undefined;
    var heap_spans: ?[]MelSpan = null;
    defer if (heap_spans) |s| allocator.free(s);
    const spans: []MelSpan = if (cfg.n_mels <= stack_spans.len)
        stack_spans[0..cfg.n_mels]
    else blk: {
        heap_spans = try allocator.alloc(MelSpan, cfg.n_mels);
        break :blk heap_spans.?;
    };

    for (0..cfg.n_mels) |m| {
        const fb_row = fb[m * n_bins .. (m + 1) * n_bins];
        var s: usize = 0;
        while (s < n_bins and fb_row[s] == 0.0) : (s += 1) {}
        var e: usize = n_bins;
        while (e > s and fb_row[e - 1] == 0.0) : (e -= 1) {}
        spans[m] = .{ .start = @intCast(s), .end = @intCast(e) };
    }

    // Stack scratch buffers when n_fft <= 1024 (no per-call heap churn)
    var stack_win: [1024]f32 = undefined;
    var stack_frame: [1024]f32 = undefined;
    var stack_spec: [513]Complex = undefined;
    var stack_mag: [513]f32 = undefined;

    var heap_win: ?[]f32 = null;
    defer if (heap_win) |b| allocator.free(b);
    var heap_frame: ?[]f32 = null;
    defer if (heap_frame) |b| allocator.free(b);
    var heap_spec: ?[]Complex = null;
    defer if (heap_spec) |b| allocator.free(b);
    var heap_mag: ?[]f32 = null;
    defer if (heap_mag) |b| allocator.free(b);

    const win_fft: []f32 = if (cfg.n_fft <= 1024)
        stack_win[0..cfg.n_fft]
    else blk: {
        heap_win = try allocator.alloc(f32, cfg.n_fft);
        break :blk heap_win.?;
    };
    const frame_buf: []f32 = if (cfg.n_fft <= 1024)
        stack_frame[0..cfg.n_fft]
    else blk: {
        heap_frame = try allocator.alloc(f32, cfg.n_fft);
        break :blk heap_frame.?;
    };
    const spec_buf: []Complex = if (cfg.n_fft <= 1024)
        stack_spec[0..n_bins]
    else blk: {
        heap_spec = try allocator.alloc(Complex, n_bins);
        break :blk heap_spec.?;
    };
    const mag_buf: []f32 = if (cfg.n_fft <= 1024)
        stack_mag[0..n_bins]
    else blk: {
        heap_mag = try allocator.alloc(f32, n_bins);
        break :blk heap_mag.?;
    };

    // Periodic Hann window of length win_len, centered into n_fft
    @memset(win_fft, 0.0);
    const left = (cfg.n_fft - cfg.win_len) / 2;
    const win_len_f: f64 = @floatFromInt(cfg.win_len);
    for (0..cfg.win_len) |i| {
        const w = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / win_len_f);
        win_fft[left + i] = @floatCast(w);
    }

    const out = try allocator.alloc(f32, n_frames * cfg.n_mels);
    errdefer allocator.free(out);

    for (0..n_frames) |t| {
        const start = t * cfg.hop_len;
        // Vectorized windowing (@Vector(8, f32))
        var i: usize = 0;
        while (i + 8 <= cfg.n_fft) : (i += 8) {
            const xv: @Vector(8, f32) = x_pad[start + i ..][0..8].*;
            const wv: @Vector(8, f32) = win_fft[i..][0..8].*;
            frame_buf[i..][0..8].* = xv * wv;
        }
        while (i < cfg.n_fft) : (i += 1) {
            frame_buf[i] = x_pad[start + i] * win_fft[i];
        }

        try rfft(frame_buf, spec_buf);

        // Vectorized power/magnitude spectrum (@Vector(8, f32))
        var k_spec: usize = 0;
        while (k_spec + 8 <= n_bins) : (k_spec += 8) {
            const re_v: @Vector(8, f32) = .{
                spec_buf[k_spec + 0].re, spec_buf[k_spec + 1].re, spec_buf[k_spec + 2].re, spec_buf[k_spec + 3].re,
                spec_buf[k_spec + 4].re, spec_buf[k_spec + 5].re, spec_buf[k_spec + 6].re, spec_buf[k_spec + 7].re,
            };
            const im_v: @Vector(8, f32) = .{
                spec_buf[k_spec + 0].im, spec_buf[k_spec + 1].im, spec_buf[k_spec + 2].im, spec_buf[k_spec + 3].im,
                spec_buf[k_spec + 4].im, spec_buf[k_spec + 5].im, spec_buf[k_spec + 6].im, spec_buf[k_spec + 7].im,
            };
            const p_v: @Vector(8, f32) = re_v * re_v + im_v * im_v;
            const mag_v: @Vector(8, f32) = switch (cfg.spectrum) {
                .power => p_v,
                .magnitude => @sqrt(p_v),
            };
            mag_buf[k_spec..][0..8].* = mag_v;
        }
        while (k_spec < n_bins) : (k_spec += 1) {
            const p = spec_buf[k_spec].magSq();
            mag_buf[k_spec] = switch (cfg.spectrum) {
                .power => p,
                .magnitude => @sqrt(p),
            };
        }

        // Sparse Mel filterbank accumulation with @Vector(4, f32) + scalar tail
        const out_row = out[t * cfg.n_mels .. (t + 1) * cfg.n_mels];
        for (0..cfg.n_mels) |m| {
            const sp = spans[m];
            const fb_row = fb[m * n_bins .. (m + 1) * n_bins];
            var acc_v: @Vector(4, f32) = @splat(0.0);
            var k: usize = sp.start;
            const end: usize = sp.end;
            while (k + 4 <= end) : (k += 4) {
                const mv: @Vector(4, f32) = mag_buf[k..][0..4].*;
                const fv: @Vector(4, f32) = fb_row[k..][0..4].*;
                acc_v += mv * fv;
            }
            var acc: f32 = @reduce(.Add, acc_v);
            while (k < end) : (k += 1) {
                acc += mag_buf[k] * fb_row[k];
            }
            out_row[m] = switch (cfg.log_mode) {
                .add_guard => @log(acc + cfg.log_guard),
                .clamp_min => @log(@max(acc, cfg.log_guard)),
            };
        }
    }

    return .{
        .data = out,
        .n_frames = n_frames,
        .n_mels = cfg.n_mels,
    };
}

/// Whisper-exact Log-Mel spectrogram in mel-major layout `[n_mels][n_len]`.
pub const WhisperMel = struct {
    /// Mel-major `[n_mels * n_len]`, indexed as `data[m * n_len + frame]`.
    data: []f32,
    n_mels: usize,
    n_len: usize,

    pub fn deinit(self: *WhisperMel, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        self.data = &.{};
        self.n_len = 0;
    }
};

/// Compute Whisper-exact Log-Mel spectrogram matching `whisper.cpp` (`log_mel_spectrogram`).
///
/// - `n_fft = 400`, `hop = 160`, `n_bins = 201`, trailing zero pad = `480_000` (30.0 s).
/// - `n_len = (pcm_16k.len + 480_000) / 160`.
/// - Head-pad: reflect 200 samples from `pcm_16k[1..]` (clamped safely if `pcm_16k.len <= 1`); tail-pad: zeros.
/// - Periodic Hann window (400) + `comptime`-twiddle `rfft400` + `|X|^2` power spectrum.
/// - Sparse mel filterbank accumulation in `f64` for exact parity with `whisper.cpp:3143`.
/// - Mel-major output layout `data[m * n_len + frame]`.
/// - Whisper normalization: `v = log10(max(mel, 1e-10))`, then `v = (max(v, global_max - 8.0) + 4.0) / 4.0`.
pub fn computeWhisperLogMel(
    allocator: std.mem.Allocator,
    pcm_16k: []const f32,
    filters: []const f32,
    n_mels: usize,
) !WhisperMel {
    const n_fft: usize = 400;
    const half_fft: usize = n_fft / 2; // 200
    const hop: usize = 160;
    const n_bins: usize = n_fft / 2 + 1; // 201
    const pad_samples: usize = 480_000; // 30.0 s at 16 kHz

    if (n_mels == 0) return error.InvalidConfig;
    if (filters.len != n_mels * n_bins) return error.InvalidFilterbank;

    const n_len: usize = (pcm_16k.len + pad_samples) / hop;

    // Padded input buffer: 200 reflected head samples + pcm_16k + trailing zeros.
    const padded_len: usize = @max(half_fft + pcm_16k.len + pad_samples, (n_len - 1) * hop + n_fft);
    const x_pad = try allocator.alloc(f32, padded_len);
    defer allocator.free(x_pad);
    @memset(x_pad, 0.0);

    if (pcm_16k.len > 0) {
        // Head-pad: reflect 200 samples from pcm_16k[1..] (clamped safely if pcm_16k.len <= 1).
        for (0..half_fft) |i| {
            const src_idx = @min(pcm_16k.len - 1, half_fft - i);
            x_pad[i] = pcm_16k[src_idx];
        }
        @memcpy(x_pad[half_fft .. half_fft + pcm_16k.len], pcm_16k);
    }

    // Precompute periodic Hann window of length 400 on stack.
    var hann: [n_fft]f32 = undefined;
    for (0..n_fft) |i| {
        const w = 0.5 * (1.0 - @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_fft))));
        hann[i] = @floatCast(w);
    }

    // Precompute sparse non-zero [start, end) spans for each mel row of filters [n_mels, 201].
    const MelSpan = struct { start: u16, end: u16 };
    var stack_spans: [256]MelSpan = undefined;
    var heap_spans: ?[]MelSpan = null;
    defer if (heap_spans) |s| allocator.free(s);
    const spans: []MelSpan = if (n_mels <= stack_spans.len)
        stack_spans[0..n_mels]
    else blk: {
        heap_spans = try allocator.alloc(MelSpan, n_mels);
        break :blk heap_spans.?;
    };

    for (0..n_mels) |m| {
        const fb_row = filters[m * n_bins .. (m + 1) * n_bins];
        var s: usize = 0;
        while (s < n_bins and fb_row[s] == 0.0) : (s += 1) {}
        var e: usize = n_bins;
        while (e > s and fb_row[e - 1] == 0.0) : (e -= 1) {}
        spans[m] = .{ .start = @intCast(s), .end = @intCast(e) };
    }

    const total_elems = try std.math.mul(usize, n_mels, n_len);
    const out = try allocator.alloc(f32, total_elems);
    errdefer allocator.free(out);

    var frame_buf: [n_fft]f32 = undefined;
    var spec_buf: [n_bins]Complex = undefined;
    var power_buf: [n_bins]f32 = undefined;

    var global_max: f32 = -std.math.inf(f32);

    for (0..n_len) |frame| {
        const start = frame * hop;

        // Vectorized Hann windowing (400 is divisible by 8).
        var i: usize = 0;
        while (i < n_fft) : (i += 8) {
            const xv: @Vector(8, f32) = x_pad[start + i ..][0..8].*;
            const wv: @Vector(8, f32) = hann[i..][0..8].*;
            frame_buf[i..][0..8].* = xv * wv;
        }

        rfft400(&frame_buf, &spec_buf);

        // Vectorized power spectrum |X|^2.
        var k_spec: usize = 0;
        while (k_spec + 8 <= n_bins) : (k_spec += 8) {
            const re_v: @Vector(8, f32) = .{
                spec_buf[k_spec + 0].re, spec_buf[k_spec + 1].re, spec_buf[k_spec + 2].re, spec_buf[k_spec + 3].re,
                spec_buf[k_spec + 4].re, spec_buf[k_spec + 5].re, spec_buf[k_spec + 6].re, spec_buf[k_spec + 7].re,
            };
            const im_v: @Vector(8, f32) = .{
                spec_buf[k_spec + 0].im, spec_buf[k_spec + 1].im, spec_buf[k_spec + 2].im, spec_buf[k_spec + 3].im,
                spec_buf[k_spec + 4].im, spec_buf[k_spec + 5].im, spec_buf[k_spec + 6].im, spec_buf[k_spec + 7].im,
            };
            power_buf[k_spec..][0..8].* = re_v * re_v + im_v * im_v;
        }
        while (k_spec < n_bins) : (k_spec += 1) {
            power_buf[k_spec] = spec_buf[k_spec].magSq();
        }

        // Sparse Mel filterbank accumulation in f64, stored in mel-major layout.
        for (0..n_mels) |m| {
            const sp = spans[m];
            const fb_row = filters[m * n_bins .. (m + 1) * n_bins];
            var acc: f64 = 0.0;
            for (sp.start..sp.end) |k| {
                acc += @as(f64, power_buf[k]) * @as(f64, fb_row[k]);
            }
            const clamped: f64 = @max(acc, 1e-10);
            const v: f32 = @floatCast(std.math.log10(clamped));
            out[m * n_len + frame] = v;
            if (v > global_max) global_max = v;
        }
    }

    // Whisper normalization pass: v = (max(v, global_max - 8.0) + 4.0) / 4.0
    const floor_val: f32 = global_max - 8.0;
    const floor_v: @Vector(8, f32) = @splat(floor_val);
    const four_v: @Vector(8, f32) = @splat(4.0);
    const inv_four_v: @Vector(8, f32) = @splat(0.25);

    var idx: usize = 0;
    while (idx + 8 <= total_elems) : (idx += 8) {
        const vv: @Vector(8, f32) = out[idx..][0..8].*;
        out[idx..][0..8].* = (@max(vv, floor_v) + four_v) * inv_four_v;
    }
    while (idx < total_elems) : (idx += 1) {
        out[idx] = (@max(out[idx], floor_val) + 4.0) * 0.25;
    }

    return .{
        .data = out,
        .n_mels = n_mels,
        .n_len = n_len,
    };
}

// ---------------------------------------------------------------------------
// 5. Unit Tests
// ---------------------------------------------------------------------------

fn appendU16Le(list: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u16) !void {
    var b: [2]u8 = undefined;
    std.mem.writeInt(u16, &b, v, .little);
    try list.appendSlice(allocator, &b);
}

fn appendU32Le(list: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(allocator, &b);
}

fn buildTestWav(
    allocator: std.mem.Allocator,
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data_bytes: []const u8,
    data_before_fmt: bool,
    extensible_subformat: ?u16,
) ![]u8 {
    var fmt_chunk: std.ArrayList(u8) = .empty;
    defer fmt_chunk.deinit(allocator);

    try appendU16Le(&fmt_chunk, allocator, audio_format);
    try appendU16Le(&fmt_chunk, allocator, channels);
    try appendU32Le(&fmt_chunk, allocator, sample_rate);
    const byte_rate = sample_rate * @as(u32, channels) * @as(u32, bits_per_sample / 8);
    try appendU32Le(&fmt_chunk, allocator, byte_rate);
    try appendU16Le(&fmt_chunk, allocator, channels * (bits_per_sample / 8));
    try appendU16Le(&fmt_chunk, allocator, bits_per_sample);

    if (extensible_subformat) |sub| {
        try appendU16Le(&fmt_chunk, allocator, 22); // cbSize
        try appendU16Le(&fmt_chunk, allocator, bits_per_sample); // validBitsPerSample
        try appendU32Le(&fmt_chunk, allocator, 0); // channelMask
        try appendU16Le(&fmt_chunk, allocator, sub);
        try fmt_chunk.appendSlice(allocator, &KSDATAFORMAT_SUBTYPE_TAIL);
    }

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);

    try body.appendSlice(allocator, "WAVE");

    // Add a JUNK chunk to test skipping unknown chunks
    try body.appendSlice(allocator, "JUNK");
    try appendU32Le(&body, allocator, 4);
    try body.appendSlice(allocator, &.{ 0xde, 0xad, 0xbe, 0xef });

    if (data_before_fmt) {
        try body.appendSlice(allocator, "data");
        try appendU32Le(&body, allocator, @intCast(data_bytes.len));
        try body.appendSlice(allocator, data_bytes);
        if ((data_bytes.len & 1) == 1) try body.append(allocator, 0);

        try body.appendSlice(allocator, "fmt ");
        try appendU32Le(&body, allocator, @intCast(fmt_chunk.items.len));
        try body.appendSlice(allocator, fmt_chunk.items);
    } else {
        try body.appendSlice(allocator, "fmt ");
        try appendU32Le(&body, allocator, @intCast(fmt_chunk.items.len));
        try body.appendSlice(allocator, fmt_chunk.items);

        try body.appendSlice(allocator, "data");
        try appendU32Le(&body, allocator, @intCast(data_bytes.len));
        try body.appendSlice(allocator, data_bytes);
        if ((data_bytes.len & 1) == 1) try body.append(allocator, 0);
    }

    var full: std.ArrayList(u8) = .empty;
    errdefer full.deinit(allocator);
    try full.appendSlice(allocator, "RIFF");
    try appendU32Le(&full, allocator, @intCast(body.items.len));
    try full.appendSlice(allocator, body.items);
    return full.toOwnedSlice(allocator);
}

test "WAV decode: PCM 16-bit mono & stereo downmix" {
    const allocator = std.testing.allocator;

    // Mono: [0, 16384, -32768] -> [0.0, 0.5, -1.0]
    var mono_data: [6]u8 = undefined;
    std.mem.writeInt(i16, mono_data[0..2], 0, .little);
    std.mem.writeInt(i16, mono_data[2..4], 16384, .little);
    std.mem.writeInt(i16, mono_data[4..6], -32768, .little);

    const wav_mono = try buildTestWav(allocator, 1, 1, 16000, 16, &mono_data, false, null);
    defer allocator.free(wav_mono);

    var dec_mono = try decodeWav(allocator, wav_mono);
    defer dec_mono.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 16000), dec_mono.sample_rate);
    try std.testing.expectEqual(@as(u16, 1), dec_mono.channels);
    try std.testing.expectEqual(@as(usize, 3), dec_mono.samples.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), dec_mono.samples[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), dec_mono.samples[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), dec_mono.samples[2], 1e-6);

    // Stereo: frame 0 = (16384, -16384) -> 0.0; frame 1 = (16384, 16384) -> 0.5
    var stereo_data: [8]u8 = undefined;
    std.mem.writeInt(i16, stereo_data[0..2], 16384, .little);
    std.mem.writeInt(i16, stereo_data[2..4], -16384, .little);
    std.mem.writeInt(i16, stereo_data[4..6], 16384, .little);
    std.mem.writeInt(i16, stereo_data[6..8], 16384, .little);

    const wav_stereo = try buildTestWav(allocator, 1, 2, 44100, 16, &stereo_data, true, null);
    defer allocator.free(wav_stereo);

    var dec_stereo = try decodeWav(allocator, wav_stereo);
    defer dec_stereo.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 44100), dec_stereo.sample_rate);
    try std.testing.expectEqual(@as(u16, 2), dec_stereo.channels);
    try std.testing.expectEqual(@as(usize, 2), dec_stereo.samples.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), dec_stereo.samples[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), dec_stereo.samples[1], 1e-6);
}

test "WAV decode: PCM 24-bit, IEEE float 32-bit, WAVE_FORMAT_EXTENSIBLE" {
    const allocator = std.testing.allocator;

    // PCM 24-bit: +4194304 (0.5) and -8388608 (-1.0)
    const pcm24 = [_]u8{
        0x00, 0x00, 0x40, // +4194304
        0x00, 0x00, 0x80, // -8388608
    };
    const wav24 = try buildTestWav(allocator, 1, 1, 16000, 24, &pcm24, false, null);
    defer allocator.free(wav24);
    var dec24 = try decodeWav(allocator, wav24);
    defer dec24.deinit(allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), dec24.samples[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), dec24.samples[1], 1e-6);

    // IEEE float 32-bit via WAVE_FORMAT_EXTENSIBLE (0xFFFE, subformat 3)
    var f32_data: [8]u8 = undefined;
    std.mem.writeInt(u32, f32_data[0..4], @bitCast(@as(f32, 0.25)), .little);
    std.mem.writeInt(u32, f32_data[4..8], @bitCast(@as(f32, -0.75)), .little);

    const wav_ext = try buildTestWav(allocator, 0xFFFE, 1, 48000, 32, &f32_data, false, 3);
    defer allocator.free(wav_ext);
    var dec_ext = try decodeWav(allocator, wav_ext);
    defer dec_ext.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 48000), dec_ext.sample_rate);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), dec_ext.samples[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.75), dec_ext.samples[1], 1e-6);
}

test "WAV decode: error cases (NotRiffWave, UnsupportedFormat, TruncatedData)" {
    const allocator = std.testing.allocator;

    try std.testing.expectError(error.NotRiffWave, decodeWav(allocator, "NOT_A_WAV_FILE"));
    try std.testing.expectError(error.NotRiffWave, decodeWav(allocator, "RIFF1234"));

    // Unsupported format (e.g. mu-law = 7)
    const wav_bad_fmt = try buildTestWav(allocator, 7, 1, 16000, 16, &.{ 0, 0 }, false, null);
    defer allocator.free(wav_bad_fmt);
    try std.testing.expectError(error.UnsupportedFormat, decodeWav(allocator, wav_bad_fmt));

    // Truncated data chunk
    const wav_ok = try buildTestWav(allocator, 1, 1, 16000, 16, &.{ 0, 0, 0, 0 }, false, null);
    defer allocator.free(wav_ok);
    try std.testing.expectError(error.TruncatedData, decodeWav(allocator, wav_ok[0 .. wav_ok.len - 2]));
}

test "Resampler: 8k, 22.05k, 44.1k, 48k sinusoids -> 16k" {
    const allocator = std.testing.allocator;
    const rates = [_]u32{ 8000, 22050, 44100, 48000 };
    const freq: f64 = 440.0;
    const duration_s: f64 = 0.25;

    for (rates) |rate| {
        const n_in: usize = @intFromFloat(@round(@as(f64, @floatFromInt(rate)) * duration_s));
        const input = try allocator.alloc(f32, n_in);
        defer allocator.free(input);

        for (0..n_in) |i| {
            const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rate));
            input[i] = @floatCast(@sin(2.0 * std.math.pi * freq * t));
        }

        const resampled = try resampleTo16k(allocator, input, rate);
        defer allocator.free(resampled);

        const expected_len: usize = @intFromFloat(@round(16000.0 * duration_s));
        try std.testing.expect(@abs(@as(isize, @intCast(resampled.len)) - @as(isize, @intCast(expected_len))) <= 1);

        // Check cosine similarity against analytical 440 Hz sinusoid at 16 kHz (skipping 32-sample edges)
        var dot: f64 = 0.0;
        var norm_a: f64 = 0.0;
        var norm_b: f64 = 0.0;
        for (32 .. resampled.len - 32) |i| {
            const t = @as(f64, @floatFromInt(i)) / 16000.0;
            const ref = @sin(2.0 * std.math.pi * freq * t);
            const got: f64 = resampled[i];
            dot += got * ref;
            norm_a += got * got;
            norm_b += ref * ref;
        }
        const cos_sim = dot / (@sqrt(norm_a) * @sqrt(norm_b));
        try std.testing.expect(cos_sim > 0.995);
    }
}

fn naiveDft(input: []const f32, out: []Complex) void {
    const n = input.len;
    const inv_n: f64 = -2.0 * std.math.pi / @as(f64, @floatFromInt(n));
    for (0..out.len) |k| {
        var re: f64 = 0.0;
        var im: f64 = 0.0;
        for (0..n) |i| {
            const a = inv_n * @as(f64, @floatFromInt(k * i));
            const x: f64 = input[i];
            re += x * @cos(a);
            im += x * @sin(a);
        }
        out[k] = .{ .re = @floatCast(re), .im = @floatCast(im) };
    }
}

test "RFFT-512 and RFFT-400 accuracy against naive DFT" {
    // Test N = 512 (radix-2)
    {
        var input: [512]f32 = undefined;
        for (0..512) |i| {
            const t = @as(f64, @floatFromInt(i)) / 512.0;
            input[i] = @floatCast(0.7 * @cos(2.0 * std.math.pi * 7.0 * t) + 0.3 * @sin(2.0 * std.math.pi * 31.0 * t));
        }
        var got: [257]Complex = undefined;
        var ref: [257]Complex = undefined;
        try rfft(&input, &got);
        naiveDft(&input, &ref);

        var max_diff: f32 = 0.0;
        for (0..257) |k| {
            max_diff = @max(max_diff, @abs(got[k].re - ref[k].re));
            max_diff = @max(max_diff, @abs(got[k].im - ref[k].im));
        }
        try std.testing.expect(max_diff < 1e-4);
    }

    // Test N = 400 (exact mixed-radix 16 x 25)
    {
        var input: [400]f32 = undefined;
        for (0..400) |i| {
            const t = @as(f64, @floatFromInt(i)) / 400.0;
            input[i] = @floatCast(0.6 * @sin(2.0 * std.math.pi * 11.0 * t) - 0.4 * @cos(2.0 * std.math.pi * 53.0 * t));
        }
        var got: [201]Complex = undefined;
        var ref: [201]Complex = undefined;
        try rfft(&input, &got);
        naiveDft(&input, &ref);

        var max_diff: f32 = 0.0;
        for (0..201) |k| {
            max_diff = @max(max_diff, @abs(got[k].re - ref[k].re));
            max_diff = @max(max_diff, @abs(got[k].im - ref[k].im));
        }
        try std.testing.expect(max_diff < 1e-4);
    }
}

test "Log-Mel: NeMo 128-mel and Whisper 80-mel shape, finiteness, and energy" {
    const allocator = std.testing.allocator;

    // 1.0 second of 1000 Hz sinusoid at 16 kHz
    const pcm = try allocator.alloc(f32, 16000);
    defer allocator.free(pcm);
    for (0..pcm.len) |i| {
        const t = @as(f64, @floatFromInt(i)) / 16000.0;
        pcm[i] = @floatCast(0.5 * @sin(2.0 * std.math.pi * 1000.0 * t));
    }

    // NeMo 128-mel
    var nemo = try computeLogMel(allocator, pcm, MelConfig.nemo128(null));
    defer nemo.deinit(allocator);
    // n_frames = 1 + (16000 + 512 - 512) / 160 = 101
    try std.testing.expectEqual(@as(usize, 101), nemo.n_frames);
    try std.testing.expectEqual(@as(usize, 128), nemo.n_mels);
    try std.testing.expectEqual(@as(usize, 101 * 128), nemo.data.len);

    var nemo_max: f32 = -std.math.inf(f32);
    for (nemo.data) |v| {
        try std.testing.expect(std.math.isFinite(v));
        nemo_max = @max(nemo_max, v);
    }
    try std.testing.expect(nemo_max > -5.0);

    // Verify spectral peak bin at steady-state frame 50 for 1000 Hz (Slaney mel bin ~41..47)
    // and verify pre-emphasis measurably attenuates low-frequency energy vs preemph=0.0.
    const frame50 = nemo.data[50 * 128 .. 51 * 128];
    var peak_bin: usize = 0;
    var peak_val: f32 = -std.math.inf(f32);
    for (frame50, 0..) |v, b| {
        if (v > peak_val) {
            peak_val = v;
            peak_bin = b;
        }
    }
    try std.testing.expect(peak_bin >= 38 and peak_bin <= 50);
    // Out-of-band bin (e.g. bin 100 ~ 5 kHz) must be much lower than the 1 kHz peak
    try std.testing.expect(peak_val - frame50[100] > 8.0);

    var cfg_no_pre = MelConfig.nemo128(null);
    cfg_no_pre.preemph = 0.0;
    var nemo_no_pre = try computeLogMel(allocator, pcm, cfg_no_pre);
    defer nemo_no_pre.deinit(allocator);
    // At 1000 Hz (16 kHz SR), |1 - 0.97*e^{-j*pi/8}|^2 < 1, so preemph lowers 1 kHz peak
    try std.testing.expect(nemo_no_pre.data[50 * 128 + peak_bin] > frame50[peak_bin] + 1.0);

    // Whisper 80-mel (n_fft=400)
    var whisper = try computeLogMel(allocator, pcm, MelConfig.whisper80());
    defer whisper.deinit(allocator);
    // n_frames = 1 + (16000 + 400 - 400) / 160 = 101
    try std.testing.expectEqual(@as(usize, 101), whisper.n_frames);
    try std.testing.expectEqual(@as(usize, 80), whisper.n_mels);
    try std.testing.expectEqual(@as(usize, 101 * 80), whisper.data.len);

    var whisper_max: f32 = -std.math.inf(f32);
    for (whisper.data) |v| {
        try std.testing.expect(std.math.isFinite(v));
        whisper_max = @max(whisper_max, v);
    }
    try std.testing.expect(whisper_max > -5.0);
}

test "WhisperMel: mel-major layout, n_len=(N+480000)/160, and normalization" {
    const allocator = std.testing.allocator;
    const n_mels: usize = 128;

    // 11.0 s (176,000 samples, same length as jfk.wav) of 1000 Hz sinusoid at 16 kHz.
    const pcm = try allocator.alloc(f32, 176_000);
    defer allocator.free(pcm);
    for (0..pcm.len) |i| {
        const t = @as(f64, @floatFromInt(i)) / 16000.0;
        pcm[i] = @floatCast(0.5 * @sin(2.0 * std.math.pi * 1000.0 * t));
    }

    const fb = try buildMelFilterbank(allocator, 16000, 400, n_mels, 0.0, 8000.0, false);
    defer allocator.free(fb);

    var wmel = try computeWhisperLogMel(allocator, pcm, fb, n_mels);
    defer wmel.deinit(allocator);

    // n_len = (176_000 + 480_000) / 160 = 4100
    try std.testing.expectEqual(@as(usize, 4100), wmel.n_len);
    try std.testing.expectEqual(n_mels, wmel.n_mels);
    try std.testing.expectEqual(@as(usize, n_mels * 4100), wmel.data.len);

    var min_v: f32 = std.math.inf(f32);
    var max_v: f32 = -std.math.inf(f32);
    for (wmel.data) |v| {
        try std.testing.expect(std.math.isFinite(v));
        min_v = @min(min_v, v);
        max_v = @max(max_v, v);
    }

    // Dynamic range after (max(v, global_max - 8) + 4) / 4 is at most 2.0 (8.0 / 4.0)
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), max_v - min_v, 1e-4);
    try std.testing.expect(min_v >= -2.0 and max_v <= 3.0);

    // Verify mel-major layout: at steady-state frame 500 (during the 1 kHz tone),
    // the peak mel bin across m in 0..128 is around 1 kHz (bins ~38..50),
    // whereas in the 30s zero-padded tail (frame 3500) all bins sit at the floor `min_v`.
    var peak_mel: usize = 0;
    var peak_val: f32 = -std.math.inf(f32);
    for (0..n_mels) |m| {
        const v = wmel.data[m * wmel.n_len + 500];
        if (v > peak_val) {
            peak_val = v;
            peak_mel = m;
        }
    }
    try std.testing.expect(peak_mel >= 38 and peak_mel <= 50);
    try std.testing.expect(peak_val > wmel.data[100 * wmel.n_len + 500] + 0.5);
    try std.testing.expectApproxEqAbs(min_v, wmel.data[peak_mel * wmel.n_len + 3500], 1e-5);
}

test "RFFT: exact mixed-radix 320 matches naive DFT within 1e-4" {
    const n: usize = 320;
    const n_bins = n / 2 + 1;

    var input: [n]f32 = undefined;
    for (0..n) |i| {
        const fi: f64 = @floatFromInt(i);
        input[i] = @floatCast(0.6 * @sin(2.0 * std.math.pi * 7.0 * fi / 320.0) +
            0.35 * @cos(2.0 * std.math.pi * 53.0 * fi / 320.0) -
            0.15 * @sin(2.0 * std.math.pi * 119.0 * fi / 320.0));
    }

    var got: [n_bins]Complex = undefined;
    try rfft(&input, &got);

    var max_abs_diff: f32 = 0.0;
    const inv_n: f64 = -2.0 * std.math.pi / @as(f64, @floatFromInt(n));
    for (0..n_bins) |k| {
        var re: f64 = 0.0;
        var im: f64 = 0.0;
        const wk = inv_n * @as(f64, @floatFromInt(k));
        for (0..n) |i| {
            const a = wk * @as(f64, @floatFromInt(i));
            const x: f64 = input[i];
            re += x * @cos(a);
            im += x * @sin(a);
        }
        const diff_re: f32 = @abs(got[k].re - @as(f32, @floatCast(re)));
        const diff_im: f32 = @abs(got[k].im - @as(f32, @floatCast(im)));
        max_abs_diff = @max(max_abs_diff, @max(diff_re, diff_im));
    }

    try std.testing.expect(max_abs_diff < 1e-4);
}

// ---------------------------------------------------------------------------
// 5. Audio Quality & Click/Pop Analyzer
// ---------------------------------------------------------------------------

pub const AudioQualityMetrics = struct {
    n_samples: usize,
    rms: f32,
    peak: f32,
    dc_offset: f32,
    max_sample_delta: f32,
    clipped_samples: usize,
    full_scale_fraction: f32,
    non_finite_samples: usize,
    click_count: usize,
    is_silent: bool,

    pub fn isClean(self: AudioQualityMetrics) bool {
        return !self.is_silent and
            self.non_finite_samples == 0 and
            self.clipped_samples == 0 and
            self.full_scale_fraction < 0.001 and
            self.click_count == 0 and
            @abs(self.dc_offset) < 0.05;
    }
};

/// Analyze mono f32 audio samples for clipping, full-scale noise, silence,
/// DC offset, non-finite values, and adjacent-sample discontinuities (clicks/pops).
/// If `click_threshold <= 0` or non-finite, defaults to `0.35`.
pub fn analyzeAudioQuality(samples: []const f32, click_threshold: f32) AudioQualityMetrics {
    if (samples.len == 0) {
        return .{
            .n_samples = 0,
            .rms = 0.0,
            .peak = 0.0,
            .dc_offset = 0.0,
            .max_sample_delta = 0.0,
            .clipped_samples = 0,
            .full_scale_fraction = 0.0,
            .non_finite_samples = 0,
            .click_count = 0,
            .is_silent = true,
        };
    }

    const thresh: f32 = if (std.math.isFinite(click_threshold) and click_threshold > 0.0)
        click_threshold
    else
        0.35;

    var sum: f64 = 0.0;
    var sum_sq: f64 = 0.0;
    var peak: f32 = 0.0;
    var max_delta: f32 = 0.0;
    var clipped: usize = 0;
    var non_finite: usize = 0;
    var clicks: usize = 0;
    var finite_count: usize = 0;
    var prev_finite = false;
    var prev_val: f32 = 0.0;

    for (samples) |x| {
        if (!std.math.isFinite(x)) {
            non_finite += 1;
            prev_finite = false;
            continue;
        }

        const ax = @abs(x);
        if (ax > peak) peak = ax;
        if (ax >= 0.999) clipped += 1;

        const xd: f64 = @floatCast(x);
        sum += xd;
        sum_sq += xd * xd;
        finite_count += 1;

        if (prev_finite) {
            const delta = @abs(x - prev_val);
            if (delta > max_delta) max_delta = delta;
            if (delta > thresh) clicks += 1;
        }
        prev_val = x;
        prev_finite = true;
    }

    const rms: f32 = if (finite_count > 0)
        @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(finite_count))))
    else
        0.0;
    const dc_offset: f32 = if (finite_count > 0)
        @floatCast(sum / @as(f64, @floatFromInt(finite_count)))
    else
        0.0;
    const full_scale_fraction: f32 = @as(f32, @floatFromInt(clipped)) / @as(f32, @floatFromInt(samples.len));
    const is_silent: bool = (finite_count == 0) or (rms < 1e-4);

    return .{
        .n_samples = samples.len,
        .rms = rms,
        .peak = peak,
        .dc_offset = dc_offset,
        .max_sample_delta = max_delta,
        .clipped_samples = clipped,
        .full_scale_fraction = full_scale_fraction,
        .non_finite_samples = non_finite,
        .click_count = clicks,
        .is_silent = is_silent,
    };
}

pub const TtsTextAudit = struct {
    had_combining_acute: bool,
    had_plus: bool,
    clean_text: []u8,

    pub fn deinit(self: *TtsTextAudit, allocator: std.mem.Allocator) void {
        allocator.free(self.clean_text);
        self.clean_text = &.{};
    }
};

/// Sanitize TTS input text by stripping UTF-8 U+0301 (combining acute accent, 0xCC 0x81)
/// and '+' markers that cause pronunciation corruption in Qwen3-TTS / Higgs TTS.
pub fn sanitizeTtsText(allocator: std.mem.Allocator, text: []const u8) !TtsTextAudit {
    var out = try allocator.alloc(u8, text.len);
    errdefer allocator.free(out);

    var had_acute = false;
    var had_plus = false;
    var dst: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        if (i + 1 < text.len and text[i] == 0xCC and text[i + 1] == 0x81) {
            had_acute = true;
            i += 2;
            continue;
        }
        if (text[i] == '+') {
            had_plus = true;
            i += 1;
            continue;
        }
        out[dst] = text[i];
        dst += 1;
        i += 1;
    }

    const shrunk = try allocator.realloc(out, dst);
    return .{
        .had_combining_acute = had_acute,
        .had_plus = had_plus,
        .clean_text = shrunk,
    };
}

test "AudioQuality: clean sine passes, click/pop and clipping detected" {
    const n: usize = 2400; // 100 ms at 24 kHz
    var pcm: [n]f32 = undefined;
    for (0..n) |i| {
        const t = @as(f64, @floatFromInt(i)) / 24000.0;
        pcm[i] = @floatCast(0.5 * @sin(2.0 * std.math.pi * 440.0 * t));
    }

    const clean = analyzeAudioQuality(&pcm, 0.35);
    try std.testing.expectEqual(n, clean.n_samples);
    try std.testing.expect(clean.isClean());
    try std.testing.expectEqual(@as(usize, 0), clean.clipped_samples);
    try std.testing.expectEqual(@as(usize, 0), clean.non_finite_samples);
    try std.testing.expectEqual(@as(usize, 0), clean.click_count);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), clean.peak, 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 / @sqrt(2.0)), clean.rms, 0.01);
    try std.testing.expect(@abs(clean.dc_offset) < 0.01);
    try std.testing.expect(clean.max_sample_delta < 0.1);

    // Inject a click/pop discontinuity
    var with_click = pcm;
    with_click[500] = pcm[499] + 0.6;
    const click_m = analyzeAudioQuality(&with_click, 0.35);
    try std.testing.expect(!click_m.isClean());
    try std.testing.expect(click_m.click_count >= 1);
    try std.testing.expect(click_m.max_sample_delta > 0.35);

    // Inject clipping
    var with_clip = pcm;
    with_clip[100] = 1.0;
    with_clip[200] = -0.9995;
    const clip_m = analyzeAudioQuality(&with_clip, 0.35);
    try std.testing.expect(!clip_m.isClean());
    try std.testing.expectEqual(@as(usize, 2), clip_m.clipped_samples);

    // Inject non-finite values
    var with_nan = pcm;
    with_nan[10] = std.math.nan(f32);
    with_nan[20] = std.math.inf(f32);
    const nan_m = analyzeAudioQuality(&with_nan, 0.35);
    try std.testing.expect(!nan_m.isClean());
    try std.testing.expectEqual(@as(usize, 2), nan_m.non_finite_samples);
    try std.testing.expect(std.math.isFinite(nan_m.rms));
    try std.testing.expect(std.math.isFinite(nan_m.dc_offset));

    // Empty input is silent -> not clean
    const empty_m = analyzeAudioQuality(&.{}, 0.35);
    try std.testing.expectEqual(@as(usize, 0), empty_m.n_samples);
    try std.testing.expect(empty_m.is_silent);
    try std.testing.expect(!empty_m.isClean());

    // All-zero silence -> is_silent = true, isClean = false
    const zeros: [256]f32 = @splat(0.0);
    const silent_m = analyzeAudioQuality(&zeros, 0.35);
    try std.testing.expect(silent_m.is_silent);
    try std.testing.expect(!silent_m.isClean());

    // Constant -1.0 (-32768 noise / DC artifact) -> full_scale_fraction = 1.0, isClean = false
    const const_neg: [256]f32 = @splat(-1.0);
    const neg_m = analyzeAudioQuality(&const_neg, 0.35);
    try std.testing.expect(!neg_m.is_silent);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), neg_m.full_scale_fraction, 1e-6);
    try std.testing.expectEqual(@as(usize, 256), neg_m.clipped_samples);
    try std.testing.expect(!neg_m.isClean());
}

test "TTS text sanitizer strips U+0301 and '+'" {
    const allocator = std.testing.allocator;

    var audit1 = try sanitizeTtsText(allocator, "Вриндава\xcc\x81н + Шрима\xcc\x81д");
    defer audit1.deinit(allocator);
    try std.testing.expect(audit1.had_combining_acute);
    try std.testing.expect(audit1.had_plus);
    try std.testing.expectEqualStrings("Вриндаван  Шримад", audit1.clean_text);

    var audit2 = try sanitizeTtsText(allocator, "Чистый текст без ударений.");
    defer audit2.deinit(allocator);
    try std.testing.expect(!audit2.had_combining_acute);
    try std.testing.expect(!audit2.had_plus);
    try std.testing.expectEqualStrings("Чистый текст без ударений.", audit2.clean_text);
}

test "WAV encodeWavPcm16 round-trip with decodeWav" {
    const allocator = std.testing.allocator;
    const sr: u32 = 24000;
    const n: usize = 2400;

    var orig: [n]f32 = undefined;
    for (0..n) |i| {
        const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(sr));
        orig[i] = @floatCast(0.6 * @sin(2.0 * std.math.pi * 440.0 * t));
    }

    const wav_bytes = try encodeWavPcm16(allocator, &orig, sr);
    defer allocator.free(wav_bytes);

    var decoded = try decodeWav(allocator, wav_bytes);
    defer decoded.deinit(allocator);

    try std.testing.expectEqual(sr, decoded.sample_rate);
    try std.testing.expectEqual(@as(u16, 1), decoded.channels);
    try std.testing.expectEqual(n, decoded.samples.len);

    var max_err: f32 = 0.0;
    for (orig, decoded.samples) |a, b| {
        max_err = @max(max_err, @abs(a - b));
    }
    try std.testing.expect(max_err < 1e-4);

    const metrics = analyzeAudioQuality(decoded.samples, 0.35);
    try std.testing.expect(metrics.isClean());
}
