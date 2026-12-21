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

    return .{
        .samples = samples,
        .sample_rate = sample_rate,
        .channels = num_channels,
    };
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
        // Downsampling: Hann-windowed sinc FIR low-pass + fractional evaluation
        const cutoff: f64 = 0.45 / ratio;
        const radius_i: isize = @intCast(@min(@as(usize, 24), @as(usize, @intFromFloat(@ceil(3.0 * ratio)))));
        const radius_f: f64 = @floatFromInt(radius_i);
        const n_in: isize = @intCast(samples.len);

        for (0..out_len) |i| {
            const center: f64 = @as(f64, @floatFromInt(i)) * ratio;
            const center_idx: isize = @intFromFloat(@floor(center));

            var acc: f64 = 0.0;
            var w_sum: f64 = 0.0;

            var k: isize = -radius_i;
            while (k <= radius_i) : (k += 1) {
                const idx = center_idx + k;
                if (idx < 0 or idx >= n_in) continue;

                const d = @as(f64, @floatFromInt(idx)) - center;
                if (@abs(d) > radius_f) continue;

                // Hann window over [-radius_f, radius_f]
                const win = 0.5 * (1.0 + @cos(std.math.pi * d / radius_f));
                const x = 2.0 * std.math.pi * cutoff * d;
                const sinc = if (@abs(x) < 1e-12) 1.0 else @sin(x) / x;
                const w = win * sinc;

                acc += w * @as(f64, samples[@intCast(idx)]);
                w_sum += w;
            }

            out[i] = if (w_sum > 0.0) @floatCast(acc / w_sum) else 0.0;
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

/// In-place radix-2 Cooley-Tukey FFT on a complex slice whose length is a power of two.
fn fftRadix2InPlace(buf: []Complex) void {
    const n = buf.len;
    std.debug.assert(n > 0 and (n & (n - 1)) == 0);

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
            const tmp = buf[i];
            buf[i] = buf[j];
            buf[j] = tmp;
        }
    }

    // Iterative Cooley-Tukey butterflies
    var len: usize = 2;
    while (len <= n) : (len <<= 1) {
        const half = len >> 1;
        const angle_step: f64 = -2.0 * std.math.pi / @as(f64, @floatFromInt(len));
        const wr_step: f64 = @cos(angle_step);
        const wi_step: f64 = @sin(angle_step);

        var start: usize = 0;
        while (start < n) : (start += len) {
            var wr: f64 = 1.0;
            var wi: f64 = 0.0;
            for (0..half) |k| {
                const w = Complex{
                    .re = @floatCast(wr),
                    .im = @floatCast(wi),
                };
                const u = buf[start + k];
                const v = buf[start + k + half].mul(w);
                buf[start + k] = u.add(v);
                buf[start + k + half] = u.sub(v);

                const next_wr = wr * wr_step - wi * wi_step;
                const next_wi = wr * wi_step + wi * wr_step;
                wr = next_wr;
                wi = next_wi;
            }
        }
    }
}

/// Exact 400-point RFFT using mixed-radix Cooley-Tukey decomposition 400 = 16 x 25.
/// Produces exact `out[0..201]` without zero-padding to 512.
fn rfft400(input: *const [400]f32, out: []Complex) void {
    const N1: usize = 16;
    const N2: usize = 25;

    // Step 1: 25 radix-2 FFTs of length 16 along stride-25 columns
    // t[k1][n2]
    var t: [N1][N2]Complex = undefined;
    var col: [N1]Complex = undefined;

    for (0..N2) |n2| {
        for (0..N1) |n1| {
            col[n1] = .{ .re = input[n1 * N2 + n2], .im = 0.0 };
        }
        fftRadix2InPlace(&col);
        for (0..N1) |k1| {
            // Step 2: Multiply by twiddle factor exp(-2*pi*i * k1 * n2 / 400)
            const angle: f64 = -2.0 * std.math.pi * @as(f64, @floatFromInt(k1 * n2)) / 400.0;
            const tw = Complex{
                .re = @floatCast(@cos(angle)),
                .im = @floatCast(@sin(angle)),
            };
            t[k1][n2] = col[k1].mul(tw);
        }
    }

    // Step 3: 16 DFTs of length 25 along n2 -> X[k1 + 16 * k2]
    // Only compute bins k = k1 + 16 * k2 <= 200.
    for (0..N1) |k1| {
        for (0..N2) |k2| {
            const k = k1 + N1 * k2;
            if (k > 200) break;

            var acc_re: f64 = 0.0;
            var acc_im: f64 = 0.0;
            const base_angle: f64 = -2.0 * std.math.pi * @as(f64, @floatFromInt(k2)) / 25.0;
            for (0..N2) |n2| {
                const a = base_angle * @as(f64, @floatFromInt(n2));
                const c = @cos(a);
                const s = @sin(a);
                const v = t[k1][n2];
                acc_re += @as(f64, v.re) * c - @as(f64, v.im) * s;
                acc_im += @as(f64, v.re) * s + @as(f64, v.im) * c;
            }
            out[k] = .{
                .re = @floatCast(acc_re),
                .im = @floatCast(acc_im),
            };
        }
    }
}

/// Real-to-complex FFT: `input` of length `N` -> `out` of length `N / 2 + 1`.
/// Uses radix-2 Cooley-Tukey for powers of two (<= 4096 stack-allocated),
/// exact mixed-radix `16 x 25` for `N == 400`, and direct DFT fallback otherwise.
pub fn rfft(input: []const f32, out: []Complex) !void {
    const n = input.len;
    if (n == 0 or out.len != n / 2 + 1) return error.InvalidLength;

    if (n == 400) {
        rfft400(input[0..400], out);
        return;
    }

    if ((n & (n - 1)) == 0 and n <= 4096) {
        var buf: [4096]Complex = undefined;
        for (0..n) |i| {
            buf[i] = .{ .re = input[i], .im = 0.0 };
        }
        fftRadix2InPlace(buf[0..n]);
        @memcpy(out, buf[0 .. n / 2 + 1]);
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

// ---------------------------------------------------------------------------
// 4. STFT + Log-Mel Filterbank
// ---------------------------------------------------------------------------

pub const PadMode = enum {
    center_zero,
    none,
};

pub const SpectrumMode = enum {
    power,
    magnitude,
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
        .center_zero => cfg.n_fft / 2,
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

    if (padded_len < cfg.n_fft) {
        return .{
            .data = try allocator.alloc(f32, 0),
            .n_frames = 0,
            .n_mels = cfg.n_mels,
        };
    }

    const n_frames = 1 + (padded_len - cfg.n_fft) / cfg.hop_len;

    // Periodic Hann window of length win_len, centered into n_fft
    const win_fft = try allocator.alloc(f32, cfg.n_fft);
    defer allocator.free(win_fft);
    @memset(win_fft, 0.0);

    const left = (cfg.n_fft - cfg.win_len) / 2;
    const win_len_f: f64 = @floatFromInt(cfg.win_len);
    for (0..cfg.win_len) |i| {
        const w = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / win_len_f);
        win_fft[left + i] = @floatCast(w);
    }

    // Scratch buffers
    const frame_buf = try allocator.alloc(f32, cfg.n_fft);
    defer allocator.free(frame_buf);
    const spec_buf = try allocator.alloc(Complex, n_bins);
    defer allocator.free(spec_buf);
    const mag_buf = try allocator.alloc(f32, n_bins);
    defer allocator.free(mag_buf);

    const out = try allocator.alloc(f32, n_frames * cfg.n_mels);
    errdefer allocator.free(out);

    for (0..n_frames) |t| {
        const start = t * cfg.hop_len;
        for (0..cfg.n_fft) |i| {
            frame_buf[i] = x_pad[start + i] * win_fft[i];
        }

        try rfft(frame_buf, spec_buf);

        for (0..n_bins) |k| {
            const p = spec_buf[k].magSq();
            mag_buf[k] = switch (cfg.spectrum) {
                .power => p,
                .magnitude => @sqrt(p),
            };
        }

        const out_row = out[t * cfg.n_mels .. (t + 1) * cfg.n_mels];
        for (0..cfg.n_mels) |m| {
            const fb_row = fb[m * n_bins .. (m + 1) * n_bins];
            var acc: f32 = 0.0;
            for (0..n_bins) |k| {
                acc += mag_buf[k] * fb_row[k];
            }
            out_row[m] = @log(acc + cfg.log_guard);
        }
    }

    return .{
        .data = out,
        .n_frames = n_frames,
        .n_mels = cfg.n_mels,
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
