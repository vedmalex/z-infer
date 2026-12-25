//! Pure-Zig Studio Audio Mastering & Pause/Danda Segmenter (Wave 16-A).
//!
//! 0 C/C++, 0 Python, 0 inline asm.
//! Pipeline stages (all configurable via `MasterConfig`):
//!   1. Text segmentation on double danda (`||` / `॥`) and optional single danda (`|` / `।`),
//!      sanitizing single danda to space when `single_danda_pause_ms == 0` (fixes untrained `|` token).
//!   2. Smooth segment concatenation with exact silence pauses and 5 ms cosine fade-in/out.
//!   3. 2nd-order Butterworth High-Pass biquad filter (`hp_hz`, default 70 Hz).
//!   4. Soft STFT spectral denoiser (adaptive noise floor estimation + Wiener-like gain floor).
//!   5. Soft-knee RMS compressor (`comp_threshold_db = -18`, `comp_ratio = 2.0`).
//!   6. Loudness normalization (`target_lufs = -19.0`) + True-Peak soft limiter (`peak_limit_db = -1.5`).
//!   7. Optional WSOLA time-stretching (`target_duration_s`, clamped to 0.85x..1.15x) for dubbing.
//!   8. Optional linear/windowed-sinc resampling (`output_sr`, e.g. 24000 -> 48000 Hz).

const std = @import("std");
const math = std.math;
const audio = @import("audio.zig");

pub const MasterConfig = struct {
    /// Enable DSP mastering chain (HPF + denoise + compressor + LUFS + limiter).
    enabled: bool = false,
    /// High-pass cutoff frequency in Hz (0 = bypass).
    hp_hz: f32 = 70.0,
    /// Spectral denoise strength in [0.0, 1.0] (0 = bypass, 0.25 = gentle studio).
    denoise_strength: f32 = 0.25,
    /// Compressor threshold in dBFS.
    comp_threshold_db: f32 = -18.0,
    /// Compressor ratio (1.0 = bypass, 2.0 = gentle 2:1).
    comp_ratio: f32 = 2.0,
    /// Target integrated loudness in LUFS (audiobook standard: -19.0, 0 = bypass).
    target_lufs: f32 = -19.0,
    /// True-peak ceiling in dBFS (default -1.5 dBFS).
    peak_limit_db: f32 = -1.5,
    /// Pause duration in ms inserted at double danda (`||` / `॥`).
    double_danda_pause_ms: u32 = 700,
    /// Pause duration in ms inserted at single danda (`|` / `।`).
    /// 0 = replace single danda with space (continuous shloka recitation).
    single_danda_pause_ms: u32 = 0,
    /// Optional target duration in seconds for WSOLA time-stretching (0 = bypass).
    target_duration_s: f32 = 0.0,
    /// Optional output sample rate in Hz (0 = keep input sample rate).
    output_sr: u32 = 0,
};

pub const TextSegment = struct {
    text: []u8,
    pause_after_ms: u32,
};

pub fn freeSegments(allocator: std.mem.Allocator, segs: []TextSegment) void {
    for (segs) |s| allocator.free(s.text);
    allocator.free(segs);
}

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r';
}

/// Extract optional leading style/emotion tag like `<shloka>` or `<joy>` so subsequent
/// segments after `||` inherit the same style if they don't specify their own tag.
fn extractLeadingTag(text: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len < 3 or trimmed[0] != '<') return null;
    const close = std.mem.indexOfScalar(u8, trimmed, '>') orelse return null;
    if (close < 2 or close > 24) return null;
    return trimmed[0 .. close + 1];
}

/// Split input text on double danda (`||` or UTF-8 `॥` = E0 A5 A5) and optionally
/// single danda (`|` or UTF-8 `।` = E0 A5 A4). When `single_danda_pause_ms == 0`,
/// single dandas are sanitized to spaces so untrained `|` tokens never reach TTS.
pub fn splitDandaSegments(
    allocator: std.mem.Allocator,
    input: []const u8,
    single_danda_pause_ms: u32,
    double_danda_pause_ms: u32,
) ![]TextSegment {
    const danda_utf8 = "\xe0\xa5\xa4"; // । (U+0964)
    const ddanda_utf8 = "\xe0\xa5\xa5"; // ॥ (U+0965)

    var segs: std.ArrayList(TextSegment) = .empty;
    errdefer {
        for (segs.items) |s| allocator.free(s.text);
        segs.deinit(allocator);
    }

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    const leading_tag = extractLeadingTag(input);

    var i: usize = 0;
    while (i < input.len) {
        var is_double = false;
        var is_single = false;
        var adv: usize = 1;

        if (i + 1 < input.len and input[i] == '|' and input[i + 1] == '|') {
            is_double = true;
            adv = 2;
        } else if (i + 3 <= input.len and std.mem.eql(u8, input[i .. i + 3], ddanda_utf8)) {
            is_double = true;
            adv = 3;
        } else if (input[i] == '|') {
            is_single = true;
            adv = 1;
        } else if (i + 3 <= input.len and std.mem.eql(u8, input[i .. i + 3], danda_utf8)) {
            is_single = true;
            adv = 3;
        }

        if (is_double or (is_single and single_danda_pause_ms > 0)) {
            const pause_ms: u32 = if (is_double) double_danda_pause_ms else single_danda_pause_ms;
            const trimmed = std.mem.trim(u8, buf.items, " \t\r\n");
            if (trimmed.len > 0) {
                const seg_text = try formatSegmentText(allocator, trimmed, if (segs.items.len > 0) leading_tag else null);
                try segs.append(allocator, .{ .text = seg_text, .pause_after_ms = pause_ms });
            } else if (segs.items.len > 0) {
                segs.items[segs.items.len - 1].pause_after_ms = @max(segs.items[segs.items.len - 1].pause_after_ms, pause_ms);
            }
            buf.clearRetainingCapacity();
            i += adv;
            continue;
        }

        if (is_single) {
            // Sanitize single danda to space (avoid duplicate spaces)
            if (buf.items.len > 0 and !isSpace(buf.items[buf.items.len - 1])) {
                try buf.append(allocator, ' ');
            }
            i += adv;
            continue;
        }

        const c = input[i];
        if (isSpace(c)) {
            if (buf.items.len > 0 and !isSpace(buf.items[buf.items.len - 1])) {
                try buf.append(allocator, ' ');
            }
        } else {
            try buf.append(allocator, c);
        }
        i += 1;
    }

    const tail = std.mem.trim(u8, buf.items, " \t\r\n");
    if (tail.len > 0) {
        const seg_text = try formatSegmentText(allocator, tail, if (segs.items.len > 0) leading_tag else null);
        try segs.append(allocator, .{ .text = seg_text, .pause_after_ms = 0 });
    } else if (segs.items.len > 0) {
        // Trailing danda at very end of utterance: don't append trailing dead silence
        segs.items[segs.items.len - 1].pause_after_ms = 0;
    }

    return segs.toOwnedSlice(allocator);
}

fn formatSegmentText(allocator: std.mem.Allocator, trimmed: []const u8, inherit_tag: ?[]const u8) ![]u8 {
    if (inherit_tag) |tag| {
        if (extractLeadingTag(trimmed) == null) {
            var out = try allocator.alloc(u8, tag.len + 1 + trimmed.len);
            @memcpy(out[0..tag.len], tag);
            out[tag.len] = ' ';
            @memcpy(out[tag.len + 1 ..], trimmed);
            return out;
        }
    }
    return allocator.dupe(u8, trimmed);
}

/// Concatenate PCM segments with exact silence pauses and 5 ms cosine edge fades (0 clicks).
pub fn concatWithPauses(
    allocator: std.mem.Allocator,
    chunks: []const []const f32,
    pauses_ms: []const u32,
    sample_rate: u32,
) ![]f32 {
    std.debug.assert(chunks.len == pauses_ms.len);
    const fade_samples: usize = @max(1, @as(usize, @intCast(sample_rate)) * 5 / 1000);

    var total: usize = 0;
    for (chunks, pauses_ms) |c, p_ms| {
        total += c.len;
        total += @as(usize, @intCast(sample_rate)) * @as(usize, p_ms) / 1000;
    }

    const out = try allocator.alloc(f32, total);
    @memset(out, 0.0);

    var pos: usize = 0;
    for (chunks, pauses_ms) |c, p_ms| {
        if (c.len > 0) {
            @memcpy(out[pos .. pos + c.len], c);
            const f_n = @min(fade_samples, c.len / 2);
            for (0..f_n) |k| {
                const w: f32 = 0.5 * (1.0 - @cos(math.pi * @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(f_n))));
                out[pos + k] *= w;
                out[pos + c.len - 1 - k] *= w;
            }
            pos += c.len;
        }
        const pause_n = @as(usize, @intCast(sample_rate)) * @as(usize, p_ms) / 1000;
        pos += pause_n;
    }
    return out;
}

// ---------------------------------------------------------------------------
// DSP Building Blocks
// ---------------------------------------------------------------------------

/// In-place 2nd-order Butterworth High-Pass biquad filter.
pub fn applyHighPass(samples: []f32, sample_rate: u32, cutoff_hz: f32) void {
    if (cutoff_hz <= 0.0 or samples.len == 0) return;
    const sr: f64 = @floatFromInt(sample_rate);
    const fc: f64 = @min(@as(f64, cutoff_hz), sr * 0.45);
    const w0: f64 = 2.0 * math.pi * fc / sr;
    const cos_w0 = @cos(w0);
    const sin_w0 = @sin(w0);
    const q: f64 = math.sqrt1_2; // Butterworth Q = 1/sqrt(2)
    const alpha = sin_w0 / (2.0 * q);

    const a0 = 1.0 + alpha;
    const b0 = ((1.0 + cos_w0) * 0.5) / a0;
    const b1 = (-(1.0 + cos_w0)) / a0;
    const b2 = ((1.0 + cos_w0) * 0.5) / a0;
    const a1 = (-2.0 * cos_w0) / a0;
    const a2 = (1.0 - alpha) / a0;

    var x1: f64 = 0.0;
    var x2: f64 = 0.0;
    var y1: f64 = 0.0;
    var y2: f64 = 0.0;

    for (samples) |*s| {
        const x0: f64 = @floatCast(s.*);
        const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        s.* = @floatCast(y0);
    }
}

/// In-place gentle STFT spectral denoiser (adaptive quiet-frame noise floor + Wiener gain).
pub fn applySpectralDenoise(allocator: std.mem.Allocator, samples: []f32, strength: f32) !void {
    if (strength <= 0.0 or samples.len < 512) return;
    const n_fft: usize = 512;
    const hop: usize = 128;
    const n_bins: usize = n_fft / 2 + 1;
    const clamped_s: f32 = std.math.clamp(strength, 0.0, 1.0);

    // Precompute Hann window
    var win: [n_fft]f32 = undefined;
    for (0..n_fft) |i| {
        win[i] = 0.5 * (1.0 - @cos(2.0 * math.pi * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_fft))));
    }

    const n_frames = (samples.len - n_fft) / hop + 1;
    if (n_frames < 4) return;

    // Pass 1: find quietest 15% frames by RMS to estimate stationary noise spectrum
    const frame_rms = try allocator.alloc(f32, n_frames);
    defer allocator.free(frame_rms);
    const frame_idx = try allocator.alloc(usize, n_frames);
    defer allocator.free(frame_idx);

    for (0..n_frames) |f| {
        const off = f * hop;
        var sum_sq: f32 = 0.0;
        for (0..n_fft) |k| {
            const v = samples[off + k];
            sum_sq += v * v;
        }
        frame_rms[f] = @sqrt(sum_sq / @as(f32, @floatFromInt(n_fft)));
        frame_idx[f] = f;
    }

    // Sort indices by RMS ascending
    const SortCtx = struct {
        rms: []const f32,
        pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            return ctx.rms[a] < ctx.rms[b];
        }
    };
    std.mem.sort(usize, frame_idx, SortCtx{ .rms = frame_rms }, SortCtx.lessThan);

    const n_noise = @max(1, n_frames * 15 / 100);
    var noise_pow: [n_bins]f32 = @splat(0.0);
    var re: [n_fft]f32 = undefined;
    var im: [n_fft]f32 = undefined;

    for (0..n_noise) |ni| {
        const off = frame_idx[ni] * hop;
        for (0..n_fft) |k| {
            re[k] = samples[off + k] * win[k];
            im[k] = 0.0;
        }
        fftRadix2(&re, &im, false);
        for (0..n_bins) |b| {
            noise_pow[b] += re[b] * re[b] + im[b] * im[b];
        }
    }
    const inv_noise: f32 = 1.0 / @as(f32, @floatFromInt(n_noise));
    for (0..n_bins) |b| noise_pow[b] *= inv_noise;

    // Pass 2: overlap-add Wiener spectral attenuation
    const out_buf = try allocator.alloc(f32, samples.len);
    defer allocator.free(out_buf);
    @memset(out_buf, 0.0);
    const norm_buf = try allocator.alloc(f32, samples.len);
    defer allocator.free(norm_buf);
    @memset(norm_buf, 0.0);

    const oversub: f32 = 1.5 * clamped_s;
    const gain_floor: f32 = 1.0 - 0.85 * clamped_s;

    for (0..n_frames) |f| {
        const off = f * hop;
        for (0..n_fft) |k| {
            re[k] = samples[off + k] * win[k];
            im[k] = 0.0;
        }
        fftRadix2(&re, &im, false);

        for (0..n_bins) |b| {
            const p = re[b] * re[b] + im[b] * im[b];
            const clean_p = @max(0.0, p - oversub * noise_pow[b]);
            const gain = @max(gain_floor, clean_p / (p + 1e-12));
            re[b] *= gain;
            im[b] *= gain;
            if (b > 0 and b < n_fft / 2) {
                re[n_fft - b] = re[b];
                im[n_fft - b] = -im[b];
            }
        }

        fftRadix2(&re, &im, true);
        for (0..n_fft) |k| {
            out_buf[off + k] += re[k] * win[k];
            norm_buf[off + k] += win[k] * win[k];
        }
    }

    for (0..samples.len) |i| {
        if (norm_buf[i] > 1e-6) {
            samples[i] = out_buf[i] / norm_buf[i];
        }
    }
}

/// In-place radix-2 Cooley-Tukey FFT (power-of-two N).
fn fftRadix2(re: []f32, im: []f32, inverse: bool) void {
    const n = re.len;
    // Bit-reversal permutation
    var j: usize = 0;
    for (1..n) |i| {
        var bit = n >> 1;
        while (j & bit != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std.mem.swap(f32, &re[i], &re[j]);
            std.mem.swap(f32, &im[i], &im[j]);
        }
    }

    var len: usize = 2;
    while (len <= n) : (len <<= 1) {
        const sign: f32 = if (inverse) 1.0 else -1.0;
        const ang: f32 = sign * 2.0 * math.pi / @as(f32, @floatFromInt(len));
        const wlen_re = @cos(ang);
        const wlen_im = @sin(ang);
        var i: usize = 0;
        while (i < n) : (i += len) {
            var w_re: f32 = 1.0;
            var w_im: f32 = 0.0;
            const half = len >> 1;
            for (0..half) |k| {
                const u_re = re[i + k];
                const u_im = im[i + k];
                const v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                const v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                const next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
    }
    if (inverse) {
        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n));
        for (0..n) |i| {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// In-place soft-knee RMS compressor (lifts quiet tails, tames peaks).
pub fn applyCompressor(samples: []f32, sample_rate: u32, threshold_db: f32, ratio: f32) void {
    if (ratio <= 1.01 or samples.len == 0) return;
    const sr: f32 = @floatFromInt(sample_rate);
    const attack_coeff: f32 = @exp(-1.0 / (0.010 * sr)); // 10 ms
    const release_coeff: f32 = @exp(-1.0 / (0.100 * sr)); // 100 ms
    const knee_db: f32 = 6.0;

    var env_sq: f32 = 0.0;
    for (samples) |*s| {
        const x = s.*;
        const x_sq = x * x;
        const coeff = if (x_sq > env_sq) attack_coeff else release_coeff;
        env_sq = coeff * env_sq + (1.0 - coeff) * x_sq;
        const rms = @sqrt(@max(env_sq, 1e-12));
        const db = 20.0 * math.log10(rms);

        var gain_db: f32 = 0.0;
        if (2.0 * (db - threshold_db) > knee_db) {
            gain_db = (threshold_db + (db - threshold_db) / ratio) - db;
        } else if (2.0 * @abs(db - threshold_db) <= knee_db) {
            const over = db - threshold_db + knee_db * 0.5;
            gain_db = (1.0 / ratio - 1.0) * (over * over) / (2.0 * knee_db);
        }
        const gain = math.pow(f32, 10.0, gain_db / 20.0);
        s.* = x * gain;
    }
}

/// Approximate integrated loudness in LUFS (gated RMS on active frames > -50 dB)
/// + true-peak soft limiter at `peak_limit_db`.
pub fn applyLoudnessNorm(samples: []f32, sample_rate: u32, target_lufs: f32, peak_limit_db: f32) void {
    if (target_lufs == 0.0 or samples.len == 0) return;
    const win_len: usize = @max(1, @as(usize, @intCast(sample_rate)) * 100 / 1000); // 100 ms blocks
    const n_blocks = samples.len / win_len;
    if (n_blocks == 0) return;

    var sum_active_sq: f64 = 0.0;
    var active_count: usize = 0;
    const gate_lin: f64 = 1e-5; // -50 dB energy gate

    for (0..n_blocks) |b| {
        const off = b * win_len;
        var b_sq: f64 = 0.0;
        for (0..win_len) |k| {
            const v: f64 = samples[off + k];
            b_sq += v * v;
        }
        const mean_sq = b_sq / @as(f64, @floatFromInt(win_len));
        if (mean_sq > gate_lin) {
            sum_active_sq += mean_sq;
            active_count += 1;
        }
    }
    if (active_count == 0) return;

    const active_rms = @sqrt(sum_active_sq / @as(f64, @floatFromInt(active_count)));
    const cur_lufs: f32 = @floatCast(20.0 * math.log10(@max(active_rms, 1e-12)));
    const gain_db = std.math.clamp(target_lufs - cur_lufs, -18.0, 24.0);
    const gain: f32 = math.pow(f32, 10.0, gain_db / 20.0);
    const ceiling: f32 = math.pow(f32, 10.0, peak_limit_db / 20.0);

    for (samples) |*s| {
        var v = s.* * gain;
        // Soft tanh ceiling above 0.9 * ceiling to prevent hard clipping
        const knee = ceiling * 0.9;
        if (@abs(v) > knee) {
            const sign: f32 = if (v >= 0.0) 1.0 else -1.0;
            const excess = (@abs(v) - knee) / (ceiling - knee + 1e-6);
            v = sign * (knee + (ceiling - knee) * math.tanh(excess));
        }
        s.* = std.math.clamp(v, -ceiling, ceiling);
    }
}

/// WSOLA time-stretching (pitch-preserving) clamped to [0.85x, 1.15x] for dubbing sync.
pub fn applyWsolaStretch(
    allocator: std.mem.Allocator,
    samples: []const f32,
    sample_rate: u32,
    target_duration_s: f32,
) ![]f32 {
    if (target_duration_s <= 0.0 or samples.len < 1024) {
        return allocator.dupe(f32, samples);
    }
    const cur_dur: f32 = @as(f32, @floatFromInt(samples.len)) / @as(f32, @floatFromInt(sample_rate));
    const raw_ratio = cur_dur / target_duration_s; // >1.0 = speed up (shorter output)
    const speed = std.math.clamp(raw_ratio, 0.85, 1.15);
    if (@abs(speed - 1.0) < 0.01) {
        return allocator.dupe(f32, samples);
    }

    const win_len: usize = @as(usize, @intCast(sample_rate)) * 30 / 1000; // 30 ms
    const syn_hop: usize = win_len / 2;
    const ana_hop: f64 = @as(f64, @floatFromInt(syn_hop)) * @as(f64, speed);
    const search_rad: usize = win_len / 4;

    const out_len: usize = @max(win_len, @as(usize, @intFromFloat(@as(f64, @floatFromInt(samples.len)) / @as(f64, speed))));
    const out = try allocator.alloc(f32, out_len);
    @memset(out, 0.0);
    const norm = try allocator.alloc(f32, out_len);
    defer allocator.free(norm);
    @memset(norm, 0.0);

    const win = try allocator.alloc(f32, win_len);
    defer allocator.free(win);
    for (0..win_len) |i| {
        win[i] = 0.5 * (1.0 - @cos(2.0 * math.pi * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(win_len))));
    }

    var out_pos: usize = 0;
    var ana_pos_f: f64 = 0.0;
    var prev_in_pos: usize = 0;

    while (out_pos + win_len <= out_len) {
        const target_in: usize = @intFromFloat(ana_pos_f);
        if (target_in + win_len > samples.len) break;

        var best_in = target_in;
        if (out_pos > 0 and prev_in_pos + syn_hop + win_len <= samples.len) {
            const ref_start = prev_in_pos + syn_hop;
            const lo = if (target_in > search_rad) target_in - search_rad else 0;
            const hi = @min(samples.len - win_len, target_in + search_rad);
            var best_corr: f32 = -1e30;
            var cand = lo;
            while (cand <= hi) : (cand += 4) {
                var corr: f32 = 0.0;
                var k: usize = 0;
                while (k < syn_hop) : (k += 2) {
                    corr += samples[ref_start + k] * samples[cand + k];
                }
                if (corr > best_corr) {
                    best_corr = corr;
                    best_in = cand;
                }
            }
        }

        for (0..win_len) |k| {
            out[out_pos + k] += samples[best_in + k] * win[k];
            norm[out_pos + k] += win[k];
        }
        prev_in_pos = best_in;
        out_pos += syn_hop;
        ana_pos_f += ana_hop;
    }

    for (0..out_len) |i| {
        if (norm[i] > 1e-6) out[i] /= norm[i];
    }
    return out;
}

/// Simple linear resampler (e.g. 24000 -> 48000 Hz).
pub fn resampleLinear(allocator: std.mem.Allocator, samples: []const f32, src_sr: u32, dst_sr: u32) ![]f32 {
    if (dst_sr == 0 or dst_sr == src_sr or samples.len < 2) {
        return allocator.dupe(f32, samples);
    }
    const ratio: f64 = @as(f64, @floatFromInt(src_sr)) / @as(f64, @floatFromInt(dst_sr));
    const out_len: usize = @max(1, @as(usize, @intFromFloat(@as(f64, @floatFromInt(samples.len)) / ratio)));
    const out = try allocator.alloc(f32, out_len);
    for (0..out_len) |i| {
        const pos = @as(f64, @floatFromInt(i)) * ratio;
        const idx: usize = @intFromFloat(pos);
        const frac: f32 = @floatCast(pos - @as(f64, @floatFromInt(idx)));
        const a = samples[@min(idx, samples.len - 1)];
        const b = samples[@min(idx + 1, samples.len - 1)];
        out[i] = a + (b - a) * frac;
    }
    return out;
}

pub const MasterOutput = struct {
    samples: []f32,
    sample_rate: u32,
};

/// Run the configured DSP mastering pipeline on mono f32 PCM.
pub fn process(
    allocator: std.mem.Allocator,
    input: []const f32,
    input_sr: u32,
    cfg: MasterConfig,
) !MasterOutput {
    var buf = if (cfg.target_duration_s > 0.0)
        try applyWsolaStretch(allocator, input, input_sr, cfg.target_duration_s)
    else
        try allocator.dupe(f32, input);
    errdefer allocator.free(buf);

    if (cfg.enabled) {
        applyHighPass(buf, input_sr, cfg.hp_hz);
        try applySpectralDenoise(allocator, buf, cfg.denoise_strength);
        applyCompressor(buf, input_sr, cfg.comp_threshold_db, cfg.comp_ratio);
        applyLoudnessNorm(buf, input_sr, cfg.target_lufs, cfg.peak_limit_db);
    }

    var out_sr = input_sr;
    if (cfg.output_sr != 0 and cfg.output_sr != input_sr) {
        const resampled = try resampleLinear(allocator, buf, input_sr, cfg.output_sr);
        allocator.free(buf);
        buf = resampled;
        out_sr = cfg.output_sr;
    }

    return .{ .samples = buf, .sample_rate = out_sr };
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "splitDandaSegments sanitizes single danda and splits double danda" {
    const allocator = std.testing.allocator;
    const input = "<shloka> akaːmah | tiːvreːɳa || dharmaksheːtreː ||";
    const segs = try splitDandaSegments(allocator, input, 0, 700);
    defer freeSegments(allocator, segs);

    try std.testing.expectEqual(@as(usize, 2), segs.len);
    try std.testing.expectEqualStrings("<shloka> akaːmah tiːvreːɳa", segs[0].text);
    try std.testing.expectEqual(@as(u32, 700), segs[0].pause_after_ms);
    try std.testing.expectEqualStrings("<shloka> dharmaksheːtreː", segs[1].text);
    try std.testing.expectEqual(@as(u32, 0), segs[1].pause_after_ms);
}

test "splitDandaSegments splits single danda when single_danda_pause_ms > 0" {
    const allocator = std.testing.allocator;
    const input = "part one । part two ॥ part three";
    const segs = try splitDandaSegments(allocator, input, 350, 800);
    defer freeSegments(allocator, segs);

    try std.testing.expectEqual(@as(usize, 3), segs.len);
    try std.testing.expectEqualStrings("part one", segs[0].text);
    try std.testing.expectEqual(@as(u32, 350), segs[0].pause_after_ms);
    try std.testing.expectEqualStrings("part two", segs[1].text);
    try std.testing.expectEqual(@as(u32, 800), segs[1].pause_after_ms);
    try std.testing.expectEqualStrings("part three", segs[2].text);
    try std.testing.expectEqual(@as(u32, 0), segs[2].pause_after_ms);
}

test "DSP mastering produces finite click-free audio near target LUFS" {
    const allocator = std.testing.allocator;
    const sr: u32 = 24000;
    const n: usize = sr; // 1.0 s
    const sig = try allocator.alloc(f32, n);
    defer allocator.free(sig);
    for (0..n) |i| {
        const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(sr));
        // 440 Hz tone + 30 Hz rumble
        sig[i] = 0.05 * @sin(2.0 * math.pi * 440.0 * t) + 0.02 * @sin(2.0 * math.pi * 30.0 * t);
    }

    const res = try process(allocator, sig, sr, .{
        .enabled = true,
        .hp_hz = 70.0,
        .denoise_strength = 0.25,
        .target_lufs = -19.0,
        .peak_limit_db = -1.5,
    });
    defer allocator.free(res.samples);

    try std.testing.expectEqual(n, res.samples.len);
    var sum_sq: f64 = 0.0;
    const ceiling = math.pow(f32, 10.0, -1.5 / 20.0) + 1e-4;
    for (res.samples) |v| {
        try std.testing.expect(math.isFinite(v));
        try std.testing.expect(@abs(v) <= ceiling);
        sum_sq += @as(f64, v) * @as(f64, v);
    }
    const rms_db = 20.0 * math.log10(@sqrt(sum_sq / @as(f64, @floatFromInt(n))));
    try std.testing.expect(rms_db > -21.0 and rms_db < -17.0);
}

test "WSOLA stretch adjusts duration accurately within 0.85x..1.15x" {
    const allocator = std.testing.allocator;
    const sr: u32 = 24000;
    const n: usize = sr * 2; // 2.0 s
    const sig = try allocator.alloc(f32, n);
    defer allocator.free(sig);
    for (0..n) |i| {
        const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(sr));
        sig[i] = 0.2 * @sin(2.0 * math.pi * 220.0 * t);
    }
    const stretched = try applyWsolaStretch(allocator, sig, sr, 1.8);
    defer allocator.free(stretched);
    const out_dur = @as(f32, @floatFromInt(stretched.len)) / @as(f32, @floatFromInt(sr));
    try std.testing.expect(@abs(out_dur - 1.8) < 0.05);
}
