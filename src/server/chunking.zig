const std = @import("std");

pub const ChunkRange = struct {
    start_sample: usize,
    end_sample: usize,
    start_s: f64,
    end_s: f64,
};

pub const SilenceRange = struct {
    start_s: f64,
    end_s: f64,
};

pub const VadSegment = struct {
    start_sample: usize,
    end_sample: usize,
};

pub const Word = struct {
    word: []u8,
    start: f64,
    end: f64,

    pub fn deinit(self: *Word, allocator: std.mem.Allocator) void {
        allocator.free(self.word);
        self.word = &.{};
    }

    pub fn clone(self: Word, allocator: std.mem.Allocator) !Word {
        return .{
            .word = try allocator.dupe(u8, self.word),
            .start = self.start,
            .end = self.end,
        };
    }
};

pub const Segment = struct {
    id: usize,
    start: f64,
    end: f64,
    text: []u8,
    words: ?[]Word = null,
    speaker_id: ?[]u8 = null,

    pub fn deinit(self: *Segment, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        self.text = &.{};
        if (self.words) |ws| {
            for (ws) |*w| w.deinit(allocator);
            allocator.free(ws);
            self.words = null;
        }
        if (self.speaker_id) |spk| {
            allocator.free(spk);
            self.speaker_id = null;
        }
    }

    pub fn clone(self: Segment, allocator: std.mem.Allocator, new_id: usize) !Segment {
        const text_copy = try allocator.dupe(u8, self.text);
        errdefer allocator.free(text_copy);

        var words_copy: ?[]Word = null;
        errdefer if (words_copy) |ws| {
            for (ws) |*w| w.deinit(allocator);
            allocator.free(ws);
        };
        if (self.words) |ws| {
            const dst = try allocator.alloc(Word, ws.len);
            var filled: usize = 0;
            errdefer {
                for (dst[0..filled]) |*w| w.deinit(allocator);
                allocator.free(dst);
            }
            for (ws, 0..) |w, i| {
                dst[i] = try w.clone(allocator);
                filled = i + 1;
            }
            words_copy = dst;
        }

        const spk_copy: ?[]u8 = if (self.speaker_id) |spk| try allocator.dupe(u8, spk) else null;

        return .{
            .id = new_id,
            .start = self.start,
            .end = self.end,
            .text = text_copy,
            .words = words_copy,
            .speaker_id = spk_copy,
        };
    }
};

pub fn deinitSegments(allocator: std.mem.Allocator, segments: []Segment) void {
    for (segments) |*seg| seg.deinit(allocator);
    allocator.free(segments);
}

pub const SegmentGranularity = enum {
    auto,
    sentence,
    short,
    word,
};

pub fn isDeadSilence(pcm: []const f32) bool {
    for (pcm) |s| {
        if (@abs(s) >= 1e-6) return false;
    }
    return true;
}

const PauseRun = struct {
    start_sample: usize,
    end_sample: usize,
    mid_sample: usize,
    dur_s: f64,
};

fn findBestPauseCut(
    rms: []const f32,
    threshold: f32,
    hop_samples: usize,
    sr_f: f64,
    win_start: usize,
    win_end: usize,
    target: usize,
    min_pause_sec: f64,
) ?usize {
    if (rms.len == 0 or win_end <= win_start) return null;
    const f_start = @min(win_start / hop_samples, rms.len - 1);
    const f_end = @min((win_end + hop_samples - 1) / hop_samples, rms.len);
    if (f_end <= f_start) return null;

    var best_mid: ?usize = null;
    var best_dist: usize = std.math.maxInt(usize);

    var i: usize = f_start;
    while (i < f_end) {
        if (rms[i] <= threshold) {
            const run_start = i;
            while (i < f_end and rms[i] <= threshold) : (i += 1) {}
            const run_end = i;
            const start_s = run_start * hop_samples;
            const end_s = run_end * hop_samples;
            const dur_s = @as(f64, @floatFromInt(end_s - start_s)) / sr_f;
            if (dur_s >= min_pause_sec) {
                const mid = std.math.clamp((start_s + end_s) / 2, win_start, win_end);
                const dist = if (mid >= target) mid - target else target - mid;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_mid = mid;
                }
            }
        } else {
            i += 1;
        }
    }
    return best_mid;
}

fn findMinEnergyCut(
    rms: []const f32,
    hop_samples: usize,
    win_start: usize,
    win_end: usize,
) usize {
    if (rms.len == 0 or win_end <= win_start) return win_end;
    const f_start = @min(win_start / hop_samples, rms.len - 1);
    const f_end = @min((win_end + hop_samples - 1) / hop_samples, rms.len);
    if (f_end <= f_start) return win_end;

    // 100 ms moving window = 10 frames at 10 ms hop
    const win_frames: usize = @min(10, f_end - f_start);
    var sum: f64 = 0.0;
    for (f_start..f_start + win_frames) |k| {
        const v: f64 = rms[k];
        sum += v * v;
    }
    var best_sum = sum;
    var best_frame = f_start + win_frames / 2;

    var k: usize = f_start + win_frames;
    while (k < f_end) : (k += 1) {
        const add_v: f64 = rms[k];
        const sub_v: f64 = rms[k - win_frames];
        sum += add_v * add_v - sub_v * sub_v;
        if (sum < best_sum) {
            best_sum = sum;
            best_frame = k - win_frames / 2;
        }
    }
    return std.math.clamp(best_frame * hop_samples, win_start, win_end);
}

pub fn splitAudioByEnergy(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    sample_rate: u32,
    max_chunk_sec: f64,
    search_sec: f64,
    min_pause_sec: f64,
) ![]ChunkRange {
    if (pcm.len == 0 or sample_rate == 0 or max_chunk_sec <= 0.0) {
        return try allocator.alloc(ChunkRange, 0);
    }

    const sr_f: f64 = @floatFromInt(sample_rate);
    const max_samples: usize = @max(1, @as(usize, @intFromFloat(@round(max_chunk_sec * sr_f))));

    var chunks: std.ArrayList(ChunkRange) = .empty;
    errdefer chunks.deinit(allocator);

    if (pcm.len <= max_samples) {
        try chunks.append(allocator, .{
            .start_sample = 0,
            .end_sample = pcm.len,
            .start_s = 0.0,
            .end_s = @as(f64, @floatFromInt(pcm.len)) / sr_f,
        });
        return try chunks.toOwnedSlice(allocator);
    }

    // 20 ms frame, 10 ms hop
    const frame_samples: usize = @max(1, @as(usize, @intFromFloat(@round(0.020 * sr_f))));
    const hop_samples: usize = @max(1, @as(usize, @intFromFloat(@round(0.010 * sr_f))));
    const num_frames: usize = (pcm.len + hop_samples - 1) / hop_samples;

    const rms = try allocator.alloc(f32, num_frames);
    defer allocator.free(rms);

    var nonzero: std.ArrayList(f32) = .empty;
    defer nonzero.deinit(allocator);
    try nonzero.ensureTotalCapacity(allocator, num_frames);

    var has_digital_silence = false;
    for (0..num_frames) |fi| {
        const s0 = fi * hop_samples;
        const s1 = @min(s0 + frame_samples, pcm.len);
        var sum_sq: f64 = 0.0;
        for (pcm[s0..s1]) |v| {
            const vf: f64 = v;
            sum_sq += vf * vf;
        }
        const r: f32 = @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(s1 - s0))));
        rms[fi] = r;
        if (r <= 1e-6) {
            has_digital_silence = true;
        } else {
            nonzero.appendAssumeCapacity(r);
        }
    }

    var threshold: f32 = 1e-6;
    if (nonzero.items.len > 0) {
        std.mem.sort(f32, nonzero.items, {}, std.sort.asc(f32));
        const n = nonzero.items.len;
        const p85 = nonzero.items[(n - 1) * 85 / 100];
        const p5 = nonzero.items[(n - 1) * 5 / 100];
        const db_m36: f32 = p85 * 0.0158489319; // 10^(-36/20)
        const db_m24: f32 = p85 * 0.0630957344; // 10^(-24/20)
        if (has_digital_silence) {
            threshold = db_m36;
        } else {
            threshold = @min(@max(db_m36, p5 * 1.15), db_m24);
        }
    }

    const search_samples: usize = @as(usize, @intFromFloat(@round(@max(0.0, search_sec) * sr_f)));
    const min_step_samples: usize = @max(1, @as(usize, @intFromFloat(@round(0.45 * max_chunk_sec * sr_f))));
    const short_tail_samples: usize = sample_rate; // 1.0s

    var pos: usize = 0;
    while (pos < pcm.len) {
        const remaining = pcm.len - pos;
        if (remaining <= max_samples or (remaining <= max_samples + short_tail_samples and remaining <= max_samples + search_samples)) {
            try chunks.append(allocator, .{
                .start_sample = pos,
                .end_sample = pcm.len,
                .start_s = @as(f64, @floatFromInt(pos)) / sr_f,
                .end_s = @as(f64, @floatFromInt(pcm.len)) / sr_f,
            });
            break;
        }

        const target = pos + max_samples;
        const lo_primary = if (target > search_samples) @max(pos + min_step_samples, target - search_samples) else pos + min_step_samples;
        const hi_primary = @min(pcm.len, target + search_samples);
        const lo_back = pos + min_step_samples;

        // Tier 1: pause >= min_pause_sec in [target ± search_sec], else backward to pos + 0.45 * max_chunk_sec
        var cut = findBestPauseCut(rms, threshold, hop_samples, sr_f, lo_primary, hi_primary, target, min_pause_sec);
        if (cut == null and lo_back < lo_primary) {
            cut = findBestPauseCut(rms, threshold, hop_samples, sr_f, lo_back, lo_primary, target, min_pause_sec);
        }
        // Tier 2: pause >= 0.15s
        if (cut == null) {
            cut = findBestPauseCut(rms, threshold, hop_samples, sr_f, lo_primary, hi_primary, target, 0.15);
        }
        if (cut == null and lo_back < lo_primary) {
            cut = findBestPauseCut(rms, threshold, hop_samples, sr_f, lo_back, lo_primary, target, 0.15);
        }
        // Tier 3: minimum 100 ms moving energy
        var final_cut = cut orelse findMinEnergyCut(rms, hop_samples, lo_primary, hi_primary);
        if (final_cut <= pos) {
            final_cut = @min(pcm.len, target);
        }

        // If the remaining tail after final_cut is < 1.0s and merging stays within target + search_sec, absorb it
        if (pcm.len > final_cut and (pcm.len - final_cut) < short_tail_samples and pcm.len <= hi_primary) {
            final_cut = pcm.len;
        }

        try chunks.append(allocator, .{
            .start_sample = pos,
            .end_sample = final_cut,
            .start_s = @as(f64, @floatFromInt(pos)) / sr_f,
            .end_s = @as(f64, @floatFromInt(final_cut)) / sr_f,
        });
        pos = final_cut;
    }

    return try chunks.toOwnedSlice(allocator);
}

pub fn splitAudioByVadSegments(
    allocator: std.mem.Allocator,
    vad_segments: []const VadSegment,
    total_samples: usize,
    sample_rate: u32,
    max_chunk_sec: f64,
) ![]ChunkRange {
    if (total_samples == 0 or sample_rate == 0 or max_chunk_sec <= 0.0 or vad_segments.len == 0) {
        return try allocator.alloc(ChunkRange, 0);
    }

    const sr_f: f64 = @floatFromInt(sample_rate);
    const max_samples: usize = @max(1, @as(usize, @intFromFloat(@round(max_chunk_sec * sr_f))));

    var chunks: std.ArrayList(ChunkRange) = .empty;
    errdefer chunks.deinit(allocator);

    var cur_start: ?usize = null;
    var cur_end: usize = 0;

    for (vad_segments) |seg| {
        const s = @min(seg.start_sample, total_samples);
        const e = @min(seg.end_sample, total_samples);
        if (e <= s) continue;

        if (cur_start) |cs| {
            if (e - cs <= max_samples) {
                cur_end = @max(cur_end, e);
                continue;
            }
            try chunks.append(allocator, .{
                .start_sample = cs,
                .end_sample = cur_end,
                .start_s = @as(f64, @floatFromInt(cs)) / sr_f,
                .end_s = @as(f64, @floatFromInt(cur_end)) / sr_f,
            });
            cur_start = null;
        }

        if (e - s <= max_samples) {
            cur_start = s;
            cur_end = e;
        } else {
            var p = s;
            while (p < e) {
                const next_p = @min(p + max_samples, e);
                try chunks.append(allocator, .{
                    .start_sample = p,
                    .end_sample = next_p,
                    .start_s = @as(f64, @floatFromInt(p)) / sr_f,
                    .end_s = @as(f64, @floatFromInt(next_p)) / sr_f,
                });
                p = next_p;
            }
        }
    }

    if (cur_start) |cs| {
        try chunks.append(allocator, .{
            .start_sample = cs,
            .end_sample = cur_end,
            .start_s = @as(f64, @floatFromInt(cs)) / sr_f,
            .end_s = @as(f64, @floatFromInt(cur_end)) / sr_f,
        });
    }

    return try chunks.toOwnedSlice(allocator);
}

pub fn shiftAndClipSegments(segments: []Segment, offset_s: f64, end_s: f64) void {
    const lo = offset_s;
    const hi = @max(offset_s, end_s);
    for (segments) |*seg| {
        seg.start = std.math.clamp(seg.start + offset_s, lo, hi);
        seg.end = std.math.clamp(seg.end + offset_s, seg.start, hi);
        if (seg.words) |ws| {
            for (ws) |*w| {
                w.start = std.math.clamp(w.start + offset_s, lo, hi);
                w.end = std.math.clamp(w.end + offset_s, w.start, hi);
            }
        }
    }
}

fn endsWithSentencePunct(s: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, s, " \t\r\n\"')]}");
    if (trimmed.len == 0) return false;
    const last = trimmed[trimmed.len - 1];
    return last == '.' or last == '!' or last == '?';
}

fn emitWordGroup(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(Segment),
    group: []const Word,
    speaker_id: ?[]const u8,
) !void {
    if (group.len == 0) return;

    var text_buf: std.ArrayList(u8) = .empty;
    errdefer text_buf.deinit(allocator);

    const words_copy = try allocator.alloc(Word, group.len);
    var filled: usize = 0;
    errdefer {
        for (words_copy[0..filled]) |*w| w.deinit(allocator);
        allocator.free(words_copy);
    }

    for (group, 0..) |w, i| {
        const trimmed = std.mem.trim(u8, w.word, " \t\r\n");
        if (i > 0 and text_buf.items.len > 0 and trimmed.len > 0) {
            try text_buf.append(allocator, ' ');
        }
        try text_buf.appendSlice(allocator, trimmed);
        words_copy[i] = try w.clone(allocator);
        filled = i + 1;
    }

    const spk_copy: ?[]u8 = if (speaker_id) |spk| try allocator.dupe(u8, spk) else null;
    errdefer if (spk_copy) |s| allocator.free(s);

    const text_owned = try text_buf.toOwnedSlice(allocator);
    errdefer allocator.free(text_owned);

    try out.append(allocator, .{
        .id = out.items.len,
        .start = group[0].start,
        .end = group[group.len - 1].end,
        .text = text_owned,
        .words = words_copy,
        .speaker_id = spk_copy,
    });
}

pub fn rechunkSegmentsByWords(
    allocator: std.mem.Allocator,
    segments: []const Segment,
    granularity: SegmentGranularity,
    max_segment_chars: ?usize,
) ![]Segment {
    var out: std.ArrayList(Segment) = .empty;
    errdefer {
        for (out.items) |*s| s.deinit(allocator);
        out.deinit(allocator);
    }

    if (granularity == .auto and max_segment_chars == null) {
        for (segments) |seg| {
            try out.append(allocator, try seg.clone(allocator, out.items.len));
        }
        return try out.toOwnedSlice(allocator);
    }

    const cap: usize = if (max_segment_chars) |m|
        std.math.clamp(m, 1, 500)
    else switch (granularity) {
        .sentence, .auto => 140,
        .short => 80,
        .word => 1,
    };

    for (segments) |seg| {
        const ws = seg.words orelse {
            try out.append(allocator, try seg.clone(allocator, out.items.len));
            continue;
        };
        if (ws.len == 0) {
            try out.append(allocator, try seg.clone(allocator, out.items.len));
            continue;
        }

        if (granularity == .word) {
            for (ws) |w| {
                const trimmed = std.mem.trim(u8, w.word, " \t\r\n");
                if (trimmed.len == 0) continue;
                try emitWordGroup(allocator, &out, (&w)[0..1], seg.speaker_id);
            }
            continue;
        }

        var group_start: usize = 0;
        var cur_chars: usize = 0;

        for (ws, 0..) |w, i| {
            const trimmed = std.mem.trim(u8, w.word, " \t\r\n");
            const w_len = trimmed.len;
            const add_len = if (cur_chars == 0) w_len else cur_chars + 1 + w_len;

            if (i > group_start) {
                const pause = w.start - ws[i - 1].end;
                if (pause >= 0.45 or add_len > cap) {
                    try emitWordGroup(allocator, &out, ws[group_start..i], seg.speaker_id);
                    group_start = i;
                    cur_chars = 0;
                }
            }

            cur_chars = if (cur_chars == 0) w_len else cur_chars + 1 + w_len;

            if (endsWithSentencePunct(trimmed)) {
                try emitWordGroup(allocator, &out, ws[group_start .. i + 1], seg.speaker_id);
                group_start = i + 1;
                cur_chars = 0;
            }
        }

        if (group_start < ws.len) {
            try emitWordGroup(allocator, &out, ws[group_start..ws.len], seg.speaker_id);
        }
    }

    return try out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "isDeadSilence detects silence and signal" {
    const silent = [_]f32{ 0.0, 1e-7, -5e-7, 0.0 };
    try std.testing.expect(isDeadSilence(&silent));

    const empty = [_]f32{};
    try std.testing.expect(isDeadSilence(&empty));

    const signal = [_]f32{ 0.0, 0.0, 1e-5, 0.0 };
    try std.testing.expect(!isDeadSilence(&signal));
}

test "splitAudioByEnergy cuts inside pause" {
    const allocator = std.testing.allocator;
    const sr: u32 = 16000;
    const total_sec: usize = 20;
    const pcm = try allocator.alloc(f32, sr * total_sec);
    defer allocator.free(pcm);

    // Fill with 440 Hz tone, with a 1.0s silence pause at [9.5s, 10.5s]
    for (0..pcm.len) |i| {
        const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(sr));
        if (t >= 9.5 and t <= 10.5) {
            pcm[i] = 0.0;
        } else {
            pcm[i] = @floatCast(0.5 * @sin(2.0 * std.math.pi * 440.0 * t));
        }
    }

    const chunks = try splitAudioByEnergy(allocator, pcm, sr, 10.0, 2.0, 0.35);
    defer allocator.free(chunks);

    try std.testing.expectEqual(@as(usize, 2), chunks.len);
    try std.testing.expectEqual(@as(usize, 0), chunks[0].start_sample);
    try std.testing.expectEqual(chunks[0].end_sample, chunks[1].start_sample);
    try std.testing.expectEqual(pcm.len, chunks[1].end_sample);
    // Cut should land inside the [9.5, 10.5] pause
    try std.testing.expect(chunks[0].end_s >= 9.5 and chunks[0].end_s <= 10.5);
}

test "splitAudioByVadSegments groups and splits oversized" {
    const allocator = std.testing.allocator;
    const sr: u32 = 16000;
    const vads = [_]VadSegment{
        .{ .start_sample = 0, .end_sample = 5 * sr },
        .{ .start_sample = 6 * sr, .end_sample = 9 * sr },
        .{ .start_sample = 12 * sr, .end_sample = 35 * sr }, // 23s > 10s
    };

    const chunks = try splitAudioByVadSegments(allocator, &vads, 40 * sr, sr, 10.0);
    defer allocator.free(chunks);

    // [0..9s], [12..22s], [22..32s], [32..35s]
    try std.testing.expectEqual(@as(usize, 4), chunks.len);
    try std.testing.expectEqual(@as(usize, 0), chunks[0].start_sample);
    try std.testing.expectEqual(@as(usize, 9 * sr), chunks[0].end_sample);
    try std.testing.expectEqual(@as(usize, 12 * sr), chunks[1].start_sample);
    try std.testing.expectEqual(@as(usize, 22 * sr), chunks[1].end_sample);
    try std.testing.expectEqual(@as(usize, 35 * sr), chunks[3].end_sample);
}

test "shiftAndClipSegments shifts and clips segment and words" {
    const allocator = std.testing.allocator;
    var words = try allocator.alloc(Word, 2);
    words[0] = .{ .word = try allocator.dupe(u8, "hello"), .start = -0.5, .end = 1.0 };
    words[1] = .{ .word = try allocator.dupe(u8, "world"), .start = 1.1, .end = 12.0 };

    var segs = try allocator.alloc(Segment, 1);
    segs[0] = .{
        .id = 0,
        .start = -0.5,
        .end = 12.0,
        .text = try allocator.dupe(u8, "hello world"),
        .words = words,
    };
    defer deinitSegments(allocator, segs);

    shiftAndClipSegments(segs, 10.0, 20.0);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), segs[0].start, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), segs[0].end, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), segs[0].words.?[0].start, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 11.0), segs[0].words.?[0].end, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), segs[0].words.?[1].end, 1e-9);
}

test "rechunkSegmentsByWords splits by punctuation, pause, and word granularity" {
    const allocator = std.testing.allocator;
    var words = try allocator.alloc(Word, 4);
    words[0] = .{ .word = try allocator.dupe(u8, "Hello."), .start = 0.0, .end = 0.4 };
    words[1] = .{ .word = try allocator.dupe(u8, "How"), .start = 0.5, .end = 0.7 };
    words[2] = .{ .word = try allocator.dupe(u8, "are"), .start = 1.3, .end = 1.5 }; // pause 0.6s >= 0.45s
    words[3] = .{ .word = try allocator.dupe(u8, "you?"), .start = 1.6, .end = 1.9 };

    var segs = try allocator.alloc(Segment, 1);
    segs[0] = .{
        .id = 0,
        .start = 0.0,
        .end = 1.9,
        .text = try allocator.dupe(u8, "Hello. How are you?"),
        .words = words,
    };
    defer deinitSegments(allocator, segs);

    const sent = try rechunkSegmentsByWords(allocator, segs, .sentence, null);
    defer deinitSegments(allocator, sent);
    try std.testing.expectEqual(@as(usize, 3), sent.len);
    try std.testing.expectEqualStrings("Hello.", sent[0].text);
    try std.testing.expectEqualStrings("How", sent[1].text);
    try std.testing.expectEqualStrings("are you?", sent[2].text);

    const by_word = try rechunkSegmentsByWords(allocator, segs, .word, null);
    defer deinitSegments(allocator, by_word);
    try std.testing.expectEqual(@as(usize, 4), by_word.len);
    try std.testing.expectEqualStrings("Hello.", by_word[0].text);
    try std.testing.expectEqualStrings("you?", by_word[3].text);
}
