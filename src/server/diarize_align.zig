const std = @import("std");
const chunking = @import("chunking.zig");

pub const DiarSegment = struct {
    start: f64,
    end: f64,
    speaker_id: []const u8,
};

pub const SpeakerInfo = struct {
    id: []u8,
    name: []u8,

    pub fn deinit(self: *SpeakerInfo, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        self.id = &.{};
        self.name = &.{};
    }
};

pub const AlignResult = struct {
    segments: []chunking.Segment,
    speakers: []SpeakerInfo,
    warnings: [][]u8,

    pub fn deinit(self: *AlignResult, allocator: std.mem.Allocator) void {
        chunking.deinitSegments(allocator, self.segments);
        for (self.speakers) |*sp| sp.deinit(allocator);
        allocator.free(self.speakers);
        for (self.warnings) |w| allocator.free(w);
        allocator.free(self.warnings);
        self.segments = &.{};
        self.speakers = &.{};
        self.warnings = &.{};
    }
};

fn findDominantSpeaker(start: f64, end: f64, diar_segments: []const DiarSegment) ?[]const u8 {
    if (diar_segments.len == 0) return null;

    var best_spk: ?[]const u8 = null;
    var best_overlap: f64 = 0.0;

    // Accumulate overlap per unique speaker id (small number of speakers, O(N*S) with 0 allocs)
    for (diar_segments, 0..) |ds, idx| {
        // Skip if we already evaluated this speaker_id earlier
        var seen = false;
        for (diar_segments[0..idx]) |prev| {
            if (std.mem.eql(u8, prev.speaker_id, ds.speaker_id)) {
                seen = true;
                break;
            }
        }
        if (seen) continue;

        var total_ov: f64 = 0.0;
        for (diar_segments) |cand| {
            if (!std.mem.eql(u8, cand.speaker_id, ds.speaker_id)) continue;
            const ov_s = @max(start, cand.start);
            const ov_e = @min(end, cand.end);
            if (ov_e > ov_s) total_ov += (ov_e - ov_s);
        }
        if (total_ov > best_overlap) {
            best_overlap = total_ov;
            best_spk = ds.speaker_id;
        }
    }

    if (best_spk != null) return best_spk;

    // Fallback: nearest diarization segment by midpoint distance
    const mid = 0.5 * (start + end);
    var nearest_spk: ?[]const u8 = null;
    var nearest_dist: f64 = std.math.inf(f64);
    for (diar_segments) |ds| {
        const d = if (mid < ds.start) ds.start - mid else if (mid > ds.end) mid - ds.end else 0.0;
        if (d < nearest_dist) {
            nearest_dist = d;
            nearest_spk = ds.speaker_id;
        }
    }
    return nearest_spk;
}

fn smoothWordSpeakers(words: []const chunking.Word, spks: []?[]const u8) void {
    if (words.len < 3 or words.len != spks.len) return;

    var i: usize = 0;
    while (i < words.len) {
        const cur = spks[i];
        var j = i + 1;
        while (j < words.len) : (j += 1) {
            const same = if (cur) |c|
                (if (spks[j]) |s| std.mem.eql(u8, c, s) else false)
            else
                (spks[j] == null);
            if (!same) break;
        }
        // Run is [i .. j)
        const dur = words[j - 1].end - words[i].start;
        if (dur <= 0.30 and i > 0 and j < words.len) {
            const left = spks[i - 1];
            const right = spks[j];
            if (left != null and right != null and std.mem.eql(u8, left.?, right.?)) {
                for (i..j) |k| spks[k] = left;
            }
        }
        i = j;
    }
}

fn formatSpeakerName(allocator: std.mem.Allocator, speaker_id: []const u8) ![]u8 {
    const buf = try allocator.alloc(u8, speaker_id.len);
    var cap_next = true;
    for (speaker_id, 0..) |c, i| {
        if (c == '_' or c == '-') {
            buf[i] = ' ';
            cap_next = true;
        } else if (cap_next and c >= 'a' and c <= 'z') {
            buf[i] = c - ('a' - 'A');
            cap_next = false;
        } else if (!cap_next and c >= 'A' and c <= 'Z') {
            buf[i] = c + ('a' - 'A');
        } else {
            buf[i] = c;
            cap_next = false;
        }
    }
    return buf;
}

fn appendUniqueSpeaker(
    allocator: std.mem.Allocator,
    speakers: *std.ArrayList(SpeakerInfo),
    speaker_id: []const u8,
) !void {
    for (speakers.items) |sp| {
        if (std.mem.eql(u8, sp.id, speaker_id)) return;
    }
    const id_copy = try allocator.dupe(u8, speaker_id);
    errdefer allocator.free(id_copy);
    const name_copy = try formatSpeakerName(allocator, speaker_id);
    errdefer allocator.free(name_copy);
    try speakers.append(allocator, .{ .id = id_copy, .name = name_copy });
}

fn emitWordsRun(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(chunking.Segment),
    words: []const chunking.Word,
    speaker_id: ?[]const u8,
) !void {
    if (words.len == 0) return;

    var text_buf: std.ArrayList(u8) = .empty;
    errdefer text_buf.deinit(allocator);

    const ws_copy = try allocator.alloc(chunking.Word, words.len);
    var filled: usize = 0;
    errdefer {
        for (ws_copy[0..filled]) |*w| w.deinit(allocator);
        allocator.free(ws_copy);
    }

    for (words, 0..) |w, i| {
        const trimmed = std.mem.trim(u8, w.word, " \t\r\n");
        if (i > 0 and text_buf.items.len > 0 and trimmed.len > 0) {
            try text_buf.append(allocator, ' ');
        }
        try text_buf.appendSlice(allocator, trimmed);
        ws_copy[i] = try w.clone(allocator);
        filled = i + 1;
    }

    const spk_copy: ?[]u8 = if (speaker_id) |s| try allocator.dupe(u8, s) else null;
    errdefer if (spk_copy) |s| allocator.free(s);

    const text_owned = try text_buf.toOwnedSlice(allocator);
    errdefer allocator.free(text_owned);

    try out.append(allocator, .{
        .id = out.items.len,
        .start = words[0].start,
        .end = words[words.len - 1].end,
        .text = text_owned,
        .words = ws_copy,
        .speaker_id = spk_copy,
    });
}

fn splitTextProportionally(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(chunking.Segment),
    seg: chunking.Segment,
    diar_segments: []const DiarSegment,
) !bool {
    // Collect overlapping diarization turns within [seg.start, seg.end]
    const Turn = struct { start: f64, end: f64, speaker_id: []const u8 };
    var turns: std.ArrayList(Turn) = .empty;
    defer turns.deinit(allocator);

    for (diar_segments) |ds| {
        const s = @max(seg.start, ds.start);
        const e = @min(seg.end, ds.end);
        if (e <= s) continue;
        if (turns.items.len > 0 and std.mem.eql(u8, turns.items[turns.items.len - 1].speaker_id, ds.speaker_id)) {
            turns.items[turns.items.len - 1].end = @max(turns.items[turns.items.len - 1].end, e);
        } else {
            try turns.append(allocator, .{ .start = s, .end = e, .speaker_id = ds.speaker_id });
        }
    }

    if (turns.items.len <= 1) return false;

    var tokens: std.ArrayList([]const u8) = .empty;
    defer tokens.deinit(allocator);
    var it = std.mem.tokenizeAny(u8, seg.text, " \t\r\n");
    while (it.next()) |tok| try tokens.append(allocator, tok);

    if (tokens.items.len < turns.items.len) return false;

    var total_dur: f64 = 0.0;
    for (turns.items) |t| total_dur += (t.end - t.start);
    if (total_dur <= 0.0) return false;

    var tok_idx: usize = 0;
    for (turns.items, 0..) |t, ti| {
        const remaining_turns = turns.items.len - ti;
        const remaining_tokens = tokens.items.len - tok_idx;
        const count: usize = if (ti + 1 == turns.items.len)
            remaining_tokens
        else blk: {
            const frac = (t.end - t.start) / total_dur;
            const raw = @as(usize, @intFromFloat(@round(frac * @as(f64, @floatFromInt(tokens.items.len)))));
            const max_take = remaining_tokens - (remaining_turns - 1);
            break :blk std.math.clamp(raw, 1, max_take);
        };

        var text_buf: std.ArrayList(u8) = .empty;
        errdefer text_buf.deinit(allocator);
        for (tokens.items[tok_idx .. tok_idx + count], 0..) |tok, k| {
            if (k > 0) try text_buf.append(allocator, ' ');
            try text_buf.appendSlice(allocator, tok);
        }
        tok_idx += count;

        const text_owned = try text_buf.toOwnedSlice(allocator);
        errdefer allocator.free(text_owned);
        const spk_copy = try allocator.dupe(u8, t.speaker_id);
        errdefer allocator.free(spk_copy);

        try out.append(allocator, .{
            .id = out.items.len,
            .start = t.start,
            .end = t.end,
            .text = text_owned,
            .words = null,
            .speaker_id = spk_copy,
        });
    }
    return true;
}

pub fn alignAndAnnotateSegments(
    allocator: std.mem.Allocator,
    asr_segments: []const chunking.Segment,
    diar_segments: []const DiarSegment,
    split_on_speaker_change: bool,
    min_speakers: ?usize,
    max_speakers: ?usize,
) !AlignResult {
    var out_segs: std.ArrayList(chunking.Segment) = .empty;
    errdefer {
        for (out_segs.items) |*s| s.deinit(allocator);
        out_segs.deinit(allocator);
    }

    var speakers: std.ArrayList(SpeakerInfo) = .empty;
    errdefer {
        for (speakers.items) |*sp| sp.deinit(allocator);
        speakers.deinit(allocator);
    }

    var warnings: std.ArrayList([]u8) = .empty;
    errdefer {
        for (warnings.items) |w| allocator.free(w);
        warnings.deinit(allocator);
    }

    for (asr_segments) |seg| {
        if (seg.words) |ws| {
            if (ws.len > 0) {
                const word_spks = try allocator.alloc(?[]const u8, ws.len);
                defer allocator.free(word_spks);

                for (ws, 0..) |w, i| {
                    word_spks[i] = findDominantSpeaker(w.start, w.end, diar_segments);
                }
                smoothWordSpeakers(ws, word_spks);

                if (split_on_speaker_change) {
                    var run_start: usize = 0;
                    while (run_start < ws.len) {
                        const cur = word_spks[run_start];
                        var run_end = run_start + 1;
                        while (run_end < ws.len) : (run_end += 1) {
                            const same = if (cur) |c|
                                (if (word_spks[run_end]) |s| std.mem.eql(u8, c, s) else false)
                            else
                                (word_spks[run_end] == null);
                            if (!same) break;
                        }
                        try emitWordsRun(allocator, &out_segs, ws[run_start..run_end], cur);
                        if (cur) |c| try appendUniqueSpeaker(allocator, &speakers, c);
                        run_start = run_end;
                    }
                    continue;
                } else {
                    var cloned = try seg.clone(allocator, out_segs.items.len);
                    errdefer cloned.deinit(allocator);
                    if (cloned.speaker_id) |old| {
                        allocator.free(old);
                        cloned.speaker_id = null;
                    }
                    const dom = findDominantSpeaker(seg.start, seg.end, diar_segments);
                    if (dom) |d| {
                        cloned.speaker_id = try allocator.dupe(u8, d);
                        try appendUniqueSpeaker(allocator, &speakers, d);
                    }
                    try out_segs.append(allocator, cloned);
                    continue;
                }
            }
        }

        // Segment without words
        if (split_on_speaker_change and diar_segments.len > 0) {
            const before_len = out_segs.items.len;
            const did_split = try splitTextProportionally(allocator, &out_segs, seg, diar_segments);
            if (did_split) {
                for (out_segs.items[before_len..]) |s| {
                    if (s.speaker_id) |spk| try appendUniqueSpeaker(allocator, &speakers, spk);
                }
                continue;
            }
        }

        var cloned = try seg.clone(allocator, out_segs.items.len);
        errdefer cloned.deinit(allocator);
        if (cloned.speaker_id) |old| {
            allocator.free(old);
            cloned.speaker_id = null;
        }
        const dom = findDominantSpeaker(seg.start, seg.end, diar_segments);
        if (dom) |d| {
            cloned.speaker_id = try allocator.dupe(u8, d);
            try appendUniqueSpeaker(allocator, &speakers, d);
        }
        try out_segs.append(allocator, cloned);
    }

    if (min_speakers) |min_s| {
        if (speakers.items.len < min_s) {
            const msg = try std.fmt.allocPrint(
                allocator,
                "detected {d} speaker(s), fewer than min_speakers={d}",
                .{ speakers.items.len, min_s },
            );
            try warnings.append(allocator, msg);
        }
    }
    if (max_speakers) |max_s| {
        if (speakers.items.len > max_s) {
            const msg = try std.fmt.allocPrint(
                allocator,
                "detected {d} speaker(s), more than max_speakers={d}",
                .{ speakers.items.len, max_s },
            );
            try warnings.append(allocator, msg);
        }
    }

    return .{
        .segments = try out_segs.toOwnedSlice(allocator),
        .speakers = try speakers.toOwnedSlice(allocator),
        .warnings = try warnings.toOwnedSlice(allocator),
    };
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "alignAndAnnotateSegments smooths <=0.30s blip and splits on speaker change" {
    const allocator = std.testing.allocator;

    var words = try allocator.alloc(chunking.Word, 4);
    words[0] = .{ .word = try allocator.dupe(u8, "Hello"), .start = 0.0, .end = 0.5 };
    words[1] = .{ .word = try allocator.dupe(u8, "um"), .start = 0.5, .end = 0.7 }; // 0.20s blip -> smoothed to speaker_1
    words[2] = .{ .word = try allocator.dupe(u8, "world"), .start = 0.7, .end = 1.2 };
    words[3] = .{ .word = try allocator.dupe(u8, "hi"), .start = 1.5, .end = 2.0 }; // speaker_2

    var asr = try allocator.alloc(chunking.Segment, 1);
    asr[0] = .{
        .id = 0,
        .start = 0.0,
        .end = 2.0,
        .text = try allocator.dupe(u8, "Hello um world hi"),
        .words = words,
    };
    defer chunking.deinitSegments(allocator, asr);

    const diar = [_]DiarSegment{
        .{ .start = 0.0, .end = 0.5, .speaker_id = "speaker_1" },
        .{ .start = 0.5, .end = 0.7, .speaker_id = "speaker_2" },
        .{ .start = 0.7, .end = 1.3, .speaker_id = "speaker_1" },
        .{ .start = 1.4, .end = 2.1, .speaker_id = "speaker_2" },
    };

    var res = try alignAndAnnotateSegments(allocator, asr, &diar, true, 1, 3);
    defer res.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), res.segments.len);
    try std.testing.expectEqualStrings("Hello um world", res.segments[0].text);
    try std.testing.expectEqualStrings("speaker_1", res.segments[0].speaker_id.?);
    try std.testing.expectEqualStrings("hi", res.segments[1].text);
    try std.testing.expectEqualStrings("speaker_2", res.segments[1].speaker_id.?);

    try std.testing.expectEqual(@as(usize, 2), res.speakers.len);
    try std.testing.expectEqualStrings("Speaker 1", res.speakers[0].name);
    try std.testing.expectEqualStrings("Speaker 2", res.speakers[1].name);
    try std.testing.expectEqual(@as(usize, 0), res.warnings.len);
}

test "alignAndAnnotateSegments proportional split without words and warnings" {
    const allocator = std.testing.allocator;

    var asr = try allocator.alloc(chunking.Segment, 1);
    asr[0] = .{
        .id = 0,
        .start = 0.0,
        .end = 4.0,
        .text = try allocator.dupe(u8, "one two three four"),
        .words = null,
    };
    defer chunking.deinitSegments(allocator, asr);

    const diar = [_]DiarSegment{
        .{ .start = 0.0, .end = 2.0, .speaker_id = "speaker_1" },
        .{ .start = 2.0, .end = 4.0, .speaker_id = "speaker_2" },
    };

    var res = try alignAndAnnotateSegments(allocator, asr, &diar, true, 3, 1);
    defer res.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), res.segments.len);
    try std.testing.expectEqualStrings("one two", res.segments[0].text);
    try std.testing.expectEqualStrings("three four", res.segments[1].text);
    // 2 speakers < min_speakers(3) AND 2 speakers > max_speakers(1)
    try std.testing.expectEqual(@as(usize, 2), res.warnings.len);
}
