const std = @import("std");

const ByteUnicodeEntry = struct {
    bytes: [2]u8,
    len: u8,

    pub fn slice(self: *const ByteUnicodeEntry) []const u8 {
        return self.bytes[0..self.len];
    }
};

/// Comptime GPT-2 / Qwen2 `bytes_to_unicode` lookup table (256 entries).
const byte_to_unicode: [256]ByteUnicodeEntry = blk: {
    @setEvalBranchQuota(10000);
    var table: [256]ByteUnicodeEntry = undefined;
    var next_cp: u21 = 256;

    for (0..256) |b| {
        const is_direct = (b >= 0x21 and b <= 0x7E) or
            (b >= 0xA1 and b <= 0xAC) or
            (b >= 0xAE and b <= 0xFF);
        const cp: u21 = if (is_direct) @intCast(b) else blk_cp: {
            const c = next_cp;
            next_cp += 1;
            break :blk_cp c;
        };
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
        table[b] = .{
            .bytes = .{ buf[0], if (n > 1) buf[1] else 0 },
            .len = @intCast(n),
        };
    }
    break :blk table;
};

const MergePair = struct {
    left: []const u8,
    right: []const u8,
};

const MergePairContext = struct {
    pub fn hash(_: MergePairContext, key: MergePair) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(key.left);
        h.update(&[_]u8{0});
        h.update(key.right);
        return h.final();
    }

    pub fn eql(_: MergePairContext, a: MergePair, b: MergePair) bool {
        return std.mem.eql(u8, a.left, b.left) and std.mem.eql(u8, a.right, b.right);
    }
};

const AddedToken = struct {
    content: []const u8,
    id: u32,
};

pub const HfTokenizer = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    vocab: std.StringHashMapUnmanaged(u32) = .{},
    merges: std.HashMapUnmanaged(MergePair, u32, MergePairContext, std.hash_map.default_max_load_percentage) = .{},
    special_tokens: std.StringHashMapUnmanaged(u32) = .{},
    added_tokens_sorted: []AddedToken = &.{},
    special_first_byte: [256]bool = @splat(false),

    pub fn initFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !HfTokenizer {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const stat = try file.stat(io);
        const file_size: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTokenizerFile;
        if (file_size == 0) return error.InvalidTokenizerFile;

        const mapped = try std.posix.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        defer std.posix.munmap(mapped);

        return initFromSlice(allocator, mapped);
    }

    pub fn initFromSlice(allocator: std.mem.Allocator, json_bytes: []const u8) !HfTokenizer {
        var self = HfTokenizer{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
        errdefer self.deinit();

        const arena_alloc = self.arena.allocator();
        var added_list: std.ArrayList(AddedToken) = .empty;
        defer added_list.deinit(allocator);

        var scanner = std.json.Scanner.initCompleteInput(allocator, json_bytes);
        defer scanner.deinit();

        const root_tok = try scanner.next();
        if (root_tok != .object_begin) return error.InvalidTokenizerJson;

        while (true) {
            const key_tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
            switch (key_tok) {
                .object_end => break,
                .string, .allocated_string => |key| {
                    defer if (key_tok == .allocated_string) allocator.free(key);

                    if (std.mem.eql(u8, key, "added_tokens")) {
                        try self.parseAddedTokens(&scanner, allocator, arena_alloc, &added_list);
                    } else if (std.mem.eql(u8, key, "model")) {
                        try self.parseModel(&scanner, allocator, arena_alloc);
                    } else {
                        try scanner.skipValue();
                    }
                },
                else => return error.InvalidTokenizerJson,
            }
        }

        // Sort added_tokens by descending length for exact longest-match.
        std.mem.sort(AddedToken, added_list.items, {}, struct {
            fn lessThan(_: void, a: AddedToken, b: AddedToken) bool {
                return a.content.len > b.content.len;
            }
        }.lessThan);

        const sorted_slice = try arena_alloc.dupe(AddedToken, added_list.items);
        self.added_tokens_sorted = sorted_slice;
        for (sorted_slice) |tok| {
            if (tok.content.len > 0) {
                self.special_first_byte[tok.content[0]] = true;
            }
        }

        return self;
    }

    pub fn deinit(self: *HfTokenizer) void {
        self.vocab.deinit(self.allocator);
        self.merges.deinit(self.allocator);
        self.special_tokens.deinit(self.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn getSpecialTokenId(self: *const HfTokenizer, token: []const u8) ?u32 {
        return self.special_tokens.get(token);
    }

    pub fn encode(self: *const HfTokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);

        if (text.len == 0) return out.toOwnedSlice(allocator);

        var bpe_buf: std.ArrayList(u8) = .empty;
        defer bpe_buf.deinit(allocator);

        var symbols: std.ArrayList([]const u8) = .empty;
        defer symbols.deinit(allocator);

        var pos: usize = 0;
        var plain_start: usize = 0;

        while (pos < text.len) {
            if (self.special_first_byte[text[pos]]) {
                if (self.matchAddedToken(text[pos..])) |matched| {
                    if (pos > plain_start) {
                        try self.encodePlainSegment(allocator, text[plain_start..pos], &bpe_buf, &symbols, &out);
                    }
                    try out.append(allocator, matched.id);
                    pos += matched.content.len;
                    plain_start = pos;
                    continue;
                }
            }
            pos += 1;
        }

        if (plain_start < text.len) {
            try self.encodePlainSegment(allocator, text[plain_start..], &bpe_buf, &symbols, &out);
        }

        return out.toOwnedSlice(allocator);
    }

    fn matchAddedToken(self: *const HfTokenizer, tail: []const u8) ?AddedToken {
        for (self.added_tokens_sorted) |tok| {
            if (tok.content.len > 0 and tok.content.len <= tail.len and
                std.mem.startsWith(u8, tail, tok.content))
            {
                return tok;
            }
        }
        return null;
    }

    fn encodePlainSegment(
        self: *const HfTokenizer,
        allocator: std.mem.Allocator,
        segment: []const u8,
        bpe_buf: *std.ArrayList(u8),
        symbols: *std.ArrayList([]const u8),
        out: *std.ArrayList(u32),
    ) !void {
        var idx: usize = 0;
        while (idx < segment.len) {
            const end = nextPreTokenEnd(segment, idx);
            try self.encodeBpeChunk(allocator, segment[idx..end], bpe_buf, symbols, out);
            idx = end;
        }
    }

    fn encodeBpeChunk(
        self: *const HfTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        bpe_buf: *std.ArrayList(u8),
        symbols: *std.ArrayList([]const u8),
        out: *std.ArrayList(u32),
    ) !void {
        if (chunk.len == 0) return;

        bpe_buf.clearRetainingCapacity();
        symbols.clearRetainingCapacity();

        // Map raw bytes -> byte-level UTF-8 string.
        try bpe_buf.ensureTotalCapacity(allocator, chunk.len * 2);
        for (chunk) |b| {
            const entry = byte_to_unicode[b];
            bpe_buf.appendSliceAssumeCapacity(entry.slice());
        }

        const full_bpe = bpe_buf.items;

        // Fast path: whole chunk is already in vocab.
        if (self.vocab.get(full_bpe)) |id| {
            try out.append(allocator, id);
            return;
        }

        // Split into initial single-byte-symbol slices into `full_bpe`.
        try symbols.ensureTotalCapacity(allocator, chunk.len);
        var offset: usize = 0;
        for (chunk) |b| {
            const len = byte_to_unicode[b].len;
            symbols.appendAssumeCapacity(full_bpe[offset .. offset + len]);
            offset += len;
        }

        // Iterative BPE merges by lowest rank.
        while (symbols.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_left: []const u8 = "";
            var best_right: []const u8 = "";

            for (0..symbols.items.len - 1) |i| {
                const pair = MergePair{
                    .left = symbols.items[i],
                    .right = symbols.items[i + 1],
                };
                if (self.merges.get(pair)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_left = pair.left;
                        best_right = pair.right;
                    }
                }
            }

            if (best_rank == std.math.maxInt(u32)) break;

            // Merge all non-overlapping occurrences of (best_left, best_right) in-place.
            // Because symbols are contiguous slices of `full_bpe`, merging is zero-copy!
            var write_idx: usize = 0;
            var read_idx: usize = 0;
            while (read_idx < symbols.items.len) {
                if (read_idx + 1 < symbols.items.len and
                    std.mem.eql(u8, symbols.items[read_idx], best_left) and
                    std.mem.eql(u8, symbols.items[read_idx + 1], best_right))
                {
                    const merged_ptr = symbols.items[read_idx].ptr;
                    const merged_len = symbols.items[read_idx].len + symbols.items[read_idx + 1].len;
                    symbols.items[write_idx] = merged_ptr[0..merged_len];
                    write_idx += 1;
                    read_idx += 2;
                } else {
                    symbols.items[write_idx] = symbols.items[read_idx];
                    write_idx += 1;
                    read_idx += 1;
                }
            }
            symbols.items.len = write_idx;
        }

        for (symbols.items) |sym| {
            if (self.vocab.get(sym)) |id| {
                try out.append(allocator, id);
            }
        }
    }

    fn parseAddedTokens(
        self: *HfTokenizer,
        scanner: *std.json.Scanner,
        allocator: std.mem.Allocator,
        arena_alloc: std.mem.Allocator,
        added_list: *std.ArrayList(AddedToken),
    ) !void {
        const arr_tok = try scanner.next();
        if (arr_tok == .null) return;
        if (arr_tok != .array_begin) return error.InvalidTokenizerJson;

        while (true) {
            const elem_tok = try scanner.next();
            if (elem_tok == .array_end) break;
            if (elem_tok != .object_begin) return error.InvalidTokenizerJson;

            var id: ?u32 = null;
            var content: ?[]const u8 = null;

            while (true) {
                const k_tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
                switch (k_tok) {
                    .object_end => break,
                    .string, .allocated_string => |k| {
                        defer if (k_tok == .allocated_string) allocator.free(k);
                        if (std.mem.eql(u8, k, "id")) {
                            id = try parseU32(scanner, allocator);
                        } else if (std.mem.eql(u8, k, "content")) {
                            content = try parseStringIntoArena(scanner, allocator, arena_alloc);
                        } else {
                            try scanner.skipValue();
                        }
                    },
                    else => return error.InvalidTokenizerJson,
                }
            }

            if (id != null and content != null) {
                const tok = AddedToken{ .content = content.?, .id = id.? };
                try added_list.append(allocator, tok);
                try self.special_tokens.put(allocator, tok.content, tok.id);
            }
        }
    }

    fn parseModel(
        self: *HfTokenizer,
        scanner: *std.json.Scanner,
        allocator: std.mem.Allocator,
        arena_alloc: std.mem.Allocator,
    ) !void {
        const obj_tok = try scanner.next();
        if (obj_tok != .object_begin) return error.InvalidTokenizerJson;

        while (true) {
            const k_tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
            switch (k_tok) {
                .object_end => break,
                .string, .allocated_string => |k| {
                    defer if (k_tok == .allocated_string) allocator.free(k);
                    if (std.mem.eql(u8, k, "vocab")) {
                        try self.parseVocab(scanner, allocator, arena_alloc);
                    } else if (std.mem.eql(u8, k, "merges")) {
                        try self.parseMerges(scanner, allocator, arena_alloc);
                    } else {
                        try scanner.skipValue();
                    }
                },
                else => return error.InvalidTokenizerJson,
            }
        }
    }

    fn parseVocab(
        self: *HfTokenizer,
        scanner: *std.json.Scanner,
        allocator: std.mem.Allocator,
        arena_alloc: std.mem.Allocator,
    ) !void {
        const obj_tok = try scanner.next();
        if (obj_tok != .object_begin) return error.InvalidTokenizerJson;

        while (true) {
            const k_tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
            switch (k_tok) {
                .object_end => break,
                .string, .allocated_string => |k| {
                    defer if (k_tok == .allocated_string) allocator.free(k);
                    const id = try parseU32(scanner, allocator);
                    const key_copy = try arena_alloc.dupe(u8, k);
                    try self.vocab.put(allocator, key_copy, id);
                },
                else => return error.InvalidTokenizerJson,
            }
        }
    }

    fn parseMerges(
        self: *HfTokenizer,
        scanner: *std.json.Scanner,
        allocator: std.mem.Allocator,
        arena_alloc: std.mem.Allocator,
    ) !void {
        const arr_tok = try scanner.next();
        if (arr_tok == .null) return;
        if (arr_tok != .array_begin) return error.InvalidTokenizerJson;

        var rank: u32 = 0;
        while (true) {
            const tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
            switch (tok) {
                .array_end => break,
                .string, .allocated_string => |s| {
                    defer if (tok == .allocated_string) allocator.free(s);
                    if (std.mem.indexOfScalar(u8, s, ' ')) |sp| {
                        const left = try arena_alloc.dupe(u8, s[0..sp]);
                        const right = try arena_alloc.dupe(u8, s[sp + 1 ..]);
                        try self.merges.put(allocator, .{ .left = left, .right = right }, rank);
                    }
                    rank += 1;
                },
                .array_begin => {
                    const left = try parseStringIntoArena(scanner, allocator, arena_alloc);
                    const right = try parseStringIntoArena(scanner, allocator, arena_alloc);
                    const end_tok = try scanner.next();
                    if (end_tok != .array_end) return error.InvalidTokenizerJson;
                    try self.merges.put(allocator, .{ .left = left, .right = right }, rank);
                    rank += 1;
                },
                else => return error.InvalidTokenizerJson,
            }
        }
    }
};

fn parseU32(scanner: *std.json.Scanner, allocator: std.mem.Allocator) !u32 {
    const tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
    switch (tok) {
        .number, .allocated_number => |num_str| {
            defer if (tok == .allocated_number) allocator.free(num_str);
            return std.fmt.parseInt(u32, num_str, 10);
        },
        else => return error.InvalidTokenizerJson,
    }
}

fn parseStringIntoArena(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    arena_alloc: std.mem.Allocator,
) ![]const u8 {
    const tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
    switch (tok) {
        .string, .allocated_string => |s| {
            defer if (tok == .allocated_string) allocator.free(s);
            return arena_alloc.dupe(u8, s);
        },
        else => return error.InvalidTokenizerJson,
    }
}

// ============================================================================
// Pure UTF-8 Qwen2 / GPT-2 Pre-Tokenizer (no regex engine)
// ============================================================================

const CodepointStep = struct {
    cp: u21,
    len: usize,
};

fn decodeUtf8At(text: []const u8, idx: usize) CodepointStep {
    const seq_len = std.unicode.utf8ByteSequenceLength(text[idx]) catch return .{ .cp = text[idx], .len = 1 };
    if (idx + seq_len > text.len) return .{ .cp = text[idx], .len = 1 };
    const cp = std.unicode.utf8Decode(text[idx .. idx + seq_len]) catch return .{ .cp = text[idx], .len = 1 };
    return .{ .cp = cp, .len = seq_len };
}

fn isWhitespace(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0B or cp == 0x0C or cp == 0x00A0;
}

fn isDigit(cp: u21) bool {
    return (cp >= '0' and cp <= '9');
}

fn isLetter(cp: u21) bool {
    if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z')) return true;
    // Latin-1 Supplement letters (excluding × 0xD7 and ÷ 0xF7)
    if (cp >= 0x00C0 and cp <= 0x00FF and cp != 0x00D7 and cp != 0x00F7) return true;
    // Latin Extended-A/B, IPA, Greek, Cyrillic, Armenian, Hebrew, Arabic, Devanagari, CJK, Hangul, Kana
    if (cp >= 0x0100 and cp <= 0x02AF) return true;
    if (cp >= 0x0370 and cp <= 0x052F) return true; // Greek + Cyrillic + Cyrillic Supplement
    if (cp >= 0x0530 and cp <= 0x06FF) return true; // Armenian, Hebrew, Arabic
    if (cp >= 0x0900 and cp <= 0x1FFF) return true; // Indic, Thai, Georgian, Latin Ext Additional, Greek Ext
    if (cp >= 0x3040 and cp <= 0x30FF) return true; // Hiragana, Katakana
    if (cp >= 0x4E00 and cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0xAC00 and cp <= 0xD7AF) return true; // Hangul Syllables
    return false;
}

fn matchEnglishContraction(text: []const u8, idx: usize) ?usize {
    if (text[idx] != '\'') return null;
    const rem = text.len - idx;
    if (rem >= 3) {
        const c1 = std.ascii.toLower(text[idx + 1]);
        const c2 = std.ascii.toLower(text[idx + 2]);
        if ((c1 == 'r' and c2 == 'e') or
            (c1 == 'v' and c2 == 'e') or
            (c1 == 'l' and c2 == 'l'))
        {
            return idx + 3;
        }
    }
    if (rem >= 2) {
        const c1 = std.ascii.toLower(text[idx + 1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
            return idx + 2;
        }
    }
    return null;
}

/// Computes the end byte offset of the next Qwen2/GPT-2 pre-token starting at `idx`.
/// Mirrors:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn nextPreTokenEnd(text: []const u8, idx: usize) usize {
    // 1. English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (matchEnglishContraction(text, idx)) |end| return end;

    const first = decodeUtf8At(text, idx);

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if (isLetter(first.cp)) {
        var pos = idx + first.len;
        while (pos < text.len) {
            const step = decodeUtf8At(text, pos);
            if (!isLetter(step.cp)) break;
            pos += step.len;
        }
        return pos;
    }
    if (first.cp != '\r' and first.cp != '\n' and !isDigit(first.cp)) {
        const after_first = idx + first.len;
        if (after_first < text.len) {
            const second = decodeUtf8At(text, after_first);
            if (isLetter(second.cp)) {
                var pos = after_first + second.len;
                while (pos < text.len) {
                    const step = decodeUtf8At(text, pos);
                    if (!isLetter(step.cp)) break;
                    pos += step.len;
                }
                return pos;
            }
        }
    }

    // 3. Single digit: \p{N}
    if (isDigit(first.cp)) {
        return idx + first.len;
    }

    // 4. Optional space + punctuation/symbols + trailing [\r\n]*: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    {
        var pos = idx;
        if (first.cp == ' ') {
            pos += 1;
        }
        if (pos < text.len) {
            const p0 = decodeUtf8At(text, pos);
            if (!isWhitespace(p0.cp) and !isLetter(p0.cp) and !isDigit(p0.cp)) {
                pos += p0.len;
                while (pos < text.len) {
                    const step = decodeUtf8At(text, pos);
                    if (isWhitespace(step.cp) or isLetter(step.cp) or isDigit(step.cp)) break;
                    pos += step.len;
                }
                while (pos < text.len and (text[pos] == '\r' or text[pos] == '\n')) {
                    pos += 1;
                }
                return pos;
            }
        }
    }

    // 5. Whitespace runs: `\s*[\r\n]+|\s+(?!\S)|\s+`
    if (isWhitespace(first.cp)) {
        var pos = idx;
        var last_newline_end: ?usize = null;
        while (pos < text.len) {
            const step = decodeUtf8At(text, pos);
            if (!isWhitespace(step.cp)) break;
            pos += step.len;
            if (step.cp == '\r' or step.cp == '\n') {
                last_newline_end = pos;
            }
        }
        if (last_newline_end) |nl_end| return nl_end;
        // If followed by non-whitespace and more than 1 whitespace char, leave last space for next token.
        if (pos < text.len and pos > idx + first.len) {
            // Back up by 1 ASCII space if the last char is ' '
            if (text[pos - 1] == ' ') return pos - 1;
        }
        return pos;
    }

    return idx + first.len;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "HfTokenizer synthetic vocab, merges, and added_tokens" {
    const allocator = std.testing.allocator;
    const sample_json =
        \\{
        \\  "version": "1.0",
        \\  "added_tokens": [
        \\    {"id": 100, "content": "<|im_start|>", "special": true},
        \\    {"id": 101, "content": "<|im_end|>", "special": true},
        \\    {"id": 102, "content": "<|emotion:contentment|>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "h": 0,
        \\      "e": 1,
        \\      "l": 2,
        \\      "o": 3,
        \\      "he": 4,
        \\      "ll": 5,
        \\      "hell": 6,
        \\      "hello": 7,
        \\      "Ġ": 8,
        \\      "Ġh": 9,
        \\      "Ġhe": 10,
        \\      "Ġhell": 11,
        \\      "Ġhello": 12
        \\    },
        \\    "merges": [
        \\      "h e",
        \\      ["l", "l"],
        \\      ["he", "ll"],
        \\      "hell o",
        \\      ["Ġ", "h"],
        \\      ["Ġh", "e"],
        \\      ["Ġhe", "ll"],
        \\      ["Ġhell", "o"]
        \\    ]
        \\  }
        \\}
    ;

    var tok = try HfTokenizer.initFromSlice(allocator, sample_json);
    defer tok.deinit();

    try std.testing.expectEqual(@as(?u32, 100), tok.getSpecialTokenId("<|im_start|>"));
    try std.testing.expectEqual(@as(?u32, 101), tok.getSpecialTokenId("<|im_end|>"));
    try std.testing.expectEqual(@as(?u32, 102), tok.getSpecialTokenId("<|emotion:contentment|>"));
    try std.testing.expectEqual(@as(?u32, null), tok.getSpecialTokenId("<|missing|>"));

    const ids = try tok.encode(allocator, "<|im_start|><|emotion:contentment|>hello hello<|im_end|>");
    defer allocator.free(ids);

    try std.testing.expectEqualSlices(u32, &[_]u32{ 100, 102, 7, 12, 101 }, ids);
}

test "HfTokenizer real higgs-tts-3-4b-8bit tokenizer.json" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const path = "/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-8bit/tokenizer.json";

    var tok = HfTokenizer.initFromFile(allocator, io, path) catch |err| switch (err) {
        error.FileNotFound => return, // Skip cleanly if model is not present on this machine.
        else => return err,
    };
    defer tok.deinit();

    try std.testing.expectEqual(@as(?u32, 151644), tok.getSpecialTokenId("<|im_start|>"));
    try std.testing.expectEqual(@as(?u32, 151645), tok.getSpecialTokenId("<|im_end|>"));
    try std.testing.expectEqual(@as(?u32, 151667), tok.getSpecialTokenId("<|tts|>"));
    try std.testing.expectEqual(@as(?u32, 151686), tok.getSpecialTokenId("<|emotion:contentment|>"));
    try std.testing.expectEqual(@as(?u32, 151717), tok.getSpecialTokenId("<|prosody:speed_slow|>"));
    try std.testing.expectEqual(@as(?u32, 151706), tok.getSpecialTokenId("<|style:whispering|>"));

    const text = "<|emotion:contentment|><|prosody:speed_slow|>Начнём спокойно и внимательно.";
    const ids = try tok.encode(allocator, text);
    defer allocator.free(ids);

    try std.testing.expect(ids.len > 2);
    try std.testing.expectEqual(@as(u32, 151686), ids[0]);
    try std.testing.expectEqual(@as(u32, 151717), ids[1]);
    for (ids) |id| {
        try std.testing.expect(id < 151936);
    }

    const ru_prompt = "<|tts|><|text|><|prosody:pause|> Эта глава закладывает фундамент всего «Шримад-Бхагаватам».<|audio|>";
    const ru_ids = try tok.encode(allocator, ru_prompt);
    defer allocator.free(ru_ids);
    const expected_ru = [_]u32{
        151667, 151672, 151722, 80429, 43513, 143003, 1478, 58213, 79130, 127563,
        17574, 34197, 6949, 23763, 18673, 129291, 12486, 127131, 2184, 16104,
        22833, 12, 60332, 10474, 33393, 17753, 7972, 23763, 74508, 151670,
    };
    try std.testing.expectEqualSlices(u32, &expected_ru, ru_ids);
}
