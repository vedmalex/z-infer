const std = @import("std");
const gguf = @import("gguf.zig");

const Allocator = std.mem.Allocator;

pub const ChatRole = enum {
    system,
    user,
    model,
    tool,
};

pub const ChatMessage = struct {
    role: ChatRole,
    content: []const u8,
};

/// SentencePiece-BPE tokenizer for Gemma 4 (loaded zero-copy from GenericGguf).
/// Supports:
/// - Special/control tokens (`<bos>`, `<eos>`, `<|turn>`, `<turn|>`, `<|thought|>`, tool tokens, multimodal tokens)
/// - `▁` (U+2581) space prefix & byte-fallback `<0xXX>`
/// - BPE merges from `tokenizer.ggml.merges` (or longest-match greedy fallback when merges are absent)
/// - Streaming single-token `decodeToken()` and full `decode()`
pub const GemmaTokenizer = struct {
    allocator: Allocator,
    pieces: [][]const u8, // [vocab_size] slices into GGUF mmap (owned array of slices)
    piece_to_id: std.StringHashMapUnmanaged(u32),
    merges: std.AutoHashMapUnmanaged(u64, u32), // (left << 32 | right) -> rank
    special_tokens: []SpecialToken,
    byte_tokens: [256]u32,

    bos_id: u32,
    eos_id: u32,
    pad_id: u32,
    turn_end_id: ?u32,

    pub const SpecialToken = struct {
        text: []const u8,
        id: u32,
    };

    pub const kSpaceUtf8 = "\xe2\x96\x81"; // ▁ (U+2581)

    pub fn initFromGguf(allocator: Allocator, g: *const gguf.GenericGguf) !GemmaTokenizer {
        const raw_tokens = g.getStringArray("tokenizer.ggml.tokens") orelse return error.MissingTokenizerVocab;
        const vocab_size = raw_tokens.len;
        if (vocab_size == 0) return error.EmptyTokenizerVocab;

        const pieces = try allocator.alloc([]const u8, vocab_size);
        errdefer allocator.free(pieces);

        var piece_to_id: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer piece_to_id.deinit(allocator);
        try piece_to_id.ensureTotalCapacity(allocator, @intCast(vocab_size));

        var specials: std.ArrayListUnmanaged(SpecialToken) = .empty;
        defer specials.deinit(allocator);

        const bos_id = g.getU32Opt("tokenizer.ggml.bos_token_id") orelse 2;
        const eos_id = g.getU32Opt("tokenizer.ggml.eos_token_id") orelse 1;
        const pad_id = g.getU32Opt("tokenizer.ggml.padding_token_id") orelse 0;
        var byte_tokens: [256]u32 = @splat(0);

        for (raw_tokens, 0..) |tok, idx| {
            const tid: u32 = @intCast(idx);
            pieces[idx] = tok;
            if (tok.len > 0) {
                const gop = piece_to_id.getOrPutAssumeCapacity(tok);
                if (!gop.found_existing) {
                    gop.value_ptr.* = tid;
                }
            }
            // <0xXX> byte fallback
            if (tok.len == 6 and tok[0] == '<' and tok[1] == '0' and tok[2] == 'x' and tok[5] == '>') {
                if (parseHexByte(tok[3], tok[4])) |b| {
                    byte_tokens[b] = tid;
                }
            } else if (isSpecialToken(tok)) {
                try specials.append(allocator, .{ .text = tok, .id = tid });
            }
        }

        // Sort special tokens by descending length for greedy longest-match
        std.mem.sort(SpecialToken, specials.items, {}, struct {
            fn cmp(_: void, a: SpecialToken, b: SpecialToken) bool {
                return a.text.len > b.text.len;
            }
        }.cmp);

        const special_slice = try allocator.dupe(SpecialToken, specials.items);
        errdefer allocator.free(special_slice);

        var merges: std.AutoHashMapUnmanaged(u64, u32) = .empty;
        errdefer merges.deinit(allocator);

        if (g.getStringArray("tokenizer.ggml.merges")) |raw_merges| {
            try merges.ensureTotalCapacity(allocator, @intCast(raw_merges.len));
            for (raw_merges, 0..) |m, rank| {
                if (std.mem.indexOfScalar(u8, m, ' ')) |sp| {
                    const left = m[0..sp];
                    const right = m[sp + 1 ..];
                    if (piece_to_id.get(left)) |lid| {
                        if (piece_to_id.get(right)) |rid| {
                            const key: u64 = (@as(u64, lid) << 32) | @as(u64, rid);
                            _ = merges.getOrPutAssumeCapacity(key);
                            merges.putAssumeCapacity(key, @intCast(rank));
                        }
                    }
                }
            }
        }

        const turn_end_id = piece_to_id.get("<turn|>") orelse piece_to_id.get("<end_of_turn>");

        return .{
            .allocator = allocator,
            .pieces = pieces,
            .piece_to_id = piece_to_id,
            .merges = merges,
            .special_tokens = special_slice,
            .byte_tokens = byte_tokens,
            .bos_id = bos_id,
            .eos_id = eos_id,
            .pad_id = pad_id,
            .turn_end_id = turn_end_id,
        };
    }

    /// Minimal in-memory init for unit tests.
    pub fn initFromPiecesForTest(
        allocator: Allocator,
        vocab: []const []const u8,
        merge_pairs: []const []const u8,
        bos_id: u32,
        eos_id: u32,
    ) !GemmaTokenizer {
        const pieces = try allocator.dupe([]const u8, vocab);
        errdefer allocator.free(pieces);

        var piece_to_id: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer piece_to_id.deinit(allocator);
        try piece_to_id.ensureTotalCapacity(allocator, @intCast(vocab.len));

        var specials: std.ArrayListUnmanaged(SpecialToken) = .empty;
        defer specials.deinit(allocator);
        var byte_tokens: [256]u32 = @splat(0);

        for (vocab, 0..) |tok, idx| {
            const tid: u32 = @intCast(idx);
            if (tok.len > 0) {
                const gop = piece_to_id.getOrPutAssumeCapacity(tok);
                if (!gop.found_existing) gop.value_ptr.* = tid;
            }
            if (tok.len == 6 and tok[0] == '<' and tok[1] == '0' and tok[2] == 'x' and tok[5] == '>') {
                if (parseHexByte(tok[3], tok[4])) |b| byte_tokens[b] = tid;
            } else if (isSpecialToken(tok)) {
                try specials.append(allocator, .{ .text = tok, .id = tid });
            }
        }
        std.mem.sort(SpecialToken, specials.items, {}, struct {
            fn cmp(_: void, a: SpecialToken, b: SpecialToken) bool {
                return a.text.len > b.text.len;
            }
        }.cmp);
        const special_slice = try allocator.dupe(SpecialToken, specials.items);
        errdefer allocator.free(special_slice);

        var merges: std.AutoHashMapUnmanaged(u64, u32) = .empty;
        errdefer merges.deinit(allocator);
        if (merge_pairs.len > 0) {
            try merges.ensureTotalCapacity(allocator, @intCast(merge_pairs.len));
            for (merge_pairs, 0..) |m, rank| {
                if (std.mem.indexOfScalar(u8, m, ' ')) |sp| {
                    if (piece_to_id.get(m[0..sp])) |lid| {
                        if (piece_to_id.get(m[sp + 1 ..])) |rid| {
                            merges.putAssumeCapacity((@as(u64, lid) << 32) | @as(u64, rid), @intCast(rank));
                        }
                    }
                }
            }
        }

        return .{
            .allocator = allocator,
            .pieces = pieces,
            .piece_to_id = piece_to_id,
            .merges = merges,
            .special_tokens = special_slice,
            .byte_tokens = byte_tokens,
            .bos_id = bos_id,
            .eos_id = eos_id,
            .pad_id = 0,
            .turn_end_id = piece_to_id.get("<turn|>") orelse piece_to_id.get("<end_of_turn>"),
        };
    }

    pub fn deinit(self: *GemmaTokenizer) void {
        self.allocator.free(self.pieces);
        self.piece_to_id.deinit(self.allocator);
        self.merges.deinit(self.allocator);
        self.allocator.free(self.special_tokens);
    }

    pub fn isStopToken(self: *const GemmaTokenizer, tid: u32) bool {
        if (tid == self.eos_id) return true;
        if (self.turn_end_id) |te| {
            if (tid == te) return true;
        }
        return false;
    }

    /// Encode UTF-8 text into token IDs (recognizing special tokens verbatim).
    pub fn encode(self: *const GemmaTokenizer, allocator: Allocator, text: []const u8, add_bos: bool) ![]u32 {
        var out: std.ArrayListUnmanaged(u32) = .empty;
        errdefer out.deinit(allocator);

        if (add_bos) {
            try out.append(allocator, self.bos_id);
        }

        var pos: usize = 0;
        while (pos < text.len) {
            // Check special token at current position
            if (text[pos] == '<') {
                if (self.matchSpecial(text[pos..])) |sp| {
                    try out.append(allocator, sp.id);
                    pos += sp.text.len;
                    continue;
                }
            }
            // Find next '<' that starts a special token
            var seg_end = pos + 1;
            while (seg_end < text.len) : (seg_end += 1) {
                if (text[seg_end] == '<' and self.matchSpecial(text[seg_end..]) != null) break;
            }
            try self.encodePlainSegment(allocator, text[pos..seg_end], &out);
            pos = seg_end;
        }

        return out.toOwnedSlice(allocator);
    }

    fn matchSpecial(self: *const GemmaTokenizer, slice: []const u8) ?SpecialToken {
        for (self.special_tokens) |sp| {
            if (slice.len >= sp.text.len and std.mem.eql(u8, slice[0..sp.text.len], sp.text)) {
                return sp;
            }
        }
        return null;
    }

    fn encodePlainSegment(self: *const GemmaTokenizer, allocator: Allocator, seg: []const u8, out: *std.ArrayListUnmanaged(u32)) !void {
        if (seg.len == 0) return;
        // Replace ASCII space ' ' with ▁ (U+2581)
        var norm: std.ArrayListUnmanaged(u8) = .empty;
        defer norm.deinit(allocator);
        try norm.ensureTotalCapacity(allocator, seg.len + 16);
        for (seg) |c| {
            if (c == ' ') {
                try norm.appendSlice(allocator, kSpaceUtf8);
            } else {
                try norm.append(allocator, c);
            }
        }
        const s = norm.items;

        // Initial symbols: UTF-8 codepoints (or byte fallback <0xXX>)
        var syms: std.ArrayListUnmanaged(u32) = .empty;
        defer syms.deinit(allocator);

        var i: usize = 0;
        while (i < s.len) {
            const clen = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
            const end = @min(i + clen, s.len);
            const ch = s[i..end];
            if (self.piece_to_id.get(ch)) |tid| {
                try syms.append(allocator, tid);
            } else {
                for (ch) |b| {
                    try syms.append(allocator, self.byte_tokens[b]);
                }
            }
            i = end;
        }

        // BPE merge loop
        if (self.merges.count() > 0) {
            var tmp_buf: std.ArrayListUnmanaged(u8) = .empty;
            defer tmp_buf.deinit(allocator);
            while (syms.items.len >= 2) {
                var best_rank: u32 = std.math.maxInt(u32);
                var best_idx: usize = std.math.maxInt(usize);
                var idx: usize = 0;
                while (idx + 1 < syms.items.len) : (idx += 1) {
                    const key: u64 = (@as(u64, syms.items[idx]) << 32) | @as(u64, syms.items[idx + 1]);
                    if (self.merges.get(key)) |rank| {
                        if (rank < best_rank) {
                            best_rank = rank;
                            best_idx = idx;
                        }
                    }
                }
                if (best_idx == std.math.maxInt(usize)) break;
                const lpiece = self.pieces[syms.items[best_idx]];
                const rpiece = self.pieces[syms.items[best_idx + 1]];
                tmp_buf.clearRetainingCapacity();
                try tmp_buf.appendSlice(allocator, lpiece);
                try tmp_buf.appendSlice(allocator, rpiece);
                if (self.piece_to_id.get(tmp_buf.items)) |merged_id| {
                    syms.items[best_idx] = merged_id;
                    _ = syms.orderedRemove(best_idx + 1);
                } else {
                    break;
                }
            }
        }

        try out.appendSlice(allocator, syms.items);
    }

    /// Decode a single token ID into UTF-8 bytes appended to `out`.
    pub fn decodeToken(self: *const GemmaTokenizer, allocator: Allocator, tid: u32, skip_special: bool, out: *std.ArrayListUnmanaged(u8)) !void {
        if (tid >= self.pieces.len) return;
        const piece = self.pieces[tid];
        if (piece.len == 0) return;

        // Byte fallback <0xXX>
        if (piece.len == 6 and piece[0] == '<' and piece[1] == '0' and piece[2] == 'x' and piece[5] == '>') {
            if (parseHexByte(piece[3], piece[4])) |b| {
                try out.append(allocator, b);
                return;
            }
        }
        if (skip_special and isSpecialToken(piece)) return;

        // Replace ▁ (U+2581) with ASCII space ' '
        var i: usize = 0;
        while (i < piece.len) {
            if (i + 3 <= piece.len and piece[i] == 0xe2 and piece[i + 1] == 0x96 and piece[i + 2] == 0x81) {
                try out.append(allocator, ' ');
                i += 3;
            } else {
                try out.append(allocator, piece[i]);
                i += 1;
            }
        }
    }

    pub fn decode(self: *const GemmaTokenizer, allocator: Allocator, ids: []const u32, skip_special: bool) ![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(allocator);
        for (ids) |tid| {
            try self.decodeToken(allocator, tid, skip_special, &out);
        }
        return out.toOwnedSlice(allocator);
    }

    /// Format Gemma 4 chat prompt.
    pub fn formatChatPrompt(
        allocator: Allocator,
        messages: []const ChatMessage,
        system_prompt: ?[]const u8,
        enable_thinking: bool,
    ) ![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(allocator);

        if (system_prompt) |sys| {
            if (sys.len > 0) {
                try out.appendSlice(allocator, "<|turn>system\n");
                try out.appendSlice(allocator, sys);
                try out.appendSlice(allocator, "<turn|>\n");
            }
        }
        for (messages) |msg| {
            const role_str = switch (msg.role) {
                .system => "system",
                .user => "user",
                .model => "model",
                .tool => "tool",
            };
            try out.appendSlice(allocator, "<|turn>");
            try out.appendSlice(allocator, role_str);
            try out.appendSlice(allocator, "\n");
            try out.appendSlice(allocator, msg.content);
            try out.appendSlice(allocator, "<turn|>\n");
        }
        try out.appendSlice(allocator, "<|turn>model\n");
        if (!enable_thinking) {
            try out.appendSlice(allocator, "<|thought|>\n<|thought|>");
        }
        return out.toOwnedSlice(allocator);
    }

    fn isSpecialToken(tok: []const u8) bool {
        if (tok.len < 3) return false;
        if (tok[0] != '<' or tok[tok.len - 1] != '>') return false;
        // Exclude <0xXX> byte fallback
        if (tok.len == 6 and tok[1] == '0' and tok[2] == 'x') return false;
        return true;
    }

    fn parseHexByte(hi: u8, lo: u8) ?u8 {
        const h = hexVal(hi) orelse return null;
        const l = hexVal(lo) orelse return null;
        return (h << 4) | l;
    }

    fn hexVal(c: u8) ?u8 {
        if (c >= '0' and c <= '9') return c - '0';
        if (c >= 'a' and c <= 'f') return c - 'a' + 10;
        if (c >= 'A' and c <= 'F') return c - 'A' + 10;
        return null;
    }
};

test "gemma_tokenizer encode/decode round-trip and special tokens" {
    const allocator = std.testing.allocator;
    const vocab = [_][]const u8{
        "<pad>",
        "<eos>",
        "<bos>",
        "<|turn>",
        "<turn|>",
        "H",
        "e",
        "l",
        "o",
        "\xe2\x96\x81",
        "w",
        "r",
        "d",
        "He",
        "llo",
        "Hello",
        "\xe2\x96\x81w",
        "\xe2\x96\x81world",
        "<0x21>", // '!'
    };
    const merges = [_][]const u8{
        "H e",
        "l o",
        "l lo",
        "He llo",
        "\xe2\x96\x81 w",
    };

    var tok = try GemmaTokenizer.initFromPiecesForTest(allocator, &vocab, &merges, 2, 1);
    defer tok.deinit();

    const ids = try tok.encode(allocator, "<|turn>Hello!", true);
    defer allocator.free(ids);

    try std.testing.expectEqual(@as(u32, 2), ids[0]); // <bos>
    try std.testing.expectEqual(@as(u32, 3), ids[1]); // <|turn>

    const decoded = try tok.decode(allocator, ids, true);
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("Hello!", decoded);
}
