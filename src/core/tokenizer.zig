const std = @import("std");
const gguf = @import("gguf.zig");

const Allocator = std.mem.Allocator;

/// Zero-copy SentencePiece BPE tokenizer (llama.cpp SPM-BPE compatible).
/// All token strings remain directly in the mmap'd GGUF buffer; only a single
/// flat open-addressed hash table (524288 slots) is allocated at load time.
pub const Tokenizer = struct {
    allocator: Allocator,
    slots: []Slot,
    mask: u32,
    tokens_blob: []const u8,
    scores_bytes: []const u8,
    byte_tokens: [256]u32,
    bos_id: u32,
    eos_id: u32,
    unk_id: u32,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,

    const Slot = struct {
        hash: u32,
        token_id: u32,
        offset: u32,
        len: u16,
    };

    const kEmpty: u32 = std.math.maxInt(u32);

    pub fn init(allocator: Allocator, cfg: *const gguf.ModelConfig) !Tokenizer {
        // Choose power-of-2 capacity >= 2 * vocab_size
        var cap: usize = 1024;
        while (cap < @as(usize, cfg.vocab_size) * 2) cap <<= 1;

        const slots = try allocator.alloc(Slot, cap);
        errdefer allocator.free(slots);
        @memset(slots, .{ .hash = 0, .token_id = kEmpty, .offset = 0, .len = 0 });

        const mask: u32 = @intCast(cap - 1);
        var byte_tokens: [256]u32 = @splat(cfg.unk_token_id);

        const blob = cfg.tokens_blob;
        const ttypes = cfg.token_types_bytes;
        var pos: usize = 0;
        var tid: u32 = 0;
        while (tid < cfg.vocab_size) : (tid += 1) {
            if (pos + 8 > blob.len) return error.TruncatedVocab;
            const slen: usize = @intCast(std.mem.readInt(u64, blob[pos..][0..8], .little));
            pos += 8;
            if (pos + slen > blob.len) return error.TruncatedVocab;
            const text_off: u32 = @intCast(pos);
            const tok_bytes = blob[pos .. pos + slen];
            pos += slen;

            const ttype: i32 = if (ttypes.len >= (@as(usize, tid) + 1) * 4)
                std.mem.readInt(i32, ttypes[@as(usize, tid) * 4 ..][0..4], .little)
            else
                1;

            // Record byte fallback tokens <0xXX> (token_type == 6)
            if (ttype == 6 and tok_bytes.len == 6 and
                tok_bytes[0] == '<' and tok_bytes[1] == '0' and tok_bytes[2] == 'x' and tok_bytes[5] == '>')
            {
                if (parseHexByte(tok_bytes[3], tok_bytes[4])) |b| {
                    byte_tokens[b] = tid;
                }
            }

            // Insert normal tokens (type 1) into lookup hash table
            if (ttype == 1 and slen > 0 and slen <= std.math.maxInt(u16)) {
                const h = hashBytes(tok_bytes);
                var idx = h & mask;
                while (true) {
                    const s = &slots[idx];
                    if (s.token_id == kEmpty) {
                        s.* = .{
                            .hash = h,
                            .token_id = tid,
                            .offset = text_off,
                            .len = @intCast(slen),
                        };
                        break;
                    }
                    // Keep first (lowest id / highest score) on duplicate text
                    if (s.hash == h and s.len == slen and
                        std.mem.eql(u8, blob[s.offset .. s.offset + s.len], tok_bytes))
                    {
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }

        return .{
            .allocator = allocator,
            .slots = slots,
            .mask = mask,
            .tokens_blob = blob,
            .scores_bytes = cfg.scores_bytes,
            .byte_tokens = byte_tokens,
            .bos_id = cfg.bos_token_id,
            .eos_id = cfg.eos_token_id,
            .unk_id = cfg.unk_token_id,
            .add_bos = cfg.add_bos_token,
            .add_eos = cfg.add_eos_token,
            .add_space_prefix = cfg.add_space_prefix,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.allocator.free(self.slots);
        self.slots = &.{};
    }

    inline fn hashBytes(bytes: []const u8) u32 {
        // Fast FNV-1a 32-bit
        var h: u32 = 2166136261;
        for (bytes) |b| {
            h ^= b;
            h *%= 16777619;
        }
        return h;
    }

    inline fn parseHexNibble(ch: u8) ?u8 {
        return switch (ch) {
            '0'...'9' => ch - '0',
            'A'...'F' => ch - 'A' + 10,
            'a'...'f' => ch - 'a' + 10,
            else => null,
        };
    }

    inline fn parseHexByte(hi: u8, lo: u8) ?u8 {
        const h = parseHexNibble(hi) orelse return null;
        const l = parseHexNibble(lo) orelse return null;
        return (h << 4) | l;
    }

    pub fn lookup(self: *const Tokenizer, piece: []const u8) ?u32 {
        if (piece.len == 0 or piece.len > std.math.maxInt(u16)) return null;
        const h = hashBytes(piece);
        var idx = h & self.mask;
        while (true) {
            const s = self.slots[idx];
            if (s.token_id == kEmpty) return null;
            if (s.hash == h and s.len == piece.len) {
                const candidate = self.tokens_blob[s.offset .. s.offset + s.len];
                if (std.mem.eql(u8, candidate, piece)) return s.token_id;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    pub inline fn tokenScore(self: *const Tokenizer, tid: u32) f32 {
        const off = @as(usize, tid) * 4;
        if (off + 4 > self.scores_bytes.len) return -1e30;
        const bits = std.mem.readInt(u32, self.scores_bytes[off..][0..4], .little);
        return @bitCast(bits);
    }

    const Symbol = struct {
        start: u32,
        len: u32,
        prev: i32,
        next: i32,
    };

    const Bigram = struct {
        left: u32,
        right: u32,
        score: f32,
        size: u32,
    };

    fn bigramLess(_: void, a: Bigram, b: Bigram) std.math.Order {
        // Max-heap by score; tie-break by smaller left index (matches llama.cpp)
        if (a.score > b.score) return .lt;
        if (a.score < b.score) return .gt;
        if (a.left < b.left) return .lt;
        if (a.left > b.left) return .gt;
        return .eq;
    }

    /// Encode UTF-8 text into `out_ids`, returning slice of token IDs.
    pub fn encode(
        self: *const Tokenizer,
        allocator: Allocator,
        text: []const u8,
        out_ids: []u32,
    ) ![]u32 {
        var out_len: usize = 0;
        if (self.add_bos) {
            if (out_len >= out_ids.len) return error.OutputBufferTooSmall;
            out_ids[out_len] = self.bos_id;
            out_len += 1;
        }

        if (text.len > 0) {
            // 1. Replace ASCII space ' ' with UTF-8 U+2581 ('▁' = \xe2\x96\x81)
            const spm_space = "\xe2\x96\x81";
            var norm_buf = try std.ArrayList(u8).initCapacity(allocator, text.len * 3 + 3);
            defer norm_buf.deinit(allocator);

            if (self.add_space_prefix and text[0] != ' ') {
                try norm_buf.appendSlice(allocator, spm_space);
            }
            for (text) |b| {
                if (b == ' ') {
                    try norm_buf.appendSlice(allocator, spm_space);
                } else {
                    try norm_buf.append(allocator, b);
                }
            }
            const norm = norm_buf.items;

            // 2. Split normalized UTF-8 into initial codepoint symbols
            var symbols = try std.ArrayList(Symbol).initCapacity(allocator, norm.len);
            defer symbols.deinit(allocator);

            var pos: usize = 0;
            while (pos < norm.len) {
                const cp_len: usize = std.unicode.utf8ByteSequenceLength(norm[pos]) catch 1;
                const actual_len = @min(cp_len, norm.len - pos);
                const idx: i32 = @intCast(symbols.items.len);
                try symbols.append(allocator, .{
                    .start = @intCast(pos),
                    .len = @intCast(actual_len),
                    .prev = idx - 1,
                    .next = if (pos + actual_len < norm.len) idx + 1 else -1,
                });
                pos += actual_len;
            }

            // 3. Greedy highest-score bigram merge (matches llama.cpp SPM tokenizer)
            var pq: std.PriorityQueue(Bigram, void, bigramLess) = .empty;
            defer pq.deinit(allocator);

            const tryAddBigram = struct {
                fn add(
                    alloc: Allocator,
                    tok: *const Tokenizer,
                    norm_s: []const u8,
                    syms: []const Symbol,
                    queue: *std.PriorityQueue(Bigram, void, bigramLess),
                    left: i32,
                    right: i32,
                ) !void {
                    if (left < 0 or right < 0) return;
                    const l: usize = @intCast(left);
                    const r: usize = @intCast(right);
                    if (syms[l].len == 0 or syms[r].len == 0) return;
                    const merged_len = syms[l].len + syms[r].len;
                    const piece = norm_s[syms[l].start .. syms[l].start + merged_len];
                    if (tok.lookup(piece)) |tid| {
                        try queue.push(alloc, .{
                            .left = @intCast(l),
                            .right = @intCast(r),
                            .score = tok.tokenScore(tid),
                            .size = merged_len,
                        });
                    }
                }
            }.add;

            if (symbols.items.len >= 2) {
                var i: usize = 0;
                while (i + 1 < symbols.items.len) : (i += 1) {
                    try tryAddBigram(allocator, self, norm, symbols.items, &pq, @intCast(i), @intCast(i + 1));
                }
            }

            while (pq.pop()) |bg| {
                const left_sym = &symbols.items[bg.left];
                const right_sym = &symbols.items[bg.right];
                if (left_sym.len == 0 or right_sym.len == 0) continue;
                if (left_sym.len + right_sym.len != bg.size) continue;
                if (left_sym.next != @as(i32, @intCast(bg.right))) continue;

                // Merge right into left
                left_sym.len += right_sym.len;
                right_sym.len = 0;
                left_sym.next = right_sym.next;
                if (right_sym.next >= 0) {
                    symbols.items[@intCast(right_sym.next)].prev = @intCast(bg.left);
                }

                try tryAddBigram(allocator, self, norm, symbols.items, &pq, left_sym.prev, @intCast(bg.left));
                try tryAddBigram(allocator, self, norm, symbols.items, &pq, @intCast(bg.left), left_sym.next);
            }

            // 4. Emit token IDs (with byte fallback for unknown pieces)
            var cur: i32 = 0;
            while (cur >= 0) {
                const sym = symbols.items[@intCast(cur)];
                if (sym.len > 0) {
                    const piece = norm[sym.start .. sym.start + sym.len];
                    if (self.lookup(piece)) |tid| {
                        if (out_len >= out_ids.len) return error.OutputBufferTooSmall;
                        out_ids[out_len] = tid;
                        out_len += 1;
                    } else {
                        for (piece) |b| {
                            if (out_len >= out_ids.len) return error.OutputBufferTooSmall;
                            out_ids[out_len] = self.byte_tokens[b];
                            out_len += 1;
                        }
                    }
                }
                cur = sym.next;
            }
        }

        if (self.add_eos) {
            if (out_len >= out_ids.len) return error.OutputBufferTooSmall;
            out_ids[out_len] = self.eos_id;
            out_len += 1;
        }

        return out_ids[0..out_len];
    }
};
