const std = @import("std");
const safetensors = @import("../core/safetensors.zig");

const V8 = @Vector(8, f32);

pub const D_MODEL: usize = 1024;
pub const NUM_HEADS: usize = 16;
pub const HEAD_DIM: usize = 64;
pub const FF_DIM: usize = 4096;
pub const NUM_LAYERS: usize = 24;
pub const LATENT_DIM: usize = 32;
pub const FLOW_DIM: usize = 512;
pub const FLOW_DEPTH: usize = 6;
pub const FREQ_HALF: usize = 128;
pub const FREQ_DIM: usize = 256;
pub const ROPE_MAX_PERIOD: f32 = 10000.0;

/// Zero-copy F32 tensor view into mmap'd safetensors buffer.
pub const F32View = struct {
    ptr: [*]align(1) const f32,
    len: usize,

    pub inline fn get(self: F32View, idx: usize) f32 {
        return self.ptr[idx];
    }

    pub inline fn row(self: F32View, r: usize, cols: usize) [*]align(1) const f32 {
        return self.ptr + r * cols;
    }
};

fn getF32Tensor(
    allocator: std.mem.Allocator,
    owned_bufs: *std.ArrayList([]f32),
    sf: *const safetensors.SafetensorsFile,
    name: []const u8,
    expected_elems: ?usize,
) !F32View {
    const info = sf.tensors.get(name) orelse return error.MissingTensor;
    const ne = try info.numElements();
    if (expected_elems) |exp| {
        if (ne != exp) return error.UnexpectedTensorShape;
    }
    if (info.dtype == .f32) {
        if (info.data.len < ne * @sizeOf(f32)) return error.TruncatedTensorData;
        return .{
            .ptr = @ptrCast(info.data.ptr),
            .len = ne,
        };
    }
    // Transparent F16 / BF16 -> F32 load for compressed checkpoints
    if (info.dtype == .f16 or info.dtype == .bf16) {
        const buf = try info.copyToF32(allocator);
        errdefer allocator.free(buf);
        try owned_bufs.append(allocator, buf);
        return .{
            .ptr = buf.ptr,
            .len = buf.len,
        };
    }
    return error.UnsupportedDtype;
}

// ============================================================================
// Unigram (SentencePiece-style) Tokenizer from HuggingFace tokenizer.json
// ============================================================================

pub const UnigramTokenizer = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    vocab: std.StringHashMapUnmanaged(TokenEntry) = .{},
    id_to_piece: [][]const u8 = &.{},
    unk_id: u32 = 0,
    byte_fallback: bool = false,
    byte_fallback_ids: [256]?u32 = @splat(null),
    max_piece_len: usize = 0,

    const TokenEntry = struct {
        id: u32,
        score: f64,
    };

    fn parseByteToken(piece: []const u8) ?u8 {
        if (piece.len != 6) return null;
        if (!std.mem.startsWith(u8, piece, "<0x") or piece[5] != '>') return null;
        return std.fmt.parseInt(u8, piece[3..5], 16) catch null;
    }

    pub fn initFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !UnigramTokenizer {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);
        const stat = try file.stat(io);
        const size: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTokenizerFile;
        if (size == 0) return error.InvalidTokenizerFile;

        const mapped = try std.posix.mmap(
            null,
            size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        defer std.posix.munmap(mapped);

        return initFromSlice(allocator, mapped);
    }

    pub fn initFromSlice(allocator: std.mem.Allocator, json_bytes: []const u8) !UnigramTokenizer {
        var self = UnigramTokenizer{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
        errdefer self.deinit();

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidTokenizerJson;
        const model_val = parsed.value.object.get("model") orelse return error.InvalidTokenizerJson;
        if (model_val != .object) return error.InvalidTokenizerJson;

        if (model_val.object.get("unk_id")) |u| {
            if (u == .integer) self.unk_id = @intCast(u.integer);
        }
        if (model_val.object.get("byte_fallback")) |bf| {
            if (bf == .bool) self.byte_fallback = bf.bool;
        }

        const vocab_val = model_val.object.get("vocab") orelse return error.InvalidTokenizerJson;
        if (vocab_val != .array) return error.InvalidTokenizerJson;

        const arena_alloc = self.arena.allocator();
        const items = vocab_val.array.items;
        self.id_to_piece = try arena_alloc.alloc([]const u8, items.len);
        try self.vocab.ensureTotalCapacity(allocator, @intCast(items.len));

        for (items, 0..) |entry, idx| {
            if (entry != .array or entry.array.items.len < 2) return error.InvalidTokenizerJson;
            const piece_val = entry.array.items[0];
            const score_val = entry.array.items[1];
            if (piece_val != .string) return error.InvalidTokenizerJson;
            const score: f64 = switch (score_val) {
                .float => |f| f,
                .integer => |i| @floatFromInt(i),
                else => return error.InvalidTokenizerJson,
            };
            const piece_copy = try arena_alloc.dupe(u8, piece_val.string);
            self.id_to_piece[idx] = piece_copy;
            if (piece_copy.len > self.max_piece_len) self.max_piece_len = piece_copy.len;
            self.vocab.putAssumeCapacity(piece_copy, .{ .id = @intCast(idx), .score = score });
            if (parseByteToken(piece_copy)) |byte_val| {
                self.byte_fallback_ids[byte_val] = @intCast(idx);
            }
        }

        return self;
    }

    pub fn deinit(self: *UnigramTokenizer) void {
        self.vocab.deinit(self.allocator);
        self.arena.deinit();
    }

    pub fn vocabSize(self: *const UnigramTokenizer) usize {
        return self.id_to_piece.len;
    }

    /// Encodes UTF-8 text using SentencePiece Metaspace ('▁', split=true) + Unigram Viterbi DP + byte_fallback.
    pub fn encode(self: *const UnigramTokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        if (text.len == 0) return try allocator.alloc(u32, 0);

        const metaspace = "\xE2\x96\x81"; // U+2581 '▁'

        // Normalize: prepend '▁' (if not already starting with '▁') and replace ASCII spaces with '▁'.
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(allocator);
        try norm.ensureTotalCapacity(allocator, text.len + 16);
        if (!std.mem.startsWith(u8, text, metaspace)) {
            try norm.appendSlice(allocator, metaspace);
        }
        for (text) |c| {
            if (c == ' ') {
                try norm.appendSlice(allocator, metaspace);
            } else {
                try norm.append(allocator, c);
            }
        }

        const full = norm.items;
        var result: std.ArrayList(u32) = .empty;
        defer result.deinit(allocator);

        // Pre-tokenize: Metaspace split=true splits before each '▁' (keeping '▁' as prefix of each segment).
        var seg_start: usize = 0;
        var scan: usize = 0;
        while (scan < full.len) {
            if (scan > seg_start and std.mem.startsWith(u8, full[scan..], metaspace)) {
                try self.encodeSegment(allocator, full[seg_start..scan], &result);
                seg_start = scan;
            }
            scan += 1;
        }
        if (seg_start < full.len) {
            try self.encodeSegment(allocator, full[seg_start..], &result);
        }

        return try result.toOwnedSlice(allocator);
    }

    fn encodeSegment(
        self: *const UnigramTokenizer,
        allocator: std.mem.Allocator,
        s: []const u8,
        out_tokens: *std.ArrayList(u32),
    ) !void {
        const n = s.len;
        if (n == 0) return;

        const best_score = try allocator.alloc(f64, n + 1);
        defer allocator.free(best_score);
        const best_prev = try allocator.alloc(usize, n + 1);
        defer allocator.free(best_prev);
        const best_id = try allocator.alloc(u32, n + 1);
        defer allocator.free(best_id);
        const best_is_unk = try allocator.alloc(bool, n + 1);
        defer allocator.free(best_is_unk);

        const neg_inf = -std.math.inf(f64);
        @memset(best_score, neg_inf);
        @memset(best_prev, 0);
        @memset(best_id, self.unk_id);
        @memset(best_is_unk, false);
        best_score[0] = 0.0;

        var i: usize = 0;
        while (i < n) : (i += 1) {
            if (best_score[i] == neg_inf) continue;

            var matched = false;
            const max_end = @min(n, i + self.max_piece_len);
            var end = i + 1;
            while (end <= max_end) : (end += 1) {
                if (self.vocab.get(s[i..end])) |entry| {
                    const cand = best_score[i] + entry.score;
                    if (cand > best_score[end]) {
                        best_score[end] = cand;
                        best_prev[end] = i;
                        best_id[end] = entry.id;
                        best_is_unk[end] = false;
                    }
                    matched = true;
                }
            }

            // Fallback: advance by one UTF-8 codepoint as UNK (expanded to <0xXX> bytes if byte_fallback=true).
            if (!matched) {
                const cp_len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
                const next_pos = @min(n, i + cp_len);
                const cand = best_score[i] - 100.0;
                if (cand > best_score[next_pos]) {
                    best_score[next_pos] = cand;
                    best_prev[next_pos] = i;
                    best_id[next_pos] = self.unk_id;
                    best_is_unk[next_pos] = true;
                }
            }
        }

        var rev: std.ArrayList(u32) = .empty;
        defer rev.deinit(allocator);
        var pos = n;
        while (pos > 0) {
            const prev = best_prev[pos];
            if (best_is_unk[pos] and self.byte_fallback) {
                // Push bytes in reverse order so final reversal restores UTF-8 byte order.
                var bi: usize = pos;
                while (bi > prev) {
                    bi -= 1;
                    const byte_tok = self.byte_fallback_ids[s[bi]] orelse self.unk_id;
                    try rev.append(allocator, byte_tok);
                }
            } else {
                try rev.append(allocator, best_id[pos]);
            }
            pos = prev;
        }

        try out_tokens.ensureUnusedCapacity(allocator, rev.items.len);
        var k: usize = rev.items.len;
        while (k > 0) {
            k -= 1;
            out_tokens.appendAssumeCapacity(rev.items[k]);
        }
    }
};

// ============================================================================
// Math Kernels (FP32 SIMD @Vector(8, f32))
// ============================================================================

inline fn dotF32(a: [*]align(1) const f32, b: [*]align(1) const f32, len: usize) f32 {
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var acc2: V8 = @splat(0.0);
    var acc3: V8 = @splat(0.0);

    var i: usize = 0;
    while (i + 32 <= len) : (i += 32) {
        const a0: V8 = a[i..][0..8].*;
        const b0: V8 = b[i..][0..8].*;
        acc0 = @mulAdd(V8, a0, b0, acc0);

        const a1: V8 = a[i + 8 ..][0..8].*;
        const b1: V8 = b[i + 8 ..][0..8].*;
        acc1 = @mulAdd(V8, a1, b1, acc1);

        const a2: V8 = a[i + 16 ..][0..8].*;
        const b2: V8 = b[i + 16 ..][0..8].*;
        acc2 = @mulAdd(V8, a2, b2, acc2);

        const a3: V8 = a[i + 24 ..][0..8].*;
        const b3: V8 = b[i + 24 ..][0..8].*;
        acc3 = @mulAdd(V8, a3, b3, acc3);
    }
    while (i + 8 <= len) : (i += 8) {
        const av: V8 = a[i..][0..8].*;
        const bv: V8 = b[i..][0..8].*;
        acc0 = @mulAdd(V8, av, bv, acc0);
    }

    var sum = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
    while (i < len) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// out[0..out_dim] = W[out_dim, in_dim] * x[0..in_dim] + bias (optional)
fn linearF32(
    out: []f32,
    x: []const f32,
    w: F32View,
    bias: ?F32View,
    out_dim: usize,
    in_dim: usize,
) void {
    std.debug.assert(out.len >= out_dim and x.len >= in_dim);
    for (0..out_dim) |r| {
        const d = dotF32(w.row(r, in_dim), x.ptr, in_dim);
        out[r] = if (bias) |b| d + b.get(r) else d;
    }
}

fn layerNormF32(
    out: []f32,
    x: []const f32,
    weight: ?F32View,
    bias: ?F32View,
    eps: f32,
) void {
    const n = x.len;
    var sum: f64 = 0.0;
    for (x) |v| sum += @as(f64, v);
    const mean: f64 = sum / @as(f64, @floatFromInt(n));

    var var_sum: f64 = 0.0;
    for (x) |v| {
        const diff = @as(f64, v) - mean;
        var_sum += diff * diff;
    }
    const variance = var_sum / @as(f64, @floatFromInt(n));
    const inv_std: f32 = @floatCast(1.0 / @sqrt(variance + @as(f64, eps)));
    const mean_f32: f32 = @floatCast(mean);

    if (weight != null and bias != null) {
        const w = weight.?;
        const b = bias.?;
        for (0..n) |i| {
            out[i] = (x[i] - mean_f32) * inv_std * w.get(i) + b.get(i);
        }
    } else {
        for (0..n) |i| {
            out[i] = (x[i] - mean_f32) * inv_std;
        }
    }
}

/// Pocket-TTS `mlp._rms_norm`: uses `var(dim=-1, unbiased=True) + eps` (NOT mean(x^2)).
fn pocketRmsNormF32(out: []f32, x: []const f32, alpha: F32View, eps: f32) void {
    const n = x.len;
    var sum: f64 = 0.0;
    for (x) |v| sum += @as(f64, v);
    const mean: f64 = sum / @as(f64, @floatFromInt(n));

    var var_sum: f64 = 0.0;
    for (x) |v| {
        const diff = @as(f64, v) - mean;
        var_sum += diff * diff;
    }
    const variance = var_sum / @as(f64, @floatFromInt(n - 1));
    const inv_std: f32 = @floatCast(1.0 / @sqrt(variance + @as(f64, eps)));

    for (0..n) |i| {
        out[i] = x[i] * (alpha.get(i) * inv_std);
    }
}

inline fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn geluTanhF32(x: f32) f32 {
    const k: f32 = 0.7978845608028654; // sqrt(2 / pi)
    const inner = k * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std.math.tanh(inner));
}

/// Comptime RoPE inverse frequencies for HEAD_DIM=64, max_period=10000.0.
const ROPE_FREQS: [HEAD_DIM / 2]f32 = blk: {
    @setEvalBranchQuota(5000);
    var freqs: [HEAD_DIM / 2]f32 = undefined;
    const scale: f64 = -@log(@as(f64, ROPE_MAX_PERIOD)) * 2.0 / @as(f64, HEAD_DIM);
    for (0..HEAD_DIM / 2) |i| {
        freqs[i] = @floatCast(@exp(@as(f64, @floatFromInt(i)) * scale));
    }
    break :blk freqs;
};

/// Interleaved RoPE in-place on `vec[0..NUM_HEADS * HEAD_DIM]` at position `pos`.
fn applyRopeInPlace(vec: []f32, pos: usize) void {
    const pos_f: f32 = @floatFromInt(pos);
    var cos_tab: [HEAD_DIM / 2]f32 = undefined;
    var sin_tab: [HEAD_DIM / 2]f32 = undefined;
    for (0..HEAD_DIM / 2) |i| {
        const angle = pos_f * ROPE_FREQS[i];
        cos_tab[i] = @cos(angle);
        sin_tab[i] = @sin(angle);
    }

    for (0..NUM_HEADS) |h| {
        const base = h * HEAD_DIM;
        for (0..HEAD_DIM / 2) |i| {
            const r = vec[base + 2 * i];
            const im = vec[base + 2 * i + 1];
            const c = cos_tab[i];
            const s = sin_tab[i];
            vec[base + 2 * i] = r * c - im * s;
            vec[base + 2 * i + 1] = r * s + im * c;
        }
    }
}

// ============================================================================
// Model Weights & KV Cache
// ============================================================================

pub const TransformerLayerWeights = struct {
    norm1_w: F32View,
    norm1_b: F32View,
    in_proj_w: F32View, // [3072, 1024]
    out_proj_w: F32View, // [1024, 1024]
    norm2_w: F32View,
    norm2_b: F32View,
    linear1_w: F32View, // [4096, 1024]
    linear2_w: F32View, // [1024, 4096]
};

pub const TimeEmbedWeights = struct {
    freqs: F32View, // [128]
    mlp0_w: F32View, // [512, 256]
    mlp0_b: F32View, // [512]
    mlp2_w: F32View, // [512, 512]
    mlp2_b: F32View, // [512]
    rms_alpha: F32View, // [512]
};

pub const FlowResBlockWeights = struct {
    in_ln_w: F32View, // [512]
    in_ln_b: F32View, // [512]
    mlp0_w: F32View, // [512, 512]
    mlp0_b: F32View, // [512]
    mlp2_w: F32View, // [512, 512]
    mlp2_b: F32View, // [512]
    adaln_w: F32View, // [1536, 512]
    adaln_b: F32View, // [1536]
};

pub const FlowNetWeights = struct {
    time_embed: [2]TimeEmbedWeights,
    cond_embed_w: F32View, // [512, 1024]
    cond_embed_b: F32View, // [512]
    input_proj_w: F32View, // [512, 32]
    input_proj_b: F32View, // [512]
    res_blocks: [FLOW_DEPTH]FlowResBlockWeights,
    final_adaln_w: F32View, // [1024, 512]
    final_adaln_b: F32View, // [1024]
    final_linear_w: F32View, // [32, 512]
    final_linear_b: F32View, // [32]
};

pub const KvCache = struct {
    allocator: std.mem.Allocator,
    max_seq: usize,
    seq_len: usize = 0,
    // Layout: [NUM_LAYERS, max_seq, D_MODEL]
    k: []f32,
    v: []f32,

    pub fn init(allocator: std.mem.Allocator, max_seq: usize) !KvCache {
        const total = NUM_LAYERS * max_seq * D_MODEL;
        const k = try allocator.alloc(f32, total);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, total);
        return .{
            .allocator = allocator,
            .max_seq = max_seq,
            .seq_len = 0,
            .k = k,
            .v = v,
        };
    }

    pub fn deinit(self: *KvCache) void {
        self.allocator.free(self.k);
        self.allocator.free(self.v);
    }

    pub fn reset(self: *KvCache) void {
        self.seq_len = 0;
    }

    inline fn layerOffset(self: *const KvCache, layer: usize) usize {
        return layer * self.max_seq * D_MODEL;
    }
};

pub const FlowLmModel = struct {
    allocator: std.mem.Allocator,
    sf: safetensors.SafetensorsFile,
    owned_f32_bufs: std.ArrayList([]f32),

    vocab_size: usize, // conditioner.embed rows - 1 (dynamic for fine-tuning)
    bos_before_voice: ?F32View, // [1024]
    bos_emb: F32View, // [32]
    emb_mean: F32View, // [32]
    emb_std: F32View, // [32]
    speaker_proj_w: F32View, // [1024, 32]
    embed_w: F32View, // [vocab_size + 1, 1024]
    input_linear_w: F32View, // [1024, 32]
    out_norm_w: F32View, // [1024]
    out_norm_b: F32View, // [1024]
    out_eos_w: F32View, // [1, 1024]
    out_eos_b: F32View, // [1]

    layers: [NUM_LAYERS]TransformerLayerWeights,
    flow_net: FlowNetWeights,

    pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, safetensors_path: []const u8) !FlowLmModel {
        var sf = try safetensors.SafetensorsFile.open(allocator, io, safetensors_path);
        errdefer sf.deinit();
        var owned_bufs: std.ArrayList([]f32) = .empty;
        errdefer {
            for (owned_bufs.items) |b| allocator.free(b);
            owned_bufs.deinit(allocator);
        }

        const embed_info = sf.tensors.get("flow_lm.conditioner.embed.weight") orelse return error.MissingTensor;
        if (embed_info.n_dims != 2 or embed_info.dims[1] != D_MODEL) return error.UnexpectedTensorShape;
        const embed_rows = embed_info.dims[0];
        if (embed_rows < 2) return error.UnexpectedTensorShape;

        const bos_before_voice: ?F32View = if (sf.tensors.get("flow_lm.bos_before_voice") != null)
            try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.bos_before_voice", D_MODEL)
        else
            null;

        var layers: [NUM_LAYERS]TransformerLayerWeights = undefined;
        var name_buf: [128]u8 = undefined;
        for (0..NUM_LAYERS) |l| {
            layers[l] = .{
                .norm1_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.transformer.layers.{d}.norm1.weight", .{l}), D_MODEL),
                .norm1_b = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.transformer.layers.{d}.norm1.bias", .{l}), D_MODEL),
                .in_proj_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.transformer.layers.{d}.self_attn.in_proj.weight", .{l}), 3 * D_MODEL * D_MODEL),
                .out_proj_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.transformer.layers.{d}.self_attn.out_proj.weight", .{l}), D_MODEL * D_MODEL),
                .norm2_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.transformer.layers.{d}.norm2.weight", .{l}), D_MODEL),
                .norm2_b = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.transformer.layers.{d}.norm2.bias", .{l}), D_MODEL),
                .linear1_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.transformer.layers.{d}.linear1.weight", .{l}), FF_DIM * D_MODEL),
                .linear2_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.transformer.layers.{d}.linear2.weight", .{l}), D_MODEL * FF_DIM),
            };
        }

        var time_embed: [2]TimeEmbedWeights = undefined;
        for (0..2) |ti| {
            time_embed[ti] = .{
                .freqs = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.time_embed.{d}.freqs", .{ti}), FREQ_HALF),
                .mlp0_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.time_embed.{d}.mlp.0.weight", .{ti}), FLOW_DIM * FREQ_DIM),
                .mlp0_b = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.time_embed.{d}.mlp.0.bias", .{ti}), FLOW_DIM),
                .mlp2_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.time_embed.{d}.mlp.2.weight", .{ti}), FLOW_DIM * FLOW_DIM),
                .mlp2_b = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.time_embed.{d}.mlp.2.bias", .{ti}), FLOW_DIM),
                .rms_alpha = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.time_embed.{d}.mlp.3.alpha", .{ti}), FLOW_DIM),
            };
        }

        var res_blocks: [FLOW_DEPTH]FlowResBlockWeights = undefined;
        for (0..FLOW_DEPTH) |bi| {
            res_blocks[bi] = .{
                .in_ln_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.res_blocks.{d}.in_ln.weight", .{bi}), FLOW_DIM),
                .in_ln_b = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.res_blocks.{d}.in_ln.bias", .{bi}), FLOW_DIM),
                .mlp0_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.res_blocks.{d}.mlp.0.weight", .{bi}), FLOW_DIM * FLOW_DIM),
                .mlp0_b = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.res_blocks.{d}.mlp.0.bias", .{bi}), FLOW_DIM),
                .mlp2_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.res_blocks.{d}.mlp.2.weight", .{bi}), FLOW_DIM * FLOW_DIM),
                .mlp2_b = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.res_blocks.{d}.mlp.2.bias", .{bi}), FLOW_DIM),
                .adaln_w = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.res_blocks.{d}.adaLN_modulation.1.weight", .{bi}), 3 * FLOW_DIM * FLOW_DIM),
                .adaln_b = try getF32Tensor(allocator, &owned_bufs, &sf, try std.fmt.bufPrint(&name_buf, "flow_lm.flow_net.res_blocks.{d}.adaLN_modulation.1.bias", .{bi}), 3 * FLOW_DIM),
            };
        }

        return .{
            .allocator = allocator,
            .sf = sf,
            .owned_f32_bufs = owned_bufs,
            .vocab_size = embed_rows - 1,
            .bos_before_voice = bos_before_voice,
            .bos_emb = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.bos_emb", LATENT_DIM),
            .emb_mean = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.emb_mean", LATENT_DIM),
            .emb_std = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.emb_std", LATENT_DIM),
            .speaker_proj_w = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.speaker_proj_weight", D_MODEL * LATENT_DIM),
            .embed_w = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.conditioner.embed.weight", embed_rows * D_MODEL),
            .input_linear_w = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.input_linear.weight", D_MODEL * LATENT_DIM),
            .out_norm_w = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.out_norm.weight", D_MODEL),
            .out_norm_b = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.out_norm.bias", D_MODEL),
            .out_eos_w = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.out_eos.weight", D_MODEL),
            .out_eos_b = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.out_eos.bias", 1),
            .layers = layers,
            .flow_net = .{
                .time_embed = time_embed,
                .cond_embed_w = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.flow_net.cond_embed.weight", FLOW_DIM * D_MODEL),
                .cond_embed_b = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.flow_net.cond_embed.bias", FLOW_DIM),
                .input_proj_w = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.flow_net.input_proj.weight", FLOW_DIM * LATENT_DIM),
                .input_proj_b = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.flow_net.input_proj.bias", FLOW_DIM),
                .res_blocks = res_blocks,
                .final_adaln_w = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight", 2 * FLOW_DIM * FLOW_DIM),
                .final_adaln_b = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.flow_net.final_layer.adaLN_modulation.1.bias", 2 * FLOW_DIM),
                .final_linear_w = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.flow_net.final_layer.linear.weight", LATENT_DIM * FLOW_DIM),
                .final_linear_b = try getF32Tensor(allocator, &owned_bufs, &sf, "flow_lm.flow_net.final_layer.linear.bias", LATENT_DIM),
            },
        };
    }

    pub fn deinit(self: *FlowLmModel) void {
        for (self.owned_f32_bufs.items) |b| self.allocator.free(b);
        self.owned_f32_bufs.deinit(self.allocator);
        self.sf.deinit();
    }

    /// Runs a single token embedding `x[0..D_MODEL]` through all 24 transformer layers,
    /// updating `kv` at `pos = kv.seq_len`, and increments `kv.seq_len` by 1.
    /// Result is written in-place to `x` (before `out_norm`).
    pub fn forwardToken(self: *const FlowLmModel, x: *[D_MODEL]f32, kv: *KvCache, scores_buf: []f32) !void {
        const pos = kv.seq_len;
        if (pos >= kv.max_seq) return error.KvCacheOverflow;
        std.debug.assert(scores_buf.len >= pos + 1);

        var x_norm: [D_MODEL]f32 = undefined;
        var qkv: [3 * D_MODEL]f32 = undefined;
        var attn_concat: [D_MODEL]f32 = undefined;
        var attn_out: [D_MODEL]f32 = undefined;
        var ff_mid: [FF_DIM]f32 = undefined;
        var ff_out: [D_MODEL]f32 = undefined;

        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, HEAD_DIM));
        const total_k = pos + 1;

        for (0..NUM_LAYERS) |l| {
            const lw = &self.layers[l];

            // 1. Self-Attention block (Pre-LN)
            layerNormF32(&x_norm, x, lw.norm1_w, lw.norm1_b, 1e-5);
            linearF32(&qkv, &x_norm, lw.in_proj_w, null, 3 * D_MODEL, D_MODEL);

            const q = qkv[0..D_MODEL];
            const k = qkv[D_MODEL .. 2 * D_MODEL];
            const v = qkv[2 * D_MODEL .. 3 * D_MODEL];

            applyRopeInPlace(q, pos);
            applyRopeInPlace(k, pos);

            // Append K, V to cache
            const l_off = kv.layerOffset(l);
            const k_dst = kv.k[l_off + pos * D_MODEL .. l_off + (pos + 1) * D_MODEL];
            const v_dst = kv.v[l_off + pos * D_MODEL .. l_off + (pos + 1) * D_MODEL];
            @memcpy(k_dst, k);
            @memcpy(v_dst, v);

            // Causal multi-head attention
            for (0..NUM_HEADS) |h| {
                const h_off = h * HEAD_DIM;
                const q_h = q[h_off .. h_off + HEAD_DIM];

                var max_s: f32 = -std.math.inf(f32);
                for (0..total_k) |t| {
                    const k_t = kv.k[l_off + t * D_MODEL + h_off .. l_off + t * D_MODEL + h_off + HEAD_DIM];
                    const s = dotF32(q_h.ptr, k_t.ptr, HEAD_DIM) * inv_sqrt_d;
                    scores_buf[t] = s;
                    if (s > max_s) max_s = s;
                }

                var sum_exp: f32 = 0.0;
                for (0..total_k) |t| {
                    const e = @exp(scores_buf[t] - max_s);
                    scores_buf[t] = e;
                    sum_exp += e;
                }
                const inv_sum = 1.0 / sum_exp;

                const out_h = attn_concat[h_off .. h_off + HEAD_DIM];
                @memset(out_h, 0.0);
                for (0..total_k) |t| {
                    const w_t = scores_buf[t] * inv_sum;
                    const v_t = kv.v[l_off + t * D_MODEL + h_off .. l_off + t * D_MODEL + h_off + HEAD_DIM];
                    const w_v: V8 = @splat(w_t);
                    var d: usize = 0;
                    while (d < HEAD_DIM) : (d += 8) {
                        const cur: V8 = out_h[d..][0..8].*;
                        const vv: V8 = v_t[d..][0..8].*;
                        out_h[d..][0..8].* = @mulAdd(V8, w_v, vv, cur);
                    }
                }
            }

            linearF32(&attn_out, &attn_concat, lw.out_proj_w, null, D_MODEL, D_MODEL);
            for (0..D_MODEL) |i| x[i] += attn_out[i];

            // 2. Feed-Forward block (Pre-LN + GELU tanh)
            layerNormF32(&x_norm, x, lw.norm2_w, lw.norm2_b, 1e-5);
            linearF32(&ff_mid, &x_norm, lw.linear1_w, null, FF_DIM, D_MODEL);
            for (&ff_mid) |*v_ff| v_ff.* = geluTanhF32(v_ff.*);
            linearF32(&ff_out, &ff_mid, lw.linear2_w, null, D_MODEL, FF_DIM);
            for (0..D_MODEL) |i| x[i] += ff_out[i];
        }

        kv.seq_len += 1;
    }

    /// Evaluates `flow_net(cond, s, t, x_t) -> v_t[32]`.
    pub fn forwardFlowNet(
        self: *const FlowLmModel,
        cond: *const [D_MODEL]f32,
        s_val: f32,
        t_val: f32,
        x_in: *const [LATENT_DIM]f32,
        out: *[LATENT_DIM]f32,
    ) void {
        const fnw = &self.flow_net;

        var x: [FLOW_DIM]f32 = undefined;
        linearF32(&x, x_in, fnw.input_proj_w, fnw.input_proj_b, FLOW_DIM, LATENT_DIM);

        var y: [FLOW_DIM]f32 = undefined;
        linearF32(&y, cond, fnw.cond_embed_w, fnw.cond_embed_b, FLOW_DIM, D_MODEL);

        // Two time embeddings (s, t), averaged and added to y
        const ts = [2]f32{ s_val, t_val };
        var t_freq: [FREQ_DIM]f32 = undefined;
        var t_h0: [FLOW_DIM]f32 = undefined;
        var t_h1: [FLOW_DIM]f32 = undefined;
        var t_norm: [FLOW_DIM]f32 = undefined;

        for (0..2) |ti| {
            const te = &fnw.time_embed[ti];
            for (0..FREQ_HALF) |i| {
                const arg = ts[ti] * te.freqs.get(i);
                t_freq[i] = @cos(arg);
                t_freq[FREQ_HALF + i] = @sin(arg);
            }
            linearF32(&t_h0, &t_freq, te.mlp0_w, te.mlp0_b, FLOW_DIM, FREQ_DIM);
            for (&t_h0) |*v| v.* = siluF32(v.*);
            linearF32(&t_h1, &t_h0, te.mlp2_w, te.mlp2_b, FLOW_DIM, FLOW_DIM);
            pocketRmsNormF32(&t_norm, &t_h1, te.rms_alpha, 1e-5);
            for (0..FLOW_DIM) |i| y[i] += 0.5 * t_norm[i];
        }

        // Precompute SiLU(y) once since y is constant across res_blocks and final_layer
        var y_silu: [FLOW_DIM]f32 = undefined;
        for (0..FLOW_DIM) |i| y_silu[i] = siluF32(y[i]);

        var mod3: [3 * FLOW_DIM]f32 = undefined;
        var h: [FLOW_DIM]f32 = undefined;
        var mlp_mid: [FLOW_DIM]f32 = undefined;
        var mlp_out: [FLOW_DIM]f32 = undefined;

        for (0..FLOW_DEPTH) |bi| {
            const rb = &fnw.res_blocks[bi];
            linearF32(&mod3, &y_silu, rb.adaln_w, rb.adaln_b, 3 * FLOW_DIM, FLOW_DIM);
            const shift = mod3[0..FLOW_DIM];
            const scale = mod3[FLOW_DIM .. 2 * FLOW_DIM];
            const gate = mod3[2 * FLOW_DIM .. 3 * FLOW_DIM];

            layerNormF32(&h, &x, rb.in_ln_w, rb.in_ln_b, 1e-6);
            for (0..FLOW_DIM) |i| h[i] = h[i] * (1.0 + scale[i]) + shift[i];

            linearF32(&mlp_mid, &h, rb.mlp0_w, rb.mlp0_b, FLOW_DIM, FLOW_DIM);
            for (&mlp_mid) |*v| v.* = siluF32(v.*);
            linearF32(&mlp_out, &mlp_mid, rb.mlp2_w, rb.mlp2_b, FLOW_DIM, FLOW_DIM);

            for (0..FLOW_DIM) |i| x[i] += gate[i] * mlp_out[i];
        }

        // FinalLayer
        var mod2: [2 * FLOW_DIM]f32 = undefined;
        linearF32(&mod2, &y_silu, fnw.final_adaln_w, fnw.final_adaln_b, 2 * FLOW_DIM, FLOW_DIM);
        const f_shift = mod2[0..FLOW_DIM];
        const f_scale = mod2[FLOW_DIM .. 2 * FLOW_DIM];

        layerNormF32(&h, &x, null, null, 1e-6);
        for (0..FLOW_DIM) |i| h[i] = h[i] * (1.0 + f_scale[i]) + f_shift[i];
        linearF32(out, &h, fnw.final_linear_w, fnw.final_linear_b, LATENT_DIM, FLOW_DIM);
    }

    /// LSD multi-step decode: starts from `noise[32]` and integrates `lsd_steps` steps.
    pub fn lsdDecode(
        self: *const FlowLmModel,
        cond: *const [D_MODEL]f32,
        noise: *const [LATENT_DIM]f32,
        lsd_steps: usize,
        out: *[LATENT_DIM]f32,
    ) void {
        std.debug.assert(lsd_steps >= 1);
        out.* = noise.*;
        var flow_dir: [LATENT_DIM]f32 = undefined;
        const steps_f: f32 = @floatFromInt(lsd_steps);
        const inv_steps: f32 = 1.0 / steps_f;

        for (0..lsd_steps) |i| {
            const s_val: f32 = @as(f32, @floatFromInt(i)) * inv_steps;
            const t_val: f32 = @as(f32, @floatFromInt(i + 1)) * inv_steps;
            self.forwardFlowNet(cond, s_val, t_val, out, &flow_dir);
            for (0..LATENT_DIM) |d| out[d] += flow_dir[d] * inv_steps;
        }
    }

    /// Prefill voice conditioning: `[bos_before_voice?, voice_latents @ speaker_proj_w^T]`.
    pub fn prefillVoice(
        self: *const FlowLmModel,
        voice_latents: []const f32,
        voice_frames: usize,
        kv: *KvCache,
        scores_buf: []f32,
    ) !void {
        std.debug.assert(voice_latents.len >= voice_frames * LATENT_DIM);
        var x: [D_MODEL]f32 = undefined;

        if (self.bos_before_voice) |bos| {
            for (0..D_MODEL) |i| x[i] = bos.get(i);
            try self.forwardToken(&x, kv, scores_buf);
        }

        for (0..voice_frames) |f| {
            const frame = voice_latents[f * LATENT_DIM .. (f + 1) * LATENT_DIM];
            linearF32(&x, frame, self.speaker_proj_w, null, D_MODEL, LATENT_DIM);
            try self.forwardToken(&x, kv, scores_buf);
        }
    }

    /// Prefill text tokens via `conditioner.embed.weight`.
    pub fn prefillText(
        self: *const FlowLmModel,
        text_tokens: []const u32,
        kv: *KvCache,
        scores_buf: []f32,
    ) !void {
        var x: [D_MODEL]f32 = undefined;
        for (text_tokens) |tok| {
            const idx: usize = if (tok <= self.vocab_size) @intCast(tok) else self.vocab_size;
            const row = self.embed_w.row(idx, D_MODEL);
            for (0..D_MODEL) |i| x[i] = row[i];
            try self.forwardToken(&x, kv, scores_buf);
        }
    }

    pub const DecodeStepResult = struct {
        latent: [LATENT_DIM]f32,
        eos_logit: f32,
    };

    /// Single autoregressive decode step given `input_latent` (or `bos_emb` on step 0) and `noise`.
    pub fn decodeStep(
        self: *const FlowLmModel,
        input_latent: *const [LATENT_DIM]f32,
        noise: *const [LATENT_DIM]f32,
        lsd_steps: usize,
        kv: *KvCache,
        scores_buf: []f32,
    ) !DecodeStepResult {
        var x: [D_MODEL]f32 = undefined;
        linearF32(&x, input_latent, self.input_linear_w, null, D_MODEL, LATENT_DIM);
        try self.forwardToken(&x, kv, scores_buf);

        var h: [D_MODEL]f32 = undefined;
        layerNormF32(&h, &x, self.out_norm_w, self.out_norm_b, 1e-5);

        const eos_logit = dotF32(self.out_eos_w.ptr, &h, D_MODEL) + self.out_eos_b.get(0);

        var next_latent: [LATENT_DIM]f32 = undefined;
        self.lsdDecode(&h, noise, lsd_steps, &next_latent);

        return .{
            .latent = next_latent,
            .eos_logit = eos_logit,
        };
    }

    /// End-to-end latent generation: prefills voice + text, runs autoregressive FlowLM + LSD,
    /// and returns denormalized `[T_gen, 32]` latents (`latent * emb_std + emb_mean`).
    pub fn generateLatents(
        self: *const FlowLmModel,
        allocator: std.mem.Allocator,
        voice_latents: []const f32,
        voice_frames: usize,
        text_tokens: []const u32,
        temp: f32,
        max_frames: usize,
        seed: u64,
    ) ![]f32 {
        const bos_extra: usize = if (self.bos_before_voice != null) 1 else 0;
        const max_seq = bos_extra + voice_frames + text_tokens.len + max_frames + 1;

        var kv = try KvCache.init(allocator, max_seq);
        defer kv.deinit();

        const scores_buf = try allocator.alloc(f32, max_seq);
        defer allocator.free(scores_buf);

        try self.prefillVoice(voice_latents, voice_frames, &kv, scores_buf);
        try self.prefillText(text_tokens, &kv, scores_buf);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const noise_std: f32 = @sqrt(@max(temp, 0.0));
        const eos_threshold: f32 = -4.0;

        var out: std.ArrayList(f32) = .empty;
        errdefer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, max_frames * LATENT_DIM);

        var cur_input: [LATENT_DIM]f32 = undefined;
        for (0..LATENT_DIM) |d| cur_input[d] = self.bos_emb.get(d);

        var noise: [LATENT_DIM]f32 = undefined;
        for (0..max_frames) |_| {
            for (0..LATENT_DIM) |d| {
                noise[d] = if (noise_std > 0.0) @floatCast(rng.floatNorm(f64) * @as(f64, noise_std)) else 0.0;
            }

            const step = try self.decodeStep(&cur_input, &noise, 1, &kv, scores_buf);

            // Denormalize and store
            for (0..LATENT_DIM) |d| {
                const denorm = step.latent[d] * self.emb_std.get(d) + self.emb_mean.get(d);
                try out.append(allocator, denorm);
            }

            cur_input = step.latent;
            if (step.eos_logit > eos_threshold) break;
        }

        return try out.toOwnedSlice(allocator);
    }
};

// ============================================================================
// Tests (Smoke + Parity against Python Pocket-TTS reference)
// ============================================================================

fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

test "pocket_tts FlowLM smoke + parity against Python reference" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const model_path = "/var/folders/_y/w32ykyg53_d0kw28dq82k8g40000gn/T/z_infer_target/tts-eval-py/models/pocket-ipa/model.safetensors";
    const tok_path = "/var/folders/_y/w32ykyg53_d0kw28dq82k8g40000gn/T/z_infer_target/tts-eval-py/models/pocket-ipa/tokenizer.json";
    const fixture_path = "/var/folders/_y/w32ykyg53_d0kw28dq82k8g40000gn/T/z_infer_target/w13-fixtures/flow_parity.safetensors";

    // Skip gracefully if model file is not present
    const check = std.Io.Dir.cwd().openFile(io, model_path, .{ .mode = .read_only }) catch return;
    check.close(io);

    // 1. Tokenizer load + encode
    var tok = try UnigramTokenizer.initFromFile(allocator, io, tok_path);
    defer tok.deinit();
    try std.testing.expectEqual(@as(usize, 4000), tok.vocabSize());

    const ids = try tok.encode(allocator, "hello world");
    defer allocator.free(ids);
    try std.testing.expect(ids.len > 0);

    // 2. Load FlowLMModel (271 tensors)
    var model = try FlowLmModel.loadFromFile(allocator, io, model_path);
    defer model.deinit();
    try std.testing.expectEqual(@as(usize, 4000), model.vocab_size);

    // 3. Parity test against Python fixture if available
    if (safetensors.SafetensorsFile.open(allocator, io, fixture_path)) |*fix_sf_val| {
        var fix_sf = fix_sf_val.*;
        defer fix_sf.deinit();
        var tmp_bufs: std.ArrayList([]f32) = .empty;
        defer {
            for (tmp_bufs.items) |b| allocator.free(b);
            tmp_bufs.deinit(allocator);
        }

        const voice_t = try getF32Tensor(allocator, &tmp_bufs, &fix_sf, "voice_latents", null);
        const voice_frames = voice_t.len / LATENT_DIM;
        const voice_slice = try allocator.alloc(f32, voice_t.len);
        defer allocator.free(voice_slice);
        for (0..voice_t.len) |i| voice_slice[i] = voice_t.get(i);

        const tok_info = fix_sf.tensors.get("text_tokens") orelse return error.MissingTensor;
        const n_toks = try tok_info.numElements();
        const text_tokens = try allocator.alloc(u32, n_toks);
        defer allocator.free(text_tokens);
        const tok_i64: [*]align(1) const i64 = @ptrCast(tok_info.data.ptr);
        for (0..n_toks) |i| text_tokens[i] = @intCast(tok_i64[i]);

        const noise_t = try getF32Tensor(allocator, &tmp_bufs, &fix_sf, "noise", LATENT_DIM);
        var noise: [LATENT_DIM]f32 = undefined;
        for (0..LATENT_DIM) |i| noise[i] = noise_t.get(i);

        const ref_cond_t = try getF32Tensor(allocator, &tmp_bufs, &fix_sf, "ref_cond", D_MODEL);
        const ref_latent_t = try getF32Tensor(allocator, &tmp_bufs, &fix_sf, "ref_latent", LATENT_DIM);
        const ref_eos_t = try getF32Tensor(allocator, &tmp_bufs, &fix_sf, "ref_eos", 1);

        var ref_cond: [D_MODEL]f32 = undefined;
        for (0..D_MODEL) |i| ref_cond[i] = ref_cond_t.get(i);
        var ref_latent: [LATENT_DIM]f32 = undefined;
        for (0..LATENT_DIM) |i| ref_latent[i] = ref_latent_t.get(i);

        const max_seq = 1 + voice_frames + n_toks + 4;
        var kv = try KvCache.init(allocator, max_seq);
        defer kv.deinit();
        const scores_buf = try allocator.alloc(f32, max_seq);
        defer allocator.free(scores_buf);

        try model.prefillVoice(voice_slice, voice_frames, &kv, scores_buf);
        try model.prefillText(text_tokens, &kv, scores_buf);

        var bos_in: [LATENT_DIM]f32 = undefined;
        for (0..LATENT_DIM) |d| bos_in[d] = model.bos_emb.get(d);

        // Timed 1-step decode
        const t0 = std.Io.Clock.awake.now(io);
        var x: [D_MODEL]f32 = undefined;
        linearF32(&x, &bos_in, model.input_linear_w, null, D_MODEL, LATENT_DIM);
        try model.forwardToken(&x, &kv, scores_buf);
        var h: [D_MODEL]f32 = undefined;
        layerNormF32(&h, &x, model.out_norm_w, model.out_norm_b, 1e-5);
        const eos_logit = dotF32(model.out_eos_w.ptr, &h, D_MODEL) + model.out_eos_b.get(0);
        var out_latent: [LATENT_DIM]f32 = undefined;
        model.lsdDecode(&h, &noise, 1, &out_latent);
        const t1 = std.Io.Clock.awake.now(io);
        const elapsed_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

        const cos_cond = cosineSimilarity(&h, &ref_cond);
        const cos_latent = cosineSimilarity(&out_latent, &ref_latent);
        const eos_diff = @abs(eos_logit - ref_eos_t.get(0));

        std.debug.print(
            "\n[pocket_tts parity] cos_cond={d:.6}, cos_latent={d:.6}, eos_zig={d:.4}, eos_ref={d:.4}, eos_diff={d:.6}, 1-step={d:.2} ms\n",
            .{ cos_cond, cos_latent, eos_logit, ref_eos_t.get(0), eos_diff, elapsed_ms },
        );

        try std.testing.expect(cos_cond >= 0.999);
        try std.testing.expect(cos_latent >= 0.999);
        try std.testing.expect(eos_diff < 1e-2);
    } else |_| {
        // Fallback smoke test without fixture
        const voice_zeros: [2 * LATENT_DIM]f32 = @splat(0.0);
        const latents = try model.generateLatents(allocator, &voice_zeros, 2, ids, 0.3, 2, 42);
        defer allocator.free(latents);
        try std.testing.expect(latents.len >= LATENT_DIM);
        var non_zero = false;
        for (latents) |v| {
            try std.testing.expect(std.math.isFinite(v));
            if (v != 0.0) non_zero = true;
        }
        try std.testing.expect(non_zero);
    }
}

test "UnigramTokenizer byte_fallback parity on RU-literary-01" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Synthetic test (always runs, no external files required)
    {
        const synthetic_json =
            \\{"model":{"type":"Unigram","unk_id":0,"byte_fallback":true,"vocab":[
            \\["<unk>",0.0],["<0xCB>",0.0],["<0x88>",0.0],["\u2581a",-1.0],["b",-1.0]
            \\]}}
        ;
        var tok = try UnigramTokenizer.initFromSlice(allocator, synthetic_json);
        defer tok.deinit();
        const ids = try tok.encode(allocator, "aˈb");
        defer allocator.free(ids);
        try std.testing.expectEqualSlices(u32, &[_]u32{ 3, 1, 2, 4 }, ids);
    }

    // 2. Real pocket-ipa tokenizer.json 125-token 1-to-1 parity check on RU-literary-01
    const tok_path = "/var/folders/_y/w32ykyg53_d0kw28dq82k8g40000gn/T/z_infer_target/tts-eval-py/models/pocket-ipa/tokenizer.json";
    const check = std.Io.Dir.cwd().openFile(io, tok_path, .{ .mode = .read_only }) catch return;
    check.close(io);

    var tok = try UnigramTokenizer.initFromFile(allocator, io, tok_path);
    defer tok.deinit();
    try std.testing.expect(tok.byte_fallback);

    const text = "ʌsʲˈennʲij vʲˈetʲir tʲˈixʌ ʃurʃˈɑɭ ʌpˈɑfʃyj ɭʲistvˈoj unʌsʲˈɑ pʌsɭʲˈednʲijɪ tʲˈɵpɭyjɪ vʌspʌmʲinˈɑnʲija ˈo mʲinˈufʃym ɭʲˈetʲi";
    const ids = try tok.encode(allocator, text);
    defer allocator.free(ids);

    const expected = [_]u32{
        1196, 3990, 207,  140,  974,  263,  3990, 265,  335,  1160, 3990, 207,  140,  277,  270,
        3990, 265,  339,  399,  3990, 207,  140,  265,  559,  622,  260,  732,  339,  666,  207,
        140,  351,  205,  177,  1120, 207,  140,  351,  433,  666,  1086, 335,  260,  205,  177,
        3990, 265,  525,  442,  207,  140,  289,  335,  741,  622,  284,  3990, 207,  140,  351,
        2901, 284,  205,  177,  3990, 207,  140,  277,  302,  263,  3990, 265,  1137, 399,  3990,
        207,  140,  205,  185,  372,  205,  177,  1086, 1137, 1160, 622,  284,  372,  622,  282,
        3990, 265,  263,  207,  140,  351,  263,  3990, 265,  314,  260,  207,  140,  289,  338,
        3990, 265,  263,  207,  140,  271,  433,  666,  1086, 282,  260,  205,  177,  3990, 207,
        140,  277,  270,  3990, 265,
    };
    try std.testing.expectEqual(@as(usize, 125), ids.len);
    try std.testing.expectEqualSlices(u32, &expected, ids);
}
