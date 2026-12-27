//! Pure-Zig `PaniniCtxModel` (`panini-ctx-v1`) GGUF v3 Contextual Candidate Ranker (Wave 17 Track W17-D).
//!
//! 100% pure-Zig 0.17.1 (0 C/C++, 0 Python, 0 inline asm, 0 dependencies on `ashtadhyaya`).
//! Exact mathematical parity with `ashtadhyaya/src/ml/ctx_rank.zig` and `sanskrit-ml-pipeline/ctx_model.py`:
//!   - Tokenization (`tokenizeWord`): raw sanitized SLP1 bytes (`32..126` -> byte, else `UNK_ID = 3`),
//!     truncated to `max_word_len`; empty string `""` -> `[UNK_ID]`; masked word -> `[MASK_ID = 7]`.
//!   - `word_enc`: `tok_emb` -> `word_layers` Pre-RMSNorm RoPE-NeoX MHSA + SwiGLU FFN ->
//!     `word_enc.norm` -> mean-pool -> `h_word[t]` (packed as 1 ragged batch in `rankVerse`).
//!   - `verse_enc`: `h_word[0..T]` -> `verse_layers` Pre-RMSNorm RoPE-NeoX MHSA + SwiGLU FFN ->
//!     `verse_enc.norm` -> `c[t]`.
//!   - Candidate scorer:
//!       `e_op = sum_{s=0..15} slot_emb[SLOT_OFFSETS[s] + op_slots[s]]`
//!       `e_lem = mean_pool(tok_emb(lemma_bytes))`
//!       `u = RMSNorm(e_op + e_lem, cand_norm.weight, rms_eps)`
//!       `logit(t, k) = dot(ctx_proj(c[t]), u) / sqrt(d_model) + dot(cand_bias, u)`

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const common = @import("panini_common.zig");

const Allocator = std.mem.Allocator;
const BlockQ8_0 = common.BlockQ8_0;

pub const SCHEMA_VERSION: []const u8 = common.SCHEMA_VERSION_CTX;
pub const MASK_ID: u8 = common.MASK_ID;
pub const NUM_SLOTS: usize = common.NUM_SLOTS;
pub const SLOT_VOCAB_SIZES = common.SLOT_VOCAB_SIZES;
pub const SLOT_OFFSETS = common.SLOT_OFFSETS;
pub const SLOT_VOCAB_TOTAL: usize = common.SLOT_VOCAB_TOTAL;
pub const MAX_WORD_LAYERS: usize = 16;
pub const MAX_VERSE_LAYERS: usize = 16;

pub const RankError = Allocator.Error || error{
    InvalidInput,
    InvalidSlotValue,
};

pub const CtxConfig = struct {
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
    d_ff: usize,
    word_layers: usize,
    verse_layers: usize,
    max_words: usize,
    max_word_len: usize,
    vocab_size: usize,
    num_slots: usize,
    slot_vocab_total: usize,
    rope_theta: f32,
    rms_eps: f32,
    file_type: u32,
};

pub const CandidateInput = struct {
    lemma: []const u8,
    op_slots: [NUM_SLOTS]u8,
};

pub const PositionQuery = struct {
    pos: usize,
    candidates: []const CandidateInput,
};

pub const VerseBatchItem = struct {
    verse_words: []const []const u8,
    queries: []const PositionQuery,
    mask_pos: ?usize = null,
};

pub const EncodedVersesBatch = struct {
    /// Concatenated contextual word vectors across all verses: shape `[total_words * d_model]`.
    c_words: []f32,
    /// Starting word offset into `c_words` for each verse `b in 0..B`.
    verse_offsets: []u32,
    /// Number of encoded words (`@min(verse_words.len, max_words)`) for each verse `b in 0..B`.
    verse_lens: []u32,
    d_model: usize,

    pub fn deinit(self: *EncodedVersesBatch, allocator: Allocator) void {
        if (self.c_words.len > 0) allocator.free(self.c_words);
        if (self.verse_offsets.len > 0) allocator.free(self.verse_offsets);
        if (self.verse_lens.len > 0) allocator.free(self.verse_lens);
        self.c_words = &.{};
        self.verse_offsets = &.{};
        self.verse_lens = &.{};
    }

    pub fn wordVec(self: *const EncodedVersesBatch, verse_idx: usize, pos: usize) []const f32 {
        const off: usize = self.verse_offsets[verse_idx] + pos;
        return self.c_words[off * self.d_model ..][0..self.d_model];
    }
};

pub const RankOptions = struct {
    ref_f32: bool = false,
    use_gpu: bool = false,
    /// Optional word index to replace with `[MASK_ID]` before `word_enc`.
    /// Silently ignored when `>= t_words` (1-to-1 with `ashtadhyaya/src/ml/ctx_rank.zig:521`).
    mask_pos: ?usize = null,
};

pub const RankResult = struct {
    logits: []f32,
    probs: []f32,
    best_idx: usize,
    elapsed_ns: u64,

    pub fn deinit(self: *RankResult, allocator: Allocator) void {
        if (self.logits.len > 0) allocator.free(self.logits);
        if (self.probs.len > 0) allocator.free(self.probs);
        self.logits = &.{};
        self.probs = &.{};
        self.best_idx = 0;
    }
};

/// Sanitize an SLP1 word or lemma into raw byte token IDs (`32..126` -> byte,
/// else `UNK_ID = 3`), truncated to `max_word_len`. Empty string `""` -> `[UNK_ID]`.
pub fn tokenizeWord(word: []const u8, max_word_len: usize, out_buf: []u8) []const u8 {
    std.debug.assert(out_buf.len >= max_word_len and max_word_len >= 1);
    if (word.len == 0) {
        out_buf[0] = common.UNK_ID;
        return out_buf[0..1];
    }
    const n = @min(word.len, max_word_len);
    for (0..n) |i| {
        const b = word[i];
        out_buf[i] = if (b >= common.SLP1_MIN and b <= common.SLP1_MAX) b else common.UNK_ID;
    }
    return out_buf[0..n];
}

// ============================================================================
// PaniniCtxModel
// ============================================================================

pub const PaniniCtxModel = struct {
    allocator: Allocator,
    io: ?std.Io = null,
    file: gguf.GenericGguf,
    config: CtxConfig,
    max_pos: usize,

    // Precomputed RoPE tables: shape (max(max_word_len, max_words), head_dim / 2)
    rope_cos: []f32,
    rope_sin: []f32,

    // Validated tensor views (7 + 9 * (word_layers + verse_layers))
    tok_emb: gguf.TensorView,
    slot_emb: gguf.TensorView,
    word_enc_layers: []common.EncLayerWeights,
    word_enc_norm: gguf.TensorView,
    verse_enc_layers: []common.EncLayerWeights,
    verse_enc_norm: gguf.TensorView,
    cand_norm: gguf.TensorView,
    ctx_proj: gguf.TensorView,
    cand_bias: gguf.TensorView,

    pub fn init(allocator: Allocator, io: std.Io, path: []const u8) !PaniniCtxModel {
        var file = try gguf.GenericGguf.openWithOptions(allocator, io, path, .{ .register_metal = false });
        errdefer file.deinit();
        var model = try initFromGenericGguf(allocator, file);
        model.io = io;
        return model;
    }

    pub fn initFromBytes(allocator: Allocator, bytes: []const u8) !PaniniCtxModel {
        var file = try gguf.GenericGguf.initFromBytes(allocator, bytes);
        errdefer file.deinit();
        return initFromGenericGguf(allocator, file);
    }

    fn initFromGenericGguf(allocator: Allocator, file: gguf.GenericGguf) !PaniniCtxModel {
        // 1. Validate architecture & schema parity (fail-closed)
        const arch = file.getString("general.architecture") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, arch, "panini_ctx")) return error.UnsupportedArchitecture;

        const ver = file.getString("panini_ctx.schema_version") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, ver, SCHEMA_VERSION)) return error.SchemaVersionMismatch;

        const schema_sha = file.getString("panini_ctx.schema_sha256") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, schema_sha, common.EXPECTED_SCHEMA_SHA256)) return error.SchemaHashMismatch;

        // 2. Parse & validate all geometry hyperparameters via strict typed optional getters (18-key contract)
        const d_model: usize = file.getU32Opt("panini_ctx.d_model") orelse return error.MissingMetadata;
        const n_heads: usize = file.getU32Opt("panini_ctx.n_heads") orelse return error.MissingMetadata;
        const d_ff: usize = file.getU32Opt("panini_ctx.d_ff") orelse return error.MissingMetadata;
        const word_layers_n: usize = file.getU32Opt("panini_ctx.word_layers") orelse return error.MissingMetadata;
        const verse_layers_n: usize = file.getU32Opt("panini_ctx.verse_layers") orelse return error.MissingMetadata;
        const max_words: usize = file.getU32Opt("panini_ctx.max_words") orelse return error.MissingMetadata;
        const max_word_len: usize = file.getU32Opt("panini_ctx.max_word_len") orelse return error.MissingMetadata;
        const vocab_size: usize = file.getU32Opt("panini_ctx.vocab_size") orelse return error.MissingMetadata;
        const num_slots: usize = file.getU32Opt("panini_ctx.num_slots") orelse return error.MissingMetadata;
        const slot_vocab_total: usize = file.getU32Opt("panini_ctx.slot_vocab_total") orelse return error.MissingMetadata;
        const rope_theta: f32 = file.getF32Opt("panini_ctx.rope_theta") orelse return error.MissingMetadata;
        const rms_eps: f32 = file.getF32Opt("panini_ctx.rms_eps") orelse return error.MissingMetadata;
        const file_type: u32 = file.getU32Opt("general.file_type") orelse 0;

        if (d_model == 0 or n_heads == 0 or d_ff == 0) return error.InvalidModelConfig;
        if (d_model % n_heads != 0) return error.InvalidModelConfig;
        const head_dim = d_model / n_heads;
        if (head_dim == 0 or head_dim % 2 != 0) return error.InvalidModelConfig;
        if (word_layers_n < 1 or word_layers_n > MAX_WORD_LAYERS) return error.InvalidModelConfig;
        if (verse_layers_n < 1 or verse_layers_n > MAX_VERSE_LAYERS) return error.InvalidModelConfig;
        if (max_words < 1 or max_words > 256) return error.InvalidModelConfig;
        if (max_word_len < 1 or max_word_len > 256) return error.InvalidModelConfig;
        if (vocab_size != common.VOCAB_SIZE) return error.InvalidModelConfig;
        if (num_slots != NUM_SLOTS) return error.InvalidModelConfig;
        if (slot_vocab_total != SLOT_VOCAB_TOTAL) return error.InvalidModelConfig;
        if (!std.math.isFinite(rope_theta) or rope_theta <= 0.0) return error.InvalidModelConfig;
        if (!std.math.isFinite(rms_eps) or rms_eps <= 0.0) return error.InvalidModelConfig;

        const config = CtxConfig{
            .d_model = d_model,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .d_ff = d_ff,
            .word_layers = word_layers_n,
            .verse_layers = verse_layers_n,
            .max_words = max_words,
            .max_word_len = max_word_len,
            .vocab_size = vocab_size,
            .num_slots = num_slots,
            .slot_vocab_total = slot_vocab_total,
            .rope_theta = rope_theta,
            .rms_eps = rms_eps,
            .file_type = file_type,
        };

        // 3. Validate all 7 + 9 * (word_layers + verse_layers) tensors fail-closed
        // NOTE: output projection tensor name is `attn_output.weight` (NOT `attn_o.weight`).
        const tok_emb = try common.require2DWeight(&file, "tok_emb.weight", d_model, vocab_size);
        const slot_emb = try common.require2DWeight(&file, "slot_emb.weight", d_model, slot_vocab_total);
        const word_enc_norm = try common.require1DF32(&file, "word_enc.norm.weight", d_model);
        const verse_enc_norm = try common.require1DF32(&file, "verse_enc.norm.weight", d_model);
        const cand_norm = try common.require1DF32(&file, "cand_norm.weight", d_model);
        const ctx_proj = try common.require2DWeight(&file, "ctx_proj.weight", d_model, d_model);
        const cand_bias = try common.require1DF32(&file, "cand_bias.weight", d_model);

        const word_enc_layers = try allocator.alloc(common.EncLayerWeights, word_layers_n);
        errdefer allocator.free(word_enc_layers);
        var name_buf: [64]u8 = undefined;
        for (0..word_layers_n) |l| {
            word_enc_layers[l] = .{
                .attn_norm = try common.require1DF32Fmt(&file, &name_buf, "word_enc.blk.{d}.attn_norm.weight", l, d_model),
                .attn_q = try common.require2DFmt(&file, &name_buf, "word_enc.blk.{d}.attn_q.weight", l, d_model, d_model),
                .attn_k = try common.require2DFmt(&file, &name_buf, "word_enc.blk.{d}.attn_k.weight", l, d_model, d_model),
                .attn_v = try common.require2DFmt(&file, &name_buf, "word_enc.blk.{d}.attn_v.weight", l, d_model, d_model),
                .attn_o = try common.require2DFmt(&file, &name_buf, "word_enc.blk.{d}.attn_output.weight", l, d_model, d_model),
                .ffn_norm = try common.require1DF32Fmt(&file, &name_buf, "word_enc.blk.{d}.ffn_norm.weight", l, d_model),
                .ffn_gate = try common.require2DFmt(&file, &name_buf, "word_enc.blk.{d}.ffn_gate.weight", l, d_model, d_ff),
                .ffn_up = try common.require2DFmt(&file, &name_buf, "word_enc.blk.{d}.ffn_up.weight", l, d_model, d_ff),
                .ffn_down = try common.require2DFmt(&file, &name_buf, "word_enc.blk.{d}.ffn_down.weight", l, d_ff, d_model),
            };
        }

        const verse_enc_layers = try allocator.alloc(common.EncLayerWeights, verse_layers_n);
        errdefer allocator.free(verse_enc_layers);
        for (0..verse_layers_n) |l| {
            verse_enc_layers[l] = .{
                .attn_norm = try common.require1DF32Fmt(&file, &name_buf, "verse_enc.blk.{d}.attn_norm.weight", l, d_model),
                .attn_q = try common.require2DFmt(&file, &name_buf, "verse_enc.blk.{d}.attn_q.weight", l, d_model, d_model),
                .attn_k = try common.require2DFmt(&file, &name_buf, "verse_enc.blk.{d}.attn_k.weight", l, d_model, d_model),
                .attn_v = try common.require2DFmt(&file, &name_buf, "verse_enc.blk.{d}.attn_v.weight", l, d_model, d_model),
                .attn_o = try common.require2DFmt(&file, &name_buf, "verse_enc.blk.{d}.attn_output.weight", l, d_model, d_model),
                .ffn_norm = try common.require1DF32Fmt(&file, &name_buf, "verse_enc.blk.{d}.ffn_norm.weight", l, d_model),
                .ffn_gate = try common.require2DFmt(&file, &name_buf, "verse_enc.blk.{d}.ffn_gate.weight", l, d_model, d_ff),
                .ffn_up = try common.require2DFmt(&file, &name_buf, "verse_enc.blk.{d}.ffn_up.weight", l, d_model, d_ff),
                .ffn_down = try common.require2DFmt(&file, &name_buf, "verse_enc.blk.{d}.ffn_down.weight", l, d_ff, d_model),
            };
        }

        // 4. Precompute RoPE tables for max(max_word_len, max_words)
        const max_pos = @max(max_word_len, max_words);
        var rope = try common.precomputeRopeTables(allocator, max_pos, head_dim, rope_theta);
        errdefer rope.deinit(allocator);

        return PaniniCtxModel{
            .allocator = allocator,
            .io = null,
            .file = file,
            .config = config,
            .max_pos = max_pos,
            .rope_cos = rope.cos,
            .rope_sin = rope.sin,
            .tok_emb = tok_emb,
            .slot_emb = slot_emb,
            .word_enc_layers = word_enc_layers,
            .word_enc_norm = word_enc_norm,
            .verse_enc_layers = verse_enc_layers,
            .verse_enc_norm = verse_enc_norm,
            .cand_norm = cand_norm,
            .ctx_proj = ctx_proj,
            .cand_bias = cand_bias,
        };
    }

    pub fn deinit(self: *PaniniCtxModel) void {
        self.allocator.free(self.rope_cos);
        self.allocator.free(self.rope_sin);
        self.allocator.free(self.word_enc_layers);
        self.allocator.free(self.verse_enc_layers);
        self.file.deinit();
    }

    pub fn fileType(self: *const PaniniCtxModel) u32 {
        return self.config.file_type;
    }

    fn encConfig(self: *const PaniniCtxModel) common.EncConfig {
        return .{
            .d_model = self.config.d_model,
            .d_ff = self.config.d_ff,
            .n_heads = self.config.n_heads,
            .head_dim = self.config.head_dim,
            .max_pos = self.max_pos,
            .rms_eps = self.config.rms_eps,
        };
    }

    /// Encode all words of `verse_words` (truncated to `max_words`) into `verse_enc`
    /// contextual vectors `c[0..T]`, then score `candidates` at `target_pos`.
    /// Stateless & thread-safe on `*const PaniniCtxModel`.
    pub fn rankPosition(
        self: *const PaniniCtxModel,
        allocator: Allocator,
        verse_words: []const []const u8,
        target_pos: usize,
        candidates: []const CandidateInput,
        opts: RankOptions,
    ) RankError!RankResult {
        const queries = [_]PositionQuery{.{
            .pos = target_pos,
            .candidates = candidates,
        }};
        const results = try self.rankVerse(allocator, verse_words, &queries, opts);
        defer allocator.free(results);
        return results[0];
    }

    /// Single-pass verse-level ranking across all `queries`:
    /// - Packs all `T = @min(verse_words.len, max_words)` words into 1 ragged batch ->
    ///   1 call to `runEncoderRagged` for `word_enc` -> mean-pool per word -> `h_words[0..T]`.
    /// - Runs 1 call to `runEncoderRagged` for `verse_enc` (`B = 1, len = T`) -> `c_words[0..T]`.
    /// - Scores every query in `queries` against its contextual vector `c_words[q.pos]`.
    /// Stateless & thread-safe on `*const PaniniCtxModel`.
    pub fn rankVerse(
        self: *const PaniniCtxModel,
        allocator: Allocator,
        verse_words: []const []const u8,
        queries: []const PositionQuery,
        opts: RankOptions,
    ) RankError![]RankResult {
        const t0 = if (self.io) |io| std.Io.Timestamp.now(io, .awake) else null;

        const t_words = @min(verse_words.len, self.config.max_words);
        if (t_words == 0) return error.InvalidInput;

        // Fail-closed upfront validation of every query and candidate slot
        var any_candidates = false;
        for (queries) |q| {
            if (q.pos >= t_words) return error.InvalidInput;
            for (q.candidates) |cand| {
                for (0..NUM_SLOTS) |s| {
                    if (cand.op_slots[s] >= SLOT_VOCAB_SIZES[s]) return error.InvalidSlotValue;
                }
            }
            if (q.candidates.len > 0) any_candidates = true;
        }

        if (queries.len == 0) return &.{};

        if (!any_candidates) {
            const elapsed_ns: u64 = if (t0) |start| blk: {
                const diff = start.durationTo(std.Io.Timestamp.now(self.io.?, .awake)).toNanoseconds();
                break :blk if (diff > 0) @intCast(diff) else 0;
            } else 0;
            const empty_results = try allocator.alloc(RankResult, queries.len);
            for (empty_results) |*r| {
                r.* = .{
                    .logits = &.{},
                    .probs = &.{},
                    .best_idx = 0,
                    .elapsed_ns = elapsed_ns,
                };
            }
            return empty_results;
        }

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const d_model = self.config.d_model;
        const max_word_len = self.config.max_word_len;
        const tok_buf = try aa.alloc(u8, max_word_len);

        // 1. Compute ragged total token length across all T words of the verse
        var t_total_chars: usize = 0;
        for (0..t_words) |w| {
            const w_len: usize = if (opts.mask_pos != null and opts.mask_pos.? == w)
                1
            else if (verse_words[w].len == 0)
                1
            else
                @min(verse_words[w].len, max_word_len);
            t_total_chars += w_len;
        }

        const x_words_in = try aa.alloc(f32, t_total_chars * d_model);
        const enc_words_out = try aa.alloc(f32, t_total_chars * d_model);
        const word_offsets = try aa.alloc(u32, t_words);
        const word_lens = try aa.alloc(u32, t_words);
        const word_seq_id = try aa.alloc(u32, t_total_chars);
        const word_tok_pos = try aa.alloc(u32, t_total_chars);

        const mask_tok = [_]u8{MASK_ID};
        var cur_off: usize = 0;
        for (0..t_words) |w| {
            const tokens: []const u8 = if (opts.mask_pos != null and opts.mask_pos.? == w)
                &mask_tok
            else
                tokenizeWord(verse_words[w], max_word_len, tok_buf);
            word_offsets[w] = @intCast(cur_off);
            word_lens[w] = @intCast(tokens.len);
            for (tokens, 0..) |tok, p| {
                word_seq_id[cur_off + p] = @intCast(w);
                word_tok_pos[cur_off + p] = @intCast(p);
                common.embeddingLookup(self.tok_emb, tok, x_words_in[(cur_off + p) * d_model ..][0..d_model], 1.0);
            }
            cur_off += tokens.len;
        }

        // 2. Single 1-pass ragged-batch `word_enc` call (Metal GPU or deterministic CPU)
        const cfg = self.encConfig();
        try common.runEncoderRagged(
            aa,
            &self.file,
            x_words_in,
            enc_words_out,
            t_total_chars,
            word_offsets,
            word_lens,
            word_seq_id,
            word_tok_pos,
            cfg,
            self.word_enc_layers,
            self.word_enc_norm,
            self.rope_cos,
            self.rope_sin,
            opts.use_gpu,
            opts.ref_f32,
        );

        // 3. Mean-pool each word into `h_words[0..t_words]`
        const h_words = try aa.alloc(f32, t_words * d_model);
        for (0..t_words) |w| {
            const off: usize = word_offsets[w];
            const len: usize = word_lens[w];
            const dst = h_words[w * d_model ..][0..d_model];
            @memset(dst, 0.0);
            const inv_len: f32 = 1.0 / @as(f32, @floatFromInt(len));
            for (0..len) |i| {
                kernels.axpyF32(dst, enc_words_out[(off + i) * d_model ..][0..d_model], inv_len);
            }
        }

        // 4. Single `verse_enc` call (B = 1, len = t_words) -> `c_words[0..t_words]`
        const c_words = try aa.alloc(f32, t_words * d_model);
        const verse_offsets = [_]u32{0};
        const verse_lens = [_]u32{@intCast(t_words)};
        const verse_seq_id = try aa.alloc(u32, t_words);
        const verse_pos = try aa.alloc(u32, t_words);
        for (0..t_words) |t| {
            verse_seq_id[t] = 0;
            verse_pos[t] = @intCast(t);
        }

        try common.runEncoderRagged(
            aa,
            &self.file,
            h_words,
            c_words,
            t_words,
            &verse_offsets,
            &verse_lens,
            verse_seq_id,
            verse_pos,
            cfg,
            self.verse_enc_layers,
            self.verse_enc_norm,
            self.rope_cos,
            self.rope_sin,
            opts.use_gpu,
            opts.ref_f32,
        );

        // 5. Score all queries (ctx_proj always uses exact f32 matvec, consistent with op_head/phon_proj,
        // so Z_INFER_CPU=1 --gpu matches CPU default bit-for-bit).
        const ctx_vec = try aa.alloc(f32, d_model);
        const cand_sum = try aa.alloc(f32, d_model);
        const cand_u = try aa.alloc(f32, d_model);
        const tmp_row = try aa.alloc(f32, d_model);

        const cand_bias_ptr = self.cand_bias.asF32Ptr();
        const cand_norm_ptr = self.cand_norm.asF32Ptr();
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_model)));

        const results = try allocator.alloc(RankResult, queries.len);
        var built: usize = 0;
        errdefer {
            for (results[0..built]) |*r| r.deinit(allocator);
            allocator.free(results);
        }

        for (queries, 0..) |q, qi| {
            if (q.candidates.len == 0) {
                const elapsed_ns: u64 = if (t0) |start| blk: {
                    const diff = start.durationTo(std.Io.Timestamp.now(self.io.?, .awake)).toNanoseconds();
                    break :blk if (diff > 0) @intCast(diff) else 0;
                } else 0;
                results[qi] = .{
                    .logits = &.{},
                    .probs = &.{},
                    .best_idx = 0,
                    .elapsed_ns = elapsed_ns,
                };
                built += 1;
                continue;
            }

            const c_target = c_words[q.pos * d_model ..][0..d_model];
            common.linearExactVec(self.ctx_proj, c_target, ctx_vec, d_model, d_model);

            const logits = try allocator.alloc(f32, q.candidates.len);
            errdefer allocator.free(logits);
            const probs = try allocator.alloc(f32, q.candidates.len);
            errdefer allocator.free(probs);

            for (q.candidates, 0..) |cand, k| {
                @memset(cand_sum, 0.0);
                for (0..NUM_SLOTS) |s| {
                    const row_idx = SLOT_OFFSETS[s] + cand.op_slots[s];
                    common.embeddingLookupAdd(self.slot_emb, row_idx, cand_sum, tmp_row, 1.0);
                }

                const lem_tokens = tokenizeWord(cand.lemma, max_word_len, tok_buf);
                const inv_lem_len: f32 = 1.0 / @as(f32, @floatFromInt(lem_tokens.len));
                for (lem_tokens) |tok| {
                    common.embeddingLookupAdd(self.tok_emb, tok, cand_sum, tmp_row, inv_lem_len);
                }

                kernels.rmsNorm(cand_sum, cand_u, cand_norm_ptr, self.config.rms_eps);

                const ctx_dot = kernels.dotF32(ctx_vec, cand_u);
                var bias_dot: f32 = 0.0;
                for (0..d_model) |i| {
                    bias_dot = @mulAdd(f32, cand_bias_ptr[i], cand_u[i], bias_dot);
                }
                logits[k] = ctx_dot * inv_sqrt_d + bias_dot;
                probs[k] = logits[k];
            }

            common.softmaxInPlace(probs);

            // Deterministic argmax with NaN always ranked below finite values
            var best_idx: usize = 0;
            var best_val: f32 = logits[0];
            for (logits[1..], 1..) |v, idx| {
                if (std.math.isNan(best_val)) {
                    if (!std.math.isNan(v)) {
                        best_val = v;
                        best_idx = idx;
                    }
                } else if (!std.math.isNan(v) and v > best_val) {
                    best_val = v;
                    best_idx = idx;
                }
            }

            const elapsed_ns: u64 = if (t0) |start| blk: {
                const diff = start.durationTo(std.Io.Timestamp.now(self.io.?, .awake)).toNanoseconds();
                break :blk if (diff > 0) @intCast(diff) else 0;
            } else 0;

            results[qi] = RankResult{
                .logits = logits,
                .probs = probs,
                .best_idx = best_idx,
                .elapsed_ns = elapsed_ns,
            };
            built += 1;
        }

        return results;
    }

    /// Encode a batch of `B` verses in TWO ragged-batch Metal GPU (or CPU) passes:
    /// 1. Packs all words across all `B` verses into 1 ragged `word_enc` pass -> mean-pool per word.
    /// 2. Packs all `B` verses into 1 ragged `verse_enc` pass -> contextual vectors `c_words`.
    /// Stateless & thread-safe on `*const PaniniCtxModel`.
    pub fn encodeVersesBatch(
        self: *const PaniniCtxModel,
        allocator: Allocator,
        verses: []const []const []const u8,
        mask_positions: ?[]const ?usize,
        opts: RankOptions,
    ) RankError!EncodedVersesBatch {
        if (verses.len == 0) {
            return .{
                .c_words = &.{},
                .verse_offsets = &.{},
                .verse_lens = &.{},
                .d_model = self.config.d_model,
            };
        }
        if (mask_positions) |mp| {
            if (mp.len != verses.len) return error.InvalidInput;
        }

        const d_model = self.config.d_model;
        const max_word_len = self.config.max_word_len;
        const max_words = self.config.max_words;

        // Fail-closed upfront validation & count totals
        var total_words: usize = 0;
        var total_chars: usize = 0;
        for (verses, 0..) |v_words, bi| {
            const t_words = @min(v_words.len, max_words);
            if (t_words == 0) return error.InvalidInput;
            const mpos: ?usize = if (mask_positions) |mp| mp[bi] else opts.mask_pos;
            for (0..t_words) |w| {
                const w_len: usize = if (mpos != null and mpos.? == w)
                    1
                else if (v_words[w].len == 0)
                    1
                else
                    @min(v_words[w].len, max_word_len);
                total_chars += w_len;
            }
            total_words += t_words;
        }

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const tok_buf = try aa.alloc(u8, max_word_len);
        const x_words_in = try aa.alloc(f32, total_chars * d_model);
        const enc_words_out = try aa.alloc(f32, total_chars * d_model);
        const word_offsets = try aa.alloc(u32, total_words);
        const word_lens = try aa.alloc(u32, total_words);
        const word_seq_id = try aa.alloc(u32, total_chars);
        const word_tok_pos = try aa.alloc(u32, total_chars);

        const verse_offsets = try allocator.alloc(u32, verses.len);
        errdefer allocator.free(verse_offsets);
        const verse_lens = try allocator.alloc(u32, verses.len);
        errdefer allocator.free(verse_lens);
        const verse_seq_id = try aa.alloc(u32, total_words);
        const verse_pos = try aa.alloc(u32, total_words);

        const mask_tok = [_]u8{MASK_ID};
        var cur_word: usize = 0;
        var cur_char: usize = 0;
        for (verses, 0..) |v_words, bi| {
            const t_words = @min(v_words.len, max_words);
            const mpos: ?usize = if (mask_positions) |mp| mp[bi] else opts.mask_pos;
            verse_offsets[bi] = @intCast(cur_word);
            verse_lens[bi] = @intCast(t_words);

            for (0..t_words) |w| {
                const tokens: []const u8 = if (mpos != null and mpos.? == w)
                    &mask_tok
                else
                    tokenizeWord(v_words[w], max_word_len, tok_buf);
                word_offsets[cur_word] = @intCast(cur_char);
                word_lens[cur_word] = @intCast(tokens.len);
                verse_seq_id[cur_word] = @intCast(bi);
                verse_pos[cur_word] = @intCast(w);

                for (tokens, 0..) |tok, p| {
                    word_seq_id[cur_char + p] = @intCast(cur_word);
                    word_tok_pos[cur_char + p] = @intCast(p);
                    common.embeddingLookup(self.tok_emb, tok, x_words_in[(cur_char + p) * d_model ..][0..d_model], 1.0);
                }
                cur_char += tokens.len;
                cur_word += 1;
            }
        }

        // 1. Single ragged-batch `word_enc` pass across all words of all B verses
        const cfg = self.encConfig();
        try common.runEncoderRagged(
            aa,
            &self.file,
            x_words_in,
            enc_words_out,
            total_chars,
            word_offsets,
            word_lens,
            word_seq_id,
            word_tok_pos,
            cfg,
            self.word_enc_layers,
            self.word_enc_norm,
            self.rope_cos,
            self.rope_sin,
            opts.use_gpu,
            opts.ref_f32,
        );

        // 2. Mean-pool each word into `h_words[0..total_words]`
        const h_words = try aa.alloc(f32, total_words * d_model);
        for (0..total_words) |w| {
            const off: usize = word_offsets[w];
            const len: usize = word_lens[w];
            const dst = h_words[w * d_model ..][0..d_model];
            @memset(dst, 0.0);
            const inv_len: f32 = 1.0 / @as(f32, @floatFromInt(len));
            for (0..len) |i| {
                kernels.axpyF32(dst, enc_words_out[(off + i) * d_model ..][0..d_model], inv_len);
            }
        }

        // 3. Single ragged-batch `verse_enc` pass across all B verses
        const c_words = try allocator.alloc(f32, total_words * d_model);
        errdefer allocator.free(c_words);

        try common.runEncoderRagged(
            aa,
            &self.file,
            h_words,
            c_words,
            total_words,
            verse_offsets,
            verse_lens,
            verse_seq_id,
            verse_pos,
            cfg,
            self.verse_enc_layers,
            self.verse_enc_norm,
            self.rope_cos,
            self.rope_sin,
            opts.use_gpu,
            opts.ref_f32,
        );

        return .{
            .c_words = c_words,
            .verse_offsets = verse_offsets,
            .verse_lens = verse_lens,
            .d_model = d_model,
        };
    }

    /// Batch-rank `B` verses in 1 ragged `word_enc` pass + 1 ragged `verse_enc` pass.
    /// Returns a slice of length `items.len`, where `result[b]` has length `items[b].queries.len`.
    /// Caller owns each `RankResult` (`deinit`), each inner slice, and the outer slice.
    pub fn rankVerseBatch(
        self: *const PaniniCtxModel,
        allocator: Allocator,
        items: []const VerseBatchItem,
        opts: RankOptions,
    ) RankError![][]RankResult {
        const t0 = if (self.io) |io| std.Io.Timestamp.now(io, .awake) else null;

        if (items.len == 0) return &.{};

        // Fail-closed upfront validation of all verses, query positions, and candidate slots
        for (items) |item| {
            const t_words = @min(item.verse_words.len, self.config.max_words);
            if (t_words == 0) return error.InvalidInput;
            for (item.queries) |q| {
                if (q.pos >= t_words) return error.InvalidInput;
                for (q.candidates) |cand| {
                    for (0..NUM_SLOTS) |s| {
                        if (cand.op_slots[s] >= SLOT_VOCAB_SIZES[s]) return error.InvalidSlotValue;
                    }
                }
            }
        }

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const verses = try aa.alloc([]const []const u8, items.len);
        const mask_positions = try aa.alloc(?usize, items.len);
        for (items, 0..) |item, bi| {
            verses[bi] = item.verse_words;
            mask_positions[bi] = item.mask_pos orelse opts.mask_pos;
        }

        var encoded = try self.encodeVersesBatch(allocator, verses, mask_positions, opts);
        defer encoded.deinit(allocator);

        const d_model = self.config.d_model;
        const max_word_len = self.config.max_word_len;
        const tok_buf = try aa.alloc(u8, max_word_len);
        const ctx_vec = try aa.alloc(f32, d_model);
        const cand_sum = try aa.alloc(f32, d_model);
        const cand_u = try aa.alloc(f32, d_model);
        const tmp_row = try aa.alloc(f32, d_model);

        const cand_bias_ptr = self.cand_bias.asF32Ptr();
        const cand_norm_ptr = self.cand_norm.asF32Ptr();
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_model)));

        const all_results = try allocator.alloc([]RankResult, items.len);
        var built_verses: usize = 0;
        errdefer {
            for (all_results[0..built_verses]) |vr| {
                for (vr) |*r| r.deinit(allocator);
                if (vr.len > 0) allocator.free(vr);
            }
            allocator.free(all_results);
        }

        for (items, 0..) |item, bi| {
            if (item.queries.len == 0) {
                all_results[bi] = &.{};
                built_verses += 1;
                continue;
            }

            const v_res = try allocator.alloc(RankResult, item.queries.len);
            var built_q: usize = 0;
            errdefer {
                for (v_res[0..built_q]) |*r| r.deinit(allocator);
                allocator.free(v_res);
            }

            for (item.queries, 0..) |q, qi| {
                if (q.candidates.len == 0) {
                    const elapsed_ns: u64 = if (t0) |start| blk: {
                        const diff = start.durationTo(std.Io.Timestamp.now(self.io.?, .awake)).toNanoseconds();
                        break :blk if (diff > 0) @intCast(diff) else 0;
                    } else 0;
                    v_res[qi] = .{
                        .logits = &.{},
                        .probs = &.{},
                        .best_idx = 0,
                        .elapsed_ns = elapsed_ns,
                    };
                    built_q += 1;
                    continue;
                }

                const c_target = encoded.wordVec(bi, q.pos);
                common.linearExactVec(self.ctx_proj, c_target, ctx_vec, d_model, d_model);

                const logits = try allocator.alloc(f32, q.candidates.len);
                errdefer allocator.free(logits);
                const probs = try allocator.alloc(f32, q.candidates.len);
                errdefer allocator.free(probs);

                for (q.candidates, 0..) |cand, k| {
                    @memset(cand_sum, 0.0);
                    for (0..NUM_SLOTS) |s| {
                        const row_idx = SLOT_OFFSETS[s] + cand.op_slots[s];
                        common.embeddingLookupAdd(self.slot_emb, row_idx, cand_sum, tmp_row, 1.0);
                    }

                    const lem_tokens = tokenizeWord(cand.lemma, max_word_len, tok_buf);
                    const inv_lem_len: f32 = 1.0 / @as(f32, @floatFromInt(lem_tokens.len));
                    for (lem_tokens) |tok| {
                        common.embeddingLookupAdd(self.tok_emb, tok, cand_sum, tmp_row, inv_lem_len);
                    }

                    kernels.rmsNorm(cand_sum, cand_u, cand_norm_ptr, self.config.rms_eps);

                    const ctx_dot = kernels.dotF32(ctx_vec, cand_u);
                    var bias_dot: f32 = 0.0;
                    for (0..d_model) |i| {
                        bias_dot = @mulAdd(f32, cand_bias_ptr[i], cand_u[i], bias_dot);
                    }
                    logits[k] = ctx_dot * inv_sqrt_d + bias_dot;
                    probs[k] = logits[k];
                }

                common.softmaxInPlace(probs);

                var best_idx: usize = 0;
                var best_val: f32 = logits[0];
                for (logits[1..], 1..) |v, idx| {
                    if (std.math.isNan(best_val)) {
                        if (!std.math.isNan(v)) {
                            best_val = v;
                            best_idx = idx;
                        }
                    } else if (!std.math.isNan(v) and v > best_val) {
                        best_val = v;
                        best_idx = idx;
                    }
                }

                const elapsed_ns: u64 = if (t0) |start| blk: {
                    const diff = start.durationTo(std.Io.Timestamp.now(self.io.?, .awake)).toNanoseconds();
                    break :blk if (diff > 0) @intCast(diff) else 0;
                } else 0;

                v_res[qi] = .{
                    .logits = logits,
                    .probs = probs,
                    .best_idx = best_idx,
                    .elapsed_ns = elapsed_ns,
                };
                built_q += 1;
            }

            all_results[bi] = v_res;
            built_verses += 1;
        }

        return all_results;
    }
};

// ============================================================================
// Synthetic GGUF v3 Builder & Unit Tests (W17-D)
// ============================================================================

pub const SyntheticCtxSpec = struct {
    d_model: u32 = 64,
    n_heads: u32 = 4,
    d_ff: u32 = 128,
    word_layers: u32 = 2,
    verse_layers: u32 = 2,
    max_words: u32 = 32,
    max_word_len: u32 = 32,
    weight_dtype: gguf.GgmlType = .f32,
    architecture: []const u8 = "panini_ctx",
    schema_ver: []const u8 = SCHEMA_VERSION,
    bad_schema_sha: bool = false,
    seed: u64 = 0x51A7_C7E1,
};

pub fn buildSyntheticCtxGguf(allocator: Allocator, spec: SyntheticCtxSpec) ![]u8 {
    var w = common.SynthGgufWriter.init(allocator);
    defer w.deinit();

    var prng = std.Random.DefaultPrng.init(spec.seed);
    const rand = prng.random();

    const sha_str: []const u8 = if (spec.bad_schema_sha)
        "0000000000000000000000000000000000000000000000000000000000000000"
    else
        common.EXPECTED_SCHEMA_SHA256;

    const ftype: u32 = switch (spec.weight_dtype) {
        .f32 => 0,
        .f16 => 1,
        .q8_0 => 7,
        else => 0,
    };

    // 18-key GGUF metadata contract
    try w.addKvStr("general.architecture", spec.architecture);
    try w.addKvStr("general.name", "panini-ctx-synth-test");
    try w.addKvU32("general.alignment", 32);
    try w.addKvU32("general.file_type", ftype);
    try w.addKvStr("panini_ctx.schema_version", spec.schema_ver);
    try w.addKvStr("panini_ctx.schema_sha256", sha_str);
    try w.addKvU32("panini_ctx.d_model", spec.d_model);
    try w.addKvU32("panini_ctx.n_heads", spec.n_heads);
    try w.addKvU32("panini_ctx.d_ff", spec.d_ff);
    try w.addKvU32("panini_ctx.word_layers", spec.word_layers);
    try w.addKvU32("panini_ctx.verse_layers", spec.verse_layers);
    try w.addKvU32("panini_ctx.max_words", spec.max_words);
    try w.addKvU32("panini_ctx.max_word_len", spec.max_word_len);
    try w.addKvU32("panini_ctx.vocab_size", common.VOCAB_SIZE);
    try w.addKvU32("panini_ctx.num_slots", NUM_SLOTS);
    try w.addKvU32("panini_ctx.slot_vocab_total", SLOT_VOCAB_TOTAL);
    try w.addKvF32("panini_ctx.rope_theta", 10000.0);
    try w.addKvF32("panini_ctx.rms_eps", 1e-5);

    const d: usize = spec.d_model;
    const dff: usize = spec.d_ff;
    const wdt = spec.weight_dtype;

    try w.addTensor2DRand("tok_emb.weight", d, common.VOCAB_SIZE, wdt, rand);
    try w.addTensor2DRand("slot_emb.weight", d, SLOT_VOCAB_TOTAL, wdt, rand);

    var nbuf: [64]u8 = undefined;
    const prefixes = [_]struct { name: []const u8, n: u32 }{
        .{ .name = "word_enc", .n = spec.word_layers },
        .{ .name = "verse_enc", .n = spec.verse_layers },
    };
    for (prefixes) |p| {
        for (0..p.n) |l| {
            try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "{s}.blk.{d}.attn_norm.weight", .{ p.name, l }) catch unreachable, d, true, rand);
            try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "{s}.blk.{d}.attn_q.weight", .{ p.name, l }) catch unreachable, d, d, wdt, rand);
            try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "{s}.blk.{d}.attn_k.weight", .{ p.name, l }) catch unreachable, d, d, wdt, rand);
            try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "{s}.blk.{d}.attn_v.weight", .{ p.name, l }) catch unreachable, d, d, wdt, rand);
            try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "{s}.blk.{d}.attn_output.weight", .{ p.name, l }) catch unreachable, d, d, wdt, rand);
            try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "{s}.blk.{d}.ffn_norm.weight", .{ p.name, l }) catch unreachable, d, true, rand);
            try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "{s}.blk.{d}.ffn_gate.weight", .{ p.name, l }) catch unreachable, d, dff, wdt, rand);
            try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "{s}.blk.{d}.ffn_up.weight", .{ p.name, l }) catch unreachable, d, dff, wdt, rand);
            try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "{s}.blk.{d}.ffn_down.weight", .{ p.name, l }) catch unreachable, dff, d, wdt, rand);
        }
    }

    try w.addTensor1DF32Rand("word_enc.norm.weight", d, true, rand);
    try w.addTensor1DF32Rand("verse_enc.norm.weight", d, true, rand);
    try w.addTensor1DF32Rand("cand_norm.weight", d, true, rand);
    try w.addTensor2DRand("ctx_proj.weight", d, d, wdt, rand);
    try w.addTensor1DF32Rand("cand_bias.weight", d, false, rand);

    return w.finish();
}

test "W17-D panini_ctx: tokenizeWord boundaries (empty, non-ASCII, truncation)" {
    var buf: [4]u8 = undefined;

    // Empty word -> [UNK_ID]
    const t_empty = tokenizeWord("", 4, &buf);
    try std.testing.expectEqualSlices(u8, &.{common.UNK_ID}, t_empty);

    // Non-ASCII & control bytes -> UNK_ID; printable ASCII preserved; truncated to max_word_len
    const t_mix = tokenizeWord("a\x01\xC3zXY", 4, &buf);
    try std.testing.expectEqualSlices(u8, &.{ 'a', common.UNK_ID, common.UNK_ID, 'z' }, t_mix);
}

test "W17-D panini_ctx: fail-closed metadata, truncated tensor, OOB slots, and input bounds" {
    const allocator = std.testing.allocator;

    const bad_arch = try buildSyntheticCtxGguf(allocator, .{ .architecture = "panini_morph" });
    defer allocator.free(bad_arch);
    try std.testing.expectError(error.UnsupportedArchitecture, PaniniCtxModel.initFromBytes(allocator, bad_arch));

    const bad_ver = try buildSyntheticCtxGguf(allocator, .{ .schema_ver = "panini-ctx-v2" });
    defer allocator.free(bad_ver);
    try std.testing.expectError(error.SchemaVersionMismatch, PaniniCtxModel.initFromBytes(allocator, bad_ver));

    const bad_sha = try buildSyntheticCtxGguf(allocator, .{ .bad_schema_sha = true });
    defer allocator.free(bad_sha);
    try std.testing.expectError(error.SchemaHashMismatch, PaniniCtxModel.initFromBytes(allocator, bad_sha));

    const valid = try buildSyntheticCtxGguf(allocator, .{ .max_words = 3, .max_word_len = 8 });
    defer allocator.free(valid);
    try std.testing.expectError(error.TruncatedTensorData, PaniniCtxModel.initFromBytes(allocator, valid[0 .. valid.len - 64]));

    var model = try PaniniCtxModel.initFromBytes(allocator, valid);
    defer model.deinit();

    const ok_cand = [_]CandidateInput{
        .{ .lemma = "rAma", .op_slots = @splat(0) },
    };

    // t_words == 0 -> error.InvalidInput (both rankPosition and rankVerse even with empty queries)
    const empty_verse = [_][]const u8{};
    try std.testing.expectError(error.InvalidInput, model.rankPosition(allocator, &empty_verse, 0, &ok_cand, .{}));
    try std.testing.expectError(error.InvalidInput, model.rankVerse(allocator, &empty_verse, &.{}, .{}));

    // verse_words.len > max_words (5 > 3 -> t_words = 3): target_pos / q.pos >= t_words -> error.InvalidInput
    const long_verse = [_][]const u8{ "Darma", "kzetre", "kuru", "kzetre", "te" };
    try std.testing.expectError(error.InvalidInput, model.rankPosition(allocator, &long_verse, 3, &ok_cand, .{}));
    const bad_queries = [_]PositionQuery{
        .{ .pos = 1, .candidates = &ok_cand },
        .{ .pos = 3, .candidates = &ok_cand },
    };
    try std.testing.expectError(error.InvalidInput, model.rankVerse(allocator, &long_verse, &bad_queries, .{}));

    // OOB op_slots[s] >= SLOT_VOCAB_SIZES[s] -> error.InvalidSlotValue
    var bad_slots: [NUM_SLOTS]u8 = @splat(0);
    bad_slots[0] = @intCast(SLOT_VOCAB_SIZES[0]); // 16 is OOB
    const bad_cand = [_]CandidateInput{.{ .lemma = "rAma", .op_slots = bad_slots }};
    try std.testing.expectError(error.InvalidSlotValue, model.rankPosition(allocator, &long_verse, 0, &bad_cand, .{}));

    var bad_slots_last: [NUM_SLOTS]u8 = @splat(0);
    bad_slots_last[15] = @intCast(SLOT_VOCAB_SIZES[15]); // 3 is OOB
    const bad_cand_last = [_]CandidateInput{.{ .lemma = "rAma", .op_slots = bad_slots_last }};
    try std.testing.expectError(error.InvalidSlotValue, model.rankPosition(allocator, &long_verse, 0, &bad_cand_last, .{}));

    // Empty queries on valid verse -> empty slice
    const empty_q_res = try model.rankVerse(allocator, &long_verse, &.{}, .{});
    try std.testing.expectEqual(@as(usize, 0), empty_q_res.len);

    // Empty candidates on valid position -> empty logits/probs
    var empty_c_res = try model.rankPosition(allocator, &long_verse, 1, &.{}, .{});
    defer empty_c_res.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), empty_c_res.logits.len);
    try std.testing.expectEqual(@as(usize, 0), empty_c_res.probs.len);
    try std.testing.expectEqual(@as(usize, 0), empty_c_res.best_idx);
}

test "W17-D panini_ctx: empty word, verse truncation, mask_pos (< and >= t_words), and context sensitivity" {
    const allocator = std.testing.allocator;
    const bytes = try buildSyntheticCtxGguf(allocator, .{
        .d_model = 64,
        .n_heads = 4,
        .d_ff = 128,
        .max_words = 3,
        .max_word_len = 8,
        .weight_dtype = .f32,
        .seed = 0xCAFE_BABE,
    });
    defer allocator.free(bytes);

    var model = try PaniniCtxModel.initFromBytes(allocator, bytes);
    defer model.deinit();

    const cands = [_]CandidateInput{
        .{ .lemma = "yuzmad", .op_slots = .{ 13, 0, 6, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0 } },
        .{ .lemma = "", .op_slots = .{ 14, 0, 1, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0 } },
    };

    // 1. Empty word "" in verse & candidate lemma succeeds cleanly with finite logits/probs
    const verse_with_empty = [_][]const u8{ "", "te", "vadAmi", "ignored_extra_word" };
    var r_base = try model.rankPosition(allocator, &verse_with_empty, 1, &cands, .{ .ref_f32 = true });
    defer r_base.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), r_base.logits.len);
    var psum: f32 = 0.0;
    for (r_base.probs) |p| psum += p;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), psum, 1e-5);

    // 2. Truncation: changing words beyond max_words (index 3) does NOT change logits
    const verse_trunc_alt = [_][]const u8{ "", "te", "vadAmi", "COMPLETELY_DIFFERENT", "extra5" };
    var r_trunc = try model.rankPosition(allocator, &verse_trunc_alt, 1, &cands, .{ .ref_f32 = true });
    defer r_trunc.deinit(allocator);
    for (r_base.logits, r_trunc.logits) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-6);
    }

    // 3. mask_pos >= t_words (3 >= 3) is silently ignored -> identical to mask_pos = null
    var r_mask_oob = try model.rankPosition(allocator, &verse_with_empty, 1, &cands, .{ .ref_f32 = true, .mask_pos = 3 });
    defer r_mask_oob.deinit(allocator);
    for (r_base.logits, r_mask_oob.logits) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-6);
    }

    // 4. mask_pos < t_words (1 < 3) replaces word 1 with [MASK_ID] -> changes logits
    var r_masked = try model.rankPosition(allocator, &verse_with_empty, 1, &cands, .{ .ref_f32 = true, .mask_pos = 1 });
    defer r_masked.deinit(allocator);
    const mask_diff = @max(@abs(r_base.logits[0] - r_masked.logits[0]), @abs(r_base.logits[1] - r_masked.logits[1]));
    try std.testing.expect(mask_diff > 1e-5);

    // 5. Context sensitivity: changing neighboring words changes target logits
    const verse_alt_ctx = [_][]const u8{ "sarve", "te", "gacCanti" };
    var r_alt_ctx = try model.rankPosition(allocator, &verse_alt_ctx, 1, &cands, .{ .ref_f32 = true });
    defer r_alt_ctx.deinit(allocator);
    const ctx_diff = @max(@abs(r_base.logits[0] - r_alt_ctx.logits[0]), @abs(r_base.logits[1] - r_alt_ctx.logits[1]));
    try std.testing.expect(ctx_diff > 1e-5);
}

test "W17-D panini_ctx: F32/F16/Q8_0 round-trip, rankVerse == rankPosition, and GPU vs CPU ref_f32 (incl. 192d head_dim=48)" {
    const allocator = std.testing.allocator;

    const verse = [_][]const u8{ "karmaRi", "eva", "aDikAraH", "te", "mA", "Palezu" };
    const cands_pos0 = [_]CandidateInput{
        .{ .lemma = "karman", .op_slots = .{ 0, 5, 7, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .lemma = "kf", .op_slots = .{ 1, 0, 0, 1, 0, 1, 8, 3, 1, 0, 0, 0, 0, 0, 0, 0 } },
    };
    const cands_pos3 = [_]CandidateInput{
        .{ .lemma = "yuzmad", .op_slots = .{ 13, 0, 6, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0 } },
        .{ .lemma = "tad", .op_slots = .{ 14, 0, 1, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0 } },
        .{ .lemma = "tvad", .op_slots = .{ 13, 0, 4, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0 } },
    };
    const queries = [_]PositionQuery{
        .{ .pos = 0, .candidates = &cands_pos0 },
        .{ .pos = 3, .candidates = &cands_pos3 },
    };

    // 1. F32 / F16 / Q8_0 round-trip & rankVerse == rankPosition (< 1e-5)
    const dtypes_all = [_]gguf.GgmlType{ .f32, .f16, .q8_0 };
    for (dtypes_all) |dt| {
        const bytes = try buildSyntheticCtxGguf(allocator, .{
            .d_model = 64,
            .n_heads = 4,
            .d_ff = 128,
            .word_layers = 2,
            .verse_layers = 2,
            .weight_dtype = dt,
        });
        defer allocator.free(bytes);

        var model = try PaniniCtxModel.initFromBytes(allocator, bytes);
        defer model.deinit();

        const expected_ft: u32 = switch (dt) {
            .f32 => 0,
            .f16 => 1,
            .q8_0 => 7,
            else => unreachable,
        };
        try std.testing.expectEqual(expected_ft, model.fileType());

        const cpu_opts = RankOptions{ .ref_f32 = true, .use_gpu = false, .mask_pos = 3 };
        const rv = try model.rankVerse(allocator, &verse, &queries, cpu_opts);
        defer {
            for (rv) |*r| r.deinit(allocator);
            allocator.free(rv);
        }

        var rp0 = try model.rankPosition(allocator, &verse, 0, &cands_pos0, cpu_opts);
        defer rp0.deinit(allocator);
        var rp3 = try model.rankPosition(allocator, &verse, 3, &cands_pos3, cpu_opts);
        defer rp3.deinit(allocator);

        const singles = [_]*const RankResult{ &rp0, &rp3 };
        var max_rv_diff: f32 = 0.0;
        for (rv, singles) |vr, sr| {
            try std.testing.expectEqual(sr.best_idx, vr.best_idx);
            try std.testing.expectEqual(sr.logits.len, vr.logits.len);
            for (vr.logits, sr.logits) |vl, sl| {
                const d = @abs(vl - sl);
                if (d > max_rv_diff) max_rv_diff = d;
            }
            for (vr.probs, sr.probs) |vp, sp| {
                const d = @abs(vp - sp);
                if (d > max_rv_diff) max_rv_diff = d;
            }
        }
        try std.testing.expect(max_rv_diff < 1e-5);
    }

    // 2. Metal GPU vs CPU ref_f32 (< 1e-3) for production geometry: d_model=192, n_heads=4, head_dim=48, d_ff=512
    const gpu_dtypes = [_]gguf.GgmlType{ .f16, .q8_0 };
    for (gpu_dtypes) |dt| {
        const bytes = try buildSyntheticCtxGguf(allocator, .{
            .d_model = 192,
            .n_heads = 4,
            .d_ff = 512,
            .word_layers = 2,
            .verse_layers = 2,
            .max_words = 32,
            .max_word_len = 32,
            .weight_dtype = dt,
            .seed = 0xC7E1_1920,
        });
        defer allocator.free(bytes);

        var model = try PaniniCtxModel.initFromBytes(allocator, bytes);
        defer model.deinit();

        const rv_cpu = try model.rankVerse(allocator, &verse, &queries, .{ .ref_f32 = true, .use_gpu = false });
        defer {
            for (rv_cpu) |*r| r.deinit(allocator);
            allocator.free(rv_cpu);
        }

        const rv_gpu = try model.rankVerse(allocator, &verse, &queries, .{ .ref_f32 = false, .use_gpu = true });
        defer {
            for (rv_gpu) |*r| r.deinit(allocator);
            allocator.free(rv_gpu);
        }

        var max_gpu_diff: f32 = 0.0;
        for (rv_gpu, rv_cpu) |gr, cr| {
            try std.testing.expectEqual(cr.best_idx, gr.best_idx);
            for (gr.logits, cr.logits) |gl, cl| {
                const d = @abs(gl - cl);
                if (d > max_gpu_diff) max_gpu_diff = d;
            }
        }
        try std.testing.expect(max_gpu_diff < 1e-3);
    }
}

test "W16 panini_ctx: rankVerseBatch matches per-verse rankVerse on CPU and Metal GPU" {
    const allocator = std.testing.allocator;

    const verse0 = [_][]const u8{ "karmaRi", "eva", "aDikAraH", "te" };
    const verse1 = [_][]const u8{ "Darma", "kzetre", "kuru", "kzetre", "samavetAH" };
    const cands0 = [_]CandidateInput{
        .{ .lemma = "karman", .op_slots = .{ 0, 5, 7, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .lemma = "kf", .op_slots = .{ 1, 0, 0, 1, 0, 1, 8, 3, 1, 0, 0, 0, 0, 0, 0, 0 } },
    };
    const cands1 = [_]CandidateInput{
        .{ .lemma = "Darma", .op_slots = .{ 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .lemma = "kzetra", .op_slots = .{ 0, 1, 7, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
    };
    const q0 = [_]PositionQuery{.{ .pos = 0, .candidates = &cands0 }};
    const q1 = [_]PositionQuery{.{ .pos = 1, .candidates = &cands1 }};

    const items = [_]VerseBatchItem{
        .{ .verse_words = &verse0, .queries = &q0 },
        .{ .verse_words = &verse1, .queries = &q1 },
    };

    const bytes = try buildSyntheticCtxGguf(allocator, .{
        .d_model = 192,
        .n_heads = 4,
        .d_ff = 512,
        .word_layers = 2,
        .verse_layers = 2,
        .max_words = 32,
        .max_word_len = 32,
        .weight_dtype = .f16,
        .seed = 0xBA7C_1920,
    });
    defer allocator.free(bytes);

    var model = try PaniniCtxModel.initFromBytes(allocator, bytes);
    defer model.deinit();

    const ref0 = try model.rankVerse(allocator, &verse0, &q0, .{ .ref_f32 = true, .use_gpu = false });
    defer {
        for (ref0) |*r| r.deinit(allocator);
        allocator.free(ref0);
    }
    const ref1 = try model.rankVerse(allocator, &verse1, &q1, .{ .ref_f32 = true, .use_gpu = false });
    defer {
        for (ref1) |*r| r.deinit(allocator);
        allocator.free(ref1);
    }

    const batch_gpu = try model.rankVerseBatch(allocator, &items, .{ .ref_f32 = false, .use_gpu = true });
    defer {
        for (batch_gpu) |vr| {
            for (vr) |*r| r.deinit(allocator);
            allocator.free(vr);
        }
        allocator.free(batch_gpu);
    }

    const refs = [_][]RankResult{ ref0, ref1 };
    var max_diff: f32 = 0.0;
    for (refs, batch_gpu) |rv_ref, rv_batch| {
        try std.testing.expectEqual(rv_ref.len, rv_batch.len);
        for (rv_ref, rv_batch) |r_ref, r_b| {
            try std.testing.expectEqual(r_ref.best_idx, r_b.best_idx);
            for (r_ref.logits, r_b.logits) |a, b| {
                const d = @abs(a - b);
                if (d > max_diff) max_diff = d;
            }
        }
    }
    try std.testing.expect(max_diff < 1e-3);
}
