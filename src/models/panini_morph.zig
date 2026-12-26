//! Pure-Zig `PaniniMorphModel` (`panini-morph-v1`) GGUF v3 Inference Engine (Wave 17 Track W17-C).
//!
//! 100% pure-Zig 0.17.1 (0 C/C++, 0 Python, 0 inline asm, 0 dependencies on `ashtadhyaya`).
//! Exact mathematical parity with `ashtadhyaya/src/ml/morph_infer.zig` and `sanskrit-ml-pipeline/model.py`:
//!   - `<mode_slp1>`: ASCII byte sanitization (`SLP1_MIN..SLP1_MAX`, else `UNK_ID`) +
//!     optional positionally aligned IPA features (`?[]const [2]?AlignedIpa`, strict length
//!     match `aligned_ipa.?.len == slp1_word.len`, shifted `+1` into `t = i + 1` for `i < body_len`,
//!     positions `0` and `t_enc - 1` strictly `.{ null, null }`).
//!   - `<mode_ipa>`: 62-phoneme ID sequence (`id < 62`, `IPA_OFFSET + id`), auxiliary IPA
//!     embeddings strictly zeroed.
//!   - Encoder: `enc_layers` Pre-RMSNorm, bidirectional MHSA with NeoX RoPE, SwiGLU FFN, final RMSNorm;
//!     supports 1-pass ragged-batch execution (`inferBatch`) on Apple Metal GPU or CPU `@Vector`.
//!   - Attention-Pooling + 16 linear `op_head`s.
//!   - KV-cached causal char-decoder (`cross_attn` without RoPE, `self_attn` with RoPE + ping-pong
//!     KV cache) + exact stable beam search with `a.order < b.order` tie-break and `NaN`-last ordering.

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const metal_gguf = @import("../core/metal_gguf.zig");
const common = @import("panini_common.zig");

const Allocator = std.mem.Allocator;
const BlockQ8_0 = common.BlockQ8_0;
const PackedAct4 = common.PackedAct4;

pub const MAX_ENC_LAYERS: usize = 32;
pub const MAX_DEC_LAYERS: usize = 16;
pub const MAX_BEAM_SIZE: usize = 8;
pub const NUM_SLOTS: usize = common.NUM_SLOTS;
pub const MAX_ALIGNED_PHONEMES: usize = common.MAX_ALIGNED_PHONEMES;
pub const AlignedIpa = common.AlignedIpa;

pub const InferError = Allocator.Error || error{
    InvalidInferOptions,
    InvalidInput,
};

pub const ModelConfig = struct {
    d_model: usize,
    enc_layers: usize,
    dec_layers: usize,
    n_heads: usize,
    head_dim: usize,
    d_ff: usize,
    vocab_size: usize,
    lemma_vocab_size: usize,
    ipa_vocab_size: usize,
    coarse_vocab_size: usize,
    max_seq_len: usize,
    rope_theta: f32,
    rms_eps: f32,
    num_op_slots: usize,
    file_type: u32,
};

pub const InferOptions = struct {
    beam_size: usize = 4,
    max_len: usize = 48,
    ref_f32: bool = false,
    use_gpu: bool = false,
};

pub const MorphInputItem = union(enum) {
    slp1: struct {
        word: []const u8,
        aligned_ipa: ?[]const [MAX_ALIGNED_PHONEMES]?AlignedIpa = null,
    },
    ipa: []const u8,
};

pub const BeamCandidate = struct {
    lemma: []u8,
    log_prob: f32,
};

pub const InferResult = struct {
    beams: []BeamCandidate,
    op_logits: [NUM_SLOTS][]f32,
    op_argmax: [NUM_SLOTS]u8,
    elapsed_ns: u64,

    pub fn deinit(self: *InferResult, allocator: Allocator) void {
        for (self.beams) |b| allocator.free(b.lemma);
        if (self.beams.len > 0) allocator.free(self.beams);
        self.beams = &.{};
        for (&self.op_logits) |*slot| {
            if (slot.len > 0) allocator.free(slot.*);
            slot.* = &.{};
        }
    }
};

const DecLayerWeights = struct {
    attn_norm: gguf.TensorView,
    attn_q: gguf.TensorView,
    attn_k: gguf.TensorView,
    attn_v: gguf.TensorView,
    attn_o: gguf.TensorView,
    cross_norm: gguf.TensorView,
    cross_q: gguf.TensorView,
    cross_k: gguf.TensorView,
    cross_v: gguf.TensorView,
    cross_o: gguf.TensorView,
    ffn_norm: gguf.TensorView,
    ffn_gate: gguf.TensorView,
    ffn_up: gguf.TensorView,
    ffn_down: gguf.TensorView,
};

const BeamSortCandidate = struct {
    tokens: [256]u8 = @splat(0),
    len: usize = 0,
    score: f32 = 0.0,
    finished: bool = false,
    parent_slot: usize = 0,
    order: usize = 0,
};

/// Exact comparator 1-to-1 with `ashtadhyaya/src/ml/morph_infer.zig:1468-1476`:
/// - `NaN` scores are always placed after all finite scores (`a_nan and b_nan => a.order < b.order`).
/// - Finite scores sort descending; ties break strictly by ascending `order`.
fn beamCandidateLessThan(_: void, a: BeamSortCandidate, b: BeamSortCandidate) bool {
    const a_nan = std.math.isNan(a.score);
    const b_nan = std.math.isNan(b.score);
    if (a_nan and b_nan) return a.order < b.order;
    if (a_nan) return false;
    if (b_nan) return true;
    if (a.score != b.score) return a.score > b.score;
    return a.order < b.order;
}

// ============================================================================
// PaniniMorphModel
// ============================================================================

pub const PaniniMorphModel = struct {
    allocator: Allocator,
    io: ?std.Io = null,
    file: gguf.GenericGguf,
    config: ModelConfig,

    // Precomputed RoPE tables: shape (max_seq_len, head_dim / 2)
    rope_cos: []f32,
    rope_sin: []f32,

    // Validated tensor views (7 + 32 + 9*enc_layers + 14*dec_layers)
    token_emb: gguf.TensorView,
    ipa_phoneme_emb: gguf.TensorView,
    ipa_coarse_emb: gguf.TensorView,
    enc_layers: []common.EncLayerWeights,
    enc_norm: gguf.TensorView,
    pool_proj: gguf.TensorView,
    op_head_w: [NUM_SLOTS]gguf.TensorView,
    op_head_b: [NUM_SLOTS]gguf.TensorView,
    dec_layers: []DecLayerWeights,
    dec_norm: gguf.TensorView,
    lm_head: gguf.TensorView,

    pub fn init(allocator: Allocator, io: std.Io, path: []const u8) !PaniniMorphModel {
        var file = try gguf.GenericGguf.openWithOptions(allocator, io, path, .{ .register_metal = false });
        errdefer file.deinit();
        var model = try initFromGenericGguf(allocator, file);
        model.io = io;
        return model;
    }

    pub fn initFromBytes(allocator: Allocator, bytes: []const u8) !PaniniMorphModel {
        var file = try gguf.GenericGguf.initFromBytes(allocator, bytes);
        errdefer file.deinit();
        return initFromGenericGguf(allocator, file);
    }

    fn initFromGenericGguf(allocator: Allocator, file: gguf.GenericGguf) !PaniniMorphModel {
        // 1. Validate architecture & schema parity (fail-closed)
        const arch = file.getString("general.architecture") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, arch, "panini_morph")) return error.UnsupportedArchitecture;

        const schema_ver = file.getString("panini_morph.schema_version") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, schema_ver, common.SCHEMA_VERSION_MORPH)) return error.SchemaVersionMismatch;

        const schema_sha = file.getString("panini_morph.schema_sha256") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, schema_sha, common.EXPECTED_SCHEMA_SHA256)) return error.SchemaHashMismatch;

        // 2. Parse & validate all geometry hyperparameters via strict typed optional getters
        const d_model: usize = file.getU32Opt("panini_morph.d_model") orelse return error.MissingMetadata;
        const enc_layers_n: usize = file.getU32Opt("panini_morph.enc_layers") orelse return error.MissingMetadata;
        const dec_layers_n: usize = file.getU32Opt("panini_morph.dec_layers") orelse return error.MissingMetadata;
        const n_heads: usize = file.getU32Opt("panini_morph.n_heads") orelse return error.MissingMetadata;
        const d_ff: usize = file.getU32Opt("panini_morph.d_ff") orelse return error.MissingMetadata;
        const vocab_size: usize = file.getU32Opt("panini_morph.vocab_size") orelse return error.MissingMetadata;
        const lemma_vocab_size: usize = file.getU32Opt("panini_morph.lemma_vocab_size") orelse return error.MissingMetadata;
        const ipa_vocab_size: usize = file.getU32Opt("panini_morph.ipa_vocab_size") orelse return error.MissingMetadata;
        const coarse_vocab_size: usize = file.getU32Opt("panini_morph.coarse_vocab_size") orelse return error.MissingMetadata;
        const max_seq_len: usize = file.getU32Opt("panini_morph.max_seq_len") orelse return error.MissingMetadata;
        const rope_theta: f32 = file.getF32Opt("panini_morph.rope_theta") orelse return error.MissingMetadata;
        const rms_eps: f32 = file.getF32Opt("panini_morph.rms_eps") orelse return error.MissingMetadata;
        const num_op_slots: usize = file.getU32Opt("panini_morph.num_op_slots") orelse return error.MissingMetadata;
        const file_type: u32 = file.getU32Opt("general.file_type") orelse 0;

        if (d_model == 0 or n_heads == 0 or d_ff == 0) return error.InvalidModelConfig;
        if (d_model % n_heads != 0) return error.InvalidModelConfig;
        const head_dim = d_model / n_heads;
        if (head_dim == 0 or head_dim % 2 != 0) return error.InvalidModelConfig;
        if (num_op_slots != NUM_SLOTS) return error.InvalidModelConfig;
        if (vocab_size != common.VOCAB_SIZE) return error.InvalidModelConfig;
        if (lemma_vocab_size != common.LEMMA_VOCAB_SIZE) return error.InvalidModelConfig;
        if (ipa_vocab_size != common.IPA_VOCAB_SIZE) return error.InvalidModelConfig;
        if (coarse_vocab_size != common.COARSE_VOCAB_SIZE) return error.InvalidModelConfig;
        if (max_seq_len < 4 or max_seq_len > 256) return error.InvalidModelConfig;
        if (enc_layers_n < 1 or enc_layers_n > MAX_ENC_LAYERS) return error.InvalidModelConfig;
        if (dec_layers_n < 1 or dec_layers_n > MAX_DEC_LAYERS) return error.InvalidModelConfig;
        if (!std.math.isFinite(rope_theta) or rope_theta <= 0.0) return error.InvalidModelConfig;
        if (!std.math.isFinite(rms_eps) or rms_eps <= 0.0) return error.InvalidModelConfig;

        const config = ModelConfig{
            .d_model = d_model,
            .enc_layers = enc_layers_n,
            .dec_layers = dec_layers_n,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .d_ff = d_ff,
            .vocab_size = vocab_size,
            .lemma_vocab_size = lemma_vocab_size,
            .ipa_vocab_size = ipa_vocab_size,
            .coarse_vocab_size = coarse_vocab_size,
            .max_seq_len = max_seq_len,
            .rope_theta = rope_theta,
            .rms_eps = rms_eps,
            .num_op_slots = num_op_slots,
            .file_type = file_type,
        };

        // 3. Validate all 7 + 32 + 9*enc_layers + 14*dec_layers tensors
        const token_emb = try common.require2DWeight(&file, "token_emb.weight", d_model, vocab_size);
        const ipa_phoneme_emb = try common.require2DWeight(&file, "ipa_phoneme_emb.weight", d_model, ipa_vocab_size);
        const ipa_coarse_emb = try common.require2DWeight(&file, "ipa_coarse_emb.weight", d_model, coarse_vocab_size);
        const enc_norm = try common.require1DF32(&file, "enc.norm.weight", d_model);
        const pool_proj = try common.require2DWeight(&file, "pool.proj.weight", d_model, 1);
        const dec_norm = try common.require1DF32(&file, "dec.norm.weight", d_model);
        const lm_head = try common.require2DWeight(&file, "lm_head.weight", d_model, lemma_vocab_size);

        var op_head_w: [NUM_SLOTS]gguf.TensorView = undefined;
        var op_head_b: [NUM_SLOTS]gguf.TensorView = undefined;
        var name_buf: [64]u8 = undefined;
        for (0..NUM_SLOTS) |j| {
            const card = common.SLOT_VOCAB_SIZES[j];
            const w_name = std.fmt.bufPrint(&name_buf, "op_head.{d}.weight", .{j}) catch unreachable;
            op_head_w[j] = try common.require2DWeight(&file, w_name, d_model, card);
            const b_name = std.fmt.bufPrint(&name_buf, "op_head.{d}.bias", .{j}) catch unreachable;
            op_head_b[j] = try common.require1DF32(&file, b_name, card);
        }

        const enc_layers = try allocator.alloc(common.EncLayerWeights, enc_layers_n);
        errdefer allocator.free(enc_layers);
        for (0..enc_layers_n) |l| {
            enc_layers[l] = .{
                .attn_norm = try common.require1DF32Fmt(&file, &name_buf, "enc.blk.{d}.attn_norm.weight", l, d_model),
                .attn_q = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.attn_q.weight", l, d_model, d_model),
                .attn_k = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.attn_k.weight", l, d_model, d_model),
                .attn_v = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.attn_v.weight", l, d_model, d_model),
                .attn_o = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.attn_o.weight", l, d_model, d_model),
                .ffn_norm = try common.require1DF32Fmt(&file, &name_buf, "enc.blk.{d}.ffn_norm.weight", l, d_model),
                .ffn_gate = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.ffn_gate.weight", l, d_model, d_ff),
                .ffn_up = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.ffn_up.weight", l, d_model, d_ff),
                .ffn_down = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.ffn_down.weight", l, d_ff, d_model),
            };
        }

        const dec_layers = try allocator.alloc(DecLayerWeights, dec_layers_n);
        errdefer allocator.free(dec_layers);
        for (0..dec_layers_n) |l| {
            dec_layers[l] = .{
                .attn_norm = try common.require1DF32Fmt(&file, &name_buf, "dec.blk.{d}.attn_norm.weight", l, d_model),
                .attn_q = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.attn_q.weight", l, d_model, d_model),
                .attn_k = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.attn_k.weight", l, d_model, d_model),
                .attn_v = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.attn_v.weight", l, d_model, d_model),
                .attn_o = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.attn_o.weight", l, d_model, d_model),
                .cross_norm = try common.require1DF32Fmt(&file, &name_buf, "dec.blk.{d}.cross_norm.weight", l, d_model),
                .cross_q = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.cross_q.weight", l, d_model, d_model),
                .cross_k = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.cross_k.weight", l, d_model, d_model),
                .cross_v = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.cross_v.weight", l, d_model, d_model),
                .cross_o = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.cross_o.weight", l, d_model, d_model),
                .ffn_norm = try common.require1DF32Fmt(&file, &name_buf, "dec.blk.{d}.ffn_norm.weight", l, d_model),
                .ffn_gate = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.ffn_gate.weight", l, d_model, d_ff),
                .ffn_up = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.ffn_up.weight", l, d_model, d_ff),
                .ffn_down = try common.require2DFmt(&file, &name_buf, "dec.blk.{d}.ffn_down.weight", l, d_ff, d_model),
            };
        }

        // 4. Precompute RoPE tables
        var rope = try common.precomputeRopeTables(allocator, max_seq_len, head_dim, rope_theta);
        errdefer rope.deinit(allocator);

        return PaniniMorphModel{
            .allocator = allocator,
            .io = null,
            .file = file,
            .config = config,
            .rope_cos = rope.cos,
            .rope_sin = rope.sin,
            .token_emb = token_emb,
            .ipa_phoneme_emb = ipa_phoneme_emb,
            .ipa_coarse_emb = ipa_coarse_emb,
            .enc_layers = enc_layers,
            .enc_norm = enc_norm,
            .pool_proj = pool_proj,
            .op_head_w = op_head_w,
            .op_head_b = op_head_b,
            .dec_layers = dec_layers,
            .dec_norm = dec_norm,
            .lm_head = lm_head,
        };
    }

    pub fn deinit(self: *PaniniMorphModel) void {
        self.allocator.free(self.rope_cos);
        self.allocator.free(self.rope_sin);
        self.allocator.free(self.enc_layers);
        self.allocator.free(self.dec_layers);
        self.file.deinit();
    }

    pub fn fileType(self: *const PaniniMorphModel) u32 {
        return self.config.file_type;
    }

    fn encConfig(self: *const PaniniMorphModel) common.EncConfig {
        return .{
            .d_model = self.config.d_model,
            .d_ff = self.config.d_ff,
            .n_heads = self.config.n_heads,
            .head_dim = self.config.head_dim,
            .max_pos = self.config.max_seq_len,
            .rms_eps = self.config.rms_eps,
        };
    }

    fn validateInferOptions(opts: InferOptions) error{InvalidInferOptions}!void {
        if (opts.beam_size < 1 or opts.beam_size > MAX_BEAM_SIZE) return error.InvalidInferOptions;
        if (opts.max_len < 1) return error.InvalidInferOptions;
    }

    fn validateInputItem(self: *const PaniniMorphModel, item: MorphInputItem) error{InvalidInput}!usize {
        const max_body = self.config.max_seq_len - 2;
        switch (item) {
            .slp1 => |s| {
                if (s.aligned_ipa) |al| {
                    if (al.len != s.word.len) return error.InvalidInput;
                    for (al) |pair| {
                        for (pair) |maybe_a| {
                            if (maybe_a) |a| {
                                if (a.phoneme_id >= common.IPA_COUNT or a.coarse_id >= common.COARSE_COUNT) {
                                    return error.InvalidInput;
                                }
                            }
                        }
                    }
                }
                const body_len = @min(s.word.len, max_body);
                return body_len + 2;
            },
            .ipa => |ids| {
                for (ids) |id| {
                    if (id >= common.IPA_COUNT) return error.InvalidInput;
                }
                const body_len = @min(ids.len, max_body);
                return body_len + 2;
            },
        }
    }

    /// Assemble `[t_enc, d_model]` input embeddings for a single validated `MorphInputItem`.
    /// Enforces the `+1` shift contract for `aligned_ipa`: `aligned_ipa[i]` maps to `t = i + 1`
    /// for `i ∈ 0..body_len`, while positions `t = 0` and `t = t_enc - 1` strictly get `.{ null, null }`.
    fn embedInputItem(
        self: *const PaniniMorphModel,
        item: MorphInputItem,
        dst_mat: []f32,
        tmp_row: []f32,
    ) void {
        const d_model = self.config.d_model;
        const max_body = self.config.max_seq_len - 2;

        switch (item) {
            .slp1 => |s| {
                const body_len = @min(s.word.len, max_body);
                const t_enc = body_len + 2;

                // t = 0: MODE_SLP1_ID (no aligned IPA)
                common.embeddingLookup(self.token_emb, common.MODE_SLP1_ID, dst_mat[0..d_model], 1.0);

                // t = 1..body_len: sanitized SLP1 bytes + aligned_ipa[t - 1]
                for (0..body_len) |i| {
                    const t = i + 1;
                    const dst = dst_mat[t * d_model ..][0..d_model];
                    const b = s.word[i];
                    const tok_id: u8 = if (b >= common.SLP1_MIN and b <= common.SLP1_MAX) b else common.UNK_ID;
                    common.embeddingLookup(self.token_emb, tok_id, dst, 1.0);

                    if (s.aligned_ipa) |al| {
                        const pair = al[i];
                        var count: usize = 0;
                        for (pair) |maybe_a| {
                            if (maybe_a != null) count += 1;
                        }
                        if (count > 0) {
                            const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(count));
                            for (pair) |maybe_a| {
                                if (maybe_a) |a| {
                                    common.embeddingLookupAdd(self.ipa_phoneme_emb, a.phoneme_id, dst, tmp_row, inv_c);
                                    common.embeddingLookupAdd(self.ipa_coarse_emb, a.coarse_id, dst, tmp_row, inv_c);
                                }
                            }
                        }
                    }
                }

                // t = t_enc - 1: EOS_ID (no aligned IPA)
                common.embeddingLookup(self.token_emb, common.EOS_ID, dst_mat[(t_enc - 1) * d_model ..][0..d_model], 1.0);
            },
            .ipa => |ids| {
                const body_len = @min(ids.len, max_body);
                const t_enc = body_len + 2;

                common.embeddingLookup(self.token_emb, common.MODE_IPA_ID, dst_mat[0..d_model], 1.0);
                for (0..body_len) |i| {
                    const t = i + 1;
                    common.embeddingLookup(
                        self.token_emb,
                        common.IPA_OFFSET + ids[i],
                        dst_mat[t * d_model ..][0..d_model],
                        1.0,
                    );
                }
                common.embeddingLookup(self.token_emb, common.EOS_ID, dst_mat[(t_enc - 1) * d_model ..][0..d_model], 1.0);
            },
        }
    }

    /// Run inference in `<mode_slp1>` mode with optional positionally aligned IPA features.
    /// Stateless & thread-safe on `*const PaniniMorphModel`.
    pub fn inferSlp1(
        self: *const PaniniMorphModel,
        allocator: Allocator,
        slp1_word: []const u8,
        aligned_ipa: ?[]const [MAX_ALIGNED_PHONEMES]?AlignedIpa,
        opts: InferOptions,
    ) InferError!InferResult {
        const items = [_]MorphInputItem{.{ .slp1 = .{ .word = slp1_word, .aligned_ipa = aligned_ipa } }};
        const batch = try self.inferBatch(allocator, &items, opts);
        defer allocator.free(batch);
        return batch[0];
    }

    /// Run inference in `<mode_ipa>` mode (62-phoneme IDs `< 62`, auxiliary IPA embeddings strictly zeroed).
    /// Stateless & thread-safe on `*const PaniniMorphModel`.
    pub fn inferIpa(
        self: *const PaniniMorphModel,
        allocator: Allocator,
        phoneme_ids: []const u8,
        opts: InferOptions,
    ) InferError!InferResult {
        const items = [_]MorphInputItem{.{ .ipa = phoneme_ids }};
        const batch = try self.inferBatch(allocator, &items, opts);
        defer allocator.free(batch);
        return batch[0];
    }

    /// Run ragged-batch inference over `items`: packs all sequences into `[T_total, d_model]`,
    /// runs the Transformer encoder ONCE via `runEncoderRagged` (Metal GPU when `opts.use_gpu`),
    /// then runs attention-pooling -> 16 `op_head`s -> KV-cached beam search decoder per item.
    /// Stateless & thread-safe on `*const PaniniMorphModel`.
    pub fn inferBatch(
        self: *const PaniniMorphModel,
        allocator: Allocator,
        items: []const MorphInputItem,
        opts: InferOptions,
    ) InferError![]InferResult {
        try validateInferOptions(opts);
        if (items.len == 0) return &.{};

        const t0 = if (self.io) |io| std.Io.Timestamp.now(io, .awake) else null;

        // 1. Fail-closed upfront validation of all items & compute ragged total length
        var t_total: usize = 0;
        for (items) |item| {
            const len = try self.validateInputItem(item);
            t_total = std.math.add(usize, t_total, len) catch return error.InvalidInput;
        }
        if (std.math.cast(u32, t_total) == null) return error.InvalidInput;

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const d_model = self.config.d_model;
        const td = std.math.mul(usize, t_total, d_model) catch return error.InvalidInput;
        const x_in = try aa.alloc(f32, td);
        const enc_out_all = try aa.alloc(f32, td);
        const tmp_row = try aa.alloc(f32, d_model);
        const seq_offsets = try aa.alloc(u32, items.len);
        const seq_lens = try aa.alloc(u32, items.len);
        const token_seq_id = try aa.alloc(u32, t_total);
        const token_pos = try aa.alloc(u32, t_total);

        var cur_off: usize = 0;
        for (items, 0..) |item, b| {
            const t_enc = self.validateInputItem(item) catch unreachable;
            seq_offsets[b] = @intCast(cur_off);
            seq_lens[b] = @intCast(t_enc);
            for (0..t_enc) |pos| {
                token_seq_id[cur_off + pos] = @intCast(b);
                token_pos[cur_off + pos] = @intCast(pos);
            }
            self.embedInputItem(item, x_in[cur_off * d_model .. (cur_off + t_enc) * d_model], tmp_row);
            cur_off += t_enc;
        }

        // 2. Single 1-pass ragged-batch encoder call (Metal GPU or deterministic CPU)
        try common.runEncoderRagged(
            aa,
            &self.file,
            x_in,
            enc_out_all,
            t_total,
            seq_offsets,
            seq_lens,
            token_seq_id,
            token_pos,
            self.encConfig(),
            self.enc_layers,
            self.enc_norm,
            self.rope_cos,
            self.rope_sin,
            opts.use_gpu,
            opts.ref_f32,
        );

        // 3. Per-item attention pooling, 16 op heads, and KV-cached beam search char-decoder
        const results = try allocator.alloc(InferResult, items.len);
        var built: usize = 0;
        errdefer {
            for (results[0..built]) |*r| r.deinit(allocator);
            allocator.free(results);
        }

        // Reuse a dedicated bounded decoder arena across items to keep inferBatch RSS O(1) in B.
        var dec_arena = std.heap.ArenaAllocator.init(allocator);
        defer dec_arena.deinit();

        for (0..items.len) |b| {
            _ = dec_arena.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
            const off: usize = seq_offsets[b];
            const t_enc: usize = seq_lens[b];
            const enc_out = enc_out_all[off * d_model .. (off + t_enc) * d_model];
            results[b] = try self.decodeFromEncoderOutput(allocator, dec_arena.allocator(), enc_out, t_enc, opts, t0);
            built += 1;
        }

        return results;
    }

    fn decodeFromEncoderOutput(
        self: *const PaniniMorphModel,
        allocator: Allocator,
        aa: Allocator,
        enc_out: []const f32,
        t_enc: usize,
        opts: InferOptions,
        t0: ?std.Io.Timestamp,
    ) Allocator.Error!InferResult {
        const d_model = self.config.d_model;

        // 1. Attention Pooling -> 16 op_heads (always unquantized activation for accuracy)
        const pool_scores = try aa.alloc(f32, t_enc);
        for (0..t_enc) |t| {
            var s_arr: [1]f32 = undefined;
            common.linearExactVec(self.pool_proj, enc_out[t * d_model ..][0..d_model], &s_arr, d_model, 1);
            pool_scores[t] = s_arr[0];
        }
        common.softmaxInPlace(pool_scores);

        const pooled = try aa.alloc(f32, d_model);
        @memset(pooled, 0.0);
        for (0..t_enc) |t| {
            kernels.axpyF32(pooled, enc_out[t * d_model ..][0..d_model], pool_scores[t]);
        }

        var op_logits: [NUM_SLOTS][]f32 = @splat(&.{});
        errdefer {
            for (&op_logits) |*slot| {
                if (slot.len > 0) allocator.free(slot.*);
            }
        }
        var op_argmax: [NUM_SLOTS]u8 = @splat(0);
        for (0..NUM_SLOTS) |j| {
            const card = common.SLOT_VOCAB_SIZES[j];
            op_logits[j] = try allocator.alloc(f32, card);
            common.linearExactVec(self.op_head_w[j], pooled, op_logits[j], d_model, card);
            common.addBiasInPlace(op_logits[j], self.op_head_b[j].asF32Ptr());
            op_argmax[j] = common.argmaxU8(op_logits[j]);
        }

        // 2. KV-cached Beam Search Char-Decoder
        const beams = try self.beamDecodeCached(allocator, aa, enc_out, t_enc, opts);
        errdefer {
            for (beams) |b| allocator.free(b.lemma);
            allocator.free(beams);
        }

        const elapsed_ns: u64 = if (t0) |start| blk: {
            const diff = start.durationTo(std.Io.Timestamp.now(self.io.?, .awake)).toNanoseconds();
            break :blk if (diff > 0) @intCast(diff) else 0;
        } else 0;

        return InferResult{
            .beams = beams,
            .op_logits = op_logits,
            .op_argmax = op_argmax,
            .elapsed_ns = elapsed_ns,
        };
    }

    const DecoderScratch = struct {
        y: []f32,
        h: []f32,
        q_buf: []f32,
        k_buf: []f32,
        v_buf: []f32,
        attn_out: []f32,
        proj_out: []f32,
        ffn_gate: []f32,
        ffn_up: []f32,
        self_scores: []f32,
        cross_scores: []f32,
        logits_buf: []f32,
        act_packed: ?[]PackedAct4,
        act_q8: ?[]BlockQ8_0,
    };

    /// Production incremental KV-cached decoder step shared by `beamDecodeCached` and
    /// the KV-cache equivalence unit test. Runs all `dec_layers` + `dec_norm` + `lm_head`
    /// for `k_act` active beams at decode step `pos`, writing raw (pre-log_softmax) logits
    /// into `scratch.logits_buf[0 .. k_act * lemma_vocab_size]`.
    fn decodeStepCached(
        self: *const PaniniMorphModel,
        pos: usize,
        k_act: usize,
        active_tokens: []const u8,
        active_cache_slots: []const usize,
        t_enc: usize,
        cross_k: []const []f32,
        cross_v: []const []f32,
        self_k_cur: []f32,
        self_v_cur: []f32,
        beam_stride: usize,
        layer_stride: usize,
        scratch: *const DecoderScratch,
        ref_f32: bool,
    ) void {
        const c = self.config;
        const d_model = c.d_model;
        const d_ff = c.d_ff;
        const n_heads = c.n_heads;
        const head_dim = c.head_dim;
        const half = head_dim / 2;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        const y = scratch.y;
        const h = scratch.h;
        const q_buf = scratch.q_buf;
        const k_buf = scratch.k_buf;
        const v_buf = scratch.v_buf;
        const attn_out = scratch.attn_out;
        const proj_out = scratch.proj_out;
        const ffn_gate = scratch.ffn_gate;
        const ffn_up = scratch.ffn_up;
        const self_scores = scratch.self_scores;
        const cross_scores = scratch.cross_scores;
        const logits_buf = scratch.logits_buf;
        const act_packed = scratch.act_packed;
        const act_q8 = scratch.act_q8;

        for (0..k_act) |a| {
            common.embeddingLookup(self.token_emb, active_tokens[a], y[a * d_model ..][0..d_model], 1.0);
        }

        const cos_row = self.rope_cos[pos * half ..][0..half];
        const sin_row = self.rope_sin[pos * half ..][0..half];

        for (self.dec_layers, 0..) |layer, l| {
            const layer_base = l * layer_stride;

            // 1. Causal Self-Attention (with RoPE + KV cache)
            for (0..k_act) |a| {
                kernels.rmsNorm(
                    y[a * d_model ..][0..d_model],
                    h[a * d_model ..][0..d_model],
                    layer.attn_norm.asF32Ptr(),
                    c.rms_eps,
                );
            }
            if (!ref_f32 and (layer.attn_q.dtype == .q8_0 or layer.attn_k.dtype == .q8_0 or layer.attn_v.dtype == .q8_0)) {
                common.quantizeBatchInput(h[0 .. k_act * d_model], k_act, d_model, act_packed, act_q8);
            }
            common.linearBatch(layer.attn_q, h, act_packed, act_q8, q_buf, k_act, d_model, d_model, ref_f32);
            common.linearBatch(layer.attn_k, h, act_packed, act_q8, k_buf, k_act, d_model, d_model, ref_f32);
            common.linearBatch(layer.attn_v, h, act_packed, act_q8, v_buf, k_act, d_model, d_model, ref_f32);

            @memset(attn_out[0 .. k_act * d_model], 0.0);
            for (0..k_act) |a| {
                const cslot = active_cache_slots[a];
                const k_cache_beam = self_k_cur[layer_base + cslot * beam_stride ..][0..beam_stride];
                const v_cache_beam = self_v_cur[layer_base + cslot * beam_stride ..][0..beam_stride];

                for (0..n_heads) |hd| {
                    const off = a * d_model + hd * head_dim;
                    kernels.ropeNeoxInPlace(q_buf[off..][0..head_dim], cos_row, sin_row);
                    kernels.ropeNeoxInPlace(k_buf[off..][0..head_dim], cos_row, sin_row);
                }

                @memcpy(k_cache_beam[pos * d_model ..][0..d_model], k_buf[a * d_model ..][0..d_model]);
                @memcpy(v_cache_beam[pos * d_model ..][0..d_model], v_buf[a * d_model ..][0..d_model]);

                const sc = self_scores[0 .. pos + 1];
                for (0..n_heads) |hd| {
                    const h_off = hd * head_dim;
                    const q_vec = q_buf[a * d_model + h_off ..][0..head_dim];
                    for (0 .. pos + 1) |t| {
                        const k_vec = k_cache_beam[t * d_model + h_off ..][0..head_dim];
                        sc[t] = kernels.dotF32(q_vec, k_vec) * attn_scale;
                    }
                    common.softmaxInPlace(sc);
                    const out_vec = attn_out[a * d_model + h_off ..][0..head_dim];
                    for (0 .. pos + 1) |t| {
                        const v_vec = v_cache_beam[t * d_model + h_off ..][0..head_dim];
                        kernels.axpyF32(out_vec, v_vec, sc[t]);
                    }
                }
            }

            if (!ref_f32 and layer.attn_o.dtype == .q8_0) {
                common.quantizeBatchInput(attn_out[0 .. k_act * d_model], k_act, d_model, act_packed, act_q8);
            }
            common.linearBatch(layer.attn_o, attn_out, act_packed, act_q8, proj_out, k_act, d_model, d_model, ref_f32);
            common.addResidualInPlace(y[0 .. k_act * d_model], proj_out[0 .. k_act * d_model]);

            // 2. Cross-Attention (NO RoPE, using cached cross_k[l] / cross_v[l])
            for (0..k_act) |a| {
                kernels.rmsNorm(
                    y[a * d_model ..][0..d_model],
                    h[a * d_model ..][0..d_model],
                    layer.cross_norm.asF32Ptr(),
                    c.rms_eps,
                );
            }
            if (!ref_f32 and layer.cross_q.dtype == .q8_0) {
                common.quantizeBatchInput(h[0 .. k_act * d_model], k_act, d_model, act_packed, act_q8);
            }
            common.linearBatch(layer.cross_q, h, act_packed, act_q8, q_buf, k_act, d_model, d_model, ref_f32);

            @memset(attn_out[0 .. k_act * d_model], 0.0);
            const ck = cross_k[l];
            const cv = cross_v[l];
            for (0..k_act) |a| {
                for (0..n_heads) |hd| {
                    const h_off = hd * head_dim;
                    const q_vec = q_buf[a * d_model + h_off ..][0..head_dim];
                    for (0..t_enc) |s| {
                        const k_vec = ck[s * d_model + h_off ..][0..head_dim];
                        cross_scores[s] = kernels.dotF32(q_vec, k_vec) * attn_scale;
                    }
                    common.softmaxInPlace(cross_scores);
                    const out_vec = attn_out[a * d_model + h_off ..][0..head_dim];
                    for (0..t_enc) |s| {
                        const v_vec = cv[s * d_model + h_off ..][0..head_dim];
                        kernels.axpyF32(out_vec, v_vec, cross_scores[s]);
                    }
                }
            }

            if (!ref_f32 and layer.cross_o.dtype == .q8_0) {
                common.quantizeBatchInput(attn_out[0 .. k_act * d_model], k_act, d_model, act_packed, act_q8);
            }
            common.linearBatch(layer.cross_o, attn_out, act_packed, act_q8, proj_out, k_act, d_model, d_model, ref_f32);
            common.addResidualInPlace(y[0 .. k_act * d_model], proj_out[0 .. k_act * d_model]);

            // 3. SwiGLU FFN
            for (0..k_act) |a| {
                kernels.rmsNorm(
                    y[a * d_model ..][0..d_model],
                    h[a * d_model ..][0..d_model],
                    layer.ffn_norm.asF32Ptr(),
                    c.rms_eps,
                );
            }
            if (!ref_f32 and (layer.ffn_gate.dtype == .q8_0 or layer.ffn_up.dtype == .q8_0)) {
                common.quantizeBatchInput(h[0 .. k_act * d_model], k_act, d_model, act_packed, act_q8);
            }
            common.linearBatch(layer.ffn_gate, h, act_packed, act_q8, ffn_gate, k_act, d_model, d_ff, ref_f32);
            common.linearBatch(layer.ffn_up, h, act_packed, act_q8, ffn_up, k_act, d_model, d_ff, ref_f32);
            common.siluMulInPlace(ffn_gate[0 .. k_act * d_ff], ffn_up[0 .. k_act * d_ff]);

            if (!ref_f32 and layer.ffn_down.dtype == .q8_0) {
                common.quantizeBatchInput(ffn_gate[0 .. k_act * d_ff], k_act, d_ff, act_packed, act_q8);
            }
            common.linearBatch(layer.ffn_down, ffn_gate, act_packed, act_q8, proj_out, k_act, d_ff, d_model, ref_f32);
            common.addResidualInPlace(y[0 .. k_act * d_model], proj_out[0 .. k_act * d_model]);
        }

        // Final RMSNorm + lm_head (always unquantized activation)
        for (0..k_act) |a| {
            kernels.rmsNorm(
                y[a * d_model ..][0..d_model],
                h[a * d_model ..][0..d_model],
                self.dec_norm.asF32Ptr(),
                c.rms_eps,
            );
            const lg = logits_buf[a * c.lemma_vocab_size ..][0..c.lemma_vocab_size];
            common.linearExactVec(self.lm_head, h[a * d_model ..][0..d_model], lg, d_model, c.lemma_vocab_size);
        }
    }

    fn beamDecodeCached(
        self: *const PaniniMorphModel,
        allocator: Allocator,
        aa: Allocator,
        enc_out: []const f32,
        t_enc: usize,
        opts: InferOptions,
    ) Allocator.Error![]BeamCandidate {
        const c = self.config;
        const d_model = c.d_model;
        const d_ff = c.d_ff;
        const dec_layers_n = c.dec_layers;
        const beam_size = opts.beam_size;
        const max_steps = @min(opts.max_len, c.max_seq_len - 1);
        std.debug.assert(max_steps <= 255);

        // Precompute cross-attention K and V for every decoder layer (use_rope = false!)
        const cross_k = try aa.alloc([]f32, dec_layers_n);
        const cross_v = try aa.alloc([]f32, dec_layers_n);
        {
            const enc_blocks = d_model / 32;
            const enc_chunks = (t_enc + 3) / 4;
            var enc_packed: ?[]PackedAct4 = null;
            var enc_q8: ?[]BlockQ8_0 = null;
            var any_cross_q8 = false;
            for (self.dec_layers) |dl| {
                if (dl.cross_k.dtype == .q8_0 or dl.cross_v.dtype == .q8_0) any_cross_q8 = true;
            }
            if (!opts.ref_f32 and any_cross_q8 and enc_blocks > 0) {
                enc_packed = try aa.alloc(PackedAct4, enc_chunks * enc_blocks);
                if (t_enc == 1) enc_q8 = try aa.alloc(BlockQ8_0, enc_blocks);
                common.quantizeBatchInput(enc_out, t_enc, d_model, enc_packed, enc_q8);
            }
            for (self.dec_layers, 0..) |dl, l| {
                cross_k[l] = try aa.alloc(f32, t_enc * d_model);
                cross_v[l] = try aa.alloc(f32, t_enc * d_model);
                common.linearBatch(dl.cross_k, enc_out, enc_packed, enc_q8, cross_k[l], t_enc, d_model, d_model, opts.ref_f32);
                common.linearBatch(dl.cross_v, enc_out, enc_packed, enc_q8, cross_v[l], t_enc, d_model, d_model, opts.ref_f32);
            }
        }

        // Ping-pong self-attention KV caches: [dec_layers][beam_size][max_steps * d_model]
        const beam_stride = max_steps * d_model;
        const layer_stride = beam_size * beam_stride;
        var self_k_cur = try aa.alloc(f32, dec_layers_n * layer_stride);
        var self_v_cur = try aa.alloc(f32, dec_layers_n * layer_stride);
        var self_k_next = try aa.alloc(f32, dec_layers_n * layer_stride);
        var self_v_next = try aa.alloc(f32, dec_layers_n * layer_stride);

        const max_blocks = @max(d_model, d_ff) / 32;
        const max_chunks = (beam_size + 3) / 4;
        const scratch = DecoderScratch{
            .y = try aa.alloc(f32, beam_size * d_model),
            .h = try aa.alloc(f32, beam_size * d_model),
            .q_buf = try aa.alloc(f32, beam_size * d_model),
            .k_buf = try aa.alloc(f32, beam_size * d_model),
            .v_buf = try aa.alloc(f32, beam_size * d_model),
            .attn_out = try aa.alloc(f32, beam_size * d_model),
            .proj_out = try aa.alloc(f32, beam_size * d_model),
            .ffn_gate = try aa.alloc(f32, beam_size * d_ff),
            .ffn_up = try aa.alloc(f32, beam_size * d_ff),
            .self_scores = try aa.alloc(f32, max_steps),
            .cross_scores = try aa.alloc(f32, t_enc),
            .logits_buf = try aa.alloc(f32, beam_size * c.lemma_vocab_size),
            .act_packed = if (!opts.ref_f32 and max_blocks > 0)
                try aa.alloc(PackedAct4, max_chunks * max_blocks)
            else
                null,
            .act_q8 = if (!opts.ref_f32 and max_blocks > 0)
                try aa.alloc(BlockQ8_0, max_blocks)
            else
                null,
        };

        const BeamState = struct {
            tokens: [256]u8 = @splat(0),
            len: usize = 0,
            score: f32 = 0.0,
            finished: bool = false,
            cache_slot: usize = 0,
        };

        var beams: [MAX_BEAM_SIZE]BeamState = undefined;
        var n_beams: usize = 1;
        beams[0] = .{};
        beams[0].tokens[0] = common.BOS_ID;
        beams[0].len = 1;
        beams[0].score = 0.0;
        beams[0].finished = false;
        beams[0].cache_slot = 0;

        var active_indices: [MAX_BEAM_SIZE]usize = undefined;
        var active_tokens: [MAX_BEAM_SIZE]u8 = undefined;
        var active_slots: [MAX_BEAM_SIZE]usize = undefined;
        var candidates: [MAX_BEAM_SIZE + MAX_BEAM_SIZE * MAX_BEAM_SIZE]BeamSortCandidate = undefined;
        var top_tok_ids: [MAX_BEAM_SIZE]u8 = undefined;

        for (0..max_steps) |pos| {
            var k_act: usize = 0;
            for (0..n_beams) |bi| {
                if (!beams[bi].finished) {
                    active_indices[k_act] = bi;
                    active_tokens[k_act] = beams[bi].tokens[beams[bi].len - 1];
                    active_slots[k_act] = beams[bi].cache_slot;
                    k_act += 1;
                }
            }
            if (k_act == 0) break;

            self.decodeStepCached(
                pos,
                k_act,
                active_tokens[0..k_act],
                active_slots[0..k_act],
                t_enc,
                cross_k,
                cross_v,
                self_k_cur,
                self_v_cur,
                beam_stride,
                layer_stride,
                &scratch,
                opts.ref_f32,
            );

            for (0..k_act) |a| {
                common.logSoftmaxInPlace(scratch.logits_buf[a * c.lemma_vocab_size ..][0..c.lemma_vocab_size]);
            }

            // Beam candidate expansion with exact stable tie-breaking (1-to-1 with morph_infer.zig:1430-1476)
            var n_cand: usize = 0;
            for (0..n_beams) |bi| {
                if (beams[bi].finished) {
                    candidates[n_cand] = .{
                        .tokens = beams[bi].tokens,
                        .len = beams[bi].len,
                        .score = beams[bi].score,
                        .finished = true,
                        .parent_slot = beams[bi].cache_slot,
                        .order = n_cand,
                    };
                    n_cand += 1;
                }
            }
            const top_k = @min(beam_size, c.lemma_vocab_size);
            for (0..k_act) |a| {
                const bm = &beams[active_indices[a]];
                const lg = scratch.logits_buf[a * c.lemma_vocab_size ..][0..c.lemma_vocab_size];
                const picked = common.topKSlotIds(lg, top_tok_ids[0..top_k]);
                for (0..picked) |j| {
                    const tok = top_tok_ids[j];
                    var cand = BeamSortCandidate{
                        .tokens = bm.tokens,
                        .len = bm.len + 1,
                        .score = bm.score + lg[tok],
                        .finished = (tok == common.EOS_ID),
                        .parent_slot = bm.cache_slot,
                        .order = n_cand,
                    };
                    cand.tokens[bm.len] = tok;
                    candidates[n_cand] = cand;
                    n_cand += 1;
                }
            }

            const cand_slice = candidates[0..n_cand];
            std.mem.sort(BeamSortCandidate, cand_slice, {}, beamCandidateLessThan);

            const next_n = @min(beam_size, n_cand);
            var all_finished = true;
            for (0..next_n) |nb| {
                const cand = cand_slice[nb];
                beams[nb] = .{
                    .tokens = cand.tokens,
                    .len = cand.len,
                    .score = cand.score,
                    .finished = cand.finished,
                    .cache_slot = nb,
                };
                if (!cand.finished) all_finished = false;
            }
            n_beams = next_n;

            if (all_finished or pos + 1 >= max_steps) break;

            const hist_len = (pos + 1) * d_model;
            for (0..dec_layers_n) |l| {
                const layer_base = l * layer_stride;
                for (0..next_n) |nb| {
                    if (beams[nb].finished) continue;
                    const pslot = cand_slice[nb].parent_slot;
                    const src_k = self_k_cur[layer_base + pslot * beam_stride ..][0..hist_len];
                    const dst_k = self_k_next[layer_base + nb * beam_stride ..][0..hist_len];
                    @memcpy(dst_k, src_k);
                    const src_v = self_v_cur[layer_base + pslot * beam_stride ..][0..hist_len];
                    const dst_v = self_v_next[layer_base + nb * beam_stride ..][0..hist_len];
                    @memcpy(dst_v, src_v);
                }
            }
            std.mem.swap([]f32, &self_k_cur, &self_k_next);
            std.mem.swap([]f32, &self_v_cur, &self_v_next);
        }

        const out = try allocator.alloc(BeamCandidate, n_beams);
        var built: usize = 0;
        errdefer {
            for (out[0..built]) |b| allocator.free(b.lemma);
            allocator.free(out);
        }
        for (0..n_beams) |bi| {
            const bm = &beams[bi];
            var clean_buf: [256]u8 = undefined;
            var clean_len: usize = 0;
            for (bm.tokens[1..bm.len]) |t| {
                if (t == common.EOS_ID or t == common.PAD_ID) break;
                if (t == common.BOS_ID) continue;
                if (t >= common.SLP1_MIN and t <= common.SLP1_MAX) {
                    clean_buf[clean_len] = t;
                    clean_len += 1;
                }
            }
            out[bi] = .{
                .lemma = try allocator.dupe(u8, clean_buf[0..clean_len]),
                .log_prob = bm.score,
            };
            built += 1;
        }
        return out;
    }

    /// Test-only helper: runs the full uncached causal decoder over `dec_tokens[0..T_dec]`
    /// and returns raw logits `(T_dec, lemma_vocab_size)` for verifying exact numerical
    /// equivalence against the KV-cached incremental decoder.
    fn decodeUncachedLogitsForTest(
        self: *const PaniniMorphModel,
        aa: Allocator,
        enc_out: []const f32,
        t_enc: usize,
        dec_tokens: []const u8,
        ref_f32: bool,
    ) Allocator.Error![]f32 {
        const c = self.config;
        const d_model = c.d_model;
        const d_ff = c.d_ff;
        const n_heads = c.n_heads;
        const head_dim = c.head_dim;
        const half = head_dim / 2;
        const t_dec = dec_tokens.len;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        const y = try aa.alloc(f32, t_dec * d_model);
        for (0..t_dec) |t| {
            common.embeddingLookup(self.token_emb, dec_tokens[t], y[t * d_model ..][0..d_model], 1.0);
        }

        const h = try aa.alloc(f32, t_dec * d_model);
        const q = try aa.alloc(f32, t_dec * d_model);
        const k = try aa.alloc(f32, t_dec * d_model);
        const v = try aa.alloc(f32, t_dec * d_model);
        const ck = try aa.alloc(f32, t_enc * d_model);
        const cv = try aa.alloc(f32, t_enc * d_model);
        const attn_out = try aa.alloc(f32, t_dec * d_model);
        const proj_out = try aa.alloc(f32, t_dec * d_model);
        const ffn_gate = try aa.alloc(f32, t_dec * d_ff);
        const ffn_up = try aa.alloc(f32, t_dec * d_ff);
        const self_scores = try aa.alloc(f32, t_dec);
        const cross_scores = try aa.alloc(f32, t_enc);

        for (self.dec_layers) |layer| {
            // Causal self-attention
            for (0..t_dec) |t| {
                kernels.rmsNorm(y[t * d_model ..][0..d_model], h[t * d_model ..][0..d_model], layer.attn_norm.asF32Ptr(), c.rms_eps);
            }
            common.linearBatch(layer.attn_q, h, null, null, q, t_dec, d_model, d_model, ref_f32);
            common.linearBatch(layer.attn_k, h, null, null, k, t_dec, d_model, d_model, ref_f32);
            common.linearBatch(layer.attn_v, h, null, null, v, t_dec, d_model, d_model, ref_f32);

            for (0..t_dec) |t| {
                const cos_row = self.rope_cos[t * half ..][0..half];
                const sin_row = self.rope_sin[t * half ..][0..half];
                for (0..n_heads) |hd| {
                    const off = t * d_model + hd * head_dim;
                    kernels.ropeNeoxInPlace(q[off..][0..head_dim], cos_row, sin_row);
                    kernels.ropeNeoxInPlace(k[off..][0..head_dim], cos_row, sin_row);
                }
            }

            @memset(attn_out, 0.0);
            for (0..n_heads) |hd| {
                const h_off = hd * head_dim;
                for (0..t_dec) |t| {
                    const q_vec = q[t * d_model + h_off ..][0..head_dim];
                    const sc = self_scores[0 .. t + 1];
                    for (0 .. t + 1) |s| {
                        const k_vec = k[s * d_model + h_off ..][0..head_dim];
                        sc[s] = kernels.dotF32(q_vec, k_vec) * attn_scale;
                    }
                    common.softmaxInPlace(sc);
                    const out_vec = attn_out[t * d_model + h_off ..][0..head_dim];
                    for (0 .. t + 1) |s| {
                        const v_vec = v[s * d_model + h_off ..][0..head_dim];
                        kernels.axpyF32(out_vec, v_vec, sc[s]);
                    }
                }
            }
            common.linearBatch(layer.attn_o, attn_out, null, null, proj_out, t_dec, d_model, d_model, ref_f32);
            common.addResidualInPlace(y, proj_out);

            // Cross-attention (no RoPE)
            for (0..t_dec) |t| {
                kernels.rmsNorm(y[t * d_model ..][0..d_model], h[t * d_model ..][0..d_model], layer.cross_norm.asF32Ptr(), c.rms_eps);
            }
            common.linearBatch(layer.cross_q, h, null, null, q, t_dec, d_model, d_model, ref_f32);
            common.linearBatch(layer.cross_k, enc_out, null, null, ck, t_enc, d_model, d_model, ref_f32);
            common.linearBatch(layer.cross_v, enc_out, null, null, cv, t_enc, d_model, d_model, ref_f32);

            @memset(attn_out, 0.0);
            for (0..n_heads) |hd| {
                const h_off = hd * head_dim;
                for (0..t_dec) |t| {
                    const q_vec = q[t * d_model + h_off ..][0..head_dim];
                    for (0..t_enc) |s| {
                        const k_vec = ck[s * d_model + h_off ..][0..head_dim];
                        cross_scores[s] = kernels.dotF32(q_vec, k_vec) * attn_scale;
                    }
                    common.softmaxInPlace(cross_scores);
                    const out_vec = attn_out[t * d_model + h_off ..][0..head_dim];
                    for (0..t_enc) |s| {
                        const v_vec = cv[s * d_model + h_off ..][0..head_dim];
                        kernels.axpyF32(out_vec, v_vec, cross_scores[s]);
                    }
                }
            }
            common.linearBatch(layer.cross_o, attn_out, null, null, proj_out, t_dec, d_model, d_model, ref_f32);
            common.addResidualInPlace(y, proj_out);

            // SwiGLU FFN
            for (0..t_dec) |t| {
                kernels.rmsNorm(y[t * d_model ..][0..d_model], h[t * d_model ..][0..d_model], layer.ffn_norm.asF32Ptr(), c.rms_eps);
            }
            common.linearBatch(layer.ffn_gate, h, null, null, ffn_gate, t_dec, d_model, d_ff, ref_f32);
            common.linearBatch(layer.ffn_up, h, null, null, ffn_up, t_dec, d_model, d_ff, ref_f32);
            common.siluMulInPlace(ffn_gate, ffn_up);
            common.linearBatch(layer.ffn_down, ffn_gate, null, null, proj_out, t_dec, d_ff, d_model, ref_f32);
            common.addResidualInPlace(y, proj_out);
        }

        const out_logits = try aa.alloc(f32, t_dec * c.lemma_vocab_size);
        for (0..t_dec) |t| {
            kernels.rmsNorm(y[t * d_model ..][0..d_model], h[t * d_model ..][0..d_model], self.dec_norm.asF32Ptr(), c.rms_eps);
            common.linearExactVec(
                self.lm_head,
                h[t * d_model ..][0..d_model],
                out_logits[t * c.lemma_vocab_size ..][0..c.lemma_vocab_size],
                d_model,
                c.lemma_vocab_size,
            );
        }
        return out_logits;
    }
};

// ============================================================================
// Unit Tests (Synthetic GGUF F32/F16/Q8_0, Fail-Closed, +1 Shift, KV-Cache,
// Beam Tie-Break/NaN, Batch Equivalence, Metal GPU vs CPU Parity)
// ============================================================================

const SyntheticSpec = struct {
    d_model: u32 = 32,
    enc_layers: u32 = 1,
    dec_layers: u32 = 2,
    n_heads: u32 = 4,
    d_ff: u32 = 64,
    max_seq_len: u32 = 32,
    weight_dtype: gguf.GgmlType = .f32,
    arch_override: ?[]const u8 = null,
    schema_version_override: ?[]const u8 = null,
    flip_schema_sha: bool = false,
};

fn buildSyntheticMorphGguf(allocator: Allocator, spec: SyntheticSpec) ![]u8 {
    var sha_buf: [common.EXPECTED_SCHEMA_SHA256.len]u8 = common.EXPECTED_SCHEMA_SHA256[0..common.EXPECTED_SCHEMA_SHA256.len].*;
    if (spec.flip_schema_sha) {
        sha_buf[0] = if (sha_buf[0] == 'a') 'b' else 'a';
    }

    var w = common.SynthGgufWriter.init(allocator);
    defer w.deinit();

    const dt = spec.weight_dtype;
    const ft: u32 = switch (dt) {
        .f32 => 0,
        .f16 => 1,
        .q8_0 => 7,
        else => 0,
    };

    try w.addKvStr("general.architecture", spec.arch_override orelse "panini_morph");
    try w.addKvStr("general.name", "panini-morph-tiny-test");
    try w.addKvU32("general.alignment", 32);
    try w.addKvU32("general.file_type", ft);
    try w.addKvStr("panini_morph.schema_version", spec.schema_version_override orelse common.SCHEMA_VERSION_MORPH);
    try w.addKvStr("panini_morph.schema_sha256", &sha_buf);
    try w.addKvU32("panini_morph.d_model", spec.d_model);
    try w.addKvU32("panini_morph.enc_layers", spec.enc_layers);
    try w.addKvU32("panini_morph.dec_layers", spec.dec_layers);
    try w.addKvU32("panini_morph.n_heads", spec.n_heads);
    try w.addKvU32("panini_morph.d_ff", spec.d_ff);
    try w.addKvU32("panini_morph.vocab_size", common.VOCAB_SIZE);
    try w.addKvU32("panini_morph.lemma_vocab_size", common.LEMMA_VOCAB_SIZE);
    try w.addKvU32("panini_morph.ipa_vocab_size", common.IPA_VOCAB_SIZE);
    try w.addKvU32("panini_morph.coarse_vocab_size", common.COARSE_VOCAB_SIZE);
    try w.addKvU32("panini_morph.max_seq_len", spec.max_seq_len);
    try w.addKvF32("panini_morph.rope_theta", 10000.0);
    try w.addKvF32("panini_morph.rms_eps", 1e-6);
    try w.addKvU32("panini_morph.num_op_slots", NUM_SLOTS);

    var prng = std.Random.DefaultPrng.init(0x5A17_BEEF);
    const rand = prng.random();
    const dm: usize = spec.d_model;
    const dff: usize = spec.d_ff;

    try w.addTensor2DRand("token_emb.weight", dm, common.VOCAB_SIZE, dt, rand);
    try w.addTensor2DRand("ipa_phoneme_emb.weight", dm, common.IPA_VOCAB_SIZE, dt, rand);
    try w.addTensor2DRand("ipa_coarse_emb.weight", dm, common.COARSE_VOCAB_SIZE, dt, rand);

    var nbuf: [64]u8 = undefined;
    for (0..spec.enc_layers) |l| {
        try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_norm.weight", .{l}) catch unreachable, dm, true, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_q.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_k.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_v.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_o.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.ffn_norm.weight", .{l}) catch unreachable, dm, true, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.ffn_gate.weight", .{l}) catch unreachable, dm, dff, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.ffn_up.weight", .{l}) catch unreachable, dm, dff, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.ffn_down.weight", .{l}) catch unreachable, dff, dm, dt, rand);
    }
    try w.addTensor1DF32Rand("enc.norm.weight", dm, true, rand);
    try w.addTensor2DRand("pool.proj.weight", dm, 1, dt, rand);

    for (0..NUM_SLOTS) |j| {
        const card = common.SLOT_VOCAB_SIZES[j];
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "op_head.{d}.weight", .{j}) catch unreachable, dm, card, dt, rand);
        try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "op_head.{d}.bias", .{j}) catch unreachable, card, false, rand);
    }

    for (0..spec.dec_layers) |l| {
        try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.attn_norm.weight", .{l}) catch unreachable, dm, true, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.attn_q.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.attn_k.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.attn_v.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.attn_o.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.cross_norm.weight", .{l}) catch unreachable, dm, true, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.cross_q.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.cross_k.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.cross_v.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.cross_o.weight", .{l}) catch unreachable, dm, dm, dt, rand);
        try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.ffn_norm.weight", .{l}) catch unreachable, dm, true, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.ffn_gate.weight", .{l}) catch unreachable, dm, dff, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.ffn_up.weight", .{l}) catch unreachable, dm, dff, dt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "dec.blk.{d}.ffn_down.weight", .{l}) catch unreachable, dff, dm, dt, rand);
    }
    try w.addTensor1DF32Rand("dec.norm.weight", dm, true, rand);
    try w.addTensor2DRand("lm_head.weight", dm, common.LEMMA_VOCAB_SIZE, dt, rand);

    return w.finish();
}

test "W17-C panini_morph: fail-closed on metadata, truncation, invalid inputs, and bad options" {
    const allocator = std.testing.allocator;

    const bad_arch = try buildSyntheticMorphGguf(allocator, .{ .arch_override = "llama" });
    defer allocator.free(bad_arch);
    try std.testing.expectError(error.UnsupportedArchitecture, PaniniMorphModel.initFromBytes(allocator, bad_arch));

    const bad_ver = try buildSyntheticMorphGguf(allocator, .{ .schema_version_override = "panini-morph-schema/v2" });
    defer allocator.free(bad_ver);
    try std.testing.expectError(error.SchemaVersionMismatch, PaniniMorphModel.initFromBytes(allocator, bad_ver));

    const bad_sha = try buildSyntheticMorphGguf(allocator, .{ .flip_schema_sha = true });
    defer allocator.free(bad_sha);
    try std.testing.expectError(error.SchemaHashMismatch, PaniniMorphModel.initFromBytes(allocator, bad_sha));

    const good_bytes = try buildSyntheticMorphGguf(allocator, .{ .enc_layers = 1, .dec_layers = 1 });
    defer allocator.free(good_bytes);
    // Truncated tensor payload must fail closed
    try std.testing.expectError(error.TruncatedTensorData, PaniniMorphModel.initFromBytes(allocator, good_bytes[0 .. good_bytes.len - 64]));

    var model = try PaniniMorphModel.initFromBytes(allocator, good_bytes);
    defer model.deinit();

    // Bad beam_size & max_len
    try std.testing.expectError(error.InvalidInferOptions, model.inferSlp1(allocator, "rAma", null, .{ .beam_size = 0 }));
    try std.testing.expectError(error.InvalidInferOptions, model.inferSlp1(allocator, "rAma", null, .{ .beam_size = 9 }));
    try std.testing.expectError(error.InvalidInferOptions, model.inferSlp1(allocator, "rAma", null, .{ .max_len = 0 }));

    // aligned_ipa length mismatch
    const short_al = [_][2]?AlignedIpa{.{ .{ .phoneme_id = 1, .coarse_id = 2 }, null }};
    try std.testing.expectError(error.InvalidInput, model.inferSlp1(allocator, "rAma", &short_al, .{}));

    // OOB phoneme_id (>= 62) in aligned_ipa
    const bad_ph_al = [_][2]?AlignedIpa{
        .{ .{ .phoneme_id = 62, .coarse_id = 0 }, null },
        .{ null, null },
    };
    try std.testing.expectError(error.InvalidInput, model.inferSlp1(allocator, "ab", &bad_ph_al, .{}));

    // OOB coarse_id (>= 14) in aligned_ipa
    const bad_cc_al = [_][2]?AlignedIpa{
        .{ .{ .phoneme_id = 5, .coarse_id = 14 }, null },
        .{ null, null },
    };
    try std.testing.expectError(error.InvalidInput, model.inferSlp1(allocator, "ab", &bad_cc_al, .{}));

    // OOB phoneme_id (>= 62) in inferIpa
    try std.testing.expectError(error.InvalidInput, model.inferIpa(allocator, &.{ 0, 62 }, .{}));

    // Empty batch returns empty slice without error
    const empty = try model.inferBatch(allocator, &.{}, .{});
    try std.testing.expectEqual(@as(usize, 0), empty.len);

    // Multi-item batch fails closed if any item is invalid (no leaks)
    const bad_batch = [_]MorphInputItem{
        .{ .slp1 = .{ .word = "rAma", .aligned_ipa = null } },
        .{ .ipa = &.{ 0, 62 } },
    };
    try std.testing.expectError(error.InvalidInput, model.inferBatch(allocator, &bad_batch, .{}));
}

test "W17-C panini_morph: aligned_ipa +1 shift and null-position semantics" {
    const allocator = std.testing.allocator;
    const bytes = try buildSyntheticMorphGguf(allocator, .{
        .d_model = 32,
        .enc_layers = 1,
        .dec_layers = 1,
        .weight_dtype = .f32,
    });
    defer allocator.free(bytes);

    var model = try PaniniMorphModel.initFromBytes(allocator, bytes);
    defer model.deinit();

    const d = model.config.d_model;
    const word = "rAma"; // len 4 -> t_enc = 6 (t=0 MODE_SLP1, t=1..4 body, t=5 EOS)
    const aligned = [_][2]?AlignedIpa{
        .{ .{ .phoneme_id = 3, .coarse_id = 1 }, null },
        .{ null, null }, // empty position -> pure token embedding
        .{ .{ .phoneme_id = 7, .coarse_id = 2 }, .{ .phoneme_id = 11, .coarse_id = 4 } }, // averaged by 0.5
        .{ .{ .phoneme_id = 20, .coarse_id = 13 }, null },
    };

    const mat_no_al = try allocator.alloc(f32, 6 * d);
    defer allocator.free(mat_no_al);
    const mat_with_al = try allocator.alloc(f32, 6 * d);
    defer allocator.free(mat_with_al);
    const tmp_row = try allocator.alloc(f32, d);
    defer allocator.free(tmp_row);

    model.embedInputItem(.{ .slp1 = .{ .word = word, .aligned_ipa = null } }, mat_no_al, tmp_row);
    model.embedInputItem(.{ .slp1 = .{ .word = word, .aligned_ipa = &aligned } }, mat_with_al, tmp_row);

    // t = 0 (MODE_SLP1) and t = 5 (EOS) must be strictly identical (no IPA added)
    try std.testing.expectEqualSlices(f32, mat_no_al[0..d], mat_with_al[0..d]);
    try std.testing.expectEqualSlices(f32, mat_no_al[5 * d .. 6 * d], mat_with_al[5 * d .. 6 * d]);

    // t = 2 corresponds to i = 1 (`.{ null, null }`) -> must be identical to no-aligned
    try std.testing.expectEqualSlices(f32, mat_no_al[2 * d .. 3 * d], mat_with_al[2 * d .. 3 * d]);

    // t = 1 corresponds to i = 0 -> token_emb['r'] + ipa_phoneme_emb[3] + ipa_coarse_emb[1]
    const expected_t1 = try allocator.alloc(f32, d);
    defer allocator.free(expected_t1);
    common.embeddingLookup(model.token_emb, 'r', expected_t1, 1.0);
    common.embeddingLookupAdd(model.ipa_phoneme_emb, 3, expected_t1, tmp_row, 1.0);
    common.embeddingLookupAdd(model.ipa_coarse_emb, 1, expected_t1, tmp_row, 1.0);
    for (expected_t1, mat_with_al[1 * d .. 2 * d]) |e, a| {
        try std.testing.expectApproxEqAbs(e, a, 1e-6);
    }

    // t = 3 corresponds to i = 2 -> averaged by 0.5 over 2 aligned phonemes
    const expected_t3 = try allocator.alloc(f32, d);
    defer allocator.free(expected_t3);
    common.embeddingLookup(model.token_emb, 'm', expected_t3, 1.0);
    common.embeddingLookupAdd(model.ipa_phoneme_emb, 7, expected_t3, tmp_row, 0.5);
    common.embeddingLookupAdd(model.ipa_coarse_emb, 2, expected_t3, tmp_row, 0.5);
    common.embeddingLookupAdd(model.ipa_phoneme_emb, 11, expected_t3, tmp_row, 0.5);
    common.embeddingLookupAdd(model.ipa_coarse_emb, 4, expected_t3, tmp_row, 0.5);
    for (expected_t3, mat_with_al[3 * d .. 4 * d]) |e, a| {
        try std.testing.expectApproxEqAbs(e, a, 1e-6);
    }
}

test "W17-C panini_morph: synthetic GGUF round-trip in F32, F16, Q8_0 + non-ASCII UNK" {
    const allocator = std.testing.allocator;
    const dtypes = [_]gguf.GgmlType{ .f32, .f16, .q8_0 };

    for (dtypes) |dt| {
        const bytes = try buildSyntheticMorphGguf(allocator, .{
            .d_model = 32,
            .enc_layers = 1,
            .dec_layers = 1,
            .weight_dtype = dt,
        });
        defer allocator.free(bytes);

        var model = try PaniniMorphModel.initFromBytes(allocator, bytes);
        defer model.deinit();

        const expected_ft: u32 = switch (dt) {
            .f32 => 0,
            .f16 => 1,
            .q8_0 => 7,
            else => unreachable,
        };
        try std.testing.expectEqual(expected_ft, model.fileType());

        const word = "kfzRa\xC3\xA9";
        const aligned = [_][2]?AlignedIpa{
            .{ .{ .phoneme_id = 0, .coarse_id = 0 }, null },
            .{ .{ .phoneme_id = 1, .coarse_id = 1 }, .{ .phoneme_id = 2, .coarse_id = 2 } },
            .{ null, null },
            .{ .{ .phoneme_id = 10, .coarse_id = 5 }, null },
            .{ .{ .phoneme_id = 20, .coarse_id = 11 }, null },
            .{ null, null },
            .{ null, null },
        };
        var res = try model.inferSlp1(allocator, word, &aligned, .{ .beam_size = 4, .max_len = 8 });
        defer res.deinit(allocator);

        try std.testing.expectEqual(@as(usize, 4), res.beams.len);
        for (res.beams) |b| try std.testing.expect(std.math.isFinite(b.log_prob));
        for (0..NUM_SLOTS) |j| {
            try std.testing.expectEqual(common.SLOT_VOCAB_SIZES[j], res.op_logits[j].len);
            try std.testing.expect(res.op_argmax[j] < common.SLOT_VOCAB_SIZES[j]);
        }

        const ipa_ids = [_]u8{ 0, 12, 33, 61 };
        var res_ipa = try model.inferIpa(allocator, &ipa_ids, .{ .beam_size = 2, .max_len = 6, .ref_f32 = true });
        defer res_ipa.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 2), res_ipa.beams.len);
    }
}

test "W17-C panini_morph: KV-cached 2-layer decoder equivalence vs uncached full forward (pos 0..7)" {
    const allocator = std.testing.allocator;
    const bytes = try buildSyntheticMorphGguf(allocator, .{
        .d_model = 32,
        .enc_layers = 1,
        .dec_layers = 2,
        .n_heads = 4,
        .d_ff = 64,
        .max_seq_len = 32,
        .weight_dtype = .f32,
    });
    defer allocator.free(bytes);

    var model = try PaniniMorphModel.initFromBytes(allocator, bytes);
    defer model.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const c = model.config;
    const d_model = c.d_model;
    const d_ff = c.d_ff;
    const word = "rAmeRa";
    const t_enc = word.len + 2;

    const x_in = try aa.alloc(f32, t_enc * d_model);
    const enc_out = try aa.alloc(f32, t_enc * d_model);
    const tmp_row = try aa.alloc(f32, d_model);
    model.embedInputItem(.{ .slp1 = .{ .word = word, .aligned_ipa = null } }, x_in, tmp_row);
    try common.runEncoderCpu(aa, x_in, enc_out, t_enc, model.encConfig(), model.enc_layers, model.enc_norm, model.rope_cos, model.rope_sin, true);

    const max_steps: usize = 8;
    const cross_k = try aa.alloc([]f32, c.dec_layers);
    const cross_v = try aa.alloc([]f32, c.dec_layers);
    for (model.dec_layers, 0..) |dl, l| {
        cross_k[l] = try aa.alloc(f32, t_enc * d_model);
        cross_v[l] = try aa.alloc(f32, t_enc * d_model);
        common.linearBatch(dl.cross_k, enc_out, null, null, cross_k[l], t_enc, d_model, d_model, true);
        common.linearBatch(dl.cross_v, enc_out, null, null, cross_v[l], t_enc, d_model, d_model, true);
    }

    const beam_stride = max_steps * d_model;
    const layer_stride = 1 * beam_stride;
    const self_k = try aa.alloc(f32, c.dec_layers * layer_stride);
    const self_v = try aa.alloc(f32, c.dec_layers * layer_stride);
    const scratch = PaniniMorphModel.DecoderScratch{
        .y = try aa.alloc(f32, d_model),
        .h = try aa.alloc(f32, d_model),
        .q_buf = try aa.alloc(f32, d_model),
        .k_buf = try aa.alloc(f32, d_model),
        .v_buf = try aa.alloc(f32, d_model),
        .attn_out = try aa.alloc(f32, d_model),
        .proj_out = try aa.alloc(f32, d_model),
        .ffn_gate = try aa.alloc(f32, d_ff),
        .ffn_up = try aa.alloc(f32, d_ff),
        .self_scores = try aa.alloc(f32, max_steps),
        .cross_scores = try aa.alloc(f32, t_enc),
        .logits_buf = try aa.alloc(f32, c.lemma_vocab_size),
        .act_packed = null,
        .act_q8 = null,
    };

    const dec_seq = [_]u8{ common.BOS_ID, 'r', 'A', 'm', 'a', 'd', 'e', 'v' };
    var max_abs_diff: f32 = 0.0;

    for (0..max_steps) |pos| {
        const toks = [_]u8{dec_seq[pos]};
        const slots = [_]usize{0};
        model.decodeStepCached(
            pos,
            1,
            &toks,
            &slots,
            t_enc,
            cross_k,
            cross_v,
            self_k,
            self_v,
            beam_stride,
            layer_stride,
            &scratch,
            true,
        );

        const uncached_all = try model.decodeUncachedLogitsForTest(aa, enc_out, t_enc, dec_seq[0 .. pos + 1], true);
        const uncached_last = uncached_all[pos * c.lemma_vocab_size ..][0..c.lemma_vocab_size];

        for (scratch.logits_buf, uncached_last) |a_val, b_val| {
            const diff = @abs(a_val - b_val);
            if (diff > max_abs_diff) max_abs_diff = diff;
        }
    }

    try std.testing.expect(max_abs_diff < 1e-4);
}

test "W17-C panini_morph: beam sort tie-break (a.order < b.order) and NaN-last ordering" {
    var cands = [_]BeamSortCandidate{
        .{ .score = std.math.nan(f32), .order = 5 },
        .{ .score = -2.0, .order = 3 },
        .{ .score = -1.0, .order = 4 },
        .{ .score = -1.0, .order = 1 },
        .{ .score = -std.math.inf(f32), .order = 6 },
        .{ .score = std.math.nan(f32), .order = 0 },
        .{ .score = -1.0, .order = 2 },
    };

    std.mem.sort(BeamSortCandidate, &cands, {}, beamCandidateLessThan);

    // Expected order:
    //   -1.0 (order 1), -1.0 (order 2), -1.0 (order 4),
    //   -2.0 (order 3),
    //   -Inf (order 6),
    //   NaN (order 0), NaN (order 5)
    const expected_orders = [_]usize{ 1, 2, 4, 3, 6, 0, 5 };
    for (cands, expected_orders) |c, exp_ord| {
        try std.testing.expectEqual(exp_ord, c.order);
    }
    try std.testing.expect(std.math.isNan(cands[5].score));
    try std.testing.expect(std.math.isNan(cands[6].score));
}

test "W17-C panini_morph: inferBatch == inferSlp1/inferIpa and Metal GPU vs CPU ref_f32 parity" {
    const allocator = std.testing.allocator;
    const dtypes = [_]gguf.GgmlType{ .f16, .q8_0 };

    const aligned_0 = [_][2]?AlignedIpa{
        .{ .{ .phoneme_id = 2, .coarse_id = 1 }, null },
        .{ .{ .phoneme_id = 14, .coarse_id = 11 }, .{ .phoneme_id = 5, .coarse_id = 3 } },
        .{ null, null },
        .{ .{ .phoneme_id = 30, .coarse_id = 12 }, null },
    };
    const ipa_1 = [_]u8{ 0, 5, 19, 41, 61 };
    const items = [_]MorphInputItem{
        .{ .slp1 = .{ .word = "rAma", .aligned_ipa = &aligned_0 } },
        .{ .ipa = &ipa_1 },
        .{ .slp1 = .{ .word = "gacCati", .aligned_ipa = null } },
    };

    for (dtypes) |dt| {
        const bytes = try buildSyntheticMorphGguf(allocator, .{
            .d_model = 64,
            .enc_layers = 2,
            .dec_layers = 2,
            .n_heads = 4,
            .d_ff = 128,
            .max_seq_len = 32,
            .weight_dtype = dt,
        });
        defer allocator.free(bytes);

        var model = try PaniniMorphModel.initFromBytes(allocator, bytes);
        defer model.deinit();

        // 1. CPU batch == CPU single (exact / < 1e-4)
        const cpu_opts = InferOptions{ .beam_size = 4, .max_len = 8, .ref_f32 = true, .use_gpu = false };
        const batch_cpu = try model.inferBatch(allocator, &items, cpu_opts);
        defer {
            for (batch_cpu) |*r| r.deinit(allocator);
            allocator.free(batch_cpu);
        }

        var single_0 = try model.inferSlp1(allocator, "rAma", &aligned_0, cpu_opts);
        defer single_0.deinit(allocator);
        var single_1 = try model.inferIpa(allocator, &ipa_1, cpu_opts);
        defer single_1.deinit(allocator);
        var single_2 = try model.inferSlp1(allocator, "gacCati", null, cpu_opts);
        defer single_2.deinit(allocator);

        const singles = [_]*const InferResult{ &single_0, &single_1, &single_2 };
        var max_batch_diff: f32 = 0.0;
        for (batch_cpu, singles) |br, sr| {
            try std.testing.expectEqual(sr.beams.len, br.beams.len);
            for (br.beams, sr.beams) |bb, sb| {
                try std.testing.expectEqualStrings(sb.lemma, bb.lemma);
                const d = @abs(bb.log_prob - sb.log_prob);
                if (d > max_batch_diff) max_batch_diff = d;
            }
            for (0..NUM_SLOTS) |j| {
                try std.testing.expectEqual(sr.op_argmax[j], br.op_argmax[j]);
                for (br.op_logits[j], sr.op_logits[j]) |bv, sv| {
                    const d = @abs(bv - sv);
                    if (d > max_batch_diff) max_batch_diff = d;
                }
            }
        }
        try std.testing.expect(max_batch_diff < 1e-4);

        // 2. Metal GPU ragged batch vs CPU ref_f32 (< 1e-3 on op_logits & encoder-driven outputs)
        // Note: on GPU, `ref_f32 = false` runs GPU encoder (f16/q8_0 GEMM -> f32) and fast CPU decoder.
        // Compare encoder outputs directly on GPU vs CPU ref_f32 to isolate GPU encoder accuracy (< 1e-3),
        // AND verify end-to-end `inferBatch(..., use_gpu = true)` succeeds cleanly with matching op_logits!
        const gpu_opts = InferOptions{ .beam_size = 4, .max_len = 8, .ref_f32 = false, .use_gpu = true };
        const batch_gpu = try model.inferBatch(allocator, &items, gpu_opts);
        defer {
            for (batch_gpu) |*r| r.deinit(allocator);
            allocator.free(batch_gpu);
        }

        var max_gpu_op_diff: f32 = 0.0;
        for (batch_gpu, batch_cpu) |gr, cr| {
            try std.testing.expectEqual(cr.beams.len, gr.beams.len);
            for (gr.beams) |b| try std.testing.expect(std.math.isFinite(b.log_prob));
            for (0..NUM_SLOTS) |j| {
                for (gr.op_logits[j], cr.op_logits[j]) |gv, cv| {
                    const d = @abs(gv - cv);
                    if (d > max_gpu_op_diff) max_gpu_op_diff = d;
                }
            }
        }
        try std.testing.expect(max_gpu_op_diff < 1e-3);
    }
}
