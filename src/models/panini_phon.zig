//! Pure-Zig `PaniniPhonModel` (`panini-phon-v1`) GGUF v3 Phonetic Embedding Engine (Wave 17 Track W17-D).
//!
//! 100% pure-Zig 0.17.1 (0 C/C++, 0 Python, 0 inline asm, 0 dependencies on `ashtadhyaya`).
//! Exact mathematical parity with `ashtadhyaya/src/ml/phon_embed.zig` and `sanskrit-ml-pipeline/phon_model.py`:
//!   - `<mode_slp1>`: ASCII byte sanitization (`SLP1_MIN..SLP1_MAX`, else `UNK_ID`) +
//!     optional positionally aligned IPA features (`?[]const [2]?AlignedIpa`, strict length
//!     match `aligned_ipa.?.len == slp1_word.len`, shifted `+1` into `t = i + 1` for `i < body_len`,
//!     positions `0` and `t_enc - 1` strictly `.{ null, null }`).
//!   - `<mode_ipa>`: 62-phoneme ID sequence (`id < 62`, `IPA_OFFSET + id`), auxiliary IPA
//!     embeddings strictly zeroed.
//!   - Encoder: `enc_layers` Pre-RMSNorm + Bidirectional MHSA (NeoX RoPE) + SwiGLU FFN + `enc.norm`;
//!     supports 1-pass ragged-batch execution (`embedBatch`) on Apple Metal GPU or CPU `@Vector`.
//!   - Masked Attention Pooling -> `phon_proj.weight [d_model, embed_dim]` -> `l2NormalizeSafe`.

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const common = @import("panini_common.zig");

const Allocator = std.mem.Allocator;

pub const MAX_ENC_LAYERS: usize = 32;
pub const MAX_ALIGNED_PHONEMES: usize = common.MAX_ALIGNED_PHONEMES;
pub const AlignedIpa = common.AlignedIpa;

pub const EmbedError = Allocator.Error || error{
    InvalidInput,
};

pub const PhonConfig = struct {
    d_model: usize,
    enc_layers: usize,
    n_heads: usize,
    head_dim: usize,
    d_ff: usize,
    embed_dim: usize,
    vocab_size: usize,
    ipa_vocab_size: usize,
    coarse_vocab_size: usize,
    max_seq_len: usize,
    rope_theta: f32,
    rms_eps: f32,
    file_type: u32,
};

pub const EmbedOptions = struct {
    ref_f32: bool = false,
    use_gpu: bool = false,
};

pub const PhonInputItem = union(enum) {
    slp1: struct {
        word: []const u8,
        aligned_ipa: ?[]const [MAX_ALIGNED_PHONEMES]?AlignedIpa = null,
    },
    ipa: []const u8,
};

pub const EmbedResult = struct {
    vector: []f32,
    elapsed_ns: u64,

    pub fn deinit(self: *EmbedResult, allocator: Allocator) void {
        if (self.vector.len > 0) allocator.free(self.vector);
        self.vector = &.{};
    }
};

// ============================================================================
// PaniniPhonModel
// ============================================================================

pub const PaniniPhonModel = struct {
    allocator: Allocator,
    io: ?std.Io = null,
    file: gguf.GenericGguf,
    config: PhonConfig,

    // Precomputed RoPE tables: shape (max_seq_len, head_dim / 2)
    rope_cos: []f32,
    rope_sin: []f32,

    // Validated tensor views (6 + 9 * enc_layers)
    token_emb: gguf.TensorView,
    ipa_phoneme_emb: gguf.TensorView,
    ipa_coarse_emb: gguf.TensorView,
    enc_layers: []common.EncLayerWeights,
    enc_norm: gguf.TensorView,
    pool_proj: gguf.TensorView,
    phon_proj: gguf.TensorView,

    pub fn init(allocator: Allocator, io: std.Io, path: []const u8) !PaniniPhonModel {
        var file = try gguf.GenericGguf.openWithOptions(allocator, io, path, .{ .register_metal = false });
        errdefer file.deinit();
        var model = try initFromGenericGguf(allocator, file);
        model.io = io;
        return model;
    }

    pub fn initFromBytes(allocator: Allocator, bytes: []const u8) !PaniniPhonModel {
        var file = try gguf.GenericGguf.initFromBytes(allocator, bytes);
        errdefer file.deinit();
        return initFromGenericGguf(allocator, file);
    }

    fn initFromGenericGguf(allocator: Allocator, file: gguf.GenericGguf) !PaniniPhonModel {
        // 1. Validate architecture & schema parity (fail-closed)
        const arch = file.getString("general.architecture") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, arch, "panini_phon")) return error.UnsupportedArchitecture;

        const schema_ver = file.getString("panini_phon.schema_version") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, schema_ver, common.SCHEMA_VERSION_MORPH)) return error.SchemaVersionMismatch;

        const schema_sha = file.getString("panini_phon.schema_sha256") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, schema_sha, common.EXPECTED_SCHEMA_SHA256)) return error.SchemaHashMismatch;

        // 2. Parse & validate all geometry hyperparameters via strict typed optional getters (17-key contract)
        const d_model: usize = file.getU32Opt("panini_phon.d_model") orelse return error.MissingMetadata;
        const enc_layers_n: usize = file.getU32Opt("panini_phon.enc_layers") orelse return error.MissingMetadata;
        const n_heads: usize = file.getU32Opt("panini_phon.n_heads") orelse return error.MissingMetadata;
        const d_ff: usize = file.getU32Opt("panini_phon.d_ff") orelse return error.MissingMetadata;
        const embed_dim: usize = file.getU32Opt("panini_phon.embed_dim") orelse return error.MissingMetadata;
        const vocab_size: usize = file.getU32Opt("panini_phon.vocab_size") orelse return error.MissingMetadata;
        const ipa_vocab_size: usize = file.getU32Opt("panini_phon.ipa_vocab_size") orelse return error.MissingMetadata;
        const coarse_vocab_size: usize = file.getU32Opt("panini_phon.coarse_vocab_size") orelse return error.MissingMetadata;
        const max_seq_len: usize = file.getU32Opt("panini_phon.max_seq_len") orelse return error.MissingMetadata;
        const rope_theta: f32 = file.getF32Opt("panini_phon.rope_theta") orelse return error.MissingMetadata;
        const rms_eps: f32 = file.getF32Opt("panini_phon.rms_eps") orelse return error.MissingMetadata;
        const file_type: u32 = file.getU32Opt("general.file_type") orelse 0;

        if (embed_dim != 128 and embed_dim != 256) return error.UnsupportedEmbedDim;
        if (d_model == 0 or n_heads == 0 or d_ff == 0) return error.InvalidModelConfig;
        if (d_model % n_heads != 0) return error.InvalidModelConfig;
        const head_dim = d_model / n_heads;
        if (head_dim == 0 or head_dim % 2 != 0) return error.InvalidModelConfig;
        if (vocab_size != common.VOCAB_SIZE) return error.InvalidModelConfig;
        if (ipa_vocab_size != common.IPA_VOCAB_SIZE) return error.InvalidModelConfig;
        if (coarse_vocab_size != common.COARSE_VOCAB_SIZE) return error.InvalidModelConfig;
        if (max_seq_len < 4 or max_seq_len > 256) return error.InvalidModelConfig;
        if (enc_layers_n < 1 or enc_layers_n > MAX_ENC_LAYERS) return error.InvalidModelConfig;
        if (!std.math.isFinite(rope_theta) or rope_theta <= 0.0) return error.InvalidModelConfig;
        if (!std.math.isFinite(rms_eps) or rms_eps <= 0.0) return error.InvalidModelConfig;

        const config = PhonConfig{
            .d_model = d_model,
            .enc_layers = enc_layers_n,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .d_ff = d_ff,
            .embed_dim = embed_dim,
            .vocab_size = vocab_size,
            .ipa_vocab_size = ipa_vocab_size,
            .coarse_vocab_size = coarse_vocab_size,
            .max_seq_len = max_seq_len,
            .rope_theta = rope_theta,
            .rms_eps = rms_eps,
            .file_type = file_type,
        };

        // 3. Validate all 6 + 9 * enc_layers tensors fail-closed
        const token_emb = try common.require2DWeight(&file, "token_emb.weight", d_model, vocab_size);
        const ipa_phoneme_emb = try common.require2DWeight(&file, "ipa_phoneme_emb.weight", d_model, ipa_vocab_size);
        const ipa_coarse_emb = try common.require2DWeight(&file, "ipa_coarse_emb.weight", d_model, coarse_vocab_size);
        const enc_norm = try common.require1DF32(&file, "enc.norm.weight", d_model);
        const pool_proj = try common.require2DWeight(&file, "pool.proj.weight", d_model, 1);
        const phon_proj = try common.require2DWeight(&file, "phon_proj.weight", d_model, embed_dim);

        const enc_layers = try allocator.alloc(common.EncLayerWeights, enc_layers_n);
        errdefer allocator.free(enc_layers);
        var name_buf: [64]u8 = undefined;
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

        // 4. Precompute RoPE tables
        var rope = try common.precomputeRopeTables(allocator, max_seq_len, head_dim, rope_theta);
        errdefer rope.deinit(allocator);

        return PaniniPhonModel{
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
            .phon_proj = phon_proj,
        };
    }

    pub fn deinit(self: *PaniniPhonModel) void {
        self.allocator.free(self.rope_cos);
        self.allocator.free(self.rope_sin);
        self.allocator.free(self.enc_layers);
        self.file.deinit();
    }

    pub fn embedDim(self: *const PaniniPhonModel) usize {
        return self.config.embed_dim;
    }

    pub fn fileType(self: *const PaniniPhonModel) u32 {
        return self.config.file_type;
    }

    fn encConfig(self: *const PaniniPhonModel) common.EncConfig {
        return .{
            .d_model = self.config.d_model,
            .d_ff = self.config.d_ff,
            .n_heads = self.config.n_heads,
            .head_dim = self.config.head_dim,
            .max_pos = self.config.max_seq_len,
            .rms_eps = self.config.rms_eps,
        };
    }

    fn validateInputItem(self: *const PaniniPhonModel, item: PhonInputItem) error{InvalidInput}!usize {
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

    /// Assemble `[t_enc, d_model]` input embeddings for a single validated `PhonInputItem`.
    /// Enforces the `+1` shift contract for `aligned_ipa`: `aligned_ipa[i]` maps to `t = i + 1`
    /// for `i ∈ 0..body_len`, while positions `t = 0` and `t = t_enc - 1` strictly get `.{ null, null }`.
    fn embedInputItem(
        self: *const PaniniPhonModel,
        item: PhonInputItem,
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

    /// Embed a canonical SLP1 word in `<mode_slp1>` with optional positionally aligned IPA features.
    /// Stateless & thread-safe on `*const PaniniPhonModel`.
    pub fn embedSlp1(
        self: *const PaniniPhonModel,
        allocator: Allocator,
        slp1_word: []const u8,
        aligned_ipa: ?[]const [MAX_ALIGNED_PHONEMES]?AlignedIpa,
        opts: EmbedOptions,
    ) EmbedError!EmbedResult {
        const items = [_]PhonInputItem{.{ .slp1 = .{ .word = slp1_word, .aligned_ipa = aligned_ipa } }};
        const batch = try self.embedBatch(allocator, &items, opts);
        defer allocator.free(batch);
        return batch[0];
    }

    /// Embed a 62-phoneme ID sequence (`id < 62`) in `<mode_ipa>` (auxiliary IPA embeddings strictly zeroed).
    /// Stateless & thread-safe on `*const PaniniPhonModel`.
    pub fn embedIpa(
        self: *const PaniniPhonModel,
        allocator: Allocator,
        phoneme_ids: []const u8,
        opts: EmbedOptions,
    ) EmbedError!EmbedResult {
        const items = [_]PhonInputItem{.{ .ipa = phoneme_ids }};
        const batch = try self.embedBatch(allocator, &items, opts);
        defer allocator.free(batch);
        return batch[0];
    }

    /// Ragged-batch embedding over `items`: packs all sequences into `[T_total, d_model]` with zero padding,
    /// runs the Transformer encoder ONCE via `runEncoderRagged` (Metal GPU when `opts.use_gpu`),
    /// then applies attention pooling -> `phon_proj` (`linearExactVec`) -> `l2NormalizeSafe`.
    /// Stateless & thread-safe on `*const PaniniPhonModel`.
    pub fn embedBatch(
        self: *const PaniniPhonModel,
        allocator: Allocator,
        items: []const PhonInputItem,
        opts: EmbedOptions,
    ) EmbedError![]EmbedResult {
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
        const embed_dim = self.config.embed_dim;
        const td = std.math.mul(usize, t_total, d_model) catch return error.InvalidInput;
        const x_in = try aa.alloc(f32, td);
        const enc_out_all = try aa.alloc(f32, td);
        const tmp_row = try aa.alloc(f32, d_model);
        const seq_offsets = try aa.alloc(u32, items.len);
        const seq_lens = try aa.alloc(u32, items.len);
        const token_seq_id = try aa.alloc(u32, t_total);
        const token_pos = try aa.alloc(u32, t_total);

        var cur_off: usize = 0;
        var max_seq_len_batch: usize = 0;
        for (items, 0..) |item, b| {
            const t_enc = self.validateInputItem(item) catch unreachable;
            if (t_enc > max_seq_len_batch) max_seq_len_batch = t_enc;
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

        // 3. Per-item masked attention pooling -> phon_proj -> l2NormalizeSafe
        const pool_scores_buf = try aa.alloc(f32, max_seq_len_batch);
        const pooled = try aa.alloc(f32, d_model);
        const raw_vec = try aa.alloc(f32, embed_dim);

        const results = try allocator.alloc(EmbedResult, items.len);
        var built: usize = 0;
        errdefer {
            for (results[0..built]) |*r| r.deinit(allocator);
            allocator.free(results);
        }

        for (0..items.len) |b| {
            const off: usize = seq_offsets[b];
            const t_enc: usize = seq_lens[b];
            const enc_out = enc_out_all[off * d_model .. (off + t_enc) * d_model];
            const pool_scores = pool_scores_buf[0..t_enc];

            for (0..t_enc) |t| {
                var s_arr: [1]f32 = undefined;
                common.linearExactVec(self.pool_proj, enc_out[t * d_model ..][0..d_model], &s_arr, d_model, 1);
                pool_scores[t] = s_arr[0];
            }
            common.softmaxInPlace(pool_scores);

            @memset(pooled, 0.0);
            for (0..t_enc) |t| {
                kernels.axpyF32(pooled, enc_out[t * d_model ..][0..d_model], pool_scores[t]);
            }

            common.linearExactVec(self.phon_proj, pooled, raw_vec, d_model, embed_dim);

            const out_vec = try allocator.alloc(f32, embed_dim);
            common.l2NormalizeSafe(raw_vec, out_vec);

            const elapsed_ns: u64 = if (t0) |start| blk: {
                const diff = start.durationTo(std.Io.Timestamp.now(self.io.?, .awake)).toNanoseconds();
                break :blk if (diff > 0) @intCast(diff) else 0;
            } else 0;

            results[b] = EmbedResult{
                .vector = out_vec,
                .elapsed_ns = elapsed_ns,
            };
            built += 1;
        }

        return results;
    }
};

// ============================================================================
// Synthetic GGUF v3 Builder & Unit Tests (W17-D)
// ============================================================================

pub const SyntheticPhonSpec = struct {
    d_model: u32 = 32,
    enc_layers: u32 = 1,
    n_heads: u32 = 4,
    d_ff: u32 = 64,
    embed_dim: u32 = 128,
    max_seq_len: u32 = 32,
    weight_dtype: gguf.GgmlType = .f32,
    arch_override: ?[]const u8 = null,
    schema_version_override: ?[]const u8 = null,
    flip_schema_sha: bool = false,
    aux_scale: f32 = 1.0,
    seed: u64 = 0x5A17_CAFE,
};

pub fn buildSyntheticPhonGguf(allocator: Allocator, spec: SyntheticPhonSpec) ![]u8 {
    var w = common.SynthGgufWriter.init(allocator);
    defer w.deinit();

    var prng = std.Random.DefaultPrng.init(spec.seed);
    const rand = prng.random();

    var sha_buf: [64]u8 = common.EXPECTED_SCHEMA_SHA256[0..64].*;
    if (spec.flip_schema_sha) {
        sha_buf[0] = if (sha_buf[0] == 'a') 'b' else 'a';
    }

    const ft: u32 = switch (spec.weight_dtype) {
        .f32 => 0,
        .f16 => 1,
        .q8_0 => 7,
        else => 0,
    };

    // 17-key GGUF metadata contract
    try w.addKvStr("general.architecture", spec.arch_override orelse "panini_phon");
    try w.addKvStr("general.name", "panini-phon-synth-test");
    try w.addKvU32("general.alignment", 32);
    try w.addKvU32("general.file_type", ft);
    try w.addKvStr("panini_phon.schema_version", spec.schema_version_override orelse common.SCHEMA_VERSION_MORPH);
    try w.addKvStr("panini_phon.schema_sha256", &sha_buf);
    try w.addKvU32("panini_phon.d_model", spec.d_model);
    try w.addKvU32("panini_phon.enc_layers", spec.enc_layers);
    try w.addKvU32("panini_phon.n_heads", spec.n_heads);
    try w.addKvU32("panini_phon.d_ff", spec.d_ff);
    try w.addKvU32("panini_phon.embed_dim", spec.embed_dim);
    try w.addKvU32("panini_phon.vocab_size", common.VOCAB_SIZE);
    try w.addKvU32("panini_phon.ipa_vocab_size", common.IPA_VOCAB_SIZE);
    try w.addKvU32("panini_phon.coarse_vocab_size", common.COARSE_VOCAB_SIZE);
    try w.addKvU32("panini_phon.max_seq_len", spec.max_seq_len);
    try w.addKvF32("panini_phon.rope_theta", 10000.0);
    try w.addKvF32("panini_phon.rms_eps", 1e-6);

    const dm: usize = spec.d_model;
    const dff: usize = spec.d_ff;
    const dt = spec.weight_dtype;

    try w.addTensor2DRand("token_emb.weight", dm, common.VOCAB_SIZE, dt, rand);

    // Auxiliary IPA embeddings with configurable scale (for zero-leak tests)
    {
        const n_ph = dm * common.IPA_VOCAB_SIZE;
        const vals_ph = try allocator.alloc(f32, n_ph);
        defer allocator.free(vals_ph);
        for (vals_ph) |*v| v.* = (rand.float(f32) * 0.4 - 0.2) * spec.aux_scale;
        try w.addTensor2D("ipa_phoneme_emb.weight", dm, common.IPA_VOCAB_SIZE, dt, vals_ph);

        const n_co = dm * common.COARSE_VOCAB_SIZE;
        const vals_co = try allocator.alloc(f32, n_co);
        defer allocator.free(vals_co);
        for (vals_co) |*v| v.* = (rand.float(f32) * 0.4 - 0.2) * spec.aux_scale;
        try w.addTensor2D("ipa_coarse_emb.weight", dm, common.COARSE_VOCAB_SIZE, dt, vals_co);
    }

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
    try w.addTensor2DRand("phon_proj.weight", dm, spec.embed_dim, dt, rand);

    return w.finish();
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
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

fn l2Norm(v: []const f32) f64 {
    var s: f64 = 0.0;
    for (v) |x| {
        const xf: f64 = x;
        s += xf * xf;
    }
    return @sqrt(s);
}

test "W17-D panini_phon: fail-closed metadata, truncated tensor, and input bounds" {
    const allocator = std.testing.allocator;

    // 1. Wrong architecture
    const bad_arch = try buildSyntheticPhonGguf(allocator, .{ .arch_override = "panini_morph" });
    defer allocator.free(bad_arch);
    try std.testing.expectError(error.UnsupportedArchitecture, PaniniPhonModel.initFromBytes(allocator, bad_arch));

    // 2. Wrong schema_version
    const bad_ver = try buildSyntheticPhonGguf(allocator, .{ .schema_version_override = "panini-morph-schema/v2" });
    defer allocator.free(bad_ver);
    try std.testing.expectError(error.SchemaVersionMismatch, PaniniPhonModel.initFromBytes(allocator, bad_ver));

    // 3. Wrong schema_sha256
    const bad_sha = try buildSyntheticPhonGguf(allocator, .{ .flip_schema_sha = true });
    defer allocator.free(bad_sha);
    try std.testing.expectError(error.SchemaHashMismatch, PaniniPhonModel.initFromBytes(allocator, bad_sha));

    // 4. Unsupported embed_dim
    const bad_dim = try buildSyntheticPhonGguf(allocator, .{ .embed_dim = 64 });
    defer allocator.free(bad_dim);
    try std.testing.expectError(error.UnsupportedEmbedDim, PaniniPhonModel.initFromBytes(allocator, bad_dim));

    // 5. Truncated tensor data
    const valid = try buildSyntheticPhonGguf(allocator, .{});
    defer allocator.free(valid);
    try std.testing.expectError(error.TruncatedTensorData, PaniniPhonModel.initFromBytes(allocator, valid[0 .. valid.len - 64]));

    // 6. Input validation: OOB phoneme_id, OOB coarse_id, mismatched aligned_ipa.len
    var model = try PaniniPhonModel.initFromBytes(allocator, valid);
    defer model.deinit();

    // OOB phoneme_id >= 62 in embedIpa
    try std.testing.expectError(error.InvalidInput, model.embedIpa(allocator, &.{ 0, 62 }, .{}));
    try std.testing.expectError(error.InvalidInput, model.embedIpa(allocator, &.{255}, .{}));

    // aligned_ipa.len != slp1_word.len
    const short_al = [_][2]?AlignedIpa{.{ .{ .phoneme_id = 0, .coarse_id = 0 }, null }};
    try std.testing.expectError(error.InvalidInput, model.embedSlp1(allocator, "rAma", &short_al, .{}));

    // OOB phoneme_id >= 62 in aligned_ipa
    const bad_ph_al = [_][2]?AlignedIpa{
        .{ .{ .phoneme_id = 62, .coarse_id = 0 }, null },
        .{ null, null },
    };
    try std.testing.expectError(error.InvalidInput, model.embedSlp1(allocator, "ra", &bad_ph_al, .{}));

    // OOB coarse_id >= 14 in aligned_ipa
    const bad_co_al = [_][2]?AlignedIpa{
        .{ .{ .phoneme_id = 1, .coarse_id = 14 }, null },
        .{ null, null },
    };
    try std.testing.expectError(error.InvalidInput, model.embedSlp1(allocator, "ra", &bad_co_al, .{}));

    // Empty batch -> empty slice
    const empty_res = try model.embedBatch(allocator, &.{}, .{});
    try std.testing.expectEqual(@as(usize, 0), empty_res.len);
}

test "W17-D panini_phon: aligned_ipa +1 shift, empty slot .{ null, null }, and embedIpa aux-zeroing" {
    const allocator = std.testing.allocator;

    const bytes = try buildSyntheticPhonGguf(allocator, .{ .d_model = 32, .weight_dtype = .f32, .aux_scale = 2.0 });
    defer allocator.free(bytes);
    var model = try PaniniPhonModel.initFromBytes(allocator, bytes);
    defer model.deinit();

    const d = model.config.d_model;
    const word = "rAma"; // len = 4 -> t_enc = 6 (t=0 MODE_SLP1, t=1..4 body, t=5 EOS)
    const aligned = [_][2]?AlignedIpa{
        .{ .{ .phoneme_id = 3, .coarse_id = 1 }, null }, // i=0 ('r') -> t=1
        .{ null, null }, // i=1 ('A') -> t=2 (empty aligned slot)
        .{ .{ .phoneme_id = 7, .coarse_id = 2 }, .{ .phoneme_id = 11, .coarse_id = 4 } }, // i=2 ('m') -> t=3
        .{ .{ .phoneme_id = 0, .coarse_id = 13 }, null }, // i=3 ('a') -> t=4
    };

    const t_enc = word.len + 2;
    const mat_with_al = try allocator.alloc(f32, t_enc * d);
    defer allocator.free(mat_with_al);
    const mat_no_al = try allocator.alloc(f32, t_enc * d);
    defer allocator.free(mat_no_al);
    const tmp_row = try allocator.alloc(f32, d);
    defer allocator.free(tmp_row);

    model.embedInputItem(.{ .slp1 = .{ .word = word, .aligned_ipa = &aligned } }, mat_with_al, tmp_row);
    model.embedInputItem(.{ .slp1 = .{ .word = word, .aligned_ipa = null } }, mat_no_al, tmp_row);

    // t = 0 (MODE_SLP1_ID), t = 2 (empty .{ null, null }), and t = 5 (EOS_ID) must be IDENTICAL
    for (0..d) |i| {
        try std.testing.expectEqual(mat_no_al[0 * d + i], mat_with_al[0 * d + i]);
        try std.testing.expectEqual(mat_no_al[2 * d + i], mat_with_al[2 * d + i]);
        try std.testing.expectEqual(mat_no_al[5 * d + i], mat_with_al[5 * d + i]);
    }

    // t = 1 must equal token_emb['r'] + ipa_phoneme_emb[3] + ipa_coarse_emb[1]
    const expected_t1 = try allocator.alloc(f32, d);
    defer allocator.free(expected_t1);
    common.embeddingLookup(model.token_emb, 'r', expected_t1, 1.0);
    common.embeddingLookupAdd(model.ipa_phoneme_emb, 3, expected_t1, tmp_row, 1.0);
    common.embeddingLookupAdd(model.ipa_coarse_emb, 1, expected_t1, tmp_row, 1.0);
    for (expected_t1, mat_with_al[1 * d .. 2 * d]) |e, a| {
        try std.testing.expectApproxEqAbs(e, a, 1e-6);
    }

    // t = 3 must equal token_emb['m'] + 0.5*(ph[7]+co[2]) + 0.5*(ph[11]+co[4])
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

    // embedIpa must be completely invariant to auxiliary IPA embeddings (aux_scale=0 vs aux_scale=2)
    const bytes_zero_aux = try buildSyntheticPhonGguf(allocator, .{ .d_model = 32, .weight_dtype = .f32, .aux_scale = 0.0 });
    defer allocator.free(bytes_zero_aux);
    var model_zero_aux = try PaniniPhonModel.initFromBytes(allocator, bytes_zero_aux);
    defer model_zero_aux.deinit();

    const ipa_ids = [_]u8{ 0, 12, 33, 61 };
    var r_aux = try model.embedIpa(allocator, &ipa_ids, .{ .ref_f32 = true });
    defer r_aux.deinit(allocator);
    var r_zero = try model_zero_aux.embedIpa(allocator, &ipa_ids, .{ .ref_f32 = true });
    defer r_zero.deinit(allocator);

    for (r_aux.vector, r_zero.vector) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-6);
    }
}

test "W17-D panini_phon: synthetic F32/F16/Q8_0 round-trip, L2 norm == 1.0, embed_dim 128 & 256" {
    const allocator = std.testing.allocator;
    const dtypes = [_]gguf.GgmlType{ .f32, .f16, .q8_0 };
    const dims = [_]u32{ 128, 256 };

    for (dims) |edim| {
        for (dtypes) |dt| {
            const bytes = try buildSyntheticPhonGguf(allocator, .{
                .d_model = 64,
                .enc_layers = 2,
                .n_heads = 4,
                .d_ff = 128,
                .embed_dim = edim,
                .weight_dtype = dt,
            });
            defer allocator.free(bytes);

            var model = try PaniniPhonModel.initFromBytes(allocator, bytes);
            defer model.deinit();

            try std.testing.expectEqual(@as(usize, edim), model.embedDim());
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

            var res_slp1 = try model.embedSlp1(allocator, word, &aligned, .{});
            defer res_slp1.deinit(allocator);
            try std.testing.expectEqual(@as(usize, edim), res_slp1.vector.len);
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), l2Norm(res_slp1.vector), 1e-5);

            const ipa_ids = [_]u8{ 0, 5, 19, 41, 61 };
            var res_ipa = try model.embedIpa(allocator, &ipa_ids, .{ .ref_f32 = true });
            defer res_ipa.deinit(allocator);
            try std.testing.expectEqual(@as(usize, edim), res_ipa.vector.len);
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), l2Norm(res_ipa.vector), 1e-5);
        }
    }
}

test "W17-D panini_phon: embedBatch == embedSlp1/embedIpa and Metal GPU vs CPU ref_f32 parity" {
    const allocator = std.testing.allocator;
    const dtypes = [_]gguf.GgmlType{ .f16, .q8_0 };

    const aligned_0 = [_][2]?AlignedIpa{
        .{ .{ .phoneme_id = 2, .coarse_id = 1 }, null },
        .{ .{ .phoneme_id = 14, .coarse_id = 11 }, .{ .phoneme_id = 5, .coarse_id = 3 } },
        .{ null, null },
        .{ .{ .phoneme_id = 30, .coarse_id = 12 }, null },
    };
    const ipa_1 = [_]u8{ 0, 5, 19, 41, 61 };
    const items = [_]PhonInputItem{
        .{ .slp1 = .{ .word = "rAma", .aligned_ipa = &aligned_0 } },
        .{ .ipa = &ipa_1 },
        .{ .slp1 = .{ .word = "Darmakzetre", .aligned_ipa = null } },
    };

    for (dtypes) |dt| {
        const bytes = try buildSyntheticPhonGguf(allocator, .{
            .d_model = 256,
            .enc_layers = 2,
            .n_heads = 8,
            .d_ff = 768,
            .embed_dim = 128,
            .max_seq_len = 32,
            .weight_dtype = dt,
        });
        defer allocator.free(bytes);

        var model = try PaniniPhonModel.initFromBytes(allocator, bytes);
        defer model.deinit();

        // 1. CPU batch == CPU single (< 1e-4)
        const cpu_opts = EmbedOptions{ .ref_f32 = true, .use_gpu = false };
        const batch_cpu = try model.embedBatch(allocator, &items, cpu_opts);
        defer {
            for (batch_cpu) |*r| r.deinit(allocator);
            allocator.free(batch_cpu);
        }

        var single_0 = try model.embedSlp1(allocator, "rAma", &aligned_0, cpu_opts);
        defer single_0.deinit(allocator);
        var single_1 = try model.embedIpa(allocator, &ipa_1, cpu_opts);
        defer single_1.deinit(allocator);
        var single_2 = try model.embedSlp1(allocator, "Darmakzetre", null, cpu_opts);
        defer single_2.deinit(allocator);

        const singles = [_]*const EmbedResult{ &single_0, &single_1, &single_2 };
        var max_batch_diff: f32 = 0.0;
        for (batch_cpu, singles) |br, sr| {
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), l2Norm(br.vector), 1e-5);
            for (br.vector, sr.vector) |bv, sv| {
                const d = @abs(bv - sv);
                if (d > max_batch_diff) max_batch_diff = d;
            }
        }
        try std.testing.expect(max_batch_diff < 1e-4);

        // 2. Metal GPU ragged batch vs CPU ref_f32 (cos >= 0.9999, max_abs_diff < 1e-3)
        const gpu_opts = EmbedOptions{ .ref_f32 = false, .use_gpu = true };
        const batch_gpu = try model.embedBatch(allocator, &items, gpu_opts);
        defer {
            for (batch_gpu) |*r| r.deinit(allocator);
            allocator.free(batch_gpu);
        }

        var min_cos: f64 = 1.0;
        var max_gpu_diff: f32 = 0.0;
        for (batch_gpu, batch_cpu) |gr, cr| {
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), l2Norm(gr.vector), 1e-5);
            const c = cosineSim(gr.vector, cr.vector);
            if (c < min_cos) min_cos = c;
            for (gr.vector, cr.vector) |gv, cv| {
                const d = @abs(gv - cv);
                if (d > max_gpu_diff) max_gpu_diff = d;
            }
        }
        try std.testing.expect(min_cos >= 0.9999);
        try std.testing.expect(max_gpu_diff < 1e-3);
    }
}
