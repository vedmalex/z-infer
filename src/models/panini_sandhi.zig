//! Pure-Zig `PaniniSandhiModel` (`panini-sandhi-v1`) GGUF v3 Sandhi Boundary Classifier (Wave 16).
//!
//! 100% pure-Zig 0.17.1 (0 C/C++, 0 Python, 0 inline asm, 0 dependencies on `ashtadhyaya`).
//! Architecture (`panini-sandhi-v1`, 40 tensors, 1,821,317 params in production geometry):
//!   - Metadata: `general.architecture == "panini_sandhi"`, `panini_sandhi.schema_version == "panini-sandhi-v1"`,
//!     `d_model == 192`, `n_heads == 4`, `d_ff == 512`, `n_layers == 4`, `max_len == 96`,
//!     `vocab_size == 256`, `num_classes == 5`, `rope_theta == 10000.0`, `rms_eps == 1e-5`.
//!   - Tokenization: `32..126` -> byte, else `UNK_ID = 3`; `len == 0` or `len > max_len` -> `error.InvalidInput`.
//!   - Forward: `tok_emb` -> `n_layers` Pre-RMSNorm RoPE-NeoX MHSA + SwiGLU FFN (`runEncoderRagged`) ->
//!     `enc.norm` -> `head.weight` + `head.bias` -> `[T, num_classes]` per-character logits.
//!   - Metal GPU ragged-batch (`batch=128..256`) packs up to 256 surfaces into ONE `common.runEncoderRagged` call.

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const common = @import("panini_common.zig");

const Allocator = std.mem.Allocator;
const BlockQ8_0 = common.BlockQ8_0;
const PackedAct4 = common.PackedAct4;

pub const SCHEMA_VERSION: []const u8 = "panini-sandhi-v1";
pub const MAX_LAYERS: usize = 16;
pub const MAX_BATCH_SIZE: usize = 256;

pub const SandhiError = Allocator.Error || error{
    InvalidInput,
};

pub const SandhiConfig = struct {
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
    d_ff: usize,
    n_layers: usize,
    max_len: usize,
    vocab_size: usize,
    num_classes: usize,
    rope_theta: f32,
    rms_eps: f32,
    file_type: u32,
};

pub const InferOptions = struct {
    ref_f32: bool = false,
    use_gpu: bool = false,
};

/// Sanitize an SLP1 surface into raw byte token IDs (`32..126` -> byte, else `UNK_ID = 3`).
/// Fails closed with `error.InvalidInput` when `surface.len == 0` or `surface.len > max_len`.
pub fn tokenizeSurface(surface: []const u8, max_len: usize, out_buf: []u8) error{InvalidInput}![]const u8 {
    if (surface.len == 0 or surface.len > max_len) return error.InvalidInput;
    std.debug.assert(out_buf.len >= surface.len);
    for (surface, 0..) |b, i| {
        out_buf[i] = if (b >= common.SLP1_MIN and b <= common.SLP1_MAX) b else common.UNK_ID;
    }
    return out_buf[0..surface.len];
}

// ============================================================================
// PaniniSandhiModel
// ============================================================================

pub const PaniniSandhiModel = struct {
    allocator: Allocator,
    io: ?std.Io = null,
    file: gguf.GenericGguf,
    config: SandhiConfig,

    // Precomputed RoPE tables: shape (max_len, head_dim / 2)
    rope_cos: []f32,
    rope_sin: []f32,

    // Validated tensor views (4 + 9 * n_layers; 40 tensors for n_layers == 4)
    tok_emb: gguf.TensorView,
    enc_layers: []common.EncLayerWeights,
    enc_norm: gguf.TensorView,
    head_weight: gguf.TensorView,
    head_bias: gguf.TensorView,

    pub fn init(allocator: Allocator, io: std.Io, path: []const u8) !PaniniSandhiModel {
        var file = try gguf.GenericGguf.openWithOptions(allocator, io, path, .{ .register_metal = false });
        errdefer file.deinit();
        var model = try initFromGenericGguf(allocator, file);
        model.io = io;
        return model;
    }

    pub fn initFromBytes(allocator: Allocator, bytes: []const u8) !PaniniSandhiModel {
        var file = try gguf.GenericGguf.initFromBytes(allocator, bytes);
        errdefer file.deinit();
        return initFromGenericGguf(allocator, file);
    }

    fn initFromGenericGguf(allocator: Allocator, file: gguf.GenericGguf) !PaniniSandhiModel {
        // 1. Validate architecture & schema version (fail-closed)
        const arch = file.getString("general.architecture") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, arch, "panini_sandhi")) return error.UnsupportedArchitecture;

        const ver = file.getString("panini_sandhi.schema_version") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, ver, SCHEMA_VERSION)) return error.SchemaVersionMismatch;

        // 2. Parse & validate geometry hyperparameters
        const d_model: usize = file.getU32Opt("panini_sandhi.d_model") orelse return error.MissingMetadata;
        const n_heads: usize = file.getU32Opt("panini_sandhi.n_heads") orelse return error.MissingMetadata;
        const d_ff: usize = file.getU32Opt("panini_sandhi.d_ff") orelse return error.MissingMetadata;
        const n_layers: usize = file.getU32Opt("panini_sandhi.n_layers") orelse return error.MissingMetadata;
        const max_len: usize = file.getU32Opt("panini_sandhi.max_len") orelse return error.MissingMetadata;
        const vocab_size: usize = file.getU32Opt("panini_sandhi.vocab_size") orelse return error.MissingMetadata;
        const num_classes: usize = file.getU32Opt("panini_sandhi.num_classes") orelse return error.MissingMetadata;
        const rope_theta: f32 = file.getF32Opt("panini_sandhi.rope_theta") orelse return error.MissingMetadata;
        const rms_eps: f32 = file.getF32Opt("panini_sandhi.rms_eps") orelse return error.MissingMetadata;
        const file_type: u32 = file.getU32Opt("general.file_type") orelse 0;

        if (d_model == 0 or n_heads == 0 or d_ff == 0) return error.InvalidModelConfig;
        if (d_model % n_heads != 0) return error.InvalidModelConfig;
        const head_dim = d_model / n_heads;
        if (head_dim == 0 or head_dim % 2 != 0) return error.InvalidModelConfig;
        if (n_layers < 1 or n_layers > MAX_LAYERS) return error.InvalidModelConfig;
        if (max_len < 1 or max_len > 1024) return error.InvalidModelConfig;
        if (vocab_size != common.VOCAB_SIZE) return error.InvalidModelConfig;
        if (num_classes < 2 or num_classes > 64) return error.InvalidModelConfig;
        if (!std.math.isFinite(rope_theta) or rope_theta <= 0.0) return error.InvalidModelConfig;
        if (!std.math.isFinite(rms_eps) or rms_eps <= 0.0) return error.InvalidModelConfig;

        const config = SandhiConfig{
            .d_model = d_model,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .d_ff = d_ff,
            .n_layers = n_layers,
            .max_len = max_len,
            .vocab_size = vocab_size,
            .num_classes = num_classes,
            .rope_theta = rope_theta,
            .rms_eps = rms_eps,
            .file_type = file_type,
        };

        // 3. Validate all 4 + 9 * n_layers tensors fail-closed
        const tok_emb = try common.require2DWeight(&file, "tok_emb.weight", d_model, vocab_size);
        const enc_norm = try common.require1DF32(&file, "enc.norm.weight", d_model);
        const head_weight = try common.require2DWeight(&file, "head.weight", d_model, num_classes);
        const head_bias = try common.require1DF32(&file, "head.bias", num_classes);

        const enc_layers = try allocator.alloc(common.EncLayerWeights, n_layers);
        errdefer allocator.free(enc_layers);
        var name_buf: [64]u8 = undefined;
        for (0..n_layers) |l| {
            enc_layers[l] = .{
                .attn_norm = try common.require1DF32Fmt(&file, &name_buf, "enc.blk.{d}.attn_norm.weight", l, d_model),
                .attn_q = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.attn_q.weight", l, d_model, d_model),
                .attn_k = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.attn_k.weight", l, d_model, d_model),
                .attn_v = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.attn_v.weight", l, d_model, d_model),
                .attn_o = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.attn_output.weight", l, d_model, d_model),
                .ffn_norm = try common.require1DF32Fmt(&file, &name_buf, "enc.blk.{d}.ffn_norm.weight", l, d_model),
                .ffn_gate = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.ffn_gate.weight", l, d_model, d_ff),
                .ffn_up = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.ffn_up.weight", l, d_model, d_ff),
                .ffn_down = try common.require2DFmt(&file, &name_buf, "enc.blk.{d}.ffn_down.weight", l, d_ff, d_model),
            };
        }

        // 4. Precompute RoPE tables for `max_len`
        var rope = try common.precomputeRopeTables(allocator, max_len, head_dim, rope_theta);
        errdefer rope.deinit(allocator);

        return PaniniSandhiModel{
            .allocator = allocator,
            .io = null,
            .file = file,
            .config = config,
            .rope_cos = rope.cos,
            .rope_sin = rope.sin,
            .tok_emb = tok_emb,
            .enc_layers = enc_layers,
            .enc_norm = enc_norm,
            .head_weight = head_weight,
            .head_bias = head_bias,
        };
    }

    pub fn deinit(self: *PaniniSandhiModel) void {
        self.allocator.free(self.rope_cos);
        self.allocator.free(self.rope_sin);
        self.allocator.free(self.enc_layers);
        self.file.deinit();
    }

    pub fn fileType(self: *const PaniniSandhiModel) u32 {
        return self.config.file_type;
    }

    fn encConfig(self: *const PaniniSandhiModel) common.EncConfig {
        return .{
            .d_model = self.config.d_model,
            .d_ff = self.config.d_ff,
            .n_heads = self.config.n_heads,
            .head_dim = self.config.head_dim,
            .max_pos = self.config.max_len,
            .rms_eps = self.config.rms_eps,
        };
    }

    /// Predict per-character boundary logits for a batch of SLP1 surfaces.
    /// Packs up to `MAX_BATCH_SIZE` (256) surfaces into ONE `common.runEncoderRagged` call
    /// (Metal GPU when `use_gpu and !ref_f32`, deterministic CPU fallback otherwise),
    /// followed by `head.weight` + `head.bias`.
    /// Returns a slice of length `surfaces.len`, where `result[i]` has length
    /// `surfaces[i].len * config.num_classes` (row-major `[pos * num_classes + class]`).
    /// Caller owns both each inner slice and the outer slice.
    pub fn predictLogitsBatch(
        self: *const PaniniSandhiModel,
        allocator: Allocator,
        surfaces: []const []const u8,
        opts: InferOptions,
    ) SandhiError![][]f32 {
        if (surfaces.len == 0) return &.{};

        // Fail-closed upfront validation of every surface
        for (surfaces) |s| {
            if (s.len == 0 or s.len > self.config.max_len) return error.InvalidInput;
        }

        const out = try allocator.alloc([]f32, surfaces.len);
        var built: usize = 0;
        errdefer {
            for (out[0..built]) |row| allocator.free(row);
            allocator.free(out);
        }

        const d_model = self.config.d_model;
        const num_classes = self.config.num_classes;
        const cfg = self.encConfig();
        const bias_ptr = self.head_bias.asF32Ptr();

        var chunk_start: usize = 0;
        while (chunk_start < surfaces.len) {
            const chunk_end = @min(chunk_start + MAX_BATCH_SIZE, surfaces.len);
            const chunk = surfaces[chunk_start..chunk_end];

            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            const aa = arena.allocator();

            var t_total: usize = 0;
            for (chunk) |s| t_total += s.len;

            const x_in = try aa.alloc(f32, t_total * d_model);
            const enc_out = try aa.alloc(f32, t_total * d_model);
            const seq_offsets = try aa.alloc(u32, chunk.len);
            const seq_lens = try aa.alloc(u32, chunk.len);
            const token_seq_id = try aa.alloc(u32, t_total);
            const token_pos = try aa.alloc(u32, t_total);

            var cur_off: usize = 0;
            for (chunk, 0..) |s, si| {
                seq_offsets[si] = @intCast(cur_off);
                seq_lens[si] = @intCast(s.len);
                for (s, 0..) |b, p| {
                    const tok: u8 = if (b >= common.SLP1_MIN and b <= common.SLP1_MAX) b else common.UNK_ID;
                    token_seq_id[cur_off + p] = @intCast(si);
                    token_pos[cur_off + p] = @intCast(p);
                    common.embeddingLookup(self.tok_emb, tok, x_in[(cur_off + p) * d_model ..][0..d_model], 1.0);
                }
                cur_off += s.len;
            }

            // Single 1-pass ragged-batch encoder call (Metal GPU or CPU)
            try common.runEncoderRagged(
                aa,
                &self.file,
                x_in,
                enc_out,
                t_total,
                seq_offsets,
                seq_lens,
                token_seq_id,
                token_pos,
                cfg,
                self.enc_layers,
                self.enc_norm,
                self.rope_cos,
                self.rope_sin,
                opts.use_gpu,
                opts.ref_f32,
            );

            // Classification head: `head.weight` + `head.bias`
            const logits_flat = try aa.alloc(f32, t_total * num_classes);
            var act_packed: ?[]PackedAct4 = null;
            var act_q8: ?[]BlockQ8_0 = null;
            if (!opts.ref_f32 and self.head_weight.dtype == .q8_0) {
                const n_blocks = d_model / 32;
                if (t_total == 1) {
                    act_q8 = try aa.alloc(BlockQ8_0, n_blocks);
                } else {
                    const n_chunks = (t_total + 3) / 4;
                    act_packed = try aa.alloc(PackedAct4, n_chunks * n_blocks);
                }
                common.quantizeBatchInput(enc_out, t_total, d_model, act_packed, act_q8);
            }
            common.linearBatch(
                self.head_weight,
                enc_out,
                act_packed,
                act_q8,
                logits_flat,
                t_total,
                d_model,
                num_classes,
                opts.ref_f32,
            );

            for (0..t_total) |t| {
                common.addBiasInPlace(logits_flat[t * num_classes ..][0..num_classes], bias_ptr);
            }

            // Copy per-surface logits to caller-owned slices
            for (chunk, 0..) |s, si| {
                const off: usize = seq_offsets[si];
                const len: usize = s.len * num_classes;
                const dst = try allocator.alloc(f32, len);
                @memcpy(dst, logits_flat[off * num_classes ..][0..len]);
                out[chunk_start + si] = dst;
                built += 1;
            }

            chunk_start = chunk_end;
        }

        return out;
    }

    /// Score a candidate split of `surface` at `split_positions` using the exact formula:
    ///   `p = softmax(logits[i])`
    ///   `p_inside = @max(p[0], 1e-12)`
    ///   `p_boundary = @max(1 - p[0], 1e-12)`
    ///   `score = sum_i (is_split[i] ? log(p_boundary) : log(p_inside))`
    pub fn scoreSplit(
        self: *const PaniniSandhiModel,
        allocator: Allocator,
        surface: []const u8,
        split_positions: []const usize,
        opts: InferOptions,
    ) SandhiError!f32 {
        if (surface.len == 0 or surface.len > self.config.max_len) return error.InvalidInput;
        for (split_positions) |pos| {
            if (pos >= surface.len) return error.InvalidInput;
        }

        const batch = [_][]const u8{surface};
        const logits_batch = try self.predictLogitsBatch(allocator, &batch, opts);
        defer {
            for (logits_batch) |row| allocator.free(row);
            allocator.free(logits_batch);
        }

        const logits = logits_batch[0];
        const num_classes = self.config.num_classes;

        var is_split_buf: [1024]bool = @splat(false);
        for (split_positions) |pos| {
            is_split_buf[pos] = true;
        }

        var prob_buf: [64]f32 = undefined;
        var total_log_prob: f32 = 0.0;
        for (0..surface.len) |i| {
            const p = prob_buf[0..num_classes];
            @memcpy(p, logits[i * num_classes ..][0..num_classes]);
            common.softmaxInPlace(p);
            const p_inside = @max(p[0], @as(f32, 1e-12));
            const p_boundary = @max(@as(f32, 1.0) - p[0], @as(f32, 1e-12));
            total_log_prob += if (is_split_buf[i]) @log(p_boundary) else @log(p_inside);
        }
        return total_log_prob;
    }
};

// ============================================================================
// Synthetic GGUF v3 Builder & Unit Tests (Wave 16)
// ============================================================================

pub const SyntheticSandhiSpec = struct {
    d_model: u32 = 192,
    n_heads: u32 = 4,
    d_ff: u32 = 512,
    n_layers: u32 = 4,
    max_len: u32 = 96,
    num_classes: u32 = 5,
    weight_dtype: gguf.GgmlType = .f16,
    architecture: []const u8 = "panini_sandhi",
    schema_ver: []const u8 = SCHEMA_VERSION,
    seed: u64 = 0x5A1D_1001,
};

pub fn buildSyntheticSandhiGguf(allocator: Allocator, spec: SyntheticSandhiSpec) ![]u8 {
    var w = common.SynthGgufWriter.init(allocator);
    defer w.deinit();

    var prng = std.Random.DefaultPrng.init(spec.seed);
    const rand = prng.random();

    const ftype: u32 = switch (spec.weight_dtype) {
        .f32 => 0,
        .f16 => 1,
        .q8_0 => 7,
        else => 0,
    };

    try w.addKvStr("general.architecture", spec.architecture);
    try w.addKvStr("general.name", "panini-sandhi-synth-test");
    try w.addKvU32("general.alignment", 32);
    try w.addKvU32("general.file_type", ftype);
    try w.addKvStr("panini_sandhi.schema_version", spec.schema_ver);
    try w.addKvU32("panini_sandhi.d_model", spec.d_model);
    try w.addKvU32("panini_sandhi.n_heads", spec.n_heads);
    try w.addKvU32("panini_sandhi.d_ff", spec.d_ff);
    try w.addKvU32("panini_sandhi.n_layers", spec.n_layers);
    try w.addKvU32("panini_sandhi.max_len", spec.max_len);
    try w.addKvU32("panini_sandhi.vocab_size", common.VOCAB_SIZE);
    try w.addKvU32("panini_sandhi.num_classes", spec.num_classes);
    try w.addKvF32("panini_sandhi.rope_theta", 10000.0);
    try w.addKvF32("panini_sandhi.rms_eps", 1e-5);

    const d: usize = spec.d_model;
    const dff: usize = spec.d_ff;
    const nc: usize = spec.num_classes;
    const wdt = spec.weight_dtype;

    try w.addTensor2DRand("tok_emb.weight", d, common.VOCAB_SIZE, wdt, rand);

    var nbuf: [64]u8 = undefined;
    for (0..spec.n_layers) |l| {
        try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_norm.weight", .{l}) catch unreachable, d, true, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_q.weight", .{l}) catch unreachable, d, d, wdt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_k.weight", .{l}) catch unreachable, d, d, wdt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_v.weight", .{l}) catch unreachable, d, d, wdt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.attn_output.weight", .{l}) catch unreachable, d, d, wdt, rand);
        try w.addTensor1DF32Rand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.ffn_norm.weight", .{l}) catch unreachable, d, true, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.ffn_gate.weight", .{l}) catch unreachable, d, dff, wdt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.ffn_up.weight", .{l}) catch unreachable, d, dff, wdt, rand);
        try w.addTensor2DRand(std.fmt.bufPrint(&nbuf, "enc.blk.{d}.ffn_down.weight", .{l}) catch unreachable, dff, d, wdt, rand);
    }

    try w.addTensor1DF32Rand("enc.norm.weight", d, true, rand);
    try w.addTensor2DRand("head.weight", d, nc, wdt, rand);
    try w.addTensor1DF32Rand("head.bias", nc, false, rand);

    return w.finish();
}

test "W16 panini_sandhi: tokenizeSurface and fail-closed metadata/input bounds" {
    const allocator = std.testing.allocator;

    var buf: [16]u8 = undefined;
    const toks = try tokenizeSurface("a\x01\xC3z", 16, &buf);
    try std.testing.expectEqualSlices(u8, &.{ 'a', common.UNK_ID, common.UNK_ID, 'z' }, toks);
    try std.testing.expectError(error.InvalidInput, tokenizeSurface("", 16, &buf));
    try std.testing.expectError(error.InvalidInput, tokenizeSurface("abcde", 4, &buf));

    const bad_arch = try buildSyntheticSandhiGguf(allocator, .{ .d_model = 64, .d_ff = 128, .n_layers = 1, .architecture = "panini_ctx" });
    defer allocator.free(bad_arch);
    try std.testing.expectError(error.UnsupportedArchitecture, PaniniSandhiModel.initFromBytes(allocator, bad_arch));

    const bad_ver = try buildSyntheticSandhiGguf(allocator, .{ .d_model = 64, .d_ff = 128, .n_layers = 1, .schema_ver = "panini-sandhi-v2" });
    defer allocator.free(bad_ver);
    try std.testing.expectError(error.SchemaVersionMismatch, PaniniSandhiModel.initFromBytes(allocator, bad_ver));

    const valid = try buildSyntheticSandhiGguf(allocator, .{ .d_model = 64, .d_ff = 128, .n_layers = 1, .max_len = 8, .weight_dtype = .f32 });
    defer allocator.free(valid);
    try std.testing.expectError(error.TruncatedTensorData, PaniniSandhiModel.initFromBytes(allocator, valid[0 .. valid.len - 64]));

    var model = try PaniniSandhiModel.initFromBytes(allocator, valid);
    defer model.deinit();

    // Empty surface or len > max_len -> error.InvalidInput
    try std.testing.expectError(error.InvalidInput, model.predictLogitsBatch(allocator, &.{""}, .{}));
    try std.testing.expectError(error.InvalidInput, model.predictLogitsBatch(allocator, &.{"123456789"}, .{}));
    try std.testing.expectError(error.InvalidInput, model.scoreSplit(allocator, "abc", &.{3}, .{}));

    // Empty batch -> empty slice
    const empty_res = try model.predictLogitsBatch(allocator, &.{}, .{});
    try std.testing.expectEqual(@as(usize, 0), empty_res.len);
}

test "W16 panini_sandhi: CPU vs Metal GPU ragged-batch parity and scoreSplit" {
    const allocator = std.testing.allocator;

    const surfaces = [_][]const u8{
        "Darmakzetre",
        "kurukzetre",
        "samavetAyuyutsavaH",
        "mAmakAHpARqavAScEva",
        "kimakurvatasaYjaya",
        "rAmo'gacCat",
    };

    const dtypes = [_]gguf.GgmlType{ .f16, .q8_0 };
    for (dtypes) |dt| {
        const bytes = try buildSyntheticSandhiGguf(allocator, .{
            .d_model = 192,
            .n_heads = 4,
            .d_ff = 512,
            .n_layers = 4,
            .max_len = 96,
            .num_classes = 5,
            .weight_dtype = dt,
            .seed = 0x5A1D_1920,
        });
        defer allocator.free(bytes);

        var model = try PaniniSandhiModel.initFromBytes(allocator, bytes);
        defer model.deinit();

        const cpu_logits = try model.predictLogitsBatch(allocator, &surfaces, .{ .ref_f32 = true, .use_gpu = false });
        defer {
            for (cpu_logits) |row| allocator.free(row);
            allocator.free(cpu_logits);
        }

        const gpu_logits = try model.predictLogitsBatch(allocator, &surfaces, .{ .ref_f32 = false, .use_gpu = true });
        defer {
            for (gpu_logits) |row| allocator.free(row);
            allocator.free(gpu_logits);
        }

        try std.testing.expectEqual(surfaces.len, cpu_logits.len);
        try std.testing.expectEqual(surfaces.len, gpu_logits.len);

        var max_abs_diff: f32 = 0.0;
        var total_pos: usize = 0;
        var argmax_matches: usize = 0;

        for (surfaces, 0..) |s, si| {
            try std.testing.expectEqual(s.len * 5, cpu_logits[si].len);
            try std.testing.expectEqual(s.len * 5, gpu_logits[si].len);

            for (0..s.len) |pos| {
                const c_row = cpu_logits[si][pos * 5 ..][0..5];
                const g_row = gpu_logits[si][pos * 5 ..][0..5];
                for (c_row, g_row) |cv, gv| {
                    try std.testing.expect(std.math.isFinite(cv));
                    try std.testing.expect(std.math.isFinite(gv));
                    const d = @abs(cv - gv);
                    if (d > max_abs_diff) max_abs_diff = d;
                }
                if (common.argmaxU8(c_row) == common.argmaxU8(g_row)) {
                    argmax_matches += 1;
                }
                total_pos += 1;
            }
        }

        try std.testing.expect(max_abs_diff < 1e-2);
        try std.testing.expectEqual(total_pos, argmax_matches);

        // Verify scoreSplit returns finite negative log-prob and matches CPU vs GPU
        const s_cpu = try model.scoreSplit(allocator, surfaces[0], &.{5}, .{ .ref_f32 = true, .use_gpu = false });
        const s_gpu = try model.scoreSplit(allocator, surfaces[0], &.{5}, .{ .ref_f32 = false, .use_gpu = true });
        try std.testing.expect(std.math.isFinite(s_cpu) and s_cpu <= 0.0);
        try std.testing.expect(std.math.isFinite(s_gpu) and s_gpu <= 0.0);
        try std.testing.expect(@abs(s_cpu - s_gpu) < 5e-2);
    }
}
