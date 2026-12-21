const std = @import("std");
const safetensors = @import("../core/safetensors.zig");
const hf_tokenizer = @import("../core/hf_tokenizer.zig");
const dac_decoder = @import("../core/dac_decoder.zig");
const kernels = @import("../core/kernels.zig");
const conformer = @import("../core/conformer.zig");

pub const NUM_CODEBOOKS: usize = 8;
pub const AUDIO_VOCAB_SIZE: usize = 1026;
pub const BOC_ID: u32 = 1024;
pub const EOC_ID: u32 = 1025;
pub const MAX_ACOUSTIC_CODE: u32 = 1023;
pub const DEFAULT_GROUP_SIZE: usize = 64;

pub const HiggsV3Config = struct {
    n_layers: usize = 36,
    hidden_size: usize = 2560,
    intermediate_size: usize = 9728,
    n_heads: usize = 32,
    n_kv_heads: usize = 8,
    head_dim: usize = 128,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1_000_000.0,
    vocab_size: usize = 151_936,
    num_codebooks: usize = NUM_CODEBOOKS,
    audio_vocab_size: usize = AUDIO_VOCAB_SIZE,
    group_size: usize = DEFAULT_GROUP_SIZE,
};

pub const SynthesizeOptions = struct {
    max_frames: usize = 500,
    temperature: f32 = 0.8,
    top_k: usize = 50,
    seed: u64 = 42,
};

pub const SynthesizeResult = struct {
    pcm: []f32,
    sample_rate: u32,
    n_frames: usize,

    pub fn deinit(self: *SynthesizeResult, allocator: std.mem.Allocator) void {
        allocator.free(self.pcm);
        self.pcm = &.{};
        self.n_frames = 0;
    }
};

/// Zero-copy MLX affine 8-bit quantized linear layer.
/// Stores pointers directly into the mmap'd safetensors buffer.
/// Weight packing: 4 little-endian u8 values per u32.
/// Per-group dequantization: `w = @as(f32, @floatFromInt(q)) * scale + bias`.
pub const MlxAffine8Linear = struct {
    weight_u32: [*]align(1) const u32,
    scales_bf16: [*]align(1) const u16,
    biases_bf16: [*]align(1) const u16,
    rows: usize,
    cols: usize,
    group_size: usize = DEFAULT_GROUP_SIZE,

    pub fn initFromSafetensors(
        sf: *const safetensors.SafetensorsFile,
        base_name: []const u8,
        expected_rows: usize,
        expected_cols: usize,
        group_size: usize,
    ) !MlxAffine8Linear {
        std.debug.assert(expected_cols % 4 == 0);
        std.debug.assert(expected_cols % group_size == 0);

        var name_buf: [256]u8 = undefined;

        const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{base_name});
        const w_info = try sf.requireTensor(w_name);
        if (w_info.dtype != .u32) return error.UnexpectedTensorDtype;
        if (w_info.n_dims != 2 or w_info.dims[0] != expected_rows or w_info.dims[1] != expected_cols / 4) {
            return error.UnexpectedTensorShape;
        }
        if (w_info.data.len < expected_rows * (expected_cols / 4) * @sizeOf(u32)) {
            return error.TruncatedTensorData;
        }

        const n_groups = expected_cols / group_size;

        const s_name = try std.fmt.bufPrint(&name_buf, "{s}.scales", .{base_name});
        const s_info = try sf.requireTensor(s_name);
        if (s_info.dtype != .bf16) return error.UnexpectedTensorDtype;
        if (s_info.n_dims != 2 or s_info.dims[0] != expected_rows or s_info.dims[1] != n_groups) {
            return error.UnexpectedTensorShape;
        }
        if (s_info.data.len < expected_rows * n_groups * @sizeOf(u16)) {
            return error.TruncatedTensorData;
        }

        const b_name = try std.fmt.bufPrint(&name_buf, "{s}.biases", .{base_name});
        const b_info = try sf.requireTensor(b_name);
        if (b_info.dtype != .bf16) return error.UnexpectedTensorDtype;
        if (b_info.n_dims != 2 or b_info.dims[0] != expected_rows or b_info.dims[1] != n_groups) {
            return error.UnexpectedTensorShape;
        }
        if (b_info.data.len < expected_rows * n_groups * @sizeOf(u16)) {
            return error.TruncatedTensorData;
        }

        return .{
            .weight_u32 = @ptrCast(w_info.data.ptr),
            .scales_bf16 = @ptrCast(s_info.data.ptr),
            .biases_bf16 = @ptrCast(b_info.data.ptr),
            .rows = expected_rows,
            .cols = expected_cols,
            .group_size = group_size,
        };
    }

    /// On-the-fly SIMD `@Vector(8, f32)` dequantize + dot product for a single row.
    pub inline fn dotRow(self: *const MlxAffine8Linear, row: usize, x: []const f32) f32 {
        std.debug.assert(row < self.rows);
        std.debug.assert(x.len >= self.cols);

        const V8 = @Vector(8, f32);
        const packed_stride = self.cols / 4;
        const n_groups = self.cols / self.group_size;

        const w_row = self.weight_u32 + row * packed_stride;
        const s_row = self.scales_bf16 + row * n_groups;
        const b_row = self.biases_bf16 + row * n_groups;

        var acc0: V8 = @splat(0.0);
        var acc1: V8 = @splat(0.0);

        for (0..n_groups) |g| {
            const scale = safetensors.bf16ToF32(s_row[g]);
            const bias = safetensors.bf16ToF32(b_row[g]);
            const scale_v: V8 = @splat(scale);
            const bias_v: V8 = @splat(bias);

            const g_start = g * self.group_size;
            const g_end = g_start + self.group_size;

            var i = g_start;
            while (i + 16 <= g_end) : (i += 16) {
                const p0 = w_row[i / 4];
                const p1 = w_row[i / 4 + 1];
                const q0: V8 = .{
                    @floatFromInt(@as(u8, @truncate(p0))),
                    @floatFromInt(@as(u8, @truncate(p0 >> 8))),
                    @floatFromInt(@as(u8, @truncate(p0 >> 16))),
                    @floatFromInt(@as(u8, @truncate(p0 >> 24))),
                    @floatFromInt(@as(u8, @truncate(p1))),
                    @floatFromInt(@as(u8, @truncate(p1 >> 8))),
                    @floatFromInt(@as(u8, @truncate(p1 >> 16))),
                    @floatFromInt(@as(u8, @truncate(p1 >> 24))),
                };
                const w0 = @mulAdd(V8, q0, scale_v, bias_v);
                const x0: V8 = x[i..][0..8].*;
                acc0 = @mulAdd(V8, w0, x0, acc0);

                const p2 = w_row[i / 4 + 2];
                const p3 = w_row[i / 4 + 3];
                const q1: V8 = .{
                    @floatFromInt(@as(u8, @truncate(p2))),
                    @floatFromInt(@as(u8, @truncate(p2 >> 8))),
                    @floatFromInt(@as(u8, @truncate(p2 >> 16))),
                    @floatFromInt(@as(u8, @truncate(p2 >> 24))),
                    @floatFromInt(@as(u8, @truncate(p3))),
                    @floatFromInt(@as(u8, @truncate(p3 >> 8))),
                    @floatFromInt(@as(u8, @truncate(p3 >> 16))),
                    @floatFromInt(@as(u8, @truncate(p3 >> 24))),
                };
                const w1 = @mulAdd(V8, q1, scale_v, bias_v);
                const x1: V8 = x[i + 8 ..][0..8].*;
                acc1 = @mulAdd(V8, w1, x1, acc1);
            }
            while (i + 8 <= g_end) : (i += 8) {
                const p0 = w_row[i / 4];
                const p1 = w_row[i / 4 + 1];
                const q0: V8 = .{
                    @floatFromInt(@as(u8, @truncate(p0))),
                    @floatFromInt(@as(u8, @truncate(p0 >> 8))),
                    @floatFromInt(@as(u8, @truncate(p0 >> 16))),
                    @floatFromInt(@as(u8, @truncate(p0 >> 24))),
                    @floatFromInt(@as(u8, @truncate(p1))),
                    @floatFromInt(@as(u8, @truncate(p1 >> 8))),
                    @floatFromInt(@as(u8, @truncate(p1 >> 16))),
                    @floatFromInt(@as(u8, @truncate(p1 >> 24))),
                };
                const w0 = @mulAdd(V8, q0, scale_v, bias_v);
                const x0: V8 = x[i..][0..8].*;
                acc0 = @mulAdd(V8, w0, x0, acc0);
            }
        }

        return @reduce(.Add, acc0 + acc1);
    }

    const MatVecCtx = struct {
        linear: *const MlxAffine8Linear,
        x: []const f32,
        out: []f32,
        next_row: std.atomic.Value(usize),
    };

    const TILE_ROWS: usize = 32;

    fn matVecWorker(ctx_ptr: *const anyopaque, _: usize, _: usize) void {
        const ctx: *MatVecCtx = @constCast(@ptrCast(@alignCast(ctx_ptr)));
        const rows = ctx.linear.rows;
        while (true) {
            const start = ctx.next_row.fetchAdd(TILE_ROWS, .monotonic);
            if (start >= rows) break;
            const end = @min(start + TILE_ROWS, rows);
            for (start..end) |r| {
                ctx.out[r] = ctx.linear.dotRow(r, ctx.x);
            }
        }
    }

    /// Parallel matrix-vector multiply with dynamic 32-row tile stealing.
    /// Zero allocations, zero full-matrix dequantization.
    pub fn matVecParallel(
        self: *const MlxAffine8Linear,
        pool: *kernels.ThreadPool,
        x: []const f32,
        out: []f32,
    ) void {
        std.debug.assert(out.len >= self.rows);
        std.debug.assert(x.len >= self.cols);

        var ctx = MatVecCtx{
            .linear = self,
            .x = x,
            .out = out,
            .next_row = .init(0),
        };
        pool.dispatch(matVecWorker, &ctx);
    }

    /// Dequantizes a single embedding row into `out[0..self.cols]`.
    pub fn lookupRow(self: *const MlxAffine8Linear, token_id: usize, out: []f32) void {
        std.debug.assert(token_id < self.rows);
        std.debug.assert(out.len >= self.cols);

        const packed_stride = self.cols / 4;
        const n_groups = self.cols / self.group_size;
        safetensors.dequantMlxAffine8BitRow(
            out[0..self.cols],
            self.weight_u32 + token_id * packed_stride,
            self.scales_bf16 + token_id * n_groups,
            self.biases_bf16 + token_id * n_groups,
            self.cols,
            self.group_size,
        );
    }
};

const TransformerLayer = struct {
    input_layernorm: []f32, // [2560]
    q_proj: MlxAffine8Linear, // [4096, 2560]
    k_proj: MlxAffine8Linear, // [1024, 2560]
    v_proj: MlxAffine8Linear, // [1024, 2560]
    o_proj: MlxAffine8Linear, // [2560, 4096]
    q_norm: []f32, // [128]
    k_norm: []f32, // [128]
    post_attention_layernorm: []f32, // [2560]
    gate_proj: MlxAffine8Linear, // [9728, 2560]
    up_proj: MlxAffine8Linear, // [9728, 2560]
    down_proj: MlxAffine8Linear, // [2560, 9728]

    fn loadTensorF32(
        sf: *const safetensors.SafetensorsFile,
        allocator: std.mem.Allocator,
        name: []const u8,
        expected_elems: usize,
    ) ![]f32 {
        const info = try sf.requireTensor(name);
        const ne = try info.numElements();
        if (ne != expected_elems) return error.UnexpectedTensorShape;
        return try info.copyToF32(allocator);
    }

    fn init(
        allocator: std.mem.Allocator,
        sf: *const safetensors.SafetensorsFile,
        layer_idx: usize,
        cfg: HiggsV3Config,
    ) !TransformerLayer {
        var name_buf: [256]u8 = undefined;

        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        const in_ln_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.input_layernorm.weight", .{layer_idx});
        const input_layernorm = try loadTensorF32(sf, allocator, in_ln_name, cfg.hidden_size);
        errdefer allocator.free(input_layernorm);

        const q_norm_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.q_norm.weight", .{layer_idx});
        const q_norm = try loadTensorF32(sf, allocator, q_norm_name, cfg.head_dim);
        errdefer allocator.free(q_norm);

        const k_norm_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.k_norm.weight", .{layer_idx});
        const k_norm = try loadTensorF32(sf, allocator, k_norm_name, cfg.head_dim);
        errdefer allocator.free(k_norm);

        const post_ln_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.post_attention_layernorm.weight", .{layer_idx});
        const post_attention_layernorm = try loadTensorF32(sf, allocator, post_ln_name, cfg.hidden_size);
        errdefer allocator.free(post_attention_layernorm);

        const q_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.q_proj", .{layer_idx});
        const q_proj = try MlxAffine8Linear.initFromSafetensors(sf, q_proj_name, q_dim, cfg.hidden_size, cfg.group_size);

        const k_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.k_proj", .{layer_idx});
        const k_proj = try MlxAffine8Linear.initFromSafetensors(sf, k_proj_name, kv_dim, cfg.hidden_size, cfg.group_size);

        const v_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.v_proj", .{layer_idx});
        const v_proj = try MlxAffine8Linear.initFromSafetensors(sf, v_proj_name, kv_dim, cfg.hidden_size, cfg.group_size);

        const o_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.self_attn.o_proj", .{layer_idx});
        const o_proj = try MlxAffine8Linear.initFromSafetensors(sf, o_proj_name, cfg.hidden_size, q_dim, cfg.group_size);

        const gate_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.gate_proj", .{layer_idx});
        const gate_proj = try MlxAffine8Linear.initFromSafetensors(sf, gate_proj_name, cfg.intermediate_size, cfg.hidden_size, cfg.group_size);

        const up_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.up_proj", .{layer_idx});
        const up_proj = try MlxAffine8Linear.initFromSafetensors(sf, up_proj_name, cfg.intermediate_size, cfg.hidden_size, cfg.group_size);

        const down_proj_name = try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mlp.down_proj", .{layer_idx});
        const down_proj = try MlxAffine8Linear.initFromSafetensors(sf, down_proj_name, cfg.hidden_size, cfg.intermediate_size, cfg.group_size);

        return .{
            .input_layernorm = input_layernorm,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .o_proj = o_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .post_attention_layernorm = post_attention_layernorm,
            .gate_proj = gate_proj,
            .up_proj = up_proj,
            .down_proj = down_proj,
        };
    }

    fn deinit(self: *TransformerLayer, allocator: std.mem.Allocator) void {
        allocator.free(self.input_layernorm);
        allocator.free(self.q_norm);
        allocator.free(self.k_norm);
        allocator.free(self.post_attention_layernorm);
    }
};

/// KV cache laid out as `[n_layers][n_kv_heads][max_seq][head_dim]` for contiguous per-head dot products.
const KvCache = struct {
    k: []f32,
    v: []f32,
    n_layers: usize,
    n_kv_heads: usize,
    max_seq: usize,
    head_dim: usize,

    fn init(allocator: std.mem.Allocator, cfg: HiggsV3Config, max_seq: usize) !KvCache {
        const total = cfg.n_layers * cfg.n_kv_heads * max_seq * cfg.head_dim;
        const k = try allocator.alloc(f32, total);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, total);
        errdefer allocator.free(v);
        return .{
            .k = k,
            .v = v,
            .n_layers = cfg.n_layers,
            .n_kv_heads = cfg.n_kv_heads,
            .max_seq = max_seq,
            .head_dim = cfg.head_dim,
        };
    }

    fn deinit(self: *KvCache, allocator: std.mem.Allocator) void {
        allocator.free(self.k);
        allocator.free(self.v);
        self.* = undefined;
    }

    inline fn headBase(self: *const KvCache, layer: usize, kv_head: usize) usize {
        return ((layer * self.n_kv_heads + kv_head) * self.max_seq) * self.head_dim;
    }

    inline fn kAt(self: *KvCache, layer: usize, kv_head: usize, pos: usize) []f32 {
        const off = self.headBase(layer, kv_head) + pos * self.head_dim;
        return self.k[off .. off + self.head_dim];
    }

    inline fn vAt(self: *KvCache, layer: usize, kv_head: usize, pos: usize) []f32 {
        const off = self.headBase(layer, kv_head) + pos * self.head_dim;
        return self.v[off .. off + self.head_dim];
    }
};

const ScratchBuffers = struct {
    hidden: []f32,
    norm_buf: []f32,
    q_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    attn_out: []f32,
    proj_out: []f32,
    gate_buf: []f32,
    up_buf: []f32,
    scores: []f32,
    logits: []f32,

    fn init(allocator: std.mem.Allocator, cfg: HiggsV3Config, max_seq: usize) !ScratchBuffers {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        const hidden = try allocator.alloc(f32, cfg.hidden_size);
        errdefer allocator.free(hidden);
        const norm_buf = try allocator.alloc(f32, cfg.hidden_size);
        errdefer allocator.free(norm_buf);
        const q_buf = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(attn_out);
        const proj_out = try allocator.alloc(f32, cfg.hidden_size);
        errdefer allocator.free(proj_out);
        const gate_buf = try allocator.alloc(f32, cfg.intermediate_size);
        errdefer allocator.free(gate_buf);
        const up_buf = try allocator.alloc(f32, cfg.intermediate_size);
        errdefer allocator.free(up_buf);
        const scores = try allocator.alloc(f32, max_seq);
        errdefer allocator.free(scores);
        const logits = try allocator.alloc(f32, cfg.num_codebooks * cfg.audio_vocab_size);
        errdefer allocator.free(logits);

        return .{
            .hidden = hidden,
            .norm_buf = norm_buf,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .proj_out = proj_out,
            .gate_buf = gate_buf,
            .up_buf = up_buf,
            .scores = scores,
            .logits = logits,
        };
    }

    fn deinit(self: *ScratchBuffers, allocator: std.mem.Allocator) void {
        allocator.free(self.hidden);
        allocator.free(self.norm_buf);
        allocator.free(self.q_buf);
        allocator.free(self.k_buf);
        allocator.free(self.v_buf);
        allocator.free(self.attn_out);
        allocator.free(self.proj_out);
        allocator.free(self.gate_buf);
        allocator.free(self.up_buf);
        allocator.free(self.scores);
        allocator.free(self.logits);
        self.* = undefined;
    }
};

pub const HiggsTtsV3 = struct {
    allocator: std.mem.Allocator,
    config: HiggsV3Config,
    sf: safetensors.SafetensorsFile,
    tokenizer: hf_tokenizer.HfTokenizer,
    dac: dac_decoder.DacDecoder,
    pool: *kernels.ThreadPool,

    embed_tokens: MlxAffine8Linear,
    layers: []TransformerLayer,
    final_norm: []f32, // [2560]
    multimodal_embed_bf16: [*]align(1) const u16, // [8208, 2560]

    pub fn initFromDir(
        allocator: std.mem.Allocator,
        io: std.Io,
        model_dir: []const u8,
        threads: usize,
    ) !HiggsTtsV3 {
        const cfg = HiggsV3Config{};

        const model_path = try std.fs.path.join(allocator, &.{ model_dir, "model.safetensors" });
        defer allocator.free(model_path);

        const tok_path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
        defer allocator.free(tok_path);

        var sf = try safetensors.SafetensorsFile.open(allocator, io, model_path);
        errdefer sf.deinit();

        var tokenizer = try hf_tokenizer.HfTokenizer.initFromFile(allocator, io, tok_path);
        errdefer tokenizer.deinit();

        var dac = try dac_decoder.DacDecoder.initFromSafetensors(allocator, &sf);
        errdefer dac.deinit();

        const embed_tokens = try MlxAffine8Linear.initFromSafetensors(
            &sf,
            "backbone.embed_tokens",
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.group_size,
        );

        const layers = try allocator.alloc(TransformerLayer, cfg.n_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (0..loaded_layers) |i| layers[i].deinit(allocator);
            allocator.free(layers);
        }

        for (0..cfg.n_layers) |i| {
            layers[i] = try TransformerLayer.init(allocator, &sf, i, cfg);
            loaded_layers += 1;
        }

        const norm_info = try sf.requireTensor("backbone.norm.weight");
        if ((try norm_info.numElements()) != cfg.hidden_size) return error.UnexpectedTensorShape;
        const final_norm = try norm_info.copyToF32(allocator);
        errdefer allocator.free(final_norm);

        const mm_rows = cfg.num_codebooks * cfg.audio_vocab_size;
        const mm_info = try sf.requireTensor("multimodal_embedding.weight");
        if (mm_info.dtype != .bf16) return error.UnexpectedTensorDtype;
        if (mm_info.n_dims != 2 or mm_info.dims[0] != mm_rows or mm_info.dims[1] != cfg.hidden_size) {
            return error.UnexpectedTensorShape;
        }
        if (mm_info.data.len < mm_rows * cfg.hidden_size * @sizeOf(u16)) {
            return error.TruncatedTensorData;
        }
        const multimodal_embed_bf16: [*]align(1) const u16 = @ptrCast(mm_info.data.ptr);

        const pool = try allocator.create(kernels.ThreadPool);
        errdefer allocator.destroy(pool);
        try pool.init(io, threads);

        return .{
            .allocator = allocator,
            .config = cfg,
            .sf = sf,
            .tokenizer = tokenizer,
            .dac = dac,
            .pool = pool,
            .embed_tokens = embed_tokens,
            .layers = layers,
            .final_norm = final_norm,
            .multimodal_embed_bf16 = multimodal_embed_bf16,
        };
    }

    pub fn deinit(self: *HiggsTtsV3) void {
        self.pool.deinit();
        self.allocator.destroy(self.pool);
        self.allocator.free(self.final_norm);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.dac.deinit();
        self.tokenizer.deinit();
        self.sf.deinit();
        self.* = undefined;
    }

    fn forwardStep(
        self: *HiggsTtsV3,
        pos: usize,
        rope: *const conformer.RopeTable,
        kv: *KvCache,
        s: *ScratchBuffers,
    ) void {
        const cfg = self.config;
        const head_dim = cfg.head_dim;
        const n_heads = cfg.n_heads;
        const n_kv_heads = cfg.n_kv_heads;
        const gqa_ratio = n_heads / n_kv_heads;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const cos_row = rope.cosRow(pos);
        const sin_row = rope.sinRow(pos);
        const seq_len = pos + 1;

        for (self.layers, 0..) |*layer, layer_idx| {
            // 1. Input RMSNorm
            kernels.rmsNorm(s.hidden, s.norm_buf, layer.input_layernorm.ptr, cfg.rms_norm_eps);

            // 2. Q, K, V projections
            layer.q_proj.matVecParallel(self.pool, s.norm_buf, s.q_buf);
            layer.k_proj.matVecParallel(self.pool, s.norm_buf, s.k_buf);
            layer.v_proj.matVecParallel(self.pool, s.norm_buf, s.v_buf);

            // 3. Per-head Q/K RMSNorm + NEOX RoPE
            for (0..n_heads) |h| {
                const q_head = s.q_buf[h * head_dim ..][0..head_dim];
                kernels.rmsNorm(q_head, q_head, layer.q_norm.ptr, cfg.rms_norm_eps);
                kernels.ropeNeoxInPlace(q_head, cos_row, sin_row);
            }
            for (0..n_kv_heads) |kvh| {
                const k_head = s.k_buf[kvh * head_dim ..][0..head_dim];
                kernels.rmsNorm(k_head, k_head, layer.k_norm.ptr, cfg.rms_norm_eps);
                kernels.ropeNeoxInPlace(k_head, cos_row, sin_row);

                // Write K, V to KV cache
                @memcpy(kv.kAt(layer_idx, kvh, pos), k_head);
                @memcpy(kv.vAt(layer_idx, kvh, pos), s.v_buf[kvh * head_dim ..][0..head_dim]);
            }

            // 4. Grouped-Query Attention (4 Q heads per KV head)
            for (0..n_heads) |h| {
                const kvh = h / gqa_ratio;
                const q_head = s.q_buf[h * head_dim ..][0..head_dim];
                const out_head = s.attn_out[h * head_dim ..][0..head_dim];

                var max_score: f32 = -std.math.inf(f32);
                for (0..seq_len) |t| {
                    const k_t = kv.kAt(layer_idx, kvh, t);
                    const sc = kernels.dotF32(q_head, k_t) * attn_scale;
                    s.scores[t] = sc;
                    if (sc > max_score) max_score = sc;
                }

                var sum_exp: f32 = 0.0;
                for (0..seq_len) |t| {
                    const e = @exp(s.scores[t] - max_score);
                    s.scores[t] = e;
                    sum_exp += e;
                }
                const inv_sum = 1.0 / sum_exp;

                @memset(out_head, 0.0);
                const V8 = @Vector(8, f32);
                for (0..seq_len) |t| {
                    const prob = s.scores[t] * inv_sum;
                    const pv: V8 = @splat(prob);
                    const v_t = kv.vAt(layer_idx, kvh, t);
                    var d: usize = 0;
                    while (d + 8 <= head_dim) : (d += 8) {
                        const acc: V8 = out_head[d..][0..8].*;
                        const vv: V8 = v_t[d..][0..8].*;
                        out_head[d..][0..8].* = @mulAdd(V8, pv, vv, acc);
                    }
                }
            }

            // 5. Output projection + residual
            layer.o_proj.matVecParallel(self.pool, s.attn_out, s.proj_out);
            addInPlace(s.hidden, s.proj_out);

            // 6. Post-attention RMSNorm + SwiGLU MLP + residual
            kernels.rmsNorm(s.hidden, s.norm_buf, layer.post_attention_layernorm.ptr, cfg.rms_norm_eps);
            layer.gate_proj.matVecParallel(self.pool, s.norm_buf, s.gate_buf);
            layer.up_proj.matVecParallel(self.pool, s.norm_buf, s.up_buf);

            kernels.siluInPlace(s.gate_buf);
            mulInPlace(s.gate_buf, s.up_buf);

            layer.down_proj.matVecParallel(self.pool, s.gate_buf, s.proj_out);
            addInPlace(s.hidden, s.proj_out);
        }
    }

    const AudioHeadCtx = struct {
        embed_bf16: [*]align(1) const u16,
        hidden: []const f32,
        logits: []f32,
        rows: usize,
        cols: usize,
        next_row: std.atomic.Value(usize),
    };

    fn audioHeadWorker(ctx_ptr: *const anyopaque, _: usize, _: usize) void {
        const ctx: *AudioHeadCtx = @constCast(@ptrCast(@alignCast(ctx_ptr)));
        const V8 = @Vector(8, f32);
        const TILE: usize = 32;

        while (true) {
            const start = ctx.next_row.fetchAdd(TILE, .monotonic);
            if (start >= ctx.rows) break;
            const end = @min(start + TILE, ctx.rows);
            for (start..end) |r| {
                const row_ptr = ctx.embed_bf16 + r * ctx.cols;
                var acc0: V8 = @splat(0.0);
                var acc1: V8 = @splat(0.0);
                var i: usize = 0;
                while (i + 16 <= ctx.cols) : (i += 16) {
                    const w0: V8 = .{
                        safetensors.bf16ToF32(row_ptr[i]),
                        safetensors.bf16ToF32(row_ptr[i + 1]),
                        safetensors.bf16ToF32(row_ptr[i + 2]),
                        safetensors.bf16ToF32(row_ptr[i + 3]),
                        safetensors.bf16ToF32(row_ptr[i + 4]),
                        safetensors.bf16ToF32(row_ptr[i + 5]),
                        safetensors.bf16ToF32(row_ptr[i + 6]),
                        safetensors.bf16ToF32(row_ptr[i + 7]),
                    };
                    const x0: V8 = ctx.hidden[i..][0..8].*;
                    acc0 = @mulAdd(V8, w0, x0, acc0);

                    const w1: V8 = .{
                        safetensors.bf16ToF32(row_ptr[i + 8]),
                        safetensors.bf16ToF32(row_ptr[i + 9]),
                        safetensors.bf16ToF32(row_ptr[i + 10]),
                        safetensors.bf16ToF32(row_ptr[i + 11]),
                        safetensors.bf16ToF32(row_ptr[i + 12]),
                        safetensors.bf16ToF32(row_ptr[i + 13]),
                        safetensors.bf16ToF32(row_ptr[i + 14]),
                        safetensors.bf16ToF32(row_ptr[i + 15]),
                    };
                    const x1: V8 = ctx.hidden[i + 8 ..][0..8].*;
                    acc1 = @mulAdd(V8, w1, x1, acc1);
                }
                ctx.logits[r] = @reduce(.Add, acc0 + acc1);
            }
        }
    }

    fn computeAudioLogits(self: *HiggsTtsV3, hidden: []const f32, logits: []f32) void {
        const rows = self.config.num_codebooks * self.config.audio_vocab_size;
        var ctx = AudioHeadCtx{
            .embed_bf16 = self.multimodal_embed_bf16,
            .hidden = hidden,
            .logits = logits,
            .rows = rows,
            .cols = self.config.hidden_size,
            .next_row = .init(0),
        };
        self.pool.dispatch(audioHeadWorker, &ctx);
    }

    fn accumulateAudioFeedback(self: *const HiggsTtsV3, codes: [NUM_CODEBOOKS]u32, out_hidden: []f32) void {
        const cols = self.config.hidden_size;
        @memset(out_hidden[0..cols], 0.0);
        const V8 = @Vector(8, f32);

        for (0..NUM_CODEBOOKS) |cb| {
            const row_idx = cb * AUDIO_VOCAB_SIZE + @as(usize, codes[cb]);
            const row_ptr = self.multimodal_embed_bf16 + row_idx * cols;
            var i: usize = 0;
            while (i + 8 <= cols) : (i += 8) {
                const w: V8 = .{
                    safetensors.bf16ToF32(row_ptr[i]),
                    safetensors.bf16ToF32(row_ptr[i + 1]),
                    safetensors.bf16ToF32(row_ptr[i + 2]),
                    safetensors.bf16ToF32(row_ptr[i + 3]),
                    safetensors.bf16ToF32(row_ptr[i + 4]),
                    safetensors.bf16ToF32(row_ptr[i + 5]),
                    safetensors.bf16ToF32(row_ptr[i + 6]),
                    safetensors.bf16ToF32(row_ptr[i + 7]),
                };
                const cur: V8 = out_hidden[i..][0..8].*;
                out_hidden[i..][0..8].* = cur + w;
            }
        }
    }

    pub fn synthesize(
        self: *HiggsTtsV3,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: SynthesizeOptions,
    ) !SynthesizeResult {
        const prompt = try std.fmt.allocPrint(
            allocator,
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|tts|>{s}<|im_end|>\n<|im_start|>assistant\n<|audio|>",
            .{text},
        );
        defer allocator.free(prompt);

        const prompt_tokens = try self.tokenizer.encode(allocator, prompt);
        defer allocator.free(prompt_tokens);

        if (prompt_tokens.len == 0) return error.EmptyPrompt;

        const max_decode_steps = opts.max_frames + NUM_CODEBOOKS;
        const max_seq = prompt_tokens.len + max_decode_steps + 1;

        var rope = try conformer.RopeTable.init(allocator, max_seq, self.config.head_dim, self.config.rope_theta);
        defer rope.deinit(allocator);

        var kv = try KvCache.init(allocator, self.config, max_seq);
        defer kv.deinit(allocator);

        var scratch = try ScratchBuffers.init(allocator, self.config, max_seq);
        defer scratch.deinit(allocator);

        self.pool.beginBurst();
        defer self.pool.endBurst();

        // 1. Prefill prompt tokens
        for (prompt_tokens, 0..) |tok_id, pos| {
            self.embed_tokens.lookupRow(@as(usize, tok_id), scratch.hidden);
            self.forwardStep(pos, &rope, &kv, &scratch);
        }

        // 2. Autoregressive audio decode with MusicGen delay pattern [0, 1, ..., 7]
        var prng = std.Random.DefaultPrng.init(opts.seed);
        const rng = prng.random();

        var raw_codes: std.ArrayList([NUM_CODEBOOKS]u32) = .empty;
        defer raw_codes.deinit(allocator);
        try raw_codes.ensureTotalCapacity(allocator, max_decode_steps);

        var eos_seen = false;
        var tail_steps_left: usize = 0;

        for (0..max_decode_steps) |step| {
            kernels.rmsNorm(scratch.hidden, scratch.norm_buf, self.final_norm.ptr, self.config.rms_norm_eps);
            self.computeAudioLogits(scratch.norm_buf, scratch.logits);

            var c: [NUM_CODEBOOKS]u32 = undefined;
            for (0..NUM_CODEBOOKS) |cb| {
                if (step < cb) {
                    c[cb] = BOC_ID;
                } else {
                    const cb_logits = scratch.logits[cb * AUDIO_VOCAB_SIZE ..][0..AUDIO_VOCAB_SIZE];
                    c[cb] = sampleCodebook(cb_logits, opts.temperature, opts.top_k, rng);
                }
            }

            try raw_codes.append(allocator, c);

            if (!eos_seen) {
                if (c[0] == EOC_ID or step + 1 >= opts.max_frames) {
                    eos_seen = true;
                    tail_steps_left = NUM_CODEBOOKS - 1;
                }
            } else {
                if (tail_steps_left == 0) break;
                tail_steps_left -= 1;
            }

            if (step + 1 < max_decode_steps) {
                self.accumulateAudioFeedback(c, scratch.hidden);
                self.forwardStep(prompt_tokens.len + step, &rope, &kv, &scratch);
            }
        }

        // 3. Remove delay pattern shift: aligned_codes[f][cb] = clamp(raw_codes[f + cb][cb], 0..1023)
        const n_frames: usize = if (raw_codes.items.len >= NUM_CODEBOOKS)
            raw_codes.items.len - (NUM_CODEBOOKS - 1)
        else
            0;

        const aligned_codes = try allocator.alloc([NUM_CODEBOOKS]u32, n_frames);
        defer allocator.free(aligned_codes);

        for (0..n_frames) |f| {
            for (0..NUM_CODEBOOKS) |cb| {
                const raw = raw_codes.items[f + cb][cb];
                aligned_codes[f][cb] = if (raw <= MAX_ACOUSTIC_CODE) raw else 0;
            }
        }

        // 4. Decode audio tokens to 24kHz PCM via BosonDacDecoder
        const pcm = try self.dac.decode(allocator, aligned_codes);
        return .{
            .pcm = pcm,
            .sample_rate = dac_decoder.SAMPLE_RATE,
            .n_frames = n_frames,
        };
    }
};

fn addInPlace(dst: []f32, src: []const f32) void {
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const a: V8 = dst[i..][0..8].*;
        const b: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = a + b;
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i];
}

fn mulInPlace(dst: []f32, src: []const f32) void {
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const a: V8 = dst[i..][0..8].*;
        const b: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = a * b;
    }
    while (i < dst.len) : (i += 1) dst[i] *= src[i];
}

const ScoredToken = struct {
    id: u32,
    val: f32,
};

fn sampleCodebook(logits: []const f32, temperature: f32, top_k: usize, rng: std.Random) u32 {
    if (temperature <= 0.0) {
        var best_id: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, idx| {
            if (v > best_val) {
                best_val = v;
                best_id = @intCast(idx);
            }
        }
        return best_id;
    }

    var items: [AUDIO_VOCAB_SIZE]ScoredToken = undefined;
    const inv_temp: f32 = 1.0 / temperature;
    for (logits, 0..) |v, idx| {
        items[idx] = .{ .id = @intCast(idx), .val = v * inv_temp };
    }

    const k: usize = if (top_k > 0 and top_k < logits.len) top_k else logits.len;
    if (k < logits.len) {
        std.mem.sort(ScoredToken, items[0..logits.len], {}, struct {
            fn greaterThan(_: void, a: ScoredToken, b: ScoredToken) bool {
                return a.val > b.val;
            }
        }.greaterThan);
    }

    const candidates = items[0..k];
    var max_v: f32 = -std.math.inf(f32);
    for (candidates) |it| {
        if (it.val > max_v) max_v = it.val;
    }

    var sum_exp: f32 = 0.0;
    for (candidates) |*it| {
        const p = @exp(it.val - max_v);
        it.val = p;
        sum_exp += p;
    }

    const r = rng.float(f32) * sum_exp;
    var cdf: f32 = 0.0;
    for (candidates) |it| {
        cdf += it.val;
        if (r <= cdf) return it.id;
    }
    return candidates[k - 1].id;
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    return @truncate(bits >> 16);
}

test "higgs_tts_v3: MlxAffine8Linear SIMD matVecParallel vs scalar dequantMlxAffine8BitRow" {
    const alloc = std.testing.allocator;
    const rows: usize = 64;
    const cols: usize = 128;
    const group_size: usize = 64;
    const n_groups = cols / group_size;
    const packed_cols = cols / 4;

    const weights = try alloc.alloc(u32, rows * packed_cols);
    defer alloc.free(weights);
    const scales = try alloc.alloc(u16, rows * n_groups);
    defer alloc.free(scales);
    const biases = try alloc.alloc(u16, rows * n_groups);
    defer alloc.free(biases);
    const x = try alloc.alloc(f32, cols);
    defer alloc.free(x);
    const out_simd = try alloc.alloc(f32, rows);
    defer alloc.free(out_simd);
    const deq_row = try alloc.alloc(f32, cols);
    defer alloc.free(deq_row);

    var prng = std.Random.DefaultPrng.init(12345);
    const rng = prng.random();

    for (weights) |*w| w.* = rng.int(u32);
    for (scales) |*s| s.* = f32ToBf16((rng.float(f32) - 0.5) * 0.005);
    for (biases) |*b| b.* = f32ToBf16((rng.float(f32) - 0.5) * 0.01);
    for (x) |*xv| xv.* = (rng.float(f32) - 0.5) * 1.0;

    const linear = MlxAffine8Linear{
        .weight_u32 = weights.ptr,
        .scales_bf16 = scales.ptr,
        .biases_bf16 = biases.ptr,
        .rows = rows,
        .cols = cols,
        .group_size = group_size,
    };

    var pool: kernels.ThreadPool = undefined;
    try pool.init(std.testing.io, 2);
    defer pool.deinit();

    linear.matVecParallel(&pool, x, out_simd);

    var max_diff: f32 = 0.0;
    for (0..rows) |r| {
        linear.lookupRow(r, deq_row);
        var ref_sum: f32 = 0.0;
        for (0..cols) |c| {
            ref_sum += deq_row[c] * x[c];
        }
        const diff = @abs(out_simd[r] - ref_sum);
        if (diff > max_diff) max_diff = diff;
    }

    try std.testing.expect(max_diff < 1e-5);
}

test "higgs_tts_v3: initFromDir on real Higgs Audio v3 4B 8-bit checkpoint" {
    const model_dir = "/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-8bit";
    const model_path = model_dir ++ "/model.safetensors";

    // Skip gracefully if checkpoint is not present on disk
    const file = std.Io.Dir.cwd().openFile(std.testing.io, model_path, .{ .mode = .read_only }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    file.close(std.testing.io);

    var model = try HiggsTtsV3.initFromDir(std.testing.allocator, std.testing.io, model_dir, 4);
    defer model.deinit();

    try std.testing.expectEqual(@as(usize, 36), model.layers.len);
    try std.testing.expectEqual(@as(usize, 2560), model.final_norm.len);
}
