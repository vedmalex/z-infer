const std = @import("std");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const metal_gguf = @import("../core/metal_gguf.zig");
const gemma_tok = @import("../core/gemma_tokenizer.zig");

const Allocator = std.mem.Allocator;

pub const Gemma4Config = struct {
    hidden_size: u32,
    num_layers: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    global_head_dim: u32,
    intermediate_size: u32,
    use_double_wide_mlp: bool,
    num_kv_shared_layers: u32,
    ple_dim: u32,
    vocab_size: u32,
    sliding_window: u32,
    max_seq_len: u32,
    rms_norm_eps: f32,
    final_logit_softcapping: f32,
    rope_theta_sliding: f32,
    rope_theta_full: f32,
    partial_rotary_factor_full: f32,
    has_audio: bool,
    has_vision: bool,
    /// 0 = sliding_attention, 1 = full_attention
    layer_is_full: [64]bool,
    /// For KV-shared layers (>= first_shared), index of source KV cache layer.
    kv_source_layer: [64]u32,

    pub fn fromGguf(g: *const gguf.GenericGguf, max_seq_override: ?u32) !Gemma4Config {
        const hidden_size = g.getU32Opt("gemma4.embedding_length") orelse return error.MissingConfig;
        const num_layers = g.getU32Opt("gemma4.block_count") orelse return error.MissingConfig;
        if (num_layers == 0 or num_layers > 64) return error.UnsupportedLayerCount;

        const num_heads = g.getU32Opt("gemma4.attention.head_count") orelse return error.MissingConfig;
        const num_kv_heads = g.getU32Opt("gemma4.attention.head_count_kv") orelse 1;
        const head_dim = g.getU32Opt("gemma4.attention.key_length") orelse 256;
        const global_head_dim = g.getU32Opt("gemma4.attention.key_length_global") orelse head_dim;
        const intermediate_size = g.getU32Opt("gemma4.feed_forward_length") orelse return error.MissingConfig;
        const use_double_wide_mlp = (g.getU32Opt("gemma4.use_double_wide_mlp") orelse 0) != 0;
        const num_kv_shared_layers = g.getU32Opt("gemma4.num_kv_shared_layers") orelse 0;
        const ple_dim = g.getU32Opt("gemma4.embedding_length_per_layer_input") orelse 0;
        const vocab_size = g.getU32Opt("gemma4.vocab_size") orelse return error.MissingConfig;
        const sliding_window = g.getU32Opt("gemma4.attention.sliding_window") orelse 512;
        const ctx_len = g.getU32Opt("gemma4.context_length") orelse 8192;
        const max_seq_len = max_seq_override orelse @min(ctx_len, 4096);

        var layer_is_full: [64]bool = @splat(false);
        if (g.getU32Array("gemma4.layer_types")) |lt| {
            for (0..@min(lt.len, num_layers)) |i| {
                layer_is_full[i] = (lt[i] != 0);
            }
        }

        const first_shared = num_layers -| num_kv_shared_layers;
        var last_sliding: u32 = 0;
        var last_full: u32 = 0;
        var kv_source_layer: [64]u32 = @splat(0);
        for (0..num_layers) |l| {
            const lu: u32 = @intCast(l);
            if (lu < first_shared) {
                kv_source_layer[l] = lu;
                if (layer_is_full[l]) last_full = lu else last_sliding = lu;
            } else {
                kv_source_layer[l] = if (layer_is_full[l]) last_full else last_sliding;
            }
        }

        return .{
            .hidden_size = hidden_size,
            .num_layers = num_layers,
            .num_heads = num_heads,
            .num_kv_heads = num_kv_heads,
            .head_dim = head_dim,
            .global_head_dim = global_head_dim,
            .intermediate_size = intermediate_size,
            .use_double_wide_mlp = use_double_wide_mlp,
            .num_kv_shared_layers = num_kv_shared_layers,
            .ple_dim = ple_dim,
            .vocab_size = vocab_size,
            .sliding_window = sliding_window,
            .max_seq_len = max_seq_len,
            .rms_norm_eps = g.getF32Opt("gemma4.attention.layer_norm_rms_epsilon") orelse 1e-6,
            .final_logit_softcapping = g.getF32Opt("gemma4.final_logit_softcapping") orelse 30.0,
            .rope_theta_sliding = g.getF32Opt("gemma4.rope.freq_base_sliding") orelse 10000.0,
            .rope_theta_full = g.getF32Opt("gemma4.rope.freq_base_full") orelse 1000000.0,
            .partial_rotary_factor_full = g.getF32Opt("gemma4.rope.partial_rotary_factor_full") orelse 0.25,
            .has_audio = (g.getU32Opt("gemma4.has_audio") orelse 0) != 0,
            .has_vision = (g.getU32Opt("gemma4.has_vision") orelse 0) != 0,
            .layer_is_full = layer_is_full,
            .kv_source_layer = kv_source_layer,
        };
    }

    pub fn layerHeadDim(self: *const Gemma4Config, layer: usize) usize {
        return if (self.layer_is_full[layer]) self.global_head_dim else self.head_dim;
    }

    pub fn layerMlpDim(self: *const Gemma4Config, layer: usize) usize {
        const first_shared = self.num_layers -| self.num_kv_shared_layers;
        if (self.use_double_wide_mlp and layer >= first_shared) {
            return @as(usize, self.intermediate_size) * 2;
        }
        return self.intermediate_size;
    }
};

pub const SampleParams = struct {
    temperature: f32 = 0.7,
    top_k: u32 = 40,
    top_p: f32 = 0.95,
    repeat_penalty: f32 = 1.05,
    seed: u64 = 42,
};

const LayerWeights = struct {
    input_ln: []const f32,
    post_attn_ln: []const f32,
    pre_ffn_ln: []const f32,
    post_ffn_ln: []const f32,
    post_ple_ln: ?[]const f32,
    layer_scalar: f32,

    q_proj: gguf.TensorView,
    k_proj: gguf.TensorView,
    v_proj: gguf.TensorView,
    o_proj: gguf.TensorView,
    q_norm: ?[]const f32,
    k_norm: ?[]const f32,

    gate_proj: gguf.TensorView,
    up_proj: gguf.TensorView,
    down_proj: gguf.TensorView,

    ple_gate: ?gguf.TensorView,
    ple_proj: ?gguf.TensorView,
};

const LayerKvCache = struct {
    k: []f32, // [num_kv_heads * max_seq_len * head_dim]
    v: []f32, // [num_kv_heads * max_seq_len * head_dim]
    head_dim: usize,
};

pub const Gemma4Model = struct {
    allocator: Allocator,
    file: gguf.GenericGguf,
    cfg: Gemma4Config,
    tokenizer: gemma_tok.GemmaTokenizer,

    embed_tokens: gguf.TensorView,
    embed_ple: ?gguf.TensorView,
    ple_model_proj: ?gguf.TensorView,
    ple_proj_norm: ?[]const f32,
    final_norm: []const f32,
    layers: []LayerWeights,
    has_ple: bool,

    kv_caches: []LayerKvCache,
    cur_pos: usize,

    // Scratch buffers (allocated once, 0 allocs per token)
    h_buf: []f32,
    norm_buf: []f32,
    q_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    attn_out_buf: []f32,
    o_buf: []f32,
    mlp_gate_buf: []f32,
    mlp_up_buf: []f32,
    mlp_down_buf: []f32,
    ple_tok_buf: []f32,
    ple_model_buf: []f32,
    ple_gate_buf: []f32,
    ple_out_buf: []f32,
    logits_buf: []f32,
    q8_act_buf: []gguf.BlockQ8_0,
    scores_buf: []f32,
    rope_inv_sliding: [256]f32,
    rope_inv_full: [256]f32,
    rope_cos_sliding: [256]f32,
    rope_sin_sliding: [256]f32,
    rope_cos_full: [256]f32,
    rope_sin_full: [256]f32,

    pool: ?*kernels.ThreadPool,
    gpu_dec: ?metal_gguf.Gemma4DecodeCtx,
    use_metal: bool,

    pub fn load(allocator: Allocator, io: std.Io, path: []const u8, max_seq_override: ?u32, use_metal: bool) !Gemma4Model {
        var file = try gguf.GenericGguf.open(allocator, io, path);
        errdefer file.deinit();

        const cfg = try Gemma4Config.fromGguf(&file, max_seq_override);
        var tokenizer = try gemma_tok.GemmaTokenizer.initFromGguf(allocator, &file);
        errdefer tokenizer.deinit();

        const prefix: []const u8 = if (file.getTensor("model.language_model.embed_tokens.weight") != null)
            "model.language_model."
        else
            "model.";

        var name_buf: [128]u8 = undefined;
        const embed_tokens = try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{prefix}));
        const embed_ple = file.getTensor(try std.fmt.bufPrint(&name_buf, "{s}embed_tokens_per_layer.weight", .{prefix}));
        const ple_model_proj = file.getTensor(try std.fmt.bufPrint(&name_buf, "{s}per_layer_model_projection.weight", .{prefix}));
        const ple_proj_norm: ?[]const f32 = if (file.getTensor(try std.fmt.bufPrint(&name_buf, "{s}per_layer_projection_norm.weight", .{prefix}))) |tv|
            try tvAsF32(tv)
        else
            null;
        const has_ple = (embed_ple != null and ple_model_proj != null and ple_proj_norm != null and cfg.ple_dim > 0);
        const final_norm = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{prefix})));

        const layers = try allocator.alloc(LayerWeights, cfg.num_layers);
        errdefer allocator.free(layers);

        for (0..cfg.num_layers) |l| {
            const input_ln = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.input_layernorm.weight", .{ prefix, l })));
            const post_attn_ln = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, l })));
            const pre_ffn_ln = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ prefix, l })));
            const post_ffn_ln = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ prefix, l })));
            const post_ple_ln: ?[]const f32 = if (file.getTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_per_layer_input_norm.weight", .{ prefix, l }))) |tv|
                try tvAsF32(tv)
            else
                null;
            const layer_scalar: f32 = if (file.getTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.layer_scalar", .{ prefix, l }))) |stv| blk: {
                const sl = try tvAsF32(stv);
                break :blk if (sl.len > 0) sl[0] else 1.0;
            } else 1.0;

            const q_norm: ?[]const f32 = if (file.getTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, l }))) |tv|
                try tvAsF32(tv)
            else
                null;
            const k_norm: ?[]const f32 = if (file.getTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, l }))) |tv|
                try tvAsF32(tv)
            else
                null;

            layers[l] = .{
                .input_ln = input_ln,
                .post_attn_ln = post_attn_ln,
                .pre_ffn_ln = pre_ffn_ln,
                .post_ffn_ln = post_ffn_ln,
                .post_ple_ln = post_ple_ln,
                .layer_scalar = layer_scalar,
                .q_proj = try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, l })),
                .k_proj = try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, l })),
                .v_proj = try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, l })),
                .o_proj = try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, l })),
                .q_norm = q_norm,
                .k_norm = k_norm,
                .gate_proj = try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, l })),
                .up_proj = try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, l })),
                .down_proj = try file.requireTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, l })),
                .ple_gate = file.getTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.per_layer_input_gate.weight", .{ prefix, l })),
                .ple_proj = file.getTensor(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.per_layer_projection.weight", .{ prefix, l })),
            };
        }

        // Allocate KV caches only for non-shared layers
        const first_shared = cfg.num_layers -| cfg.num_kv_shared_layers;
        const kv_caches = try allocator.alloc(LayerKvCache, first_shared);
        errdefer allocator.free(kv_caches);
        var kv_init: usize = 0;
        errdefer {
            for (0..kv_init) |i| {
                allocator.free(kv_caches[i].k);
                allocator.free(kv_caches[i].v);
            }
        }
        for (0..first_shared) |l| {
            const hd = cfg.layerHeadDim(l);
            const sz = @as(usize, cfg.num_kv_heads) * @as(usize, cfg.max_seq_len) * hd;
            const k = try allocator.alloc(f32, sz);
            errdefer allocator.free(k);
            const v = try allocator.alloc(f32, sz);
            @memset(k, 0);
            @memset(v, 0);
            kv_caches[l] = .{ .k = k, .v = v, .head_dim = hd };
            kv_init += 1;
        }

        const H: usize = cfg.hidden_size;
        const max_hd: usize = @max(cfg.head_dim, cfg.global_head_dim);
        const max_mlp: usize = if (cfg.use_double_wide_mlp) @as(usize, cfg.intermediate_size) * 2 else cfg.intermediate_size;
        const ple_total: usize = if (has_ple) @as(usize, cfg.num_layers) * @as(usize, cfg.ple_dim) else 1;
        const max_in_dim: usize = @max(@max(H, max_mlp), @as(usize, cfg.num_heads) * max_hd);

        const h_buf = try allocator.alloc(f32, H);
        errdefer allocator.free(h_buf);
        const norm_buf = try allocator.alloc(f32, H);
        errdefer allocator.free(norm_buf);
        const q_buf = try allocator.alloc(f32, @as(usize, cfg.num_heads) * max_hd);
        errdefer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, @as(usize, cfg.num_kv_heads) * max_hd);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, @as(usize, cfg.num_kv_heads) * max_hd);
        errdefer allocator.free(v_buf);
        const attn_out_buf = try allocator.alloc(f32, @as(usize, cfg.num_heads) * max_hd);
        errdefer allocator.free(attn_out_buf);
        const o_buf = try allocator.alloc(f32, H);
        errdefer allocator.free(o_buf);
        const mlp_gate_buf = try allocator.alloc(f32, max_mlp);
        errdefer allocator.free(mlp_gate_buf);
        const mlp_up_buf = try allocator.alloc(f32, max_mlp);
        errdefer allocator.free(mlp_up_buf);
        const mlp_down_buf = try allocator.alloc(f32, H);
        errdefer allocator.free(mlp_down_buf);
        const ple_tok_buf = try allocator.alloc(f32, ple_total);
        errdefer allocator.free(ple_tok_buf);
        const ple_model_buf = try allocator.alloc(f32, ple_total);
        errdefer allocator.free(ple_model_buf);
        const ple_gate_buf = try allocator.alloc(f32, @max(cfg.ple_dim, 1));
        errdefer allocator.free(ple_gate_buf);
        const ple_out_buf = try allocator.alloc(f32, H);
        errdefer allocator.free(ple_out_buf);
        const logits_buf = try allocator.alloc(f32, cfg.vocab_size);
        errdefer allocator.free(logits_buf);
        const q8_act_buf = try allocator.alloc(gguf.BlockQ8_0, (max_in_dim + 31) / 32);
        errdefer allocator.free(q8_act_buf);
        const scores_buf = try allocator.alloc(f32, cfg.max_seq_len);
        errdefer allocator.free(scores_buf);

        var rope_inv_sliding: [256]f32 = @splat(0.0);
        const half_s = @min(cfg.head_dim / 2, 256);
        for (0..half_s) |i| {
            rope_inv_sliding[i] = 1.0 / std.math.pow(f32, cfg.rope_theta_sliding, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(cfg.head_dim)));
        }
        var rope_inv_full: [256]f32 = @splat(0.0);
        const rotary_full: usize = @intFromFloat(@round(@as(f32, @floatFromInt(cfg.global_head_dim)) * cfg.partial_rotary_factor_full));
        const half_f = @min(rotary_full / 2, 256);
        for (0..half_f) |i| {
            rope_inv_full[i] = 1.0 / std.math.pow(f32, cfg.rope_theta_full, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rotary_full)));
        }

        const pool: ?*kernels.ThreadPool = blk: {
            const n_cpu = std.Thread.getCpuCount() catch 4;
            const n_threads = @min(@max(n_cpu, 1), 4);
            if (n_threads <= 1) break :blk null;
            const p = allocator.create(kernels.ThreadPool) catch break :blk null;
            p.init(io, n_threads) catch {
                allocator.destroy(p);
                break :blk null;
            };
            break :blk p;
        };

        const gpu_dec: ?metal_gguf.Gemma4DecodeCtx = blk: {
            if (!use_metal) break :blk null;
            const gpu = metal_gguf.global() orelse break :blk null;
            const lm_w = toWeightDesc(&embed_tokens) orelse break :blk null;
            const pmp_w: ?metal_gguf.WeightDesc = if (ple_model_proj) |*pmp| toWeightDesc(pmp) else null;
            var descs: [64]metal_gguf.Gemma4LayerDesc = undefined;
            for (0..cfg.num_layers) |l| {
                const lw = layers[l];
                descs[l] = .{
                    .input_ln = lw.input_ln,
                    .post_attn_ln = lw.post_attn_ln,
                    .pre_ffn_ln = lw.pre_ffn_ln,
                    .post_ffn_ln = lw.post_ffn_ln,
                    .post_ple_ln = lw.post_ple_ln,
                    .q_norm = lw.q_norm,
                    .k_norm = lw.k_norm,
                    .layer_scalar = lw.layer_scalar,
                    .q_proj = toWeightDesc(&lw.q_proj) orelse break :blk null,
                    .k_proj = toWeightDesc(&lw.k_proj) orelse break :blk null,
                    .v_proj = toWeightDesc(&lw.v_proj) orelse break :blk null,
                    .o_proj = toWeightDesc(&lw.o_proj) orelse break :blk null,
                    .gate_proj = toWeightDesc(&lw.gate_proj) orelse break :blk null,
                    .up_proj = toWeightDesc(&lw.up_proj) orelse break :blk null,
                    .down_proj = toWeightDesc(&lw.down_proj) orelse break :blk null,
                    .ple_gate = if (lw.ple_gate) |*pg| toWeightDesc(pg) else null,
                    .ple_proj = if (lw.ple_proj) |*pp| toWeightDesc(pp) else null,
                };
            }
            const gcfg = metal_gguf.Gemma4GpuConfig{
                .hidden_size = cfg.hidden_size,
                .num_layers = cfg.num_layers,
                .num_heads = cfg.num_heads,
                .num_kv_heads = cfg.num_kv_heads,
                .head_dim = cfg.head_dim,
                .global_head_dim = cfg.global_head_dim,
                .intermediate_size = cfg.intermediate_size,
                .use_double_wide_mlp = cfg.use_double_wide_mlp,
                .num_kv_shared_layers = cfg.num_kv_shared_layers,
                .ple_dim = cfg.ple_dim,
                .vocab_size = cfg.vocab_size,
                .sliding_window = cfg.sliding_window,
                .max_seq_len = cfg.max_seq_len,
                .rms_norm_eps = cfg.rms_norm_eps,
                .rope_theta_sliding = cfg.rope_theta_sliding,
                .rope_theta_full = cfg.rope_theta_full,
                .partial_rotary_factor_full = cfg.partial_rotary_factor_full,
                .has_ple = has_ple,
                .layer_is_full = cfg.layer_is_full,
                .kv_source_layer = cfg.kv_source_layer,
            };
            break :blk gpu.initGemma4DecodeCtx(gcfg, descs[0..cfg.num_layers], final_norm, ple_proj_norm, pmp_w, lm_w);
        };

        return .{
            .allocator = allocator,
            .file = file,
            .cfg = cfg,
            .tokenizer = tokenizer,
            .embed_tokens = embed_tokens,
            .embed_ple = embed_ple,
            .ple_model_proj = ple_model_proj,
            .ple_proj_norm = ple_proj_norm,
            .final_norm = final_norm,
            .layers = layers,
            .has_ple = has_ple,
            .kv_caches = kv_caches,
            .cur_pos = 0,
            .h_buf = h_buf,
            .norm_buf = norm_buf,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out_buf = attn_out_buf,
            .o_buf = o_buf,
            .mlp_gate_buf = mlp_gate_buf,
            .mlp_up_buf = mlp_up_buf,
            .mlp_down_buf = mlp_down_buf,
            .ple_tok_buf = ple_tok_buf,
            .ple_model_buf = ple_model_buf,
            .ple_gate_buf = ple_gate_buf,
            .ple_out_buf = ple_out_buf,
            .logits_buf = logits_buf,
            .q8_act_buf = q8_act_buf,
            .scores_buf = scores_buf,
            .rope_inv_sliding = rope_inv_sliding,
            .rope_inv_full = rope_inv_full,
            .rope_cos_sliding = @splat(1.0),
            .rope_sin_sliding = @splat(0.0),
            .rope_cos_full = @splat(1.0),
            .rope_sin_full = @splat(0.0),
            .pool = pool,
            .gpu_dec = gpu_dec,
            .use_metal = use_metal,
        };
    }

    pub fn deinit(self: *Gemma4Model) void {
        if (self.gpu_dec) |*gd| {
            if (metal_gguf.global()) |gpu| gpu.deinitGemma4DecodeCtx(gd);
        }
        if (self.pool) |p| {
            p.deinit();
            self.allocator.destroy(p);
        }
        self.allocator.free(self.scores_buf);
        self.allocator.free(self.q8_act_buf);
        self.allocator.free(self.logits_buf);
        self.allocator.free(self.ple_out_buf);
        self.allocator.free(self.ple_gate_buf);
        self.allocator.free(self.ple_model_buf);
        self.allocator.free(self.ple_tok_buf);
        self.allocator.free(self.mlp_down_buf);
        self.allocator.free(self.mlp_up_buf);
        self.allocator.free(self.mlp_gate_buf);
        self.allocator.free(self.o_buf);
        self.allocator.free(self.attn_out_buf);
        self.allocator.free(self.v_buf);
        self.allocator.free(self.k_buf);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.norm_buf);
        self.allocator.free(self.h_buf);
        for (self.kv_caches) |kv| {
            self.allocator.free(kv.k);
            self.allocator.free(kv.v);
        }
        self.allocator.free(self.kv_caches);
        self.allocator.free(self.layers);
        self.tokenizer.deinit();
        self.file.deinit();
    }

    pub fn resetKvCache(self: *Gemma4Model) void {
        self.cur_pos = 0;
    }

    /// Forward a single token at `pos`, returning slice to `logits_buf[0..vocab_size]`.
    pub fn forwardToken(self: *Gemma4Model, token_id: u32, pos: usize) ![]const f32 {
        if (pos >= self.cfg.max_seq_len) return error.ContextLengthExceeded;
        if (self.pool) |p| p.beginBurst();
        defer if (self.pool) |p| p.endBurst();
        const H: usize = self.cfg.hidden_size;
        const ple_d: usize = self.cfg.ple_dim;
        const n_layers: usize = self.cfg.num_layers;
        const first_shared: usize = self.cfg.num_layers -| self.cfg.num_kv_shared_layers;

        // 1. Token embedding lookup + sqrt(H) scaling
        dequantRow(&self.embed_tokens, token_id, self.h_buf[0..H]);
        const emb_scale: f32 = @sqrt(@as(f32, @floatFromInt(H)));
        for (self.h_buf[0..H]) |*v| v.* *= emb_scale;

        // Fast 1-pass Metal GPU decode path (entire model in 1 CommandBuffer!)
        if (self.gpu_dec) |*gd| {
            if (metal_gguf.global()) |gpu| {
                const ple_opt: ?[]const f32 = if (self.has_ple) blk: {
                    const ple_total = n_layers * ple_d;
                    dequantRow(&self.embed_ple.?, token_id, self.ple_tok_buf[0..ple_total]);
                    const ple_tok_scale: f32 = @sqrt(@as(f32, @floatFromInt(ple_d)));
                    for (self.ple_tok_buf[0..ple_total]) |*v| v.* *= ple_tok_scale;
                    break :blk self.ple_tok_buf[0..ple_total];
                } else null;
                if (gpu.runGemma4DecodeStep(gd, pos, self.h_buf[0..H], ple_opt, self.logits_buf[0..self.cfg.vocab_size])) {
                    self.cur_pos = pos + 1;
                    return self.logits_buf[0..self.cfg.vocab_size];
                }
            }
        }

        // 2. Per-Layer Embeddings (PLE) — Gemma 4 only
        const norm_offset: f32 = if (self.has_ple) 0.0 else 1.0;
        if (self.has_ple) {
            const ple_total = n_layers * ple_d;
            dequantRow(&self.embed_ple.?, token_id, self.ple_tok_buf[0..ple_total]);
            const ple_tok_scale: f32 = @sqrt(@as(f32, @floatFromInt(ple_d)));
            for (self.ple_tok_buf[0..ple_total]) |*v| v.* *= ple_tok_scale;

            self.matVec(&self.ple_model_proj.?, self.h_buf[0..H], self.ple_model_buf[0..ple_total]);
            const inv_sqrt_h: f32 = 1.0 / emb_scale;
            const inv_sqrt_2: f32 = 1.0 / @sqrt(2.0);
            for (0..n_layers) |l| {
                const off = l * ple_d;
                const pm = self.ple_model_buf[off .. off + ple_d];
                for (pm) |*v| v.* *= inv_sqrt_h;
                rmsNormInPlace(pm, self.ple_proj_norm.?, self.cfg.rms_norm_eps, norm_offset);
                const pt = self.ple_tok_buf[off .. off + ple_d];
                for (0..ple_d) |i| {
                    pt[i] = (pt[i] + pm[i]) * inv_sqrt_2;
                }
            }
        }

        // Precompute cos/sin once per token (0 pow/cos/sin inside layer/head loops)
        const pos_f: f32 = @floatFromInt(pos);
        const half_s = @min(self.cfg.head_dim / 2, 256);
        for (0..half_s) |i| {
            const ang = pos_f * self.rope_inv_sliding[i];
            self.rope_cos_sliding[i] = @cos(ang);
            self.rope_sin_sliding[i] = @sin(ang);
        }
        const rotary_full: usize = @intFromFloat(@round(@as(f32, @floatFromInt(self.cfg.global_head_dim)) * self.cfg.partial_rotary_factor_full));
        const half_f = @min(rotary_full / 2, 256);
        for (0..half_f) |i| {
            const ang = pos_f * self.rope_inv_full[i];
            self.rope_cos_full[i] = @cos(ang);
            self.rope_sin_full[i] = @sin(ang);
        }

        // 3. Transformer layers
        const n_heads: usize = self.cfg.num_heads;
        const n_kv: usize = self.cfg.num_kv_heads;
        const gqa_group: usize = n_heads / n_kv;

        for (0..n_layers) |l| {
            const lw = &self.layers[l];
            const is_full = self.cfg.layer_is_full[l];
            const hd = self.cfg.layerHeadDim(l);
            const q_dim = n_heads * hd;
            const kv_dim = n_kv * hd;
            const mlp_dim = self.cfg.layerMlpDim(l);

            // 3a. Attention
            rmsNormCopy(self.h_buf[0..H], lw.input_ln, self.norm_buf[0..H], self.cfg.rms_norm_eps, norm_offset);
            self.matVec(&lw.q_proj, self.norm_buf[0..H], self.q_buf[0..q_dim]);

            const cos_tab = if (is_full) self.rope_cos_full[0..half_f] else self.rope_cos_sliding[0..half_s];
            const sin_tab = if (is_full) self.rope_sin_full[0..half_f] else self.rope_sin_sliding[0..half_s];

            for (0..n_heads) |head| {
                const qh = self.q_buf[head * hd .. (head + 1) * hd];
                if (lw.q_norm) |qn| rmsNormInPlace(qh, qn, self.cfg.rms_norm_eps, norm_offset);
                applyRopePrecomputed(qh, cos_tab, sin_tab);
            }

            const kv_src = self.cfg.kv_source_layer[l];
            const kv_cache = &self.kv_caches[kv_src];

            if (l < first_shared) {
                self.matVec(&lw.k_proj, self.norm_buf[0..H], self.k_buf[0..kv_dim]);
                self.matVec(&lw.v_proj, self.norm_buf[0..H], self.v_buf[0..kv_dim]);
                for (0..n_kv) |kvh| {
                    const kh = self.k_buf[kvh * hd .. (kvh + 1) * hd];
                    if (lw.k_norm) |kn| rmsNormInPlace(kh, kn, self.cfg.rms_norm_eps, norm_offset);
                    applyRopePrecomputed(kh, cos_tab, sin_tab);

                    const vh = self.v_buf[kvh * hd .. (kvh + 1) * hd];
                    if (self.has_ple) rmsNormScalelessInPlace(vh, self.cfg.rms_norm_eps);

                    const dst_off = (kvh * @as(usize, self.cfg.max_seq_len) + pos) * hd;
                    @memcpy(kv_cache.k[dst_off .. dst_off + hd], kh);
                    @memcpy(kv_cache.v[dst_off .. dst_off + hd], vh);
                }
            }

            // Attention scores + weighted sum
            const start_pos: usize = if (!is_full and pos >= self.cfg.sliding_window)
                pos + 1 - self.cfg.sliding_window
            else
                0;
            const attn_len = pos + 1 - start_pos;
            const attn_scale: f32 = if (self.has_ple) 1.0 else (1.0 / @sqrt(@as(f32, @floatFromInt(hd))));

            for (0..n_heads) |head| {
                const kvh = head / gqa_group;
                const qh = self.q_buf[head * hd .. (head + 1) * hd];
                const kv_base = kvh * @as(usize, self.cfg.max_seq_len) * hd;

                var max_s: f32 = -std.math.inf(f32);
                for (0..attn_len) |t_idx| {
                    const t = start_pos + t_idx;
                    const kh = kv_cache.k[kv_base + t * hd .. kv_base + (t + 1) * hd];
                    const s = dotF32(qh, kh) * attn_scale;
                    self.scores_buf[t_idx] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_exp: f32 = 0.0;
                for (0..attn_len) |t_idx| {
                    const e = @exp(self.scores_buf[t_idx] - max_s);
                    self.scores_buf[t_idx] = e;
                    sum_exp += e;
                }
                const inv_sum = 1.0 / sum_exp;
                const out_h = self.attn_out_buf[head * hd .. (head + 1) * hd];
                @memset(out_h, 0.0);
                for (0..attn_len) |t_idx| {
                    const w = self.scores_buf[t_idx] * inv_sum;
                    const t = start_pos + t_idx;
                    const vh = kv_cache.v[kv_base + t * hd .. kv_base + (t + 1) * hd];
                    axpyF32(out_h, vh, w);
                }
            }

            self.matVec(&lw.o_proj, self.attn_out_buf[0..q_dim], self.o_buf[0..H]);
            rmsNormInPlace(self.o_buf[0..H], lw.post_attn_ln, self.cfg.rms_norm_eps, norm_offset);
            for (0..H) |i| self.h_buf[i] += self.o_buf[i];

            // 3b. MLP (GeGLU) — fused 1-pass Metal GPU when enabled & large enough
            rmsNormCopy(self.h_buf[0..H], lw.pre_ffn_ln, self.norm_buf[0..H], self.cfg.rms_norm_eps, norm_offset);
            const fused_mlp_ok = blk: {
                if (!self.use_metal or mlp_dim * H < 4_000_000) break :blk false;
                const gpu = metal_gguf.global() orelse break :blk false;
                const gw = toWeightDesc(&lw.gate_proj) orelse break :blk false;
                const uw = toWeightDesc(&lw.up_proj) orelse break :blk false;
                const dw = toWeightDesc(&lw.down_proj) orelse break :blk false;
                break :blk gpu.runGemma4Mlp(gw, uw, dw, self.norm_buf[0..H], self.mlp_down_buf[0..H]);
            };
            if (!fused_mlp_ok) {
                self.matVec(&lw.gate_proj, self.norm_buf[0..H], self.mlp_gate_buf[0..mlp_dim]);
                self.matVec(&lw.up_proj, self.norm_buf[0..H], self.mlp_up_buf[0..mlp_dim]);
                gegluInPlaceSimd(self.mlp_gate_buf[0..mlp_dim], self.mlp_up_buf[0..mlp_dim]);
                self.matVec(&lw.down_proj, self.mlp_gate_buf[0..mlp_dim], self.mlp_down_buf[0..H]);
            }
            rmsNormInPlace(self.mlp_down_buf[0..H], lw.post_ffn_ln, self.cfg.rms_norm_eps, norm_offset);
            for (0..H) |i| self.h_buf[i] += self.mlp_down_buf[i];

            // 3c. Per-Layer Embedding Injection (Gemma 4 only)
            if (self.has_ple) {
                const ple_l = self.ple_tok_buf[l * ple_d .. (l + 1) * ple_d];
                self.matVec(&lw.ple_gate.?, self.h_buf[0..H], self.ple_gate_buf[0..ple_d]);
                gegluInPlaceSimd(self.ple_gate_buf[0..ple_d], ple_l);
                self.matVec(&lw.ple_proj.?, self.ple_gate_buf[0..ple_d], self.ple_out_buf[0..H]);
                rmsNormInPlace(self.ple_out_buf[0..H], lw.post_ple_ln.?, self.cfg.rms_norm_eps, norm_offset);
                for (0..H) |i| self.h_buf[i] += self.ple_out_buf[i];
            }

            // 3d. Layer scalar
            if (lw.layer_scalar != 1.0) {
                for (0..H) |i| self.h_buf[i] *= lw.layer_scalar;
            }
        }

        // 4. Final RMSNorm + tied LM head
        // Note: final_logit_softcapping (30*tanh(x/30)) is strictly monotonic, so we skip
        // 262k tanh calls here and apply it only to the top-K candidates in sampleToken!
        rmsNormInPlace(self.h_buf[0..H], self.final_norm, self.cfg.rms_norm_eps, norm_offset);
        self.matVec(&self.embed_tokens, self.h_buf[0..H], self.logits_buf[0..self.cfg.vocab_size]);

        self.cur_pos = pos + 1;
        return self.logits_buf[0..self.cfg.vocab_size];
    }

    fn matVec(self: *Gemma4Model, tv: *const gguf.TensorView, x: []const f32, y: []f32) void {
        const cols: usize = @intCast(tv.dims[0]);
        const rows: usize = @intCast(tv.dims[1]);
        std.debug.assert(x.len == cols and y.len == rows);

        if (self.use_metal and rows * cols >= 4_000_000) {
            if (metal_gguf.global()) |gpu| {
                const ok = switch (tv.dtype) {
                    .q5_0 => gpu.matMulQ5_0(y, tv.asQ5_0Ptr(), x, rows, cols, 1, null),
                    .q8_0 => gpu.matMulQ8_0(y, tv.asQ8_0Ptr(), x, rows, cols, 1, null),
                    .q4_0 => gpu.matMulQ4_0(y, tv.asQ4_0Ptr(), x, rows, cols, 1, null),
                    .f16 => gpu.matMulF16(y, tv.asF16Ptr(), x, rows, cols, 1, null),
                    else => false,
                };
                if (ok) return;
            }
        }

        switch (tv.dtype) {
            .q8_0, .q5_0, .q4_0 => {
                const n_blocks = cols / 32;
                kernels.quantizeRowQ8_0(x, self.q8_act_buf.ptr);
                if (self.pool != null and rows * cols >= 4_000_000) {
                    const Ctx = struct {
                        tv: *const gguf.TensorView,
                        x_q8: []const gguf.BlockQ8_0,
                        y: []f32,
                        rows: usize,
                        cols: usize,
                        n_blocks: usize,
                    };
                    const ctx = Ctx{
                        .tv = tv,
                        .x_q8 = self.q8_act_buf[0..n_blocks],
                        .y = y,
                        .rows = rows,
                        .cols = cols,
                        .n_blocks = n_blocks,
                    };
                    const worker = struct {
                        fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                            const c: *const Ctx = @ptrCast(@alignCast(raw));
                            const chunk = (c.rows + nw - 1) / nw;
                            const r0 = @min(wid * chunk, c.rows);
                            const r1 = @min(r0 + chunk, c.rows);
                            if (r0 >= r1) return;
                            switch (c.tv.dtype) {
                                .q8_0 => kernels.matVecQ8_0Range(c.tv.asQ8_0Ptr(), c.x_q8.ptr, c.y.ptr, c.n_blocks, r0, r1),
                                .q5_0 => kernels.matVecQ5_0Q8_0Range(c.y, c.tv.asQ5_0Ptr(), c.x_q8, c.cols, r0, r1),
                                .q4_0 => kernels.matVecQ4_0Q8_0Range(c.y, c.tv.asQ4_0Ptr(), c.x_q8, c.cols, r0, r1),
                                else => {},
                            }
                        }
                    }.run;
                    self.pool.?.dispatch(worker, &ctx);
                } else {
                    switch (tv.dtype) {
                        .q8_0 => kernels.matVecQ8_0Range(tv.asQ8_0Ptr(), self.q8_act_buf.ptr, y.ptr, n_blocks, 0, rows),
                        .q5_0 => kernels.matVecQ5_0Q8_0Range(y, tv.asQ5_0Ptr(), self.q8_act_buf[0..n_blocks], cols, 0, rows),
                        .q4_0 => kernels.matVecQ4_0Q8_0Range(y, tv.asQ4_0Ptr(), self.q8_act_buf[0..n_blocks], cols, 0, rows),
                        else => {},
                    }
                }
            },
            .f16 => {
                const w_f16: [*]const f16 = @ptrCast(@alignCast(tv.data.ptr));
                for (0..rows) |r| {
                    var acc: f32 = 0.0;
                    const row = w_f16[r * cols .. (r + 1) * cols];
                    for (0..cols) |c| acc += @as(f32, @floatCast(row[c])) * x[c];
                    y[r] = acc;
                }
            },
            .f32 => {
                const w_f32: [*]const f32 = @ptrCast(@alignCast(tv.data.ptr));
                for (0..rows) |r| {
                    y[r] = dotF32(w_f32[r * cols .. (r + 1) * cols], x);
                }
            },
            else => @memset(y, 0.0),
        }
    }

    /// Sample next token from logits using temperature, top-k, top-p, repeat penalty.
    pub fn sampleToken(
        logits: []const f32,
        recent_tokens: []const u32,
        params: SampleParams,
        rng: *std.Random.DefaultPrng,
    ) u32 {
        if (params.temperature <= 0.0) {
            var best_i: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            for (logits, 0..) |v, i| {
                if (v > best_v) {
                    best_v = v;
                    best_i = @intCast(i);
                }
            }
            return best_i;
        }

        // Top-K candidates on stack (up to 128)
        const k: usize = @min(@max(params.top_k, 1), 128);
        const Cand = struct { id: u32, val: f32 };
        var top: [128]Cand = undefined;
        var count: usize = 0;
        var min_idx: usize = 0;
        var min_val: f32 = std.math.inf(f32);

        for (logits, 0..) |raw_v, i| {
            var v = raw_v;
            if (params.repeat_penalty != 1.0) {
                for (recent_tokens) |rt| {
                    if (rt == i) {
                        v = if (v > 0) v / params.repeat_penalty else v * params.repeat_penalty;
                        break;
                    }
                }
            }
            if (count < k) {
                top[count] = .{ .id = @intCast(i), .val = v };
                if (v < min_val) {
                    min_val = v;
                    min_idx = count;
                }
                count += 1;
            } else if (v > min_val) {
                top[min_idx] = .{ .id = @intCast(i), .val = v };
                min_val = top[0].val;
                min_idx = 0;
                for (1..count) |j| {
                    if (top[j].val < min_val) {
                        min_val = top[j].val;
                        min_idx = j;
                    }
                }
            }
        }

        // Sort descending
        std.mem.sort(Cand, top[0..count], {}, struct {
            fn cmp(_: void, a: Cand, b: Cand) bool {
                return a.val > b.val;
            }
        }.cmp);

        const max_v = top[0].val;
        const inv_t = 1.0 / params.temperature;
        var probs: [128]f32 = undefined;
        var sum: f32 = 0.0;
        for (0..count) |i| {
            const p = @exp((top[i].val - max_v) * inv_t);
            probs[i] = p;
            sum += p;
        }
        // Top-P cutoff
        var cum: f32 = 0.0;
        var active: usize = count;
        for (0..count) |i| {
            probs[i] /= sum;
            cum += probs[i];
            if (cum >= params.top_p) {
                active = i + 1;
                break;
            }
        }
        var norm_sum: f32 = 0.0;
        for (0..active) |i| norm_sum += probs[i];
        const r = rng.random().float(f32) * norm_sum;
        var acc: f32 = 0.0;
        for (0..active) |i| {
            acc += probs[i];
            if (r <= acc) return top[i].id;
        }
        return top[0].id;
    }
};

fn toWeightDesc(tv: *const gguf.TensorView) ?metal_gguf.WeightDesc {
    const kind: metal_gguf.WeightKind = switch (tv.dtype) {
        .q8_0 => .q8_0,
        .q5_0 => .q5_0,
        .q4_0 => .q4_0,
        .f16 => .f16,
        else => return null,
    };
    return .{
        .kind = kind,
        .ptr = @ptrCast(tv.data.ptr),
        .out_dim = @intCast(tv.dims[1]),
        .in_dim = @intCast(tv.dims[0]),
    };
}

fn tvAsF32(tv: gguf.TensorView) ![]const f32 {
    if (tv.dtype != .f32) return error.UnsupportedDtype;
    const ne = try tv.numElements();
    const ptr: [*]const f32 = @ptrCast(@alignCast(tv.data.ptr));
    return ptr[0..ne];
}

fn dequantRow(tv: *const gguf.TensorView, row_idx: u32, dst: []f32) void {
    const cols: usize = @intCast(tv.dims[0]);
    const r: usize = row_idx;
    switch (tv.dtype) {
        .q8_0 => {
            const nb = cols / 32;
            const blocks: [*]const gguf.BlockQ8_0 = @ptrCast(@alignCast(tv.data.ptr));
            const row = blocks[r * nb .. (r + 1) * nb];
            for (row, 0..) |b, bi| {
                const d: f32 = @floatCast(b.d);
                for (0..32) |j| dst[bi * 32 + j] = @as(f32, @floatFromInt(b.qs[j])) * d;
            }
        },
        .q5_0 => {
            const nb = cols / 32;
            const blocks: [*]const gguf.BlockQ5_0 = @ptrCast(@alignCast(tv.data.ptr));
            const row = blocks[r * nb .. (r + 1) * nb];
            for (row, 0..) |b, bi| {
                const d: f32 = @floatCast(b.d);
                const qh = std.mem.readInt(u32, &b.qh, .little);
                for (0..16) |j| {
                    const lo: i32 = @intCast((b.qs[j] & 0x0F) | (((qh >> @intCast(j)) & 1) << 4));
                    const hi: i32 = @intCast((b.qs[j] >> 4) | (((qh >> @intCast(j + 16)) & 1) << 4));
                    dst[bi * 32 + j] = @as(f32, @floatFromInt(lo - 16)) * d;
                    dst[bi * 32 + j + 16] = @as(f32, @floatFromInt(hi - 16)) * d;
                }
            }
        },
        .q4_0 => {
            const nb = cols / 32;
            const blocks: [*]const gguf.BlockQ4_0 = @ptrCast(@alignCast(tv.data.ptr));
            const row = blocks[r * nb .. (r + 1) * nb];
            for (row, 0..) |b, bi| {
                const d: f32 = @floatCast(b.d);
                for (0..16) |j| {
                    const lo: i32 = @as(i32, b.qs[j] & 0x0F) - 8;
                    const hi: i32 = @as(i32, b.qs[j] >> 4) - 8;
                    dst[bi * 32 + j] = @as(f32, @floatFromInt(lo)) * d;
                    dst[bi * 32 + j + 16] = @as(f32, @floatFromInt(hi)) * d;
                }
            }
        },
        .f16 => {
            const ptr: [*]const f16 = @ptrCast(@alignCast(tv.data.ptr));
            for (0..cols) |c| dst[c] = @floatCast(ptr[r * cols + c]);
        },
        .f32 => {
            const ptr: [*]const f32 = @ptrCast(@alignCast(tv.data.ptr));
            @memcpy(dst[0..cols], ptr[r * cols .. (r + 1) * cols]);
        },
        else => @memset(dst, 0.0),
    }
}

fn rmsNormScalelessInPlace(x: []f32, eps: f32) void {
    var acc0: @Vector(8, f32) = @splat(0.0);
    var acc1: @Vector(8, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= x.len) : (i += 16) {
        const v0: @Vector(8, f32) = x[i..][0..8].*;
        const v1: @Vector(8, f32) = x[i + 8 ..][0..8].*;
        acc0 += v0 * v0;
        acc1 += v1 * v1;
    }
    var ss: f32 = @reduce(.Add, acc0 + acc1);
    while (i < x.len) : (i += 1) ss += x[i] * x[i];
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    const vinv: @Vector(8, f32) = @splat(inv);
    i = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const vx: @Vector(8, f32) = x[i..][0..8].*;
        x[i..][0..8].* = vx * vinv;
    }
    while (i < x.len) : (i += 1) x[i] *= inv;
}

fn rmsNormInPlace(x: []f32, w: []const f32, eps: f32, offset: f32) void {
    var acc0: @Vector(8, f32) = @splat(0.0);
    var acc1: @Vector(8, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= x.len) : (i += 16) {
        const v0: @Vector(8, f32) = x[i..][0..8].*;
        const v1: @Vector(8, f32) = x[i + 8 ..][0..8].*;
        acc0 += v0 * v0;
        acc1 += v1 * v1;
    }
    var ss: f32 = @reduce(.Add, acc0 + acc1);
    while (i < x.len) : (i += 1) ss += x[i] * x[i];
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    const vinv: @Vector(8, f32) = @splat(inv);
    const voff: @Vector(8, f32) = @splat(offset);
    i = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const vx: @Vector(8, f32) = x[i..][0..8].*;
        const vw: @Vector(8, f32) = w[i..][0..8].*;
        x[i..][0..8].* = vx * vinv * (voff + vw);
    }
    while (i < x.len) : (i += 1) x[i] = x[i] * inv * (offset + w[i]);
}

fn rmsNormCopy(x: []const f32, w: []const f32, out: []f32, eps: f32, offset: f32) void {
    var acc0: @Vector(8, f32) = @splat(0.0);
    var acc1: @Vector(8, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= x.len) : (i += 16) {
        const v0: @Vector(8, f32) = x[i..][0..8].*;
        const v1: @Vector(8, f32) = x[i + 8 ..][0..8].*;
        acc0 += v0 * v0;
        acc1 += v1 * v1;
    }
    var ss: f32 = @reduce(.Add, acc0 + acc1);
    while (i < x.len) : (i += 1) ss += x[i] * x[i];
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    const vinv: @Vector(8, f32) = @splat(inv);
    const voff: @Vector(8, f32) = @splat(offset);
    i = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const vx: @Vector(8, f32) = x[i..][0..8].*;
        const vw: @Vector(8, f32) = w[i..][0..8].*;
        out[i..][0..8].* = vx * vinv * (voff + vw);
    }
    while (i < x.len) : (i += 1) out[i] = x[i] * inv * (offset + w[i]);
}

fn applyRopePrecomputed(vec: []f32, cos_tab: []const f32, sin_tab: []const f32) void {
    const half = cos_tab.len;
    var i: usize = 0;
    while (i + 8 <= half) : (i += 8) {
        const x0: @Vector(8, f32) = vec[i..][0..8].*;
        const x1: @Vector(8, f32) = vec[i + half ..][0..8].*;
        const c: @Vector(8, f32) = cos_tab[i..][0..8].*;
        const s: @Vector(8, f32) = sin_tab[i..][0..8].*;
        vec[i..][0..8].* = x0 * c - x1 * s;
        vec[i + half ..][0..8].* = x0 * s + x1 * c;
    }
    while (i < half) : (i += 1) {
        const x0 = vec[i];
        const x1 = vec[i + half];
        vec[i] = x0 * cos_tab[i] - x1 * sin_tab[i];
        vec[i + half] = x0 * sin_tab[i] + x1 * cos_tab[i];
    }
}

inline fn geluTanh(x: f32) f32 {
    const k: f32 = 0.7978845608028654; // sqrt(2 / pi)
    return 0.5 * x * (1.0 + std.math.tanh(k * (x + 0.044715 * x * x * x)));
}

fn gegluInPlaceSimd(gate: []f32, up: []const f32) void {
    var i: usize = 0;
    while (i + 4 <= gate.len) : (i += 4) {
        const g: @Vector(4, f32) = gate[i..][0..4].*;
        const u: @Vector(4, f32) = up[i..][0..4].*;
        gate[i..][0..4].* = kernels.geluTanh4(g) * u;
    }
    while (i < gate.len) : (i += 1) {
        gate[i] = geluTanh(gate[i]) * up[i];
    }
}

fn dotF32(a: []const f32, b: []const f32) f32 {
    var acc: @Vector(8, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const va: @Vector(8, f32) = a[i..][0..8].*;
        const vb: @Vector(8, f32) = b[i..][0..8].*;
        acc += va * vb;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

fn axpyF32(dst: []f32, src: []const f32, w: f32) void {
    const vw: @Vector(8, f32) = @splat(w);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const vd: @Vector(8, f32) = dst[i..][0..8].*;
        const vs: @Vector(8, f32) = src[i..][0..8].*;
        dst[i..][0..8].* = vd + vs * vw;
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i] * w;
}

test "gemma4 helpers: geluTanh, sampleToken greedy" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), geluTanh(0.0), 1e-6);
    try std.testing.expect(geluTanh(2.0) > 1.9);
    const logits = [_]f32{ -1.0, 0.5, 3.2, 1.1 };
    var rng = std.Random.DefaultPrng.init(1);
    const tid = Gemma4Model.sampleToken(&logits, &.{}, .{ .temperature = 0.0 }, &rng);
    try std.testing.expectEqual(@as(u32, 2), tid);
}
