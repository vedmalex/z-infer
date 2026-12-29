const std = @import("std");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const gemma_tok = @import("../core/gemma_tokenizer.zig");

const Allocator = std.mem.Allocator;

pub const DecisionType = enum(u32) {
    choice = 0,
    bool_q = 1,
    score = 2,
};

const LayerWeights = struct {
    input_ln: []const f32,
    post_attn_ln: []const f32,
    pre_ffn_ln: []const f32,
    post_ffn_ln: []const f32,
    post_ple_ln: ?[]const f32,
    q_norm: []const f32,
    k_norm: []const f32,
    layer_scalar: f32,

    q_proj: gguf.TensorView,
    k_proj: gguf.TensorView,
    v_proj: gguf.TensorView,
    o_proj: gguf.TensorView,
    gate_proj: gguf.TensorView,
    up_proj: gguf.TensorView,
    down_proj: gguf.TensorView,
    ple_gate: ?gguf.TensorView,
    ple_proj: ?gguf.TensorView,
};

pub const EmbeddingGemma2Model = struct {
    allocator: Allocator,
    file: gguf.GenericGguf,
    tokenizer: gemma_tok.GemmaTokenizer,

    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    global_head_dim: usize,
    intermediate_size: usize,
    ple_dim: usize,
    proj_dim: usize,
    sliding_window: usize,
    rms_norm_eps: f32,
    rope_theta_sliding: f32,
    rope_theta_full: f32,
    partial_rotary_factor_full: f32,
    layer_is_full: [64]bool,

    embed_tokens: gguf.TensorView,
    embedding_projection: gguf.TensorView,
    ple_model_proj: ?gguf.TensorView,
    ple_proj_norm: ?[]const f32,
    final_norm: []const f32,
    layers: []LayerWeights,

    pub fn load(allocator: Allocator, io: std.Io, path: []const u8) !EmbeddingGemma2Model {
        var file = try gguf.GenericGguf.openWithOptions(allocator, io, path, .{ .register_metal = false });
        errdefer file.deinit();

        var tokenizer = try gemma_tok.GemmaTokenizer.initFromGguf(allocator, &file);
        errdefer tokenizer.deinit();

        const prefix: []const u8 = if (file.getTensor("encoder.language_model.embed_tokens.weight") != null)
            "encoder.language_model."
        else
            "language_model.";

        var nb: [160]u8 = undefined;
        const embed_tokens = try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}embed_tokens.weight", .{prefix}));
        const embedding_projection = try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}embedding_projection.weight", .{prefix}));
        const final_norm = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}norm.weight", .{prefix})));
        const ple_model_proj = file.getTensor(try std.fmt.bufPrint(&nb, "{s}ple.per_layer_model_projection.weight", .{prefix}));
        const ple_proj_norm: ?[]const f32 = if (file.getTensor(try std.fmt.bufPrint(&nb, "{s}ple.per_layer_projection_norm.weight", .{prefix}))) |tv|
            try tvAsF32(tv)
        else
            null;

        const hidden_size: usize = file.getU32Opt("gemma4.embedding_length") orelse @intCast(embed_tokens.dims[0]);
        const num_layers: usize = file.getU32Opt("gemma4.block_count") orelse 24;
        const num_heads: usize = file.getU32Opt("gemma4.attention.head_count") orelse 4;
        const num_kv_heads: usize = file.getU32Opt("gemma4.attention.head_count_kv") orelse 2;
        const head_dim: usize = file.getU32Opt("gemma4.attention.key_length") orelse 256;
        const global_head_dim: usize = file.getU32Opt("gemma4.attention.key_length_global") orelse head_dim;
        const intermediate_size: usize = file.getU32Opt("gemma4.feed_forward_length") orelse 2048;
        const ple_dim: usize = if (ple_proj_norm) |pn| pn.len else 0;
        const proj_dim: usize = @intCast(embedding_projection.dims[1]);
        const sliding_window: usize = file.getU32Opt("gemma4.attention.sliding_window") orelse 512;

        var layer_is_full: [64]bool = @splat(false);
        if (file.getU32Array("gemma4.layer_types")) |lt| {
            for (0..@min(lt.len, num_layers)) |i| layer_is_full[i] = (lt[i] != 0);
        }

        const layers = try allocator.alloc(LayerWeights, num_layers);
        errdefer allocator.free(layers);

        for (0..num_layers) |l| {
            const scalar_tv = file.getTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.layer_scalar", .{ prefix, l }));
            const layer_scalar: f32 = if (scalar_tv) |stv| blk: {
                const sl = try tvAsF32(stv);
                break :blk if (sl.len > 0) sl[0] else 1.0;
            } else 1.0;

            layers[l] = .{
                .input_ln = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.input_layernorm.weight", .{ prefix, l }))),
                .post_attn_ln = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, l }))),
                .pre_ffn_ln = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ prefix, l }))),
                .post_ffn_ln = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ prefix, l }))),
                .post_ple_ln = if (file.getTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.ple_block.post_per_layer_input_norm.weight", .{ prefix, l }))) |tv| try tvAsF32(tv) else null,
                .q_norm = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, l }))),
                .k_norm = try tvAsF32(try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, l }))),
                .layer_scalar = layer_scalar,
                .q_proj = try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, l })),
                .k_proj = try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, l })),
                .v_proj = try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, l })),
                .o_proj = try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, l })),
                .gate_proj = try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, l })),
                .up_proj = try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, l })),
                .down_proj = try file.requireTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, l })),
                .ple_gate = file.getTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.ple_block.per_layer_input_gate.weight", .{ prefix, l })),
                .ple_proj = file.getTensor(try std.fmt.bufPrint(&nb, "{s}layers.{d}.ple_block.per_layer_projection.weight", .{ prefix, l })),
            };
        }

        return .{
            .allocator = allocator,
            .file = file,
            .tokenizer = tokenizer,
            .hidden_size = hidden_size,
            .num_layers = num_layers,
            .num_heads = num_heads,
            .num_kv_heads = num_kv_heads,
            .head_dim = head_dim,
            .global_head_dim = global_head_dim,
            .intermediate_size = intermediate_size,
            .ple_dim = ple_dim,
            .proj_dim = proj_dim,
            .sliding_window = sliding_window,
            .rms_norm_eps = file.getF32Opt("gemma4.attention.layer_norm_rms_epsilon") orelse 1e-6,
            .rope_theta_sliding = file.getF32Opt("gemma4.rope.freq_base_sliding") orelse 10000.0,
            .rope_theta_full = file.getF32Opt("gemma4.rope.freq_base_full") orelse 1000000.0,
            .partial_rotary_factor_full = file.getF32Opt("gemma4.rope.partial_rotary_factor_full") orelse 0.25,
            .layer_is_full = layer_is_full,
            .embed_tokens = embed_tokens,
            .embedding_projection = embedding_projection,
            .ple_model_proj = ple_model_proj,
            .ple_proj_norm = ple_proj_norm,
            .final_norm = final_norm,
            .layers = layers,
        };
    }

    pub fn deinit(self: *EmbeddingGemma2Model) void {
        self.allocator.free(self.layers);
        self.tokenizer.deinit();
        self.file.deinit();
    }

    /// Encode text into an L2-normalized embedding vector of length `out_dims` (<= 768, Matryoshka).
    pub fn embedText(self: *const EmbeddingGemma2Model, allocator: Allocator, text: []const u8, out_dims: usize) ![]f32 {
        const dims = @min(@max(out_dims, 1), self.proj_dim);
        const ids = try self.tokenizer.encode(allocator, text, true);
        defer allocator.free(ids);
        const T = @min(ids.len, 2048);
        if (T == 0) return error.EmptyInput;

        const H = self.hidden_size;
        const max_hd = @max(self.head_dim, self.global_head_dim);
        const max_in = @max(@max(H, self.intermediate_size), self.num_heads * max_hd);

        const h = try allocator.alloc(f32, T * H);
        defer allocator.free(h);
        const norm_b = try allocator.alloc(f32, T * H);
        defer allocator.free(norm_b);
        const q_all = try allocator.alloc(f32, T * self.num_heads * max_hd);
        defer allocator.free(q_all);
        const k_all = try allocator.alloc(f32, T * self.num_kv_heads * max_hd);
        defer allocator.free(k_all);
        const v_all = try allocator.alloc(f32, T * self.num_kv_heads * max_hd);
        defer allocator.free(v_all);
        const attn_out = try allocator.alloc(f32, T * self.num_heads * max_hd);
        defer allocator.free(attn_out);
        const o_buf = try allocator.alloc(f32, H);
        defer allocator.free(o_buf);
        const gate_buf = try allocator.alloc(f32, self.intermediate_size);
        defer allocator.free(gate_buf);
        const up_buf = try allocator.alloc(f32, self.intermediate_size);
        defer allocator.free(up_buf);
        const q8_act = try allocator.alloc(gguf.BlockQ8_0, (max_in + 31) / 32);
        defer allocator.free(q8_act);
        const scores = try allocator.alloc(f32, T);
        defer allocator.free(scores);

        const emb_scale: f32 = @sqrt(@as(f32, @floatFromInt(H)));
        for (0..T) |t| {
            const row = h[t * H .. (t + 1) * H];
            dequantRow(&self.embed_tokens, ids[t], row);
            for (row) |*v| v.* *= emb_scale;
        }

        // Optional PLE model projection [T, num_layers * ple_dim]
        const has_ple = (self.ple_model_proj != null and self.ple_proj_norm != null and self.ple_dim > 0);
        const ple_total = if (has_ple) self.num_layers * self.ple_dim else 1;
        const ple_all = try allocator.alloc(f32, if (has_ple) T * ple_total else 1);
        defer allocator.free(ple_all);
        const ple_gate_buf = try allocator.alloc(f32, @max(self.ple_dim, 1));
        defer allocator.free(ple_gate_buf);

        if (has_ple) {
            const inv_sqrt_h = 1.0 / emb_scale;
            for (0..T) |t| {
                const dst = ple_all[t * ple_total .. (t + 1) * ple_total];
                matVecCpu(&self.ple_model_proj.?, h[t * H .. (t + 1) * H], dst, q8_act);
                for (0..self.num_layers) |l| {
                    const sl = dst[l * self.ple_dim .. (l + 1) * self.ple_dim];
                    for (sl) |*v| v.* *= inv_sqrt_h;
                    rmsNormInPlace(sl, self.ple_proj_norm.?, self.rms_norm_eps);
                }
            }
        }

        const gqa_group = self.num_heads / self.num_kv_heads;
        for (0..self.num_layers) |l| {
            const lw = &self.layers[l];
            const is_full = self.layer_is_full[l];
            const hd = if (is_full) self.global_head_dim else self.head_dim;
            const q_dim = self.num_heads * hd;
            const kv_dim = self.num_kv_heads * hd;
            const rope_theta = if (is_full) self.rope_theta_full else self.rope_theta_sliding;
            const rotary_dim: usize = if (is_full)
                @intFromFloat(@round(@as(f32, @floatFromInt(hd)) * self.partial_rotary_factor_full))
            else
                hd;

            for (0..T) |t| {
                const ht = h[t * H .. (t + 1) * H];
                const nt = norm_b[t * H .. (t + 1) * H];
                rmsNormCopy(ht, lw.input_ln, nt, self.rms_norm_eps);
                const qt = q_all[t * q_dim .. (t + 1) * q_dim];
                const kt = k_all[t * kv_dim .. (t + 1) * kv_dim];
                const vt = v_all[t * kv_dim .. (t + 1) * kv_dim];
                matVecCpu(&lw.q_proj, nt, qt, q8_act);
                matVecCpu(&lw.k_proj, nt, kt, q8_act);
                matVecCpu(&lw.v_proj, nt, vt, q8_act);
                for (0..self.num_heads) |head| {
                    const qh = qt[head * hd .. (head + 1) * hd];
                    rmsNormInPlace(qh, lw.q_norm, self.rms_norm_eps);
                    applyRope(qh, t, rotary_dim, rope_theta);
                }
                for (0..self.num_kv_heads) |kvh| {
                    const kh = kt[kvh * hd .. (kvh + 1) * hd];
                    rmsNormInPlace(kh, lw.k_norm, self.rms_norm_eps);
                    applyRope(kh, t, rotary_dim, rope_theta);
                    rmsNormScalelessInPlace(vt[kvh * hd .. (kvh + 1) * hd], self.rms_norm_eps);
                }
            }

            // Bidirectional attention (full or sliding window)
            for (0..T) |tq| {
                const win_start: usize = if (!is_full and tq > self.sliding_window) tq - self.sliding_window else 0;
                const win_end: usize = if (!is_full) @min(T, tq + self.sliding_window + 1) else T;
                const len = win_end - win_start;
                for (0..self.num_heads) |head| {
                    const kvh = head / gqa_group;
                    const qh = q_all[tq * q_dim + head * hd .. tq * q_dim + (head + 1) * hd];
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..len) |i| {
                        const tk = win_start + i;
                        const kh = k_all[tk * kv_dim + kvh * hd .. tk * kv_dim + (kvh + 1) * hd];
                        const s = dotF32(qh, kh);
                        scores[i] = s;
                        if (s > max_s) max_s = s;
                    }
                    var sum_e: f32 = 0.0;
                    for (0..len) |i| {
                        const e = @exp(scores[i] - max_s);
                        scores[i] = e;
                        sum_e += e;
                    }
                    const inv_sum = 1.0 / sum_e;
                    const oh = attn_out[tq * q_dim + head * hd .. tq * q_dim + (head + 1) * hd];
                    @memset(oh, 0.0);
                    for (0..len) |i| {
                        const tk = win_start + i;
                        const vh = v_all[tk * kv_dim + kvh * hd .. tk * kv_dim + (kvh + 1) * hd];
                        axpyF32(oh, vh, scores[i] * inv_sum);
                    }
                }
            }

            // o_proj + MLP + PLE + layer_scalar per token
            for (0..T) |t| {
                const ht = h[t * H .. (t + 1) * H];
                matVecCpu(&lw.o_proj, attn_out[t * q_dim .. (t + 1) * q_dim], o_buf, q8_act);
                rmsNormInPlace(o_buf, lw.post_attn_ln, self.rms_norm_eps);
                for (0..H) |i| ht[i] += o_buf[i];

                const nt = norm_b[t * H .. (t + 1) * H];
                rmsNormCopy(ht, lw.pre_ffn_ln, nt, self.rms_norm_eps);
                matVecCpu(&lw.gate_proj, nt, gate_buf, q8_act);
                matVecCpu(&lw.up_proj, nt, up_buf, q8_act);
                gegluSimd(gate_buf, up_buf);
                matVecCpu(&lw.down_proj, gate_buf, o_buf, q8_act);
                rmsNormInPlace(o_buf, lw.post_ffn_ln, self.rms_norm_eps);
                for (0..H) |i| ht[i] += o_buf[i];

                if (has_ple and lw.ple_gate != null and lw.ple_proj != null and lw.post_ple_ln != null) {
                    const pl = ple_all[t * ple_total + l * self.ple_dim .. t * ple_total + (l + 1) * self.ple_dim];
                    matVecCpu(&lw.ple_gate.?, ht, ple_gate_buf[0..self.ple_dim], q8_act);
                    gegluSimd(ple_gate_buf[0..self.ple_dim], pl);
                    matVecCpu(&lw.ple_proj.?, ple_gate_buf[0..self.ple_dim], o_buf, q8_act);
                    rmsNormInPlace(o_buf, lw.post_ple_ln.?, self.rms_norm_eps);
                    for (0..H) |i| ht[i] += o_buf[i];
                }

                if (lw.layer_scalar != 1.0) {
                    for (0..H) |i| ht[i] *= lw.layer_scalar;
                }
            }
        }

        // Final norm + mean pooling
        const pooled = try allocator.alloc(f32, H);
        defer allocator.free(pooled);
        @memset(pooled, 0.0);
        for (0..T) |t| {
            const ht = h[t * H .. (t + 1) * H];
            rmsNormInPlace(ht, self.final_norm, self.rms_norm_eps);
            for (0..H) |i| pooled[i] += ht[i];
        }
        const inv_t: f32 = 1.0 / @as(f32, @floatFromInt(T));
        for (pooled) |*v| v.* *= inv_t;

        // Embedding projection [H -> proj_dim] + Matryoshka slice + L2 normalize
        const full_emb = try allocator.alloc(f32, self.proj_dim);
        defer allocator.free(full_emb);
        matVecCpu(&self.embedding_projection, pooled, full_emb, q8_act);

        const out = try allocator.alloc(f32, dims);
        @memcpy(out, full_emb[0..dims]);
        l2Normalize(out);
        return out;
    }
};

pub const TypedDecisionModel = struct {
    encoder: EmbeddingGemma2Model,
    state_proj_w: gguf.TensorView,
    state_proj_b: []const f32,
    question_proj_w: gguf.TensorView,
    question_proj_b: []const f32,
    option_proj_w: gguf.TensorView,
    option_proj_b: []const f32,
    type_emb: gguf.TensorView,
    residual0_w: gguf.TensorView,
    residual0_b: []const f32,
    residual3_w: gguf.TensorView,
    residual3_b: []const f32,
    temperatures: []const f32,

    pub fn load(allocator: Allocator, io: std.Io, path: []const u8) !TypedDecisionModel {
        var enc = try EmbeddingGemma2Model.load(allocator, io, path);
        errdefer enc.deinit();
        const f = &enc.file;
        return .{
            .encoder = enc,
            .state_proj_w = try f.requireTensor("head.state_proj.weight"),
            .state_proj_b = try tvAsF32(try f.requireTensor("head.state_proj.bias")),
            .question_proj_w = try f.requireTensor("head.question_proj.weight"),
            .question_proj_b = try tvAsF32(try f.requireTensor("head.question_proj.bias")),
            .option_proj_w = try f.requireTensor("head.option_proj.weight"),
            .option_proj_b = try tvAsF32(try f.requireTensor("head.option_proj.bias")),
            .type_emb = try f.requireTensor("head.type_emb.weight"),
            .residual0_w = try f.requireTensor("head.residual.0.weight"),
            .residual0_b = try tvAsF32(try f.requireTensor("head.residual.0.bias")),
            .residual3_w = try f.requireTensor("head.residual.3.weight"),
            .residual3_b = try tvAsF32(try f.requireTensor("head.residual.3.bias")),
            .temperatures = try tvAsF32(try f.requireTensor("temperatures")),
        };
    }

    pub fn deinit(self: *TypedDecisionModel) void {
        self.encoder.deinit();
    }

    /// Evaluate `options` for `(state, question)` and return calibrated probabilities (sum = 1.0).
    pub fn decide(
        self: *const TypedDecisionModel,
        allocator: Allocator,
        state_text: []const u8,
        question_text: []const u8,
        qtype: DecisionType,
        options: []const []const u8,
    ) ![]f32 {
        if (options.len == 0) return error.EmptyOptions;
        const D = self.encoder.proj_dim; // 768
        const W: usize = 256;

        const state_emb = try self.encoder.embedText(allocator, state_text, D);
        defer allocator.free(state_emb);
        const q_emb = try self.encoder.embedText(allocator, question_text, D);
        defer allocator.free(q_emb);

        var q8_act: [64]gguf.BlockQ8_0 = undefined;
        var s_vec: [W]f32 = undefined;
        var q_vec: [W]f32 = undefined;
        var t_vec: [W]f32 = undefined;
        matVecBias(&self.state_proj_w, self.state_proj_b, state_emb, &s_vec, &q8_act);
        matVecBias(&self.question_proj_w, self.question_proj_b, q_emb, &q_vec, &q8_act);
        dequantRow(&self.type_emb, @intFromEnum(qtype), &t_vec);

        const logits = try allocator.alloc(f32, options.len);
        errdefer allocator.free(logits);

        const temp = if (@intFromEnum(qtype) < self.temperatures.len and self.temperatures[@intFromEnum(qtype)] > 1e-4)
            self.temperatures[@intFromEnum(qtype)]
        else
            1.0;

        var opt_vec: [W]f32 = undefined;
        var concat: [4 * W]f32 = undefined;
        var hidden: [W]f32 = undefined;
        var score_arr: [1]f32 = undefined;

        for (options, 0..) |opt, oi| {
            const o_emb = try self.encoder.embedText(allocator, opt, D);
            defer allocator.free(o_emb);
            matVecBias(&self.option_proj_w, self.option_proj_b, o_emb, &opt_vec, &q8_act);

            @memcpy(concat[0..W], &s_vec);
            @memcpy(concat[W .. 2 * W], &q_vec);
            @memcpy(concat[2 * W .. 3 * W], &opt_vec);
            @memcpy(concat[3 * W .. 4 * W], &t_vec);

            matVecBias(&self.residual0_w, self.residual0_b, &concat, &hidden, &q8_act);
            for (&hidden) |*v| v.* = geluTanh(v.*);
            matVecBias(&self.residual3_w, self.residual3_b, &hidden, &score_arr, &q8_act);

            // Combine bilinear alignment + residual head, scaled by learned temperature
            const align_score = dotF32(&s_vec, &opt_vec) + dotF32(&q_vec, &opt_vec);
            logits[oi] = (align_score / @sqrt(@as(f32, @floatFromInt(W))) + score_arr[0]) / temp;
        }

        // Softmax -> calibrated probabilities
        var max_l: f32 = -std.math.inf(f32);
        for (logits) |v| if (v > max_l) {
            max_l = v;
        };
        var sum_e: f32 = 0.0;
        for (logits) |*v| {
            v.* = @exp(v.* - max_l);
            sum_e += v.*;
        }
        const inv = 1.0 / sum_e;
        for (logits) |*v| v.* *= inv;
        return logits;
    }
};

fn matVecBias(tv: *const gguf.TensorView, bias: []const f32, x: []const f32, y: []f32, q8_act: []gguf.BlockQ8_0) void {
    matVecCpu(tv, x, y, q8_act);
    for (0..y.len) |i| y[i] += bias[i];
}

fn matVecCpu(tv: *const gguf.TensorView, x: []const f32, y: []f32, q8_act: []gguf.BlockQ8_0) void {
    const cols: usize = @intCast(tv.dims[0]);
    const rows: usize = @intCast(tv.dims[1]);
    switch (tv.dtype) {
        .q8_0 => {
            const nb = cols / 32;
            kernels.quantizeRowQ8_0(x, q8_act.ptr);
            kernels.matVecQ8_0Range(tv.asQ8_0Ptr(), q8_act.ptr, y.ptr, nb, 0, rows);
        },
        .q5_0 => {
            const nb = cols / 32;
            kernels.quantizeRowQ8_0(x, q8_act.ptr);
            kernels.matVecQ5_0Q8_0Range(y, tv.asQ5_0Ptr(), q8_act[0..nb], cols, 0, rows);
        },
        .q4_0 => {
            const nb = cols / 32;
            kernels.quantizeRowQ8_0(x, q8_act.ptr);
            kernels.matVecQ4_0Q8_0Range(y, tv.asQ4_0Ptr(), q8_act[0..nb], cols, 0, rows);
        },
        .f32 => {
            const ptr: [*]const f32 = @ptrCast(@alignCast(tv.data.ptr));
            for (0..rows) |r| y[r] = dotF32(ptr[r * cols .. (r + 1) * cols], x);
        },
        else => @memset(y, 0.0),
    }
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
            const blocks = tv.asQ8_0Ptr();
            for (0..nb) |bi| {
                const b = blocks[r * nb + bi];
                const d: f32 = @floatCast(b.d);
                for (0..32) |j| dst[bi * 32 + j] = @as(f32, @floatFromInt(b.qs[j])) * d;
            }
        },
        .q5_0 => {
            const nb = cols / 32;
            const blocks = tv.asQ5_0Ptr();
            for (0..nb) |bi| {
                const b = blocks[r * nb + bi];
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
            const blocks = tv.asQ4_0Ptr();
            for (0..nb) |bi| {
                const b = blocks[r * nb + bi];
                const d: f32 = @floatCast(b.d);
                for (0..16) |j| {
                    dst[bi * 32 + j] = @as(f32, @floatFromInt(@as(i32, b.qs[j] & 0x0F) - 8)) * d;
                    dst[bi * 32 + j + 16] = @as(f32, @floatFromInt(@as(i32, b.qs[j] >> 4) - 8)) * d;
                }
            }
        },
        .f32 => {
            const ptr: [*]const f32 = @ptrCast(@alignCast(tv.data.ptr));
            @memcpy(dst[0..cols], ptr[r * cols .. (r + 1) * cols]);
        },
        else => @memset(dst, 0.0),
    }
}

fn rmsNormInPlace(x: []f32, w: []const f32, eps: f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| x[i] = x[i] * inv * w[i];
}

fn rmsNormCopy(x: []const f32, w: []const f32, out: []f32, eps: f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| out[i] = x[i] * inv * w[i];
}

fn rmsNormScalelessInPlace(x: []f32, eps: f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x) |*v| v.* *= inv;
}

fn applyRope(vec: []f32, pos: usize, rotary_dim: usize, theta: f32) void {
    const half = rotary_dim / 2;
    const p: f32 = @floatFromInt(pos);
    const rd: f32 = @floatFromInt(rotary_dim);
    for (0..half) |i| {
        const freq = 1.0 / std.math.pow(f32, theta, @as(f32, @floatFromInt(2 * i)) / rd);
        const ang = p * freq;
        const c = @cos(ang);
        const s = @sin(ang);
        const x0 = vec[i];
        const x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

inline fn geluTanh(x: f32) f32 {
    return 0.5 * x * (1.0 + std.math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

fn gegluSimd(gate: []f32, up: []const f32) void {
    var i: usize = 0;
    while (i + 4 <= gate.len) : (i += 4) {
        const g: @Vector(4, f32) = gate[i..][0..4].*;
        const u: @Vector(4, f32) = up[i..][0..4].*;
        gate[i..][0..4].* = kernels.geluTanh4(g) * u;
    }
    while (i < gate.len) : (i += 1) gate[i] = geluTanh(gate[i]) * up[i];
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

fn l2Normalize(v: []f32) void {
    const n = @sqrt(dotF32(v, v));
    if (n > 1e-12) {
        const inv = 1.0 / n;
        for (v) |*x| x.* *= inv;
    }
}

test "embeddinggemma2 l2Normalize" {
    var v = [_]f32{ 3.0, 4.0 };
    l2Normalize(&v);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), v[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), v[1], 1e-5);
}
