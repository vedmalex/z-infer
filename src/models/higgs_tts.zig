//! Pure-Zig Higgs TTS 3 4B Text-to-Speech Model (GGUF v3).
//!
//! Architecture:
//!   - Text -> token IDs -> `CausalLm` backbone (GQA, optional QK-RMSNorm, NEOX RoPE, SwiGLU, KV-cache)
//!   - Multi-codebook RVQ audio token generation (`audio_head.{cb}.weight` or shared `lm_head`,
//!     delay-pattern or parallel RVQ frame emission up to `max_frames` or `eos_token_id`)
//!   - RVQ Audio Codec Decoder:
//!       sum of `n_codebooks` codebook embeddings (`codec.codebook.{cb}.weight`)
//!       -> `codec.conv_in` + `SiLU`
//!       -> upsample by `hop_samples`
//!       -> `codec.conv_out` + `tanh`
//!       -> `pcm: []f32` in `[-1.0, 1.0]` at `sample_rate` (default 24 kHz)
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const causal_lm = @import("../core/causal_lm.zig");
const conformer = @import("../core/conformer.zig");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");

const WeightMatrix = conformer.WeightMatrix;
const PackedAct4 = kernels.PackedAct4;

// ============================================================================
// 1. Hyperparameters
// ============================================================================

pub const HiggsTtsHParams = struct {
    // Backbone CausalLm dims
    n_layers: u32,
    hidden_dim: u32,
    intermediate_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    rms_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 500_000.0,
    use_qk_norm: bool = false,
    eos_token_id: u32 = 128009,
    max_pos: u32 = 2048,

    // RVQ Audio Codec dims
    n_codebooks: u32 = 8,
    codebook_size: u32 = 1024,
    codec_dim: u32 = 0, // resolved to hidden_dim if 0
    hop_samples: u32 = 320,
    sample_rate: u32 = 24000,

    pub fn fromGguf(g: *const gguf.GenericGguf) !HiggsTtsHParams {
        const arch = g.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "higgs_tts")) return error.UnsupportedArchitecture;

        const n_layers = getU32Any(g, &.{
            "higgs_tts.block_count",
            "llama.block_count",
            "higgs_tts.n_layers",
        }) orelse return error.MissingMetadata;

        const hidden_dim = getU32Any(g, &.{
            "higgs_tts.embedding_length",
            "llama.embedding_length",
            "higgs_tts.hidden_dim",
        }) orelse return error.MissingMetadata;

        const intermediate_dim = getU32Any(g, &.{
            "higgs_tts.feed_forward_length",
            "llama.feed_forward_length",
            "higgs_tts.intermediate_dim",
        }) orelse return error.MissingMetadata;

        const n_heads = getU32Any(g, &.{
            "higgs_tts.attention.head_count",
            "llama.attention.head_count",
            "higgs_tts.n_heads",
        }) orelse return error.MissingMetadata;

        const n_kv_heads = getU32Any(g, &.{
            "higgs_tts.attention.head_count_kv",
            "llama.attention.head_count_kv",
            "higgs_tts.n_kv_heads",
        }) orelse n_heads;

        if (n_layers == 0 or hidden_dim == 0 or intermediate_dim == 0 or n_heads == 0 or n_kv_heads == 0) {
            return error.InvalidConfig;
        }
        if (n_heads % n_kv_heads != 0) return error.InvalidConfig;

        const head_dim = getU32Any(g, &.{
            "higgs_tts.attention.key_length",
            "llama.attention.key_length",
            "higgs_tts.head_dim",
        }) orelse (hidden_dim / n_heads);
        if (head_dim == 0 or head_dim % 2 != 0) return error.InvalidConfig;

        const vocab_size = getU32Any(g, &.{
            "higgs_tts.vocab_size",
            "llama.vocab_size",
        }) orelse return error.MissingMetadata;
        if (vocab_size == 0) return error.InvalidConfig;

        const rms_norm_eps = getF32Any(g, &.{
            "higgs_tts.attention.layer_norm_rms_epsilon",
            "llama.attention.layer_norm_rms_epsilon",
            "higgs_tts.rms_norm_eps",
        }) orelse 1e-5;

        const rope_theta = getF32Any(g, &.{
            "higgs_tts.rope.freq_base",
            "llama.rope.freq_base",
            "higgs_tts.rope_theta",
        }) orelse 500_000.0;

        const use_qk_norm = getBoolAny(g, &.{
            "higgs_tts.use_qk_norm",
            "higgs_tts.attention.qk_norm",
        }) orelse false;

        const eos_token_id = getU32Any(g, &.{
            "tokenizer.ggml.eos_token_id",
            "higgs_tts.eos_token_id",
        }) orelse 128009;

        const max_pos = getU32Any(g, &.{
            "higgs_tts.context_length",
            "llama.context_length",
            "higgs_tts.max_pos",
        }) orelse 2048;
        if (max_pos == 0) return error.InvalidConfig;

        const n_codebooks = getU32Any(g, &.{
            "higgs_tts.codec.n_codebooks",
            "higgs_tts.n_codebooks",
        }) orelse 8;
        if (n_codebooks == 0) return error.InvalidConfig;

        const codebook_size = getU32Any(g, &.{
            "higgs_tts.codec.codebook_size",
            "higgs_tts.codebook_size",
        }) orelse 1024;
        if (codebook_size == 0) return error.InvalidConfig;

        const codec_dim = getU32Any(g, &.{
            "higgs_tts.codec.dim",
            "higgs_tts.codec_dim",
        }) orelse hidden_dim;
        if (codec_dim == 0) return error.InvalidConfig;

        const hop_samples = getU32Any(g, &.{
            "higgs_tts.codec.hop_samples",
            "higgs_tts.hop_samples",
        }) orelse 320;
        if (hop_samples == 0) return error.InvalidConfig;

        const sample_rate = getU32Any(g, &.{
            "higgs_tts.codec.sample_rate",
            "higgs_tts.sample_rate",
        }) orelse 24000;
        if (sample_rate == 0) return error.InvalidConfig;

        return .{
            .n_layers = n_layers,
            .hidden_dim = hidden_dim,
            .intermediate_dim = intermediate_dim,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .vocab_size = vocab_size,
            .rms_norm_eps = rms_norm_eps,
            .rope_theta = rope_theta,
            .use_qk_norm = use_qk_norm,
            .eos_token_id = eos_token_id,
            .max_pos = max_pos,
            .n_codebooks = n_codebooks,
            .codebook_size = codebook_size,
            .codec_dim = codec_dim,
            .hop_samples = hop_samples,
            .sample_rate = sample_rate,
        };
    }

    pub fn toCausalLmConfig(self: HiggsTtsHParams, tie_word_embeddings: bool) causal_lm.CausalLmConfig {
        return .{
            .n_layers = self.n_layers,
            .hidden_dim = self.hidden_dim,
            .intermediate_dim = self.intermediate_dim,
            .n_heads = self.n_heads,
            .n_kv_heads = self.n_kv_heads,
            .head_dim = self.head_dim,
            .vocab_size = self.vocab_size,
            .max_seq_len = self.max_pos,
            .rms_norm_eps = self.rms_norm_eps,
            .rope_theta = self.rope_theta,
            .use_qk_norm = self.use_qk_norm,
            .tie_word_embeddings = tie_word_embeddings,
        };
    }
};

fn getU32Any(g: *const gguf.GenericGguf, keys: []const []const u8) ?u32 {
    for (keys) |k| {
        if (g.metadata.get(k)) |v| {
            switch (v) {
                .u32 => |x| return x,
                .u64 => |x| if (std.math.cast(u32, x)) |c| return c,
                else => {},
            }
        }
    }
    return null;
}

fn getF32Any(g: *const gguf.GenericGguf, keys: []const []const u8) ?f32 {
    for (keys) |k| {
        if (g.metadata.get(k)) |v| {
            switch (v) {
                .f32 => |x| return x,
                else => {},
            }
        }
    }
    return null;
}

fn getBoolAny(g: *const gguf.GenericGguf, keys: []const []const u8) ?bool {
    for (keys) |k| {
        if (g.metadata.get(k)) |v| {
            switch (v) {
                .bool => |x| return x,
                .u32 => |x| return x != 0,
                else => {},
            }
        }
    }
    return null;
}

// ============================================================================
// 2. Synthesis Options & Result
// ============================================================================

pub const SynthOptions = struct {
    max_frames: usize = 256,
    use_delay_pattern: bool = false,
};

pub const SynthResult = struct {
    pcm: []f32,
    sample_rate: u32,
    /// Flattened RVQ codes `[n_frames * n_codebooks]`, frame-major.
    codes: []u32,

    pub fn deinit(self: *SynthResult, allocator: std.mem.Allocator) void {
        if (self.pcm.len > 0) allocator.free(self.pcm);
        if (self.codes.len > 0) allocator.free(self.codes);
        self.pcm = &.{};
        self.codes = &.{};
    }
};

// ============================================================================
// 3. RVQ Audio Codec Weights
// ============================================================================

const RvqCodecWeights = struct {
    /// Per-codebook embedding tables: each `[codebook_size * codec_dim]` (row-major).
    codebooks: [][]f32,
    /// `codec.conv_in.weight`: `[codec_dim * codec_dim]` (1x1 conv).
    conv_in_w: []f32,
    conv_in_b: ?[]f32,
    /// `codec.conv_out.weight`: `[codec_dim]` (1x1 conv -> 1 audio channel).
    conv_out_w: []f32,
    conv_out_b: ?[]f32,
};

// ============================================================================
// 4. HiggsTtsModel
// ============================================================================

pub const HiggsTtsModel = struct {
    allocator: std.mem.Allocator,
    hp: HiggsTtsHParams,
    owned_gguf: ?gguf.GenericGguf,
    pool: ?*kernels.ThreadPool,
    layers: []causal_lm.LayerWeights,
    lm: causal_lm.CausalLm,
    /// Optional per-codebook projection heads (`audio_head.{cb}.weight`),
    /// each `[codebook_size, hidden_dim]`. If `null`, falls back to shared `lm_head`.
    audio_heads: ?[]WeightMatrix,
    codec: RvqCodecWeights,
    owned_f32: std.ArrayList([]f32),

    pub fn initFromGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !HiggsTtsModel {
        var g = try gguf.GenericGguf.open(allocator, io, path);
        errdefer g.deinit();

        var model = try initFromGenericGguf(allocator, io, &g, n_threads);
        model.owned_gguf = g;
        return model;
    }

    /// Borrows `g` (caller keeps `g` alive for the lifetime of `HiggsTtsModel`).
    pub fn initFromGenericGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        g: *const gguf.GenericGguf,
        n_threads: usize,
    ) !HiggsTtsModel {
        const hp = try HiggsTtsHParams.fromGguf(g);

        var owned_f32: std.ArrayList([]f32) = .empty;
        errdefer {
            for (owned_f32.items) |buf| allocator.free(buf);
            owned_f32.deinit(allocator);
        }

        const hidden: usize = hp.hidden_dim;
        const inter: usize = hp.intermediate_dim;
        const q_dim: usize = @as(usize, hp.n_heads) * @as(usize, hp.head_dim);
        const kv_dim: usize = @as(usize, hp.n_kv_heads) * @as(usize, hp.head_dim);
        const vocab: usize = hp.vocab_size;

        const token_embd = try loadMatrixAny(g, &.{
            "token_embd.weight",
            "model.embed_tokens.weight",
        }, vocab, hidden);

        const lm_head_opt = loadMatrixAny(g, &.{
            "output.weight",
            "lm_head.weight",
        }, vocab, hidden) catch null;
        const tie_word_embeddings = (lm_head_opt == null);
        const lm_head = lm_head_opt orelse token_embd;

        const final_norm = try loadF32OwnedAny(allocator, g, &.{
            "output_norm.weight",
            "model.norm.weight",
        }, hidden, &owned_f32);

        const layers = try allocator.alloc(causal_lm.LayerWeights, hp.n_layers);
        errdefer allocator.free(layers);

        var name_buf: [128]u8 = undefined;
        var alt_buf: [128]u8 = undefined;
        for (0..hp.n_layers) |i| {
            const input_norm = try loadF32OwnedAny(allocator, g, &.{
                std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{i}) catch unreachable,
                std.fmt.bufPrint(&alt_buf, "model.layers.{d}.input_layernorm.weight", .{i}) catch unreachable,
            }, hidden, &owned_f32);

            const q_proj = try loadMatrixAny(g, &.{
                std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{i}) catch unreachable,
                std.fmt.bufPrint(&alt_buf, "model.layers.{d}.self_attn.q_proj.weight", .{i}) catch unreachable,
            }, q_dim, hidden);

            const k_proj = try loadMatrixAny(g, &.{
                std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{i}) catch unreachable,
                std.fmt.bufPrint(&alt_buf, "model.layers.{d}.self_attn.k_proj.weight", .{i}) catch unreachable,
            }, kv_dim, hidden);

            const v_proj = try loadMatrixAny(g, &.{
                std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{i}) catch unreachable,
                std.fmt.bufPrint(&alt_buf, "model.layers.{d}.self_attn.v_proj.weight", .{i}) catch unreachable,
            }, kv_dim, hidden);

            const o_proj = try loadMatrixAny(g, &.{
                std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{i}) catch unreachable,
                std.fmt.bufPrint(&alt_buf, "model.layers.{d}.self_attn.o_proj.weight", .{i}) catch unreachable,
            }, hidden, q_dim);

            var q_norm: ?[]const f32 = null;
            var k_norm: ?[]const f32 = null;
            if (hp.use_qk_norm) {
                q_norm = try loadF32OwnedAny(allocator, g, &.{
                    std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{i}) catch unreachable,
                    std.fmt.bufPrint(&alt_buf, "model.layers.{d}.self_attn.q_norm.weight", .{i}) catch unreachable,
                }, hp.head_dim, &owned_f32);
                k_norm = try loadF32OwnedAny(allocator, g, &.{
                    std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{i}) catch unreachable,
                    std.fmt.bufPrint(&alt_buf, "model.layers.{d}.self_attn.k_norm.weight", .{i}) catch unreachable,
                }, hp.head_dim, &owned_f32);
            }

            const post_attn_norm = try loadF32OwnedAny(allocator, g, &.{
                std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_norm.weight", .{i}) catch unreachable,
                std.fmt.bufPrint(&alt_buf, "model.layers.{d}.post_attention_layernorm.weight", .{i}) catch unreachable,
            }, hidden, &owned_f32);

            const gate_proj = try loadMatrixAny(g, &.{
                std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{i}) catch unreachable,
                std.fmt.bufPrint(&alt_buf, "model.layers.{d}.mlp.gate_proj.weight", .{i}) catch unreachable,
            }, inter, hidden);

            const up_proj = try loadMatrixAny(g, &.{
                std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{i}) catch unreachable,
                std.fmt.bufPrint(&alt_buf, "model.layers.{d}.mlp.up_proj.weight", .{i}) catch unreachable,
            }, inter, hidden);

            const down_proj = try loadMatrixAny(g, &.{
                std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{i}) catch unreachable,
                std.fmt.bufPrint(&alt_buf, "model.layers.{d}.mlp.down_proj.weight", .{i}) catch unreachable,
            }, hidden, inter);

            layers[i] = .{
                .input_norm = input_norm,
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .o_proj = o_proj,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .post_attn_norm = post_attn_norm,
                .gate_proj = gate_proj,
                .up_proj = up_proj,
                .down_proj = down_proj,
            };
        }

        // Optional per-codebook audio heads: audio_head.{cb}.weight
        var audio_heads: ?[]WeightMatrix = null;
        if (g.getTensor("audio_head.0.weight") != null) {
            const heads = try allocator.alloc(WeightMatrix, hp.n_codebooks);
            errdefer allocator.free(heads);
            for (0..hp.n_codebooks) |cb| {
                const tname = std.fmt.bufPrint(&name_buf, "audio_head.{d}.weight", .{cb}) catch unreachable;
                heads[cb] = try loadMatrix(g, tname, hp.codebook_size, hidden);
            }
            audio_heads = heads;
        }
        errdefer if (audio_heads) |ah| allocator.free(ah);

        // RVQ Audio Codec weights
        const codec_dim: usize = hp.codec_dim;
        const cb_elems = try std.math.mul(usize, hp.codebook_size, codec_dim);
        const codebooks = try allocator.alloc([]f32, hp.n_codebooks);
        errdefer allocator.free(codebooks);
        for (0..hp.n_codebooks) |cb| {
            const tname = std.fmt.bufPrint(&name_buf, "codec.codebook.{d}.weight", .{cb}) catch unreachable;
            codebooks[cb] = try loadF32Owned(allocator, g, tname, cb_elems, &owned_f32);
        }

        const conv_in_elems = try std.math.mul(usize, codec_dim, codec_dim);
        const conv_in_w = try loadF32Owned(allocator, g, "codec.conv_in.weight", conv_in_elems, &owned_f32);
        const conv_in_b = try loadOptionalF32Owned(allocator, g, "codec.conv_in.bias", codec_dim, &owned_f32);

        const conv_out_w = try loadF32Owned(allocator, g, "codec.conv_out.weight", codec_dim, &owned_f32);
        const conv_out_b = try loadOptionalF32Owned(allocator, g, "codec.conv_out.bias", 1, &owned_f32);

        var pool: ?*kernels.ThreadPool = null;
        if (n_threads > 1) {
            const p = try allocator.create(kernels.ThreadPool);
            errdefer allocator.destroy(p);
            try p.init(io, n_threads);
            pool = p;
        }
        errdefer if (pool) |p| {
            p.deinit();
            allocator.destroy(p);
        };

        const lm_cfg = hp.toCausalLmConfig(tie_word_embeddings);
        const lm = try causal_lm.CausalLm.init(
            allocator,
            lm_cfg,
            layers,
            final_norm,
            token_embd,
            lm_head,
            pool,
        );

        return .{
            .allocator = allocator,
            .hp = hp,
            .owned_gguf = null,
            .pool = pool,
            .layers = layers,
            .lm = lm,
            .audio_heads = audio_heads,
            .codec = .{
                .codebooks = codebooks,
                .conv_in_w = conv_in_w,
                .conv_in_b = conv_in_b,
                .conv_out_w = conv_out_w,
                .conv_out_b = conv_out_b,
            },
            .owned_f32 = owned_f32,
        };
    }

    pub fn deinit(self: *HiggsTtsModel) void {
        self.lm.deinit();
        if (self.pool) |p| {
            p.deinit();
            self.allocator.destroy(p);
        }
        if (self.audio_heads) |ah| self.allocator.free(ah);
        self.allocator.free(self.codec.codebooks);
        self.allocator.free(self.layers);
        for (self.owned_f32.items) |buf| self.allocator.free(buf);
        self.owned_f32.deinit(self.allocator);
        if (self.owned_gguf) |*g| g.deinit();
    }

    /// Synthesize speech PCM (`[-1.0, 1.0]` at `hp.sample_rate`) from input `text`.
    pub fn synthesize(
        self: *HiggsTtsModel,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: SynthOptions,
    ) !SynthResult {
        const hidden: usize = self.hp.hidden_dim;
        const n_cb: usize = self.hp.n_codebooks;
        const cb_size: usize = self.hp.codebook_size;
        const vocab: usize = self.hp.vocab_size;

        if (opts.max_frames == 0) {
            return .{
                .pcm = &.{},
                .sample_rate = self.hp.sample_rate,
                .codes = &.{},
            };
        }

        // 1. Encode input text into token IDs (byte-level fallback clamped to vocab_size)
        const prompt_len: usize = if (text.len == 0) 1 else @min(text.len, self.hp.max_pos -| 1);
        if (prompt_len == 0) return error.ContextExceeded;

        const prompt_embs = try allocator.alloc(f32, prompt_len * hidden);
        defer allocator.free(prompt_embs);

        if (text.len == 0) {
            self.lm.embedToken(0, prompt_embs[0..hidden]);
        } else {
            for (0..prompt_len) |t| {
                const tok: u32 = @intCast(@as(usize, text[t]) % vocab);
                self.lm.embedToken(tok, prompt_embs[t * hidden ..][0..hidden]);
            }
        }

        // 2. Prefill CausalLm backbone
        self.lm.resetCache();
        var logits = try self.lm.prefill(prompt_embs, prompt_len);

        // 3. Autoregressive multi-codebook generation
        const remaining_ctx = self.hp.max_pos -| self.lm.kv.pos;
        const delay_extra: usize = if (opts.use_delay_pattern) (n_cb - 1) else 0;
        const max_steps = @min(opts.max_frames + delay_extra, remaining_ctx + 1);

        var raw_steps: std.ArrayList(u32) = .empty;
        defer raw_steps.deinit(allocator);

        const head_logits = try allocator.alloc(f32, cb_size);
        defer allocator.free(head_logits);
        const step_emb = try allocator.alloc(f32, hidden);
        defer allocator.free(step_emb);

        var step: usize = 0;
        while (step < max_steps) : (step += 1) {
            // Check EOS on primary LM head
            const next_lm_tok = argmax(logits);
            if (step > 0 and next_lm_tok == self.hp.eos_token_id) break;

            // Emit one code per codebook from `audio_head.{cb}` or shared `lm_head`
            const base_idx = raw_steps.items.len;
            try raw_steps.resize(allocator, base_idx + n_cb);
            const frame_codes = raw_steps.items[base_idx..][0..n_cb];

            if (self.audio_heads) |heads| {
                const h_vec = self.lm.scratch.last_norm;
                for (0..n_cb) |cb| {
                    heads[cb].matMul(self.pool, head_logits, h_vec, null, 1, null);
                    frame_codes[cb] = argmax(head_logits);
                }
            } else {
                // Shared lm_head fallback: partition/stride logits across codebooks
                for (0..n_cb) |cb| {
                    const c = argmaxOffset(logits, cb, n_cb) % @as(u32, @intCast(cb_size));
                    frame_codes[cb] = c;
                }
            }

            if (step + 1 >= max_steps or self.lm.kv.pos >= self.hp.max_pos) break;

            // Feed next token embedding back into CausalLm
            const feed_tok: u32 = @intCast(@as(usize, next_lm_tok) % vocab);
            self.lm.embedToken(feed_tok, step_emb);
            logits = try self.lm.decodeStep(step_emb);
        }

        const total_steps = raw_steps.items.len / n_cb;
        const n_frames: usize = if (opts.use_delay_pattern)
            (if (total_steps > delay_extra) total_steps - delay_extra else total_steps)
        else
            total_steps;

        if (n_frames == 0) {
            return .{
                .pcm = &.{},
                .sample_rate = self.hp.sample_rate,
                .codes = &.{},
            };
        }

        // Align codes (de-delay if delay pattern enabled)
        const codes = try allocator.alloc(u32, n_frames * n_cb);
        errdefer allocator.free(codes);

        if (opts.use_delay_pattern and total_steps >= n_frames + delay_extra) {
            for (0..n_frames) |f| {
                for (0..n_cb) |cb| {
                    codes[f * n_cb + cb] = raw_steps.items[(f + cb) * n_cb + cb];
                }
            }
        } else {
            @memcpy(codes, raw_steps.items[0 .. n_frames * n_cb]);
        }

        // 4. RVQ Audio Codec Decoder -> PCM [-1.0, 1.0]
        const pcm = try self.decodeRvqToPcm(allocator, codes, n_frames);
        errdefer allocator.free(pcm);

        return .{
            .pcm = pcm,
            .sample_rate = self.hp.sample_rate,
            .codes = codes,
        };
    }

    /// RVQ Audio Codec Decoder:
    ///   sum_cb(codebook[cb][code]) -> conv_in + SiLU -> upsample(hop_samples) -> conv_out + tanh
    fn decodeRvqToPcm(
        self: *const HiggsTtsModel,
        allocator: std.mem.Allocator,
        codes: []const u32,
        n_frames: usize,
    ) ![]f32 {
        const n_cb: usize = self.hp.n_codebooks;
        const cb_size: usize = self.hp.codebook_size;
        const c_dim: usize = self.hp.codec_dim;
        const hop: usize = self.hp.hop_samples;

        const sum_buf = try allocator.alloc(f32, c_dim);
        defer allocator.free(sum_buf);
        const hidden_frames = try allocator.alloc(f32, n_frames * c_dim);
        defer allocator.free(hidden_frames);

        // 1. Sum RVQ codebook embeddings + conv_in (1x1) + SiLU per frame
        for (0..n_frames) |f| {
            @memset(sum_buf, 0.0);
            for (0..n_cb) |cb| {
                const code = @min(@as(usize, codes[f * n_cb + cb]), cb_size - 1);
                const emb = self.codec.codebooks[cb][code * c_dim ..][0..c_dim];
                addInPlace(sum_buf, emb);
            }

            const out_frame = hidden_frames[f * c_dim ..][0..c_dim];
            for (0..c_dim) |oc| {
                const w_row = self.codec.conv_in_w[oc * c_dim ..][0..c_dim];
                var acc = kernels.dotF32(sum_buf, w_row);
                if (self.codec.conv_in_b) |b| acc += b[oc];
                out_frame[oc] = acc;
            }
            kernels.siluInPlace(out_frame);
        }

        // 2. Upsample by `hop_samples` (linear interpolation between adjacent frames) + conv_out + tanh
        const total_samples = try std.math.mul(usize, n_frames, hop);
        const pcm = try allocator.alloc(f32, total_samples);
        errdefer allocator.free(pcm);

        const out_bias: f32 = if (self.codec.conv_out_b) |b| b[0] else 0.0;
        const inv_hop: f32 = 1.0 / @as(f32, @floatFromInt(hop));

        // Precompute per-frame scalar projection `conv_out(hidden_frames[f])` (linear, commutes with linear interp!)
        const frame_scalars = try allocator.alloc(f32, n_frames);
        defer allocator.free(frame_scalars);
        for (0..n_frames) |f| {
            const h_f = hidden_frames[f * c_dim ..][0..c_dim];
            frame_scalars[f] = kernels.dotF32(h_f, self.codec.conv_out_w) + out_bias;
        }

        for (0..n_frames) |f| {
            const s0 = frame_scalars[f];
            const s1 = if (f + 1 < n_frames) frame_scalars[f + 1] else s0;
            const delta = (s1 - s0) * inv_hop;
            const base = f * hop;
            for (0..hop) |j| {
                const val = s0 + delta * @as(f32, @floatFromInt(j));
                pcm[base + j] = std.math.tanh(val);
            }
        }

        return pcm;
    }
};

// ============================================================================
// 5. GGUF Weight Loaders & SIMD Helpers
// ============================================================================

fn loadF32Owned(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    name: []const u8,
    expected_len: usize,
    owned: *std.ArrayList([]f32),
) ![]f32 {
    const tv = try g.requireTensor(name);
    const buf = try tv.copyToF32(allocator);
    errdefer allocator.free(buf);
    if (buf.len != expected_len) return error.InvalidShape;
    try owned.append(allocator, buf);
    return buf;
}

fn loadF32OwnedAny(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    names: []const []const u8,
    expected_len: usize,
    owned: *std.ArrayList([]f32),
) ![]f32 {
    for (names) |name| {
        if (g.getTensor(name)) |tv| {
            const buf = try tv.copyToF32(allocator);
            errdefer allocator.free(buf);
            if (buf.len != expected_len) return error.InvalidShape;
            try owned.append(allocator, buf);
            return buf;
        }
    }
    return error.MissingTensor;
}

fn loadOptionalF32Owned(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    name: []const u8,
    expected_len: usize,
    owned: *std.ArrayList([]f32),
) !?[]f32 {
    const tv = g.getTensor(name) orelse return null;
    const buf = try tv.copyToF32(allocator);
    errdefer allocator.free(buf);
    if (buf.len != expected_len) return error.InvalidShape;
    try owned.append(allocator, buf);
    return buf;
}

fn loadMatrix(g: *const gguf.GenericGguf, name: []const u8, out_dim: usize, in_dim: usize) !WeightMatrix {
    const tv = try g.requireTensor(name);
    return WeightMatrix.fromTensorView(tv, out_dim, in_dim);
}

fn loadMatrixAny(
    g: *const gguf.GenericGguf,
    names: []const []const u8,
    out_dim: usize,
    in_dim: usize,
) !WeightMatrix {
    for (names) |name| {
        if (g.getTensor(name)) |tv| {
            return WeightMatrix.fromTensorView(tv, out_dim, in_dim);
        }
    }
    return error.MissingTensor;
}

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

fn argmax(slice: []const f32) u32 {
    if (slice.len == 0) return 0;
    var best_i: usize = 0;
    var best_v: f32 = slice[0];
    for (slice[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn argmaxOffset(slice: []const f32, offset: usize, stride: usize) u32 {
    if (slice.len == 0) return 0;
    var i: usize = offset % slice.len;
    var best_i: usize = i;
    var best_v: f32 = slice[i];
    i += stride;
    while (i < slice.len) : (i += stride) {
        if (slice[i] > best_v) {
            best_v = slice[i];
            best_i = i;
        }
    }
    return @intCast(best_i);
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

const TestGgufBuilder = struct {
    allocator: std.mem.Allocator,
    kv_buf: std.ArrayList(u8),
    kv_count: u64 = 0,
    tensor_infos: std.ArrayList(u8),
    tensor_data: std.ArrayList(u8),
    tensor_count: u64 = 0,

    fn init(allocator: std.mem.Allocator) TestGgufBuilder {
        return .{
            .allocator = allocator,
            .kv_buf = .empty,
            .tensor_infos = .empty,
            .tensor_data = .empty,
        };
    }

    fn deinit(self: *TestGgufBuilder) void {
        self.kv_buf.deinit(self.allocator);
        self.tensor_infos.deinit(self.allocator);
        self.tensor_data.deinit(self.allocator);
    }

    fn writeStr(buf: *std.ArrayList(u8), alloc: std.mem.Allocator, s: []const u8) !void {
        var len_bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_bytes, s.len, .little);
        try buf.appendSlice(alloc, &len_bytes);
        try buf.appendSlice(alloc, s);
    }

    fn addString(self: *TestGgufBuilder, key: []const u8, val: []const u8) !void {
        try writeStr(&self.kv_buf, self.allocator, key);
        var ty: [4]u8 = undefined;
        std.mem.writeInt(u32, &ty, 8, .little); // GGUF_TYPE_STRING
        try self.kv_buf.appendSlice(self.allocator, &ty);
        try writeStr(&self.kv_buf, self.allocator, val);
        self.kv_count += 1;
    }

    fn addU32(self: *TestGgufBuilder, key: []const u8, val: u32) !void {
        try writeStr(&self.kv_buf, self.allocator, key);
        var ty: [4]u8 = undefined;
        std.mem.writeInt(u32, &ty, 4, .little); // GGUF_TYPE_UINT32
        try self.kv_buf.appendSlice(self.allocator, &ty);
        var v: [4]u8 = undefined;
        std.mem.writeInt(u32, &v, val, .little);
        try self.kv_buf.appendSlice(self.allocator, &v);
        self.kv_count += 1;
    }

    fn addF32(self: *TestGgufBuilder, key: []const u8, val: f32) !void {
        try writeStr(&self.kv_buf, self.allocator, key);
        var ty: [4]u8 = undefined;
        std.mem.writeInt(u32, &ty, 6, .little); // GGUF_TYPE_FLOAT32
        try self.kv_buf.appendSlice(self.allocator, &ty);
        var v: [4]u8 = undefined;
        std.mem.writeInt(u32, &v, @bitCast(val), .little);
        try self.kv_buf.appendSlice(self.allocator, &v);
        self.kv_count += 1;
    }

    fn addBool(self: *TestGgufBuilder, key: []const u8, val: bool) !void {
        try writeStr(&self.kv_buf, self.allocator, key);
        var ty: [4]u8 = undefined;
        std.mem.writeInt(u32, &ty, 7, .little); // GGUF_TYPE_BOOL
        try self.kv_buf.appendSlice(self.allocator, &ty);
        try self.kv_buf.append(self.allocator, if (val) 1 else 0);
        self.kv_count += 1;
    }

    fn addF32Tensor(self: *TestGgufBuilder, name: []const u8, dims: []const u64, data: []const f32) !void {
        // Align tensor_data to 32 bytes
        while (self.tensor_data.items.len % 32 != 0) {
            try self.tensor_data.append(self.allocator, 0);
        }
        const offset: u64 = self.tensor_data.items.len;

        try writeStr(&self.tensor_infos, self.allocator, name);
        var nd: [4]u8 = undefined;
        std.mem.writeInt(u32, &nd, @intCast(dims.len), .little);
        try self.tensor_infos.appendSlice(self.allocator, &nd);
        for (dims) |d| {
            var db: [8]u8 = undefined;
            std.mem.writeInt(u64, &db, d, .little);
            try self.tensor_infos.appendSlice(self.allocator, &db);
        }
        var ttype: [4]u8 = undefined;
        std.mem.writeInt(u32, &ttype, 0, .little); // GGML_TYPE_F32
        try self.tensor_infos.appendSlice(self.allocator, &ttype);
        var off_b: [8]u8 = undefined;
        std.mem.writeInt(u64, &off_b, offset, .little);
        try self.tensor_infos.appendSlice(self.allocator, &off_b);

        for (data) |v| {
            var fb: [4]u8 = undefined;
            std.mem.writeInt(u32, &fb, @bitCast(v), .little);
            try self.tensor_data.appendSlice(self.allocator, &fb);
        }
        self.tensor_count += 1;
    }

    fn finish(self: *TestGgufBuilder) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "GGUF");
        var ver: [4]u8 = undefined;
        std.mem.writeInt(u32, &ver, 3, .little);
        try out.appendSlice(self.allocator, &ver);

        var tc: [8]u8 = undefined;
        std.mem.writeInt(u64, &tc, self.tensor_count, .little);
        try out.appendSlice(self.allocator, &tc);

        var kc: [8]u8 = undefined;
        std.mem.writeInt(u64, &kc, self.kv_count, .little);
        try out.appendSlice(self.allocator, &kc);

        try out.appendSlice(self.allocator, self.kv_buf.items);
        try out.appendSlice(self.allocator, self.tensor_infos.items);

        while (out.items.len % 32 != 0) {
            try out.append(self.allocator, 0);
        }
        try out.appendSlice(self.allocator, self.tensor_data.items);
        return out.toOwnedSlice(self.allocator);
    }
};

test "HiggsTtsHParams.fromGguf rejects unsupported architecture" {
    const alloc = std.testing.allocator;
    var b = TestGgufBuilder.init(alloc);
    defer b.deinit();
    try b.addString("general.architecture", "llama");
    const bytes = try b.finish();
    defer alloc.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(alloc, bytes);
    defer g.deinit();

    try std.testing.expectError(error.UnsupportedArchitecture, HiggsTtsHParams.fromGguf(&g));
}

test "HiggsTtsModel synthetic tiny GGUF v3 end-to-end (n_codebooks=2)" {
    const alloc = std.testing.allocator;
    var b = TestGgufBuilder.init(alloc);
    defer b.deinit();

    const n_layers: u32 = 1;
    const hidden: u32 = 8;
    const inter: u32 = 16;
    const n_heads: u32 = 2;
    const n_kv_heads: u32 = 2;
    const head_dim: u32 = 4;
    const vocab_size: u32 = 32;
    const max_pos: u32 = 32;
    const n_codebooks: u32 = 2;
    const codebook_size: u32 = 16;
    const codec_dim: u32 = 8;
    const hop_samples: u32 = 4;
    const sample_rate: u32 = 24000;

    try b.addString("general.architecture", "higgs_tts");
    try b.addU32("higgs_tts.block_count", n_layers);
    try b.addU32("higgs_tts.embedding_length", hidden);
    try b.addU32("higgs_tts.feed_forward_length", inter);
    try b.addU32("higgs_tts.attention.head_count", n_heads);
    try b.addU32("higgs_tts.attention.head_count_kv", n_kv_heads);
    try b.addU32("higgs_tts.attention.key_length", head_dim);
    try b.addU32("higgs_tts.vocab_size", vocab_size);
    try b.addF32("higgs_tts.attention.layer_norm_rms_epsilon", 1e-5);
    try b.addF32("higgs_tts.rope.freq_base", 10000.0);
    try b.addBool("higgs_tts.use_qk_norm", false);
    try b.addU32("higgs_tts.eos_token_id", 31);
    try b.addU32("higgs_tts.context_length", max_pos);
    try b.addU32("higgs_tts.codec.n_codebooks", n_codebooks);
    try b.addU32("higgs_tts.codec.codebook_size", codebook_size);
    try b.addU32("higgs_tts.codec.dim", codec_dim);
    try b.addU32("higgs_tts.codec.hop_samples", hop_samples);
    try b.addU32("higgs_tts.codec.sample_rate", sample_rate);

    // Deterministic non-zero weights
    const makeWeights = struct {
        fn fill(a: std.mem.Allocator, len: usize, seed: f32) ![]f32 {
            const buf = try a.alloc(f32, len);
            for (buf, 0..) |*v, idx| {
                const f: f32 = @floatFromInt((idx % 17) + 1);
                v.* = (f * 0.03 - 0.25) + seed * 0.01;
            }
            return buf;
        }
    }.fill;

    const ones_h = try alloc.alloc(f32, hidden);
    defer alloc.free(ones_h);
    @memset(ones_h, 1.0);

    const emb_w = try makeWeights(alloc, vocab_size * hidden, 1.0);
    defer alloc.free(emb_w);
    try b.addF32Tensor("token_embd.weight", &.{ hidden, vocab_size }, emb_w);
    try b.addF32Tensor("output_norm.weight", &.{hidden}, ones_h);

    const qkv_w = try makeWeights(alloc, hidden * hidden, 2.0);
    defer alloc.free(qkv_w);
    const gate_w = try makeWeights(alloc, inter * hidden, 3.0);
    defer alloc.free(gate_w);
    const down_w = try makeWeights(alloc, hidden * inter, 4.0);
    defer alloc.free(down_w);

    try b.addF32Tensor("blk.0.attn_norm.weight", &.{hidden}, ones_h);
    try b.addF32Tensor("blk.0.attn_q.weight", &.{ hidden, hidden }, qkv_w);
    try b.addF32Tensor("blk.0.attn_k.weight", &.{ hidden, hidden }, qkv_w);
    try b.addF32Tensor("blk.0.attn_v.weight", &.{ hidden, hidden }, qkv_w);
    try b.addF32Tensor("blk.0.attn_output.weight", &.{ hidden, hidden }, qkv_w);
    try b.addF32Tensor("blk.0.ffn_norm.weight", &.{hidden}, ones_h);
    try b.addF32Tensor("blk.0.ffn_gate.weight", &.{ hidden, inter }, gate_w);
    try b.addF32Tensor("blk.0.ffn_up.weight", &.{ hidden, inter }, gate_w);
    try b.addF32Tensor("blk.0.ffn_down.weight", &.{ inter, hidden }, down_w);

    // Per-codebook audio heads
    const ah0 = try makeWeights(alloc, codebook_size * hidden, 5.0);
    defer alloc.free(ah0);
    const ah1 = try makeWeights(alloc, codebook_size * hidden, 6.0);
    defer alloc.free(ah1);
    try b.addF32Tensor("audio_head.0.weight", &.{ hidden, codebook_size }, ah0);
    try b.addF32Tensor("audio_head.1.weight", &.{ hidden, codebook_size }, ah1);

    // RVQ codec weights
    const cb0 = try makeWeights(alloc, codebook_size * codec_dim, 7.0);
    defer alloc.free(cb0);
    const cb1 = try makeWeights(alloc, codebook_size * codec_dim, 8.0);
    defer alloc.free(cb1);
    try b.addF32Tensor("codec.codebook.0.weight", &.{ codec_dim, codebook_size }, cb0);
    try b.addF32Tensor("codec.codebook.1.weight", &.{ codec_dim, codebook_size }, cb1);

    const conv_in_w = try makeWeights(alloc, codec_dim * codec_dim, 9.0);
    defer alloc.free(conv_in_w);
    try b.addF32Tensor("codec.conv_in.weight", &.{ codec_dim, codec_dim }, conv_in_w);

    const conv_out_w = try makeWeights(alloc, codec_dim, 10.0);
    defer alloc.free(conv_out_w);
    try b.addF32Tensor("codec.conv_out.weight", &.{codec_dim}, conv_out_w);

    const bytes = try b.finish();
    defer alloc.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(alloc, bytes);
    defer g.deinit();

    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();

    var model = try HiggsTtsModel.initFromGenericGguf(alloc, threaded.io(), &g, 1);
    defer model.deinit();

    // Parallel RVQ mode
    var res = try model.synthesize(alloc, "Hi", .{ .max_frames = 5, .use_delay_pattern = false });
    defer res.deinit(alloc);

    try std.testing.expectEqual(@as(u32, 24000), res.sample_rate);
    try std.testing.expect(res.codes.len >= n_codebooks);
    try std.testing.expectEqual(@as(usize, 0), res.codes.len % n_codebooks);
    const n_frames = res.codes.len / n_codebooks;
    try std.testing.expectEqual(n_frames * hop_samples, res.pcm.len);
    for (res.pcm) |s| {
        try std.testing.expect(std.math.isFinite(s));
        try std.testing.expect(s >= -1.0 and s <= 1.0);
    }

    // Delay-pattern RVQ mode
    var res_delay = try model.synthesize(alloc, "Hi", .{ .max_frames = 4, .use_delay_pattern = true });
    defer res_delay.deinit(alloc);
    try std.testing.expectEqual(@as(u32, 24000), res_delay.sample_rate);
    try std.testing.expect(res_delay.pcm.len > 0);
    for (res_delay.pcm) |s| {
        try std.testing.expect(std.math.isFinite(s));
        try std.testing.expect(s >= -1.0 and s <= 1.0);
    }
}
