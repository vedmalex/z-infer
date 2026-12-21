//! Pure-Zig Higgs Audio v3 Speech-to-Text Model (GGUF v3).
//!
//! Architecture:
//!   - Whisper-exact Log-Mel frontend (`audio.computeWhisperLogMel`)
//!   - Whisper-style 2x Conv1d frontend:
//!       conv1 (k=3, s=1, pad=1, GELU): [n_mels, T] -> [enc_d_model, T]
//!       conv2 (k=3, s=2, pad=1, GELU): [enc_d_model, T] -> [enc_d_model, T/2]
//!   - Learned positional embeddings (`enc.pos_emb`)
//!   - Bidirectional Audio Transformer encoder (`enc_n_layers`, pre-LN 1e-5, online softmax `fastExp4`)
//!   - Post-LN (`enc.ln_post`) + linear audio projector (`enc.audio_proj`: `enc_d_model -> dec_hidden`)
//!   - Shared `CausalLm` decoder (`src/core/causal_lm.zig`: GQA, optional QK-RMSNorm, NEOX RoPE, SwiGLU, bounded KV-cache)
//!   - GPT-2 byte-level BPE detokenizer (`qwen3_asr.decodeByteLevelBpe`)
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const audio = @import("../core/audio.zig");
const causal_lm = @import("../core/causal_lm.zig");
const conformer = @import("../core/conformer.zig");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const qwen3_asr = @import("qwen3_asr.zig");

const WeightMatrix = conformer.WeightMatrix;
const PackedAct4 = kernels.PackedAct4;

// ============================================================================
// 1. HiggsSttHParams
// ============================================================================

pub const HiggsSttHParams = struct {
    // Audio encoder
    enc_n_layers: u32 = 32,
    enc_d_model: u32 = 1280,
    enc_n_heads: u32 = 20,
    enc_ffn_dim: u32 = 5120,
    enc_num_mel_bins: u32 = 128,

    // Causal LM decoder
    dec_n_layers: u32 = 28,
    dec_hidden: u32 = 3072,
    dec_intermediate: u32 = 8192,
    dec_n_heads: u32 = 24,
    dec_n_kv_heads: u32 = 8,
    dec_head_dim: u32 = 128,
    dec_rms_norm_eps: f32 = 1e-5,
    dec_rope_theta: f32 = 500_000.0,
    dec_vocab_size: u32 = 128256,
    dec_use_qk_norm: bool = false,
    eos_token_id: u32 = 128009,
    max_pos: u32 = 8192,

    pub fn fromGguf(g: *const gguf.GenericGguf) !HiggsSttHParams {
        const arch = g.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "higgs_stt")) {
            return error.UnsupportedArchitecture;
        }

        const hp = HiggsSttHParams{
            .enc_n_layers = g.getU32("stt.higgs_stt.enc_n_layers", 32),
            .enc_d_model = g.getU32("stt.higgs_stt.enc_d_model", 1280),
            .enc_n_heads = g.getU32("stt.higgs_stt.enc_n_heads", 20),
            .enc_ffn_dim = g.getU32("stt.higgs_stt.enc_ffn_dim", 5120),
            .enc_num_mel_bins = g.getU32("stt.higgs_stt.enc_num_mel_bins", 128),
            .dec_n_layers = g.getU32("stt.higgs_stt.dec_n_layers", 28),
            .dec_hidden = g.getU32("stt.higgs_stt.dec_hidden", 3072),
            .dec_intermediate = g.getU32("stt.higgs_stt.dec_intermediate", 8192),
            .dec_n_heads = g.getU32("stt.higgs_stt.dec_n_heads", 24),
            .dec_n_kv_heads = g.getU32("stt.higgs_stt.dec_n_kv_heads", 8),
            .dec_head_dim = g.getU32("stt.higgs_stt.dec_head_dim", 128),
            .dec_rms_norm_eps = g.getF32("stt.higgs_stt.dec_rms_norm_eps", 1e-5),
            .dec_rope_theta = g.getF32("stt.higgs_stt.dec_rope_theta", 500_000.0),
            .dec_vocab_size = g.getU32("stt.higgs_stt.dec_vocab_size", 128256),
            .dec_use_qk_norm = g.getU32("stt.higgs_stt.dec_use_qk_norm", 0) != 0,
            .eos_token_id = g.getU32("stt.higgs_stt.eos_token_id", 128009),
            .max_pos = g.getU32("stt.higgs_stt.max_pos", 8192),
        };

        if (hp.enc_n_layers == 0 or hp.enc_d_model == 0 or hp.enc_n_heads == 0 or
            hp.enc_ffn_dim == 0 or hp.enc_num_mel_bins == 0)
        {
            return error.InvalidHParams;
        }
        if (hp.enc_d_model % hp.enc_n_heads != 0) return error.InvalidHParams;

        if (hp.dec_n_layers == 0 or hp.dec_hidden == 0 or hp.dec_intermediate == 0 or
            hp.dec_n_heads == 0 or hp.dec_n_kv_heads == 0 or hp.dec_head_dim == 0 or
            hp.dec_vocab_size == 0 or hp.max_pos == 0)
        {
            return error.InvalidHParams;
        }
        if (hp.dec_head_dim % 2 != 0) return error.InvalidHParams;
        if (hp.dec_n_heads % hp.dec_n_kv_heads != 0) return error.InvalidHParams;

        return hp;
    }
};

// ============================================================================
// 2. Encoder & Decoder Weight Containers
// ============================================================================

const EncLayerWeights = struct {
    attn_ln_w: []f32,
    attn_ln_b: []f32,
    attn_q: WeightMatrix,
    attn_q_b: ?[]f32,
    attn_k: WeightMatrix,
    attn_k_b: ?[]f32,
    attn_v: WeightMatrix,
    attn_v_b: ?[]f32,
    attn_out: WeightMatrix,
    attn_out_b: ?[]f32,
    ffn_ln_w: []f32,
    ffn_ln_b: []f32,
    fc1: WeightMatrix,
    fc1_b: ?[]f32,
    fc2: WeightMatrix,
    fc2_b: ?[]f32,
};

const AudioEncoderWeights = struct {
    conv1_w: []f32, // [enc_d_model, enc_num_mel_bins, 3]
    conv1_b: ?[]f32, // [enc_d_model]
    conv2_w: []f32, // [enc_d_model, enc_d_model, 3]
    conv2_b: ?[]f32, // [enc_d_model]
    pos_emb: []f32, // [pos_emb_len, enc_d_model]
    pos_emb_len: usize,
    layers: []EncLayerWeights,
    ln_post_w: []f32,
    ln_post_b: []f32,
    audio_proj: WeightMatrix, // [dec_hidden, enc_d_model]
    audio_proj_b: ?[]f32, // [dec_hidden]
};

const OwnedDecoderWeights = struct {
    layers: []causal_lm.LayerWeights,
    final_norm: []f32,
    token_embd: WeightMatrix,
    lm_head: WeightMatrix,
    use_qk_norm: bool,
    tie_word_embeddings: bool,
    owned_f32: std.ArrayList([]f32),

    fn deinit(self: *OwnedDecoderWeights, allocator: std.mem.Allocator) void {
        for (self.owned_f32.items) |buf| allocator.free(buf);
        self.owned_f32.deinit(allocator);
        allocator.free(self.layers);
        allocator.free(self.final_norm);
    }
};

// ============================================================================
// 3. Transcribe Options & Result
// ============================================================================

pub const TranscribeOptions = struct {
    max_new_tokens: usize = 512,
    max_chunk_secs: f32 = 30.0,
};

pub const TranscribeResult = struct {
    text: []u8,
    tokens: []u32,

    pub fn deinit(self: *TranscribeResult, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.tokens);
        self.text = &.{};
        self.tokens = &.{};
    }
};

// ============================================================================
// 4. HiggsSttModel
// ============================================================================

pub const HiggsSttModel = struct {
    allocator: std.mem.Allocator,
    owned_gguf: ?gguf.GenericGguf,
    vocab: []const []const u8,
    hp: HiggsSttHParams,
    mel_filters: []f32,
    enc: AudioEncoderWeights,
    enc_owned_f32: std.ArrayList([]f32),
    dec: OwnedDecoderWeights,
    pool: ?*kernels.ThreadPool,

    pub fn initFromGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !HiggsSttModel {
        var g = try gguf.GenericGguf.open(allocator, io, path);
        errdefer g.deinit();
        var model = try initFromGenericGguf(allocator, io, &g, n_threads);
        model.owned_gguf = g;
        return model;
    }

    /// Initialize from an already-opened `GenericGguf` (borrows `g`; caller
    /// retains ownership of `g` and must keep it alive for the lifetime of
    /// `HiggsSttModel`).
    pub fn initFromGenericGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        g: *const gguf.GenericGguf,
        n_threads: usize,
    ) !HiggsSttModel {
        const hp = try HiggsSttHParams.fromGguf(g);

        const mel_filters = try audio.buildMelFilterbank(
            allocator,
            16000,
            400,
            hp.enc_num_mel_bins,
            0.0,
            8000.0,
            false,
        );
        errdefer allocator.free(mel_filters);

        var enc_owned_f32: std.ArrayList([]f32) = .empty;
        errdefer {
            for (enc_owned_f32.items) |buf| allocator.free(buf);
            enc_owned_f32.deinit(allocator);
        }

        const enc = try loadEncoderWeights(allocator, g, hp, &enc_owned_f32);
        errdefer allocator.free(enc.layers);

        var dec = try loadDecoderWeights(allocator, g, hp);
        errdefer dec.deinit(allocator);

        var pool: ?*kernels.ThreadPool = null;
        if (n_threads > 1) {
            const p = try allocator.create(kernels.ThreadPool);
            errdefer allocator.destroy(p);
            try p.init(io, n_threads);
            pool = p;
        }

        return .{
            .allocator = allocator,
            .owned_gguf = null,
            .vocab = g.tokens,
            .hp = hp,
            .mel_filters = mel_filters,
            .enc = enc,
            .enc_owned_f32 = enc_owned_f32,
            .dec = dec,
            .pool = pool,
        };
    }

    pub fn deinit(self: *HiggsSttModel) void {
        if (self.pool) |p| {
            p.deinit();
            self.allocator.destroy(p);
            self.pool = null;
        }
        self.dec.deinit(self.allocator);
        for (self.enc_owned_f32.items) |buf| self.allocator.free(buf);
        self.enc_owned_f32.deinit(self.allocator);
        self.allocator.free(self.enc.layers);
        self.allocator.free(self.mel_filters);
        if (self.owned_gguf) |*g| {
            g.deinit();
            self.owned_gguf = null;
        }
    }

    /// Encode 16 kHz mono PCM into audio embeddings `[n_audio_tokens, dec_hidden]`.
    /// Caller owns the returned `embs` slice.
    pub fn encodeAudio(
        self: *const HiggsSttModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
    ) !struct { embs: []f32, n_tokens: usize } {
        const n_mels: usize = self.hp.enc_num_mel_bins;
        const d_model: usize = self.hp.enc_d_model;
        const ffn_dim: usize = self.hp.enc_ffn_dim;
        const dec_hidden: usize = self.hp.dec_hidden;

        var mel = try audio.computeWhisperLogMel(allocator, pcm_16k, self.mel_filters, n_mels);
        defer mel.deinit(allocator);

        // Actual audio frames (clamped to >= 2 so stride-2 conv2 yields >= 1 token)
        const raw_frames: usize = @max(2, (pcm_16k.len + 159) / 160);
        const t0: usize = @min(mel.n_len, raw_frames);

        // Slice mel-major [n_mels, t0]
        const mel_in = try allocator.alloc(f32, n_mels * t0);
        defer allocator.free(mel_in);
        for (0..n_mels) |m| {
            @memcpy(mel_in[m * t0 ..][0..t0], mel.data[m * mel.n_len ..][0..t0]);
        }

        // conv1 (k=3, s=1, pad=1, GELU): [n_mels, t0] -> [d_model, t0]
        const c1_out = try allocator.alloc(f32, d_model * t0);
        defer allocator.free(c1_out);
        conv1dK3Gelu(c1_out, mel_in, self.enc.conv1_w, self.enc.conv1_b, n_mels, d_model, t0, 1);

        // conv2 (k=3, s=2, pad=1, GELU): [d_model, t0] -> [d_model, t1]
        const t1: usize = (t0 + 1) / 2;
        if (t1 > self.enc.pos_emb_len) return error.ContextExceeded;

        const c2_out = try allocator.alloc(f32, d_model * t1);
        defer allocator.free(c2_out);
        conv1dK3Gelu(c2_out, c1_out, self.enc.conv2_w, self.enc.conv2_b, d_model, d_model, t0, 2);

        // Transpose [d_model, t1] -> [t1, d_model] + add enc.pos_emb
        const x = try allocator.alloc(f32, t1 * d_model);
        defer allocator.free(x);
        for (0..t1) |t| {
            const dst_row = x[t * d_model ..][0..d_model];
            const pos_row = self.enc.pos_emb[t * d_model ..][0..d_model];
            for (0..d_model) |c| {
                dst_row[c] = c2_out[c * t1 + t] + pos_row[c];
            }
        }

        // Scratch buffers for bidirectional Transformer encoder
        const norm = try allocator.alloc(f32, t1 * d_model);
        defer allocator.free(norm);
        const q_buf = try allocator.alloc(f32, t1 * d_model);
        defer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, t1 * d_model);
        defer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, t1 * d_model);
        defer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, t1 * d_model);
        defer allocator.free(attn_out);
        const proj_out = try allocator.alloc(f32, t1 * d_model);
        defer allocator.free(proj_out);
        const ffn_mid = try allocator.alloc(f32, t1 * ffn_dim);
        defer allocator.free(ffn_mid);

        const max_in_dim = @max(d_model, ffn_dim);
        const n_chunks = (t1 + 3) / 4;
        const n_packed = n_chunks * (max_in_dim / 32);
        const packed_act: []PackedAct4 = if (n_packed > 0) try allocator.alloc(PackedAct4, n_packed) else &.{};
        defer if (packed_act.len > 0) allocator.free(packed_act);

        if (self.pool) |p| p.beginBurst();
        defer if (self.pool) |p| p.endBurst();

        for (self.enc.layers) |layer| {
            // Pre-LN (1e-5)
            for (0..t1) |t| {
                kernels.layerNorm(
                    norm[t * d_model ..][0..d_model],
                    x[t * d_model ..][0..d_model],
                    layer.attn_ln_w,
                    layer.attn_ln_b,
                    1e-5,
                );
            }

            // Q / K / V projections
            const qkv_packed = maybePackEnc(
                packed_act,
                norm,
                t1,
                d_model,
                layer.attn_q.needsPacked() or layer.attn_k.needsPacked() or layer.attn_v.needsPacked(),
            );
            layer.attn_q.matMul(self.pool, q_buf, norm, qkv_packed, t1, layer.attn_q_b);
            layer.attn_k.matMul(self.pool, k_buf, norm, qkv_packed, t1, layer.attn_k_b);
            layer.attn_v.matMul(self.pool, v_buf, norm, qkv_packed, t1, layer.attn_v_b);

            // Bidirectional online softmax attention (fastExp4)
            self.bidirAttention(t1, q_buf, k_buf, v_buf, attn_out);

            // Output projection + residual
            const o_packed = maybePackEnc(packed_act, attn_out, t1, d_model, layer.attn_out.needsPacked());
            layer.attn_out.matMul(self.pool, proj_out, attn_out, o_packed, t1, layer.attn_out_b);
            addInPlace(x, proj_out);

            // Pre-FFN LN (1e-5)
            for (0..t1) |t| {
                kernels.layerNorm(
                    norm[t * d_model ..][0..d_model],
                    x[t * d_model ..][0..d_model],
                    layer.ffn_ln_w,
                    layer.ffn_ln_b,
                    1e-5,
                );
            }

            // fc1 + GELU + fc2 + residual
            const fc1_packed = maybePackEnc(packed_act, norm, t1, d_model, layer.fc1.needsPacked());
            layer.fc1.matMul(self.pool, ffn_mid, norm, fc1_packed, t1, layer.fc1_b);
            kernels.geluExactInPlace(ffn_mid);

            const fc2_packed = maybePackEnc(packed_act, ffn_mid, t1, ffn_dim, layer.fc2.needsPacked());
            layer.fc2.matMul(self.pool, proj_out, ffn_mid, fc2_packed, t1, layer.fc2_b);
            addInPlace(x, proj_out);
        }

        // enc.ln_post -> audio_proj (enc_d_model -> dec_hidden)
        for (0..t1) |t| {
            kernels.layerNorm(
                norm[t * d_model ..][0..d_model],
                x[t * d_model ..][0..d_model],
                self.enc.ln_post_w,
                self.enc.ln_post_b,
                1e-5,
            );
        }

        const audio_embs = try allocator.alloc(f32, t1 * dec_hidden);
        errdefer allocator.free(audio_embs);
        const proj_packed = maybePackEnc(packed_act, norm, t1, d_model, self.enc.audio_proj.needsPacked());
        self.enc.audio_proj.matMul(self.pool, audio_embs, norm, proj_packed, t1, self.enc.audio_proj_b);

        return .{ .embs = audio_embs, .n_tokens = t1 };
    }

    /// Transcribe 16 kHz mono PCM audio using 30s chunking and bounded KV-cache
    /// greedy autoregressive decoding via `CausalLm`.
    pub fn transcribe(
        self: *const HiggsSttModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        opts: TranscribeOptions,
    ) !TranscribeResult {
        if (pcm_16k.len == 0) {
            return .{
                .text = try allocator.alloc(u8, 0),
                .tokens = try allocator.alloc(u32, 0),
            };
        }

        const chunk_secs: f32 = if (opts.max_chunk_secs > 0.0) opts.max_chunk_secs else 30.0;
        const max_chunk_samples: usize = @max(1, @as(usize, @intFromFloat(chunk_secs * 16000.0)));
        const max_new_tokens: usize = if (opts.max_new_tokens > 0) opts.max_new_tokens else 512;

        var all_tokens: std.ArrayList(u32) = .empty;
        errdefer all_tokens.deinit(allocator);

        var offset: usize = 0;
        while (offset < pcm_16k.len) {
            const end = @min(pcm_16k.len, offset + max_chunk_samples);
            try self.transcribeChunk(allocator, pcm_16k[offset..end], max_new_tokens, &all_tokens);
            offset = end;
        }

        const special = qwen3_asr.SpecialTokenFilter{
            .eos_token_id = self.hp.eos_token_id,
            .im_start_id = self.hp.eos_token_id,
            .im_end_id = self.hp.eos_token_id,
            .audio_start_id = self.hp.eos_token_id,
            .audio_end_id = self.hp.eos_token_id,
            .audio_token_id = self.hp.eos_token_id,
        };
        const text = try qwen3_asr.decodeByteLevelBpe(
            allocator,
            self.vocab,
            all_tokens.items,
            special,
        );
        errdefer allocator.free(text);

        return .{
            .text = text,
            .tokens = try all_tokens.toOwnedSlice(allocator),
        };
    }

    fn transcribeChunk(
        self: *const HiggsSttModel,
        allocator: std.mem.Allocator,
        chunk_pcm: []const f32,
        max_new_tokens: usize,
        out_tokens: *std.ArrayList(u32),
    ) !void {
        const enc_res = try self.encodeAudio(allocator, chunk_pcm);
        defer allocator.free(enc_res.embs);

        const n_audio = enc_res.n_tokens;
        const hidden_dim: usize = self.hp.dec_hidden;

        const effective_max_seq = @min(@as(usize, self.hp.max_pos), n_audio + max_new_tokens);
        if (effective_max_seq < n_audio) return error.ContextExceeded;

        const lm_cfg = causal_lm.CausalLmConfig{
            .n_layers = self.hp.dec_n_layers,
            .hidden_dim = hidden_dim,
            .intermediate_dim = self.hp.dec_intermediate,
            .n_heads = self.hp.dec_n_heads,
            .n_kv_heads = self.hp.dec_n_kv_heads,
            .head_dim = self.hp.dec_head_dim,
            .vocab_size = self.hp.dec_vocab_size,
            .max_seq_len = effective_max_seq,
            .rms_norm_eps = self.hp.dec_rms_norm_eps,
            .rope_theta = self.hp.dec_rope_theta,
            .use_qk_norm = self.dec.use_qk_norm,
            .tie_word_embeddings = self.dec.tie_word_embeddings,
        };

        var lm = try causal_lm.CausalLm.init(
            allocator,
            lm_cfg,
            self.dec.layers,
            self.dec.final_norm,
            self.dec.token_embd,
            self.dec.lm_head,
            self.pool,
        );
        defer lm.deinit();

        // Inject projected audio embeddings directly via prefill
        var logits = try lm.prefill(enc_res.embs, n_audio);

        const next_emb = try allocator.alloc(f32, hidden_dim);
        defer allocator.free(next_emb);

        const max_gen = @min(max_new_tokens, effective_max_seq - n_audio);
        for (0..max_gen) |step| {
            const next_tok = causal_lm.argmax(logits);
            if (next_tok == self.hp.eos_token_id) break;
            try out_tokens.append(allocator, next_tok);

            if (step + 1 < max_gen) {
                lm.embedToken(next_tok, next_emb);
                logits = try lm.decodeStep(next_emb);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Bidirectional Multi-Head Attention (online softmax + fastExp4)
    // ------------------------------------------------------------------------

    fn bidirAttention(
        self: *const HiggsSttModel,
        t_len: usize,
        q_buf: []const f32,
        k_buf: []const f32,
        v_buf: []const f32,
        attn_out: []f32,
    ) void {
        const n_heads: usize = self.hp.enc_n_heads;
        const head_dim: usize = self.hp.enc_d_model / n_heads;
        const total_tasks = t_len * n_heads;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        if (self.pool) |p| {
            if (p.n_workers > 0 and total_tasks > 1) {
                var ctx = BidirAttnCtx{
                    .t_len = t_len,
                    .n_heads = n_heads,
                    .d_model = self.hp.enc_d_model,
                    .head_dim = head_dim,
                    .scale = scale,
                    .q_buf = q_buf,
                    .k_buf = k_buf,
                    .v_buf = v_buf,
                    .attn_out = attn_out,
                    .total_tasks = total_tasks,
                    .next_task = .init(0),
                };
                p.dispatch(bidirAttnWorker, @ptrCast(&ctx));
                return;
            }
        }

        for (0..total_tasks) |task_idx| {
            const t = task_idx / n_heads;
            const h = task_idx % n_heads;
            bidirAttnHead(t_len, self.hp.enc_d_model, head_dim, t, h, scale, q_buf, k_buf, v_buf, attn_out);
        }
    }

    const BidirAttnCtx = struct {
        t_len: usize,
        n_heads: usize,
        d_model: usize,
        head_dim: usize,
        scale: f32,
        q_buf: []const f32,
        k_buf: []const f32,
        v_buf: []const f32,
        attn_out: []f32,
        total_tasks: usize,
        next_task: std.atomic.Value(usize),
    };

    fn bidirAttnWorker(raw_ctx: *const anyopaque, _: usize, _: usize) void {
        const ctx: *BidirAttnCtx = @ptrCast(@alignCast(@constCast(raw_ctx)));
        while (true) {
            const task_idx = ctx.next_task.fetchAdd(1, .monotonic);
            if (task_idx >= ctx.total_tasks) break;
            const t = task_idx / ctx.n_heads;
            const h = task_idx % ctx.n_heads;
            bidirAttnHead(
                ctx.t_len,
                ctx.d_model,
                ctx.head_dim,
                t,
                h,
                ctx.scale,
                ctx.q_buf,
                ctx.k_buf,
                ctx.v_buf,
                ctx.attn_out,
            );
        }
    }

    fn bidirAttnHead(
        t_len: usize,
        d_model: usize,
        head_dim: usize,
        t: usize,
        h: usize,
        scale: f32,
        q_buf: []const f32,
        k_buf: []const f32,
        v_buf: []const f32,
        attn_out: []f32,
    ) void {
        const h_off = h * head_dim;
        const q_vec = q_buf[t * d_model + h_off ..][0..head_dim];
        const out_vec = attn_out[t * d_model + h_off ..][0..head_dim];

        @memset(out_vec, 0.0);
        var m: f32 = -std.math.inf(f32);
        var l_sum: f32 = 0.0;

        var k_pos: usize = 0;
        while (k_pos + 4 <= t_len) : (k_pos += 4) {
            const s0 = kernels.dotF32(q_vec, k_buf[k_pos * d_model + h_off ..][0..head_dim]) * scale;
            const s1 = kernels.dotF32(q_vec, k_buf[(k_pos + 1) * d_model + h_off ..][0..head_dim]) * scale;
            const s2 = kernels.dotF32(q_vec, k_buf[(k_pos + 2) * d_model + h_off ..][0..head_dim]) * scale;
            const s3 = kernels.dotF32(q_vec, k_buf[(k_pos + 3) * d_model + h_off ..][0..head_dim]) * scale;

            const m_chunk = @max(@max(s0, s1), @max(s2, s3));
            const m_new = @max(m, m_chunk);
            if (m > -std.math.inf(f32)) {
                const alpha = fastExpScalar(m - m_new);
                scaleInPlace(out_vec, alpha);
                l_sum *= alpha;
            }

            const p4: [4]f32 = kernels.fastExp4(.{ s0 - m_new, s1 - m_new, s2 - m_new, s3 - m_new });
            l_sum += (p4[0] + p4[1]) + (p4[2] + p4[3]);
            kernels.axpyF32(out_vec, v_buf[k_pos * d_model + h_off ..][0..head_dim], p4[0]);
            kernels.axpyF32(out_vec, v_buf[(k_pos + 1) * d_model + h_off ..][0..head_dim], p4[1]);
            kernels.axpyF32(out_vec, v_buf[(k_pos + 2) * d_model + h_off ..][0..head_dim], p4[2]);
            kernels.axpyF32(out_vec, v_buf[(k_pos + 3) * d_model + h_off ..][0..head_dim], p4[3]);
            m = m_new;
        }

        if (k_pos < t_len) {
            const rem = t_len - k_pos;
            var s_arr: [4]f32 = .{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
            var m_chunk: f32 = -std.math.inf(f32);
            for (0..rem) |j| {
                const s = kernels.dotF32(q_vec, k_buf[(k_pos + j) * d_model + h_off ..][0..head_dim]) * scale;
                s_arr[j] = s;
                if (s > m_chunk) m_chunk = s;
            }
            const m_new = @max(m, m_chunk);
            if (m > -std.math.inf(f32)) {
                const alpha = fastExpScalar(m - m_new);
                scaleInPlace(out_vec, alpha);
                l_sum *= alpha;
            }
            var diff: [4]f32 = .{ -88.0, -88.0, -88.0, -88.0 };
            for (0..rem) |j| diff[j] = s_arr[j] - m_new;
            const p4: [4]f32 = kernels.fastExp4(diff);
            for (0..rem) |j| {
                l_sum += p4[j];
                kernels.axpyF32(out_vec, v_buf[(k_pos + j) * d_model + h_off ..][0..head_dim], p4[j]);
            }
        }

        const inv_l: f32 = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
        scaleInPlace(out_vec, inv_l);
    }
};

// ============================================================================
// 5. GGUF Weight Loaders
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

fn loadEncoderWeights(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    hp: HiggsSttHParams,
    owned: *std.ArrayList([]f32),
) !AudioEncoderWeights {
    const n_mels: usize = hp.enc_num_mel_bins;
    const d_model: usize = hp.enc_d_model;
    const ffn_dim: usize = hp.enc_ffn_dim;
    const dec_hidden: usize = hp.dec_hidden;

    const conv1_w = try loadF32Owned(allocator, g, "enc.conv1.weight", d_model * n_mels * 3, owned);
    const conv1_b = try loadOptionalF32Owned(allocator, g, "enc.conv1.bias", d_model, owned);
    const conv2_w = try loadF32Owned(allocator, g, "enc.conv2.weight", d_model * d_model * 3, owned);
    const conv2_b = try loadOptionalF32Owned(allocator, g, "enc.conv2.bias", d_model, owned);

    const pos_tv = try g.requireTensor("enc.pos_emb");
    const pos_emb = try pos_tv.copyToF32(allocator);
    errdefer allocator.free(pos_emb);
    if (pos_emb.len == 0 or pos_emb.len % d_model != 0) return error.InvalidShape;
    const pos_emb_len = pos_emb.len / d_model;
    try owned.append(allocator, pos_emb);

    const layers = try allocator.alloc(EncLayerWeights, hp.enc_n_layers);
    errdefer allocator.free(layers);

    var name_buf: [128]u8 = undefined;
    for (0..hp.enc_n_layers) |i| {
        const attn_ln_w = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_ln.weight", .{i}) catch unreachable, d_model, owned);
        const attn_ln_b = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_ln.bias", .{i}) catch unreachable, d_model, owned);
        const attn_q = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_q.weight", .{i}) catch unreachable, d_model, d_model);
        const attn_q_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_q.bias", .{i}) catch unreachable, d_model, owned);
        const attn_k = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_k.weight", .{i}) catch unreachable, d_model, d_model);
        const attn_k_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_k.bias", .{i}) catch unreachable, d_model, owned);
        const attn_v = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_v.weight", .{i}) catch unreachable, d_model, d_model);
        const attn_v_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_v.bias", .{i}) catch unreachable, d_model, owned);
        const attn_out = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_out.weight", .{i}) catch unreachable, d_model, d_model);
        const attn_out_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.attn_out.bias", .{i}) catch unreachable, d_model, owned);
        const ffn_ln_w = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.ffn_ln.weight", .{i}) catch unreachable, d_model, owned);
        const ffn_ln_b = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.ffn_ln.bias", .{i}) catch unreachable, d_model, owned);
        const fc1 = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.fc1.weight", .{i}) catch unreachable, ffn_dim, d_model);
        const fc1_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.fc1.bias", .{i}) catch unreachable, ffn_dim, owned);
        const fc2 = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.fc2.weight", .{i}) catch unreachable, d_model, ffn_dim);
        const fc2_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.layers.{d}.fc2.bias", .{i}) catch unreachable, d_model, owned);

        layers[i] = .{
            .attn_ln_w = attn_ln_w,
            .attn_ln_b = attn_ln_b,
            .attn_q = attn_q,
            .attn_q_b = attn_q_b,
            .attn_k = attn_k,
            .attn_k_b = attn_k_b,
            .attn_v = attn_v,
            .attn_v_b = attn_v_b,
            .attn_out = attn_out,
            .attn_out_b = attn_out_b,
            .ffn_ln_w = ffn_ln_w,
            .ffn_ln_b = ffn_ln_b,
            .fc1 = fc1,
            .fc1_b = fc1_b,
            .fc2 = fc2,
            .fc2_b = fc2_b,
        };
    }

    const ln_post_w = try loadF32Owned(allocator, g, "enc.ln_post.weight", d_model, owned);
    const ln_post_b = try loadF32Owned(allocator, g, "enc.ln_post.bias", d_model, owned);
    const audio_proj = try loadMatrix(g, "enc.audio_proj.weight", dec_hidden, d_model);
    const audio_proj_b = try loadOptionalF32Owned(allocator, g, "enc.audio_proj.bias", dec_hidden, owned);

    return .{
        .conv1_w = conv1_w,
        .conv1_b = conv1_b,
        .conv2_w = conv2_w,
        .conv2_b = conv2_b,
        .pos_emb = pos_emb,
        .pos_emb_len = pos_emb_len,
        .layers = layers,
        .ln_post_w = ln_post_w,
        .ln_post_b = ln_post_b,
        .audio_proj = audio_proj,
        .audio_proj_b = audio_proj_b,
    };
}

fn loadDecoderWeights(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    hp: HiggsSttHParams,
) !OwnedDecoderWeights {
    const hidden: usize = hp.dec_hidden;
    const inter: usize = hp.dec_intermediate;
    const q_dim: usize = @as(usize, hp.dec_n_heads) * @as(usize, hp.dec_head_dim);
    const kv_dim: usize = @as(usize, hp.dec_n_kv_heads) * @as(usize, hp.dec_head_dim);
    const head_dim: usize = hp.dec_head_dim;
    const vocab: usize = hp.dec_vocab_size;

    var owned_f32: std.ArrayList([]f32) = .empty;
    errdefer {
        for (owned_f32.items) |buf| allocator.free(buf);
        owned_f32.deinit(allocator);
    }

    const token_embd = try loadMatrix(g, "dec.token_embd.weight", vocab, hidden);
    const has_lm_head = g.getTensor("dec.lm_head.weight") != null;
    const lm_head = if (has_lm_head)
        try loadMatrix(g, "dec.lm_head.weight", vocab, hidden)
    else
        token_embd;

    const final_norm_tv = try g.requireTensor("dec.output_norm.weight");
    const final_norm = try final_norm_tv.copyToF32(allocator);
    errdefer allocator.free(final_norm);
    if (final_norm.len != hidden) return error.InvalidShape;

    const layers = try allocator.alloc(causal_lm.LayerWeights, hp.dec_n_layers);
    errdefer allocator.free(layers);

    var use_qk_norm = hp.dec_use_qk_norm;
    var name_buf: [128]u8 = undefined;
    for (0..hp.dec_n_layers) |i| {
        const input_norm = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.input_norm.weight", .{i}) catch unreachable, hidden, &owned_f32);
        const q_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.q_proj.weight", .{i}) catch unreachable, q_dim, hidden);
        const k_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.k_proj.weight", .{i}) catch unreachable, kv_dim, hidden);
        const v_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.v_proj.weight", .{i}) catch unreachable, kv_dim, hidden);
        const o_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.o_proj.weight", .{i}) catch unreachable, hidden, q_dim);

        const q_norm = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.q_norm.weight", .{i}) catch unreachable, head_dim, &owned_f32);
        const k_norm = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.k_norm.weight", .{i}) catch unreachable, head_dim, &owned_f32);
        if (i == 0 and (q_norm != null and k_norm != null)) {
            use_qk_norm = true;
        }
        if (use_qk_norm and (q_norm == null or k_norm == null)) {
            return error.MissingTensor;
        }

        const post_attn_norm = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.post_attn_norm.weight", .{i}) catch unreachable, hidden, &owned_f32);
        const gate_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.gate_proj.weight", .{i}) catch unreachable, inter, hidden);
        const up_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.up_proj.weight", .{i}) catch unreachable, inter, hidden);
        const down_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.layers.{d}.down_proj.weight", .{i}) catch unreachable, hidden, inter);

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

    return .{
        .layers = layers,
        .final_norm = final_norm,
        .token_embd = token_embd,
        .lm_head = lm_head,
        .use_qk_norm = use_qk_norm,
        .tie_word_embeddings = !has_lm_head,
        .owned_f32 = owned_f32,
    };
}

// ============================================================================
// 6. Internal SIMD Helpers & Conv1d
// ============================================================================

/// 1D convolution with kernel_size=3, padding=1, stride in {1, 2}, optional bias,
/// followed by exact GELU in-place.
/// Layout: `input` is `[c_in, t_in]`, `weight` is `[c_out, c_in, 3]`, `out` is `[c_out, t_out]`.
fn conv1dK3Gelu(
    out: []f32,
    input: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    c_in: usize,
    c_out: usize,
    t_in: usize,
    stride: usize,
) void {
    const t_out = (t_in + stride - 1) / stride;
    for (0..c_out) |oc| {
        const dst = out[oc * t_out ..][0..t_out];
        const b_val: f32 = if (bias) |b| b[oc] else 0.0;
        @memset(dst, b_val);

        const w_oc = weight[oc * c_in * 3 ..][0 .. c_in * 3];
        for (0..c_in) |ic| {
            const src = input[ic * t_in ..][0..t_in];
            const w0 = w_oc[ic * 3 + 0];
            const w1 = w_oc[ic * 3 + 1];
            const w2 = w_oc[ic * 3 + 2];

            for (0..t_out) |ot| {
                const center = ot * stride;
                var acc: f32 = src[center] * w1;
                if (center > 0) acc += src[center - 1] * w0;
                if (center + 1 < t_in) acc += src[center + 1] * w2;
                dst[ot] += acc;
            }
        }
    }
    kernels.geluExactInPlace(out);
}

inline fn fastExpScalar(x: f32) f32 {
    const v: [4]f32 = kernels.fastExp4(.{ x, 0.0, 0.0, 0.0 });
    return v[0];
}

fn maybePackEnc(
    packed_act: []PackedAct4,
    x: []const f32,
    n_tokens: usize,
    in_dim: usize,
    needed: bool,
) ?[]const PackedAct4 {
    if (!needed or in_dim % 32 != 0 or packed_act.len == 0) return null;
    const n_chunks = (n_tokens + 3) / 4;
    const n_blocks = in_dim / 32;
    const count = n_chunks * n_blocks;
    kernels.quantizeMatrixPacked4(x.ptr, packed_act.ptr, n_tokens, in_dim);
    return packed_act[0..count];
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

fn scaleInPlace(dst: []f32, s: f32) void {
    const V8 = @Vector(8, f32);
    const sv: V8 = @splat(s);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const v: V8 = dst[i..][0..8].*;
        dst[i..][0..8].* = v * sv;
    }
    while (i < dst.len) : (i += 1) dst[i] *= s;
}

// ============================================================================
// 7. Unit Tests
// ============================================================================

fn appendU32(list: *std.ArrayList(u8), alloc: std.mem.Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(alloc, &b);
}

fn appendU64(list: *std.ArrayList(u8), alloc: std.mem.Allocator, v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try list.appendSlice(alloc, &b);
}

fn appendF32(list: *std.ArrayList(u8), alloc: std.mem.Allocator, v: f32) !void {
    try appendU32(list, alloc, @bitCast(v));
}

fn appendStr(list: *std.ArrayList(u8), alloc: std.mem.Allocator, s: []const u8) !void {
    try appendU64(list, alloc, s.len);
    try list.appendSlice(alloc, s);
}

fn appendKvStr(list: *std.ArrayList(u8), alloc: std.mem.Allocator, key: []const u8, val: []const u8) !void {
    try appendStr(list, alloc, key);
    try appendU32(list, alloc, 8); // STRING
    try appendStr(list, alloc, val);
}

fn appendKvU32(list: *std.ArrayList(u8), alloc: std.mem.Allocator, key: []const u8, val: u32) !void {
    try appendStr(list, alloc, key);
    try appendU32(list, alloc, 4); // UINT32
    try appendU32(list, alloc, val);
}

fn appendKvF32(list: *std.ArrayList(u8), alloc: std.mem.Allocator, key: []const u8, val: f32) !void {
    try appendStr(list, alloc, key);
    try appendU32(list, alloc, 6); // FLOAT32
    try appendF32(list, alloc, val);
}

fn appendKvStrArray(list: *std.ArrayList(u8), alloc: std.mem.Allocator, key: []const u8, items: []const []const u8) !void {
    try appendStr(list, alloc, key);
    try appendU32(list, alloc, 9); // ARRAY
    try appendU32(list, alloc, 8); // element type = STRING
    try appendU64(list, alloc, items.len);
    for (items) |s| try appendStr(list, alloc, s);
}

test "HiggsSttHParams.fromGguf rejects wrong architecture" {
    const alloc = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);

    try buf.appendSlice(alloc, "GGUF");
    try appendU32(&buf, alloc, 3);
    try appendU64(&buf, alloc, 0);
    try appendU64(&buf, alloc, 1);
    try appendKvStr(&buf, alloc, "general.architecture", "qwen3_asr");

    const aligned = std.mem.alignForward(usize, buf.items.len, 32);
    while (buf.items.len < aligned) try buf.append(alloc, 0);

    var g = try gguf.GenericGguf.initFromBytes(alloc, buf.items);
    defer g.deinit();

    try std.testing.expectError(error.UnsupportedArchitecture, HiggsSttHParams.fromGguf(&g));
}

fn buildTinyHiggsSttGguf(alloc: std.mem.Allocator) ![]u8 {
    const enc_n_layers: u32 = 1;
    const enc_d_model: u32 = 16;
    const enc_n_heads: u32 = 2;
    const enc_ffn_dim: u32 = 32;
    const enc_num_mel_bins: u32 = 8;
    const enc_pos_len: u32 = 64;

    const dec_n_layers: u32 = 1;
    const dec_hidden: u32 = 16;
    const dec_inter: u32 = 32;
    const dec_n_heads: u32 = 2;
    const dec_n_kv_heads: u32 = 1;
    const dec_head_dim: u32 = 8;
    const dec_vocab: u32 = 32;
    const max_pos: u32 = 256;

    const TensorSpec = struct {
        name: []const u8,
        dims: [4]u64,
        n_dims: u32,
        n_elems: usize,
        fill_one: bool,
    };

    const specs = [_]TensorSpec{
        // Encoder conv1, conv2, pos_emb
        .{ .name = "enc.conv1.weight", .dims = .{ 3, enc_num_mel_bins, enc_d_model, 1 }, .n_dims = 3, .n_elems = enc_d_model * enc_num_mel_bins * 3, .fill_one = false },
        .{ .name = "enc.conv1.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.conv2.weight", .dims = .{ 3, enc_d_model, enc_d_model, 1 }, .n_dims = 3, .n_elems = enc_d_model * enc_d_model * 3, .fill_one = false },
        .{ .name = "enc.conv2.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.pos_emb", .dims = .{ enc_d_model, enc_pos_len, 1, 1 }, .n_dims = 2, .n_elems = enc_pos_len * enc_d_model, .fill_one = false },
        // Encoder layer 0
        .{ .name = "enc.layers.0.attn_ln.weight", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = true },
        .{ .name = "enc.layers.0.attn_ln.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.attn_q.weight", .dims = .{ enc_d_model, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.attn_q.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.attn_k.weight", .dims = .{ enc_d_model, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.attn_k.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.attn_v.weight", .dims = .{ enc_d_model, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.attn_v.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.attn_out.weight", .dims = .{ enc_d_model, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.attn_out.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.ffn_ln.weight", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = true },
        .{ .name = "enc.layers.0.ffn_ln.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.fc1.weight", .dims = .{ enc_d_model, enc_ffn_dim, 1, 1 }, .n_dims = 2, .n_elems = enc_ffn_dim * enc_d_model, .fill_one = false },
        .{ .name = "enc.layers.0.fc1.bias", .dims = .{ enc_ffn_dim, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_ffn_dim, .fill_one = false },
        .{ .name = "enc.layers.0.fc2.weight", .dims = .{ enc_ffn_dim, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_ffn_dim, .fill_one = false },
        .{ .name = "enc.layers.0.fc2.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        // Encoder post + audio_proj
        .{ .name = "enc.ln_post.weight", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = true },
        .{ .name = "enc.ln_post.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.audio_proj.weight", .dims = .{ enc_d_model, dec_hidden, 1, 1 }, .n_dims = 2, .n_elems = dec_hidden * enc_d_model, .fill_one = false },
        .{ .name = "enc.audio_proj.bias", .dims = .{ dec_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = dec_hidden, .fill_one = false },
        // Decoder
        .{ .name = "dec.token_embd.weight", .dims = .{ dec_hidden, dec_vocab, 1, 1 }, .n_dims = 2, .n_elems = dec_vocab * dec_hidden, .fill_one = false },
        .{ .name = "dec.output_norm.weight", .dims = .{ dec_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = dec_hidden, .fill_one = true },
        .{ .name = "dec.layers.0.input_norm.weight", .dims = .{ dec_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = dec_hidden, .fill_one = true },
        .{ .name = "dec.layers.0.q_proj.weight", .dims = .{ dec_hidden, dec_n_heads * dec_head_dim, 1, 1 }, .n_dims = 2, .n_elems = dec_n_heads * dec_head_dim * dec_hidden, .fill_one = false },
        .{ .name = "dec.layers.0.k_proj.weight", .dims = .{ dec_hidden, dec_n_kv_heads * dec_head_dim, 1, 1 }, .n_dims = 2, .n_elems = dec_n_kv_heads * dec_head_dim * dec_hidden, .fill_one = false },
        .{ .name = "dec.layers.0.v_proj.weight", .dims = .{ dec_hidden, dec_n_kv_heads * dec_head_dim, 1, 1 }, .n_dims = 2, .n_elems = dec_n_kv_heads * dec_head_dim * dec_hidden, .fill_one = false },
        .{ .name = "dec.layers.0.o_proj.weight", .dims = .{ dec_n_heads * dec_head_dim, dec_hidden, 1, 1 }, .n_dims = 2, .n_elems = dec_hidden * dec_n_heads * dec_head_dim, .fill_one = false },
        .{ .name = "dec.layers.0.post_attn_norm.weight", .dims = .{ dec_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = dec_hidden, .fill_one = true },
        .{ .name = "dec.layers.0.gate_proj.weight", .dims = .{ dec_hidden, dec_inter, 1, 1 }, .n_dims = 2, .n_elems = dec_inter * dec_hidden, .fill_one = false },
        .{ .name = "dec.layers.0.up_proj.weight", .dims = .{ dec_hidden, dec_inter, 1, 1 }, .n_dims = 2, .n_elems = dec_inter * dec_hidden, .fill_one = false },
        .{ .name = "dec.layers.0.down_proj.weight", .dims = .{ dec_inter, dec_hidden, 1, 1 }, .n_dims = 2, .n_elems = dec_hidden * dec_inter, .fill_one = false },
    };

    var vocab_items: [dec_vocab][]const u8 = undefined;
    for (0..dec_vocab) |i| vocab_items[i] = "a";
    vocab_items[1] = "hi";
    vocab_items[2] = "!";

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(alloc);

    try buf.appendSlice(alloc, "GGUF");
    try appendU32(&buf, alloc, 3);
    try appendU64(&buf, alloc, specs.len);
    try appendU64(&buf, alloc, 19); // n_kv

    try appendKvStr(&buf, alloc, "general.architecture", "higgs_stt");
    try appendKvU32(&buf, alloc, "stt.higgs_stt.enc_n_layers", enc_n_layers);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.enc_d_model", enc_d_model);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.enc_n_heads", enc_n_heads);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.enc_ffn_dim", enc_ffn_dim);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.enc_num_mel_bins", enc_num_mel_bins);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.dec_n_layers", dec_n_layers);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.dec_hidden", dec_hidden);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.dec_intermediate", dec_inter);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.dec_n_heads", dec_n_heads);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.dec_n_kv_heads", dec_n_kv_heads);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.dec_head_dim", dec_head_dim);
    try appendKvF32(&buf, alloc, "stt.higgs_stt.dec_rms_norm_eps", 1e-5);
    try appendKvF32(&buf, alloc, "stt.higgs_stt.dec_rope_theta", 500_000.0);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.dec_vocab_size", dec_vocab);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.dec_use_qk_norm", 0);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.eos_token_id", 31);
    try appendKvU32(&buf, alloc, "stt.higgs_stt.max_pos", max_pos);
    try appendKvStrArray(&buf, alloc, "tokenizer.ggml.tokens", &vocab_items);

    var offset: u64 = 0;
    for (specs) |sp| {
        try appendStr(&buf, alloc, sp.name);
        try appendU32(&buf, alloc, sp.n_dims);
        for (0..sp.n_dims) |d| try appendU64(&buf, alloc, sp.dims[d]);
        try appendU32(&buf, alloc, @intFromEnum(gguf.GgmlType.f32));
        try appendU64(&buf, alloc, offset);
        offset += @as(u64, sp.n_elems) * 4;
    }

    const aligned = std.mem.alignForward(usize, buf.items.len, 32);
    while (buf.items.len < aligned) try buf.append(alloc, 0);

    var seed: u64 = 0xfeed_face_cafe_beef;
    for (specs) |sp| {
        for (0..sp.n_elems) |_| {
            if (sp.fill_one) {
                try appendF32(&buf, alloc, 1.0);
            } else {
                seed = seed *% 6364136223846793005 +% 1442695040888963407;
                const u: i32 = @as(i32, @intCast((seed >> 33) & 0x3FF)) - 512;
                const v: f32 = @as(f32, @floatFromInt(u)) * 0.001;
                try appendF32(&buf, alloc, v);
            }
        }
    }

    return buf.toOwnedSlice(alloc);
}

test "HiggsSttModel synthetic tiny end-to-end + 1t == 4t bitwise determinism" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const gguf_bytes = try buildTinyHiggsSttGguf(alloc);
    defer alloc.free(gguf_bytes);

    // Synthetic 0.1s sine wave at 16 kHz (1600 samples)
    const pcm = try alloc.alloc(f32, 1600);
    defer alloc.free(pcm);
    for (pcm, 0..) |*s, i| {
        s.* = 0.25 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    }

    var g = try gguf.GenericGguf.initFromBytes(alloc, gguf_bytes);
    defer g.deinit();

    var m1 = try HiggsSttModel.initFromGenericGguf(alloc, io, &g, 1);
    defer m1.deinit();

    var m4 = try HiggsSttModel.initFromGenericGguf(alloc, io, &g, 4);
    defer m4.deinit();

    // Verify encodeAudio 1t == 4t bitwise identical
    const enc1 = try m1.encodeAudio(alloc, pcm);
    defer alloc.free(enc1.embs);
    const enc4 = try m4.encodeAudio(alloc, pcm);
    defer alloc.free(enc4.embs);

    try std.testing.expectEqual(enc1.n_tokens, enc4.n_tokens);
    try std.testing.expect(enc1.n_tokens >= 1);
    try std.testing.expectEqualSlices(f32, enc1.embs, enc4.embs);

    // Verify transcribe 1t == 4t bitwise identical
    var r1 = try m1.transcribe(alloc, pcm, .{ .max_new_tokens = 8, .max_chunk_secs = 30.0 });
    defer r1.deinit(alloc);
    var r4 = try m4.transcribe(alloc, pcm, .{ .max_new_tokens = 8, .max_chunk_secs = 30.0 });
    defer r4.deinit(alloc);

    try std.testing.expectEqualSlices(u32, r1.tokens, r4.tokens);
    try std.testing.expectEqualStrings(r1.text, r4.text);
}
