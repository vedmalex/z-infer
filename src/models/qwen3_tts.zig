//! Pure-Zig Qwen3-TTS-12Hz (0.6B / 1.7B) Text-to-Speech Model (GGUF v3).
//!
//! Architecture:
//!   - Text tokenizer: greedy longest-match lookup against `GenericGguf.tokens` with byte fallback
//!   - Talker: shared `CausalLm` (`src/core/causal_lm.zig`: GQA, optional QK-RMSNorm,
//!     NEOX RoPE, SwiGLU, bounded KV-cache) generating 12 Hz audio codec tokens
//!   - Neural Audio Codec Decoder:
//!     `codec.embed` lookup -> `codec.conv_in` + `SiLU` ->
//!     optional `codec.upsample` (`ConvTranspose1d` + `SiLU`) / linear upsample ->
//!     `codec.conv_out` + `tanh` -> `pcm: []f32` in `[-1.0, 1.0]` at 24 kHz
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const causal_lm = @import("../core/causal_lm.zig");
const conformer = @import("../core/conformer.zig");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");

const WeightMatrix = conformer.WeightMatrix;

// ============================================================================
// 1. Qwen3TtsHParams
// ============================================================================

pub const Qwen3TtsHParams = struct {
    // Talker CausalLm dimensions
    n_layers: u32 = 28,
    hidden_dim: u32 = 1024,
    intermediate_dim: u32 = 3072,
    n_heads: u32 = 16,
    n_kv_heads: u32 = 8,
    head_dim: u32 = 128,
    vocab_size: u32 = 151936,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1_000_000.0,
    eos_token_id: u32 = 151645,
    max_pos: u32 = 4096,

    // 12 Hz Neural Audio Codec dimensions
    n_codebooks: u32 = 1,
    codebook_size: u32 = 2048,
    codec_dim: u32 = 256,
    upsample_rate: u32 = 2000, // 24000 Hz / 12 Hz
    sample_rate: u32 = 24000,

    pub fn fromGguf(g: *const gguf.GenericGguf) !Qwen3TtsHParams {
        const arch = g.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "qwen3_tts")) {
            return error.UnsupportedArchitecture;
        }

        const hp = Qwen3TtsHParams{
            .n_layers = g.getU32("qwen3_tts.n_layers", g.getU32("qwen3_tts.block_count", 28)),
            .hidden_dim = g.getU32("qwen3_tts.hidden_dim", g.getU32("qwen3_tts.embedding_length", 1024)),
            .intermediate_dim = g.getU32("qwen3_tts.intermediate_dim", g.getU32("qwen3_tts.feed_forward_length", 3072)),
            .n_heads = g.getU32("qwen3_tts.n_heads", g.getU32("qwen3_tts.attention.head_count", 16)),
            .n_kv_heads = g.getU32("qwen3_tts.n_kv_heads", g.getU32("qwen3_tts.attention.head_count_kv", 8)),
            .head_dim = g.getU32("qwen3_tts.head_dim", 128),
            .vocab_size = g.getU32("qwen3_tts.vocab_size", 151936),
            .rms_norm_eps = g.getF32("qwen3_tts.rms_norm_eps", 1e-6),
            .rope_theta = g.getF32("qwen3_tts.rope_theta", 1_000_000.0),
            .eos_token_id = g.getU32("qwen3_tts.eos_token_id", 151645),
            .max_pos = g.getU32("qwen3_tts.max_pos", g.getU32("qwen3_tts.context_length", 4096)),
            .n_codebooks = g.getU32("qwen3_tts.n_codebooks", 1),
            .codebook_size = g.getU32("qwen3_tts.codebook_size", 2048),
            .codec_dim = g.getU32("qwen3_tts.codec_dim", 256),
            .upsample_rate = g.getU32("qwen3_tts.upsample_rate", 2000),
            .sample_rate = g.getU32("qwen3_tts.sample_rate", 24000),
        };

        if (hp.n_layers == 0 or hp.hidden_dim == 0 or hp.intermediate_dim == 0 or
            hp.n_heads == 0 or hp.n_kv_heads == 0 or hp.head_dim == 0 or
            hp.vocab_size == 0 or hp.max_pos == 0)
        {
            return error.InvalidHParams;
        }
        if (hp.head_dim % 2 != 0 or hp.n_heads % hp.n_kv_heads != 0) {
            return error.InvalidHParams;
        }
        if (!(hp.rms_norm_eps > 0.0) or !std.math.isFinite(hp.rms_norm_eps)) {
            return error.InvalidHParams;
        }
        if (!(hp.rope_theta > 0.0) or !std.math.isFinite(hp.rope_theta)) {
            return error.InvalidHParams;
        }
        if (hp.n_codebooks == 0 or hp.codebook_size == 0 or hp.codec_dim == 0 or
            hp.upsample_rate == 0 or hp.sample_rate == 0)
        {
            return error.InvalidHParams;
        }

        return hp;
    }
};

// ============================================================================
// 2. Options & Result
// ============================================================================

pub const SynthOptions = struct {
    max_audio_tokens: usize = 256,
};

pub const SynthResult = struct {
    pcm: []f32,
    sample_rate: u32,
    codes: []u32,

    pub fn deinit(self: *SynthResult, allocator: std.mem.Allocator) void {
        allocator.free(self.pcm);
        allocator.free(self.codes);
        self.pcm = &.{};
        self.codes = &.{};
    }
};

// ============================================================================
// 3. Internal Weight Containers
// ============================================================================

const OwnedTalkerWeights = struct {
    layers: []causal_lm.LayerWeights,
    final_norm: []f32,
    token_embd: WeightMatrix,
    lm_head: WeightMatrix,
    use_qk_norm: bool,
    tie_word_embeddings: bool,
    owned_f32: std.ArrayList([]f32),

    fn deinit(self: *OwnedTalkerWeights, allocator: std.mem.Allocator) void {
        for (self.owned_f32.items) |buf| allocator.free(buf);
        self.owned_f32.deinit(allocator);
        allocator.free(self.layers);
        allocator.free(self.final_norm);
    }
};

const CodecWeights = struct {
    embed: []f32, // [codebook_size, codec_dim]
    conv_in_w: []f32, // [codec_dim, codec_dim, k_in]
    conv_in_b: ?[]f32, // [codec_dim]
    k_in: usize,
    upsample_w: ?[]f32, // optional [codec_dim, codec_dim, k_up]
    upsample_b: ?[]f32, // optional [codec_dim]
    k_up: usize,
    conv_out_w: []f32, // [1, codec_dim, k_out]
    conv_out_b: ?[]f32, // [1]
    k_out: usize,
    owned_f32: std.ArrayList([]f32),

    fn deinit(self: *CodecWeights, allocator: std.mem.Allocator) void {
        for (self.owned_f32.items) |buf| allocator.free(buf);
        self.owned_f32.deinit(allocator);
    }
};

// ============================================================================
// 4. Qwen3TtsModel
// ============================================================================

pub const Qwen3TtsModel = struct {
    allocator: std.mem.Allocator,
    owned_gguf: ?gguf.GenericGguf = null,
    tokens: []const []const u8,
    hp: Qwen3TtsHParams,
    talker: OwnedTalkerWeights,
    codec: CodecWeights,
    pool: ?*kernels.ThreadPool,

    pub fn initFromGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !Qwen3TtsModel {
        var g = try gguf.GenericGguf.open(allocator, io, path);
        errdefer g.deinit();
        var model = try initFromGenericGguf(allocator, io, &g, n_threads);
        model.owned_gguf = g;
        return model;
    }

    /// Initialize borrowing `g: *const gguf.GenericGguf`. Caller retains ownership
    /// of `g` and must keep `g` alive for the lifetime of `Qwen3TtsModel`.
    pub fn initFromGenericGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        g: *const gguf.GenericGguf,
        n_threads: usize,
    ) !Qwen3TtsModel {
        const hp = try Qwen3TtsHParams.fromGguf(g);

        var talker = try loadTalkerWeights(allocator, g, hp);
        errdefer talker.deinit(allocator);

        var codec = try loadCodecWeights(allocator, g, hp);
        errdefer codec.deinit(allocator);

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

        return .{
            .allocator = allocator,
            .owned_gguf = null,
            .tokens = g.tokens,
            .hp = hp,
            .talker = talker,
            .codec = codec,
            .pool = pool,
        };
    }

    pub fn deinit(self: *Qwen3TtsModel) void {
        if (self.pool) |p| {
            p.deinit();
            self.allocator.destroy(p);
        }
        self.codec.deinit(self.allocator);
        self.talker.deinit(self.allocator);
        if (self.owned_gguf) |*g| g.deinit();
    }

    /// Synthesize speech PCM (`[-1.0, 1.0]` at `hp.sample_rate`) from input UTF-8 `text`.
    pub fn synthesize(
        self: *const Qwen3TtsModel,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: SynthOptions,
    ) !SynthResult {
        if (opts.max_audio_tokens == 0 or text.len == 0) {
            const empty_pcm = try allocator.alloc(f32, 0);
            errdefer allocator.free(empty_pcm);
            const empty_codes = try allocator.alloc(u32, 0);
            return .{
                .pcm = empty_pcm,
                .sample_rate = self.hp.sample_rate,
                .codes = empty_codes,
            };
        }

        // 1. Tokenize text against GGUF vocab with byte fallback
        const prompt_tokens = try tokenizeText(allocator, self.tokens, text, self.hp.vocab_size);
        defer allocator.free(prompt_tokens);

        // 2. Run Talker CausalLm (prefill + greedy autoregressive decodeStep)
        const max_pos: usize = self.hp.max_pos;
        const prompt_len = @min(prompt_tokens.len, max_pos);
        if (prompt_len == 0) {
            const empty_pcm = try allocator.alloc(f32, 0);
            errdefer allocator.free(empty_pcm);
            const empty_codes = try allocator.alloc(u32, 0);
            return .{
                .pcm = empty_pcm,
                .sample_rate = self.hp.sample_rate,
                .codes = empty_codes,
            };
        }

        const budget = max_pos - prompt_len;
        const max_gen = @min(opts.max_audio_tokens, budget);
        const lm_max_seq = @min(max_pos, prompt_len + max_gen + 1);

        const lm_cfg = causal_lm.CausalLmConfig{
            .n_layers = self.hp.n_layers,
            .hidden_dim = self.hp.hidden_dim,
            .intermediate_dim = self.hp.intermediate_dim,
            .n_heads = self.hp.n_heads,
            .n_kv_heads = self.hp.n_kv_heads,
            .head_dim = self.hp.head_dim,
            .vocab_size = self.hp.vocab_size,
            .max_seq_len = lm_max_seq,
            .rms_norm_eps = self.hp.rms_norm_eps,
            .rope_theta = self.hp.rope_theta,
            .use_qk_norm = self.talker.use_qk_norm,
            .tie_word_embeddings = self.talker.tie_word_embeddings,
        };

        var lm = try causal_lm.CausalLm.init(
            allocator,
            lm_cfg,
            self.talker.layers,
            self.talker.final_norm,
            self.talker.token_embd,
            self.talker.lm_head,
            self.pool,
        );
        defer lm.deinit();

        const hidden: usize = self.hp.hidden_dim;
        const prompt_embs = try allocator.alloc(f32, prompt_len * hidden);
        defer allocator.free(prompt_embs);
        for (0..prompt_len) |i| {
            lm.embedToken(prompt_tokens[i], prompt_embs[i * hidden ..][0..hidden]);
        }

        var logits = try lm.prefill(prompt_embs, prompt_len);

        var codes_list: std.ArrayList(u32) = .empty;
        errdefer codes_list.deinit(allocator);

        const step_emb = try allocator.alloc(f32, hidden);
        defer allocator.free(step_emb);

        for (0..max_gen) |step| {
            const next_tok = argmaxF32(logits);
            if (next_tok == self.hp.eos_token_id) break;
            const code: u32 = next_tok % self.hp.codebook_size;
            try codes_list.append(allocator, code);

            if (step + 1 >= max_gen or lm.kv.pos >= lm_max_seq) break;
            lm.embedToken(next_tok, step_emb);
            logits = try lm.decodeStep(step_emb);
        }

        const codes = try codes_list.toOwnedSlice(allocator);
        errdefer allocator.free(codes);

        // 3. Neural Audio Codec Decoder -> PCM in [-1.0, 1.0]
        const pcm = try self.decodeCodec(allocator, codes);

        return .{
            .pcm = pcm,
            .sample_rate = self.hp.sample_rate,
            .codes = codes,
        };
    }

    fn decodeCodec(self: *const Qwen3TtsModel, allocator: std.mem.Allocator, codes: []const u32) ![]f32 {
        const t_codes = codes.len;
        if (t_codes == 0) return allocator.alloc(f32, 0);

        const c_dim: usize = self.hp.codec_dim;
        const up_rate: usize = self.hp.upsample_rate;
        const t_pcm = try std.math.mul(usize, t_codes, up_rate);

        // 3a. Codec embedding lookup -> channel-first [c_dim, t_codes]
        const emb_cf = try allocator.alloc(f32, c_dim * t_codes);
        defer allocator.free(emb_cf);
        for (codes, 0..) |code, t| {
            const idx: usize = @intCast(code % self.hp.codebook_size);
            const row = self.codec.embed[idx * c_dim ..][0..c_dim];
            for (0..c_dim) |c| {
                emb_cf[c * t_codes + t] = row[c];
            }
        }

        // 3b. conv_in (same-pad Conv1d) + SiLU -> [c_dim, t_codes]
        const h1 = try allocator.alloc(f32, c_dim * t_codes);
        defer allocator.free(h1);
        conv1dSame(h1, emb_cf, self.codec.conv_in_w, self.codec.conv_in_b, c_dim, c_dim, t_codes, self.codec.k_in);
        kernels.siluInPlace(h1);

        // 3c. Upsample to [c_dim, t_pcm]
        const up_buf = try allocator.alloc(f32, c_dim * t_pcm);
        defer allocator.free(up_buf);

        if (self.codec.upsample_w) |up_w| {
            // ConvTranspose1d with stride = up_rate, followed by SiLU
            convTranspose1d(up_buf, h1, up_w, self.codec.upsample_b, c_dim, c_dim, t_codes, t_pcm, self.codec.k_up, up_rate);
            kernels.siluInPlace(up_buf);
        } else {
            // Linear upsampling [c_dim, t_codes] -> [c_dim, t_pcm]
            linearUpsample1d(up_buf, h1, c_dim, t_codes, t_pcm);
        }

        // 3d. conv_out ([c_dim, t_pcm] -> [1, t_pcm]) + tanh
        const pcm = try allocator.alloc(f32, t_pcm);
        errdefer allocator.free(pcm);
        conv1dSame(pcm, up_buf, self.codec.conv_out_w, self.codec.conv_out_b, c_dim, 1, t_pcm, self.codec.k_out);
        for (pcm) |*s| {
            s.* = std.math.tanh(s.*);
        }

        return pcm;
    }
};

// ============================================================================
// 5. Text Tokenizer (Vocab lookup + byte fallback)
// ============================================================================

fn tokenizeText(
    allocator: std.mem.Allocator,
    vocab: []const []const u8,
    text: []const u8,
    vocab_size: u32,
) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);

    const limit: usize = @min(vocab.len, @as(usize, vocab_size));
    var pos: usize = 0;
    while (pos < text.len) {
        var best_len: usize = 0;
        var best_id: u32 = 0;

        if (limit > 0) {
            for (0..limit) |id| {
                const piece = vocab[id];
                if (piece.len == 0 or piece.len <= best_len) continue;
                if (pos + piece.len <= text.len and std.mem.eql(u8, text[pos .. pos + piece.len], piece)) {
                    best_len = piece.len;
                    best_id = @intCast(id);
                }
            }
        }

        if (best_len > 0) {
            try out.append(allocator, best_id);
            pos += best_len;
        } else {
            // Byte fallback
            try out.append(allocator, @as(u32, text[pos]) % vocab_size);
            pos += 1;
        }
    }

    return out.toOwnedSlice(allocator);
}

// ============================================================================
// 6. 1D Convolution & Upsampling Kernels (Pure Zig)
// ============================================================================

fn conv1dSame(
    out: []f32,
    in: []const f32,
    weight: []const f32, // [c_out, c_in, k]
    bias: ?[]const f32,
    c_in: usize,
    c_out: usize,
    t_len: usize,
    k: usize,
) void {
    const pad: usize = k / 2;
    for (0..c_out) |co| {
        const b_val: f32 = if (bias) |b| b[co] else 0.0;
        const out_row = out[co * t_len ..][0..t_len];
        @memset(out_row, b_val);

        for (0..c_in) |ci| {
            const in_row = in[ci * t_len ..][0..t_len];
            const w_row = weight[(co * c_in + ci) * k ..][0..k];
            for (0..k) |ki| {
                const w = w_row[ki];
                if (w == 0.0) continue;
                const t_start: usize = if (pad > ki) pad - ki else 0;
                const t_end_raw: isize = @as(isize, @intCast(t_len)) + @as(isize, @intCast(pad)) - @as(isize, @intCast(ki));
                if (t_end_raw <= 0) continue;
                const t_end: usize = @min(t_len, @as(usize, @intCast(t_end_raw)));
                if (t_start >= t_end) continue;

                const in_start: usize = t_start + ki - pad;
                const n = t_end - t_start;
                axpySlice(out_row[t_start..][0..n], in_row[in_start..][0..n], w);
            }
        }
    }
}

fn convTranspose1d(
    out: []f32,
    in: []const f32,
    weight: []const f32, // [c_in, c_out, k]
    bias: ?[]const f32,
    c_in: usize,
    c_out: usize,
    t_in: usize,
    t_out: usize,
    k: usize,
    stride: usize,
) void {
    for (0..c_out) |co| {
        const b_val: f32 = if (bias) |b| b[co] else 0.0;
        @memset(out[co * t_out ..][0..t_out], b_val);
    }

    const pad: usize = if (k > stride) (k - stride) / 2 else 0;
    for (0..c_in) |ci| {
        const in_row = in[ci * t_in ..][0..t_in];
        for (0..c_out) |co| {
            const out_row = out[co * t_out ..][0..t_out];
            const w_row = weight[(ci * c_out + co) * k ..][0..k];
            for (0..t_in) |ti| {
                const x = in_row[ti];
                if (x == 0.0) continue;
                const base: isize = @as(isize, @intCast(ti * stride)) - @as(isize, @intCast(pad));
                for (0..k) |ki| {
                    const to_i = base + @as(isize, @intCast(ki));
                    if (to_i >= 0 and to_i < @as(isize, @intCast(t_out))) {
                        out_row[@intCast(to_i)] += x * w_row[ki];
                    }
                }
            }
        }
    }
}

fn linearUpsample1d(
    out: []f32,
    in: []const f32,
    c_dim: usize,
    t_in: usize,
    t_out: usize,
) void {
    if (t_in == 1) {
        for (0..c_dim) |c| {
            @memset(out[c * t_out ..][0..t_out], in[c]);
        }
        return;
    }

    const scale: f32 = @as(f32, @floatFromInt(t_in - 1)) / @as(f32, @floatFromInt(@max(t_out - 1, 1)));
    for (0..c_dim) |c| {
        const in_row = in[c * t_in ..][0..t_in];
        const out_row = out[c * t_out ..][0..t_out];
        for (0..t_out) |to| {
            const src_pos = @as(f32, @floatFromInt(to)) * scale;
            const idx0: usize = @min(@as(usize, @intFromFloat(src_pos)), t_in - 1);
            const idx1: usize = @min(idx0 + 1, t_in - 1);
            const frac = src_pos - @as(f32, @floatFromInt(idx0));
            out_row[to] = in_row[idx0] * (1.0 - frac) + in_row[idx1] * frac;
        }
    }
}

inline fn axpySlice(dst: []f32, src: []const f32, alpha: f32) void {
    const V8 = @Vector(8, f32);
    const av: V8 = @splat(alpha);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const d: V8 = dst[i..][0..8].*;
        const s: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = @mulAdd(V8, s, av, d);
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = @mulAdd(f32, src[i], alpha, dst[i]);
    }
}

fn argmaxF32(xs: []const f32) u32 {
    var best_idx: usize = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (xs, 0..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

// ============================================================================
// 7. GGUF Weight Loaders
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

fn loadTalkerWeights(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    hp: Qwen3TtsHParams,
) !OwnedTalkerWeights {
    const hidden: usize = hp.hidden_dim;
    const inter: usize = hp.intermediate_dim;
    const q_dim: usize = @as(usize, hp.n_heads) * @as(usize, hp.head_dim);
    const kv_dim: usize = @as(usize, hp.n_kv_heads) * @as(usize, hp.head_dim);
    const head_dim: usize = hp.head_dim;
    const vocab: usize = hp.vocab_size;

    var owned_f32: std.ArrayList([]f32) = .empty;
    errdefer {
        for (owned_f32.items) |buf| allocator.free(buf);
        owned_f32.deinit(allocator);
    }

    const token_embd = try loadMatrix(g, "talker.token_embd.weight", vocab, hidden);
    const has_lm_head = g.getTensor("talker.lm_head.weight") != null;
    const lm_head = if (has_lm_head)
        try loadMatrix(g, "talker.lm_head.weight", vocab, hidden)
    else
        token_embd;

    const final_norm_tv = try g.requireTensor("talker.output_norm.weight");
    const final_norm = try final_norm_tv.copyToF32(allocator);
    errdefer allocator.free(final_norm);
    if (final_norm.len != hidden) return error.InvalidShape;

    const layers = try allocator.alloc(causal_lm.LayerWeights, hp.n_layers);
    errdefer allocator.free(layers);

    var use_qk_norm = false;
    var name_buf: [128]u8 = undefined;
    for (0..hp.n_layers) |i| {
        const input_norm = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.input_norm.weight", .{i}) catch unreachable, hidden, &owned_f32);
        const q_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.q_proj.weight", .{i}) catch unreachable, q_dim, hidden);
        const k_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.k_proj.weight", .{i}) catch unreachable, kv_dim, hidden);
        const v_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.v_proj.weight", .{i}) catch unreachable, kv_dim, hidden);
        const o_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.o_proj.weight", .{i}) catch unreachable, hidden, q_dim);

        const q_norm = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.q_norm.weight", .{i}) catch unreachable, head_dim, &owned_f32);
        const k_norm = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.k_norm.weight", .{i}) catch unreachable, head_dim, &owned_f32);
        if (i == 0) {
            use_qk_norm = (q_norm != null and k_norm != null);
        }

        const post_attn_norm = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.post_attn_norm.weight", .{i}) catch unreachable, hidden, &owned_f32);
        const gate_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.gate_proj.weight", .{i}) catch unreachable, inter, hidden);
        const up_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.up_proj.weight", .{i}) catch unreachable, inter, hidden);
        const down_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "talker.layers.{d}.down_proj.weight", .{i}) catch unreachable, hidden, inter);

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

fn loadCodecWeights(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    hp: Qwen3TtsHParams,
) !CodecWeights {
    const cb_size: usize = hp.codebook_size;
    const c_dim: usize = hp.codec_dim;

    var owned_f32: std.ArrayList([]f32) = .empty;
    errdefer {
        for (owned_f32.items) |buf| allocator.free(buf);
        owned_f32.deinit(allocator);
    }

    const embed = try loadF32Owned(allocator, g, "codec.embed.weight", cb_size * c_dim, &owned_f32);

    const conv_in_tv = try g.requireTensor("codec.conv_in.weight");
    const conv_in_w = try conv_in_tv.copyToF32(allocator);
    errdefer allocator.free(conv_in_w);
    if (conv_in_w.len == 0 or conv_in_w.len % (c_dim * c_dim) != 0) return error.InvalidShape;
    const k_in = conv_in_w.len / (c_dim * c_dim);
    try owned_f32.append(allocator, conv_in_w);
    const conv_in_b = try loadOptionalF32Owned(allocator, g, "codec.conv_in.bias", c_dim, &owned_f32);

    var upsample_w: ?[]f32 = null;
    var k_up: usize = 0;
    if (g.getTensor("codec.upsample.weight")) |up_tv| {
        const buf = try up_tv.copyToF32(allocator);
        errdefer allocator.free(buf);
        if (buf.len == 0 or buf.len % (c_dim * c_dim) != 0) return error.InvalidShape;
        k_up = buf.len / (c_dim * c_dim);
        try owned_f32.append(allocator, buf);
        upsample_w = buf;
    }
    const upsample_b = try loadOptionalF32Owned(allocator, g, "codec.upsample.bias", c_dim, &owned_f32);

    const conv_out_tv = try g.requireTensor("codec.conv_out.weight");
    const conv_out_w = try conv_out_tv.copyToF32(allocator);
    errdefer allocator.free(conv_out_w);
    if (conv_out_w.len == 0 or conv_out_w.len % c_dim != 0) return error.InvalidShape;
    const k_out = conv_out_w.len / c_dim;
    try owned_f32.append(allocator, conv_out_w);
    const conv_out_b = try loadOptionalF32Owned(allocator, g, "codec.conv_out.bias", 1, &owned_f32);

    return .{
        .embed = embed,
        .conv_in_w = conv_in_w,
        .conv_in_b = conv_in_b,
        .k_in = k_in,
        .upsample_w = upsample_w,
        .upsample_b = upsample_b,
        .k_up = k_up,
        .conv_out_w = conv_out_w,
        .conv_out_b = conv_out_b,
        .k_out = k_out,
        .owned_f32 = owned_f32,
    };
}

// ============================================================================
// 8. Unit Tests
// ============================================================================

const TestGgufBuilder = struct {
    allocator: std.mem.Allocator,
    kv_buf: std.ArrayList(u8) = .empty,
    kv_count: u64 = 0,
    tensor_info_buf: std.ArrayList(u8) = .empty,
    tensor_data_buf: std.ArrayList(u8) = .empty,
    tensor_count: u64 = 0,

    fn deinit(self: *TestGgufBuilder) void {
        self.kv_buf.deinit(self.allocator);
        self.tensor_info_buf.deinit(self.allocator);
        self.tensor_data_buf.deinit(self.allocator);
    }

    fn appendInt(list: *std.ArrayList(u8), alloc: std.mem.Allocator, comptime T: type, val: T) !void {
        var bytes: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &bytes, val, .little);
        try list.appendSlice(alloc, &bytes);
    }

    fn appendStr(list: *std.ArrayList(u8), alloc: std.mem.Allocator, s: []const u8) !void {
        try appendInt(list, alloc, u64, s.len);
        try list.appendSlice(alloc, s);
    }

    fn addString(self: *TestGgufBuilder, key: []const u8, val: []const u8) !void {
        try appendStr(&self.kv_buf, self.allocator, key);
        try appendInt(&self.kv_buf, self.allocator, u32, 8); // STRING
        try appendStr(&self.kv_buf, self.allocator, val);
        self.kv_count += 1;
    }

    fn addU32(self: *TestGgufBuilder, key: []const u8, val: u32) !void {
        try appendStr(&self.kv_buf, self.allocator, key);
        try appendInt(&self.kv_buf, self.allocator, u32, 4); // UINT32
        try appendInt(&self.kv_buf, self.allocator, u32, val);
        self.kv_count += 1;
    }

    fn addF32(self: *TestGgufBuilder, key: []const u8, val: f32) !void {
        try appendStr(&self.kv_buf, self.allocator, key);
        try appendInt(&self.kv_buf, self.allocator, u32, 6); // FLOAT32
        try appendInt(&self.kv_buf, self.allocator, u32, @bitCast(val));
        self.kv_count += 1;
    }

    fn addStringArray(self: *TestGgufBuilder, key: []const u8, items: []const []const u8) !void {
        try appendStr(&self.kv_buf, self.allocator, key);
        try appendInt(&self.kv_buf, self.allocator, u32, 9); // ARRAY
        try appendInt(&self.kv_buf, self.allocator, u32, 8); // STRING
        try appendInt(&self.kv_buf, self.allocator, u64, items.len);
        for (items) |s| try appendStr(&self.kv_buf, self.allocator, s);
        self.kv_count += 1;
    }

    fn addTensorF32(self: *TestGgufBuilder, name: []const u8, dims: []const u64, values: []const f32) !void {
        // Align tensor_data_buf to 32 bytes
        while (self.tensor_data_buf.items.len % 32 != 0) {
            try self.tensor_data_buf.append(self.allocator, 0);
        }
        const offset: u64 = self.tensor_data_buf.items.len;

        try appendStr(&self.tensor_info_buf, self.allocator, name);
        try appendInt(&self.tensor_info_buf, self.allocator, u32, @intCast(dims.len));
        for (dims) |d| try appendInt(&self.tensor_info_buf, self.allocator, u64, d);
        try appendInt(&self.tensor_info_buf, self.allocator, u32, 0); // GGML_TYPE_F32
        try appendInt(&self.tensor_info_buf, self.allocator, u64, offset);

        for (values) |v| {
            try appendInt(&self.tensor_data_buf, self.allocator, u32, @bitCast(v));
        }
        self.tensor_count += 1;
    }

    fn finish(self: *TestGgufBuilder) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "GGUF");
        try appendInt(&out, self.allocator, u32, 3);
        try appendInt(&out, self.allocator, u64, self.tensor_count);
        try appendInt(&out, self.allocator, u64, self.kv_count);
        try out.appendSlice(self.allocator, self.kv_buf.items);
        try out.appendSlice(self.allocator, self.tensor_info_buf.items);

        while (out.items.len % 32 != 0) {
            try out.append(self.allocator, 0);
        }
        try out.appendSlice(self.allocator, self.tensor_data_buf.items);
        return out.toOwnedSlice(self.allocator);
    }
};

test "Qwen3TtsHParams.fromGguf rejects unsupported architecture" {
    const alloc = std.testing.allocator;
    var b = TestGgufBuilder{ .allocator = alloc };
    defer b.deinit();

    try b.addString("general.architecture", "whisper");
    const bytes = try b.finish();
    defer alloc.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(alloc, bytes);
    defer g.deinit();

    try std.testing.expectError(error.UnsupportedArchitecture, Qwen3TtsHParams.fromGguf(&g));
}

test "Qwen3TtsModel synthetic tiny GGUF v3 end-to-end synthesis" {
    const alloc = std.testing.allocator;
    var b = TestGgufBuilder{ .allocator = alloc };
    defer b.deinit();

    const hidden: usize = 8;
    const inter: usize = 16;
    const n_heads: usize = 2;
    const n_kv_heads: usize = 1;
    const head_dim: usize = 4;
    const vocab: usize = 16;
    const codebook_size: usize = 8;
    const codec_dim: usize = 4;
    const upsample_rate: usize = 16;
    const sample_rate: u32 = 24000;
    const eos_id: u32 = 15;

    try b.addString("general.architecture", "qwen3_tts");
    try b.addU32("qwen3_tts.n_layers", 1);
    try b.addU32("qwen3_tts.hidden_dim", hidden);
    try b.addU32("qwen3_tts.intermediate_dim", inter);
    try b.addU32("qwen3_tts.n_heads", n_heads);
    try b.addU32("qwen3_tts.n_kv_heads", n_kv_heads);
    try b.addU32("qwen3_tts.head_dim", head_dim);
    try b.addU32("qwen3_tts.vocab_size", vocab);
    try b.addF32("qwen3_tts.rms_norm_eps", 1e-6);
    try b.addF32("qwen3_tts.rope_theta", 10000.0);
    try b.addU32("qwen3_tts.eos_token_id", eos_id);
    try b.addU32("qwen3_tts.max_pos", 64);
    try b.addU32("qwen3_tts.n_codebooks", 1);
    try b.addU32("qwen3_tts.codebook_size", codebook_size);
    try b.addU32("qwen3_tts.codec_dim", codec_dim);
    try b.addU32("qwen3_tts.upsample_rate", upsample_rate);
    try b.addU32("qwen3_tts.sample_rate", sample_rate);

    const vocab_tokens = [_][]const u8{
        "h", "e", "l", "o", " ", "w", "r", "d",
        "hi", "a", "b", "c", "1", "2", "3", "<eos>",
    };
    try b.addStringArray("tokenizer.ggml.tokens", &vocab_tokens);

    // Deterministic non-zero weights
    var token_embd: [vocab * hidden]f32 = undefined;
    for (&token_embd, 0..) |*v, i| {
        const tok = i / hidden;
        // Make token 3 strongly preferred over EOS (15)
        v.* = if (tok == eos_id) -0.5 else 0.1 * @as(f32, @floatFromInt((i % 7) + 1));
    }
    try b.addTensorF32("talker.token_embd.weight", &.{ hidden, vocab }, &token_embd);

    var ones_h: [hidden]f32 = @splat(1.0);
    try b.addTensorF32("talker.output_norm.weight", &.{hidden}, &ones_h);
    try b.addTensorF32("talker.layers.0.input_norm.weight", &.{hidden}, &ones_h);
    try b.addTensorF32("talker.layers.0.post_attn_norm.weight", &.{hidden}, &ones_h);

    var ones_hd: [head_dim]f32 = @splat(1.0);
    try b.addTensorF32("talker.layers.0.q_norm.weight", &.{head_dim}, &ones_hd);
    try b.addTensorF32("talker.layers.0.k_norm.weight", &.{head_dim}, &ones_hd);

    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;
    var w_q: [q_dim * hidden]f32 = @splat(0.05);
    var w_kv: [kv_dim * hidden]f32 = @splat(0.05);
    var w_o: [hidden * q_dim]f32 = @splat(0.05);
    var w_mlp_up: [inter * hidden]f32 = @splat(0.05);
    var w_mlp_dn: [hidden * inter]f32 = @splat(0.05);

    try b.addTensorF32("talker.layers.0.q_proj.weight", &.{ hidden, q_dim }, &w_q);
    try b.addTensorF32("talker.layers.0.k_proj.weight", &.{ hidden, kv_dim }, &w_kv);
    try b.addTensorF32("talker.layers.0.v_proj.weight", &.{ hidden, kv_dim }, &w_kv);
    try b.addTensorF32("talker.layers.0.o_proj.weight", &.{ q_dim, hidden }, &w_o);
    try b.addTensorF32("talker.layers.0.gate_proj.weight", &.{ hidden, inter }, &w_mlp_up);
    try b.addTensorF32("talker.layers.0.up_proj.weight", &.{ hidden, inter }, &w_mlp_up);
    try b.addTensorF32("talker.layers.0.down_proj.weight", &.{ inter, hidden }, &w_mlp_dn);

    // Codec weights
    var codec_embed: [codebook_size * codec_dim]f32 = undefined;
    for (&codec_embed, 0..) |*v, i| {
        v.* = 0.2 * @as(f32, @floatFromInt((i % 5) + 1)) - 0.5;
    }
    try b.addTensorF32("codec.embed.weight", &.{ codec_dim, codebook_size }, &codec_embed);

    var conv_in_w: [codec_dim * codec_dim * 3]f32 = @splat(0.15);
    var conv_in_b: [codec_dim]f32 = @splat(0.05);
    try b.addTensorF32("codec.conv_in.weight", &.{ 3, codec_dim, codec_dim }, &conv_in_w);
    try b.addTensorF32("codec.conv_in.bias", &.{codec_dim}, &conv_in_b);

    var conv_out_w: [1 * codec_dim * 3]f32 = @splat(0.2);
    var conv_out_b: [1]f32 = .{0.01};
    try b.addTensorF32("codec.conv_out.weight", &.{ 3, codec_dim, 1 }, &conv_out_w);
    try b.addTensorF32("codec.conv_out.bias", &.{1}, &conv_out_b);

    const bytes = try b.finish();
    defer alloc.free(bytes);

    var g = try gguf.GenericGguf.initFromBytes(alloc, bytes);
    defer g.deinit();

    var model = try Qwen3TtsModel.initFromGenericGguf(alloc, std.testing.io, &g, 1);
    defer model.deinit();

    var res = try model.synthesize(alloc, "hello", .{ .max_audio_tokens = 4 });
    defer res.deinit(alloc);

    try std.testing.expectEqual(sample_rate, res.sample_rate);
    try std.testing.expect(res.codes.len > 0);
    try std.testing.expectEqual(res.codes.len * upsample_rate, res.pcm.len);
    for (res.pcm) |s| {
        try std.testing.expect(std.math.isFinite(s));
        try std.testing.expect(s >= -1.0 and s <= 1.0);
    }
}
