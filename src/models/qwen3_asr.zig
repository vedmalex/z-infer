//! Pure-Zig Qwen3-ASR (0.6B / 1.7B) Speech-to-Text Model (GGUF v3).
//!
//! Architecture:
//!   - Whisper-exact 128-mel Log-Mel frontend (`audio.computeWhisperLogMel`)
//!   - 3x Conv2d subsampler (`k=3, stride=2, pad=1, GELU`) + linear projection
//!   - Bidirectional Audio Transformer encoder (`enc_n_layers`, pre-LN 1e-5, online softmax `fastExp4`)
//!   - Post-LN + 2-layer GELU MLP projector (`enc_d_model -> dec_hidden`)
//!   - Shared `CausalLm` decoder (`src/core/causal_lm.zig`: GQA, QK-RMSNorm, NEOX RoPE, SwiGLU, bounded KV-cache)
//!   - Full 256-entry GPT-2 byte-level BPE detokenizer (multi-byte UTF-8 / Cyrillic safe)
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const audio = @import("../core/audio.zig");
const causal_lm = @import("../core/causal_lm.zig");
const conformer = @import("../core/conformer.zig");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const metal_gguf = @import("../core/metal_gguf.zig");

const WeightMatrix = conformer.WeightMatrix;
const PackedAct4 = kernels.PackedAct4;

// ============================================================================
// 1. GPT-2 Byte-Level BPE Detokenizer (256-entry comptime reverse map)
// ============================================================================

/// Comptime reverse map from GPT-2 byte-level BPE Unicode codepoints
/// (U+0021..U+007E, U+00A1..U+00AC, U+00AE..U+00FF, and U+0100..U+0143)
/// back to exact raw byte values `0..255`.
const BYTE_BPE_DECODE_TABLE: [0x144]?u8 = blk: {
    var tbl: [0x144]?u8 = @splat(null);
    var is_direct: [256]bool = @splat(false);

    // Printable ranges that map directly to themselves in GPT-2 bytes_to_unicode()
    var b: usize = 0x21;
    while (b <= 0x7E) : (b += 1) {
        is_direct[b] = true;
        tbl[b] = @intCast(b);
    }
    b = 0xA1;
    while (b <= 0xAC) : (b += 1) {
        is_direct[b] = true;
        tbl[b] = @intCast(b);
    }
    b = 0xAE;
    while (b <= 0xFF) : (b += 1) {
        is_direct[b] = true;
        tbl[b] = @intCast(b);
    }

    // Remaining 68 bytes map sequentially to U+0100..U+0143
    var next_cp: usize = 0x100;
    for (0..256) |byte_val| {
        if (!is_direct[byte_val]) {
            tbl[next_cp] = @intCast(byte_val);
            next_cp += 1;
        }
    }
    std.debug.assert(next_cp == 0x144);
    break :blk tbl;
};

pub const SpecialTokenFilter = struct {
    eos_token_id: u32 = 151645,
    im_start_id: u32 = 151644,
    im_end_id: u32 = 151645,
    audio_start_id: u32 = 151669,
    audio_end_id: u32 = 151670,
    audio_token_id: u32 = 151676,

    pub inline fn isSpecial(self: SpecialTokenFilter, tok: u32) bool {
        return tok == self.eos_token_id or
            tok == self.im_start_id or
            tok == self.im_end_id or
            tok == self.audio_start_id or
            tok == self.audio_end_id or
            tok == self.audio_token_id;
    }
};

/// Decode GPT-2 byte-level BPE token IDs into a UTF-8 byte slice.
/// Accumulates raw bytes across token boundaries so multi-byte UTF-8 sequences
/// (e.g. Cyrillic split across two tokens) decode cleanly without mojibake.
/// Filters out special token IDs specified in `special`.
pub fn decodeByteLevelBpe(
    allocator: std.mem.Allocator,
    vocab: []const []const u8,
    token_ids: []const u32,
    special: SpecialTokenFilter,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    for (token_ids) |tok| {
        if (special.isSpecial(tok)) continue;
        if (tok >= vocab.len) continue;
        const piece = vocab[tok];
        var i: usize = 0;
        while (i < piece.len) {
            const seq_len = std.unicode.utf8ByteSequenceLength(piece[i]) catch {
                try out.append(allocator, piece[i]);
                i += 1;
                continue;
            };
            if (i + seq_len > piece.len) {
                try out.append(allocator, piece[i]);
                i += 1;
                continue;
            }
            const cp = std.unicode.utf8Decode(piece[i .. i + seq_len]) catch {
                try out.append(allocator, piece[i]);
                i += 1;
                continue;
            };
            if (cp < BYTE_BPE_DECODE_TABLE.len) {
                if (BYTE_BPE_DECODE_TABLE[cp]) |raw_byte| {
                    try out.append(allocator, raw_byte);
                } else {
                    try out.appendSlice(allocator, piece[i .. i + seq_len]);
                }
            } else {
                try out.appendSlice(allocator, piece[i .. i + seq_len]);
            }
            i += seq_len;
        }
    }

    return out.toOwnedSlice(allocator);
}

// ============================================================================
// 2. Qwen3AsrHParams
// ============================================================================

pub const Qwen3AsrHParams = struct {
    // Audio encoder
    enc_n_layers: u32 = 18,
    enc_d_model: u32 = 896,
    enc_n_heads: u32 = 14,
    enc_ffn_dim: u32 = 3584,
    enc_downsample_hidden: u32 = 480,
    enc_output_dim: u32 = 1024,
    enc_num_mel_bins: u32 = 128,

    // Causal LM decoder
    dec_n_layers: u32 = 28,
    dec_hidden: u32 = 1024,
    dec_intermediate: u32 = 3072,
    dec_n_heads: u32 = 16,
    dec_n_kv_heads: u32 = 8,
    dec_head_dim: u32 = 128,
    dec_rms_norm_eps: f32 = 1e-6,
    dec_rope_theta: f32 = 1_000_000.0,
    dec_vocab_size: u32 = 151936,
    dec_max_position_embeddings: u32 = 65536,

    // Special & chat-template token IDs
    audio_token_id: u32 = 151676,
    audio_start_id: u32 = 151669,
    audio_end_id: u32 = 151670,
    eos_token_id: u32 = 151645,
    im_start_id: u32 = 151644,
    im_end_id: u32 = 151645,
    system_token_id: u32 = 8948,
    user_token_id: u32 = 872,
    assistant_token_id: u32 = 77091,
    newline_token_id: u32 = 198,

    fn findTokenId(tokens: []const []const u8, piece: []const u8) ?u32 {
        for (tokens, 0..) |t, i| {
            if (std.mem.eql(u8, t, piece)) return @intCast(i);
        }
        return null;
    }

    pub fn fromGguf(g: *const gguf.GenericGguf) !Qwen3AsrHParams {
        const arch = g.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "qwen3_asr")) {
            return error.UnsupportedArchitecture;
        }

        const eos_id = g.getU32("tokenizer.ggml.eos_token_id", 151645);
        const im_start_id = findTokenId(g.tokens, "<|im_start|>") orelse 151644;
        const im_end_id = findTokenId(g.tokens, "<|im_end|>") orelse eos_id;
        const system_id = findTokenId(g.tokens, "system") orelse 8948;
        const user_id = findTokenId(g.tokens, "user") orelse 872;
        const assistant_id = findTokenId(g.tokens, "assistant") orelse 77091;
        const newline_id = findTokenId(g.tokens, "\xC4\x8A") orelse 198; // GPT-2 BPE 'Ċ' (U+010A) -> '\n'

        const hp = Qwen3AsrHParams{
            .enc_n_layers = g.getU32("stt.qwen3_asr.encoder.n_layers", 18),
            .enc_d_model = g.getU32("stt.qwen3_asr.encoder.d_model", 896),
            .enc_n_heads = g.getU32("stt.qwen3_asr.encoder.n_heads", 14),
            .enc_ffn_dim = g.getU32("stt.qwen3_asr.encoder.ffn_dim", 3584),
            .enc_downsample_hidden = g.getU32("stt.qwen3_asr.encoder.downsample_hidden", 480),
            .enc_output_dim = g.getU32("stt.qwen3_asr.encoder.output_dim", 1024),
            .enc_num_mel_bins = g.getU32("stt.qwen3_asr.encoder.num_mel_bins", g.getU32("stt.frontend.num_mels", 128)),
            .dec_n_layers = g.getU32("stt.qwen3_asr.decoder.n_layers", 28),
            .dec_hidden = g.getU32("stt.qwen3_asr.decoder.hidden_size", 1024),
            .dec_intermediate = g.getU32("stt.qwen3_asr.decoder.intermediate_size", 3072),
            .dec_n_heads = g.getU32("stt.qwen3_asr.decoder.n_heads", 16),
            .dec_n_kv_heads = g.getU32("stt.qwen3_asr.decoder.n_kv_heads", 8),
            .dec_head_dim = g.getU32("stt.qwen3_asr.decoder.head_dim", 128),
            .dec_rms_norm_eps = g.getF32("stt.qwen3_asr.decoder.rms_norm_eps", 1e-6),
            .dec_rope_theta = g.getF32("stt.qwen3_asr.decoder.rope_theta", 1_000_000.0),
            .dec_vocab_size = g.getU32("stt.qwen3_asr.decoder.vocab_size", 151936),
            .dec_max_position_embeddings = g.getU32("stt.qwen3_asr.decoder.max_position_embeddings", 65536),
            .audio_token_id = g.getU32("stt.qwen3_asr.audio_token_id", 151676),
            .audio_start_id = g.getU32("stt.qwen3_asr.audio_start_token_id", 151669),
            .audio_end_id = g.getU32("stt.qwen3_asr.audio_end_token_id", 151670),
            .eos_token_id = eos_id,
            .im_start_id = im_start_id,
            .im_end_id = im_end_id,
            .system_token_id = system_id,
            .user_token_id = user_id,
            .assistant_token_id = assistant_id,
            .newline_token_id = newline_id,
        };

        if (hp.enc_n_layers == 0 or hp.enc_d_model == 0 or hp.enc_n_heads == 0 or
            hp.enc_ffn_dim == 0 or hp.enc_downsample_hidden == 0 or hp.enc_output_dim == 0 or
            hp.enc_num_mel_bins == 0)
        {
            return error.InvalidHParams;
        }
        if (hp.enc_d_model % hp.enc_n_heads != 0) return error.InvalidHParams;
        if (hp.enc_output_dim != hp.dec_hidden) return error.InvalidHParams;

        if (hp.dec_n_layers == 0 or hp.dec_hidden == 0 or hp.dec_intermediate == 0 or
            hp.dec_n_heads == 0 or hp.dec_n_kv_heads == 0 or hp.dec_head_dim == 0 or
            hp.dec_vocab_size == 0 or hp.dec_max_position_embeddings == 0)
        {
            return error.InvalidHParams;
        }
        if (hp.dec_head_dim % 2 != 0) return error.InvalidHParams;
        if (hp.dec_n_heads % hp.dec_n_kv_heads != 0) return error.InvalidHParams;

        return hp;
    }

    pub fn specialFilter(self: Qwen3AsrHParams) SpecialTokenFilter {
        return .{
            .eos_token_id = self.eos_token_id,
            .im_start_id = self.im_start_id,
            .im_end_id = self.im_end_id,
            .audio_start_id = self.audio_start_id,
            .audio_end_id = self.audio_end_id,
            .audio_token_id = self.audio_token_id,
        };
    }
};

// ============================================================================
// 3. Audio Encoder Weights & Bidirectional Transformer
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
    conv1_w: []f32,
    conv1_b: ?[]f32,
    conv2_w: []f32,
    conv2_b: ?[]f32,
    conv3_w: []f32,
    conv3_b: ?[]f32,
    conv_out: WeightMatrix,
    conv_out_b: ?[]f32,
    layers: []EncLayerWeights,
    ln_post_w: []f32,
    ln_post_b: []f32,
    proj1: WeightMatrix,
    proj1_b: ?[]f32,
    proj2: WeightMatrix,
    proj2_b: ?[]f32,
};

const OwnedDecoderWeights = struct {
    layers: []causal_lm.LayerWeights,
    final_norm: []f32,
    token_embd: WeightMatrix,
    lm_head: WeightMatrix,
    use_qk_norm: bool,
    tie_word_embeddings: bool,
    // Owned f32 norm slices to free on deinit
    owned_f32: std.ArrayList([]f32),

    fn deinit(self: *OwnedDecoderWeights, allocator: std.mem.Allocator) void {
        for (self.owned_f32.items) |buf| allocator.free(buf);
        self.owned_f32.deinit(allocator);
        allocator.free(self.layers);
        allocator.free(self.final_norm);
    }
};

// ============================================================================
// 4. Transcribe Options & Result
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
// 5. Qwen3AsrModel
// ============================================================================

pub const Qwen3AsrModel = struct {
    allocator: std.mem.Allocator,
    gguf_file: gguf.GenericGguf,
    hp: Qwen3AsrHParams,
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
    ) !Qwen3AsrModel {
        var g = try gguf.GenericGguf.open(allocator, io, path);
        errdefer g.deinit();
        return initFromGenericGguf(allocator, io, g, n_threads);
    }

    pub fn initFromGenericGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        gguf_file: gguf.GenericGguf,
        n_threads: usize,
    ) !Qwen3AsrModel {
        var g = gguf_file;
        errdefer g.deinit();

        const hp = try Qwen3AsrHParams.fromGguf(&g);

        // Load precomputed mel filterbank from GGUF if present, otherwise build Whisper Slaney filterbank
        const expected_mel_len: usize = @as(usize, hp.enc_num_mel_bins) * 201;
        const mel_filters = if (g.getTensor("frontend.mel_filterbank")) |tv| blk: {
            const buf = try tv.copyToF32(allocator);
            errdefer allocator.free(buf);
            if (buf.len != expected_mel_len) return error.InvalidShape;
            break :blk buf;
        } else try audio.buildMelFilterbank(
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

        const enc = try loadEncoderWeights(allocator, &g, hp, &enc_owned_f32);
        errdefer allocator.free(enc.layers);

        var dec = try loadDecoderWeights(allocator, &g, hp);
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
            .gguf_file = g,
            .hp = hp,
            .mel_filters = mel_filters,
            .enc = enc,
            .enc_owned_f32 = enc_owned_f32,
            .dec = dec,
            .pool = pool,
        };
    }

    pub fn deinit(self: *Qwen3AsrModel) void {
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
        self.gguf_file.deinit();
    }

    /// Encode 16 kHz mono PCM into audio embeddings `[n_audio_tokens, dec_hidden]`.
    /// Caller owns the returned slice.
    pub fn encodeAudio(
        self: *const Qwen3AsrModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
    ) !struct { embs: []f32, n_tokens: usize } {
        const n_mels: usize = self.hp.enc_num_mel_bins;
        const ds_hidden: usize = self.hp.enc_downsample_hidden;
        const d_model: usize = self.hp.enc_d_model;
        const ffn_dim: usize = self.hp.enc_ffn_dim;
        const out_dim: usize = self.hp.enc_output_dim;

        var mel = try audio.computeWhisperLogMel(allocator, pcm_16k, self.mel_filters, n_mels);
        defer mel.deinit(allocator);

        // Use actual audio frames (clamped to >= 8 so 3x stride-2 conv2d yields >= 1 token)
        const raw_frames: usize = @max(8, (pcm_16k.len + 159) / 160);
        const t0: usize = @min(mel.n_len, raw_frames);

        // Slice mel-major [n_mels, t0]
        const mel_in = try allocator.alloc(f32, n_mels * t0);
        defer allocator.free(mel_in);
        for (0..n_mels) |m| {
            @memcpy(mel_in[m * t0 ..][0..t0], mel.data[m * mel.n_len ..][0..t0]);
        }

        // 3x Conv2d(k=3, stride=2, pad=1, gelu=true) + flatten [ds_hidden, h3, t_ds] -> [t_ds, ds_hidden * h3]
        const h1 = (n_mels + 1) / 2;
        const w1 = (t0 + 1) / 2;
        const h2 = (h1 + 1) / 2;
        const w2 = (w1 + 1) / 2;
        const h3 = (h2 + 1) / 2;
        const w3 = (w2 + 1) / 2;
        const t_ds = w3;
        const flat_dim = ds_hidden * h3;

        const flat = try allocator.alloc(f32, t_ds * flat_dim);
        defer allocator.free(flat);

        var conv_gpu_ok = false;
        if (ds_hidden % 32 == 0) {
            if (metal_gguf.global()) |gpu| {
                conv_gpu_ok = gpu.runQwen3ConvSubsampler(
                    mel_in,
                    flat,
                    n_mels,
                    t0,
                    ds_hidden,
                    self.enc.conv1_w,
                    self.enc.conv1_b,
                    self.enc.conv2_w,
                    self.enc.conv2_b,
                    self.enc.conv3_w,
                    self.enc.conv3_b,
                );
            }
        }
        if (!conv_gpu_ok) {
            const c1_out = try allocator.alloc(f32, ds_hidden * h1 * w1);
            defer allocator.free(c1_out);
            kernels.conv2dF32Parallel(self.pool, c1_out, mel_in, self.enc.conv1_w, self.enc.conv1_b, 1, n_mels, t0, ds_hidden, 3, 3, 2, 2, 1, 1, true);

            const c2_out = try allocator.alloc(f32, ds_hidden * h2 * w2);
            defer allocator.free(c2_out);
            kernels.conv2dF32Parallel(self.pool, c2_out, c1_out, self.enc.conv2_w, self.enc.conv2_b, ds_hidden, h1, w1, ds_hidden, 3, 3, 2, 2, 1, 1, true);

            const c3_out = try allocator.alloc(f32, ds_hidden * h3 * w3);
            defer allocator.free(c3_out);
            kernels.conv2dF32Parallel(self.pool, c3_out, c2_out, self.enc.conv3_w, self.enc.conv3_b, ds_hidden, h2, w2, ds_hidden, 3, 3, 2, 2, 1, 1, true);

            for (0..t_ds) |t| {
                const dst_row = flat[t * flat_dim ..][0..flat_dim];
                for (0..ds_hidden) |c| {
                    for (0..h3) |f| {
                        dst_row[c * h3 + f] = c3_out[(c * h3 + f) * t_ds + t];
                    }
                }
            }
        }

        // Scratch buffers for encoder transformer
        const x = try allocator.alloc(f32, t_ds * d_model);
        defer allocator.free(x);
        const norm = try allocator.alloc(f32, t_ds * d_model);
        defer allocator.free(norm);
        const q_buf = try allocator.alloc(f32, t_ds * d_model);
        defer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, t_ds * d_model);
        defer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, t_ds * d_model);
        defer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, t_ds * d_model);
        defer allocator.free(attn_out);
        const proj_out = try allocator.alloc(f32, t_ds * d_model);
        defer allocator.free(proj_out);
        const ffn_mid = try allocator.alloc(f32, t_ds * ffn_dim);
        defer allocator.free(ffn_mid);

        const max_in_dim = @max(flat_dim, @max(d_model, ffn_dim));
        const n_chunks = (t_ds + 3) / 4;
        const n_packed = n_chunks * (max_in_dim / 32);
        const packed_act: []PackedAct4 = if (n_packed > 0) try allocator.alloc(PackedAct4, n_packed) else &.{};
        defer if (packed_act.len > 0) allocator.free(packed_act);

        if (self.pool) |p| p.beginBurst();
        defer if (self.pool) |p| p.endBurst();

        // Linear conv_out: [t_ds, flat_dim] -> [t_ds, d_model]
        const conv_out_packed = maybePackEnc(packed_act, flat, t_ds, flat_dim, self.enc.conv_out.needsPackedFor(t_ds));
        self.enc.conv_out.matMul(self.pool, x, flat, conv_out_packed, t_ds, self.enc.conv_out_b);

        // Fast 1-pass Metal GPU Audio Transformer encoder + post-LN + MLP projector
        const enc_head_dim = d_model / self.hp.enc_n_heads;
        if (t_ds >= 8 and enc_head_dim <= 256) {
            if (metal_gguf.global()) |gpu| {
                const layer_descs = try allocator.alloc(metal_gguf.Qwen3LayerDesc, self.enc.layers.len);
                defer allocator.free(layer_descs);
                var all_gpu_ok = true;
                for (self.enc.layers, 0..) |layer, li| {
                    const aq = layer.attn_q.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const ak = layer.attn_k.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const av = layer.attn_v.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const ao = layer.attn_out.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const f1 = layer.fc1.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    const f2 = layer.fc2.toMetalDesc() orelse {
                        all_gpu_ok = false;
                        break;
                    };
                    layer_descs[li] = .{
                        .attn_ln_w = layer.attn_ln_w,
                        .attn_ln_b = layer.attn_ln_b,
                        .attn_q = aq,
                        .attn_q_b = layer.attn_q_b,
                        .attn_k = ak,
                        .attn_k_b = layer.attn_k_b,
                        .attn_v = av,
                        .attn_v_b = layer.attn_v_b,
                        .attn_out = ao,
                        .attn_out_b = layer.attn_out_b,
                        .ffn_ln_w = layer.ffn_ln_w,
                        .ffn_ln_b = layer.ffn_ln_b,
                        .fc1 = f1,
                        .fc1_b = layer.fc1_b,
                        .fc2 = f2,
                        .fc2_b = layer.fc2_b,
                    };
                }
                const p1_desc = self.enc.proj1.toMetalDesc();
                const p2_desc = self.enc.proj2.toMetalDesc();
                if (all_gpu_ok and p1_desc != null and p2_desc != null) {
                    const audio_embs = try allocator.alloc(f32, t_ds * out_dim);
                    errdefer allocator.free(audio_embs);
                    const qcfg = metal_gguf.Qwen3EncConfig{
                        .d_model = d_model,
                        .ffn_dim = ffn_dim,
                        .out_dim = out_dim,
                        .n_heads = self.hp.enc_n_heads,
                        .head_dim = enc_head_dim,
                    };
                    if (gpu.runQwen3Encoder(
                        x,
                        audio_embs,
                        t_ds,
                        qcfg,
                        layer_descs,
                        self.enc.ln_post_w,
                        self.enc.ln_post_b,
                        p1_desc.?,
                        self.enc.proj1_b,
                        p2_desc.?,
                        self.enc.proj2_b,
                    )) {
                        return .{ .embs = audio_embs, .n_tokens = t_ds };
                    }
                    allocator.free(audio_embs);
                }
            }
        }

        // Bidirectional Transformer encoder layers
        for (self.enc.layers) |layer| {
            // Pre-LN (1e-5)
            for (0..t_ds) |t| {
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
                t_ds,
                d_model,
                layer.attn_q.needsPacked() or layer.attn_k.needsPacked() or layer.attn_v.needsPacked(),
            );
            layer.attn_q.matMul(self.pool, q_buf, norm, qkv_packed, t_ds, layer.attn_q_b);
            layer.attn_k.matMul(self.pool, k_buf, norm, qkv_packed, t_ds, layer.attn_k_b);
            layer.attn_v.matMul(self.pool, v_buf, norm, qkv_packed, t_ds, layer.attn_v_b);

            // Bidirectional online softmax attention (fastExp4)
            self.bidirAttention(t_ds, q_buf, k_buf, v_buf, attn_out);

            // Output projection + residual
            const o_packed = maybePackEnc(packed_act, attn_out, t_ds, d_model, layer.attn_out.needsPacked());
            layer.attn_out.matMul(self.pool, proj_out, attn_out, o_packed, t_ds, layer.attn_out_b);
            addInPlace(x, proj_out);

            // Pre-FFN LN (1e-5)
            for (0..t_ds) |t| {
                kernels.layerNorm(
                    norm[t * d_model ..][0..d_model],
                    x[t * d_model ..][0..d_model],
                    layer.ffn_ln_w,
                    layer.ffn_ln_b,
                    1e-5,
                );
            }

            // fc1 + GELU + fc2 + residual
            const fc1_packed = maybePackEnc(packed_act, norm, t_ds, d_model, layer.fc1.needsPacked());
            layer.fc1.matMul(self.pool, ffn_mid, norm, fc1_packed, t_ds, layer.fc1_b);
            kernels.geluExactInPlace(ffn_mid);

            const fc2_packed = maybePackEnc(packed_act, ffn_mid, t_ds, ffn_dim, layer.fc2.needsPacked());
            layer.fc2.matMul(self.pool, proj_out, ffn_mid, fc2_packed, t_ds, layer.fc2_b);
            addInPlace(x, proj_out);
        }

        // ln_post -> proj1 + GELU -> proj2
        for (0..t_ds) |t| {
            kernels.layerNorm(
                norm[t * d_model ..][0..d_model],
                x[t * d_model ..][0..d_model],
                self.enc.ln_post_w,
                self.enc.ln_post_b,
                1e-5,
            );
        }

        const p1_packed = maybePackEnc(packed_act, norm, t_ds, d_model, self.enc.proj1.needsPacked());
        self.enc.proj1.matMul(self.pool, proj_out, norm, p1_packed, t_ds, self.enc.proj1_b);
        kernels.geluExactInPlace(proj_out);

        const audio_embs = try allocator.alloc(f32, t_ds * out_dim);
        errdefer allocator.free(audio_embs);
        const p2_packed = maybePackEnc(packed_act, proj_out, t_ds, d_model, self.enc.proj2.needsPacked());
        self.enc.proj2.matMul(self.pool, audio_embs, proj_out, p2_packed, t_ds, self.enc.proj2_b);

        return .{ .embs = audio_embs, .n_tokens = t_ds };
    }

    /// Transcribe 16 kHz mono PCM audio using long-form chunking (default 30s)
    /// and bounded KV-cache greedy decoding.
    pub fn transcribe(
        self: *const Qwen3AsrModel,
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

        const text = try decodeByteLevelBpe(
            allocator,
            self.gguf_file.tokens,
            all_tokens.items,
            self.hp.specialFilter(),
        );
        errdefer allocator.free(text);

        return .{
            .text = text,
            .tokens = try all_tokens.toOwnedSlice(allocator),
        };
    }

    fn transcribeChunk(
        self: *const Qwen3AsrModel,
        allocator: std.mem.Allocator,
        chunk_pcm: []const f32,
        max_new_tokens: usize,
        out_tokens: *std.ArrayList(u32),
    ) !void {
        const enc_res = try self.encodeAudio(allocator, chunk_pcm);
        defer allocator.free(enc_res.embs);

        const n_audio = enc_res.n_tokens;
        const hidden_dim: usize = self.hp.dec_hidden;

        // Exact Qwen3-ASR chat-template prompt:
        // <|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>[audio_embs]<|audio_end|><|im_end|>\n<|im_start|>assistant\n
        const prefix_ids = [_]u32{
            self.hp.im_start_id,
            self.hp.system_token_id,
            self.hp.newline_token_id,
            self.hp.im_end_id,
            self.hp.newline_token_id,
            self.hp.im_start_id,
            self.hp.user_token_id,
            self.hp.newline_token_id,
            self.hp.audio_start_id,
        };
        const suffix_ids = [_]u32{
            self.hp.audio_end_id,
            self.hp.im_end_id,
            self.hp.newline_token_id,
            self.hp.im_start_id,
            self.hp.assistant_token_id,
            self.hp.newline_token_id,
        };
        const prompt_len = prefix_ids.len + n_audio + suffix_ids.len;

        const max_pos: usize = self.hp.dec_max_position_embeddings;
        const effective_max_seq = @min(max_pos, prompt_len + max_new_tokens);
        if (effective_max_seq < prompt_len) return error.ContextExceeded;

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

        // Assemble prompt embeddings with injected audio embeddings
        const prompt_embs = try allocator.alloc(f32, prompt_len * hidden_dim);
        defer allocator.free(prompt_embs);

        for (prefix_ids, 0..) |tok, i| {
            lm.embedToken(tok, prompt_embs[i * hidden_dim ..][0..hidden_dim]);
        }
        @memcpy(
            prompt_embs[prefix_ids.len * hidden_dim ..][0 .. n_audio * hidden_dim],
            enc_res.embs,
        );
        for (suffix_ids, 0..) |tok, i| {
            const idx = prefix_ids.len + n_audio + i;
            lm.embedToken(tok, prompt_embs[idx * hidden_dim ..][0..hidden_dim]);
        }

        // Prefill prompt + audio embeddings
        const logits = try lm.prefill(prompt_embs, prompt_len);

        const next_emb = try allocator.alloc(f32, hidden_dim);
        defer allocator.free(next_emb);

        const max_gen = @min(max_new_tokens, effective_max_seq - prompt_len);
        const chunk_tok_start = out_tokens.items.len;
        var next_tok = causal_lm.argmax(logits);
        for (0..max_gen) |step| {
            if (next_tok == self.hp.eos_token_id or next_tok == self.hp.im_end_id) break;
            try out_tokens.append(allocator, next_tok);
            if (hasRepetitionLoop(out_tokens.items[chunk_tok_start..])) break;

            if (step + 1 < max_gen) {
                lm.embedToken(next_tok, next_emb);
                next_tok = try lm.decodeStepArgmax(next_emb);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Bidirectional Multi-Head Attention (online softmax + fastExp4)
    // ------------------------------------------------------------------------

    fn bidirAttention(
        self: *const Qwen3AsrModel,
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
// 6. GGUF Weight Loaders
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
    hp: Qwen3AsrHParams,
    owned: *std.ArrayList([]f32),
) !AudioEncoderWeights {
    const ds: usize = hp.enc_downsample_hidden;
    const d_model: usize = hp.enc_d_model;
    const ffn_dim: usize = hp.enc_ffn_dim;
    const out_dim: usize = hp.enc_output_dim;

    const h1 = (hp.enc_num_mel_bins + 1) / 2;
    const h2 = (h1 + 1) / 2;
    const h3 = (h2 + 1) / 2;
    const flat_dim: usize = ds * h3;

    const conv1_w = try loadF32Owned(allocator, g, "enc.conv.0.weight", ds * 1 * 3 * 3, owned);
    const conv1_b = try loadOptionalF32Owned(allocator, g, "enc.conv.0.bias", ds, owned);
    const conv2_w = try loadF32Owned(allocator, g, "enc.conv.1.weight", ds * ds * 3 * 3, owned);
    const conv2_b = try loadOptionalF32Owned(allocator, g, "enc.conv.1.bias", ds, owned);
    const conv3_w = try loadF32Owned(allocator, g, "enc.conv.2.weight", ds * ds * 3 * 3, owned);
    const conv3_b = try loadOptionalF32Owned(allocator, g, "enc.conv.2.bias", ds, owned);

    const conv_out = try loadMatrix(g, "enc.conv_out.weight", d_model, flat_dim);
    const conv_out_b = try loadOptionalF32Owned(allocator, g, "enc.conv_out.bias", d_model, owned);

    const layers = try allocator.alloc(EncLayerWeights, hp.enc_n_layers);
    errdefer allocator.free(layers);

    var name_buf: [128]u8 = undefined;
    for (0..hp.enc_n_layers) |i| {
        const attn_ln_w = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.norm_attn.weight", .{i}) catch unreachable, d_model, owned);
        const attn_ln_b = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.norm_attn.bias", .{i}) catch unreachable, d_model, owned);
        const attn_q = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.attn.q.weight", .{i}) catch unreachable, d_model, d_model);
        const attn_q_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.attn.q.bias", .{i}) catch unreachable, d_model, owned);
        const attn_k = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.attn.k.weight", .{i}) catch unreachable, d_model, d_model);
        const attn_k_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.attn.k.bias", .{i}) catch unreachable, d_model, owned);
        const attn_v = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.attn.v.weight", .{i}) catch unreachable, d_model, d_model);
        const attn_v_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.attn.v.bias", .{i}) catch unreachable, d_model, owned);
        const attn_out = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.attn.out.weight", .{i}) catch unreachable, d_model, d_model);
        const attn_out_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.attn.out.bias", .{i}) catch unreachable, d_model, owned);
        const ffn_ln_w = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.norm_ffn.weight", .{i}) catch unreachable, d_model, owned);
        const ffn_ln_b = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.norm_ffn.bias", .{i}) catch unreachable, d_model, owned);
        const fc1 = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.ffn.fc1.weight", .{i}) catch unreachable, ffn_dim, d_model);
        const fc1_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.ffn.fc1.bias", .{i}) catch unreachable, ffn_dim, owned);
        const fc2 = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.ffn.fc2.weight", .{i}) catch unreachable, d_model, ffn_dim);
        const fc2_b = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "enc.blocks.{d}.ffn.fc2.bias", .{i}) catch unreachable, d_model, owned);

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
    const proj1 = try loadMatrix(g, "enc.proj1.weight", d_model, d_model);
    const proj1_b = try loadOptionalF32Owned(allocator, g, "enc.proj1.bias", d_model, owned);
    const proj2 = try loadMatrix(g, "enc.proj2.weight", out_dim, d_model);
    const proj2_b = try loadOptionalF32Owned(allocator, g, "enc.proj2.bias", out_dim, owned);

    return .{
        .conv1_w = conv1_w,
        .conv1_b = conv1_b,
        .conv2_w = conv2_w,
        .conv2_b = conv2_b,
        .conv3_w = conv3_w,
        .conv3_b = conv3_b,
        .conv_out = conv_out,
        .conv_out_b = conv_out_b,
        .layers = layers,
        .ln_post_w = ln_post_w,
        .ln_post_b = ln_post_b,
        .proj1 = proj1,
        .proj1_b = proj1_b,
        .proj2 = proj2,
        .proj2_b = proj2_b,
    };
}

fn loadDecoderWeights(
    allocator: std.mem.Allocator,
    g: *const gguf.GenericGguf,
    hp: Qwen3AsrHParams,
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

    var use_qk_norm = false;
    var name_buf: [128]u8 = undefined;
    for (0..hp.dec_n_layers) |i| {
        const input_norm = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.norm_attn.weight", .{i}) catch unreachable, hidden, &owned_f32);
        const q_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.attn.q.weight", .{i}) catch unreachable, q_dim, hidden);
        const k_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.attn.k.weight", .{i}) catch unreachable, kv_dim, hidden);
        const v_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.attn.v.weight", .{i}) catch unreachable, kv_dim, hidden);
        const o_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.attn.o.weight", .{i}) catch unreachable, hidden, q_dim);

        const q_norm = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.attn.q_norm.weight", .{i}) catch unreachable, head_dim, &owned_f32);
        const k_norm = try loadOptionalF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.attn.k_norm.weight", .{i}) catch unreachable, head_dim, &owned_f32);
        if (i == 0) {
            use_qk_norm = (q_norm != null and k_norm != null);
        }

        const post_attn_norm = try loadF32Owned(allocator, g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.norm_ffn.weight", .{i}) catch unreachable, hidden, &owned_f32);
        const gate_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.ffn.gate.weight", .{i}) catch unreachable, inter, hidden);
        const up_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.ffn.up.weight", .{i}) catch unreachable, inter, hidden);
        const down_proj = try loadMatrix(g, std.fmt.bufPrint(&name_buf, "dec.blocks.{d}.ffn.down.weight", .{i}) catch unreachable, hidden, inter);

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
// 7. Internal SIMD Helpers
// ============================================================================

/// Repetition loop guard: returns true if a suffix of length `1..16` tokens
/// repeats at least 4 times consecutively at the end of `tokens`.
pub fn hasRepetitionLoop(tokens: []const u32) bool {
    const n = tokens.len;
    const max_period = @min(@as(usize, 16), n / 4);
    var period: usize = 1;
    while (period <= max_period) : (period += 1) {
        const tail = tokens[n - period .. n];
        if (std.mem.eql(u32, tokens[n - 2 * period .. n - period], tail) and
            std.mem.eql(u32, tokens[n - 3 * period .. n - 2 * period], tail) and
            std.mem.eql(u32, tokens[n - 4 * period .. n - 3 * period], tail))
        {
            return true;
        }
    }
    return false;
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
// 8. Unit Tests
// ============================================================================

/// Helper: encode raw bytes into GPT-2 byte-level BPE UTF-8 string (for tests).
fn testBytesToBpePiece(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    // Build forward table from BYTE_BPE_DECODE_TABLE
    var fwd: [256]u21 = undefined;
    for (BYTE_BPE_DECODE_TABLE, 0..) |maybe_b, cp| {
        if (maybe_b) |b| fwd[b] = @intCast(cp);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var buf: [4]u8 = undefined;
    for (raw) |b| {
        const n = std.unicode.utf8Encode(fwd[b], &buf) catch unreachable;
        try out.appendSlice(allocator, buf[0..n]);
    }
    return out.toOwnedSlice(allocator);
}

test "decodeByteLevelBpe: ASCII with space, Cyrillic, split UTF-8, and special token filtering" {
    const alloc = std.testing.allocator;

    // (a) Pure ASCII with Ġ (U+0120 -> 0x20)
    const p_hello = try testBytesToBpePiece(alloc, "Hello");
    defer alloc.free(p_hello);
    const p_world = try testBytesToBpePiece(alloc, " world!");
    defer alloc.free(p_world);

    // (b) Cyrillic word "привет"
    const p_privet = try testBytesToBpePiece(alloc, "привет");
    defer alloc.free(p_privet);

    // (c) Cyrillic UTF-8 character 'я' (0xD1 0x8F) split across two tokens
    const p_split1 = try testBytesToBpePiece(alloc, &[_]u8{0xD1});
    defer alloc.free(p_split1);
    const p_split2 = try testBytesToBpePiece(alloc, &[_]u8{0x8F});
    defer alloc.free(p_split2);

    const vocab = [_][]const u8{
        p_hello, // 0
        p_world, // 1
        p_privet, // 2
        p_split1, // 3
        p_split2, // 4
        "<|im_start|>", // 5
        "<|im_end|>", // 6
        "<|audio_start|>", // 7
        "<|audio_end|>", // 8
        "<|audio_pad|>", // 9
    };

    const special = SpecialTokenFilter{
        .eos_token_id = 6,
        .im_start_id = 5,
        .im_end_id = 6,
        .audio_start_id = 7,
        .audio_end_id = 8,
        .audio_token_id = 9,
    };

    // (a) ASCII
    const ascii_out = try decodeByteLevelBpe(alloc, &vocab, &[_]u32{ 0, 1 }, special);
    defer alloc.free(ascii_out);
    try std.testing.expectEqualStrings("Hello world!", ascii_out);

    // (b) Cyrillic
    const cyr_out = try decodeByteLevelBpe(alloc, &vocab, &[_]u32{2}, special);
    defer alloc.free(cyr_out);
    try std.testing.expectEqualStrings("привет", cyr_out);

    // (c) Split UTF-8 across two tokens
    const split_out = try decodeByteLevelBpe(alloc, &vocab, &[_]u32{ 3, 4 }, special);
    defer alloc.free(split_out);
    try std.testing.expectEqualStrings("я", split_out);

    // (d) Special-token filtering
    const filt_out = try decodeByteLevelBpe(alloc, &vocab, &[_]u32{ 5, 7, 9, 8, 2, 1, 6 }, special);
    defer alloc.free(filt_out);
    try std.testing.expectEqualStrings("привет world!", filt_out);
}

// ----------------------------------------------------------------------------
// Synthetic GGUF v3 builder for unit tests
// ----------------------------------------------------------------------------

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

test "Qwen3AsrHParams.fromGguf rejects wrong architecture" {
    const alloc = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);

    try buf.appendSlice(alloc, "GGUF");
    try appendU32(&buf, alloc, 3); // version
    try appendU64(&buf, alloc, 0); // n_tensors
    try appendU64(&buf, alloc, 1); // n_kv
    try appendKvStr(&buf, alloc, "general.architecture", "gigaam");

    const aligned = std.mem.alignForward(usize, buf.items.len, 32);
    while (buf.items.len < aligned) try buf.append(alloc, 0);

    var g = try gguf.GenericGguf.initFromBytes(alloc, buf.items);
    defer g.deinit();

    try std.testing.expectError(error.UnsupportedArchitecture, Qwen3AsrHParams.fromGguf(&g));
}

fn buildTinyQwen3AsrGguf(alloc: std.mem.Allocator) ![]u8 {
    // Tiny config: enc_n_layers=1, dec_n_layers=1, enc_d_model=16, dec_hidden=16, ds_hidden=4, n_mels=8, vocab=32
    const enc_n_layers: u32 = 1;
    const enc_d_model: u32 = 16;
    const enc_n_heads: u32 = 2;
    const enc_ffn_dim: u32 = 32;
    const ds_hidden: u32 = 4;
    const enc_output_dim: u32 = 16;
    const n_mels: u32 = 8; // 8 -> 4 -> 2 -> 1 => flat_dim = ds_hidden * 1 = 4

    const dec_n_layers: u32 = 1;
    const dec_hidden: u32 = 16;
    const dec_inter: u32 = 32;
    const dec_n_heads: u32 = 2;
    const dec_n_kv_heads: u32 = 1;
    const dec_head_dim: u32 = 8;
    const dec_vocab: u32 = 32;

    const TensorSpec = struct {
        name: []const u8,
        dims: [4]u64,
        n_dims: u32,
        n_elems: usize,
        fill_one: bool,
    };

    const specs = [_]TensorSpec{
        // Encoder convs
        .{ .name = "enc.conv.0.weight", .dims = .{ 3, 3, 1, ds_hidden }, .n_dims = 4, .n_elems = ds_hidden * 1 * 9, .fill_one = false },
        .{ .name = "enc.conv.0.bias", .dims = .{ ds_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = ds_hidden, .fill_one = false },
        .{ .name = "enc.conv.1.weight", .dims = .{ 3, 3, ds_hidden, ds_hidden }, .n_dims = 4, .n_elems = ds_hidden * ds_hidden * 9, .fill_one = false },
        .{ .name = "enc.conv.1.bias", .dims = .{ ds_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = ds_hidden, .fill_one = false },
        .{ .name = "enc.conv.2.weight", .dims = .{ 3, 3, ds_hidden, ds_hidden }, .n_dims = 4, .n_elems = ds_hidden * ds_hidden * 9, .fill_one = false },
        .{ .name = "enc.conv.2.bias", .dims = .{ ds_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = ds_hidden, .fill_one = false },
        .{ .name = "enc.conv_out.weight", .dims = .{ ds_hidden, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * ds_hidden, .fill_one = false },
        .{ .name = "enc.conv_out.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        // Encoder block 0
        .{ .name = "enc.blocks.0.norm_attn.weight", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = true },
        .{ .name = "enc.blocks.0.norm_attn.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.attn.q.weight", .dims = .{ enc_d_model, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.attn.q.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.attn.k.weight", .dims = .{ enc_d_model, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.attn.k.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.attn.v.weight", .dims = .{ enc_d_model, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.attn.v.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.attn.out.weight", .dims = .{ enc_d_model, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.attn.out.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.norm_ffn.weight", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = true },
        .{ .name = "enc.blocks.0.norm_ffn.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.ffn.fc1.weight", .dims = .{ enc_d_model, enc_ffn_dim, 1, 1 }, .n_dims = 2, .n_elems = enc_ffn_dim * enc_d_model, .fill_one = false },
        .{ .name = "enc.blocks.0.ffn.fc1.bias", .dims = .{ enc_ffn_dim, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_ffn_dim, .fill_one = false },
        .{ .name = "enc.blocks.0.ffn.fc2.weight", .dims = .{ enc_ffn_dim, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_ffn_dim, .fill_one = false },
        .{ .name = "enc.blocks.0.ffn.fc2.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        // Encoder post
        .{ .name = "enc.ln_post.weight", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = true },
        .{ .name = "enc.ln_post.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.proj1.weight", .dims = .{ enc_d_model, enc_d_model, 1, 1 }, .n_dims = 2, .n_elems = enc_d_model * enc_d_model, .fill_one = false },
        .{ .name = "enc.proj1.bias", .dims = .{ enc_d_model, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_d_model, .fill_one = false },
        .{ .name = "enc.proj2.weight", .dims = .{ enc_d_model, enc_output_dim, 1, 1 }, .n_dims = 2, .n_elems = enc_output_dim * enc_d_model, .fill_one = false },
        .{ .name = "enc.proj2.bias", .dims = .{ enc_output_dim, 1, 1, 1 }, .n_dims = 1, .n_elems = enc_output_dim, .fill_one = false },
        // Decoder
        .{ .name = "dec.token_embd.weight", .dims = .{ dec_hidden, dec_vocab, 1, 1 }, .n_dims = 2, .n_elems = dec_vocab * dec_hidden, .fill_one = false },
        .{ .name = "dec.output_norm.weight", .dims = .{ dec_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = dec_hidden, .fill_one = true },
        .{ .name = "dec.blocks.0.norm_attn.weight", .dims = .{ dec_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = dec_hidden, .fill_one = true },
        .{ .name = "dec.blocks.0.attn.q.weight", .dims = .{ dec_hidden, dec_n_heads * dec_head_dim, 1, 1 }, .n_dims = 2, .n_elems = dec_n_heads * dec_head_dim * dec_hidden, .fill_one = false },
        .{ .name = "dec.blocks.0.attn.k.weight", .dims = .{ dec_hidden, dec_n_kv_heads * dec_head_dim, 1, 1 }, .n_dims = 2, .n_elems = dec_n_kv_heads * dec_head_dim * dec_hidden, .fill_one = false },
        .{ .name = "dec.blocks.0.attn.v.weight", .dims = .{ dec_hidden, dec_n_kv_heads * dec_head_dim, 1, 1 }, .n_dims = 2, .n_elems = dec_n_kv_heads * dec_head_dim * dec_hidden, .fill_one = false },
        .{ .name = "dec.blocks.0.attn.o.weight", .dims = .{ dec_n_heads * dec_head_dim, dec_hidden, 1, 1 }, .n_dims = 2, .n_elems = dec_hidden * dec_n_heads * dec_head_dim, .fill_one = false },
        .{ .name = "dec.blocks.0.attn.q_norm.weight", .dims = .{ dec_head_dim, 1, 1, 1 }, .n_dims = 1, .n_elems = dec_head_dim, .fill_one = true },
        .{ .name = "dec.blocks.0.attn.k_norm.weight", .dims = .{ dec_head_dim, 1, 1, 1 }, .n_dims = 1, .n_elems = dec_head_dim, .fill_one = true },
        .{ .name = "dec.blocks.0.norm_ffn.weight", .dims = .{ dec_hidden, 1, 1, 1 }, .n_dims = 1, .n_elems = dec_hidden, .fill_one = true },
        .{ .name = "dec.blocks.0.ffn.gate.weight", .dims = .{ dec_hidden, dec_inter, 1, 1 }, .n_dims = 2, .n_elems = dec_inter * dec_hidden, .fill_one = false },
        .{ .name = "dec.blocks.0.ffn.up.weight", .dims = .{ dec_hidden, dec_inter, 1, 1 }, .n_dims = 2, .n_elems = dec_inter * dec_hidden, .fill_one = false },
        .{ .name = "dec.blocks.0.ffn.down.weight", .dims = .{ dec_inter, dec_hidden, 1, 1 }, .n_dims = 2, .n_elems = dec_hidden * dec_inter, .fill_one = false },
    };

    var vocab_items: [dec_vocab][]const u8 = undefined;
    for (0..dec_vocab) |i| vocab_items[i] = "a";
    vocab_items[1] = "hi";
    vocab_items[2] = "!";
    vocab_items[22] = "system";
    vocab_items[23] = "user";
    vocab_items[24] = "assistant";
    vocab_items[25] = "\xC4\x8A"; // 'Ċ'
    vocab_items[26] = "<|im_start|>";
    vocab_items[27] = "<|im_end|>";

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(alloc);

    try buf.appendSlice(alloc, "GGUF");
    try appendU32(&buf, alloc, 3);
    try appendU64(&buf, alloc, specs.len);
    try appendU64(&buf, alloc, 23); // n_kv

    try appendKvStr(&buf, alloc, "general.architecture", "qwen3_asr");
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.encoder.n_layers", enc_n_layers);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.encoder.d_model", enc_d_model);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.encoder.n_heads", enc_n_heads);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.encoder.ffn_dim", enc_ffn_dim);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.encoder.downsample_hidden", ds_hidden);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.encoder.output_dim", enc_output_dim);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.encoder.num_mel_bins", n_mels);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.decoder.n_layers", dec_n_layers);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.decoder.hidden_size", dec_hidden);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.decoder.intermediate_size", dec_inter);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.decoder.n_heads", dec_n_heads);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.decoder.n_kv_heads", dec_n_kv_heads);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.decoder.head_dim", dec_head_dim);
    try appendKvF32(&buf, alloc, "stt.qwen3_asr.decoder.rms_norm_eps", 1e-6);
    try appendKvF32(&buf, alloc, "stt.qwen3_asr.decoder.rope_theta", 10000.0);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.decoder.vocab_size", dec_vocab);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.decoder.max_position_embeddings", 256);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.audio_token_id", 28);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.audio_start_token_id", 29);
    try appendKvU32(&buf, alloc, "stt.qwen3_asr.audio_end_token_id", 30);
    try appendKvU32(&buf, alloc, "tokenizer.ggml.eos_token_id", 31);
    try appendKvStrArray(&buf, alloc, "tokenizer.ggml.tokens", &vocab_items);

    // Tensor info headers
    var offset: u64 = 0;
    for (specs) |sp| {
        try appendStr(&buf, alloc, sp.name);
        try appendU32(&buf, alloc, sp.n_dims);
        for (0..sp.n_dims) |d| try appendU64(&buf, alloc, sp.dims[d]);
        try appendU32(&buf, alloc, @intFromEnum(gguf.GgmlType.f32));
        try appendU64(&buf, alloc, offset);
        offset += @as(u64, sp.n_elems) * 4;
    }

    // Align to 32 bytes
    const aligned = std.mem.alignForward(usize, buf.items.len, 32);
    while (buf.items.len < aligned) try buf.append(alloc, 0);

    // Tensor data (deterministic pseudo-random small f32 weights)
    var seed: u64 = 0x1234_5678_9abc_def0;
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

test "Qwen3AsrModel synthetic tiny end-to-end + 1t == 4t bitwise determinism" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const gguf_bytes = try buildTinyQwen3AsrGguf(alloc);
    defer alloc.free(gguf_bytes);

    // Synthetic 0.1s sine wave at 16 kHz (1600 samples)
    const pcm = try alloc.alloc(f32, 1600);
    defer alloc.free(pcm);
    for (pcm, 0..) |*s, i| {
        s.* = 0.25 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    }

    const g1 = try gguf.GenericGguf.initFromBytes(alloc, gguf_bytes);
    var m1 = try Qwen3AsrModel.initFromGenericGguf(alloc, io, g1, 1);
    defer m1.deinit();

    const g4 = try gguf.GenericGguf.initFromBytes(alloc, gguf_bytes);
    var m4 = try Qwen3AsrModel.initFromGenericGguf(alloc, io, g4, 4);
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

test "qwen3_asr: hasRepetitionLoop detects suffix repeats of length 1..16 (>= 4x)" {
    try std.testing.expect(!hasRepetitionLoop(&[_]u32{ 5, 5, 5 }));
    try std.testing.expect(hasRepetitionLoop(&[_]u32{ 5, 5, 5, 5 }));
    try std.testing.expect(hasRepetitionLoop(&[_]u32{ 1, 2, 3, 7, 8, 7, 8, 7, 8, 7, 8 }));
    try std.testing.expect(!hasRepetitionLoop(&[_]u32{ 1, 2, 7, 8, 7, 8, 7, 8 }));

    var p16: [64]u32 = undefined;
    for (0..4) |rep| {
        for (0..16) |k| p16[rep * 16 + k] = @intCast(100 + k);
    }
    try std.testing.expect(hasRepetitionLoop(&p16));
    try std.testing.expect(!hasRepetitionLoop(p16[0..63]));
}
