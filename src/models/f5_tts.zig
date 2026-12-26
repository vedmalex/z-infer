const std = @import("std");
const safetensors = @import("../core/safetensors.zig");

pub const Config = struct {
    mel_dim: usize = 100,
    text_dim: usize = 512,
    dim: usize = 1024,
    depth: usize = 22,
    heads: usize = 16,
    head_dim: usize = 64,
    ff_dim: usize = 2048,
    text_conv_layers: usize = 4,
    text_conv_intermediate: usize = 1024,
    time_freq_dim: usize = 256,
    pos_conv_kernel: usize = 31,
    pos_conv_groups: usize = 16,
    max_seq_len: usize = 65536,
};

pub const default_config = Config{};

pub const SampleOptions = struct {
    speed: f32 = 1.0,
    nfe_steps: usize = 32,
    cfg_strength: f32 = 2.0,
    sway_sampling_coef: f32 = -1.0,
    seed: u64 = 42,
    normalize_em_dash: bool = true,
};

// ============================================================================
// Dynamic Tokenizer (vocab.txt + <ipa>...</ipa> longest-match)
// ============================================================================

pub const Vocab = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    tokens: std.StringHashMapUnmanaged(u32) = .{},
    max_token_bytes: usize = 0,
    has_multi_char_tokens: bool = false,
    count: usize = 0,

    pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Vocab {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);
        const stat = try file.stat(io);
        const size: usize = std.math.cast(usize, stat.size) orelse return error.FileTooLarge;
        const buf = try allocator.alloc(u8, size);
        defer allocator.free(buf);
        const n = try file.readPositionalAll(io, buf, 0);
        return loadFromBytes(allocator, buf[0..n]);
    }

    pub fn loadFromBytes(allocator: std.mem.Allocator, raw_bytes: []const u8) !Vocab {
        var bytes = raw_bytes;
        if (bytes.len >= 3 and bytes[0] == 0xEF and bytes[1] == 0xBB and bytes[2] == 0xBF) {
            bytes = bytes[3..];
        }

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const arena_alloc = arena.allocator();

        var tokens: std.StringHashMapUnmanaged(u32) = .{};
        errdefer tokens.deinit(allocator);

        var max_token_bytes: usize = 0;
        var has_multi_char_tokens: bool = false;
        var line_idx: usize = 0;

        var start: usize = 0;
        while (start < bytes.len) {
            const nl_pos = std.mem.indexOfScalarPos(u8, bytes, start, '\n') orelse bytes.len;
            var line = bytes[start..nl_pos];
            if (line.len > 0 and line[line.len - 1] == '\r') {
                line = line[0 .. line.len - 1];
            }

            const id: u32 = @intCast(line_idx + 1); // 0 is reserved for filler
            const key = try arena_alloc.dupe(u8, line);
            if (!tokens.contains(key)) {
                try tokens.put(allocator, key, id);
            }
            if (line.len > max_token_bytes) max_token_bytes = line.len;
            if (countUtf8Codepoints(line) > 1) has_multi_char_tokens = true;

            line_idx += 1;
            start = if (nl_pos < bytes.len) nl_pos + 1 else bytes.len;
        }

        return .{
            .allocator = allocator,
            .arena = arena,
            .tokens = tokens,
            .max_token_bytes = max_token_bytes,
            .has_multi_char_tokens = has_multi_char_tokens,
            .count = line_idx,
        };
    }

    pub fn deinit(self: *Vocab) void {
        self.tokens.deinit(self.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn lookup(self: *const Vocab, token: []const u8) ?u32 {
        return self.tokens.get(token);
    }

    /// Tokenize UTF-8 text into 1-based token IDs (`0` = filler/unknown).
    /// Supports `<ipa>...</ipa>` spans via greedy longest-match against `vocab.txt`.
    /// For base checkpoints without IPA tokens, `<ipa>` and `</ipa>` tags are stripped
    /// and the inner text is tokenized normally.
    pub fn tokenize(
        self: *const Vocab,
        allocator: std.mem.Allocator,
        raw_text: []const u8,
        normalize_em_dash: bool,
    ) ![]u32 {
        var text = raw_text;
        if (text.len >= 3 and text[0] == 0xEF and text[1] == 0xBB and text[2] == 0xBF) {
            text = text[3..];
        }

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);

        var i: usize = 0;
        while (i < text.len) {
            if (std.mem.startsWith(u8, text[i..], "<ipa>")) {
                const content_start = i + 5;
                if (std.mem.indexOfPos(u8, text, content_start, "</ipa>")) |close_pos| {
                    const inner = text[content_start..close_pos];
                    try self.tokenizeGreedyLongestMatch(allocator, inner, normalize_em_dash, &out);
                    i = close_pos + 6;
                    continue;
                }
            }
            // Strip stray </ipa> or <ipa> tags if unmatched
            if (std.mem.startsWith(u8, text[i..], "</ipa>")) {
                i += 6;
                continue;
            }

            const cp_len = utf8SeqLen(text[i]);
            const end = @min(i + cp_len, text.len);
            const slice = text[i..end];

            if (normalize_em_dash and std.mem.eql(u8, slice, "\xE2\x80\x94")) {
                try out.append(allocator, self.tokens.get(",") orelse 0);
            } else {
                try out.append(allocator, self.tokens.get(slice) orelse 0);
            }
            i = end;
        }

        return out.toOwnedSlice(allocator);
    }

    fn tokenizeGreedyLongestMatch(
        self: *const Vocab,
        allocator: std.mem.Allocator,
        inner: []const u8,
        normalize_em_dash: bool,
        out: *std.ArrayList(u32),
    ) !void {
        var pos: usize = 0;
        while (pos < inner.len) {
            const max_end = @min(inner.len, pos + self.max_token_bytes);
            var matched_len: usize = 0;
            var matched_id: u32 = 0;

            // Collect valid UTF-8 codepoint boundaries within [pos, max_end]
            // and check from longest to shortest.
            var end = max_end;
            while (end > pos) {
                // Ensure `end` is at a UTF-8 codepoint boundary
                if (end < inner.len and (inner[end] & 0xC0) == 0x80) {
                    end -= 1;
                    continue;
                }
                if (self.tokens.get(inner[pos..end])) |id| {
                    matched_len = end - pos;
                    matched_id = id;
                    break;
                }
                end -= 1;
            }

            if (matched_len > 0) {
                try out.append(allocator, matched_id);
                pos += matched_len;
            } else {
                const cp_len = utf8SeqLen(inner[pos]);
                const next = @min(pos + cp_len, inner.len);
                const slice = inner[pos..next];
                if (normalize_em_dash and std.mem.eql(u8, slice, "\xE2\x80\x94")) {
                    try out.append(allocator, self.tokens.get(",") orelse 0);
                } else {
                    try out.append(allocator, self.tokens.get(slice) orelse 0);
                }
                pos = next;
            }
        }
    }
};

fn utf8SeqLen(first_byte: u8) usize {
    return std.unicode.utf8ByteSequenceLength(first_byte) catch 1;
}

fn countUtf8Codepoints(s: []const u8) usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        i += utf8SeqLen(s[i]);
        count += 1;
    }
    return count;
}

// ============================================================================
// Duration Calculation & Deterministic PRNG (xoshiro256++ + Box-Muller)
// ============================================================================

pub fn computeDuration(
    ref_mel_len: usize,
    ref_text_len: usize,
    gen_text_len: usize,
    speed: f32,
) error{ InvalidSpeed, InvalidRefMel }!usize {
    if (!std.math.isFinite(speed) or speed <= 0.0) return error.InvalidSpeed;
    if (ref_mel_len == 0) return error.InvalidRefMel;

    const ref_text_eff: f64 = @floatFromInt(@max(ref_text_len, 1));
    const gen_frames_f: f64 = (@as(f64, @floatFromInt(ref_mel_len)) / ref_text_eff) *
        @as(f64, @floatFromInt(gen_text_len)) / @as(f64, speed);

    const gen_frames: usize = if (gen_frames_f <= 0.0)
        0
    else if (gen_frames_f >= @as(f64, @floatFromInt(default_config.max_seq_len)))
        default_config.max_seq_len
    else
        @intFromFloat(@floor(gen_frames_f));

    const total_text_len = ref_text_len +| gen_text_len;
    const min_dur = @max(total_text_len, ref_mel_len) +| 1;
    const raw_total = ref_mel_len +| gen_frames;
    const total = @max(min_dur, raw_total);
    return @min(total, default_config.max_seq_len);
}

pub const Xoshiro256PlusPlus = struct {
    s: [4]u64,
    has_spare: bool = false,
    spare: f32 = 0.0,

    pub fn init(seed: u64) Xoshiro256PlusPlus {
        var z = seed;
        var s: [4]u64 = undefined;
        for (&s) |*slot| {
            z +%= 0x9e3779b97f4a7c15;
            var x = z;
            x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
            x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
            slot.* = x ^ (x >> 31);
        }
        return .{ .s = s };
    }

    pub inline fn nextU64(self: *Xoshiro256PlusPlus) u64 {
        const result = std.math.rotl(u64, self.s[0] +% self.s[3], 23) +% self.s[0];
        const t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = std.math.rotl(u64, self.s[3], 45);
        return result;
    }

    /// Uniform f64 in (0, 1]
    pub inline fn nextUniformOpen0(self: *Xoshiro256PlusPlus) f64 {
        // Use top 53 bits for IEEE-754 double precision
        const u: f64 = @as(f64, @floatFromInt(self.nextU64() >> 11)) * (1.0 / 9007199254740992.0);
        return if (u <= 0.0) 1e-16 else u;
    }

    /// Standard normal N(0, 1) via Box-Muller transform.
    pub fn nextNormalF32(self: *Xoshiro256PlusPlus) f32 {
        if (self.has_spare) {
            self.has_spare = false;
            return self.spare;
        }
        const u_1 = self.nextUniformOpen0();
        const u_2 = self.nextUniformOpen0();
        const r = @sqrt(-2.0 * @log(u_1));
        const theta = 2.0 * std.math.pi * u_2;
        self.spare = @floatCast(r * @sin(theta));
        self.has_spare = true;
        return @floatCast(r * @cos(theta));
    }

    pub fn fillNormal(self: *Xoshiro256PlusPlus, out: []f32) void {
        for (out) |*v| v.* = self.nextNormalF32();
    }
};

// ============================================================================
// Weight Structures (zero-copy views into mmap'd safetensors)
// ============================================================================

const F32Ptr = [*]align(1) const f32;

const Linear = struct {
    weight: F32Ptr, // [out_dim, in_dim]
    bias: F32Ptr, // [out_dim]
    in_dim: usize,
    out_dim: usize,
};

const LayerNormAffine = struct {
    weight: F32Ptr, // [dim]
    bias: F32Ptr, // [dim]
    dim: usize,
};

const ConvNeXtV2Weights = struct {
    dwconv_w: F32Ptr, // [512, 1, 7]
    dwconv_b: F32Ptr, // [512]
    norm: LayerNormAffine, // [512]
    pwconv1: Linear, // 512 -> 1024
    grn_gamma: F32Ptr, // [1024]
    grn_beta: F32Ptr, // [1024]
    pwconv2: Linear, // 1024 -> 512
};

const TextEmbedWeights = struct {
    weight: F32Ptr, // [vocab_size + 1, 512]
    vocab_rows: usize, // vocab_size + 1
    blocks: [4]ConvNeXtV2Weights,
};

const InputEmbedWeights = struct {
    proj: Linear, // 712 -> 1024
    conv0_w: F32Ptr, // [1024, 64, 31]
    conv0_b: F32Ptr, // [1024]
    conv2_w: F32Ptr, // [1024, 64, 31]
    conv2_b: F32Ptr, // [1024]
};

const TimeEmbedWeights = struct {
    mlp0: Linear, // 256 -> 1024
    mlp2: Linear, // 1024 -> 1024
};

const DiTBlockWeights = struct {
    attn_norm: Linear, // 1024 -> 6144
    to_q: Linear, // 1024 -> 1024
    to_k: Linear, // 1024 -> 1024
    to_v: Linear, // 1024 -> 1024
    to_out: Linear, // 1024 -> 1024
    ff0: Linear, // 1024 -> 2048
    ff2: Linear, // 2048 -> 1024
};

pub const F5TtsModel = struct {
    allocator: std.mem.Allocator,
    sf: safetensors.SafetensorsFile,
    cfg: Config,
    text_embed: TextEmbedWeights,
    input_embed: InputEmbedWeights,
    time_embed: TimeEmbedWeights,
    rotary_inv_freq: [32]f32,
    blocks: [22]DiTBlockWeights,
    norm_out: Linear, // 1024 -> 2048
    proj_out: Linear, // 1024 -> 100

    pub fn load(allocator: std.mem.Allocator, io: std.Io, safetensors_path: []const u8) !F5TtsModel {
        var sf = try safetensors.SafetensorsFile.open(allocator, io, safetensors_path);
        errdefer sf.deinit();

        const cfg = default_config;

        // Dynamic vocab size from text_embed.text_embed.weight.shape[0]
        const te_info = try sf.requireTensor("ema_model.transformer.text_embed.text_embed.weight");
        if (te_info.dtype != .f32 or te_info.n_dims != 2 or te_info.dims[1] != cfg.text_dim) {
            return error.InvalidTensorShape;
        }
        const vocab_rows = te_info.dims[0];
        if (vocab_rows < 2) return error.InvalidTensorShape;

        var text_blocks: [4]ConvNeXtV2Weights = undefined;
        var name_buf: [128]u8 = undefined;
        for (0..4) |b| {
            text_blocks[b] = .{
                .dwconv_w = try requireF32(&sf, fmtName(&name_buf, "ema_model.transformer.text_embed.text_blocks.{d}.dwconv.weight", .{b}), cfg.text_dim * 7),
                .dwconv_b = try requireF32(&sf, fmtName(&name_buf, "ema_model.transformer.text_embed.text_blocks.{d}.dwconv.bias", .{b}), cfg.text_dim),
                .norm = .{
                    .weight = try requireF32(&sf, fmtName(&name_buf, "ema_model.transformer.text_embed.text_blocks.{d}.norm.weight", .{b}), cfg.text_dim),
                    .bias = try requireF32(&sf, fmtName(&name_buf, "ema_model.transformer.text_embed.text_blocks.{d}.norm.bias", .{b}), cfg.text_dim),
                    .dim = cfg.text_dim,
                },
                .pwconv1 = try loadLinear(&sf, fmtName(&name_buf, "ema_model.transformer.text_embed.text_blocks.{d}.pwconv1", .{b}), cfg.text_dim, cfg.text_conv_intermediate),
                .grn_gamma = try requireF32(&sf, fmtName(&name_buf, "ema_model.transformer.text_embed.text_blocks.{d}.grn.gamma", .{b}), cfg.text_conv_intermediate),
                .grn_beta = try requireF32(&sf, fmtName(&name_buf, "ema_model.transformer.text_embed.text_blocks.{d}.grn.beta", .{b}), cfg.text_conv_intermediate),
                .pwconv2 = try loadLinear(&sf, fmtName(&name_buf, "ema_model.transformer.text_embed.text_blocks.{d}.pwconv2", .{b}), cfg.text_conv_intermediate, cfg.text_dim),
            };
        }

        const inv_freq_ptr = try requireF32(&sf, "ema_model.transformer.rotary_embed.inv_freq", cfg.head_dim / 2);
        var rotary_inv_freq: [32]f32 = undefined;
        for (0..32) |i| rotary_inv_freq[i] = inv_freq_ptr[i];

        const pos_in_per_group = cfg.dim / cfg.pos_conv_groups;
        const pos_w_elems = cfg.dim * pos_in_per_group * cfg.pos_conv_kernel;

        const input_embed = InputEmbedWeights{
            .proj = try loadLinear(&sf, "ema_model.transformer.input_embed.proj", cfg.mel_dim * 2 + cfg.text_dim, cfg.dim),
            .conv0_w = try requireF32(&sf, "ema_model.transformer.input_embed.conv_pos_embed.conv1d.0.weight", pos_w_elems),
            .conv0_b = try requireF32(&sf, "ema_model.transformer.input_embed.conv_pos_embed.conv1d.0.bias", cfg.dim),
            .conv2_w = try requireF32(&sf, "ema_model.transformer.input_embed.conv_pos_embed.conv1d.2.weight", pos_w_elems),
            .conv2_b = try requireF32(&sf, "ema_model.transformer.input_embed.conv_pos_embed.conv1d.2.bias", cfg.dim),
        };

        const time_embed = TimeEmbedWeights{
            .mlp0 = try loadLinear(&sf, "ema_model.transformer.time_embed.time_mlp.0", cfg.time_freq_dim, cfg.dim),
            .mlp2 = try loadLinear(&sf, "ema_model.transformer.time_embed.time_mlp.2", cfg.dim, cfg.dim),
        };

        var blocks: [22]DiTBlockWeights = undefined;
        for (0..22) |i| {
            blocks[i] = .{
                .attn_norm = try loadLinear(&sf, fmtName(&name_buf, "ema_model.transformer.transformer_blocks.{d}.attn_norm.linear", .{i}), cfg.dim, cfg.dim * 6),
                .to_q = try loadLinear(&sf, fmtName(&name_buf, "ema_model.transformer.transformer_blocks.{d}.attn.to_q", .{i}), cfg.dim, cfg.dim),
                .to_k = try loadLinear(&sf, fmtName(&name_buf, "ema_model.transformer.transformer_blocks.{d}.attn.to_k", .{i}), cfg.dim, cfg.dim),
                .to_v = try loadLinear(&sf, fmtName(&name_buf, "ema_model.transformer.transformer_blocks.{d}.attn.to_v", .{i}), cfg.dim, cfg.dim),
                .to_out = try loadLinear(&sf, fmtName(&name_buf, "ema_model.transformer.transformer_blocks.{d}.attn.to_out.0", .{i}), cfg.dim, cfg.dim),
                .ff0 = try loadLinear(&sf, fmtName(&name_buf, "ema_model.transformer.transformer_blocks.{d}.ff.ff.0.0", .{i}), cfg.dim, cfg.ff_dim),
                .ff2 = try loadLinear(&sf, fmtName(&name_buf, "ema_model.transformer.transformer_blocks.{d}.ff.ff.2", .{i}), cfg.ff_dim, cfg.dim),
            };
        }

        const norm_out = try loadLinear(&sf, "ema_model.transformer.norm_out.linear", cfg.dim, cfg.dim * 2);
        const proj_out = try loadLinear(&sf, "ema_model.transformer.proj_out", cfg.dim, cfg.mel_dim);

        return .{
            .allocator = allocator,
            .sf = sf,
            .cfg = cfg,
            .text_embed = .{
                .weight = @ptrCast(te_info.data.ptr),
                .vocab_rows = vocab_rows,
                .blocks = text_blocks,
            },
            .input_embed = input_embed,
            .time_embed = time_embed,
            .rotary_inv_freq = rotary_inv_freq,
            .blocks = blocks,
            .norm_out = norm_out,
            .proj_out = proj_out,
        };
    }

    pub fn deinit(self: *F5TtsModel) void {
        self.sf.deinit();
        self.* = undefined;
    }

    /// Compute `TextEmbedding` of shape `[seq_len, 512]`.
    /// Cached once per utterance (once for `drop_text = false`, once for `drop_text = true`).
    pub fn forwardTextEmbed(
        self: *const F5TtsModel,
        allocator: std.mem.Allocator,
        text_ids: []const u32,
        seq_len: usize,
        drop_text: bool,
    ) ![]f32 {
        const d = self.cfg.text_dim; // 512
        const inter = self.cfg.text_conv_intermediate; // 1024

        const out = try allocator.alloc(f32, seq_len * d);
        errdefer allocator.free(out);

        const is_pad = try allocator.alloc(bool, seq_len);
        defer allocator.free(is_pad);

        // 1. Lookup + sinusoidal pos embed (precompute_freqs_cis)
        const half_d = d / 2; // 256
        var inv_freq: [256]f32 = undefined;
        for (0..half_d) |k| {
            const exponent = @as(f64, @floatFromInt(2 * k)) / @as(f64, @floatFromInt(d));
            inv_freq[k] = @floatCast(1.0 / std.math.pow(f64, 10000.0, exponent));
        }

        for (0..seq_len) |t| {
            const orig_id: u32 = if (t < text_ids.len) text_ids[t] else 0;
            is_pad[t] = (orig_id == 0);
            const eff_id: usize = if (drop_text or orig_id >= self.text_embed.vocab_rows) 0 else @intCast(orig_id);

            const dst = out[t * d .. (t + 1) * d];
            if (is_pad[t]) {
                @memset(dst, 0.0);
            } else {
                const src = self.text_embed.weight + eff_id * d;
                const tf: f32 = @floatFromInt(t);
                for (0..half_d) |k| {
                    const angle = tf * inv_freq[k];
                    dst[k] = src[k] + @cos(angle);
                    dst[half_d + k] = src[half_d + k] + @sin(angle);
                }
            }
        }

        // 2. 4x ConvNeXtV2Block with padding mask zeroing after each block
        const dw_buf = try allocator.alloc(f32, seq_len * d);
        defer allocator.free(dw_buf);
        const h_buf = try allocator.alloc(f32, seq_len * inter);
        defer allocator.free(h_buf);

        for (self.text_embed.blocks) |blk| {
            // Depthwise Conv1d (k=7, pad=3, groups=512)
            depthwiseConv1dK7(out, seq_len, d, blk.dwconv_w, blk.dwconv_b, dw_buf);

            // LayerNorm (eps=1e-6) + pwconv1 (512->1024) + exact GELU
            for (0..seq_len) |t| {
                const x_row = dw_buf[t * d .. (t + 1) * d];
                layerNormAffineInPlace(x_row, blk.norm.weight, blk.norm.bias, 1e-6);
                const h_row = h_buf[t * inter .. (t + 1) * inter];
                linearRow(x_row, blk.pwconv1, h_row);
                for (h_row) |*v| v.* = geluExact(v.*);
            }

            // GRN (L2 norm along time axis T)
            grnInPlace(h_buf, seq_len, inter, blk.grn_gamma, blk.grn_beta);

            // pwconv2 (1024->512) + residual + mask padding
            for (0..seq_len) |t| {
                const dst = out[t * d .. (t + 1) * d];
                if (is_pad[t]) {
                    @memset(dst, 0.0);
                } else {
                    const h_row = h_buf[t * inter .. (t + 1) * inter];
                    linearRowAdd(h_row, blk.pwconv2, dst);
                }
            }
        }

        return out;
    }

    /// Compute `TimestepEmbedding` of shape `[1024]`.
    pub fn forwardTimeEmbed(self: *const F5TtsModel, t: f32) [1024]f32 {
        const half_dim = 128; // 256 / 2
        const log_10000 = @log(@as(f64, 10000.0));
        const denom: f64 = @floatFromInt(half_dim - 1);

        var sin_emb: [256]f32 = undefined;
        for (0..half_dim) |i| {
            const freq = @exp(-@as(f64, @floatFromInt(i)) * (log_10000 / denom));
            const angle: f32 = @floatCast(1000.0 * @as(f64, t) * freq);
            sin_emb[i] = @sin(angle);
            sin_emb[half_dim + i] = @cos(angle);
        }

        var h: [1024]f32 = undefined;
        linearRow(&sin_emb, self.time_embed.mlp0, &h);
        for (&h) |*v| v.* = silu(v.*);

        var out: [1024]f32 = undefined;
        linearRow(&h, self.time_embed.mlp2, &out);
        return out;
    }

    /// Single DiT forward step: `(x_t, cond, text_emb, t) -> velocity [seq_len * 100]`.
    pub fn forwardDiTStep(
        self: *const F5TtsModel,
        allocator: std.mem.Allocator,
        x_t: []const f32,
        cond: []const f32,
        text_emb: []const f32,
        t: f32,
        seq_len: usize,
        drop_audio_cond: bool,
        out: []f32,
    ) !void {
        const dim = self.cfg.dim; // 1024
        const mel_dim = self.cfg.mel_dim; // 100
        const text_dim = self.cfg.text_dim; // 512
        const ff_dim = self.cfg.ff_dim; // 2048
        const heads = self.cfg.heads; // 16
        const head_dim = self.cfg.head_dim; // 64

        std.debug.assert(x_t.len == seq_len * mel_dim);
        std.debug.assert(cond.len == seq_len * mel_dim);
        std.debug.assert(text_emb.len == seq_len * text_dim);
        std.debug.assert(out.len == seq_len * mel_dim);

        // 1. TimeEmbedding
        const t_emb = self.forwardTimeEmbed(t);
        var t_silu: [1024]f32 = undefined;
        for (0..dim) |i| t_silu[i] = silu(t_emb[i]);

        // 2. InputEmbedding: concat(x_t, cond, text_emb) -> proj(712->1024) + conv_pos_embed
        const x = try allocator.alloc(f32, seq_len * dim);
        defer allocator.free(x);
        const pos_tmp1 = try allocator.alloc(f32, seq_len * dim);
        defer allocator.free(pos_tmp1);
        const pos_tmp2 = try allocator.alloc(f32, seq_len * dim);
        defer allocator.free(pos_tmp2);

        var concat_row: [712]f32 = undefined;
        for (0..seq_len) |pos| {
            @memcpy(concat_row[0..mel_dim], x_t[pos * mel_dim .. (pos + 1) * mel_dim]);
            if (drop_audio_cond) {
                @memset(concat_row[mel_dim .. mel_dim * 2], 0.0);
            } else {
                @memcpy(concat_row[mel_dim .. mel_dim * 2], cond[pos * mel_dim .. (pos + 1) * mel_dim]);
            }
            @memcpy(concat_row[mel_dim * 2 .. 712], text_emb[pos * text_dim .. (pos + 1) * text_dim]);
            linearRow(&concat_row, self.input_embed.proj, x[pos * dim .. (pos + 1) * dim]);
        }

        // conv_pos_embed: 2x grouped Conv1d (k=31, groups=16, pad=15) + Mish, then residual add
        groupedConv1dK31G16(x, seq_len, dim, self.input_embed.conv0_w, self.input_embed.conv0_b, pos_tmp1);
        for (pos_tmp1) |*v| v.* = mish(v.*);
        groupedConv1dK31G16(pos_tmp1, seq_len, dim, self.input_embed.conv2_w, self.input_embed.conv2_b, pos_tmp2);
        for (0..seq_len * dim) |i| {
            x[i] += mish(pos_tmp2[i]);
        }

        // 3. Precompute RoPE cos/sin [seq_len, 32]
        const rope_cos = try allocator.alloc(f32, seq_len * 32);
        defer allocator.free(rope_cos);
        const rope_sin = try allocator.alloc(f32, seq_len * 32);
        defer allocator.free(rope_sin);
        for (0..seq_len) |pos| {
            const pf: f32 = @floatFromInt(pos);
            for (0..32) |k| {
                const angle = pf * self.rotary_inv_freq[k];
                rope_cos[pos * 32 + k] = @cos(angle);
                rope_sin[pos * 32 + k] = @sin(angle);
            }
        }

        // Scratch buffers for DiT blocks
        const norm_buf = try allocator.alloc(f32, seq_len * dim);
        defer allocator.free(norm_buf);
        const q_buf = try allocator.alloc(f32, seq_len * dim);
        defer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, seq_len * dim);
        defer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, seq_len * dim);
        defer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, seq_len * dim);
        defer allocator.free(attn_out);
        const scores = try allocator.alloc(f32, seq_len);
        defer allocator.free(scores);

        // 4. 22x DiTBlock
        var ada_params: [6144]f32 = undefined;
        var ff_hidden: [2048]f32 = undefined;
        var proj_row: [1024]f32 = undefined;

        for (self.blocks) |blk| {
            // AdaLayerNormZero: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
            linearRow(&t_silu, blk.attn_norm, &ada_params);
            const shift_msa = ada_params[0..dim];
            const scale_msa = ada_params[dim .. dim * 2];
            const gate_msa = ada_params[dim * 2 .. dim * 3];
            const shift_mlp = ada_params[dim * 3 .. dim * 4];
            const scale_mlp = ada_params[dim * 4 .. dim * 5];
            const gate_mlp = ada_params[dim * 5 .. dim * 6];

            // Modulated LayerNorm + QKV projections + interleaved RoPE
            for (0..seq_len) |pos| {
                const x_row = x[pos * dim .. (pos + 1) * dim];
                const n_row = norm_buf[pos * dim .. (pos + 1) * dim];
                layerNormModulated(x_row, scale_msa, shift_msa, n_row, 1e-6);

                const q_row = q_buf[pos * dim .. (pos + 1) * dim];
                const k_row = k_buf[pos * dim .. (pos + 1) * dim];
                const v_row = v_buf[pos * dim .. (pos + 1) * dim];
                linearRow(n_row, blk.to_q, q_row);
                linearRow(n_row, blk.to_k, k_row);
                linearRow(n_row, blk.to_v, v_row);

                const rc = rope_cos[pos * 32 .. (pos + 1) * 32];
                const rs = rope_sin[pos * 32 .. (pos + 1) * 32];
                for (0..heads) |h| {
                    applyInterleavedRoPE(q_row[h * head_dim .. (h + 1) * head_dim], rc, rs);
                    applyInterleavedRoPE(k_row[h * head_dim .. (h + 1) * head_dim], rc, rs);
                }
            }

            // Full Bidirectional Multi-Head Attention (scale = 1 / sqrt(64) = 0.125)
            const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
            @memset(attn_out, 0.0);
            for (0..heads) |h| {
                const h_off = h * head_dim;
                for (0..seq_len) |qi| {
                    const q_vec = q_buf[qi * dim + h_off .. qi * dim + h_off + head_dim];
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..seq_len) |ki| {
                        const k_vec = k_buf[ki * dim + h_off .. ki * dim + h_off + head_dim];
                        const s = dotSimd(q_vec, k_vec) * attn_scale;
                        scores[ki] = s;
                        if (s > max_s) max_s = s;
                    }
                    var sum_exp: f32 = 0.0;
                    for (0..seq_len) |ki| {
                        const e = @exp(scores[ki] - max_s);
                        scores[ki] = e;
                        sum_exp += e;
                    }
                    const inv_sum = 1.0 / sum_exp;
                    const out_vec = attn_out[qi * dim + h_off .. qi * dim + h_off + head_dim];
                    for (0..seq_len) |ki| {
                        const w = scores[ki] * inv_sum;
                        const v_vec = v_buf[ki * dim + h_off .. ki * dim + h_off + head_dim];
                        axpySimd(out_vec, v_vec, w);
                    }
                }
            }

            // to_out + gated residual
            for (0..seq_len) |pos| {
                linearRow(attn_out[pos * dim .. (pos + 1) * dim], blk.to_out, &proj_row);
                const x_row = x[pos * dim .. (pos + 1) * dim];
                for (0..dim) |c| x_row[c] += gate_msa[c] * proj_row[c];
            }

            // FeedForward: modulated LayerNorm + Linear(1024->2048) + GELU(tanh) + Linear(2048->1024) + gated residual
            for (0..seq_len) |pos| {
                const x_row = x[pos * dim .. (pos + 1) * dim];
                const n_row = norm_buf[pos * dim .. (pos + 1) * dim];
                layerNormModulated(x_row, scale_mlp, shift_mlp, n_row, 1e-6);

                linearRow(n_row, blk.ff0, &ff_hidden);
                for (0..ff_dim) |c| ff_hidden[c] = geluTanh(ff_hidden[c]);
                linearRow(&ff_hidden, blk.ff2, &proj_row);
                for (0..dim) |c| x_row[c] += gate_mlp[c] * proj_row[c];
            }
        }

        // 5. OutputHead: AdaLayerNormZero_Final (scale, shift) -> proj_out (1024 -> 100)
        var final_ada: [2048]f32 = undefined;
        linearRow(&t_silu, self.norm_out, &final_ada);
        const final_scale = final_ada[0..dim];
        const final_shift = final_ada[dim .. dim * 2];

        for (0..seq_len) |pos| {
            const x_row = x[pos * dim .. (pos + 1) * dim];
            const n_row = norm_buf[pos * dim .. (pos + 1) * dim];
            layerNormModulated(x_row, final_scale, final_shift, n_row, 1e-6);
            linearRow(n_row, self.proj_out, out[pos * mel_dim .. (pos + 1) * mel_dim]);
        }
    }

    /// Full Euler ODE sampler with sway sampling + CFG + reference conditioning.
    /// `ref_mel` has shape `[ref_mel_len, 100]`.
    /// Returns generated mel of shape `[(T_total - ref_mel_len), 100]` (caller owns).
    pub fn sample(
        self: *const F5TtsModel,
        allocator: std.mem.Allocator,
        vocab: *const Vocab,
        ref_mel: []const f32,
        ref_mel_len: usize,
        ref_text: []const u8,
        gen_text: []const u8,
        opts: SampleOptions,
    ) ![]f32 {
        const mel_dim = self.cfg.mel_dim;
        if (ref_mel.len != ref_mel_len * mel_dim) return error.InvalidRefMel;
        if (opts.nfe_steps == 0) return error.InvalidNfeSteps;

        const ref_ids = try vocab.tokenize(allocator, ref_text, opts.normalize_em_dash);
        defer allocator.free(ref_ids);
        const gen_ids = try vocab.tokenize(allocator, gen_text, opts.normalize_em_dash);
        defer allocator.free(gen_ids);

        const total_len = try computeDuration(ref_mel_len, ref_ids.len, gen_ids.len, opts.speed);

        // Concatenate ref_ids + gen_ids
        const all_ids = try allocator.alloc(u32, ref_ids.len + gen_ids.len);
        defer allocator.free(all_ids);
        @memcpy(all_ids[0..ref_ids.len], ref_ids);
        @memcpy(all_ids[ref_ids.len..], gen_ids);

        // Build padded cond [total_len, 100]
        const cond = try allocator.alloc(f32, total_len * mel_dim);
        defer allocator.free(cond);
        @memcpy(cond[0 .. ref_mel_len * mel_dim], ref_mel);
        @memset(cond[ref_mel_len * mel_dim ..], 0.0);

        // Cache TextEmbedding once for cond and uncond
        const text_cond = try self.forwardTextEmbed(allocator, all_ids, total_len, false);
        defer allocator.free(text_cond);
        const text_uncond = if (opts.cfg_strength > 0.0)
            try self.forwardTextEmbed(allocator, all_ids, total_len, true)
        else
            null;
        defer if (text_uncond) |u| allocator.free(u);

        // Initialize x_0 ~ N(0, I) deterministically from seed
        const x = try allocator.alloc(f32, total_len * mel_dim);
        defer allocator.free(x);
        var rng = Xoshiro256PlusPlus.init(opts.seed);
        rng.fillNormal(x);

        // Sway time grid t in [0, 1]
        const t_grid = try allocator.alloc(f32, opts.nfe_steps + 1);
        defer allocator.free(t_grid);
        for (0..opts.nfe_steps + 1) |i| {
            const lin: f64 = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(opts.nfe_steps));
            const sway: f64 = @floatCast(opts.sway_sampling_coef);
            const t_val = lin + sway * (@cos(std.math.pi * 0.5 * lin) - 1.0 + lin);
            t_grid[i] = @floatCast(t_val);
        }

        const pred_cond = try allocator.alloc(f32, total_len * mel_dim);
        defer allocator.free(pred_cond);
        const pred_uncond = if (opts.cfg_strength > 0.0)
            try allocator.alloc(f32, total_len * mel_dim)
        else
            null;
        defer if (pred_uncond) |u| allocator.free(u);

        // Euler ODE integration
        for (0..opts.nfe_steps) |step| {
            const t = t_grid[step];
            const dt = t_grid[step + 1] - t;

            try self.forwardDiTStep(allocator, x, cond, text_cond, t, total_len, false, pred_cond);
            if (opts.cfg_strength > 0.0) {
                const pu = pred_uncond.?;
                try self.forwardDiTStep(allocator, x, cond, text_uncond.?, t, total_len, true, pu);
                const cfg = opts.cfg_strength;
                for (0..total_len * mel_dim) |i| {
                    const vel = pred_cond[i] + cfg * (pred_cond[i] - pu[i]);
                    x[i] += dt * vel;
                }
            } else {
                for (0..total_len * mel_dim) |i| {
                    x[i] += dt * pred_cond[i];
                }
            }
        }

        // Apply cond_mask: where(cond_mask, cond, x), then slice out[T_ref..T_total)
        @memcpy(x[0 .. ref_mel_len * mel_dim], cond[0 .. ref_mel_len * mel_dim]);
        const gen_len = total_len - ref_mel_len;
        const out_mel = try allocator.alloc(f32, gen_len * mel_dim);
        @memcpy(out_mel, x[ref_mel_len * mel_dim ..]);
        return out_mel;
    }
};

// ============================================================================
// Tensor Loading Helpers
// ============================================================================

fn fmtName(buf: *[128]u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

fn requireF32(sf: *const safetensors.SafetensorsFile, name: []const u8, expected_elems: usize) !F32Ptr {
    const info = try sf.requireTensor(name);
    if (info.dtype != .f32) return error.UnsupportedDtype;
    const ne = try info.numElements();
    if (ne != expected_elems) return error.InvalidTensorShape;
    if (info.data.len < ne * 4) return error.TruncatedTensorData;
    return @ptrCast(info.data.ptr);
}

fn loadLinear(sf: *const safetensors.SafetensorsFile, prefix: []const u8, in_dim: usize, out_dim: usize) !Linear {
    var w_buf: [144]u8 = undefined;
    var b_buf: [144]u8 = undefined;
    const w_name = std.fmt.bufPrint(&w_buf, "{s}.weight", .{prefix}) catch return error.NameTooLong;
    const b_name = std.fmt.bufPrint(&b_buf, "{s}.bias", .{prefix}) catch return error.NameTooLong;
    return .{
        .weight = try requireF32(sf, w_name, out_dim * in_dim),
        .bias = try requireF32(sf, b_name, out_dim),
        .in_dim = in_dim,
        .out_dim = out_dim,
    };
}

// ============================================================================
// SIMD CPU FP32 Math Kernels (0 C/C++, 0 inline asm)
// ============================================================================

const V8 = @Vector(8, f32);

inline fn dotSimd(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const a0: V8 = a[i..][0..8].*;
        const b0: V8 = b[i..][0..8].*;
        acc0 = @mulAdd(V8, a0, b0, acc0);
        const a1: V8 = a[i + 8 ..][0..8].*;
        const b1: V8 = b[i + 8 ..][0..8].*;
        acc1 = @mulAdd(V8, a1, b1, acc1);
    }
    var acc = acc0 + acc1;
    while (i + 8 <= n) : (i += 8) {
        const av: V8 = a[i..][0..8].*;
        const bv: V8 = b[i..][0..8].*;
        acc = @mulAdd(V8, av, bv, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline fn dotSimdPtr(a: []const f32, b: F32Ptr) f32 {
    const n = a.len;
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const a0: V8 = a[i..][0..8].*;
        const b0: V8 = b[i..][0..8].*;
        acc0 = @mulAdd(V8, a0, b0, acc0);
        const a1: V8 = a[i + 8 ..][0..8].*;
        const b1: V8 = b[i + 8 ..][0..8].*;
        acc1 = @mulAdd(V8, a1, b1, acc1);
    }
    var acc = acc0 + acc1;
    while (i + 8 <= n) : (i += 8) {
        const av: V8 = a[i..][0..8].*;
        const bv: V8 = b[i..][0..8].*;
        acc = @mulAdd(V8, av, bv, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline fn axpySimd(dst: []f32, src: []const f32, alpha: f32) void {
    const n = dst.len;
    const av: V8 = @splat(alpha);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const d: V8 = dst[i..][0..8].*;
        const s: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = @mulAdd(V8, s, av, d);
    }
    while (i < n) : (i += 1) {
        dst[i] += alpha * src[i];
    }
}

fn linearRow(x: []const f32, lin: Linear, out: []f32) void {
    const in_dim = lin.in_dim;
    for (0..lin.out_dim) |o| {
        out[o] = lin.bias[o] + dotSimdPtr(x, lin.weight + o * in_dim);
    }
}

fn linearRowAdd(x: []const f32, lin: Linear, out: []f32) void {
    const in_dim = lin.in_dim;
    for (0..lin.out_dim) |o| {
        out[o] += lin.bias[o] + dotSimdPtr(x, lin.weight + o * in_dim);
    }
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn mish(x: f32) f32 {
    // softplus(x) = ln(1 + exp(x)), numerically stable
    const sp: f32 = if (x > 20.0) x else @log(1.0 + @exp(x));
    return x * std.math.tanh(sp);
}

/// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
inline fn geluExact(x: f32) f32 {
    const inv_sqrt2: f64 = 0.70710678118654752440;
    return @floatCast(0.5 * @as(f64, x) * (1.0 + erfApprox(@as(f64, x) * inv_sqrt2)));
}

/// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7)
inline fn erfApprox(x: f64) f64 {
    const sign: f64 = if (x < 0.0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * @exp(-ax * ax);
    return sign * y;
}

/// Tanh-approximated GELU (used in DiT FeedForward)
inline fn geluTanh(x: f32) f32 {
    const sqrt_2_over_pi: f32 = 0.7978845608028654;
    const inner = sqrt_2_over_pi * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std.math.tanh(inner));
}

fn layerNormAffineInPlace(x: []f32, weight: F32Ptr, bias: F32Ptr, eps: f32) void {
    const n: f32 = @floatFromInt(x.len);
    var sum: f32 = 0.0;
    for (x) |v| sum += v;
    const mean = sum / n;

    var var_sum: f32 = 0.0;
    for (x) |v| {
        const d = v - mean;
        var_sum += d * d;
    }
    const inv_std = 1.0 / @sqrt(var_sum / n + eps);
    for (x, 0..) |*v, i| {
        v.* = (v.* - mean) * inv_std * weight[i] + bias[i];
    }
}

fn layerNormModulated(x: []const f32, scale: []const f32, shift: []const f32, out: []f32, eps: f32) void {
    const n: f32 = @floatFromInt(x.len);
    var sum: f32 = 0.0;
    for (x) |v| sum += v;
    const mean = sum / n;

    var var_sum: f32 = 0.0;
    for (x) |v| {
        const d = v - mean;
        var_sum += d * d;
    }
    const inv_std = 1.0 / @sqrt(var_sum / n + eps);
    for (0..x.len) |i| {
        const normed = (x[i] - mean) * inv_std;
        out[i] = normed * (1.0 + scale[i]) + shift[i];
    }
}

/// Global Response Normalization along time axis T:
/// Gx[c] = sqrt(sum_t x[t, c]^2)
/// Nx[c] = Gx[c] / (mean_c(Gx) + 1e-6)
/// out[t, c] = gamma[c] * (x[t, c] * Nx[c]) + beta[c] + x[t, c]
fn grnInPlace(x: []f32, seq_len: usize, channels: usize, gamma: F32Ptr, beta: F32Ptr) void {
    var gx: [1024]f32 = @splat(0.0);
    std.debug.assert(channels <= gx.len);

    for (0..seq_len) |t| {
        const row = x[t * channels .. (t + 1) * channels];
        for (0..channels) |c| {
            gx[c] += row[c] * row[c];
        }
    }

    var gx_sum: f32 = 0.0;
    for (0..channels) |c| {
        gx[c] = @sqrt(gx[c]);
        gx_sum += gx[c];
    }
    const denom = (gx_sum / @as(f32, @floatFromInt(channels))) + 1e-6;
    const inv_denom = 1.0 / denom;

    for (0..channels) |c| {
        gx[c] *= inv_denom;
    }

    for (0..seq_len) |t| {
        const row = x[t * channels .. (t + 1) * channels];
        for (0..channels) |c| {
            const v = row[c];
            row[c] = gamma[c] * (v * gx[c]) + beta[c] + v;
        }
    }
}

/// Depthwise Conv1d with k=7, pad=3, groups=channels.
/// Input/output layout: `[seq_len, channels]`. Weight layout: `[channels, 1, 7]`.
fn depthwiseConv1dK7(x: []const f32, seq_len: usize, channels: usize, weight: F32Ptr, bias: F32Ptr, out: []f32) void {
    for (0..seq_len) |t| {
        const dst = out[t * channels .. (t + 1) * channels];
        for (0..channels) |c| {
            var acc: f32 = bias[c];
            const w = weight + c * 7;
            inline for (0..7) |k| {
                const src_t_signed: isize = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - 3;
                if (src_t_signed >= 0 and src_t_signed < @as(isize, @intCast(seq_len))) {
                    const src_t: usize = @intCast(src_t_signed);
                    acc += x[src_t * channels + c] * w[k];
                }
            }
            dst[c] = acc;
        }
    }
}

/// Grouped Conv1d with k=31, groups=16, pad=15.
/// Input/output layout: `[seq_len, dim]` (dim=1024, 64 channels per group).
/// Weight layout: `[dim, 64, 31]`.
fn groupedConv1dK31G16(x: []const f32, seq_len: usize, dim: usize, weight: F32Ptr, bias: F32Ptr, out: []f32) void {
    const groups: usize = 16;
    const c_per_group: usize = dim / groups; // 64
    const k_size: usize = 31;
    const pad: isize = 15;

    for (0..seq_len) |t| {
        const dst = out[t * dim .. (t + 1) * dim];
        for (0..groups) |g| {
            const g_off = g * c_per_group;
            for (0..c_per_group) |oc_local| {
                const oc = g_off + oc_local;
                var acc: f32 = bias[oc];
                const w_oc = weight + oc * c_per_group * k_size;
                for (0..k_size) |k| {
                    const src_t_signed: isize = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - pad;
                    if (src_t_signed >= 0 and src_t_signed < @as(isize, @intCast(seq_len))) {
                        const src_t: usize = @intCast(src_t_signed);
                        const x_g = x[src_t * dim + g_off .. src_t * dim + g_off + c_per_group];
                        for (0..c_per_group) |ic| {
                            acc += x_g[ic] * w_oc[ic * k_size + k];
                        }
                    }
                }
                dst[oc] = acc;
            }
        }
    }
}

/// Interleaved RoPE on a single head `[64]` using `cos[32]` and `sin[32]`.
inline fn applyInterleavedRoPE(head: []f32, rope_cos: []const f32, rope_sin: []const f32) void {
    for (0..32) |k| {
        const x0 = head[2 * k];
        const x1 = head[2 * k + 1];
        const c = rope_cos[k];
        const s = rope_sin[k];
        head[2 * k] = x0 * c - x1 * s;
        head[2 * k + 1] = x0 * s + x1 * c;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

test "f5_tts: Vocab Cyrillic + stress '+' + UTF-8 BOM + em-dash + empty/1-char" {
    const alloc = std.testing.allocator;
    const vocab_data = "\xEF\xBB\xBF \n,\n+\nа\nз\nк\nм\nо\n";
    var vocab = try Vocab.loadFromBytes(alloc, vocab_data);
    defer vocab.deinit();

    try std.testing.expectEqual(@as(usize, 8), vocab.count);
    try std.testing.expectEqual(@as(?u32, 1), vocab.lookup(" "));
    try std.testing.expectEqual(@as(?u32, 2), vocab.lookup(","));
    try std.testing.expectEqual(@as(?u32, 3), vocab.lookup("+"));
    try std.testing.expectEqual(@as(?u32, 4), vocab.lookup("а"));

    // Empty text
    const empty_ids = try vocab.tokenize(alloc, "", true);
    defer alloc.free(empty_ids);
    try std.testing.expectEqual(@as(usize, 0), empty_ids.len);

    // 1-char text
    const one_ids = try vocab.tokenize(alloc, "а", true);
    defer alloc.free(one_ids);
    try std.testing.expectEqualSlices(u32, &[_]u32{4}, one_ids);

    // Cyrillic with stress '+' + UTF-8 BOM + em-dash normalization
    const ids = try vocab.tokenize(alloc, "\xEF\xBB\xBFз+амок — зам+ок", true);
    defer alloc.free(ids);
    // з(5) +(3) а(4) м(7) о(8) к(6) ' '(1) ,(2) ' '(1) з(5) а(4) м(7) +(3) о(8) к(6)
    try std.testing.expectEqualSlices(u32, &[_]u32{ 5, 3, 4, 7, 8, 6, 1, 2, 1, 5, 4, 7, 3, 8, 6 }, ids);
}

test "f5_tts: Vocab <ipa> longest-match and base-checkpoint tag stripping" {
    const alloc = std.testing.allocator;
    // Vocab with multi-char IPA tokens "t͡s", "aː" and single chars "t", "s", "a", " "
    const vocab_data = " \nt\ns\na\nt\xCD\xA1s\na\xCB\x90\n";
    var vocab = try Vocab.loadFromBytes(alloc, vocab_data);
    defer vocab.deinit();

    try std.testing.expect(vocab.has_multi_char_tokens);
    const ids = try vocab.tokenize(alloc, "a <ipa>t\xCD\xA1sa\xCB\x90</ipa> s", true);
    defer alloc.free(ids);
    // a(4) ' '(1) t͡s(5) aː(6) ' '(1) s(3)
    try std.testing.expectEqualSlices(u32, &[_]u32{ 4, 1, 5, 6, 1, 3 }, ids);

    // Base checkpoint without IPA tokens: tags stripped, inner tokenized normally
    const base_vocab_data = " \na\nb\n";
    var base_vocab = try Vocab.loadFromBytes(alloc, base_vocab_data);
    defer base_vocab.deinit();
    try std.testing.expect(!base_vocab.has_multi_char_tokens);
    const base_ids = try base_vocab.tokenize(alloc, "<ipa>ab</ipa>", true);
    defer alloc.free(base_ids);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 2, 3 }, base_ids);
}

test "f5_tts: computeDuration edge cases (speed<=0, T_gen<=T_ref, clamp 65536)" {
    try std.testing.expectError(error.InvalidSpeed, computeDuration(100, 10, 10, 0.0));
    try std.testing.expectError(error.InvalidSpeed, computeDuration(100, 10, 10, -1.0));
    try std.testing.expectError(error.InvalidSpeed, computeDuration(100, 10, 10, std.math.nan(f32)));
    try std.testing.expectError(error.InvalidRefMel, computeDuration(0, 10, 10, 1.0));

    // Normal case: ref_mel=100, ref_text=10, gen_text=5, speed=1.0 -> gen=50, total=150 (T_gen <= T_ref)
    const dur_short = try computeDuration(100, 10, 5, 1.0);
    try std.testing.expectEqual(@as(usize, 150), dur_short);

    // Empty gen_text: min_dur = max(10, 100) + 1 = 101
    const dur_empty = try computeDuration(100, 10, 0, 1.0);
    try std.testing.expectEqual(@as(usize, 101), dur_empty);

    // Clamp to 65536
    const dur_clamp = try computeDuration(50000, 10, 50000, 0.5);
    try std.testing.expectEqual(@as(usize, 65536), dur_clamp);
}

test "f5_tts: Xoshiro256PlusPlus determinism by seed" {
    var r1 = Xoshiro256PlusPlus.init(42);
    var r2 = Xoshiro256PlusPlus.init(42);
    var r3 = Xoshiro256PlusPlus.init(43);

    var a1: [32]f32 = undefined;
    var a2: [32]f32 = undefined;
    var a3: [32]f32 = undefined;
    r1.fillNormal(&a1);
    r2.fillNormal(&a2);
    r3.fillNormal(&a3);

    for (0..32) |i| {
        try std.testing.expectEqual(a1[i], a2[i]);
        try std.testing.expect(std.math.isFinite(a1[i]));
    }
    try std.testing.expect(a1[0] != a3[0]);
}

test "f5_tts: real checkpoint load + TextEmbedding + 1-step DiT smoke test" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const tmpdir = std.c.getenv("TMPDIR");
    const tmp_slice: []const u8 = if (tmpdir) |p| std.mem.span(p) else "/tmp";

    var model_path_buf: [512]u8 = undefined;
    const model_path = try std.fmt.bufPrint(
        &model_path_buf,
        "{s}/z_infer_target/tts-eval-f5/models/misha-v2/F5TTS_v1_Base_v2/model_last_inference.safetensors",
        .{tmp_slice},
    );
    var vocab_path_buf: [512]u8 = undefined;
    const vocab_path = try std.fmt.bufPrint(
        &vocab_path_buf,
        "{s}/z_infer_target/tts-eval-f5/models/misha-v2/F5TTS_v1_Base/vocab.txt",
        .{tmp_slice},
    );

    var model = F5TtsModel.load(alloc, io, model_path) catch |err| switch (err) {
        error.FileNotFound => return, // Skip if weights not downloaded
        else => return err,
    };
    defer model.deinit();

    try std.testing.expectEqual(@as(usize, 2546), model.text_embed.vocab_rows);

    var vocab = try Vocab.loadFromFile(alloc, io, vocab_path);
    defer vocab.deinit();
    try std.testing.expectEqual(@as(usize, 2545), vocab.count);

    const ids = try vocab.tokenize(alloc, "Привет мир", true);
    defer alloc.free(ids);
    try std.testing.expect(ids.len > 0);

    // Run TextEmbedding + 1-step DiT on tiny seq_len=4 for fast CPU smoke verification
    const seq_len: usize = 4;
    const text_emb = try model.forwardTextEmbed(alloc, ids, seq_len, false);
    defer alloc.free(text_emb);
    for (text_emb) |v| try std.testing.expect(std.math.isFinite(v));

    var x_t: [seq_len * 100]f32 = @splat(0.1);
    var cond: [seq_len * 100]f32 = @splat(0.0);
    var out: [seq_len * 100]f32 = undefined;
    try model.forwardDiTStep(alloc, &x_t, &cond, text_emb, 0.5, seq_len, false, &out);

    var non_zero: usize = 0;
    for (out) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (@abs(v) > 1e-6) non_zero += 1;
    }
    try std.testing.expect(non_zero > 0);
}
