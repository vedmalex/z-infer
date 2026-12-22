//! Pure-Zig Whisper Speech-to-Text inference engine (0 C/C++, 0 Python, 0 inline asm).
//!
//! Supports GGML Whisper binary format (`0x67676d6c`, e.g. `ggml-large-v3-turbo-q5_0.bin`)
//! with zero-copy `mmap`, Q5_0 / Q8_0 / F16 / F32 weights, streaming/online softmax
//! encoder attention, KV-cached cross-attention & self-attention decoder, and 30s chunking.

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const audio = @import("../core/audio.zig");
const metal_gguf = @import("../core/metal_gguf.zig");

const GgmlType = gguf.GgmlType;
const BlockQ5_0 = gguf.BlockQ5_0;
const BlockQ8_0 = gguf.BlockQ8_0;
const PackedAct4 = kernels.PackedAct4;
const ThreadPool = kernels.ThreadPool;

pub const WhisperMagic: u32 = 0x67676d6c; // "lmgg" little-endian
pub const WhisperNFrames: usize = 3000; // 30.0 s at 100 Hz mel frames

pub const WhisperError = error{
    InvalidMagic,
    InvalidModelHeader,
    TruncatedFile,
    UnsupportedQuantVersion,
    UnsupportedDtype,
    InvalidTensorShape,
    MissingTensor,
    UnknownLanguage,
    InvalidConfig,
};

pub const WhisperHParams = struct {
    n_vocab: u32,
    n_audio_ctx: u32,
    n_audio_state: u32,
    n_audio_head: u32,
    n_audio_layer: u32,
    n_text_ctx: u32,
    n_text_state: u32,
    n_text_head: u32,
    n_text_layer: u32,
    n_mels: u32,
    ftype: u32,
};

pub const SpecialTokens = struct {
    eot: u32,
    sot: u32,
    translate: u32,
    transcribe: u32,
    solm: u32,
    prev: u32,
    nosp: u32,
    not: u32,
    beg: u32,
    n_langs: u32,
    is_multilingual: bool,

    pub fn fromVocabSize(n_vocab: u32) SpecialTokens {
        const is_multi = n_vocab >= 51865;
        if (!is_multi) {
            return .{
                .eot = 50256,
                .sot = 50257,
                .translate = 50357,
                .transcribe = 50358,
                .solm = 50359,
                .prev = 50360,
                .nosp = 50361,
                .not = 50362,
                .beg = 50363,
                .n_langs = 0,
                .is_multilingual = false,
            };
        }
        const n_langs: i64 = @as(i64, n_vocab) - 51766;
        const dt: i64 = n_langs - 98;
        return .{
            .eot = 50257,
            .sot = 50258,
            .translate = @intCast(@as(i64, 50357) + dt),
            .transcribe = @intCast(@as(i64, 50358) + dt),
            .solm = @intCast(@as(i64, 50359) + dt),
            .prev = @intCast(@as(i64, 50360) + dt),
            .nosp = @intCast(@as(i64, 50361) + dt),
            .not = @intCast(@as(i64, 50362) + dt),
            .beg = @intCast(@as(i64, 50363) + dt),
            .n_langs = @intCast(@max(0, n_langs)),
            .is_multilingual = true,
        };
    }
};

pub const TranscribeOptions = struct {
    lang: []const u8 = "en",
    no_timestamps: bool = true,
    translate: bool = false,
};

pub const WordTimestamp = struct {
    word: []u8,
    start_s: f64,
    end_s: f64,

    pub fn deinit(self: *WordTimestamp, allocator: std.mem.Allocator) void {
        allocator.free(self.word);
        self.word = &.{};
    }
};

pub const SegmentTimestamp = struct {
    start_s: f64,
    end_s: f64,
    text: []u8,
    words: []WordTimestamp,

    pub fn deinit(self: *SegmentTimestamp, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        self.text = &.{};
        for (self.words) |*w| w.deinit(allocator);
        allocator.free(self.words);
        self.words = &.{};
    }
};

pub const TranscribeDetailedResult = struct {
    text: []u8,
    segments: []SegmentTimestamp,

    pub fn deinit(self: *TranscribeDetailedResult, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        self.text = &.{};
        for (self.segments) |*seg| seg.deinit(allocator);
        allocator.free(self.segments);
        self.segments = &.{};
    }
};

/// Whisper language codes in exact `g_lang` index order (`whisper.cpp:280`).
const LangCodes = [_][]const u8{
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",
    "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
    "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
    "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk",
    "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk",
    "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
    "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
    "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue",
};

/// Map ISO 639-1 language code (e.g. `"en"`, `"ru"`) to Whisper language index.
pub fn langId(code: []const u8) ?u32 {
    for (LangCodes, 0..) |c, idx| {
        if (std.mem.eql(u8, c, code)) return @intCast(idx);
    }
    return null;
}

/// Zero-copy view of a 2D (or flattened 3D) weight matrix stored in mmap.
const WeightMatrix = struct {
    dtype: GgmlType,
    data: []const u8,
    in_dim: usize,
    out_dim: usize,

    fn dotRow(self: WeightMatrix, row: usize, x: []const f32) f32 {
        std.debug.assert(x.len == self.in_dim);
        switch (self.dtype) {
            .q5_0 => {
                const n_blocks = self.in_dim / 32;
                const blocks: [*]align(1) const BlockQ5_0 = @ptrCast(self.data.ptr);
                return kernels.dotQ5_0F32(blocks + row * n_blocks, x);
            },
            .f16 => {
                const w: [*]align(1) const f16 = @ptrCast(self.data.ptr);
                return kernels.dotF16F32(w + row * self.in_dim, x);
            },
            .q8_0 => {
                const n_blocks = self.in_dim / 32;
                const blocks: [*]align(1) const BlockQ8_0 = @ptrCast(self.data.ptr);
                return kernels.dotQ8_0F32(blocks + row * n_blocks, x.ptr, n_blocks);
            },
            .f32 => {
                const w: [*]align(1) const f32 = @ptrCast(self.data.ptr);
                return dotF32(w + row * self.in_dim, x);
            },
            else => unreachable,
        }
    }

    fn matMulRange(
        self: WeightMatrix,
        y_out: []f32,
        y_stride: usize,
        x_mat: []const f32,
        n_tokens: usize,
        row_start: usize,
        row_end: usize,
    ) void {
        switch (self.dtype) {
            .q5_0 => {
                const blocks: [*]align(1) const BlockQ5_0 = @ptrCast(self.data.ptr);
                kernels.matMulQ5_0F32Range(y_out, y_stride, blocks, x_mat, n_tokens, self.in_dim, row_start, row_end);
            },
            .f16 => {
                const w: [*]align(1) const f16 = @ptrCast(self.data.ptr);
                kernels.matMulF16F32Range(y_out, y_stride, w, x_mat, n_tokens, self.in_dim, row_start, row_end);
            },
            .q8_0 => {
                const n_blocks = self.in_dim / 32;
                const blocks: [*]align(1) const BlockQ8_0 = @ptrCast(self.data.ptr);
                kernels.matMulQ8_0F32Range(blocks, x_mat.ptr, y_out.ptr, n_tokens, n_blocks, y_stride, row_start, row_end);
            },
            .f32 => {
                const w: [*]align(1) const f32 = @ptrCast(self.data.ptr);
                var r = row_start;
                while (r < row_end) : (r += 1) {
                    const row_w = w + r * self.in_dim;
                    for (0..n_tokens) |t| {
                        y_out[t * y_stride + r] = dotF32(row_w, x_mat[t * self.in_dim ..][0..self.in_dim]);
                    }
                }
            },
            else => unreachable,
        }
    }

    fn toMetalWeightDesc(self: WeightMatrix) ?metal_gguf.WeightDesc {
        const kind: metal_gguf.WeightKind = switch (self.dtype) {
            .q8_0 => .q8_0,
            .q5_0 => .q5_0,
            .f16 => .f16,
            else => return null,
        };
        return .{
            .kind = kind,
            .ptr = @ptrCast(self.data.ptr),
            .out_dim = self.out_dim,
            .in_dim = self.in_dim,
        };
    }

    fn tryGpuMatMul(
        self: WeightMatrix,
        y_out: []f32,
        x_mat: []const f32,
        bias: ?[]const f32,
        n_tokens: usize,
    ) bool {
        if (n_tokens < 8) return false;
        const gpu = metal_gguf.global() orelse return false;
        return switch (self.dtype) {
            .q5_0 => gpu.matMulQ5_0(y_out, @ptrCast(self.data.ptr), x_mat, self.out_dim, self.in_dim, n_tokens, bias),
            .f16 => gpu.matMulF16(y_out, @ptrCast(self.data.ptr), x_mat, self.out_dim, self.in_dim, n_tokens, bias),
            .q8_0 => gpu.matMulQ8_0(y_out, @ptrCast(self.data.ptr), x_mat, self.out_dim, self.in_dim, n_tokens, bias),
            else => false,
        };
    }

    fn dequantRow(self: WeightMatrix, row: usize, dst: []f32) void {
        std.debug.assert(dst.len == self.in_dim);
        switch (self.dtype) {
            .q5_0 => {
                const n_blocks = self.in_dim / 32;
                const blocks: [*]align(1) const BlockQ5_0 = @ptrCast(self.data.ptr);
                const row_blocks = blocks + row * n_blocks;
                for (0..n_blocks) |b| {
                    const blk = row_blocks[b];
                    const d: f32 = @floatCast(blk.d);
                    const qh: u32 = std.mem.readInt(u32, &blk.qh, .little);
                    const base = b * 32;
                    inline for (0..16) |j| {
                        const xh_0: i32 = @intCast(((qh >> @intCast(j)) & 1) << 4);
                        const xh_1: i32 = @intCast(((qh >> @intCast(j + 16)) & 1) << 4);
                        dst[base + j] = @as(f32, @floatFromInt((@as(i32, blk.qs[j] & 0x0F) | xh_0) - 16)) * d;
                        dst[base + j + 16] = @as(f32, @floatFromInt((@as(i32, blk.qs[j] >> 4) | xh_1) - 16)) * d;
                    }
                }
            },
            .f16 => {
                const w: [*]align(1) const f16 = @ptrCast(self.data.ptr);
                const row_w = w + row * self.in_dim;
                for (dst, 0..) |*out, i| out.* = @floatCast(row_w[i]);
            },
            .q8_0 => {
                const n_blocks = self.in_dim / 32;
                const blocks: [*]align(1) const BlockQ8_0 = @ptrCast(self.data.ptr);
                kernels.dequantizeRowQ8_0(blocks + row * n_blocks, dst, 1.0);
            },
            .f32 => {
                const w: [*]align(1) const f32 = @ptrCast(self.data.ptr);
                const row_w = w + row * self.in_dim;
                for (dst, 0..) |*out, i| out.* = row_w[i];
            },
            else => unreachable,
        }
    }
};

fn dotF32(w: [*]align(1) const f32, x: []const f32) f32 {
    const V8 = @Vector(8, f32);
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 15 < x.len) : (i += 16) {
        const w0: V8 = @as(*align(1) const V8, @ptrCast(w + i)).*;
        const w1: V8 = @as(*align(1) const V8, @ptrCast(w + i + 8)).*;
        const x0: V8 = x[i..][0..8].*;
        const x1: V8 = x[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8, w0, x0, acc0);
        acc1 = @mulAdd(V8, w1, x1, acc1);
    }
    while (i + 7 < x.len) : (i += 8) {
        const w0: V8 = @as(*align(1) const V8, @ptrCast(w + i)).*;
        const x0: V8 = x[i..][0..8].*;
        acc0 = @mulAdd(V8, w0, x0, acc0);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < x.len) : (i += 1) {
        sum = @mulAdd(f32, w[i], x[i], sum);
    }
    return sum;
}

const EncoderLayer = struct {
    attn_ln_w: []f32,
    attn_ln_b: []f32,
    attn_q_w: WeightMatrix,
    attn_q_b: []f32,
    attn_k_w: WeightMatrix,
    attn_v_w: WeightMatrix,
    attn_v_b: []f32,
    attn_out_w: WeightMatrix,
    attn_out_b: []f32,
    mlp_ln_w: []f32,
    mlp_ln_b: []f32,
    mlp_0_w: WeightMatrix,
    mlp_0_b: []f32,
    mlp_2_w: WeightMatrix,
    mlp_2_b: []f32,
};

const DecoderLayer = struct {
    attn_ln_w: []f32,
    attn_ln_b: []f32,
    attn_q_w: WeightMatrix,
    attn_q_b: []f32,
    attn_k_w: WeightMatrix,
    attn_v_w: WeightMatrix,
    attn_v_b: []f32,
    attn_out_w: WeightMatrix,
    attn_out_b: []f32,

    cross_attn_ln_w: []f32,
    cross_attn_ln_b: []f32,
    cross_attn_q_w: WeightMatrix,
    cross_attn_q_b: []f32,
    cross_attn_k_w: WeightMatrix,
    cross_attn_v_w: WeightMatrix,
    cross_attn_v_b: []f32,
    cross_attn_out_w: WeightMatrix,
    cross_attn_out_b: []f32,

    mlp_ln_w: []f32,
    mlp_ln_b: []f32,
    mlp_0_w: WeightMatrix,
    mlp_0_b: []f32,
    mlp_2_w: WeightMatrix,
    mlp_2_b: []f32,
};

const RawTensor = struct {
    n_dims: u32,
    dims: [4]u32,
    dtype: GgmlType,
    data: []const u8,

    fn toWeightMatrix(self: RawTensor, in_dim: usize, out_dim: usize) WhisperError!WeightMatrix {
        switch (self.dtype) {
            .f32, .f16, .q5_0, .q8_0 => {},
            else => return error.UnsupportedDtype,
        }
        return .{
            .dtype = self.dtype,
            .data = self.data,
            .in_dim = in_dim,
            .out_dim = out_dim,
        };
    }

    fn copyToF32(self: RawTensor, allocator: std.mem.Allocator) ![]f32 {
        var ne: usize = 1;
        for (0..self.n_dims) |i| ne *= self.dims[i];
        const out = try allocator.alloc(f32, ne);
        errdefer allocator.free(out);
        switch (self.dtype) {
            .f32 => {
                if (self.data.len < ne * 4) return error.TruncatedFile;
                const src: [*]align(1) const f32 = @ptrCast(self.data.ptr);
                for (out, 0..ne) |*dst, i| dst.* = src[i];
            },
            .f16 => {
                if (self.data.len < ne * 2) return error.TruncatedFile;
                const src: [*]align(1) const f16 = @ptrCast(self.data.ptr);
                for (out, 0..ne) |*dst, i| dst.* = @floatCast(src[i]);
            },
            else => return error.UnsupportedDtype,
        }
        return out;
    }
};

pub const WhisperModel = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    mapped: ?[]align(std.heap.page_size_min) const u8 = null,

    hparams: WhisperHParams,
    special: SpecialTokens,
    filters: []f32,
    vocab: [][]const u8,
    space_token_id: ?u32 = null,
    n_tensors: usize = 0,

    // Encoder weights
    conv1_w: WeightMatrix,
    conv1_b: []f32,
    conv2_w: WeightMatrix,
    conv2_b: []f32,
    enc_pos_emb: []f32,
    enc_layers: []EncoderLayer,
    enc_ln_post_w: []f32,
    enc_ln_post_b: []f32,

    // Decoder weights
    dec_pos_emb: []f32,
    dec_tok_emb: WeightMatrix,
    dec_ln_w: []f32,
    dec_ln_b: []f32,
    dec_layers: []DecoderLayer,

    pool: ThreadPool = undefined,

    /// Load a Whisper GGML model file via zero-copy `mmap`.
    pub fn initFromGgml(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !*WhisperModel {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const stat = try file.stat(io);
        const file_size: usize = @intCast(stat.size);
        if (file_size < 48) return error.TruncatedFile;

        const mapped = try std.posix.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        const self = try initFromBytes(allocator, io, mapped, n_threads);
        self.mapped = mapped;
        metal_gguf.registerMmapRegion(mapped.ptr, mapped.len);
        return self;
    }

    /// Load a Whisper GGML model from an in-memory byte slice (caller retains ownership of `bytes`).
    pub fn initFromBytes(
        allocator: std.mem.Allocator,
        io: std.Io,
        bytes: []const u8,
        n_threads: usize,
    ) !*WhisperModel {
        const self = try allocator.create(WhisperModel);
        errdefer allocator.destroy(self);

        self.allocator = allocator;
        self.arena = std.heap.ArenaAllocator.init(allocator);
        errdefer self.arena.deinit();
        self.mapped = null;

        const aa = self.arena.allocator();

        var off: usize = 0;
        const magic = try readU32(bytes, &off);
        if (magic != WhisperMagic) return error.InvalidMagic;

        self.hparams = .{
            .n_vocab = try readU32(bytes, &off),
            .n_audio_ctx = try readU32(bytes, &off),
            .n_audio_state = try readU32(bytes, &off),
            .n_audio_head = try readU32(bytes, &off),
            .n_audio_layer = try readU32(bytes, &off),
            .n_text_ctx = try readU32(bytes, &off),
            .n_text_state = try readU32(bytes, &off),
            .n_text_head = try readU32(bytes, &off),
            .n_text_layer = try readU32(bytes, &off),
            .n_mels = try readU32(bytes, &off),
            .ftype = try readU32(bytes, &off),
        };

        const qntvr = self.hparams.ftype / 1000;
        if (qntvr != 0 and qntvr != 2) return error.UnsupportedQuantVersion;

        if (self.hparams.n_audio_head == 0 or self.hparams.n_text_head == 0 or
            self.hparams.n_audio_state % self.hparams.n_audio_head != 0 or
            self.hparams.n_text_state % self.hparams.n_text_head != 0)
        {
            return error.InvalidConfig;
        }

        self.special = SpecialTokens.fromVocabSize(self.hparams.n_vocab);
        if (self.special.eot >= self.hparams.n_vocab or
            self.special.sot >= self.hparams.n_vocab or
            self.special.translate >= self.hparams.n_vocab or
            self.special.transcribe >= self.hparams.n_vocab or
            self.special.not >= self.hparams.n_vocab or
            self.special.beg >= self.hparams.n_vocab)
        {
            return error.InvalidModelHeader;
        }

        // Mel filters: n_mel (i32), n_fft (i32), followed by n_mel * n_fft f32 values.
        const f_n_mel = try readU32(bytes, &off);
        const f_n_fft = try readU32(bytes, &off);
        const f_count = try std.math.mul(usize, f_n_mel, f_n_fft);
        const f_bytes = try std.math.mul(usize, f_count, 4);
        if (off + f_bytes > bytes.len) return error.TruncatedFile;
        self.filters = try aa.alloc(f32, f_count);
        const f_src: [*]align(1) const f32 = @ptrCast(bytes[off..].ptr);
        for (self.filters, 0..f_count) |*dst, i| dst.* = f_src[i];
        off += f_bytes;

        // Vocab: n_vocab_in_file (i32), then n_vocab_in_file entries of (len: u32, bytes[len]).
        const n_vocab_in_file = try readU32(bytes, &off);
        self.vocab = try aa.alloc([]const u8, n_vocab_in_file);
        self.space_token_id = null;
        for (0..n_vocab_in_file) |i| {
            const tok_len = try readU32(bytes, &off);
            if (off + tok_len > bytes.len) return error.TruncatedFile;
            const tok_slice = bytes[off .. off + tok_len];
            self.vocab[i] = tok_slice;
            if (self.space_token_id == null and tok_len == 1 and tok_slice[0] == ' ') {
                self.space_token_id = @intCast(i);
            }
            off += tok_len;
        }

        // Tensors: loop until EOF, no alignment padding between name and data.
        var tensor_map = std.StringHashMap(RawTensor).init(allocator);
        defer tensor_map.deinit();

        var n_tensors: usize = 0;
        while (off < bytes.len) {
            if (off + 12 > bytes.len) return error.TruncatedFile;
            const n_dims = try readU32(bytes, &off);
            const name_len = try readU32(bytes, &off);
            const ttype_raw = try readU32(bytes, &off);
            if (n_dims == 0 or n_dims > 4) return error.InvalidTensorShape;

            var dims: [4]u32 = .{ 1, 1, 1, 1 };
            var ne: usize = 1;
            for (0..n_dims) |d| {
                dims[d] = try readU32(bytes, &off);
                ne = try std.math.mul(usize, ne, dims[d]);
            }

            if (off + name_len > bytes.len) return error.TruncatedFile;
            const name = bytes[off .. off + name_len];
            off += name_len;

            const dtype: GgmlType = @enumFromInt(ttype_raw);
            const nbytes = try ggmlByteSize(dtype, ne);
            if (off + nbytes > bytes.len) return error.TruncatedFile;
            const data = bytes[off .. off + nbytes];
            off += nbytes;

            try tensor_map.put(name, .{
                .n_dims = n_dims,
                .dims = dims,
                .dtype = dtype,
                .data = data,
            });
            n_tensors += 1;
        }
        self.n_tensors = n_tensors;

        const d_audio: usize = self.hparams.n_audio_state;
        const d_text: usize = self.hparams.n_text_state;
        const n_mels: usize = self.hparams.n_mels;
        const n_vocab: usize = self.hparams.n_vocab;

        // Bind encoder tensors
        self.conv1_w = try (try getTensor(&tensor_map, "encoder.conv1.weight")).toWeightMatrix(n_mels * 3, d_audio);
        self.conv1_b = try (try getTensor(&tensor_map, "encoder.conv1.bias")).copyToF32(aa);
        self.conv2_w = try (try getTensor(&tensor_map, "encoder.conv2.weight")).toWeightMatrix(d_audio * 3, d_audio);
        self.conv2_b = try (try getTensor(&tensor_map, "encoder.conv2.bias")).copyToF32(aa);
        self.enc_pos_emb = try (try getTensor(&tensor_map, "encoder.positional_embedding")).copyToF32(aa);
        self.enc_ln_post_w = try (try getTensor(&tensor_map, "encoder.ln_post.weight")).copyToF32(aa);
        self.enc_ln_post_b = try (try getTensor(&tensor_map, "encoder.ln_post.bias")).copyToF32(aa);

        self.enc_layers = try aa.alloc(EncoderLayer, self.hparams.n_audio_layer);
        var name_buf: [128]u8 = undefined;
        for (self.enc_layers, 0..) |*layer, i| {
            layer.* = .{
                .attn_ln_w = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.attn_ln.weight", i)).copyToF32(aa),
                .attn_ln_b = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.attn_ln.bias", i)).copyToF32(aa),
                .attn_q_w = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.attn.query.weight", i)).toWeightMatrix(d_audio, d_audio),
                .attn_q_b = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.attn.query.bias", i)).copyToF32(aa),
                .attn_k_w = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.attn.key.weight", i)).toWeightMatrix(d_audio, d_audio),
                .attn_v_w = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.attn.value.weight", i)).toWeightMatrix(d_audio, d_audio),
                .attn_v_b = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.attn.value.bias", i)).copyToF32(aa),
                .attn_out_w = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.attn.out.weight", i)).toWeightMatrix(d_audio, d_audio),
                .attn_out_b = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.attn.out.bias", i)).copyToF32(aa),
                .mlp_ln_w = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.mlp_ln.weight", i)).copyToF32(aa),
                .mlp_ln_b = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.mlp_ln.bias", i)).copyToF32(aa),
                .mlp_0_w = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.mlp.0.weight", i)).toWeightMatrix(d_audio, 4 * d_audio),
                .mlp_0_b = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.mlp.0.bias", i)).copyToF32(aa),
                .mlp_2_w = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.mlp.2.weight", i)).toWeightMatrix(4 * d_audio, d_audio),
                .mlp_2_b = try (try getLayerTensor(&tensor_map, &name_buf, "encoder.blocks.{d}.mlp.2.bias", i)).copyToF32(aa),
            };
        }

        // Bind decoder tensors
        self.dec_pos_emb = try (try getTensor(&tensor_map, "decoder.positional_embedding")).copyToF32(aa);
        self.dec_tok_emb = try (try getTensor(&tensor_map, "decoder.token_embedding.weight")).toWeightMatrix(d_text, n_vocab);
        self.dec_ln_w = try (try getTensor(&tensor_map, "decoder.ln.weight")).copyToF32(aa);
        self.dec_ln_b = try (try getTensor(&tensor_map, "decoder.ln.bias")).copyToF32(aa);

        self.dec_layers = try aa.alloc(DecoderLayer, self.hparams.n_text_layer);
        for (self.dec_layers, 0..) |*layer, i| {
            layer.* = .{
                .attn_ln_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.attn_ln.weight", i)).copyToF32(aa),
                .attn_ln_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.attn_ln.bias", i)).copyToF32(aa),
                .attn_q_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.attn.query.weight", i)).toWeightMatrix(d_text, d_text),
                .attn_q_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.attn.query.bias", i)).copyToF32(aa),
                .attn_k_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.attn.key.weight", i)).toWeightMatrix(d_text, d_text),
                .attn_v_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.attn.value.weight", i)).toWeightMatrix(d_text, d_text),
                .attn_v_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.attn.value.bias", i)).copyToF32(aa),
                .attn_out_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.attn.out.weight", i)).toWeightMatrix(d_text, d_text),
                .attn_out_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.attn.out.bias", i)).copyToF32(aa),

                .cross_attn_ln_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.cross_attn_ln.weight", i)).copyToF32(aa),
                .cross_attn_ln_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.cross_attn_ln.bias", i)).copyToF32(aa),
                .cross_attn_q_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.cross_attn.query.weight", i)).toWeightMatrix(d_text, d_text),
                .cross_attn_q_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.cross_attn.query.bias", i)).copyToF32(aa),
                .cross_attn_k_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.cross_attn.key.weight", i)).toWeightMatrix(d_text, d_text),
                .cross_attn_v_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.cross_attn.value.weight", i)).toWeightMatrix(d_text, d_text),
                .cross_attn_v_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.cross_attn.value.bias", i)).copyToF32(aa),
                .cross_attn_out_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.cross_attn.out.weight", i)).toWeightMatrix(d_text, d_text),
                .cross_attn_out_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.cross_attn.out.bias", i)).copyToF32(aa),

                .mlp_ln_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.mlp_ln.weight", i)).copyToF32(aa),
                .mlp_ln_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.mlp_ln.bias", i)).copyToF32(aa),
                .mlp_0_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.mlp.0.weight", i)).toWeightMatrix(d_text, 4 * d_text),
                .mlp_0_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.mlp.0.bias", i)).copyToF32(aa),
                .mlp_2_w = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.mlp.2.weight", i)).toWeightMatrix(4 * d_text, d_text),
                .mlp_2_b = try (try getLayerTensor(&tensor_map, &name_buf, "decoder.blocks.{d}.mlp.2.bias", i)).copyToF32(aa),
            };
        }

        try self.pool.init(io, n_threads);
        return self;
    }

    pub fn deinit(self: *WhisperModel) void {
        self.pool.deinit();
        if (self.mapped) |m| {
            metal_gguf.unregisterMmapRegionIfReady(m.ptr, m.len);
            std.posix.munmap(m);
            self.mapped = null;
        }
        self.arena.deinit();
        self.allocator.destroy(self);
    }

    // =========================================================================
    // Public Transcription API
    // =========================================================================

    /// Transcribe 16 kHz mono f32 PCM audio of arbitrary length (chunked in 30 s windows).
    pub fn transcribe(
        self: *WhisperModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        opts: TranscribeOptions,
    ) ![]u8 {
        var mel = try audio.computeWhisperLogMel(allocator, pcm_16k, self.filters, self.hparams.n_mels);
        defer mel.deinit(allocator);

        const actual_frames: usize = @max(1, pcm_16k.len / 160);
        const chunk_frames: usize = @as(usize, self.hparams.n_audio_ctx) * 2; // 3000

        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);

        self.pool.beginBurst();
        defer self.pool.endBurst();

        var mel_offset: usize = 0;
        while (mel_offset < actual_frames) : (mel_offset += chunk_frames) {
            const enc_out = try self.encodeChunk(allocator, mel, mel_offset);
            defer allocator.free(enc_out);

            const chunk_text = try self.decodeChunk(allocator, enc_out, opts);
            defer allocator.free(chunk_text);

            try out.appendSlice(allocator, chunk_text);
        }

        return out.toOwnedSlice(allocator);
    }

    /// Transcribe 16 kHz mono f32 PCM audio returning full text, timestamped segments, and word spans.
    pub fn transcribeDetailed(
        self: *WhisperModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        opts: TranscribeOptions,
    ) !TranscribeDetailedResult {
        var mel = try audio.computeWhisperLogMel(allocator, pcm_16k, self.filters, self.hparams.n_mels);
        defer mel.deinit(allocator);

        const actual_frames: usize = @max(1, pcm_16k.len / 160);
        const chunk_frames: usize = @as(usize, self.hparams.n_audio_ctx) * 2; // 3000
        const total_audio_s: f64 = @as(f64, @floatFromInt(pcm_16k.len)) / 16000.0;

        var full_text = std.ArrayList(u8).empty;
        errdefer full_text.deinit(allocator);

        var all_segments = std.ArrayList(SegmentTimestamp).empty;
        errdefer {
            for (all_segments.items) |*seg| seg.deinit(allocator);
            all_segments.deinit(allocator);
        }

        self.pool.beginBurst();
        defer self.pool.endBurst();

        var mel_offset: usize = 0;
        while (mel_offset < actual_frames) : (mel_offset += chunk_frames) {
            const enc_out = try self.encodeChunk(allocator, mel, mel_offset);
            defer allocator.free(enc_out);

            const tokens = try self.decodeChunkTokens(allocator, enc_out, opts);
            defer allocator.free(tokens);

            const chunk_offset_s: f64 = @as(f64, @floatFromInt(mel_offset)) * 0.01;
            const max_chunk_s: f64 = @as(f64, @floatFromInt(chunk_frames)) * 0.01;
            const chunk_dur_s: f64 = @min(max_chunk_s, @max(0.0, total_audio_s - chunk_offset_s));

            const chunk_segs = try tokensToSegments(
                allocator,
                tokens,
                self.vocab,
                self.special,
                chunk_offset_s,
                chunk_dur_s,
            );
            errdefer {
                for (chunk_segs) |*seg| seg.deinit(allocator);
                allocator.free(chunk_segs);
            }

            for (chunk_segs) |seg| {
                try full_text.appendSlice(allocator, seg.text);
                try all_segments.append(allocator, seg);
            }
            allocator.free(chunk_segs);
        }

        return .{
            .text = try full_text.toOwnedSlice(allocator),
            .segments = try all_segments.toOwnedSlice(allocator),
        };
    }

    // =========================================================================
    // Audio Encoder
    // =========================================================================

    /// Encode a single 30-second mel chunk starting at `mel_offset` into `[n_audio_ctx, d_audio]`.
    pub fn encodeChunk(
        self: *WhisperModel,
        allocator: std.mem.Allocator,
        mel: audio.WhisperMel,
        mel_offset: usize,
    ) ![]f32 {
        const n_audio_ctx: usize = self.hparams.n_audio_ctx; // 1500
        const t_in: usize = n_audio_ctx * 2; // 3000
        const d_audio: usize = self.hparams.n_audio_state; // 1280
        const n_mels: usize = self.hparams.n_mels; // 128
        const n_head: usize = self.hparams.n_audio_head; // 20
        const head_dim: usize = d_audio / n_head; // 64

        // 1. conv1: [n_mels, t_in] -> [t_in, d_audio] (k=3, pad=1, stride=1) + bias + GELU
        const c1_out = try allocator.alloc(f32, t_in * d_audio);
        defer allocator.free(c1_out);
        {
            const Conv1Ctx = struct {
                mel_data: []const f32,
                mel_len: usize,
                mel_offset: usize,
                n_mels: usize,
                t_in: usize,
                d_audio: usize,
                w: WeightMatrix,
                b: []const f32,
                out: []f32,
            };
            const ctx = Conv1Ctx{
                .mel_data = mel.data,
                .mel_len = mel.n_len,
                .mel_offset = mel_offset,
                .n_mels = n_mels,
                .t_in = t_in,
                .d_audio = d_audio,
                .w = self.conv1_w,
                .b = self.conv1_b,
                .out = c1_out,
            };
            self.pool.dispatch(struct {
                fn run(raw: *const anyopaque, wid: usize, n_workers: usize) void {
                    const c: *const Conv1Ctx = @ptrCast(@alignCast(raw));
                    const chunk = (c.t_in + n_workers - 1) / n_workers;
                    const t_start = wid * chunk;
                    const t_end = @min(c.t_in, t_start + chunk);
                    if (t_start >= t_end) return;

                    // Stack scratch for x_col: max 128 * 3 = 384 floats (1.5 KB)
                    var x_col_buf: [512]f32 = undefined;
                    const x_col = x_col_buf[0 .. c.n_mels * 3];

                    var t = t_start;
                    while (t < t_end) : (t += 1) {
                        for (0..c.n_mels) |m| {
                            const m_base = m * c.mel_len;
                            const col_base = m * 3;
                            inline for (0..3) |k| {
                                const src_t_signed: isize = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - 1;
                                if (src_t_signed < 0 or src_t_signed >= @as(isize, @intCast(c.t_in))) {
                                    x_col[col_base + k] = 0.0;
                                } else {
                                    const abs_t = c.mel_offset + @as(usize, @intCast(src_t_signed));
                                    x_col[col_base + k] = if (abs_t < c.mel_len) c.mel_data[m_base + abs_t] else 0.0;
                                }
                            }
                        }
                        const out_row = c.out[t * c.d_audio ..][0..c.d_audio];
                        for (0..c.d_audio) |oc| {
                            out_row[oc] = c.w.dotRow(oc, x_col) + c.b[oc];
                        }
                        kernels.geluApproxTanhInPlace(out_row);
                    }
                }
            }.run, &ctx);
        }

        // 2. conv2: [t_in, d_audio] -> [n_audio_ctx, d_audio] (k=3, pad=1, stride=2) + bias + GELU + pos_emb
        const x = try allocator.alloc(f32, n_audio_ctx * d_audio);
        errdefer allocator.free(x);
        {
            const Conv2Ctx = struct {
                c1_out: []const f32,
                t_in: usize,
                n_audio_ctx: usize,
                d_audio: usize,
                w: WeightMatrix,
                b: []const f32,
                pos_emb: []const f32,
                out: []f32,
            };
            const ctx = Conv2Ctx{
                .c1_out = c1_out,
                .t_in = t_in,
                .n_audio_ctx = n_audio_ctx,
                .d_audio = d_audio,
                .w = self.conv2_w,
                .b = self.conv2_b,
                .pos_emb = self.enc_pos_emb,
                .out = x,
            };
            self.pool.dispatch(struct {
                fn run(raw: *const anyopaque, wid: usize, n_workers: usize) void {
                    const c: *const Conv2Ctx = @ptrCast(@alignCast(raw));
                    const chunk = (c.n_audio_ctx + n_workers - 1) / n_workers;
                    const t_start = wid * chunk;
                    const t_end = @min(c.n_audio_ctx, t_start + chunk);
                    if (t_start >= t_end) return;

                    // Stack scratch for x_col: max 1280 * 3 = 3840 floats (15 KB, L1 resident)
                    var x_col_buf: [4096]f32 = undefined;
                    const x_col = x_col_buf[0 .. c.d_audio * 3];

                    var t_out = t_start;
                    while (t_out < t_end) : (t_out += 1) {
                        const center: isize = @intCast(t_out * 2);
                        const has_prev = center > 0;
                        const has_next = (t_out * 2 + 1) < c.t_in;
                        const row_prev = if (has_prev) c.c1_out[(t_out * 2 - 1) * c.d_audio ..][0..c.d_audio] else undefined;
                        const row_cur = c.c1_out[(t_out * 2) * c.d_audio ..][0..c.d_audio];
                        const row_next = if (has_next) c.c1_out[(t_out * 2 + 1) * c.d_audio ..][0..c.d_audio] else undefined;

                        for (0..c.d_audio) |ic| {
                            const base = ic * 3;
                            x_col[base + 0] = if (has_prev) row_prev[ic] else 0.0;
                            x_col[base + 1] = row_cur[ic];
                            x_col[base + 2] = if (has_next) row_next[ic] else 0.0;
                        }
                        const out_row = c.out[t_out * c.d_audio ..][0..c.d_audio];
                        for (0..c.d_audio) |oc| {
                            out_row[oc] = c.w.dotRow(oc, x_col) + c.b[oc];
                        }
                        kernels.geluApproxTanhInPlace(out_row);
                        kernels.addBiasInPlace(out_row, c.pos_emb[t_out * c.d_audio ..][0..c.d_audio]);
                    }
                }
            }.run, &ctx);
        }

        // 3. Encoder Transformer layers + final LayerNorm: try 1-pass Metal GPU encoder first
        if (metal_gguf.global()) |gpu| {
            const gpu_layers = try allocator.alloc(metal_gguf.WhisperEncLayerDesc, self.enc_layers.len);
            defer allocator.free(gpu_layers);
            var all_gpu_ok = true;
            for (self.enc_layers, 0..) |layer, i| {
                const q_w = layer.attn_q_w.toMetalWeightDesc() orelse {
                    all_gpu_ok = false;
                    break;
                };
                const k_w = layer.attn_k_w.toMetalWeightDesc() orelse {
                    all_gpu_ok = false;
                    break;
                };
                const v_w = layer.attn_v_w.toMetalWeightDesc() orelse {
                    all_gpu_ok = false;
                    break;
                };
                const out_w = layer.attn_out_w.toMetalWeightDesc() orelse {
                    all_gpu_ok = false;
                    break;
                };
                const mlp0_w = layer.mlp_0_w.toMetalWeightDesc() orelse {
                    all_gpu_ok = false;
                    break;
                };
                const mlp2_w = layer.mlp_2_w.toMetalWeightDesc() orelse {
                    all_gpu_ok = false;
                    break;
                };
                gpu_layers[i] = .{
                    .attn_ln_w = layer.attn_ln_w,
                    .attn_ln_b = layer.attn_ln_b,
                    .attn_q = q_w,
                    .attn_q_b = layer.attn_q_b,
                    .attn_k = k_w,
                    .attn_v = v_w,
                    .attn_v_b = layer.attn_v_b,
                    .attn_out = out_w,
                    .attn_out_b = layer.attn_out_b,
                    .mlp_ln_w = layer.mlp_ln_w,
                    .mlp_ln_b = layer.mlp_ln_b,
                    .mlp_0 = mlp0_w,
                    .mlp_0_b = layer.mlp_0_b,
                    .mlp_2 = mlp2_w,
                    .mlp_2_b = layer.mlp_2_b,
                };
            }
            if (all_gpu_ok and gpu.runWhisperEncoder(
                x,
                n_audio_ctx,
                .{
                    .d_model = d_audio,
                    .d_ff = 4 * d_audio,
                    .n_heads = n_head,
                    .head_dim = head_dim,
                    .ln_eps = 1e-5,
                },
                gpu_layers,
                self.enc_ln_post_w,
                self.enc_ln_post_b,
            )) {
                return x;
            }
        }

        // 3 (CPU fallback). Encoder Transformer layers (reusable scratch buffers, zero 180 MB attention matrix)
        const norm_buf = try allocator.alloc(f32, n_audio_ctx * d_audio);
        defer allocator.free(norm_buf);
        const q_buf = try allocator.alloc(f32, n_audio_ctx * d_audio);
        defer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, n_audio_ctx * d_audio);
        defer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, n_audio_ctx * d_audio);
        defer allocator.free(v_buf);
        const k_hm = try allocator.alloc(f32, n_audio_ctx * d_audio);
        defer allocator.free(k_hm);
        const v_hm = try allocator.alloc(f32, n_audio_ctx * d_audio);
        defer allocator.free(v_hm);
        const attn_out = try allocator.alloc(f32, n_audio_ctx * d_audio);
        defer allocator.free(attn_out);
        const mlp_mid = try allocator.alloc(f32, n_audio_ctx * 4 * d_audio);
        defer allocator.free(mlp_mid);

        // Reusable PackedAct4 scratch for Q5_0 sdot.4s GEMM (max in_dim = 4 * d_audio)
        const n_chunks = (n_audio_ctx + 3) / 4;
        const max_blocks = if (d_audio % 32 == 0) (4 * d_audio) / 32 else 0;
        const x_packed = try allocator.alloc(PackedAct4, n_chunks * max_blocks);
        defer allocator.free(x_packed);

        for (self.enc_layers) |layer| {
            // 3a. Pre-LN1
            self.parallelLayerNorm(norm_buf, x, layer.attn_ln_w, layer.attn_ln_b, n_audio_ctx, d_audio);

            // 3b. Q, K, V projections (quantize norm_buf ONCE if any projection is Q5_0)
            const qkv_q5 = (d_audio % 32 == 0) and (layer.attn_q_w.dtype == .q5_0 or layer.attn_k_w.dtype == .q5_0 or layer.attn_v_w.dtype == .q5_0);
            const qkv_packed: ?[]const PackedAct4 = if (qkv_q5) blk: {
                const n_blk = d_audio / 32;
                kernels.quantizeMatrixPacked4(norm_buf.ptr, x_packed.ptr, n_audio_ctx, d_audio);
                break :blk x_packed[0 .. n_chunks * n_blk];
            } else null;
            self.parallelLinearBiasPacked(q_buf, norm_buf, qkv_packed, layer.attn_q_w, layer.attn_q_b, n_audio_ctx);
            self.parallelLinearBiasPacked(k_buf, norm_buf, qkv_packed, layer.attn_k_w, null, n_audio_ctx);
            self.parallelLinearBiasPacked(v_buf, norm_buf, qkv_packed, layer.attn_v_w, layer.attn_v_b, n_audio_ctx);

            // 3c. Multi-head streaming/online softmax attention (head-major K/V + fastExp4 + dynamic tiles)
            self.parallelEncoderAttention(attn_out, q_buf, k_buf, v_buf, k_hm, v_hm, n_audio_ctx, n_head, head_dim);

            // 3d. Output projection + residual (reuse q_buf as tile scratch)
            const out_packed: ?[]const PackedAct4 = if (d_audio % 32 == 0 and layer.attn_out_w.dtype == .q5_0) blk: {
                const n_blk = d_audio / 32;
                kernels.quantizeMatrixPacked4(attn_out.ptr, x_packed.ptr, n_audio_ctx, d_audio);
                break :blk x_packed[0 .. n_chunks * n_blk];
            } else null;
            self.parallelLinearBiasResidualPacked(x, q_buf, attn_out, out_packed, layer.attn_out_w, layer.attn_out_b, n_audio_ctx);

            // 3e. Pre-LN2
            self.parallelLayerNorm(norm_buf, x, layer.mlp_ln_w, layer.mlp_ln_b, n_audio_ctx, d_audio);

            // 3f. MLP: fc1 + bias + GELU -> fc2 + bias + residual
            const mlp0_packed: ?[]const PackedAct4 = if (d_audio % 32 == 0 and layer.mlp_0_w.dtype == .q5_0) blk: {
                const n_blk = d_audio / 32;
                kernels.quantizeMatrixPacked4(norm_buf.ptr, x_packed.ptr, n_audio_ctx, d_audio);
                break :blk x_packed[0 .. n_chunks * n_blk];
            } else null;
            self.parallelLinearBiasGeluPacked(mlp_mid, norm_buf, mlp0_packed, layer.mlp_0_w, layer.mlp_0_b, n_audio_ctx);

            const mlp2_packed: ?[]const PackedAct4 = if (d_audio % 32 == 0 and layer.mlp_2_w.dtype == .q5_0) blk: {
                const n_blk = (4 * d_audio) / 32;
                kernels.quantizeMatrixPacked4(mlp_mid.ptr, x_packed.ptr, n_audio_ctx, 4 * d_audio);
                break :blk x_packed[0 .. n_chunks * n_blk];
            } else null;
            self.parallelLinearBiasResidualPacked(x, q_buf, mlp_mid, mlp2_packed, layer.mlp_2_w, layer.mlp_2_b, n_audio_ctx);
        }

        // 4. Final LayerNorm
        self.parallelLayerNorm(x, x, self.enc_ln_post_w, self.enc_ln_post_b, n_audio_ctx, d_audio);

        return x;
    }

    // =========================================================================
    // Text Decoder (Cross-Attn KV-Cache + Self-Attn KV-Cache)
    // =========================================================================

    /// Decode a single 30-second encoded chunk `[n_audio_ctx, d_audio]` into UTF-8 text.
    pub fn decodeChunk(
        self: *WhisperModel,
        allocator: std.mem.Allocator,
        enc_out: []const f32,
        opts: TranscribeOptions,
    ) ![]u8 {
        const tokens = try self.decodeChunkTokens(allocator, enc_out, opts);
        defer allocator.free(tokens);

        var text = std.ArrayList(u8).empty;
        errdefer text.deinit(allocator);

        for (tokens) |tok| {
            if (tok < self.special.eot and tok < self.vocab.len) {
                try text.appendSlice(allocator, self.vocab[tok]);
            }
        }
        return text.toOwnedSlice(allocator);
    }

    const TimestampState = struct {
        last_was_timestamp: bool = false,
        penultimate_was_timestamp: bool = false,
        last_ts_id: ?u32 = null,
        has_text_since_ts: bool = false,
    };

    /// Decode a single 30-second encoded chunk `[n_audio_ctx, d_audio]` into raw token IDs (excluding EOT).
    pub fn decodeChunkTokens(
        self: *WhisperModel,
        allocator: std.mem.Allocator,
        enc_out: []const f32,
        opts: TranscribeOptions,
    ) ![]u32 {
        const n_audio_ctx: usize = self.hparams.n_audio_ctx;
        const n_text_ctx: usize = self.hparams.n_text_ctx;
        const d_text: usize = self.hparams.n_text_state;
        const n_head: usize = self.hparams.n_text_head;
        const head_dim: usize = d_text / n_head;
        const n_layers: usize = self.hparams.n_text_layer;
        const n_vocab: usize = self.hparams.n_vocab;

        // 1. Precompute cross-attention K and V for all decoder layers ONCE per chunk.
        const cross_k = try allocator.alloc([]f32, n_layers);
        defer {
            for (cross_k) |buf| allocator.free(buf);
            allocator.free(cross_k);
        }
        const cross_v = try allocator.alloc([]f32, n_layers);
        defer {
            for (cross_v) |buf| allocator.free(buf);
            allocator.free(cross_v);
        }
        @memset(cross_k, &.{});
        @memset(cross_v, &.{});

        // Lazily quantize enc_out for CPU Q5_0 fallback ONLY if a projection is not handled by Metal GPU.
        var enc_packed_buf: []PackedAct4 = &.{};
        defer if (enc_packed_buf.len > 0) allocator.free(enc_packed_buf);
        var enc_packed: ?[]const PackedAct4 = null;

        for (self.dec_layers, 0..) |layer, l| {
            cross_k[l] = try allocator.alloc(f32, n_audio_ctx * d_text);
            cross_v[l] = try allocator.alloc(f32, n_audio_ctx * d_text);

            const k_gpu_ok = layer.cross_attn_k_w.tryGpuMatMul(cross_k[l], enc_out, null, n_audio_ctx);
            const v_gpu_ok = layer.cross_attn_v_w.tryGpuMatMul(cross_v[l], enc_out, layer.cross_attn_v_b, n_audio_ctx);

            if (!k_gpu_ok or !v_gpu_ok) {
                const need_q5 = (d_text % 32 == 0) and ((!k_gpu_ok and layer.cross_attn_k_w.dtype == .q5_0) or (!v_gpu_ok and layer.cross_attn_v_w.dtype == .q5_0));
                if (need_q5 and enc_packed == null) {
                    enc_packed_buf = try allocator.alloc(PackedAct4, ((n_audio_ctx + 3) / 4) * (d_text / 32));
                    kernels.quantizeMatrixPacked4(enc_out.ptr, enc_packed_buf.ptr, n_audio_ctx, d_text);
                    enc_packed = enc_packed_buf;
                }
                if (!k_gpu_ok) {
                    self.parallelLinearBiasPacked(cross_k[l], enc_out, enc_packed, layer.cross_attn_k_w, null, n_audio_ctx);
                }
                if (!v_gpu_ok) {
                    self.parallelLinearBiasPacked(cross_v[l], enc_out, enc_packed, layer.cross_attn_v_w, layer.cross_attn_v_b, n_audio_ctx);
                }
            }
        }

        // 2. Allocate self-attention KV-cache for all decoder layers.
        const self_k = try allocator.alloc([]f32, n_layers);
        defer {
            for (self_k) |buf| allocator.free(buf);
            allocator.free(self_k);
        }
        const self_v = try allocator.alloc([]f32, n_layers);
        defer {
            for (self_v) |buf| allocator.free(buf);
            allocator.free(self_v);
        }
        @memset(self_k, &.{});
        @memset(self_v, &.{});

        for (0..n_layers) |l| {
            self_k[l] = try allocator.alloc(f32, n_text_ctx * d_text);
            self_v[l] = try allocator.alloc(f32, n_text_ctx * d_text);
        }

        // Reusable single-token decoder scratch buffers
        const x = try allocator.alloc(f32, d_text);
        defer allocator.free(x);
        const norm = try allocator.alloc(f32, d_text);
        defer allocator.free(norm);
        const q = try allocator.alloc(f32, d_text);
        defer allocator.free(q);
        const attn_out = try allocator.alloc(f32, d_text);
        defer allocator.free(attn_out);
        const mlp_mid = try allocator.alloc(f32, 4 * d_text);
        defer allocator.free(mlp_mid);
        const x_q8 = try allocator.alloc(BlockQ8_0, if (d_text % 32 == 0) (4 * d_text) / 32 else 0);
        defer allocator.free(x_q8);
        const logits = try allocator.alloc(f32, n_vocab);
        defer allocator.free(logits);

        // 3. Build initial prompt: [sot, lang_tok, transcribe/translate, (not if no_timestamps)]
        var prompt_buf: [4]u32 = undefined;
        var prompt_len: usize = 0;
        prompt_buf[prompt_len] = self.special.sot;
        prompt_len += 1;
        if (self.special.is_multilingual) {
            const lid = langId(opts.lang) orelse return error.UnknownLanguage;
            prompt_buf[prompt_len] = self.special.sot + 1 + lid;
            prompt_len += 1;
            prompt_buf[prompt_len] = if (opts.translate) self.special.translate else self.special.transcribe;
            prompt_len += 1;
        }
        if (opts.no_timestamps) {
            prompt_buf[prompt_len] = self.special.not;
            prompt_len += 1;
        }

        // Feed prompt tokens
        var pos: usize = 0;
        for (0..prompt_len) |i| {
            const compute_logits = (i + 1 == prompt_len);
            self.decoderStep(
                prompt_buf[i],
                pos,
                compute_logits,
                opts.no_timestamps,
                n_audio_ctx,
                n_head,
                head_dim,
                cross_k,
                cross_v,
                self_k,
                self_v,
                x,
                norm,
                q,
                attn_out,
                mlp_mid,
                x_q8,
                logits,
            );
            pos += 1;
        }

        // 4. Autoregressive greedy decoding loop
        var tokens = std.ArrayList(u32).empty;
        errdefer tokens.deinit(allocator);

        var ts_state: TimestampState = .{};
        var step: usize = 0;
        while (pos < n_text_ctx) : (step += 1) {
            self.suppressLogits(logits, step == 0, opts.no_timestamps, ts_state);
            const next_tok = argmax(logits);
            if (next_tok == self.special.eot) break;

            try tokens.append(allocator, next_tok);

            // Repetition loop guard: stop if a suffix of length 1..8 repeats >= 6 times consecutively.
            if (hasRepetitionLoop(tokens.items)) break;

            const is_ts = next_tok >= self.special.beg;
            ts_state.penultimate_was_timestamp = ts_state.last_was_timestamp;
            ts_state.last_was_timestamp = is_ts;
            if (is_ts) {
                ts_state.last_ts_id = next_tok;
                ts_state.has_text_since_ts = false;
            } else if (next_tok < self.special.eot) {
                ts_state.has_text_since_ts = true;
            }

            self.decoderStep(
                next_tok,
                pos,
                true,
                opts.no_timestamps,
                n_audio_ctx,
                n_head,
                head_dim,
                cross_k,
                cross_v,
                self_k,
                self_v,
                x,
                norm,
                q,
                attn_out,
                mlp_mid,
                x_q8,
                logits,
            );
            pos += 1;
        }

        return tokens.toOwnedSlice(allocator);
    }

    fn decoderStep(
        self: *WhisperModel,
        tok: u32,
        pos: usize,
        compute_logits: bool,
        no_timestamps: bool,
        n_audio_ctx: usize,
        n_head: usize,
        head_dim: usize,
        cross_k: []const []f32,
        cross_v: []const []f32,
        self_k: []const []f32,
        self_v: []const []f32,
        x: []f32,
        norm: []f32,
        q: []f32,
        attn_out: []f32,
        mlp_mid: []f32,
        x_q8: []BlockQ8_0,
        logits: []f32,
    ) void {
        const d_text = x.len;
        const can_q8 = (d_text % 32 == 0) and (x_q8.len >= (4 * d_text) / 32);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        // Token embedding + positional embedding
        self.dec_tok_emb.dequantRow(tok, x);
        kernels.addBiasInPlace(x, self.dec_pos_emb[pos * d_text ..][0..d_text]);

        for (self.dec_layers, 0..) |layer, l| {
            // 1. Causal Self-Attention
            kernels.layerNorm(norm, x, layer.attn_ln_w, layer.attn_ln_b, 1e-5);
            const qkv_q8: ?[]const BlockQ8_0 = if (can_q8 and (layer.attn_q_w.dtype == .q5_0 or layer.attn_k_w.dtype == .q5_0 or layer.attn_v_w.dtype == .q5_0)) blk: {
                kernels.quantizeRowQ8_0(norm, x_q8.ptr);
                break :blk x_q8[0 .. d_text / 32];
            } else null;
            const k_slot = self_k[l][pos * d_text ..][0..d_text];
            const v_slot = self_v[l][pos * d_text ..][0..d_text];
            self.parallelMatVecBias(q, norm, qkv_q8, layer.attn_q_w, layer.attn_q_b, layer.attn_q_w.out_dim);
            self.parallelMatVecBias(k_slot, norm, qkv_q8, layer.attn_k_w, null, layer.attn_k_w.out_dim);
            self.parallelMatVecBias(v_slot, norm, qkv_q8, layer.attn_v_w, layer.attn_v_b, layer.attn_v_w.out_dim);

            singleQueryAttention(attn_out, q, self_k[l], self_v[l], pos + 1, n_head, head_dim, scale);
            const attn_out_q8: ?[]const BlockQ8_0 = if (can_q8 and layer.attn_out_w.dtype == .q5_0) blk: {
                kernels.quantizeRowQ8_0(attn_out, x_q8.ptr);
                break :blk x_q8[0 .. d_text / 32];
            } else null;
            self.parallelMatVecBiasResidual(x, attn_out, attn_out_q8, layer.attn_out_w, layer.attn_out_b);

            // 2. Cross-Attention (using precomputed cross_k/cross_v)
            kernels.layerNorm(norm, x, layer.cross_attn_ln_w, layer.cross_attn_ln_b, 1e-5);
            const cq_q8: ?[]const BlockQ8_0 = if (can_q8 and layer.cross_attn_q_w.dtype == .q5_0) blk: {
                kernels.quantizeRowQ8_0(norm, x_q8.ptr);
                break :blk x_q8[0 .. d_text / 32];
            } else null;
            self.parallelMatVecBias(q, norm, cq_q8, layer.cross_attn_q_w, layer.cross_attn_q_b, layer.cross_attn_q_w.out_dim);

            self.parallelSingleQueryAttention(attn_out, q, cross_k[l], cross_v[l], n_audio_ctx, n_head, head_dim, scale);
            const cout_q8: ?[]const BlockQ8_0 = if (can_q8 and layer.cross_attn_out_w.dtype == .q5_0) blk: {
                kernels.quantizeRowQ8_0(attn_out, x_q8.ptr);
                break :blk x_q8[0 .. d_text / 32];
            } else null;
            self.parallelMatVecBiasResidual(x, attn_out, cout_q8, layer.cross_attn_out_w, layer.cross_attn_out_b);

            // 3. MLP
            kernels.layerNorm(norm, x, layer.mlp_ln_w, layer.mlp_ln_b, 1e-5);
            const mlp0_q8: ?[]const BlockQ8_0 = if (can_q8 and layer.mlp_0_w.dtype == .q5_0) blk: {
                kernels.quantizeRowQ8_0(norm, x_q8.ptr);
                break :blk x_q8[0 .. d_text / 32];
            } else null;
            self.parallelMatVecBiasGelu(mlp_mid, norm, mlp0_q8, layer.mlp_0_w, layer.mlp_0_b);
            const mlp2_q8: ?[]const BlockQ8_0 = if (can_q8 and layer.mlp_2_w.dtype == .q5_0) blk: {
                kernels.quantizeRowQ8_0(mlp_mid, x_q8.ptr);
                break :blk x_q8[0 .. (4 * d_text) / 32];
            } else null;
            self.parallelMatVecBiasResidual(x, mlp_mid, mlp2_q8, layer.mlp_2_w, layer.mlp_2_b);
        }

        if (compute_logits) {
            kernels.layerNorm(norm, x, self.dec_ln_w, self.dec_ln_b, 1e-5);
            const logit_q8: ?[]const BlockQ8_0 = if (can_q8 and self.dec_tok_emb.dtype == .q5_0) blk: {
                kernels.quantizeRowQ8_0(norm, x_q8.ptr);
                break :blk x_q8[0 .. d_text / 32];
            } else null;
            // Tied output projection: when no_timestamps == true, skip timestamp rows [special.beg..]
            const n_logits: usize = if (no_timestamps) @min(logits.len, @as(usize, self.special.beg)) else logits.len;
            self.parallelMatVecBias(logits, norm, logit_q8, self.dec_tok_emb, null, n_logits);
        }
    }

    fn suppressLogits(
        self: *const WhisperModel,
        logits: []f32,
        is_first_step: bool,
        no_timestamps: bool,
        ts_state: TimestampState,
    ) void {
        const neg_inf = -std.math.inf(f32);
        const s = self.special;

        if (is_first_step) {
            if (s.eot < logits.len) logits[s.eot] = neg_inf;
            if (self.space_token_id) |sp| {
                if (sp < logits.len) logits[sp] = neg_inf;
            }
        }

        const always_suppress = [_]u32{ s.sot, s.nosp, s.solm, s.translate, s.transcribe, s.prev, s.not };
        for (always_suppress) |id| {
            if (id < logits.len) logits[id] = neg_inf;
        }

        if (s.is_multilingual) {
            const lang_start: usize = s.sot + 1;
            const lang_end: usize = @min(logits.len, lang_start + s.n_langs);
            for (lang_start..lang_end) |id| logits[id] = neg_inf;
        }

        if (no_timestamps) {
            if (s.beg < logits.len) {
                for (s.beg..logits.len) |id| logits[id] = neg_inf;
            }
            return;
        }

        // Whisper timestamp rules (no_timestamps == false):
        // 1. First generated token must be a timestamp.
        if (is_first_step) {
            const text_end: usize = @min(logits.len, @as(usize, s.beg));
            for (0..text_end) |id| logits[id] = neg_inf;
            return;
        }

        // 2. Monotonicity: forbid timestamps strictly earlier than last_ts_id.
        if (ts_state.last_ts_id) |last_ts| {
            const ts_start: usize = @min(logits.len, @as(usize, s.beg));
            const ts_limit: usize = @min(logits.len, @as(usize, last_ts));
            for (ts_start..ts_limit) |id| logits[id] = neg_inf;
        }

        // 3. No more than two consecutive timestamps (and after an opening timestamp with no text yet,
        //    require text rather than another timestamp).
        if (ts_state.last_was_timestamp and ts_state.penultimate_was_timestamp) {
            if (s.beg < logits.len) {
                for (s.beg..logits.len) |id| logits[id] = neg_inf;
            }
            if (s.eot < logits.len) logits[s.eot] = neg_inf;
        }
    }

    // =========================================================================
    // Parallel Primitives (ThreadPool)
    // =========================================================================

    fn parallelLayerNorm(
        self: *WhisperModel,
        out: []f32,
        x: []const f32,
        gamma: []const f32,
        beta: []const f32,
        n_tokens: usize,
        dim: usize,
    ) void {
        const Ctx = struct {
            out: []f32,
            x: []const f32,
            gamma: []const f32,
            beta: []const f32,
            n_tokens: usize,
            dim: usize,
        };
        const ctx = Ctx{ .out = out, .x = x, .gamma = gamma, .beta = beta, .n_tokens = n_tokens, .dim = dim };
        self.pool.dispatch(struct {
            fn run(raw: *const anyopaque, wid: usize, n_workers: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const chunk = (c.n_tokens + n_workers - 1) / n_workers;
                const start = wid * chunk;
                const end = @min(c.n_tokens, start + chunk);
                if (start >= end) return;
                for (start..end) |t| {
                    kernels.layerNorm(
                        c.out[t * c.dim ..][0..c.dim],
                        c.x[t * c.dim ..][0..c.dim],
                        c.gamma,
                        c.beta,
                        1e-5,
                    );
                }
            }
        }.run, &ctx);
    }

    fn parallelLinearBiasPacked(
        self: *WhisperModel,
        y_out: []f32,
        x_mat: []const f32,
        x_packed: ?[]const PackedAct4,
        w: WeightMatrix,
        bias: ?[]const f32,
        n_tokens: usize,
    ) void {
        if (x_packed == null and w.tryGpuMatMul(y_out, x_mat, bias, n_tokens)) return;
        var next_row = std.atomic.Value(usize).init(0);
        const Ctx = struct {
            y_out: []f32,
            x_mat: []const f32,
            x_packed: ?[]const PackedAct4,
            w: WeightMatrix,
            bias: ?[]const f32,
            n_tokens: usize,
            next_row: *std.atomic.Value(usize),
        };
        const ctx = Ctx{
            .y_out = y_out,
            .x_mat = x_mat,
            .x_packed = x_packed,
            .w = w,
            .bias = bias,
            .n_tokens = n_tokens,
            .next_row = &next_row,
        };
        self.pool.dispatch(struct {
            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const out_dim = c.w.out_dim;
                const tile: usize = 32;
                while (true) {
                    const r_start = c.next_row.fetchAdd(tile, .monotonic);
                    if (r_start >= out_dim) break;
                    const r_end = @min(out_dim, r_start + tile);

                    if (c.w.dtype == .q5_0 and c.x_packed != null) {
                        const blocks: [*]align(1) const BlockQ5_0 = @ptrCast(c.w.data.ptr);
                        kernels.matMulQ5_0Packed4Range(c.y_out, out_dim, blocks, c.x_packed.?, c.n_tokens, c.w.in_dim, r_start, r_end);
                    } else {
                        c.w.matMulRange(c.y_out, out_dim, c.x_mat, c.n_tokens, r_start, r_end);
                    }
                    if (c.bias) |b| {
                        for (0..c.n_tokens) |t| {
                            const row = c.y_out[t * out_dim ..];
                            for (r_start..r_end) |r| row[r] += b[r];
                        }
                    }
                }
            }
        }.run, &ctx);
    }

    fn parallelLinearBiasGeluPacked(
        self: *WhisperModel,
        y_out: []f32,
        x_mat: []const f32,
        x_packed: ?[]const PackedAct4,
        w: WeightMatrix,
        bias: []const f32,
        n_tokens: usize,
    ) void {
        var next_row = std.atomic.Value(usize).init(0);
        const Ctx = struct {
            y_out: []f32,
            x_mat: []const f32,
            x_packed: ?[]const PackedAct4,
            w: WeightMatrix,
            bias: []const f32,
            n_tokens: usize,
            next_row: *std.atomic.Value(usize),
        };
        const ctx = Ctx{
            .y_out = y_out,
            .x_mat = x_mat,
            .x_packed = x_packed,
            .w = w,
            .bias = bias,
            .n_tokens = n_tokens,
            .next_row = &next_row,
        };
        self.pool.dispatch(struct {
            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const out_dim = c.w.out_dim;
                const tile: usize = 32;
                while (true) {
                    const r_start = c.next_row.fetchAdd(tile, .monotonic);
                    if (r_start >= out_dim) break;
                    const r_end = @min(out_dim, r_start + tile);

                    if (c.w.dtype == .q5_0 and c.x_packed != null) {
                        const blocks: [*]align(1) const BlockQ5_0 = @ptrCast(c.w.data.ptr);
                        kernels.matMulQ5_0Packed4Range(c.y_out, out_dim, blocks, c.x_packed.?, c.n_tokens, c.w.in_dim, r_start, r_end);
                    } else {
                        c.w.matMulRange(c.y_out, out_dim, c.x_mat, c.n_tokens, r_start, r_end);
                    }
                    for (0..c.n_tokens) |t| {
                        const slice = c.y_out[t * out_dim + r_start .. t * out_dim + r_end];
                        kernels.addBiasInPlace(slice, c.bias[r_start..r_end]);
                        kernels.geluApproxTanhInPlace(slice);
                    }
                }
            }
        }.run, &ctx);
    }

    fn parallelLinearBiasResidualPacked(
        self: *WhisperModel,
        residual_io: []f32,
        tmp_out: []f32,
        x_mat: []const f32,
        x_packed: ?[]const PackedAct4,
        w: WeightMatrix,
        bias: []const f32,
        n_tokens: usize,
    ) void {
        var next_row = std.atomic.Value(usize).init(0);
        const Ctx = struct {
            residual_io: []f32,
            tmp_out: []f32,
            x_mat: []const f32,
            x_packed: ?[]const PackedAct4,
            w: WeightMatrix,
            bias: []const f32,
            n_tokens: usize,
            next_row: *std.atomic.Value(usize),
        };
        const ctx = Ctx{
            .residual_io = residual_io,
            .tmp_out = tmp_out,
            .x_mat = x_mat,
            .x_packed = x_packed,
            .w = w,
            .bias = bias,
            .n_tokens = n_tokens,
            .next_row = &next_row,
        };
        self.pool.dispatch(struct {
            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const out_dim = c.w.out_dim;
                const tile: usize = 32;
                while (true) {
                    const r_start = c.next_row.fetchAdd(tile, .monotonic);
                    if (r_start >= out_dim) break;
                    const r_end = @min(out_dim, r_start + tile);

                    if (c.w.dtype == .q5_0 and c.x_packed != null) {
                        const blocks: [*]align(1) const BlockQ5_0 = @ptrCast(c.w.data.ptr);
                        kernels.matMulQ5_0Packed4Range(c.tmp_out, out_dim, blocks, c.x_packed.?, c.n_tokens, c.w.in_dim, r_start, r_end);
                    } else {
                        c.w.matMulRange(c.tmp_out, out_dim, c.x_mat, c.n_tokens, r_start, r_end);
                    }
                    for (0..c.n_tokens) |t| {
                        const dst = c.residual_io[t * out_dim ..];
                        const src = c.tmp_out[t * out_dim ..];
                        for (r_start..r_end) |r| {
                            dst[r] += src[r] + c.bias[r];
                        }
                    }
                }
            }
        }.run, &ctx);
    }

    fn parallelMatVecBias(
        self: *WhisperModel,
        y_out: []f32,
        x_f32: []const f32,
        x_q8: ?[]const BlockQ8_0,
        w: WeightMatrix,
        bias: ?[]const f32,
        n_rows: usize,
    ) void {
        var next_row = std.atomic.Value(usize).init(0);
        const Ctx = struct {
            y_out: []f32,
            x_f32: []const f32,
            x_q8: ?[]const BlockQ8_0,
            w: WeightMatrix,
            bias: ?[]const f32,
            n_rows: usize,
            next_row: *std.atomic.Value(usize),
        };
        const ctx = Ctx{
            .y_out = y_out,
            .x_f32 = x_f32,
            .x_q8 = x_q8,
            .w = w,
            .bias = bias,
            .n_rows = n_rows,
            .next_row = &next_row,
        };
        self.pool.dispatch(struct {
            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const tile: usize = 32;
                while (true) {
                    const r_start = c.next_row.fetchAdd(tile, .monotonic);
                    if (r_start >= c.n_rows) break;
                    const r_end = @min(c.n_rows, r_start + tile);

                    if (c.w.dtype == .q5_0 and c.x_q8 != null) {
                        const blocks: [*]align(1) const BlockQ5_0 = @ptrCast(c.w.data.ptr);
                        kernels.matVecQ5_0Q8_0Range(c.y_out, blocks, c.x_q8.?, c.w.in_dim, r_start, r_end);
                    } else {
                        c.w.matMulRange(c.y_out, c.w.out_dim, c.x_f32, 1, r_start, r_end);
                    }
                    if (c.bias) |b| {
                        for (r_start..r_end) |r| c.y_out[r] += b[r];
                    }
                }
            }
        }.run, &ctx);
    }

    fn parallelMatVecBiasGelu(
        self: *WhisperModel,
        y_out: []f32,
        x_f32: []const f32,
        x_q8: ?[]const BlockQ8_0,
        w: WeightMatrix,
        bias: []const f32,
    ) void {
        var next_row = std.atomic.Value(usize).init(0);
        const Ctx = struct {
            y_out: []f32,
            x_f32: []const f32,
            x_q8: ?[]const BlockQ8_0,
            w: WeightMatrix,
            bias: []const f32,
            next_row: *std.atomic.Value(usize),
        };
        const ctx = Ctx{
            .y_out = y_out,
            .x_f32 = x_f32,
            .x_q8 = x_q8,
            .w = w,
            .bias = bias,
            .next_row = &next_row,
        };
        self.pool.dispatch(struct {
            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const out_dim = c.w.out_dim;
                const tile: usize = 32;
                while (true) {
                    const r_start = c.next_row.fetchAdd(tile, .monotonic);
                    if (r_start >= out_dim) break;
                    const r_end = @min(out_dim, r_start + tile);

                    if (c.w.dtype == .q5_0 and c.x_q8 != null) {
                        const blocks: [*]align(1) const BlockQ5_0 = @ptrCast(c.w.data.ptr);
                        kernels.matVecQ5_0Q8_0Range(c.y_out, blocks, c.x_q8.?, c.w.in_dim, r_start, r_end);
                    } else {
                        c.w.matMulRange(c.y_out, out_dim, c.x_f32, 1, r_start, r_end);
                    }
                    const slice = c.y_out[r_start..r_end];
                    kernels.addBiasInPlace(slice, c.bias[r_start..r_end]);
                    kernels.geluApproxTanhInPlace(slice);
                }
            }
        }.run, &ctx);
    }

    fn parallelMatVecBiasResidual(
        self: *WhisperModel,
        residual_io: []f32,
        x_f32: []const f32,
        x_q8: ?[]const BlockQ8_0,
        w: WeightMatrix,
        bias: []const f32,
    ) void {
        var next_row = std.atomic.Value(usize).init(0);
        const Ctx = struct {
            residual_io: []f32,
            x_f32: []const f32,
            x_q8: ?[]const BlockQ8_0,
            w: WeightMatrix,
            bias: []const f32,
            next_row: *std.atomic.Value(usize),
        };
        const ctx = Ctx{
            .residual_io = residual_io,
            .x_f32 = x_f32,
            .x_q8 = x_q8,
            .w = w,
            .bias = bias,
            .next_row = &next_row,
        };
        self.pool.dispatch(struct {
            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const out_dim = c.w.out_dim;
                const tile: usize = 32;
                var tmp_tile: [32]f32 = undefined;
                while (true) {
                    const r_start = c.next_row.fetchAdd(tile, .monotonic);
                    if (r_start >= out_dim) break;
                    const r_end = @min(out_dim, r_start + tile);
                    const n_r = r_end - r_start;

                    if (c.w.dtype == .q5_0 and c.x_q8 != null) {
                        const blocks: [*]align(1) const BlockQ5_0 = @ptrCast(c.w.data.ptr);
                        const n_blocks = c.w.in_dim / 32;
                        kernels.matVecQ5_0Q8_0Range(tmp_tile[0..n_r], blocks + r_start * n_blocks, c.x_q8.?, c.w.in_dim, 0, n_r);
                        for (0..n_r) |i| {
                            c.residual_io[r_start + i] += tmp_tile[i] + c.bias[r_start + i];
                        }
                    } else {
                        for (r_start..r_end) |r| {
                            c.residual_io[r] += c.w.dotRow(r, c.x_f32) + c.bias[r];
                        }
                    }
                }
            }
        }.run, &ctx);
    }

    fn parallelEncoderAttention(
        self: *WhisperModel,
        out: []f32,
        q: []const f32,
        k: []const f32,
        v: []const f32,
        k_hm: []f32,
        v_hm: []f32,
        n_ctx: usize,
        n_head: usize,
        head_dim: usize,
    ) void {
        // 1. Pack K and V into head-major contiguous layout [n_head, n_ctx, head_dim]
        {
            var next_head = std.atomic.Value(usize).init(0);
            const PackCtx = struct {
                k: []const f32,
                v: []const f32,
                k_hm: []f32,
                v_hm: []f32,
                n_ctx: usize,
                n_head: usize,
                head_dim: usize,
                next_head: *std.atomic.Value(usize),
            };
            const pctx = PackCtx{
                .k = k,
                .v = v,
                .k_hm = k_hm,
                .v_hm = v_hm,
                .n_ctx = n_ctx,
                .n_head = n_head,
                .head_dim = head_dim,
                .next_head = &next_head,
            };
            self.pool.dispatch(struct {
                fn run(raw: *const anyopaque, _: usize, _: usize) void {
                    const c: *const PackCtx = @ptrCast(@alignCast(raw));
                    const d_model = c.n_head * c.head_dim;
                    const head_stride = c.n_ctx * c.head_dim;
                    while (true) {
                        const h = c.next_head.fetchAdd(1, .monotonic);
                        if (h >= c.n_head) break;
                        const h_off = h * c.head_dim;
                        const kh = c.k_hm[h * head_stride ..][0..head_stride];
                        const vh = c.v_hm[h * head_stride ..][0..head_stride];
                        for (0..c.n_ctx) |j| {
                            @memcpy(kh[j * c.head_dim ..][0..c.head_dim], c.k[j * d_model + h_off ..][0..c.head_dim]);
                            @memcpy(vh[j * c.head_dim ..][0..c.head_dim], c.v[j * d_model + h_off ..][0..c.head_dim]);
                        }
                    }
                }
            }.run, &pctx);
        }

        // 2. Dynamic tile-stealing attention over (head, 32-query tile) using head-major K/V + fastExp4
        var next_tile = std.atomic.Value(usize).init(0);
        const q_tile: usize = 32;
        const n_q_tiles = (n_ctx + q_tile - 1) / q_tile;
        const total_tiles = n_head * n_q_tiles;
        const Ctx = struct {
            out: []f32,
            q: []const f32,
            k_hm: []const f32,
            v_hm: []const f32,
            n_ctx: usize,
            n_head: usize,
            head_dim: usize,
            n_q_tiles: usize,
            total_tiles: usize,
            scale: f32,
            next_tile: *std.atomic.Value(usize),
        };
        const ctx = Ctx{
            .out = out,
            .q = q,
            .k_hm = k_hm,
            .v_hm = v_hm,
            .n_ctx = n_ctx,
            .n_head = n_head,
            .head_dim = head_dim,
            .n_q_tiles = n_q_tiles,
            .total_tiles = total_tiles,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .next_tile = &next_tile,
        };
        self.pool.dispatch(struct {
            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const d_model = c.n_head * c.head_dim;
                const head_stride = c.n_ctx * c.head_dim;
                while (true) {
                    const tile_idx = c.next_tile.fetchAdd(1, .monotonic);
                    if (tile_idx >= c.total_tiles) break;
                    const h = tile_idx / c.n_q_tiles;
                    const q_start = (tile_idx % c.n_q_tiles) * q_tile;
                    const q_end = @min(c.n_ctx, q_start + q_tile);
                    const h_off = h * c.head_dim;
                    const kh = c.k_hm[h * head_stride ..][0..head_stride];
                    const vh = c.v_hm[h * head_stride ..][0..head_stride];
                    for (q_start..q_end) |i| {
                        const qi = c.q[i * d_model + h_off ..][0..c.head_dim];
                        const oi = c.out[i * d_model + h_off ..][0..c.head_dim];
                        onlineAttentionHeadContiguous(oi, qi, kh, vh, c.n_ctx, c.head_dim, c.scale);
                    }
                }
            }
        }.run, &ctx);
    }

    fn parallelSingleQueryAttention(
        self: *WhisperModel,
        out: []f32,
        q: []const f32,
        k_cache: []const f32,
        v_cache: []const f32,
        n_kv: usize,
        n_head: usize,
        head_dim: usize,
        scale: f32,
    ) void {
        const Ctx = struct {
            out: []f32,
            q: []const f32,
            k: []const f32,
            v: []const f32,
            n_kv: usize,
            n_head: usize,
            head_dim: usize,
            scale: f32,
        };
        const ctx = Ctx{
            .out = out,
            .q = q,
            .k = k_cache,
            .v = v_cache,
            .n_kv = n_kv,
            .n_head = n_head,
            .head_dim = head_dim,
            .scale = scale,
        };
        self.pool.dispatch(struct {
            fn run(raw: *const anyopaque, wid: usize, n_workers: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const d_model = c.n_head * c.head_dim;
                var h = wid;
                while (h < c.n_head) : (h += n_workers) {
                    const h_off = h * c.head_dim;
                    const qh = c.q[h_off..][0..c.head_dim];
                    const oh = c.out[h_off..][0..c.head_dim];
                    onlineAttentionHead(oh, qh, c.k, c.v, c.n_kv, d_model, h_off, c.head_dim, c.scale);
                }
            }
        }.run, &ctx);
    }
};

fn singleQueryAttention(
    out: []f32,
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    n_kv: usize,
    n_head: usize,
    head_dim: usize,
    scale: f32,
) void {
    const d_model = n_head * head_dim;
    for (0..n_head) |h| {
        const h_off = h * head_dim;
        onlineAttentionHead(out[h_off..][0..head_dim], q[h_off..][0..head_dim], k_cache, v_cache, n_kv, d_model, h_off, head_dim, scale);
    }
}

/// Head-major contiguous online softmax attention processing 4 keys at a time with `fastExp4`
/// (ZERO scalar `@exp` / `bl _expf` calls in the inner loop).
fn onlineAttentionHeadContiguous(
    out: []f32,
    q: []const f32,
    k_head: []const f32,
    v_head: []const f32,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
) void {
    const V8 = @Vector(8, f32);
    const V4 = @Vector(4, f32);
    @memset(out, 0.0);
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0.0;

    var j: usize = 0;
    while (j + 3 < n_kv) : (j += 4) {
        const k0 = k_head[(j + 0) * head_dim ..][0..head_dim];
        const k1 = k_head[(j + 1) * head_dim ..][0..head_dim];
        const k2 = k_head[(j + 2) * head_dim ..][0..head_dim];
        const k3 = k_head[(j + 3) * head_dim ..][0..head_dim];

        var d0: V8 = @splat(0.0);
        var d1: V8 = @splat(0.0);
        var d2: V8 = @splat(0.0);
        var d3: V8 = @splat(0.0);
        var d: usize = 0;
        while (d + 7 < head_dim) : (d += 8) {
            const qv: V8 = q[d..][0..8].*;
            d0 = @mulAdd(V8, qv, k0[d..][0..8].*, d0);
            d1 = @mulAdd(V8, qv, k1[d..][0..8].*, d1);
            d2 = @mulAdd(V8, qv, k2[d..][0..8].*, d2);
            d3 = @mulAdd(V8, qv, k3[d..][0..8].*, d3);
        }
        var s0: f32 = @reduce(.Add, d0);
        var s1: f32 = @reduce(.Add, d1);
        var s2: f32 = @reduce(.Add, d2);
        var s3: f32 = @reduce(.Add, d3);
        while (d < head_dim) : (d += 1) {
            const qd = q[d];
            s0 = @mulAdd(f32, qd, k0[d], s0);
            s1 = @mulAdd(f32, qd, k1[d], s1);
            s2 = @mulAdd(f32, qd, k2[d], s2);
            s3 = @mulAdd(f32, qd, k3[d], s3);
        }

        const scores: V4 = V4{ s0, s1, s2, s3 } * @as(V4, @splat(scale));
        const block_max = @reduce(.Max, scores);
        const new_m = @max(m, block_max);

        const w_vec = kernels.fastExp4(scores - @as(V4, @splat(new_m)));
        const w: [4]f32 = w_vec;

        const v0 = v_head[(j + 0) * head_dim ..][0..head_dim];
        const v1 = v_head[(j + 1) * head_dim ..][0..head_dim];
        const v2 = v_head[(j + 2) * head_dim ..][0..head_dim];
        const v3 = v_head[(j + 3) * head_dim ..][0..head_dim];
        const w0_v: V8 = @splat(w[0]);
        const w1_v: V8 = @splat(w[1]);
        const w2_v: V8 = @splat(w[2]);
        const w3_v: V8 = @splat(w[3]);

        if (new_m > m) {
            const alpha: f32 = if (std.math.isInf(m)) 0.0 else kernels.fastExp4(@as(V4, @splat(m - new_m)))[0];
            l = l * alpha + (w[0] + w[1] + w[2] + w[3]);
            m = new_m;
            const alpha_v: V8 = @splat(alpha);
            var u: usize = 0;
            while (u + 7 < head_dim) : (u += 8) {
                var acc: V8 = out[u..][0..8].* * alpha_v;
                acc = @mulAdd(V8, v0[u..][0..8].*, w0_v, acc);
                acc = @mulAdd(V8, v1[u..][0..8].*, w1_v, acc);
                acc = @mulAdd(V8, v2[u..][0..8].*, w2_v, acc);
                acc = @mulAdd(V8, v3[u..][0..8].*, w3_v, acc);
                out[u..][0..8].* = acc;
            }
            while (u < head_dim) : (u += 1) {
                var acc = out[u] * alpha;
                acc = @mulAdd(f32, v0[u], w[0], acc);
                acc = @mulAdd(f32, v1[u], w[1], acc);
                acc = @mulAdd(f32, v2[u], w[2], acc);
                acc = @mulAdd(f32, v3[u], w[3], acc);
                out[u] = acc;
            }
        } else {
            l += w[0] + w[1] + w[2] + w[3];
            var u: usize = 0;
            while (u + 7 < head_dim) : (u += 8) {
                var acc: V8 = out[u..][0..8].*;
                acc = @mulAdd(V8, v0[u..][0..8].*, w0_v, acc);
                acc = @mulAdd(V8, v1[u..][0..8].*, w1_v, acc);
                acc = @mulAdd(V8, v2[u..][0..8].*, w2_v, acc);
                acc = @mulAdd(V8, v3[u..][0..8].*, w3_v, acc);
                out[u..][0..8].* = acc;
            }
            while (u < head_dim) : (u += 1) {
                var acc = out[u];
                acc = @mulAdd(f32, v0[u], w[0], acc);
                acc = @mulAdd(f32, v1[u], w[1], acc);
                acc = @mulAdd(f32, v2[u], w[2], acc);
                acc = @mulAdd(f32, v3[u], w[3], acc);
                out[u] = acc;
            }
        }
    }

    while (j < n_kv) : (j += 1) {
        const kj = k_head[j * head_dim ..][0..head_dim];
        const vj = v_head[j * head_dim ..][0..head_dim];
        var dot_v: V8 = @splat(0.0);
        var d: usize = 0;
        while (d + 7 < head_dim) : (d += 8) {
            dot_v = @mulAdd(V8, q[d..][0..8].*, kj[d..][0..8].*, dot_v);
        }
        var score: f32 = @reduce(.Add, dot_v);
        while (d < head_dim) : (d += 1) {
            score = @mulAdd(f32, q[d], kj[d], score);
        }
        score *= scale;

        if (score > m) {
            const alpha: f32 = if (std.math.isInf(m)) 0.0 else kernels.fastExp4(@as(V4, @splat(m - score)))[0];
            const alpha_v: V8 = @splat(alpha);
            l = l * alpha + 1.0;
            m = score;
            var u: usize = 0;
            while (u + 7 < head_dim) : (u += 8) {
                out[u..][0..8].* = @mulAdd(V8, out[u..][0..8].*, alpha_v, vj[u..][0..8].*);
            }
            while (u < head_dim) : (u += 1) {
                out[u] = @mulAdd(f32, out[u], alpha, vj[u]);
            }
        } else {
            const w: f32 = kernels.fastExp4(@as(V4, @splat(score - m)))[0];
            const w_v: V8 = @splat(w);
            l += w;
            var u: usize = 0;
            while (u + 7 < head_dim) : (u += 8) {
                out[u..][0..8].* = @mulAdd(V8, vj[u..][0..8].*, w_v, out[u..][0..8].*);
            }
            while (u < head_dim) : (u += 1) {
                out[u] = @mulAdd(f32, vj[u], w, out[u]);
            }
        }
    }

    if (l > 0.0) {
        const inv_l: f32 = 1.0 / l;
        const inv_v: V8 = @splat(inv_l);
        var u: usize = 0;
        while (u + 7 < head_dim) : (u += 8) {
            out[u..][0..8].* = out[u..][0..8].* * inv_v;
        }
        while (u < head_dim) : (u += 1) {
            out[u] *= inv_l;
        }
    }
}

/// Online / streaming softmax attention for a single head (O(head_dim) scratch, zero T*T matrix).
fn onlineAttentionHead(
    out: []f32,
    q: []const f32,
    k_all: []const f32,
    v_all: []const f32,
    n_kv: usize,
    d_model: usize,
    h_off: usize,
    head_dim: usize,
    scale: f32,
) void {
    const V8 = @Vector(8, f32);
    @memset(out, 0.0);
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0.0;

    for (0..n_kv) |j| {
        const kj = k_all[j * d_model + h_off ..][0..head_dim];
        const vj = v_all[j * d_model + h_off ..][0..head_dim];

        // Dot product q . kj
        var dot_v: V8 = @splat(0.0);
        var d: usize = 0;
        while (d + 7 < head_dim) : (d += 8) {
            const qv: V8 = q[d..][0..8].*;
            const kv: V8 = kj[d..][0..8].*;
            dot_v = @mulAdd(V8, qv, kv, dot_v);
        }
        var score: f32 = @reduce(.Add, dot_v);
        while (d < head_dim) : (d += 1) {
            score = @mulAdd(f32, q[d], kj[d], score);
        }
        score *= scale;

        if (score > m) {
            const alpha = if (std.math.isInf(m)) 0.0 else @exp(m - score);
            const alpha_v: V8 = @splat(alpha);
            l = l * alpha + 1.0;
            m = score;
            var u: usize = 0;
            while (u + 7 < head_dim) : (u += 8) {
                const ov: V8 = out[u..][0..8].*;
                const vv: V8 = vj[u..][0..8].*;
                out[u..][0..8].* = @mulAdd(V8, ov, alpha_v, vv);
            }
            while (u < head_dim) : (u += 1) {
                out[u] = @mulAdd(f32, out[u], alpha, vj[u]);
            }
        } else {
            const w = @exp(score - m);
            const w_v: V8 = @splat(w);
            l += w;
            var u: usize = 0;
            while (u + 7 < head_dim) : (u += 8) {
                const ov: V8 = out[u..][0..8].*;
                const vv: V8 = vj[u..][0..8].*;
                out[u..][0..8].* = @mulAdd(V8, vv, w_v, ov);
            }
            while (u < head_dim) : (u += 1) {
                out[u] = @mulAdd(f32, vj[u], w, out[u]);
            }
        }
    }

    if (l > 0.0) {
        const inv_l: f32 = 1.0 / l;
        const inv_v: V8 = @splat(inv_l);
        var u: usize = 0;
        while (u + 7 < head_dim) : (u += 8) {
            const ov: V8 = out[u..][0..8].*;
            out[u..][0..8].* = ov * inv_v;
        }
        while (u < head_dim) : (u += 1) {
            out[u] *= inv_l;
        }
    }
}

/// Convert raw Whisper decoder tokens (including timestamp tokens `>= special.beg`, `dt = 0.02s`)
/// into timestamped segments and proportionally distributed word spans.
pub fn tokensToSegments(
    allocator: std.mem.Allocator,
    tokens: []const u32,
    vocab: []const []const u8,
    special: SpecialTokens,
    chunk_offset_s: f64,
    chunk_duration_s: f64,
) ![]SegmentTimestamp {
    const dt_s: f64 = 0.02;

    var segments = std.ArrayList(SegmentTimestamp).empty;
    errdefer {
        for (segments.items) |*seg| seg.deinit(allocator);
        segments.deinit(allocator);
    }

    var seg_text = std.ArrayList(u8).empty;
    defer seg_text.deinit(allocator);

    var seg_start_s: ?f64 = null;

    for (tokens) |tok| {
        if (tok >= special.beg) {
            const ts_s = chunk_offset_s + @as(f64, @floatFromInt(tok - special.beg)) * dt_s;
            if (seg_text.items.len > 0) {
                const t1 = seg_start_s orelse chunk_offset_s;
                const t2 = @max(t1, ts_s);
                const owned_text = try allocator.dupe(u8, seg_text.items);
                errdefer allocator.free(owned_text);
                const words = try splitWordsWithTimestamps(allocator, owned_text, t1, t2);
                errdefer {
                    for (words) |*w| w.deinit(allocator);
                    allocator.free(words);
                }
                try segments.append(allocator, .{
                    .start_s = t1,
                    .end_s = t2,
                    .text = owned_text,
                    .words = words,
                });
                seg_text.clearRetainingCapacity();
                seg_start_s = null;
            } else {
                seg_start_s = if (seg_start_s) |prev| @max(prev, ts_s) else ts_s;
            }
        } else if (tok < special.eot and tok < vocab.len) {
            try seg_text.appendSlice(allocator, vocab[tok]);
        }
    }

    if (seg_text.items.len > 0) {
        const t1 = seg_start_s orelse chunk_offset_s;
        const t2 = @max(t1, chunk_offset_s + chunk_duration_s);
        const owned_text = try allocator.dupe(u8, seg_text.items);
        errdefer allocator.free(owned_text);
        const words = try splitWordsWithTimestamps(allocator, owned_text, t1, t2);
        errdefer {
            for (words) |*w| w.deinit(allocator);
            allocator.free(words);
        }
        try segments.append(allocator, .{
            .start_s = t1,
            .end_s = t2,
            .text = owned_text,
            .words = words,
        });
    }

    return segments.toOwnedSlice(allocator);
}

fn splitWordsWithTimestamps(
    allocator: std.mem.Allocator,
    text: []const u8,
    start_s: f64,
    end_s: f64,
) ![]WordTimestamp {
    var slices = std.ArrayList([]const u8).empty;
    defer slices.deinit(allocator);

    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and std.ascii.isWhitespace(text[i])) : (i += 1) {}
        if (i >= text.len) break;
        const w_start = i;
        while (i < text.len and !std.ascii.isWhitespace(text[i])) : (i += 1) {}
        try slices.append(allocator, text[w_start..i]);
    }

    if (slices.items.len == 0) {
        return allocator.alloc(WordTimestamp, 0);
    }

    var total_bytes: usize = 0;
    for (slices.items) |w| total_bytes += w.len;
    const denom: f64 = @floatFromInt(@max(@as(usize, 1), total_bytes));
    const dur: f64 = @max(0.0, end_s - start_s);

    const out = try allocator.alloc(WordTimestamp, slices.items.len);
    var initialized: usize = 0;
    errdefer {
        for (out[0..initialized]) |*w| w.deinit(allocator);
        allocator.free(out);
    }

    var cum_bytes: usize = 0;
    for (slices.items, 0..) |w, idx| {
        const w_start = start_s + dur * (@as(f64, @floatFromInt(cum_bytes)) / denom);
        cum_bytes += w.len;
        const w_end = if (idx + 1 == slices.items.len)
            end_s
        else
            start_s + dur * (@as(f64, @floatFromInt(cum_bytes)) / denom);

        out[idx] = .{
            .word = try allocator.dupe(u8, w),
            .start_s = w_start,
            .end_s = @max(w_start, w_end),
        };
        initialized += 1;
    }

    return out;
}

fn argmax(logits: []const f32) u32 {
    var best_idx: usize = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

fn readU32(bytes: []const u8, off: *usize) WhisperError!u32 {
    if (off.* + 4 > bytes.len) return error.TruncatedFile;
    const val = std.mem.readInt(u32, bytes[off.*..][0..4], .little);
    off.* += 4;
    return val;
}

fn ggmlByteSize(dtype: GgmlType, ne: usize) WhisperError!usize {
    return switch (dtype) {
        .f32 => std.math.mul(usize, ne, 4) catch return error.InvalidTensorShape,
        .f16 => std.math.mul(usize, ne, 2) catch return error.InvalidTensorShape,
        .q5_0 => blk: {
            if (ne % 32 != 0) return error.InvalidTensorShape;
            break :blk std.math.mul(usize, ne / 32, @sizeOf(BlockQ5_0)) catch return error.InvalidTensorShape;
        },
        .q8_0 => blk: {
            if (ne % 32 != 0) return error.InvalidTensorShape;
            break :blk std.math.mul(usize, ne / 32, @sizeOf(BlockQ8_0)) catch return error.InvalidTensorShape;
        },
        else => error.UnsupportedDtype,
    };
}

fn getTensor(map: *const std.StringHashMap(RawTensor), name: []const u8) WhisperError!RawTensor {
    return map.get(name) orelse error.MissingTensor;
}

fn getLayerTensor(
    map: *const std.StringHashMap(RawTensor),
    buf: *[128]u8,
    comptime fmt: []const u8,
    layer_idx: usize,
) WhisperError!RawTensor {
    const name = std.fmt.bufPrint(buf, fmt, .{layer_idx}) catch return error.MissingTensor;
    return getTensor(map, name);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "langId and SpecialTokens for v3-turbo (n_vocab = 51866)" {
    try std.testing.expectEqual(@as(?u32, 0), langId("en"));
    try std.testing.expectEqual(@as(?u32, 4), langId("ru"));
    try std.testing.expectEqual(@as(?u32, 99), langId("yue"));
    try std.testing.expectEqual(@as(?u32, null), langId("xx"));

    const sp = SpecialTokens.fromVocabSize(51866);
    try std.testing.expect(sp.is_multilingual);
    try std.testing.expectEqual(@as(u32, 100), sp.n_langs);
    try std.testing.expectEqual(@as(u32, 50257), sp.eot);
    try std.testing.expectEqual(@as(u32, 50258), sp.sot);
    try std.testing.expectEqual(@as(u32, 50259), sp.sot + 1 + langId("en").?);
    try std.testing.expectEqual(@as(u32, 50263), sp.sot + 1 + langId("ru").?);
    try std.testing.expectEqual(@as(u32, 50359), sp.translate);
    try std.testing.expectEqual(@as(u32, 50360), sp.transcribe);
    try std.testing.expectEqual(@as(u32, 50361), sp.solm);
    try std.testing.expectEqual(@as(u32, 50362), sp.prev);
    try std.testing.expectEqual(@as(u32, 50363), sp.nosp);
    try std.testing.expectEqual(@as(u32, 50364), sp.not);
    try std.testing.expectEqual(@as(u32, 50365), sp.beg);
}

test "load ggml-large-v3-turbo-q5_0.bin header and 587 tensors if present" {
    const model_path = "/Users/vedmalex/work/AI/whisper.cpp/models/ggml-large-v3-turbo-q5_0.bin";
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const model = WhisperModel.initFromGgml(allocator, io, model_path, 2) catch |err| {
        if (err == error.FileNotFound) return; // Skip gracefully if model not on disk
        return err;
    };
    defer model.deinit();

    try std.testing.expectEqual(@as(u32, 51866), model.hparams.n_vocab);
    try std.testing.expectEqual(@as(u32, 1500), model.hparams.n_audio_ctx);
    try std.testing.expectEqual(@as(u32, 1280), model.hparams.n_audio_state);
    try std.testing.expectEqual(@as(u32, 20), model.hparams.n_audio_head);
    try std.testing.expectEqual(@as(u32, 32), model.hparams.n_audio_layer);
    try std.testing.expectEqual(@as(u32, 448), model.hparams.n_text_ctx);
    try std.testing.expectEqual(@as(u32, 1280), model.hparams.n_text_state);
    try std.testing.expectEqual(@as(u32, 20), model.hparams.n_text_head);
    try std.testing.expectEqual(@as(u32, 4), model.hparams.n_text_layer);
    try std.testing.expectEqual(@as(u32, 128), model.hparams.n_mels);
    try std.testing.expectEqual(@as(usize, 50257), model.vocab.len);
    try std.testing.expectEqual(@as(usize, 587), model.n_tensors);
}

fn appendU32Le(list: *std.ArrayList(u8), allocator: std.mem.Allocator, val: u32) !void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, val, .little);
    try list.appendSlice(allocator, &buf);
}

fn appendTensor(
    list: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    name: []const u8,
    dtype: GgmlType,
    dims: []const u32,
) !void {
    try appendU32Le(list, allocator, @intCast(dims.len));
    try appendU32Le(list, allocator, @intCast(name.len));
    try appendU32Le(list, allocator, @intFromEnum(dtype));
    var ne: usize = 1;
    for (dims) |d| {
        try appendU32Le(list, allocator, d);
        ne *= d;
    }
    try list.appendSlice(allocator, name);
    const nbytes = try ggmlByteSize(dtype, ne);
    const old_len = list.items.len;
    try list.resize(allocator, old_len + nbytes);
    @memset(list.items[old_len..], 0);
}

test "WhisperModel synthetic tiny GGML encode/decode/multi-chunk" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Validate M4: n_vocab too small for special tokens -> error.InvalidModelHeader
    {
        var bad = std.ArrayList(u8).empty;
        defer bad.deinit(allocator);
        try appendU32Le(&bad, allocator, WhisperMagic);
        try appendU32Le(&bad, allocator, 100); // n_vocab < special.beg
        try appendU32Le(&bad, allocator, 2); // n_audio_ctx
        try appendU32Le(&bad, allocator, 32); // n_audio_state
        try appendU32Le(&bad, allocator, 2); // n_audio_head
        try appendU32Le(&bad, allocator, 1); // n_audio_layer
        try appendU32Le(&bad, allocator, 8); // n_text_ctx
        try appendU32Le(&bad, allocator, 32); // n_text_state
        try appendU32Le(&bad, allocator, 2); // n_text_head
        try appendU32Le(&bad, allocator, 1); // n_text_layer
        try appendU32Le(&bad, allocator, 8); // n_mels
        try appendU32Le(&bad, allocator, 0); // ftype
        try std.testing.expectError(error.InvalidModelHeader, WhisperModel.initFromBytes(allocator, io, bad.items, 2));
    }

    // 2. Build a complete synthetic tiny GGML Whisper model in memory (no external files)
    const n_vocab: u32 = 51866;
    const n_audio_ctx: u32 = 2;
    const d_audio: u32 = 32;
    const n_audio_head: u32 = 2;
    const n_audio_layer: u32 = 1;
    const n_text_ctx: u32 = 8;
    const d_text: u32 = 32;
    const n_text_head: u32 = 2;
    const n_text_layer: u32 = 1;
    const n_mels: u32 = 8;
    const n_fft: u32 = 201;

    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);

    try appendU32Le(&buf, allocator, WhisperMagic);
    try appendU32Le(&buf, allocator, n_vocab);
    try appendU32Le(&buf, allocator, n_audio_ctx);
    try appendU32Le(&buf, allocator, d_audio);
    try appendU32Le(&buf, allocator, n_audio_head);
    try appendU32Le(&buf, allocator, n_audio_layer);
    try appendU32Le(&buf, allocator, n_text_ctx);
    try appendU32Le(&buf, allocator, d_text);
    try appendU32Le(&buf, allocator, n_text_head);
    try appendU32Le(&buf, allocator, n_text_layer);
    try appendU32Le(&buf, allocator, n_mels);
    try appendU32Le(&buf, allocator, 0); // ftype

    // Mel filters [n_mels, n_fft] f32
    try appendU32Le(&buf, allocator, n_mels);
    try appendU32Le(&buf, allocator, n_fft);
    const f_old = buf.items.len;
    try buf.resize(allocator, f_old + @as(usize, n_mels) * n_fft * 4);
    @memset(buf.items[f_old..], 0);

    // Vocab: 2 tokens ("hi", " ")
    try appendU32Le(&buf, allocator, 2);
    try appendU32Le(&buf, allocator, 2);
    try buf.appendSlice(allocator, "hi");
    try appendU32Le(&buf, allocator, 1);
    try buf.appendSlice(allocator, " ");

    // Encoder tensors (Q5_0 for linear layers to exercise PackedAct4 path)
    try appendTensor(&buf, allocator, "encoder.conv1.weight", .f32, &.{ n_mels * 3, d_audio });
    try appendTensor(&buf, allocator, "encoder.conv1.bias", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.conv2.weight", .f32, &.{ d_audio * 3, d_audio });
    try appendTensor(&buf, allocator, "encoder.conv2.bias", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.positional_embedding", .f32, &.{ d_audio, n_audio_ctx });
    try appendTensor(&buf, allocator, "encoder.ln_post.weight", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.ln_post.bias", .f32, &.{d_audio});

    try appendTensor(&buf, allocator, "encoder.blocks.0.attn_ln.weight", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.blocks.0.attn_ln.bias", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.blocks.0.attn.query.weight", .q5_0, &.{ d_audio, d_audio });
    try appendTensor(&buf, allocator, "encoder.blocks.0.attn.query.bias", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.blocks.0.attn.key.weight", .q5_0, &.{ d_audio, d_audio });
    try appendTensor(&buf, allocator, "encoder.blocks.0.attn.value.weight", .q5_0, &.{ d_audio, d_audio });
    try appendTensor(&buf, allocator, "encoder.blocks.0.attn.value.bias", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.blocks.0.attn.out.weight", .q5_0, &.{ d_audio, d_audio });
    try appendTensor(&buf, allocator, "encoder.blocks.0.attn.out.bias", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.blocks.0.mlp_ln.weight", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.blocks.0.mlp_ln.bias", .f32, &.{d_audio});
    try appendTensor(&buf, allocator, "encoder.blocks.0.mlp.0.weight", .q5_0, &.{ d_audio, 4 * d_audio });
    try appendTensor(&buf, allocator, "encoder.blocks.0.mlp.0.bias", .f32, &.{4 * d_audio});
    try appendTensor(&buf, allocator, "encoder.blocks.0.mlp.2.weight", .q5_0, &.{ 4 * d_audio, d_audio });
    try appendTensor(&buf, allocator, "encoder.blocks.0.mlp.2.bias", .f32, &.{d_audio});

    // Decoder tensors (Q5_0 for linear layers + tied token_embedding to exercise Q8_0 GEMV path)
    try appendTensor(&buf, allocator, "decoder.positional_embedding", .f32, &.{ d_text, n_text_ctx });
    try appendTensor(&buf, allocator, "decoder.token_embedding.weight", .q5_0, &.{ d_text, n_vocab });
    try appendTensor(&buf, allocator, "decoder.ln.weight", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.ln.bias", .f32, &.{d_text});

    try appendTensor(&buf, allocator, "decoder.blocks.0.attn_ln.weight", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.attn_ln.bias", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.attn.query.weight", .q5_0, &.{ d_text, d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.attn.query.bias", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.attn.key.weight", .q5_0, &.{ d_text, d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.attn.value.weight", .q5_0, &.{ d_text, d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.attn.value.bias", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.attn.out.weight", .q5_0, &.{ d_text, d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.attn.out.bias", .f32, &.{d_text});

    try appendTensor(&buf, allocator, "decoder.blocks.0.cross_attn_ln.weight", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.cross_attn_ln.bias", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.cross_attn.query.weight", .q5_0, &.{ d_text, d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.cross_attn.query.bias", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.cross_attn.key.weight", .q5_0, &.{ d_text, d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.cross_attn.value.weight", .q5_0, &.{ d_text, d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.cross_attn.value.bias", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.cross_attn.out.weight", .q5_0, &.{ d_text, d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.cross_attn.out.bias", .f32, &.{d_text});

    try appendTensor(&buf, allocator, "decoder.blocks.0.mlp_ln.weight", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.mlp_ln.bias", .f32, &.{d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.mlp.0.weight", .q5_0, &.{ d_text, 4 * d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.mlp.0.bias", .f32, &.{4 * d_text});
    try appendTensor(&buf, allocator, "decoder.blocks.0.mlp.2.weight", .q5_0, &.{ 4 * d_text, d_text });
    try appendTensor(&buf, allocator, "decoder.blocks.0.mlp.2.bias", .f32, &.{d_text});

    // n_threads = 4 > n_audio_ctx = 2 exercises M1 guard in parallelLayerNorm
    const model = try WhisperModel.initFromBytes(allocator, io, buf.items, 4);
    defer model.deinit();

    // 960 PCM samples -> 6 frames > chunk_frames (4), exercising 2-chunk transcription
    var pcm: [960]f32 = @splat(0.01);
    const text = try model.transcribe(allocator, &pcm, .{ .lang = "en", .no_timestamps = true });
    defer allocator.free(text);
    try std.testing.expect(text.len > 0);

    // Exercise transcribeDetailed with no_timestamps = false and verify leak-free deinit
    var detailed = try model.transcribeDetailed(allocator, &pcm, .{ .lang = "en", .no_timestamps = false });
    defer detailed.deinit(allocator);
}

test "tokensToSegments builds segments and proportional words without leaks" {
    const allocator = std.testing.allocator;
    const sp = SpecialTokens.fromVocabSize(51866);
    const vocab = [_][]const u8{ " Hello", " world", "!", " Second", " line." };

    // Segment 1: [0.00s, 2.00s] -> " Hello world!" (ts 0 = 0.00s, ts 100 = 2.00s)
    // Segment 2: [2.00s, 4.50s] -> " Second line." (ts 100 = 2.00s, ts 225 = 4.50s)
    const tokens = [_]u32{
        sp.beg + 0,
        0,
        1,
        2,
        sp.beg + 100,
        sp.beg + 100,
        3,
        4,
        sp.beg + 225,
    };

    const segs = try tokensToSegments(allocator, &tokens, &vocab, sp, 10.0, 30.0);
    var result = TranscribeDetailedResult{
        .text = try allocator.dupe(u8, " Hello world! Second line."),
        .segments = segs,
    };
    defer result.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), result.segments.len);

    // Segment 0
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), result.segments[0].start_s, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 12.0), result.segments[0].end_s, 1e-6);
    try std.testing.expectEqualStrings(" Hello world!", result.segments[0].text);
    try std.testing.expectEqual(@as(usize, 2), result.segments[0].words.len);
    try std.testing.expectEqualStrings("Hello", result.segments[0].words[0].word);
    try std.testing.expectEqualStrings("world!", result.segments[0].words[1].word);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), result.segments[0].words[0].start_s, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 12.0), result.segments[0].words[1].end_s, 1e-6);
    try std.testing.expect(result.segments[0].words[0].end_s <= result.segments[0].words[1].start_s + 1e-9);

    // Segment 1
    try std.testing.expectApproxEqAbs(@as(f64, 12.0), result.segments[1].start_s, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 14.5), result.segments[1].end_s, 1e-6);
    try std.testing.expectEqualStrings(" Second line.", result.segments[1].text);
    try std.testing.expectEqual(@as(usize, 2), result.segments[1].words.len);
    try std.testing.expectEqualStrings("Second", result.segments[1].words[0].word);
    try std.testing.expectEqualStrings("line.", result.segments[1].words[1].word);
}

test "suppressLogits enforces Whisper timestamp rules when no_timestamps = false" {
    const allocator = std.testing.allocator;
    const sp = SpecialTokens.fromVocabSize(51866);
    var fake_model: WhisperModel = undefined;
    fake_model.special = sp;
    fake_model.space_token_id = 1;

    const logits = try allocator.alloc(f32, 51866);
    defer allocator.free(logits);

    // 1. First step: text tokens suppressed, timestamp tokens allowed
    @memset(logits, 1.0);
    fake_model.suppressLogits(logits, true, false, .{});
    try std.testing.expect(std.math.isNegativeInf(logits[0]));
    try std.testing.expect(std.math.isNegativeInf(logits[sp.eot]));
    try std.testing.expect(!std.math.isNegativeInf(logits[sp.beg]));

    // 2. Monotonicity: timestamps < last_ts_id suppressed, >= last_ts_id allowed
    @memset(logits, 1.0);
    fake_model.suppressLogits(logits, false, false, .{
        .last_was_timestamp = false,
        .penultimate_was_timestamp = false,
        .last_ts_id = sp.beg + 50,
        .has_text_since_ts = true,
    });
    try std.testing.expect(!std.math.isNegativeInf(logits[0]));
    try std.testing.expect(std.math.isNegativeInf(logits[sp.beg + 49]));
    try std.testing.expect(!std.math.isNegativeInf(logits[sp.beg + 50]));

    // 3. No more than two consecutive timestamps
    @memset(logits, 1.0);
    fake_model.suppressLogits(logits, false, false, .{
        .last_was_timestamp = true,
        .penultimate_was_timestamp = true,
        .last_ts_id = sp.beg + 50,
        .has_text_since_ts = false,
    });
    try std.testing.expect(!std.math.isNegativeInf(logits[0]));
    try std.testing.expect(std.math.isNegativeInf(logits[sp.beg + 50]));
    try std.testing.expect(std.math.isNegativeInf(logits[sp.eot]));
}

/// Detect degenerate repetition loops: returns `true` if any suffix of length `1..=8`
/// repeats at least `6` consecutive times at the end of `tokens`.
fn hasRepetitionLoop(tokens: []const u32) bool {
    const min_repeats: usize = 6;
    const max_pat_len: usize = 8;
    const len = tokens.len;
    var pat_len: usize = 1;
    while (pat_len <= max_pat_len) : (pat_len += 1) {
        const needed = pat_len * min_repeats;
        if (len < needed) break;
        const tail = tokens[len - pat_len .. len];
        var matched = true;
        var r: usize = 1;
        while (r < min_repeats) : (r += 1) {
            const start = len - (r + 1) * pat_len;
            if (!std.mem.eql(u32, tokens[start .. start + pat_len], tail)) {
                matched = false;
                break;
            }
        }
        if (matched) return true;
    }
    return false;
}

test "whisper: hasRepetitionLoop detects 1..8 token suffix repeated >= 6 times" {
    try std.testing.expect(!hasRepetitionLoop(&.{ 1, 1, 1, 1, 1 }));
    try std.testing.expect(hasRepetitionLoop(&.{ 1, 1, 1, 1, 1, 1 }));
    try std.testing.expect(hasRepetitionLoop(&.{ 99, 42, 7, 8, 7, 8, 7, 8, 7, 8, 7, 8, 7, 8 }));
    try std.testing.expect(!hasRepetitionLoop(&.{ 7, 8, 7, 8, 7, 8, 7, 8, 7, 8 }));
}
