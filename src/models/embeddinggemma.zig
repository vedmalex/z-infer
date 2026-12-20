const std = @import("std");
const gguf = @import("../core/gguf.zig");
const tokenizer = @import("../core/tokenizer.zig");
const kernels = @import("../core/kernels.zig");

const Allocator = std.mem.Allocator;
const BlockQ8_0 = gguf.BlockQ8_0;
const PackedAct4 = kernels.PackedAct4;

pub const MaxSeqLen = 2048;

pub const EmbedResult = struct {
    vec768: [768]f32,
    vec256: [256]f32,
    n_tokens: usize,
};

pub const ProfileStats = struct {
    norm_quant_ns: i96 = 0,
    qkv_ns: i96 = 0,
    attn_ns: i96 = 0,
    attn_out_ns: i96 = 0,
    ffn_geglu_ns: i96 = 0,
    ffn_down_ns: i96 = 0,
    dense_ns: i96 = 0,
};

pub const GemmaEngine = struct {
    allocator: Allocator,
    io: std.Io,
    file: gguf.GgufFile,
    tok: tokenizer.Tokenizer,
    pool: kernels.ThreadPool,

    // Precomputed RoPE tables [max_seq, head_dim/2]
    max_seq: usize,
    half_dim: usize,
    cos_swa: []f32,
    sin_swa: []f32,
    cos_full: []f32,
    sin_full: []f32,

    // Reusable activation scratchpads (zero allocations per embed() call)
    x: []f32,
    x_norm: []f32,
    tmp: []f32,
    q_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    attn_out: []f32,
    ffn_mid: []f32,
    scores: []f32,
    x_packed: []PackedAct4, // [(max_seq/4 + 1) * max(n_embd, n_ff) / 32]
    x_vec_q8: []BlockQ8_0, // [max(n_embd, dense_2_out) / 32] for T==1 dense projections
    dense2_buf: []f32,
    dense3_buf: []f32,
    tok_buf: []u32,

    pub fn init(allocator: Allocator, io: std.Io, model_path: []const u8, n_threads: usize) !*GemmaEngine {
        const self = try allocator.create(GemmaEngine);
        errdefer allocator.destroy(self);

        self.allocator = allocator;
        self.io = io;
        self.file = try gguf.GgufFile.open(io, model_path);
        errdefer self.file.close();

        const cfg = &self.file.config;
        self.tok = try tokenizer.Tokenizer.init(allocator, cfg);
        errdefer self.tok.deinit();

        try self.pool.init(io, n_threads);
        errdefer self.pool.deinit();

        const max_seq: usize = @min(@as(usize, cfg.context_length), MaxSeqLen);
        const n_embd: usize = cfg.embedding_length;
        const n_ff: usize = cfg.feed_forward_length;
        const n_head: usize = cfg.head_count;
        const n_head_kv: usize = cfg.head_count_kv;
        const head_dim: usize = cfg.key_length;
        const half_dim: usize = head_dim / 2;
        const d2_out: usize = cfg.dense_2_out;
        const d3_out: usize = cfg.dense_3_out;

        self.max_seq = max_seq;
        self.half_dim = half_dim;

        self.cos_swa = try allocator.alloc(f32, max_seq * half_dim);
        errdefer allocator.free(self.cos_swa);
        self.sin_swa = try allocator.alloc(f32, max_seq * half_dim);
        errdefer allocator.free(self.sin_swa);
        self.cos_full = try allocator.alloc(f32, max_seq * half_dim);
        errdefer allocator.free(self.cos_full);
        self.sin_full = try allocator.alloc(f32, max_seq * half_dim);
        errdefer allocator.free(self.sin_full);

        fillRopeTable(self.cos_swa, self.sin_swa, max_seq, head_dim, cfg.rope_freq_base_swa);
        fillRopeTable(self.cos_full, self.sin_full, max_seq, head_dim, cfg.rope_freq_base);

        self.x = try allocator.alloc(f32, max_seq * n_embd);
        errdefer allocator.free(self.x);
        self.x_norm = try allocator.alloc(f32, max_seq * n_embd);
        errdefer allocator.free(self.x_norm);
        self.tmp = try allocator.alloc(f32, max_seq * n_embd);
        errdefer allocator.free(self.tmp);
        self.q_buf = try allocator.alloc(f32, max_seq * n_head * head_dim);
        errdefer allocator.free(self.q_buf);
        self.k_buf = try allocator.alloc(f32, max_seq * n_head_kv * head_dim);
        errdefer allocator.free(self.k_buf);
        self.v_buf = try allocator.alloc(f32, max_seq * n_head_kv * head_dim);
        errdefer allocator.free(self.v_buf);
        self.attn_out = try allocator.alloc(f32, max_seq * n_head * head_dim);
        errdefer allocator.free(self.attn_out);
        self.ffn_mid = try allocator.alloc(f32, max_seq * n_ff);
        errdefer allocator.free(self.ffn_mid);
        self.scores = try allocator.alloc(f32, max_seq);
        errdefer allocator.free(self.scores);

        const max_chunks = (max_seq + 3) / 4;
        const max_blocks_per_row = @max(n_embd, n_ff) / 32;
        self.x_packed = try allocator.alloc(PackedAct4, max_chunks * max_blocks_per_row);
        errdefer allocator.free(self.x_packed);

        self.x_vec_q8 = try allocator.alloc(BlockQ8_0, @max(n_embd, d2_out) / 32);
        errdefer allocator.free(self.x_vec_q8);

        self.dense2_buf = try allocator.alloc(f32, d2_out);
        errdefer allocator.free(self.dense2_buf);
        self.dense3_buf = try allocator.alloc(f32, d3_out);
        errdefer allocator.free(self.dense3_buf);
        self.tok_buf = try allocator.alloc(u32, max_seq);
        errdefer allocator.free(self.tok_buf);

        return self;
    }

    pub fn deinit(self: *GemmaEngine) void {
        const a = self.allocator;
        self.pool.deinit();
        a.free(self.tok_buf);
        a.free(self.dense3_buf);
        a.free(self.dense2_buf);
        a.free(self.x_vec_q8);
        a.free(self.x_packed);
        a.free(self.scores);
        a.free(self.ffn_mid);
        a.free(self.attn_out);
        a.free(self.v_buf);
        a.free(self.k_buf);
        a.free(self.q_buf);
        a.free(self.tmp);
        a.free(self.x_norm);
        a.free(self.x);
        a.free(self.sin_full);
        a.free(self.cos_full);
        a.free(self.sin_swa);
        a.free(self.cos_swa);
        self.tok.deinit();
        self.file.close();
        a.destroy(self);
    }

    fn fillRopeTable(cos_tbl: []f32, sin_tbl: []f32, max_seq: usize, head_dim: usize, freq_base: f32) void {
        const half = head_dim / 2;
        const base64: f64 = @floatCast(freq_base);
        const dim64: f64 = @floatFromInt(head_dim);
        var inv_freq: [256]f64 = undefined;
        var i: usize = 0;
        while (i < half) : (i += 1) {
            const exp_val: f64 = @as(f64, @floatFromInt(2 * i)) / dim64;
            inv_freq[i] = 1.0 / std.math.pow(f64, base64, exp_val);
        }
        var pos: usize = 0;
        while (pos < max_seq) : (pos += 1) {
            const p64: f64 = @floatFromInt(pos);
            const row = pos * half;
            i = 0;
            while (i < half) : (i += 1) {
                const theta = p64 * inv_freq[i];
                cos_tbl[row + i] = @floatCast(@cos(theta));
                sin_tbl[row + i] = @floatCast(@sin(theta));
            }
        }
    }

    pub fn embedText(self: *GemmaEngine, text: []const u8, prof: ?*ProfileStats) !EmbedResult {
        const ids = try self.tok.encode(self.allocator, text, self.tok_buf);
        return self.embedTokens(ids, prof);
    }

    pub fn embedTextF32Act(self: *GemmaEngine, text: []const u8) !EmbedResult {
        const ids = try self.tok.encode(self.allocator, text, self.tok_buf);
        return self.embedTokensF32Act(ids);
    }

    pub fn embedTokens(self: *GemmaEngine, tokens: []const u32, prof: ?*ProfileStats) EmbedResult {
        const cfg = &self.file.config;
        const n_tokens = @min(tokens.len, self.max_seq);
        const n_embd: usize = cfg.embedding_length;
        const n_ff: usize = cfg.feed_forward_length;
        const n_head: usize = cfg.head_count;
        const n_head_kv: usize = cfg.head_count_kv;
        const head_dim: usize = cfg.key_length;
        const q_dim: usize = n_head * head_dim;
        const kv_dim: usize = n_head_kv * head_dim;
        const n_embd_blocks: usize = n_embd / 32;
        const n_ff_blocks: usize = n_ff / 32;
        const eps: f32 = cfg.rms_eps;
        const embd_scale: f32 = @sqrt(@as(f32, @floatFromInt(n_embd)));
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const swa_window: usize = cfg.sliding_window;

        // 1. Token embeddings lookup + sqrt(n_embd) scaling
        const embd_ptr = self.file.token_embd.asQ8_0Ptr();
        for (tokens[0..n_tokens], 0..) |tid, t| {
            const row_ptr = embd_ptr + @as(usize, tid) * n_embd_blocks;
            kernels.dequantizeRowQ8_0(row_ptr, self.x[t * n_embd .. (t + 1) * n_embd], embd_scale);
        }

        self.pool.beginBurst();
        defer self.pool.endBurst();

        var layer_idx: usize = 0;
        while (layer_idx < cfg.block_count) : (layer_idx += 1) {
            const layer = &self.file.layers[layer_idx];
            const is_swa = ((layer_idx + 1) % 6 != 0);

            // 2a. Pre-attention RMSNorm + packed SoA quantization
            const t0 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
            const attn_norm_w = layer.attn_norm.asF32Ptr();
            for (0..n_tokens) |t| {
                kernels.rmsNorm(
                    self.x[t * n_embd .. (t + 1) * n_embd],
                    self.x_norm[t * n_embd .. (t + 1) * n_embd],
                    attn_norm_w,
                    eps,
                );
            }
            kernels.quantizeMatrixPacked4(self.x_norm.ptr, self.x_packed.ptr, n_tokens, n_embd);
            const t1 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
            if (prof) |p| p.norm_quant_ns += t0.durationTo(t1).toNanoseconds();

            // 2b. Fused dynamic-stealing parallel Q, K, V projection
            var qkv_next = std.atomic.Value(usize).init(0);
            const QkvCtx = struct {
                wq: [*]align(1) const BlockQ8_0,
                wk: [*]align(1) const BlockQ8_0,
                wv: [*]align(1) const BlockQ8_0,
                xp: [*]const PackedAct4,
                q_out: [*]f32,
                k_out: [*]f32,
                v_out: [*]f32,
                next_row: *std.atomic.Value(usize),
                n_tokens: usize,
                n_blocks: usize,
                q_dim: usize,
                kv_dim: usize,

                fn run(raw: *const anyopaque, _: usize, _: usize) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const total_rows = c.q_dim + c.kv_dim + c.kv_dim;
                    const kTile: usize = 32;
                    while (true) {
                        const r0 = c.next_row.fetchAdd(kTile, .monotonic);
                        if (r0 >= total_rows) break;
                        const r1 = @min(r0 + kTile, total_rows);

                        const qs = @min(r0, c.q_dim);
                        const qe = @min(r1, c.q_dim);
                        if (qs < qe) {
                            kernels.matMulPacked4Range(c.wq, c.xp, c.q_out, c.n_tokens, c.n_blocks, c.q_dim, qs, qe);
                        }
                        const k_off = c.q_dim;
                        const ks = @max(r0, k_off);
                        const ke = @min(r1, k_off + c.kv_dim);
                        if (ks < ke) {
                            kernels.matMulPacked4Range(c.wk, c.xp, c.k_out, c.n_tokens, c.n_blocks, c.kv_dim, ks - k_off, ke - k_off);
                        }
                        const v_off = c.q_dim + c.kv_dim;
                        const vs = @max(r0, v_off);
                        const ve = @min(r1, v_off + c.kv_dim);
                        if (vs < ve) {
                            kernels.matMulPacked4Range(c.wv, c.xp, c.v_out, c.n_tokens, c.n_blocks, c.kv_dim, vs - v_off, ve - v_off);
                        }
                    }
                }
            };
            const qkv_ctx = QkvCtx{
                .wq = layer.attn_q.asQ8_0Ptr(),
                .wk = layer.attn_k.asQ8_0Ptr(),
                .wv = layer.attn_v.asQ8_0Ptr(),
                .xp = self.x_packed.ptr,
                .q_out = self.q_buf.ptr,
                .k_out = self.k_buf.ptr,
                .v_out = self.v_buf.ptr,
                .next_row = &qkv_next,
                .n_tokens = n_tokens,
                .n_blocks = n_embd_blocks,
                .q_dim = q_dim,
                .kv_dim = kv_dim,
            };
            self.pool.dispatch(QkvCtx.run, &qkv_ctx);
            const t2 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
            if (prof) |p| p.qkv_ns += t1.durationTo(t2).toNanoseconds();

            // 2c. Per-head Q/K RMSNorm + NEOX RoPE (single-threaded: ~0.04ms/layer, avoids barrier overhead)
            const q_norm_w = layer.attn_q_norm.asF32Ptr();
            const k_norm_w = layer.attn_k_norm.asF32Ptr();
            const cos_tbl = if (is_swa) self.cos_swa else self.cos_full;
            const sin_tbl = if (is_swa) self.sin_swa else self.sin_full;
            for (0..n_tokens) |t| {
                const cos_row = cos_tbl[t * self.half_dim .. (t + 1) * self.half_dim];
                const sin_row = sin_tbl[t * self.half_dim .. (t + 1) * self.half_dim];
                for (0..n_head) |h| {
                    const qh = self.q_buf[t * q_dim + h * head_dim ..][0..head_dim];
                    kernels.rmsNorm(qh, qh, q_norm_w, eps);
                    kernels.ropeNeoxInPlace(qh, cos_row, sin_row);
                }
                for (0..n_head_kv) |hk| {
                    const kh = self.k_buf[t * kv_dim + hk * head_dim ..][0..head_dim];
                    kernels.rmsNorm(kh, kh, k_norm_w, eps);
                    kernels.ropeNeoxInPlace(kh, cos_row, sin_row);
                }
            }

            // 2d. Bidirectional GQA Attention
            const kv_group = n_head / n_head_kv;
            for (0..n_head) |h| {
                const hk = h / kv_group;
                for (0..n_tokens) |i| {
                    const qi = self.q_buf[i * q_dim + h * head_dim ..][0..head_dim];
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..n_tokens) |j| {
                        const dist = if (i >= j) i - j else j - i;
                        if (is_swa and dist >= swa_window) {
                            self.scores[j] = -std.math.inf(f32);
                        } else {
                            const kj = self.k_buf[j * kv_dim + hk * head_dim ..][0..head_dim];
                            const s = kernels.dotF32(qi, kj) * attn_scale;
                            self.scores[j] = s;
                            if (s > max_s) max_s = s;
                        }
                    }
                    var sum_e: f32 = 0.0;
                    for (0..n_tokens) |j| {
                        const e = @exp(self.scores[j] - max_s);
                        self.scores[j] = e;
                        sum_e += e;
                    }
                    const inv_sum = 1.0 / sum_e;
                    const out_ih = self.attn_out[i * q_dim + h * head_dim ..][0..head_dim];
                    @memset(out_ih, 0.0);
                    for (0..n_tokens) |j| {
                        const p = self.scores[j] * inv_sum;
                        if (p == 0.0) continue;
                        kernels.axpyF32(out_ih, self.v_buf[j * kv_dim + hk * head_dim ..][0..head_dim], p);
                    }
                }
            }
            const t3 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
            if (prof) |p| p.attn_ns += t2.durationTo(t3).toNanoseconds();

            // 2e. Attention output projection
            kernels.quantizeMatrixPacked4(self.attn_out.ptr, self.x_packed.ptr, n_tokens, q_dim);
            self.parallelMatMulPacked(layer.attn_output.asQ8_0Ptr(), self.x_packed.ptr, self.tmp.ptr, n_tokens, q_dim / 32, n_embd);
            const t4 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
            if (prof) |p| p.attn_out_ns += t3.durationTo(t4).toNanoseconds();

            // 2f. Post-attention RMSNorm + Residual Add + Pre-FFN RMSNorm + Quantize
            const post_attn_w = layer.post_attention_norm.asF32Ptr();
            const ffn_norm_w = layer.ffn_norm.asF32Ptr();
            for (0..n_tokens) |t| {
                const xr = self.x[t * n_embd .. (t + 1) * n_embd];
                const tr = self.tmp[t * n_embd .. (t + 1) * n_embd];
                const nr = self.x_norm[t * n_embd .. (t + 1) * n_embd];
                kernels.rmsNormAddResidual(xr, tr, post_attn_w, eps);
                kernels.rmsNorm(xr, nr, ffn_norm_w, eps);
            }
            kernels.quantizeMatrixPacked4(self.x_norm.ptr, self.x_packed.ptr, n_tokens, n_embd);
            const t5 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
            if (prof) |p| p.norm_quant_ns += t4.durationTo(t5).toNanoseconds();

            // 2g. Fused dynamic-stealing parallel GeGLU (ffn_gate + ffn_up + geluTanh * up)
            var ffn_next = std.atomic.Value(usize).init(0);
            const FfnCtx = struct {
                wg: [*]align(1) const BlockQ8_0,
                wu: [*]align(1) const BlockQ8_0,
                xp: [*]const PackedAct4,
                out: [*]f32,
                next_row: *std.atomic.Value(usize),
                n_tokens: usize,
                n_blocks: usize,
                n_ff: usize,

                fn run(raw: *const anyopaque, _: usize, _: usize) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const kTile: usize = 32;
                    while (true) {
                        const r0 = c.next_row.fetchAdd(kTile, .monotonic);
                        if (r0 >= c.n_ff) break;
                        const r1 = @min(r0 + kTile, c.n_ff);
                        kernels.fusedGegluPacked4Range(c.wg, c.wu, c.xp, c.out, c.n_tokens, c.n_blocks, c.n_ff, r0, r1);
                    }
                }
            };
            const ffn_ctx = FfnCtx{
                .wg = layer.ffn_gate.asQ8_0Ptr(),
                .wu = layer.ffn_up.asQ8_0Ptr(),
                .xp = self.x_packed.ptr,
                .out = self.ffn_mid.ptr,
                .next_row = &ffn_next,
                .n_tokens = n_tokens,
                .n_blocks = n_embd_blocks,
                .n_ff = n_ff,
            };
            self.pool.dispatch(FfnCtx.run, &ffn_ctx);
            const t6 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
            if (prof) |p| p.ffn_geglu_ns += t5.durationTo(t6).toNanoseconds();

            // 2h. FFN Down projection
            kernels.quantizeMatrixPacked4(self.ffn_mid.ptr, self.x_packed.ptr, n_tokens, n_ff);
            self.parallelMatMulPacked(layer.ffn_down.asQ8_0Ptr(), self.x_packed.ptr, self.tmp.ptr, n_tokens, n_ff_blocks, n_embd);
            const t7 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
            if (prof) |p| p.ffn_down_ns += t6.durationTo(t7).toNanoseconds();

            // 2i. Post-FFN RMSNorm + Residual Add
            const post_ffw_w = layer.post_ffw_norm.asF32Ptr();
            for (0..n_tokens) |t| {
                kernels.rmsNormAddResidual(
                    self.x[t * n_embd .. (t + 1) * n_embd],
                    self.tmp[t * n_embd .. (t + 1) * n_embd],
                    post_ffw_w,
                    eps,
                );
            }
            const t8 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
            if (prof) |p| p.norm_quant_ns += t7.durationTo(t8).toNanoseconds();
        }

        // 3. Final Output RMSNorm + Mean Pooling across tokens
        const td0 = if (prof != null) std.Io.Timestamp.now(self.io, .awake) else undefined;
        const out_norm_w = self.file.output_norm.asF32Ptr();
        var pooled: [768]f32 = @splat(0.0);
        const inv_t: f32 = 1.0 / @as(f32, @floatFromInt(n_tokens));
        for (0..n_tokens) |t| {
            const xr = self.x[t * n_embd .. (t + 1) * n_embd];
            kernels.rmsNorm(xr, xr, out_norm_w, eps);
            kernels.axpyF32(pooled[0..n_embd], xr, inv_t);
        }

        // 4. Dense_2 (768 -> 3072) and Dense_3 (3072 -> 768)
        const d2_out: usize = cfg.dense_2_out;
        const d3_out: usize = cfg.dense_3_out;
        kernels.quantizeRowQ8_0(pooled[0..n_embd], self.x_vec_q8.ptr);
        self.parallelMatVec(self.file.dense_2.asQ8_0Ptr(), self.x_vec_q8.ptr, self.dense2_buf.ptr, n_embd_blocks, d2_out);

        kernels.quantizeRowQ8_0(self.dense2_buf[0..d2_out], self.x_vec_q8.ptr);
        self.parallelMatVec(self.file.dense_3.asQ8_0Ptr(), self.x_vec_q8.ptr, self.dense3_buf.ptr, d2_out / 32, d3_out);

        // 5. L2 Normalize (full 768d + Matryoshka 256d)
        var res: EmbedResult = .{
            .vec768 = undefined,
            .vec256 = undefined,
            .n_tokens = n_tokens,
        };
        kernels.l2Normalize(self.dense3_buf[0..768], &res.vec768);
        kernels.l2Normalize(self.dense3_buf[0..256], &res.vec256);
        if (prof) |p| p.dense_ns += td0.durationTo(std.Io.Timestamp.now(self.io, .awake)).toNanoseconds();
        return res;
    }

    pub fn embedTokensF32Act(self: *GemmaEngine, tokens: []const u32) EmbedResult {
        const cfg = &self.file.config;
        const n_tokens = @min(tokens.len, self.max_seq);
        const n_embd: usize = cfg.embedding_length;
        const n_ff: usize = cfg.feed_forward_length;
        const n_head: usize = cfg.head_count;
        const n_head_kv: usize = cfg.head_count_kv;
        const head_dim: usize = cfg.key_length;
        const q_dim: usize = n_head * head_dim;
        const kv_dim: usize = n_head_kv * head_dim;
        const n_embd_blocks: usize = n_embd / 32;
        const n_ff_blocks: usize = n_ff / 32;
        const eps: f32 = cfg.rms_eps;
        const embd_scale: f32 = @sqrt(@as(f32, @floatFromInt(n_embd)));
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const swa_window: usize = cfg.sliding_window;

        const embd_ptr = self.file.token_embd.asQ8_0Ptr();
        for (tokens[0..n_tokens], 0..) |tid, t| {
            const row_ptr = embd_ptr + @as(usize, tid) * n_embd_blocks;
            kernels.dequantizeRowQ8_0(row_ptr, self.x[t * n_embd .. (t + 1) * n_embd], embd_scale);
        }

        var layer_idx: usize = 0;
        while (layer_idx < cfg.block_count) : (layer_idx += 1) {
            const layer = &self.file.layers[layer_idx];
            const is_swa = ((layer_idx + 1) % 6 != 0);

            const attn_norm_w = layer.attn_norm.asF32Ptr();
            for (0..n_tokens) |t| {
                kernels.rmsNorm(self.x[t * n_embd .. (t + 1) * n_embd], self.x_norm[t * n_embd .. (t + 1) * n_embd], attn_norm_w, eps);
            }
            kernels.matMulQ8_0F32Range(layer.attn_q.asQ8_0Ptr(), self.x_norm.ptr, self.q_buf.ptr, n_tokens, n_embd_blocks, q_dim, 0, q_dim);
            kernels.matMulQ8_0F32Range(layer.attn_k.asQ8_0Ptr(), self.x_norm.ptr, self.k_buf.ptr, n_tokens, n_embd_blocks, kv_dim, 0, kv_dim);
            kernels.matMulQ8_0F32Range(layer.attn_v.asQ8_0Ptr(), self.x_norm.ptr, self.v_buf.ptr, n_tokens, n_embd_blocks, kv_dim, 0, kv_dim);

            const q_norm_w = layer.attn_q_norm.asF32Ptr();
            const k_norm_w = layer.attn_k_norm.asF32Ptr();
            const cos_tbl = if (is_swa) self.cos_swa else self.cos_full;
            const sin_tbl = if (is_swa) self.sin_swa else self.sin_full;
            for (0..n_tokens) |t| {
                const cos_row = cos_tbl[t * self.half_dim .. (t + 1) * self.half_dim];
                const sin_row = sin_tbl[t * self.half_dim .. (t + 1) * self.half_dim];
                for (0..n_head) |h| {
                    const qh = self.q_buf[t * q_dim + h * head_dim ..][0..head_dim];
                    kernels.rmsNorm(qh, qh, q_norm_w, eps);
                    kernels.ropeNeoxInPlace(qh, cos_row, sin_row);
                }
                for (0..n_head_kv) |hk| {
                    const kh = self.k_buf[t * kv_dim + hk * head_dim ..][0..head_dim];
                    kernels.rmsNorm(kh, kh, k_norm_w, eps);
                    kernels.ropeNeoxInPlace(kh, cos_row, sin_row);
                }
            }

            const kv_group = n_head / n_head_kv;
            for (0..n_head) |h| {
                const hk = h / kv_group;
                for (0..n_tokens) |i| {
                    const qi = self.q_buf[i * q_dim + h * head_dim ..][0..head_dim];
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..n_tokens) |j| {
                        const dist = if (i >= j) i - j else j - i;
                        if (is_swa and dist >= swa_window) {
                            self.scores[j] = -std.math.inf(f32);
                        } else {
                            const kj = self.k_buf[j * kv_dim + hk * head_dim ..][0..head_dim];
                            const s = kernels.dotF32(qi, kj) * attn_scale;
                            self.scores[j] = s;
                            if (s > max_s) max_s = s;
                        }
                    }
                    var sum_e: f32 = 0.0;
                    for (0..n_tokens) |j| {
                        const e = @exp(self.scores[j] - max_s);
                        self.scores[j] = e;
                        sum_e += e;
                    }
                    const inv_sum = 1.0 / sum_e;
                    const out_ih = self.attn_out[i * q_dim + h * head_dim ..][0..head_dim];
                    @memset(out_ih, 0.0);
                    for (0..n_tokens) |j| {
                        const p = self.scores[j] * inv_sum;
                        if (p == 0.0) continue;
                        kernels.axpyF32(out_ih, self.v_buf[j * kv_dim + hk * head_dim ..][0..head_dim], p);
                    }
                }
            }

            kernels.matMulQ8_0F32Range(layer.attn_output.asQ8_0Ptr(), self.attn_out.ptr, self.tmp.ptr, n_tokens, q_dim / 32, n_embd, 0, n_embd);
            const post_attn_w = layer.post_attention_norm.asF32Ptr();
            const ffn_norm_w = layer.ffn_norm.asF32Ptr();
            for (0..n_tokens) |t| {
                const xr = self.x[t * n_embd .. (t + 1) * n_embd];
                kernels.rmsNormAddResidual(xr, self.tmp[t * n_embd .. (t + 1) * n_embd], post_attn_w, eps);
                kernels.rmsNorm(xr, self.x_norm[t * n_embd .. (t + 1) * n_embd], ffn_norm_w, eps);
            }
            kernels.fusedGegluF32Range(layer.ffn_gate.asQ8_0Ptr(), layer.ffn_up.asQ8_0Ptr(), self.x_norm.ptr, self.ffn_mid.ptr, n_tokens, n_embd_blocks, n_ff, 0, n_ff);
            kernels.matMulQ8_0F32Range(layer.ffn_down.asQ8_0Ptr(), self.ffn_mid.ptr, self.tmp.ptr, n_tokens, n_ff_blocks, n_embd, 0, n_embd);
            const post_ffw_w = layer.post_ffw_norm.asF32Ptr();
            for (0..n_tokens) |t| {
                kernels.rmsNormAddResidual(self.x[t * n_embd .. (t + 1) * n_embd], self.tmp[t * n_embd .. (t + 1) * n_embd], post_ffw_w, eps);
            }
        }

        const out_norm_w = self.file.output_norm.asF32Ptr();
        var pooled: [768]f32 = @splat(0.0);
        const inv_t: f32 = 1.0 / @as(f32, @floatFromInt(n_tokens));
        for (0..n_tokens) |t| {
            const xr = self.x[t * n_embd .. (t + 1) * n_embd];
            kernels.rmsNorm(xr, xr, out_norm_w, eps);
            kernels.axpyF32(pooled[0..n_embd], xr, inv_t);
        }

        const d2_out: usize = cfg.dense_2_out;
        const d3_out: usize = cfg.dense_3_out;
        kernels.matMulQ8_0F32Range(self.file.dense_2.asQ8_0Ptr(), &pooled, self.dense2_buf.ptr, 1, n_embd_blocks, d2_out, 0, d2_out);
        kernels.matMulQ8_0F32Range(self.file.dense_3.asQ8_0Ptr(), self.dense2_buf.ptr, self.dense3_buf.ptr, 1, d2_out / 32, d3_out, 0, d3_out);

        var res: EmbedResult = .{ .vec768 = undefined, .vec256 = undefined, .n_tokens = n_tokens };
        kernels.l2Normalize(self.dense3_buf[0..768], &res.vec768);
        kernels.l2Normalize(self.dense3_buf[0..256], &res.vec256);
        return res;
    }

    fn parallelMatMulPacked(
        self: *GemmaEngine,
        w_base: [*]align(1) const BlockQ8_0,
        x_packed: [*]const PackedAct4,
        y_out: [*]f32,
        n_tokens: usize,
        n_blocks: usize,
        n_rows: usize,
    ) void {
        var next_row = std.atomic.Value(usize).init(0);
        const MatCtx = struct {
            w: [*]align(1) const BlockQ8_0,
            xp: [*]const PackedAct4,
            y: [*]f32,
            next_row: *std.atomic.Value(usize),
            n_tokens: usize,
            n_blocks: usize,
            n_rows: usize,

            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const kTile: usize = 32;
                while (true) {
                    const r0 = c.next_row.fetchAdd(kTile, .monotonic);
                    if (r0 >= c.n_rows) break;
                    const r1 = @min(r0 + kTile, c.n_rows);
                    kernels.matMulPacked4Range(c.w, c.xp, c.y, c.n_tokens, c.n_blocks, c.n_rows, r0, r1);
                }
            }
        };
        const ctx = MatCtx{
            .w = w_base,
            .xp = x_packed,
            .y = y_out,
            .next_row = &next_row,
            .n_tokens = n_tokens,
            .n_blocks = n_blocks,
            .n_rows = n_rows,
        };
        self.pool.dispatch(MatCtx.run, &ctx);
    }

    fn parallelMatVec(
        self: *GemmaEngine,
        w_base: [*]align(1) const BlockQ8_0,
        x_q8: [*]const BlockQ8_0,
        y_out: [*]f32,
        n_blocks: usize,
        n_rows: usize,
    ) void {
        var next_row = std.atomic.Value(usize).init(0);
        const VecCtx = struct {
            w: [*]align(1) const BlockQ8_0,
            x: [*]const BlockQ8_0,
            y: [*]f32,
            next_row: *std.atomic.Value(usize),
            n_blocks: usize,
            n_rows: usize,

            fn run(raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const kTile: usize = 32;
                while (true) {
                    const r0 = c.next_row.fetchAdd(kTile, .monotonic);
                    if (r0 >= c.n_rows) break;
                    const r1 = @min(r0 + kTile, c.n_rows);
                    kernels.matVecQ8_0Range(c.w, c.x, c.y, c.n_blocks, r0, r1);
                }
            }
        };
        const ctx = VecCtx{
            .w = w_base,
            .x = x_q8,
            .y = y_out,
            .next_row = &next_row,
            .n_blocks = n_blocks,
            .n_rows = n_rows,
        };
        self.pool.dispatch(VecCtx.run, &ctx);
    }
};
