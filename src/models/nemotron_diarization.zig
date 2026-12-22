const std = @import("std");
const gguf = @import("../core/gguf.zig");
const kernels = @import("../core/kernels.zig");
const audio = @import("../core/audio.zig");
const metal_gguf = @import("../core/metal_gguf.zig");

const GenericGguf = gguf.GenericGguf;
const TensorView = gguf.TensorView;
const BlockQ8_0 = gguf.BlockQ8_0;
const BlockQ5_0 = gguf.BlockQ5_0;

pub const Config = struct {
    d_model: usize = 512,
    n_layers: usize = 31,
    n_heads: usize = 8,
    d_ff: usize = 2048,
    subsampling_factor: usize = 8,
    upsample_factor: usize = 8,
    rope_base: f32 = 10000.0,
    num_speakers: usize = 8,
    chunk_len: usize = 264,
    spkcache_len: usize = 264,
    pred_score_threshold: f32 = 0.25,
    /// Documented no-op matching reference `diarize_max_engine.py`.
    sil_threshold: f32 = 0.20,
    scores_boost_latest: f32 = 0.05,
    sil_frames_per_spk: usize = 1,
    head_hidden: usize = 192,
    n_mels: usize = 128,
    sample_rate: u32 = 16000,
    n_fft: usize = 512,
    window_size: f32 = 0.025,
    window_stride: f32 = 0.01,
    preemph: f32 = 0.97,
    log_zero_guard: f32 = 5.960464477539063e-8,

    pub fn headDim(self: Config) usize {
        std.debug.assert(self.n_heads > 0 and self.d_model % self.n_heads == 0);
        return self.d_model / self.n_heads;
    }

    pub fn validate(self: Config) !void {
        if (self.d_model == 0 or self.n_heads == 0 or self.d_model % self.n_heads != 0) {
            return error.InvalidConfig;
        }
        const hd = self.headDim();
        if (hd == 0 or hd % 2 != 0) return error.InvalidConfig;
        if (self.n_layers == 0 or self.d_ff == 0 or self.head_hidden == 0) return error.InvalidConfig;
        if (self.subsampling_factor == 0 or self.upsample_factor == 0) return error.InvalidConfig;
        if (self.num_speakers == 0 or self.num_speakers > 255) return error.InvalidConfig;
        if (self.chunk_len == 0 or self.spkcache_len == 0) return error.InvalidConfig;
    }

    fn getU32Any(g: *const GenericGguf, keys: []const []const u8, default: u32) u32 {
        for (keys) |k| {
            if (g.metadata.contains(k)) return g.getU32(k, default);
        }
        return default;
    }

    fn getF32Any(g: *const GenericGguf, keys: []const []const u8, default: f32) f32 {
        for (keys) |k| {
            if (g.metadata.contains(k)) return g.getF32(k, default);
        }
        return default;
    }

    pub fn fromGguf(g: *const GenericGguf) Config {
        const sample_rate = getU32Any(g, &.{ "stt.frontend.sample_rate", "sortformer.preprocessor.sample_rate" }, 16000);
        const sr_f: f32 = @floatFromInt(sample_rate);
        const window_size: f32 = if (g.metadata.contains("stt.frontend.win_length"))
            @as(f32, @floatFromInt(g.getU32("stt.frontend.win_length", 400))) / sr_f
        else
            g.getF32("sortformer.preprocessor.window_size", 0.025);
        const window_stride: f32 = if (g.metadata.contains("stt.frontend.hop_length"))
            @as(f32, @floatFromInt(g.getU32("stt.frontend.hop_length", 160))) / sr_f
        else
            g.getF32("sortformer.preprocessor.window_stride", 0.01);

        return .{
            .d_model = getU32Any(g, &.{ "stt.nemotron3_diar.encoder.d_model", "sortformer.encoder.d_model" }, 512),
            .n_layers = getU32Any(g, &.{ "stt.nemotron3_diar.encoder.n_layers", "sortformer.encoder.n_layers" }, 31),
            .n_heads = getU32Any(g, &.{ "stt.nemotron3_diar.encoder.n_heads", "sortformer.encoder.n_heads" }, 8),
            .d_ff = getU32Any(g, &.{ "stt.nemotron3_diar.encoder.d_ff", "sortformer.encoder.d_ff" }, 2048),
            .subsampling_factor = getU32Any(g, &.{ "stt.nemotron3_diar.encoder.subsampling_factor", "sortformer.encoder.subsampling_factor" }, 8),
            .upsample_factor = getU32Any(g, &.{ "stt.nemotron3_diar.upsample_factor", "sortformer.upsample_factor" }, 8),
            .rope_base = getF32Any(g, &.{ "stt.nemotron3_diar.encoder.rope_base", "sortformer.encoder.rope_base" }, 10000.0),
            .num_speakers = getU32Any(g, &.{ "stt.nemotron3_diar.max_speakers", "sortformer.num_speakers" }, 8),
            .chunk_len = getU32Any(g, &.{ "stt.nemotron3_diar.stream.chunk_len", "sortformer.streaming.chunk_len" }, 264),
            .spkcache_len = getU32Any(g, &.{ "stt.nemotron3_diar.stream.spkcache_len", "sortformer.streaming.spkcache_len" }, 264),
            .pred_score_threshold = getF32Any(g, &.{ "stt.nemotron3_diar.aosc.pred_score_threshold", "sortformer.scoring.pred_score_threshold" }, 0.25),
            .sil_threshold = getF32Any(g, &.{ "stt.nemotron3_diar.aosc.sil_threshold", "sortformer.scoring.sil_threshold" }, 0.20),
            .scores_boost_latest = getF32Any(g, &.{ "stt.nemotron3_diar.aosc.scores_boost_latest", "sortformer.scoring.scores_boost_latest" }, 0.05),
            .sil_frames_per_spk = getU32Any(g, &.{ "stt.nemotron3_diar.aosc.spkcache_sil_frames_per_spk", "sortformer.scoring.spkcache_sil_frames_per_spk" }, 1),
            .head_hidden = getU32Any(g, &.{ "stt.nemotron3_diar.head.d_model", "sortformer.head_hidden" }, 192),
            .n_mels = getU32Any(g, &.{ "stt.frontend.num_mels", "stt.nemotron3_diar.encoder.feat_in", "sortformer.preprocessor.n_mels" }, 128),
            .sample_rate = sample_rate,
            .n_fft = getU32Any(g, &.{ "stt.frontend.n_fft", "sortformer.preprocessor.n_fft" }, 512),
            .window_size = window_size,
            .window_stride = window_stride,
            .preemph = getF32Any(g, &.{ "stt.frontend.pre_emphasis", "sortformer.preprocessor.preemph" }, 0.97),
            .log_zero_guard = g.getF32("sortformer.preprocessor.log_zero_guard", 5.960464477539063e-8),
        };
    }
};

/// Stack consecutive mel frames: `(T, n_mels)` -> `(ceil(T / factor), factor * n_mels)`.
/// Tail-pads with zeros in log-space matching `diarize_max_engine.py:197-211`.
pub fn stackMelFrames(
    allocator: std.mem.Allocator,
    log_mel: []const f32,
    n_frames: usize,
    n_mels: usize,
    subsampling_factor: usize,
) ![]f32 {
    if (subsampling_factor == 0 or n_mels == 0) return error.InvalidConfig;
    if (n_frames == 0) return try allocator.alloc(f32, 0);
    std.debug.assert(log_mel.len >= n_frames * n_mels);

    const n_sub = (n_frames + subsampling_factor - 1) / subsampling_factor;
    const out_len = n_sub * subsampling_factor * n_mels;
    const out = try allocator.alloc(f32, out_len);
    const src_len = n_frames * n_mels;
    @memcpy(out[0..src_len], log_mel[0..src_len]);
    if (out_len > src_len) {
        @memset(out[src_len..out_len], 0.0);
    }
    return out;
}

pub const AoscResult = struct {
    embs: []f32,
    preds: []f32,
    n_frames: usize,

    pub fn deinit(self: *AoscResult, allocator: std.mem.Allocator) void {
        allocator.free(self.embs);
        allocator.free(self.preds);
        self.embs = &.{};
        self.preds = &.{};
        self.n_frames = 0;
    }
};

/// Compress speaker cache `(n_frames, d_model)` & `(n_frames, num_speakers)` down to
/// `<= spkcache_len` frames using Sortformer Arrival-Order Speaker Cache (AOSC) scoring.
/// Exact match to `_compress_spkcache_aosc` in `diarize_max_engine.py:893-962`.
pub fn compressSpkcacheAosc(
    allocator: std.mem.Allocator,
    spkcache_embs: []const f32,
    spkcache_preds: []const f32,
    n_frames: usize,
    d_model: usize,
    num_speakers: usize,
    spkcache_len: usize,
    sil_emb: []const f32,
    pred_score_threshold: f32,
    scores_boost_latest: f32,
    sil_frames_per_spk: usize,
) !AoscResult {
    std.debug.assert(spkcache_embs.len >= n_frames * d_model);
    std.debug.assert(spkcache_preds.len >= n_frames * num_speakers);
    std.debug.assert(sil_emb.len >= d_model);

    if (n_frames <= spkcache_len) {
        const embs = try allocator.alloc(f32, n_frames * d_model);
        errdefer allocator.free(embs);
        const preds = try allocator.alloc(f32, n_frames * num_speakers);
        @memcpy(embs, spkcache_embs[0 .. n_frames * d_model]);
        @memcpy(preds, spkcache_preds[0 .. n_frames * num_speakers]);
        return .{ .embs = embs, .preds = preds, .n_frames = n_frames };
    }

    const eps: f32 = 1e-6;
    const scores = try allocator.alloc(f32, n_frames * num_speakers);
    defer allocator.free(scores);

    const inv_denom: f32 = if (n_frames > 1) 1.0 / @as(f32, @floatFromInt(n_frames - 1)) else 0.0;

    for (0..n_frames) |t| {
        const p_row = spkcache_preds[t * num_speakers ..][0..num_speakers];
        const s_row = scores[t * num_speakers ..][0..num_speakers];

        var sum_log_1mp: f32 = 0.0;
        for (0..num_speakers) |j| {
            const p = std.math.clamp(p_row[j], eps, 1.0 - eps);
            sum_log_1mp += @log(1.0 - p);
        }

        const recency: f32 = if (scores_boost_latest > 0.0)
            scores_boost_latest * (@as(f32, @floatFromInt(t)) * inv_denom)
        else
            0.0;

        for (0..num_speakers) |s| {
            if (p_row[s] >= pred_score_threshold) {
                const p = std.math.clamp(p_row[s], eps, 1.0 - eps);
                const log_p = @log(p);
                const log_1mp = @log(1.0 - p);
                s_row[s] = log_p + (sum_log_1mp - log_1mp) + recency;
            } else {
                s_row[s] = -1e9;
            }
        }
    }

    const per_spk_budget: usize = @max(
        @as(usize, 1),
        (spkcache_len -| (sil_frames_per_spk * num_speakers)) / num_speakers,
    );

    const ScoredIdx = struct {
        idx: usize,
        score: f32,
    };

    const valid_buf = try allocator.alloc(ScoredIdx, n_frames);
    defer allocator.free(valid_buf);
    const order_buf = try allocator.alloc(usize, per_spk_budget);
    defer allocator.free(order_buf);

    var out_embs = std.ArrayList(f32).empty;
    defer out_embs.deinit(allocator);
    var out_preds = std.ArrayList(f32).empty;
    defer out_preds.deinit(allocator);
    var total_selected: usize = 0;

    const max_possible = @min(spkcache_len, num_speakers * (per_spk_budget + sil_frames_per_spk));
    try out_embs.ensureTotalCapacity(allocator, max_possible * d_model);
    try out_preds.ensureTotalCapacity(allocator, max_possible * num_speakers);

    for (0..num_speakers) |s| {
        if (total_selected >= spkcache_len) break;

        var valid_count: usize = 0;
        for (0..n_frames) |t| {
            const sc = scores[t * num_speakers + s];
            if (sc > -1e8) {
                valid_buf[valid_count] = .{ .idx = t, .score = sc };
                valid_count += 1;
            }
        }

        if (valid_count > 0) {
            // Descending by score, deterministic ascending tie-break by idx
            std.mem.sort(ScoredIdx, valid_buf[0..valid_count], {}, struct {
                fn lessThan(_: void, a: ScoredIdx, b: ScoredIdx) bool {
                    if (a.score != b.score) return a.score > b.score;
                    return a.idx < b.idx;
                }
            }.lessThan);

            const take = @min(valid_count, per_spk_budget);
            for (0..take) |k| order_buf[k] = valid_buf[k].idx;
            // Re-sort chronologically (arrival order)
            std.mem.sort(usize, order_buf[0..take], {}, std.sort.asc(usize));

            for (order_buf[0..take]) |frame_idx| {
                if (total_selected >= spkcache_len) break;
                try out_embs.appendSlice(allocator, spkcache_embs[frame_idx * d_model ..][0..d_model]);
                try out_preds.appendSlice(allocator, spkcache_preds[frame_idx * num_speakers ..][0..num_speakers]);
                total_selected += 1;
            }
        }

        // Append silence separator frames with zero preds
        var sil_i: usize = 0;
        while (sil_i < sil_frames_per_spk and total_selected < spkcache_len) : (sil_i += 1) {
            try out_embs.appendSlice(allocator, sil_emb[0..d_model]);
            try out_preds.appendNTimes(allocator, 0.0, num_speakers);
            total_selected += 1;
        }
    }

    if (total_selected == 0) {
        // Fallback: last spkcache_len frames
        const start = n_frames - spkcache_len;
        const embs = try allocator.alloc(f32, spkcache_len * d_model);
        errdefer allocator.free(embs);
        const preds = try allocator.alloc(f32, spkcache_len * num_speakers);
        @memcpy(embs, spkcache_embs[start * d_model .. n_frames * d_model]);
        @memcpy(preds, spkcache_preds[start * num_speakers .. n_frames * num_speakers]);
        return .{ .embs = embs, .preds = preds, .n_frames = spkcache_len };
    }

    const embs_owned = try out_embs.toOwnedSlice(allocator);
    errdefer allocator.free(embs_owned);
    const preds_owned = try out_preds.toOwnedSlice(allocator);
    return .{
        .embs = embs_owned,
        .preds = preds_owned,
        .n_frames = total_selected,
    };
}

pub const DiarSegment = struct {
    speaker: u8,
    start_s: f32,
    end_s: f32,

    pub fn durationS(self: DiarSegment) f32 {
        return @max(0.0, self.end_s - self.start_s);
    }
};

pub const DiarOptions = struct {
    onset: f32 = 0.5,
    offset: f32 = 0.5,
    pad_onset: f32 = 0.219,
    pad_offset: f32 = 0.079,
    min_duration_on: f32 = 0.1,
    min_duration_off: f32 = 0.20,
    max_duration_s: f32 = 0.0,
    frame_duration_s: f32 = 0.01,
};

fn round3(v: f32) f32 {
    return @round(v * 1000.0) / 1000.0;
}

/// Convert `(n_frames, num_speakers)` probabilities into sorted `DiarSegment` list via hysteresis.
/// Exact match to `probs_to_segments` in `diarize_max_engine.py:227-281`.
pub fn probsToSegments(
    allocator: std.mem.Allocator,
    probs_hires: []const f32,
    n_frames: usize,
    num_speakers: usize,
    opts: DiarOptions,
) ![]DiarSegment {
    if (n_frames == 0 or num_speakers == 0) {
        return try allocator.alloc(DiarSegment, 0);
    }
    std.debug.assert(probs_hires.len >= n_frames * num_speakers);

    const Interval = struct { s: f32, e: f32 };
    var raw = std.ArrayList(Interval).empty;
    defer raw.deinit(allocator);
    var merged = std.ArrayList(Interval).empty;
    defer merged.deinit(allocator);
    var segments = std.ArrayList(DiarSegment).empty;
    errdefer segments.deinit(allocator);

    for (0..num_speakers) |spk_idx| {
        raw.clearRetainingCapacity();
        merged.clearRetainingCapacity();

        var active = false;
        var seg_start: usize = 0;

        for (0..n_frames) |t| {
            const val = probs_hires[t * num_speakers + spk_idx];
            if (!active and val >= opts.onset) {
                active = true;
                seg_start = t;
            } else if (active and val < opts.offset) {
                active = false;
                const s = @max(@as(f32, 0.0), @as(f32, @floatFromInt(seg_start)) * opts.frame_duration_s - opts.pad_onset);
                var e = @as(f32, @floatFromInt(t)) * opts.frame_duration_s + opts.pad_offset;
                if (opts.max_duration_s > 0.0) e = @min(e, opts.max_duration_s);
                if (e > s) try raw.append(allocator, .{ .s = s, .e = e });
            }
        }

        if (active) {
            const s = @max(@as(f32, 0.0), @as(f32, @floatFromInt(seg_start)) * opts.frame_duration_s - opts.pad_onset);
            var e = @as(f32, @floatFromInt(n_frames)) * opts.frame_duration_s + opts.pad_offset;
            if (opts.max_duration_s > 0.0) e = @min(e, opts.max_duration_s);
            if (e > s) try raw.append(allocator, .{ .s = s, .e = e });
        }

        if (raw.items.len == 0) continue;

        try merged.append(allocator, raw.items[0]);
        for (raw.items[1..]) |iv| {
            var last = &merged.items[merged.items.len - 1];
            if (iv.s - last.e <= opts.min_duration_off) {
                last.e = @max(last.e, iv.e);
            } else {
                try merged.append(allocator, iv);
            }
        }

        for (merged.items) |iv| {
            if ((iv.e - iv.s) >= opts.min_duration_on) {
                try segments.append(allocator, .{
                    .speaker = @intCast(spk_idx),
                    .start_s = round3(iv.s),
                    .end_s = round3(iv.e),
                });
            }
        }
    }

    std.mem.sort(DiarSegment, segments.items, {}, struct {
        fn lessThan(_: void, a: DiarSegment, b: DiarSegment) bool {
            if (a.start_s != b.start_s) return a.start_s < b.start_s;
            if (a.end_s != b.end_s) return a.end_s < b.end_s;
            return a.speaker < b.speaker;
        }
    }.lessThan);

    return try segments.toOwnedSlice(allocator);
}

pub fn formatRttm(
    allocator: std.mem.Allocator,
    segments: []const DiarSegment,
    recording_id: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (segments) |seg| {
        var line_buf: [256]u8 = undefined;
        const line = try std.fmt.bufPrint(
            &line_buf,
            "SPEAKER {s} 1 {d:.3} {d:.3} <NA> <NA> speaker_{d} <NA> <NA>\n",
            .{ recording_id, seg.start_s, seg.durationS(), @as(usize, seg.speaker) + 1 },
        );
        try out.appendSlice(allocator, line);
    }
    return try out.toOwnedSlice(allocator);
}

// ============================================================================
// Linear / Conv1d / RoPE / Transformer Building Blocks
// ============================================================================

const WeightMatrix = union(enum) {
    q8_0: struct {
        ptr: [*]align(1) const BlockQ8_0,
        rows: usize,
        cols: usize,
    },
    q5_0: struct {
        ptr: [*]align(1) const BlockQ5_0,
        rows: usize,
        cols: usize,
    },
    f16_view: struct {
        ptr: [*]align(1) const f16,
        rows: usize,
        cols: usize,
    },
    f32_view: struct {
        ptr: [*]align(1) const f32,
        rows: usize,
        cols: usize,
    },
    f32_owned: struct {
        data: []f32,
        rows: usize,
        cols: usize,
    },

    fn fromTensor(allocator: std.mem.Allocator, tv: TensorView, expected_rows: usize, expected_cols: usize) !WeightMatrix {
        _ = allocator;
        const ne = try tv.numElements();
        if (ne != expected_rows * expected_cols) return error.InvalidTensorShape;
        const nbytes = try tv.byteSize();
        if (tv.data.len < nbytes) return error.InvalidTensorShape;
        return switch (tv.dtype) {
            .q8_0 => blk: {
                if (expected_cols % 32 != 0) return error.InvalidTensorShape;
                break :blk .{ .q8_0 = .{ .ptr = tv.asQ8_0Ptr(), .rows = expected_rows, .cols = expected_cols } };
            },
            .q5_0 => blk: {
                if (expected_cols % 32 != 0) return error.InvalidTensorShape;
                break :blk .{ .q5_0 = .{ .ptr = tv.asQ5_0Ptr(), .rows = expected_rows, .cols = expected_cols } };
            },
            .f16 => .{ .f16_view = .{ .ptr = @ptrCast(tv.data.ptr), .rows = expected_rows, .cols = expected_cols } },
            .f32 => .{ .f32_view = .{ .ptr = tv.asF32Ptr(), .rows = expected_rows, .cols = expected_cols } },
            else => error.UnsupportedDtype,
        };
    }

    fn toMetalDesc(self: WeightMatrix) ?metal_gguf.WeightDesc {
        return switch (self) {
            .q8_0 => |q| .{ .kind = .q8_0, .ptr = @ptrCast(q.ptr), .out_dim = q.rows, .in_dim = q.cols },
            .q5_0 => |q| .{ .kind = .q5_0, .ptr = @ptrCast(q.ptr), .out_dim = q.rows, .in_dim = q.cols },
            .f16_view => |f| .{ .kind = .f16, .ptr = @ptrCast(f.ptr), .out_dim = f.rows, .in_dim = f.cols },
            .f32_view, .f32_owned => null,
        };
    }

    fn sliceRowsToMetalDesc(self: WeightMatrix, row_start: usize, row_count: usize) ?metal_gguf.WeightDesc {
        return switch (self) {
            .q8_0 => |q| blk: {
                if (row_start + row_count > q.rows) break :blk null;
                const n_blocks = q.cols / 32;
                break :blk .{
                    .kind = .q8_0,
                    .ptr = @ptrCast(q.ptr + row_start * n_blocks),
                    .out_dim = row_count,
                    .in_dim = q.cols,
                };
            },
            .q5_0 => |q| blk: {
                if (row_start + row_count > q.rows) break :blk null;
                const n_blocks = q.cols / 32;
                break :blk .{
                    .kind = .q5_0,
                    .ptr = @ptrCast(q.ptr + row_start * n_blocks),
                    .out_dim = row_count,
                    .in_dim = q.cols,
                };
            },
            .f16_view => |f| blk: {
                if (row_start + row_count > f.rows) break :blk null;
                break :blk .{
                    .kind = .f16,
                    .ptr = @ptrCast(f.ptr + row_start * f.cols),
                    .out_dim = row_count,
                    .in_dim = f.cols,
                };
            },
            .f32_view, .f32_owned => null,
        };
    }

    fn deinit(self: *WeightMatrix, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .f32_owned => |o| allocator.free(o.data),
            else => {},
        }
    }
};

const LinearLayer = struct {
    weight: WeightMatrix,
    bias: ?[]f32 = null,

    fn deinit(self: *LinearLayer, allocator: std.mem.Allocator) void {
        self.weight.deinit(allocator);
        if (self.bias) |b| allocator.free(b);
    }
};

const LayerWeights = struct {
    norm1_w: []f32,
    norm1_b: []f32,
    w_qkv: WeightMatrix,
    out_proj: LinearLayer,
    norm2_w: []f32,
    norm2_b: []f32,
    ffn_0: LinearLayer,
    ffn_3: LinearLayer,

    fn deinit(self: *LayerWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.norm1_w);
        allocator.free(self.norm1_b);
        self.w_qkv.deinit(allocator);
        self.out_proj.deinit(allocator);
        allocator.free(self.norm2_w);
        allocator.free(self.norm2_b);
        self.ffn_0.deinit(allocator);
        self.ffn_3.deinit(allocator);
    }
};

const ScratchBuf = struct {
    max_t: usize,
    x: []f32, // [max_t * d_model]
    h: []f32, // [max_t * d_model]
    qkv: []f32, // [max_t * 3 * d_model]
    q: []f32, // [n_heads * max_t * head_dim]
    k: []f32, // [n_heads * max_t * head_dim]
    v: []f32, // [n_heads * max_t * head_dim]
    ctx: []f32, // [max_t * d_model]
    ff: []f32, // [max_t * d_ff]
    h192: []f32, // [max_t * head_hidden]
    up: []f32, // [max_t * upsample_factor * head_hidden]
    head_tmp: []f32, // [max_t * upsample_factor * head_hidden]
    x_packed: []kernels.PackedAct4, // reusable packed Q8_0 activations for matMulPacked4Range

    fn init(allocator: std.mem.Allocator, cfg: Config, max_t: usize) !ScratchBuf {
        const d = cfg.d_model;
        const up_dim = cfg.upsample_factor * cfg.head_hidden;
        const x = try allocator.alloc(f32, max_t * d);
        errdefer allocator.free(x);
        const h = try allocator.alloc(f32, max_t * d);
        errdefer allocator.free(h);
        const qkv = try allocator.alloc(f32, max_t * 3 * d);
        errdefer allocator.free(qkv);
        const q = try allocator.alloc(f32, max_t * d);
        errdefer allocator.free(q);
        const k = try allocator.alloc(f32, max_t * d);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, max_t * d);
        errdefer allocator.free(v);
        const ctx = try allocator.alloc(f32, max_t * d);
        errdefer allocator.free(ctx);
        const ff = try allocator.alloc(f32, max_t * cfg.d_ff);
        errdefer allocator.free(ff);
        const h192 = try allocator.alloc(f32, max_t * cfg.head_hidden);
        errdefer allocator.free(h192);
        const up = try allocator.alloc(f32, max_t * up_dim);
        errdefer allocator.free(up);
        const head_tmp = try allocator.alloc(f32, max_t * up_dim);
        errdefer allocator.free(head_tmp);

        const max_in_blocks = @max(cfg.d_model, @max(cfg.d_ff, cfg.n_mels * cfg.subsampling_factor)) / 32;
        const max_packed_coarse = ((max_t + 3) / 4) * max_in_blocks;
        const max_packed_hires = ((max_t * cfg.upsample_factor + 3) / 4) * (cfg.head_hidden / 32);
        const x_packed_len = @max(max_packed_coarse, max_packed_hires);
        const x_packed = try allocator.alloc(kernels.PackedAct4, x_packed_len);
        errdefer allocator.free(x_packed);

        return .{
            .max_t = max_t,
            .x = x,
            .h = h,
            .qkv = qkv,
            .q = q,
            .k = k,
            .v = v,
            .ctx = ctx,
            .ff = ff,
            .h192 = h192,
            .up = up,
            .head_tmp = head_tmp,
            .x_packed = x_packed,
        };
    }

    fn deinit(self: *ScratchBuf, allocator: std.mem.Allocator) void {
        allocator.free(self.x);
        allocator.free(self.h);
        allocator.free(self.qkv);
        allocator.free(self.q);
        allocator.free(self.k);
        allocator.free(self.v);
        allocator.free(self.ctx);
        allocator.free(self.ff);
        allocator.free(self.h192);
        allocator.free(self.up);
        allocator.free(self.head_tmp);
        allocator.free(self.x_packed);
    }
};

fn dotF32Simd(a: [*]align(1) const f32, b: [*]const f32, len: usize) f32 {
    const V8 = @Vector(8, f32);
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var acc2: V8 = @splat(0.0);
    var acc3: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 32 <= len) : (i += 32) {
        const a0: V8 = a[i..][0..8].*;
        const a1: V8 = a[i + 8 ..][0..8].*;
        const a2: V8 = a[i + 16 ..][0..8].*;
        const a3: V8 = a[i + 24 ..][0..8].*;
        const b0: V8 = b[i..][0..8].*;
        const b1: V8 = b[i + 8 ..][0..8].*;
        const b2: V8 = b[i + 16 ..][0..8].*;
        const b3: V8 = b[i + 24 ..][0..8].*;
        acc0 = @mulAdd(V8, a0, b0, acc0);
        acc1 = @mulAdd(V8, a1, b1, acc1);
        acc2 = @mulAdd(V8, a2, b2, acc2);
        acc3 = @mulAdd(V8, a3, b3, acc3);
    }
    var acc = (acc0 + acc1) + (acc2 + acc3);
    while (i + 8 <= len) : (i += 8) {
        const av: V8 = a[i..][0..8].*;
        const bv: V8 = b[i..][0..8].*;
        acc = @mulAdd(V8, av, bv, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < len) : (i += 1) {
        sum = @mulAdd(f32, a[i], b[i], sum);
    }
    return sum;
}

fn matMulF32Range(
    w_base: [*]align(1) const f32,
    x: [*]const f32,
    y_out: [*]f32,
    n_tokens: usize,
    in_dim: usize,
    out_dim: usize,
    row_start: usize,
    row_end: usize,
) void {
    var r = row_start;
    while (r < row_end) : (r += 1) {
        const w_row = w_base + r * in_dim;
        for (0..n_tokens) |t| {
            y_out[t * out_dim + r] = dotF32Simd(w_row, x + t * in_dim, in_dim);
        }
    }
}

fn linearForward(
    pool: ?*kernels.ThreadPool,
    x_packed_buf: ?[]kernels.PackedAct4,
    w: WeightMatrix,
    bias: ?[]const f32,
    x: []const f32,
    y: []f32,
    n_tokens: usize,
    allow_gpu: bool,
) void {
    if (n_tokens == 0) return;

    switch (w) {
        .q8_0 => |q| {
            // Dispatch large multi-token Q8_0 GEMMs to Metal GPU before any CPU PackedAct4 repacking.
            if (allow_gpu and n_tokens >= 8 and n_tokens *| q.rows *| q.cols >= 2_000_000) {
                if (metal_gguf.global()) |gpu| {
                    if (gpu.matMulQ8_0(y, q.ptr, x, q.rows, q.cols, n_tokens, bias)) return;
                }
            }
            const n_blocks = q.cols / 32;
            const n_chunks = (n_tokens + 3) / 4;
            const needed_packed = n_chunks * n_blocks;
            if (n_tokens >= 4 and x_packed_buf != null and x_packed_buf.?.len >= needed_packed) {
                const x_packed = x_packed_buf.?[0..needed_packed];
                kernels.quantizeMatrixPacked4(x.ptr, x_packed.ptr, n_tokens, q.cols);
                var next_row = std.atomic.Value(usize).init(0);
                const Ctx = struct {
                    w_base: [*]align(1) const BlockQ8_0,
                    x_packed: [*]const kernels.PackedAct4,
                    y_ptr: [*]f32,
                    n_tokens: usize,
                    n_blocks: usize,
                    rows: usize,
                    next_row: *std.atomic.Value(usize),
                };
                const ctx = Ctx{
                    .w_base = q.ptr,
                    .x_packed = x_packed.ptr,
                    .y_ptr = y.ptr,
                    .n_tokens = n_tokens,
                    .n_blocks = n_blocks,
                    .rows = q.rows,
                    .next_row = &next_row,
                };
                const job = struct {
                    fn run(raw: *const anyopaque, _: usize, _: usize) void {
                        const c: *const Ctx = @ptrCast(@alignCast(raw));
                        const tile: usize = 16;
                        while (true) {
                            const r0 = c.next_row.fetchAdd(tile, .monotonic);
                            if (r0 >= c.rows) break;
                            const r1 = @min(r0 + tile, c.rows);
                            kernels.matMulPacked4Range(c.w_base, c.x_packed, c.y_ptr, c.n_tokens, c.n_blocks, c.rows, r0, r1);
                        }
                    }
                }.run;
                if (pool) |p| {
                    p.dispatch(job, &ctx);
                } else {
                    kernels.matMulPacked4Range(q.ptr, x_packed.ptr, y.ptr, n_tokens, n_blocks, q.rows, 0, q.rows);
                }
            } else {
                const Ctx = struct {
                    w_base: [*]align(1) const BlockQ8_0,
                    x_ptr: [*]const f32,
                    y_ptr: [*]f32,
                    n_tokens: usize,
                    n_blocks: usize,
                    rows: usize,
                };
                const ctx = Ctx{
                    .w_base = q.ptr,
                    .x_ptr = x.ptr,
                    .y_ptr = y.ptr,
                    .n_tokens = n_tokens,
                    .n_blocks = n_blocks,
                    .rows = q.rows,
                };
                const job = struct {
                    fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                        const c: *const Ctx = @ptrCast(@alignCast(raw));
                        const chunk = (c.rows + nw - 1) / nw;
                        const r0 = @min(wid * chunk, c.rows);
                        const r1 = @min(r0 + chunk, c.rows);
                        if (r0 < r1) {
                            kernels.matMulQ8_0F32Range(c.w_base, c.x_ptr, c.y_ptr, c.n_tokens, c.n_blocks, c.rows, r0, r1);
                        }
                    }
                }.run;
                if (pool) |p| {
                    p.dispatch(job, &ctx);
                } else {
                    kernels.matMulQ8_0F32Range(q.ptr, x.ptr, y.ptr, n_tokens, n_blocks, q.rows, 0, q.rows);
                }
            }
            if (bias) |b| {
                for (0..n_tokens) |t| {
                    kernels.addBiasInPlace(y[t * q.rows ..][0..q.rows], b);
                }
            }
        },
        .q5_0 => |q| {
            if (allow_gpu and n_tokens >= 8 and n_tokens *| q.rows *| q.cols >= 2_000_000) {
                if (metal_gguf.global()) |gpu| {
                    if (gpu.matMulQ5_0(y, q.ptr, x, q.rows, q.cols, n_tokens, bias)) return;
                }
            }
            const Ctx = struct {
                w_base: [*]align(1) const BlockQ5_0,
                x: []const f32,
                y: []f32,
                n_tokens: usize,
                cols: usize,
                rows: usize,
            };
            const ctx = Ctx{
                .w_base = q.ptr,
                .x = x,
                .y = y,
                .n_tokens = n_tokens,
                .cols = q.cols,
                .rows = q.rows,
            };
            const job = struct {
                fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    const chunk = (c.rows + nw - 1) / nw;
                    const r0 = @min(wid * chunk, c.rows);
                    const r1 = @min(r0 + chunk, c.rows);
                    if (r0 < r1) {
                        kernels.matMulQ5_0F32Range(c.y, c.rows, c.w_base, c.x, c.n_tokens, c.cols, r0, r1);
                    }
                }
            }.run;
            if (pool) |p| {
                p.dispatch(job, &ctx);
            } else {
                kernels.matMulQ5_0F32Range(y, q.rows, q.ptr, x, n_tokens, q.cols, 0, q.rows);
            }
            if (bias) |b| {
                for (0..n_tokens) |t| {
                    kernels.addBiasInPlace(y[t * q.rows ..][0..q.rows], b);
                }
            }
        },
        .f16_view => |f| {
            if (allow_gpu and n_tokens >= 8 and n_tokens *| f.rows *| f.cols >= 2_000_000) {
                if (metal_gguf.global()) |gpu| {
                    if (gpu.matMulF16(y, f.ptr, x, f.rows, f.cols, n_tokens, bias)) return;
                }
            }
            const Ctx = struct {
                w_base: [*]align(1) const f16,
                x: []const f32,
                y: []f32,
                n_tokens: usize,
                cols: usize,
                rows: usize,
            };
            const ctx = Ctx{
                .w_base = f.ptr,
                .x = x,
                .y = y,
                .n_tokens = n_tokens,
                .cols = f.cols,
                .rows = f.rows,
            };
            const job = struct {
                fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    const chunk = (c.rows + nw - 1) / nw;
                    const r0 = @min(wid * chunk, c.rows);
                    const r1 = @min(r0 + chunk, c.rows);
                    if (r0 < r1) {
                        kernels.matMulF16F32Range(c.y, c.rows, c.w_base, c.x, c.n_tokens, c.cols, r0, r1);
                    }
                }
            }.run;
            if (pool) |p| {
                p.dispatch(job, &ctx);
            } else {
                kernels.matMulF16F32Range(y, f.rows, f.ptr, x, n_tokens, f.cols, 0, f.rows);
            }
            if (bias) |b| {
                for (0..n_tokens) |t| {
                    kernels.addBiasInPlace(y[t * f.rows ..][0..f.rows], b);
                }
            }
        },
        .f32_view => |f| {
            const Ctx = struct {
                w_base: [*]align(1) const f32,
                x_ptr: [*]const f32,
                y_ptr: [*]f32,
                n_tokens: usize,
                cols: usize,
                rows: usize,
            };
            const ctx = Ctx{
                .w_base = f.ptr,
                .x_ptr = x.ptr,
                .y_ptr = y.ptr,
                .n_tokens = n_tokens,
                .cols = f.cols,
                .rows = f.rows,
            };
            const job = struct {
                fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    const chunk = (c.rows + nw - 1) / nw;
                    const r0 = @min(wid * chunk, c.rows);
                    const r1 = @min(r0 + chunk, c.rows);
                    if (r0 < r1) {
                        matMulF32Range(c.w_base, c.x_ptr, c.y_ptr, c.n_tokens, c.cols, c.rows, r0, r1);
                    }
                }
            }.run;
            if (pool) |p| {
                p.dispatch(job, &ctx);
            } else {
                matMulF32Range(f.ptr, x.ptr, y.ptr, n_tokens, f.cols, f.rows, 0, f.rows);
            }
            if (bias) |b| {
                for (0..n_tokens) |t| {
                    kernels.addBiasInPlace(y[t * f.rows ..][0..f.rows], b);
                }
            }
        },
        .f32_owned => |f| {
            matMulF32Range(f.data.ptr, x.ptr, y.ptr, n_tokens, f.cols, f.rows, 0, f.rows);
            if (bias) |b| {
                for (0..n_tokens) |t| {
                    kernels.addBiasInPlace(y[t * f.rows ..][0..f.rows], b);
                }
            }
        },
    }
}

fn reluInPlace(x: []f32) void {
    const V8 = @Vector(8, f32);
    const zero: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        x[i..][0..8].* = @max(v, zero);
    }
    while (i < x.len) : (i += 1) {
        if (x[i] < 0.0) x[i] = 0.0;
    }
}

fn precomputeRopeTable(
    allocator: std.mem.Allocator,
    max_len: usize,
    head_dim: usize,
    rope_base: f32,
) !struct { cos: []f32, sin: []f32 } {
    const half = head_dim / 2;
    const cos_tbl = try allocator.alloc(f32, max_len * half);
    errdefer allocator.free(cos_tbl);
    const sin_tbl = try allocator.alloc(f32, max_len * half);
    errdefer allocator.free(sin_tbl);

    const inv_freq = try allocator.alloc(f64, half);
    defer allocator.free(inv_freq);

    const hd_f: f64 = @floatFromInt(head_dim);
    const base_f: f64 = @floatCast(rope_base);
    for (0..half) |i| {
        const exp_val = @as(f64, @floatFromInt(2 * i)) / hd_f;
        inv_freq[i] = 1.0 / std.math.pow(f64, base_f, exp_val);
    }

    for (0..max_len) |pos| {
        const pos_f: f64 = @floatFromInt(pos);
        const row_off = pos * half;
        for (0..half) |i| {
            const angle = pos_f * inv_freq[i];
            cos_tbl[row_off + i] = @floatCast(@cos(angle));
            sin_tbl[row_off + i] = @floatCast(@sin(angle));
        }
    }

    return .{ .cos = cos_tbl, .sin = sin_tbl };
}

pub const ProbsResult = struct {
    probs_hires: []f32,
    n_frames: usize,
    num_speakers: usize,

    pub fn deinit(self: *ProbsResult, allocator: std.mem.Allocator) void {
        allocator.free(self.probs_hires);
        self.probs_hires = &.{};
        self.n_frames = 0;
    }
};

pub const NemotronDiarizer = struct {
    allocator: std.mem.Allocator,
    cfg: Config,
    owned_gguf: ?GenericGguf = null,
    pool: ?*kernels.ThreadPool = null,

    fb: []f32, // [n_mels * (n_fft/2 + 1)]
    sil_emb: []f32, // [d_model]
    pre_encode_proj: LinearLayer,
    embed_norm_w: []f32,
    embed_norm_b: []f32,

    layers: []LayerWeights,
    final_norm_w: []f32,
    final_norm_b: []f32,

    encoder_proj: LinearLayer,
    subpixel_w: []f32, // [upsample_factor * head_hidden, head_hidden, 3]
    subpixel_b: []f32, // [upsample_factor * head_hidden]

    head_fc1: LinearLayer,
    head_fc2: LinearLayer,

    rope_max_len: usize,
    rope_cos: []f32,
    rope_sin: []f32,

    gpu_layers: ?[]metal_gguf.NemotronLayerDesc = null,
    force_cpu: bool = false,

    scratch: ScratchBuf,

    pub fn initFromGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !NemotronDiarizer {
        var g = try GenericGguf.open(allocator, io, path);
        errdefer g.deinit();

        var self = try initInternal(allocator, io, &g, n_threads);
        self.owned_gguf = g;
        return self;
    }

    pub fn initFromGenericGguf(
        allocator: std.mem.Allocator,
        gguf_file: *const GenericGguf,
        n_threads: usize,
    ) !NemotronDiarizer {
        return try initInternal(allocator, null, gguf_file, n_threads);
    }

    fn requireTensorAny(g: *const GenericGguf, names: []const []const u8) !TensorView {
        for (names) |name| {
            if (g.getTensor(name)) |tv| return tv;
        }
        return error.MissingTensor;
    }

    fn getTensorAny(g: *const GenericGguf, names: []const []const u8) ?TensorView {
        for (names) |name| {
            if (g.getTensor(name)) |tv| return tv;
        }
        return null;
    }

    fn loadF32TensorAny(allocator: std.mem.Allocator, g: *const GenericGguf, names: []const []const u8, expected_len: usize) ![]f32 {
        const tv = try requireTensorAny(g, names);
        const ne = try tv.numElements();
        if (ne != expected_len) return error.InvalidTensorShape;
        return try tv.copyToF32(allocator);
    }

    fn loadOptionalF32TensorAny(allocator: std.mem.Allocator, g: *const GenericGguf, names: []const []const u8, expected_len: usize) !?[]f32 {
        const tv = getTensorAny(g, names) orelse return null;
        const ne = try tv.numElements();
        if (ne != expected_len) return error.InvalidTensorShape;
        return try tv.copyToF32(allocator);
    }

    fn loadLinearAny(
        allocator: std.mem.Allocator,
        g: *const GenericGguf,
        w_names: []const []const u8,
        b_names: ?[]const []const u8,
        out_dim: usize,
        in_dim: usize,
    ) !LinearLayer {
        const tv = try requireTensorAny(g, w_names);
        var weight = try WeightMatrix.fromTensor(allocator, tv, out_dim, in_dim);
        errdefer weight.deinit(allocator);
        const bias = if (b_names) |bn| try loadOptionalF32TensorAny(allocator, g, bn, out_dim) else null;
        return .{ .weight = weight, .bias = bias };
    }

    fn initInternal(
        allocator: std.mem.Allocator,
        io_opt: ?std.Io,
        g: *const GenericGguf,
        n_threads: usize,
    ) !NemotronDiarizer {
        const cfg = Config.fromGguf(g);
        try cfg.validate();

        const n_bins = cfg.n_fft / 2 + 1;
        const fb = try loadF32TensorAny(allocator, g, &.{ "frontend.mel_filterbank", "preprocessor.fb" }, cfg.n_mels * n_bins);
        errdefer allocator.free(fb);

        const sil_emb = try loadF32TensorAny(allocator, g, &.{ "diar.sil_emb", "learnable_sil_emb" }, cfg.d_model);
        errdefer allocator.free(sil_emb);

        var pre_encode_proj = try loadLinearAny(
            allocator,
            g,
            &.{ "enc.pre_encode.proj.weight", "encoder.pre_encode.proj.weight" },
            &.{ "enc.pre_encode.proj.bias", "encoder.pre_encode.proj.bias" },
            cfg.d_model,
            cfg.n_mels * cfg.subsampling_factor,
        );
        errdefer pre_encode_proj.deinit(allocator);

        const embed_norm_w = try loadF32TensorAny(allocator, g, &.{ "enc.embed.norm.weight", "encoder.embed_norm.weight" }, cfg.d_model);
        errdefer allocator.free(embed_norm_w);
        const embed_norm_b = try loadF32TensorAny(allocator, g, &.{ "enc.embed.norm.bias", "encoder.embed_norm.bias" }, cfg.d_model);
        errdefer allocator.free(embed_norm_b);

        const layers = try allocator.alloc(LayerWeights, cfg.n_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit(allocator);
            allocator.free(layers);
        }

        var name_buf_w1: [128]u8 = undefined;
        var name_buf_w2: [128]u8 = undefined;
        var name_buf_b1: [128]u8 = undefined;
        var name_buf_b2: [128]u8 = undefined;
        for (0..cfg.n_layers) |i| {
            const n1w = try loadF32TensorAny(allocator, g, &.{
                try std.fmt.bufPrint(&name_buf_w1, "enc.blocks.{d}.norm_1.weight", .{i}),
                try std.fmt.bufPrint(&name_buf_w2, "encoder.layers.{d}.norm1.weight", .{i}),
            }, cfg.d_model);
            errdefer allocator.free(n1w);
            const n1b = try loadF32TensorAny(allocator, g, &.{
                try std.fmt.bufPrint(&name_buf_b1, "enc.blocks.{d}.norm_1.bias", .{i}),
                try std.fmt.bufPrint(&name_buf_b2, "encoder.layers.{d}.norm1.bias", .{i}),
            }, cfg.d_model);
            errdefer allocator.free(n1b);

            const qkv_tv = try requireTensorAny(g, &.{
                try std.fmt.bufPrint(&name_buf_w1, "enc.blocks.{d}.attn.qkv.weight", .{i}),
                try std.fmt.bufPrint(&name_buf_w2, "encoder.layers.{d}.attn.w_qkv.weight", .{i}),
            });
            var w_qkv = try WeightMatrix.fromTensor(allocator, qkv_tv, 3 * cfg.d_model, cfg.d_model);
            errdefer w_qkv.deinit(allocator);

            var out_proj = try loadLinearAny(
                allocator,
                g,
                &.{
                    try std.fmt.bufPrint(&name_buf_w1, "enc.blocks.{d}.attn.out.weight", .{i}),
                    try std.fmt.bufPrint(&name_buf_w2, "encoder.layers.{d}.attn.out_proj.weight", .{i}),
                },
                &.{
                    try std.fmt.bufPrint(&name_buf_b1, "enc.blocks.{d}.attn.out.bias", .{i}),
                    try std.fmt.bufPrint(&name_buf_b2, "encoder.layers.{d}.attn.out_proj.bias", .{i}),
                },
                cfg.d_model,
                cfg.d_model,
            );
            errdefer out_proj.deinit(allocator);

            const n2w = try loadF32TensorAny(allocator, g, &.{
                try std.fmt.bufPrint(&name_buf_w1, "enc.blocks.{d}.norm_2.weight", .{i}),
                try std.fmt.bufPrint(&name_buf_w2, "encoder.layers.{d}.norm2.weight", .{i}),
            }, cfg.d_model);
            errdefer allocator.free(n2w);
            const n2b = try loadF32TensorAny(allocator, g, &.{
                try std.fmt.bufPrint(&name_buf_b1, "enc.blocks.{d}.norm_2.bias", .{i}),
                try std.fmt.bufPrint(&name_buf_b2, "encoder.layers.{d}.norm2.bias", .{i}),
            }, cfg.d_model);
            errdefer allocator.free(n2b);

            var ffn_0 = try loadLinearAny(
                allocator,
                g,
                &.{
                    try std.fmt.bufPrint(&name_buf_w1, "enc.blocks.{d}.ff.in.weight", .{i}),
                    try std.fmt.bufPrint(&name_buf_w2, "encoder.layers.{d}.ffn.net.0.weight", .{i}),
                },
                &.{
                    try std.fmt.bufPrint(&name_buf_b1, "enc.blocks.{d}.ff.in.bias", .{i}),
                    try std.fmt.bufPrint(&name_buf_b2, "encoder.layers.{d}.ffn.net.0.bias", .{i}),
                },
                cfg.d_ff,
                cfg.d_model,
            );
            errdefer ffn_0.deinit(allocator);

            var ffn_3 = try loadLinearAny(
                allocator,
                g,
                &.{
                    try std.fmt.bufPrint(&name_buf_w1, "enc.blocks.{d}.ff.out.weight", .{i}),
                    try std.fmt.bufPrint(&name_buf_w2, "encoder.layers.{d}.ffn.net.3.weight", .{i}),
                },
                &.{
                    try std.fmt.bufPrint(&name_buf_b1, "enc.blocks.{d}.ff.out.bias", .{i}),
                    try std.fmt.bufPrint(&name_buf_b2, "encoder.layers.{d}.ffn.net.3.bias", .{i}),
                },
                cfg.d_model,
                cfg.d_ff,
            );
            errdefer ffn_3.deinit(allocator);

            layers[i] = .{
                .norm1_w = n1w,
                .norm1_b = n1b,
                .w_qkv = w_qkv,
                .out_proj = out_proj,
                .norm2_w = n2w,
                .norm2_b = n2b,
                .ffn_0 = ffn_0,
                .ffn_3 = ffn_3,
            };
            loaded_layers += 1;
        }

        const final_norm_w = try loadF32TensorAny(allocator, g, &.{ "enc.final_norm.weight", "encoder.final_norm.weight" }, cfg.d_model);
        errdefer allocator.free(final_norm_w);
        const final_norm_b = try loadF32TensorAny(allocator, g, &.{ "enc.final_norm.bias", "encoder.final_norm.bias" }, cfg.d_model);
        errdefer allocator.free(final_norm_b);

        var encoder_proj = try loadLinearAny(
            allocator,
            g,
            &.{ "diar.encoder_proj.weight", "encoder_proj.weight" },
            &.{ "diar.encoder_proj.bias", "encoder_proj.bias" },
            cfg.head_hidden,
            cfg.d_model,
        );
        errdefer encoder_proj.deinit(allocator);

        const up_out = cfg.upsample_factor * cfg.head_hidden;
        const subpixel_w_raw = try loadF32TensorAny(allocator, g, &.{ "diar.upsample.conv.weight", "subpixel_upsample.weight" }, up_out * cfg.head_hidden * 3);
        defer allocator.free(subpixel_w_raw);
        // Repack [out_ch, in_ch, 3] -> [out_ch, 3, in_ch] so inner dot product over in_ch is contiguous for SIMD
        const subpixel_w = try allocator.alloc(f32, up_out * 3 * cfg.head_hidden);
        errdefer allocator.free(subpixel_w);
        for (0..up_out) |co| {
            for (0..cfg.head_hidden) |ci| {
                inline for (0..3) |ki| {
                    subpixel_w[(co * 3 + ki) * cfg.head_hidden + ci] = subpixel_w_raw[(co * cfg.head_hidden + ci) * 3 + ki];
                }
            }
        }
        const subpixel_b = try loadF32TensorAny(allocator, g, &.{ "diar.upsample.conv.bias", "subpixel_upsample.bias" }, up_out);
        errdefer allocator.free(subpixel_b);

        var head_fc1 = try loadLinearAny(
            allocator,
            g,
            &.{ "diar.fc1.weight", "head.first_hidden_to_hidden.weight" },
            &.{ "diar.fc1.bias", "head.first_hidden_to_hidden.bias" },
            cfg.head_hidden,
            cfg.head_hidden,
        );
        errdefer head_fc1.deinit(allocator);

        var head_fc2 = try loadLinearAny(
            allocator,
            g,
            &.{ "diar.single_spk_head.weight", "head.single_hidden_to_spks.weight" },
            &.{ "diar.single_spk_head.bias", "head.single_hidden_to_spks.bias" },
            cfg.num_speakers,
            cfg.head_hidden,
        );
        errdefer head_fc2.deinit(allocator);

        const rope_max_len = cfg.spkcache_len + cfg.chunk_len;
        const rope = try precomputeRopeTable(allocator, rope_max_len, cfg.headDim(), cfg.rope_base);
        errdefer {
            allocator.free(rope.cos);
            allocator.free(rope.sin);
        }

        var scratch = try ScratchBuf.init(allocator, cfg, rope_max_len);
        errdefer scratch.deinit(allocator);

        // Pre-build GPU layer descriptors once so forwardChunk has zero per-chunk heap allocations.
        var gpu_layers: ?[]metal_gguf.NemotronLayerDesc = null;
        if (cfg.headDim() <= 256) {
            const descs = try allocator.alloc(metal_gguf.NemotronLayerDesc, cfg.n_layers);
            var all_gpu_ok = true;
            for (layers, 0..) |layer, i| {
                const aq = layer.w_qkv.sliceRowsToMetalDesc(0, cfg.d_model) orelse {
                    all_gpu_ok = false;
                    break;
                };
                const ak = layer.w_qkv.sliceRowsToMetalDesc(cfg.d_model, cfg.d_model) orelse {
                    all_gpu_ok = false;
                    break;
                };
                const av = layer.w_qkv.sliceRowsToMetalDesc(2 * cfg.d_model, cfg.d_model) orelse {
                    all_gpu_ok = false;
                    break;
                };
                const ao = layer.out_proj.weight.toMetalDesc() orelse {
                    all_gpu_ok = false;
                    break;
                };
                const f0 = layer.ffn_0.weight.toMetalDesc() orelse {
                    all_gpu_ok = false;
                    break;
                };
                const f3 = layer.ffn_3.weight.toMetalDesc() orelse {
                    all_gpu_ok = false;
                    break;
                };
                descs[i] = .{
                    .norm1_w = layer.norm1_w,
                    .norm1_b = layer.norm1_b,
                    .attn_q = aq,
                    .attn_k = ak,
                    .attn_v = av,
                    .out_proj = ao,
                    .out_proj_b = layer.out_proj.bias,
                    .norm2_w = layer.norm2_w,
                    .norm2_b = layer.norm2_b,
                    .ffn_0 = f0,
                    .ffn_0_b = layer.ffn_0.bias,
                    .ffn_3 = f3,
                    .ffn_3_b = layer.ffn_3.bias,
                };
            }
            if (all_gpu_ok) {
                gpu_layers = descs;
            } else {
                allocator.free(descs);
            }
        }
        errdefer if (gpu_layers) |gl| allocator.free(gl);

        var pool_ptr: ?*kernels.ThreadPool = null;
        if (io_opt) |io| {
            if (n_threads > 1) {
                const p = try allocator.create(kernels.ThreadPool);
                errdefer allocator.destroy(p);
                try p.init(io, n_threads);
                pool_ptr = p;
            }
        }

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .owned_gguf = null,
            .pool = pool_ptr,
            .fb = fb,
            .sil_emb = sil_emb,
            .pre_encode_proj = pre_encode_proj,
            .embed_norm_w = embed_norm_w,
            .embed_norm_b = embed_norm_b,
            .layers = layers,
            .final_norm_w = final_norm_w,
            .final_norm_b = final_norm_b,
            .encoder_proj = encoder_proj,
            .subpixel_w = subpixel_w,
            .subpixel_b = subpixel_b,
            .head_fc1 = head_fc1,
            .head_fc2 = head_fc2,
            .rope_max_len = rope_max_len,
            .rope_cos = rope.cos,
            .rope_sin = rope.sin,
            .gpu_layers = gpu_layers,
            .force_cpu = false,
            .scratch = scratch,
        };
    }

    pub fn deinit(self: *NemotronDiarizer) void {
        if (self.pool) |p| {
            p.deinit();
            self.allocator.destroy(p);
            self.pool = null;
        }
        if (self.gpu_layers) |gl| {
            self.allocator.free(gl);
            self.gpu_layers = null;
        }
        self.scratch.deinit(self.allocator);
        self.allocator.free(self.rope_cos);
        self.allocator.free(self.rope_sin);
        self.head_fc2.deinit(self.allocator);
        self.head_fc1.deinit(self.allocator);
        self.allocator.free(self.subpixel_b);
        self.allocator.free(self.subpixel_w);
        self.encoder_proj.deinit(self.allocator);
        self.allocator.free(self.final_norm_b);
        self.allocator.free(self.final_norm_w);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.embed_norm_b);
        self.allocator.free(self.embed_norm_w);
        self.pre_encode_proj.deinit(self.allocator);
        self.allocator.free(self.sil_emb);
        self.allocator.free(self.fb);
        if (self.owned_gguf) |*g| {
            g.deinit();
            self.owned_gguf = null;
        }
    }

    fn ensureCapacity(self: *NemotronDiarizer, t_len: usize) !void {
        if (t_len <= self.rope_max_len and t_len <= self.scratch.max_t) return;
        const new_max = @max(t_len, self.rope_max_len);
        if (new_max > self.rope_max_len) {
            const rope = try precomputeRopeTable(self.allocator, new_max, self.cfg.headDim(), self.cfg.rope_base);
            self.allocator.free(self.rope_cos);
            self.allocator.free(self.rope_sin);
            self.rope_cos = rope.cos;
            self.rope_sin = rope.sin;
            self.rope_max_len = new_max;
        }
        if (new_max > self.scratch.max_t) {
            const new_scratch = try ScratchBuf.init(self.allocator, self.cfg, new_max);
            self.scratch.deinit(self.allocator);
            self.scratch = new_scratch;
        }
    }

    /// Forward pass on `embs` `[t_len, d_model]` -> writes `probs_hires` `[t_len * upsample_factor, num_speakers]`
    /// and `probs_coarse` `[t_len, num_speakers]`. Zero heap allocations when `t_len <= rope_max_len`.
    pub fn forwardChunk(
        self: *NemotronDiarizer,
        embs: []const f32,
        t_len: usize,
        probs_hires: []f32,
        probs_coarse: []f32,
    ) !void {
        if (t_len == 0) return;
        try self.ensureCapacity(t_len);

        const cfg = self.cfg;
        const d = cfg.d_model;
        const n_heads = cfg.n_heads;
        const hd = cfg.headDim();
        const half_hd = hd / 2;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const eps: f32 = 1e-5;

        const x = self.scratch.x[0 .. t_len * d];
        const h = self.scratch.h[0 .. t_len * d];
        const qkv = self.scratch.qkv[0 .. t_len * 3 * d];
        const q_buf = self.scratch.q[0 .. t_len * d];
        const k_buf = self.scratch.k[0 .. t_len * d];
        const v_buf = self.scratch.v[0 .. t_len * d];
        const ctx = self.scratch.ctx[0 .. t_len * d];
        const ff = self.scratch.ff[0 .. t_len * cfg.d_ff];
        const x_packed = self.scratch.x_packed;
        const allow_gpu = !self.force_cpu;

        // Fast 1-pass Metal GPU RoPE Transformer encoder + final LayerNorm
        // (0 inter-layer CPU<->GPU copies, 0 CPU PackedAct4 repacking, 1 waitUntilCompleted).
        var used_gpu_enc = false;
        if (allow_gpu and t_len >= 8) {
            if (self.gpu_layers) |gpu_layers| {
                if (metal_gguf.global()) |gpu| {
                    const enc_cfg = metal_gguf.NemotronEncConfig{
                        .d_model = d,
                        .d_ff = cfg.d_ff,
                        .n_heads = n_heads,
                        .head_dim = hd,
                        .ln_eps = eps,
                    };
                    used_gpu_enc = gpu.runNemotronEncoder(
                        embs[0 .. t_len * d],
                        h,
                        t_len,
                        enc_cfg,
                        gpu_layers,
                        self.final_norm_w,
                        self.final_norm_b,
                        self.rope_cos,
                        self.rope_sin,
                    );
                }
            }
        }

        if (self.pool) |p| p.beginBurst();
        defer if (self.pool) |p| p.endBurst();

        if (!used_gpu_enc) {
            @memcpy(x, embs[0 .. t_len * d]);

            for (self.layers) |layer| {
                // 1. Pre-attention LayerNorm
                for (0..t_len) |t| {
                    kernels.layerNorm(h[t * d ..][0..d], x[t * d ..][0..d], layer.norm1_w, layer.norm1_b, eps);
                }

                // 2. QKV projection (no bias)
                linearForward(self.pool, x_packed, layer.w_qkv, null, h, qkv, t_len, allow_gpu);

                // Split & transpose to [n_heads, t_len, head_dim] + apply NEOX RoPE
                for (0..t_len) |t| {
                    const qkv_row = qkv[t * 3 * d ..][0 .. 3 * d];
                    const cos_row = self.rope_cos[t * half_hd ..][0..half_hd];
                    const sin_row = self.rope_sin[t * half_hd ..][0..half_hd];
                    for (0..n_heads) |hi| {
                        const dst_off = (hi * t_len + t) * hd;
                        const q_dst = q_buf[dst_off..][0..hd];
                        const k_dst = k_buf[dst_off..][0..hd];
                        const v_dst = v_buf[dst_off..][0..hd];
                        @memcpy(q_dst, qkv_row[hi * hd ..][0..hd]);
                        @memcpy(k_dst, qkv_row[d + hi * hd ..][0..hd]);
                        @memcpy(v_dst, qkv_row[2 * d + hi * hd ..][0..hd]);
                        kernels.ropeNeoxInPlace(q_dst, cos_row, sin_row);
                        kernels.ropeNeoxInPlace(k_dst, cos_row, sin_row);
                    }
                }

                // 3. Parallel multi-head self-attention with stack-local online softmax (`fastExp4`)
                {
                    var next_task = std.atomic.Value(usize).init(0);
                    const total_tasks = n_heads * t_len;
                    const AttnCtx = struct {
                        q_ptr: [*]const f32,
                        k_ptr: [*]const f32,
                        v_ptr: [*]const f32,
                        ctx_ptr: [*]f32,
                        t_len: usize,
                        d: usize,
                        hd: usize,
                        scale: f32,
                        total_tasks: usize,
                        next_task: *std.atomic.Value(usize),
                    };
                    const attn_ctx = AttnCtx{
                        .q_ptr = q_buf.ptr,
                        .k_ptr = k_buf.ptr,
                        .v_ptr = v_buf.ptr,
                        .ctx_ptr = ctx.ptr,
                        .t_len = t_len,
                        .d = d,
                        .hd = hd,
                        .scale = scale,
                        .total_tasks = total_tasks,
                        .next_task = &next_task,
                    };
                    const attn_job = struct {
                        fn run(raw: *const anyopaque, _: usize, _: usize) void {
                            const c: *const AttnCtx = @ptrCast(@alignCast(raw));
                            const V4 = @Vector(4, f32);
                            const V8 = @Vector(8, f32);
                            const tile: usize = 8;
                            var stack_acc: [256]f32 = undefined;

                            while (true) {
                                const task0 = c.next_task.fetchAdd(tile, .monotonic);
                                if (task0 >= c.total_tasks) break;
                                const task1 = @min(task0 + tile, c.total_tasks);
                                var task = task0;
                                while (task < task1) : (task += 1) {
                                    const hi = task / c.t_len;
                                    const tq = task % c.t_len;
                                    const head_base = hi * c.t_len * c.hd;
                                    const q_vec = c.q_ptr + head_base + tq * c.hd;
                                    const k_head = c.k_ptr + head_base;
                                    const v_head = c.v_ptr + head_base;
                                    const ctx_dst = c.ctx_ptr + tq * c.d + hi * c.hd;

                                    const use_stack = c.hd <= stack_acc.len;
                                    const acc: [*]f32 = if (use_stack) &stack_acc else ctx_dst;
                                    @memset(acc[0..c.hd], 0.0);

                                    var m: f32 = -std.math.inf(f32);
                                    var l: f32 = 0.0;
                                    var tk: usize = 0;

                                    while (tk + 4 <= c.t_len) : (tk += 4) {
                                        const s0 = dotF32Simd(q_vec, k_head + tk * c.hd, c.hd) * c.scale;
                                        const s1 = dotF32Simd(q_vec, k_head + (tk + 1) * c.hd, c.hd) * c.scale;
                                        const s2 = dotF32Simd(q_vec, k_head + (tk + 2) * c.hd, c.hd) * c.scale;
                                        const s3 = dotF32Simd(q_vec, k_head + (tk + 3) * c.hd, c.hd) * c.scale;
                                        const sv: V4 = .{ s0, s1, s2, s3 };
                                        const block_max = @reduce(.Max, sv);
                                        const m_new = @max(m, block_max);
                                        if (m_new > m) {
                                            if (l > 0.0) {
                                                const corr_arr: [4]f32 = kernels.fastExp4(@splat(m - m_new));
                                                const corr = corr_arr[0];
                                                l *= corr;
                                                const cv: V8 = @splat(corr);
                                                var j: usize = 0;
                                                while (j + 8 <= c.hd) : (j += 8) {
                                                    const av: V8 = acc[j..][0..8].*;
                                                    acc[j..][0..8].* = av * cv;
                                                }
                                                while (j < c.hd) : (j += 1) acc[j] *= corr;
                                            }
                                            m = m_new;
                                        }
                                        const ev: [4]f32 = kernels.fastExp4(sv - @as(V4, @splat(m)));
                                        l += (ev[0] + ev[1]) + (ev[2] + ev[3]);

                                        const v0 = v_head + tk * c.hd;
                                        const v1 = v_head + (tk + 1) * c.hd;
                                        const v2 = v_head + (tk + 2) * c.hd;
                                        const v3 = v_head + (tk + 3) * c.hd;
                                        const w0: V8 = @splat(ev[0]);
                                        const w1: V8 = @splat(ev[1]);
                                        const w2: V8 = @splat(ev[2]);
                                        const w3: V8 = @splat(ev[3]);
                                        var j: usize = 0;
                                        while (j + 8 <= c.hd) : (j += 8) {
                                            var av: V8 = acc[j..][0..8].*;
                                            av = @mulAdd(V8, w0, v0[j..][0..8].*, av);
                                            av = @mulAdd(V8, w1, v1[j..][0..8].*, av);
                                            av = @mulAdd(V8, w2, v2[j..][0..8].*, av);
                                            av = @mulAdd(V8, w3, v3[j..][0..8].*, av);
                                            acc[j..][0..8].* = av;
                                        }
                                        while (j < c.hd) : (j += 1) {
                                            var a = acc[j];
                                            a = @mulAdd(f32, ev[0], v0[j], a);
                                            a = @mulAdd(f32, ev[1], v1[j], a);
                                            a = @mulAdd(f32, ev[2], v2[j], a);
                                            a = @mulAdd(f32, ev[3], v3[j], a);
                                            acc[j] = a;
                                        }
                                    }

                                    while (tk < c.t_len) : (tk += 1) {
                                        const s = dotF32Simd(q_vec, k_head + tk * c.hd, c.hd) * c.scale;
                                        const m_new = @max(m, s);
                                        if (m_new > m) {
                                            if (l > 0.0) {
                                                const corr_arr: [4]f32 = kernels.fastExp4(@splat(m - m_new));
                                                const corr = corr_arr[0];
                                                l *= corr;
                                                const cv: V8 = @splat(corr);
                                                var j: usize = 0;
                                                while (j + 8 <= c.hd) : (j += 8) {
                                                    const av: V8 = acc[j..][0..8].*;
                                                    acc[j..][0..8].* = av * cv;
                                                }
                                                while (j < c.hd) : (j += 1) acc[j] *= corr;
                                            }
                                            m = m_new;
                                        }
                                        const w_arr: [4]f32 = kernels.fastExp4(@splat(s - m));
                                        const w_attn = w_arr[0];
                                        l += w_attn;
                                        const v_vec = v_head + tk * c.hd;
                                        const wv: V8 = @splat(w_attn);
                                        var j: usize = 0;
                                        while (j + 8 <= c.hd) : (j += 8) {
                                            const av: V8 = acc[j..][0..8].*;
                                            acc[j..][0..8].* = @mulAdd(V8, wv, v_vec[j..][0..8].*, av);
                                        }
                                        while (j < c.hd) : (j += 1) {
                                            acc[j] = @mulAdd(f32, w_attn, v_vec[j], acc[j]);
                                        }
                                    }

                                    const inv_l: f32 = if (l > 0.0) 1.0 / l else 0.0;
                                    const inv_lv: V8 = @splat(inv_l);
                                    var j: usize = 0;
                                    while (j + 8 <= c.hd) : (j += 8) {
                                        const av: V8 = acc[j..][0..8].*;
                                        ctx_dst[j..][0..8].* = av * inv_lv;
                                    }
                                    while (j < c.hd) : (j += 1) {
                                        ctx_dst[j] = acc[j] * inv_l;
                                    }
                                }
                            }
                        }
                    }.run;
                    if (self.pool) |p| {
                        p.dispatch(attn_job, &attn_ctx);
                    } else {
                        attn_job(&attn_ctx, 0, 1);
                    }
                }

                // 4. Out projection + residual
                linearForward(self.pool, x_packed, layer.out_proj.weight, layer.out_proj.bias, ctx, h, t_len, allow_gpu);
                kernels.addBiasInPlace(x, h);

                // 5. FFN: LayerNorm -> Linear(d_ff) -> GELU -> Linear(d_model) + residual
                for (0..t_len) |t| {
                    kernels.layerNorm(h[t * d ..][0..d], x[t * d ..][0..d], layer.norm2_w, layer.norm2_b, eps);
                }
                linearForward(self.pool, x_packed, layer.ffn_0.weight, layer.ffn_0.bias, h, ff, t_len, allow_gpu);
                kernels.geluExactInPlace(ff);
                linearForward(self.pool, x_packed, layer.ffn_3.weight, layer.ffn_3.bias, ff, h, t_len, allow_gpu);
                kernels.addBiasInPlace(x, h);
            }

            // Final LayerNorm
            for (0..t_len) |t| {
                kernels.layerNorm(h[t * d ..][0..d], x[t * d ..][0..d], self.final_norm_w, self.final_norm_b, eps);
            }
        }

        // encoder_proj: [t_len, d_model] -> [t_len, head_hidden]
        const hh = cfg.head_hidden;
        const h192 = self.scratch.h192[0 .. t_len * hh];
        linearForward(self.pool, x_packed, self.encoder_proj.weight, self.encoder_proj.bias, h, h192, t_len, allow_gpu);

        // Parallel subpixel_upsample Conv1d(in=hh, out=upsample_factor*hh, k=3, pad=1)
        // Weights are repacked to [out_ch, 3, in_ch] so dotF32Simd (@Vector(8, f32) x 4 accs) is contiguous!
        const up_out = cfg.upsample_factor * hh;
        const up = self.scratch.up[0 .. t_len * up_out];
        {
            var next_co = std.atomic.Value(usize).init(0);
            const ConvCtx = struct {
                in_ptr: [*]const f32,
                w_ptr: [*]const f32,
                b_ptr: [*]const f32,
                out_ptr: [*]f32,
                t_len: usize,
                hh: usize,
                up_out: usize,
                next_co: *std.atomic.Value(usize),
            };
            const conv_ctx = ConvCtx{
                .in_ptr = h192.ptr,
                .w_ptr = self.subpixel_w.ptr,
                .b_ptr = self.subpixel_b.ptr,
                .out_ptr = up.ptr,
                .t_len = t_len,
                .hh = hh,
                .up_out = up_out,
                .next_co = &next_co,
            };
            const conv_job = struct {
                fn run(raw: *const anyopaque, _: usize, _: usize) void {
                    const c: *const ConvCtx = @ptrCast(@alignCast(raw));
                    const tile: usize = 16;
                    while (true) {
                        const c0 = c.next_co.fetchAdd(tile, .monotonic);
                        if (c0 >= c.up_out) break;
                        const c1 = @min(c0 + tile, c.up_out);
                        var co = c0;
                        while (co < c1) : (co += 1) {
                            const bias_co = c.b_ptr[co];
                            const w_k0 = c.w_ptr + (co * 3 + 0) * c.hh;
                            const w_k1 = c.w_ptr + (co * 3 + 1) * c.hh;
                            const w_k2 = c.w_ptr + (co * 3 + 2) * c.hh;
                            for (0..c.t_len) |t| {
                                var acc: f32 = bias_co;
                                if (t > 0) {
                                    acc += dotF32Simd(w_k0, c.in_ptr + (t - 1) * c.hh, c.hh);
                                }
                                acc += dotF32Simd(w_k1, c.in_ptr + t * c.hh, c.hh);
                                if (t + 1 < c.t_len) {
                                    acc += dotF32Simd(w_k2, c.in_ptr + (t + 1) * c.hh, c.hh);
                                }
                                c.out_ptr[t * c.up_out + co] = acc;
                            }
                        }
                    }
                }
            }.run;
            if (self.pool) |p| {
                p.dispatch(conv_job, &conv_ctx);
            } else {
                conv_job(&conv_ctx, 0, 1);
            }
        }

        // Reshape [t_len, upsample_factor * hh] -> [t_len * upsample_factor, hh] (zero-copy!)
        const t_hires = t_len * cfg.upsample_factor;
        const head_tmp = self.scratch.head_tmp[0 .. t_hires * hh];
        reluInPlace(up);
        linearForward(self.pool, x_packed, self.head_fc1.weight, self.head_fc1.bias, up, head_tmp, t_hires, allow_gpu);
        reluInPlace(head_tmp);
        linearForward(self.pool, x_packed, self.head_fc2.weight, self.head_fc2.bias, head_tmp, probs_hires[0 .. t_hires * cfg.num_speakers], t_hires, allow_gpu);
        kernels.sigmoidInPlace(probs_hires[0 .. t_hires * cfg.num_speakers]);

        // Coarse probs: mean over upsample_factor subframes
        const inv_up: f32 = 1.0 / @as(f32, @floatFromInt(cfg.upsample_factor));
        for (0..t_len) |t| {
            const c_row = probs_coarse[t * cfg.num_speakers ..][0..cfg.num_speakers];
            @memset(c_row, 0.0);
            for (0..cfg.upsample_factor) |u| {
                const h_row = probs_hires[(t * cfg.upsample_factor + u) * cfg.num_speakers ..][0..cfg.num_speakers];
                for (0..cfg.num_speakers) |s| {
                    c_row[s] += h_row[s];
                }
            }
            for (0..cfg.num_speakers) |s| {
                c_row[s] *= inv_up;
            }
        }
    }

    fn preEncode(self: *NemotronDiarizer, allocator: std.mem.Allocator, pcm_16k: []const f32) !struct { embs: []f32, n_sub: usize } {
        const cfg = self.cfg;
        const win_len: usize = @intFromFloat(@round(cfg.window_size * @as(f32, @floatFromInt(cfg.sample_rate))));
        const hop_len: usize = @intFromFloat(@round(cfg.window_stride * @as(f32, @floatFromInt(cfg.sample_rate))));
        const mel_cfg = audio.MelConfig{
            .sample_rate = cfg.sample_rate,
            .n_fft = cfg.n_fft,
            .win_len = win_len,
            .hop_len = hop_len,
            .n_mels = cfg.n_mels,
            .f_min = 0.0,
            .f_max = @as(f32, @floatFromInt(cfg.sample_rate)) * 0.5,
            .preemph = cfg.preemph,
            .pad_mode = .center_zero,
            .spectrum = .power,
            .log_guard = cfg.log_zero_guard,
            .fb_source = .{ .external = self.fb },
        };

        var mel = try audio.computeLogMel(allocator, pcm_16k, mel_cfg);
        defer mel.deinit(allocator);

        if (mel.n_frames == 0) {
            return .{ .embs = try allocator.alloc(f32, 0), .n_sub = 0 };
        }

        const stacked = try stackMelFrames(allocator, mel.data, mel.n_frames, cfg.n_mels, cfg.subsampling_factor);
        defer allocator.free(stacked);

        const n_sub = stacked.len / (cfg.subsampling_factor * cfg.n_mels);
        const embs = try allocator.alloc(f32, n_sub * cfg.d_model);
        errdefer allocator.free(embs);

        linearForward(self.pool, self.scratch.x_packed, self.pre_encode_proj.weight, self.pre_encode_proj.bias, stacked, embs, n_sub, !self.force_cpu);
        for (0..n_sub) |t| {
            const row = embs[t * cfg.d_model ..][0..cfg.d_model];
            kernels.layerNorm(row, row, self.embed_norm_w, self.embed_norm_b, 1e-5);
        }
        return .{ .embs = embs, .n_sub = n_sub };
    }

    /// Run streaming or non-streaming inference on pre-encoded embeddings `[n_sub, d_model]`.
    pub fn predictProbsFromEmbs(
        self: *NemotronDiarizer,
        allocator: std.mem.Allocator,
        embs_all: []const f32,
        n_sub: usize,
        streaming: bool,
    ) !ProbsResult {
        const cfg = self.cfg;
        if (n_sub == 0) {
            return .{
                .probs_hires = try allocator.alloc(f32, 0),
                .n_frames = 0,
                .num_speakers = cfg.num_speakers,
            };
        }

        const total_hires = n_sub * cfg.upsample_factor;
        const out_hires = try allocator.alloc(f32, total_hires * cfg.num_speakers);
        errdefer allocator.free(out_hires);

        if (!streaming or n_sub <= cfg.chunk_len) {
            const coarse = try allocator.alloc(f32, n_sub * cfg.num_speakers);
            defer allocator.free(coarse);
            try self.forwardChunk(embs_all, n_sub, out_hires, coarse);
            return .{
                .probs_hires = out_hires,
                .n_frames = total_hires,
                .num_speakers = cfg.num_speakers,
            };
        }

        var spkcache_embs = try allocator.alloc(f32, 0);
        defer allocator.free(spkcache_embs);
        var spkcache_preds = try allocator.alloc(f32, 0);
        defer allocator.free(spkcache_preds);
        var cache_n: usize = 0;

        const max_in = cfg.spkcache_len + cfg.chunk_len;
        const inp_buf = try allocator.alloc(f32, max_in * cfg.d_model);
        defer allocator.free(inp_buf);
        const chunk_hires_buf = try allocator.alloc(f32, max_in * cfg.upsample_factor * cfg.num_speakers);
        defer allocator.free(chunk_hires_buf);
        const chunk_coarse_buf = try allocator.alloc(f32, max_in * cfg.num_speakers);
        defer allocator.free(chunk_coarse_buf);
        const merged_preds_buf = try allocator.alloc(f32, max_in * cfg.num_speakers);
        defer allocator.free(merged_preds_buf);

        var start: usize = 0;
        while (start < n_sub) : (start += cfg.chunk_len) {
            const cur_len = @min(cfg.chunk_len, n_sub - start);
            const total_in = cache_n + cur_len;

            if (cache_n > 0) {
                @memcpy(inp_buf[0 .. cache_n * cfg.d_model], spkcache_embs[0 .. cache_n * cfg.d_model]);
            }
            @memcpy(
                inp_buf[cache_n * cfg.d_model .. total_in * cfg.d_model],
                embs_all[start * cfg.d_model .. (start + cur_len) * cfg.d_model],
            );

            try self.forwardChunk(
                inp_buf[0 .. total_in * cfg.d_model],
                total_in,
                chunk_hires_buf[0 .. total_in * cfg.upsample_factor * cfg.num_speakers],
                chunk_coarse_buf[0 .. total_in * cfg.num_speakers],
            );

            // Extract chunk hires probs
            const src_hires_off = cache_n * cfg.upsample_factor * cfg.num_speakers;
            const dst_hires_off = start * cfg.upsample_factor * cfg.num_speakers;
            const copy_hires_len = cur_len * cfg.upsample_factor * cfg.num_speakers;
            @memcpy(out_hires[dst_hires_off .. dst_hires_off + copy_hires_len], chunk_hires_buf[src_hires_off .. src_hires_off + copy_hires_len]);

            // Update & compress AOSC speaker cache
            if (cache_n > 0) {
                @memcpy(merged_preds_buf[0 .. cache_n * cfg.num_speakers], spkcache_preds[0 .. cache_n * cfg.num_speakers]);
            }
            @memcpy(
                merged_preds_buf[cache_n * cfg.num_speakers .. total_in * cfg.num_speakers],
                chunk_coarse_buf[cache_n * cfg.num_speakers .. total_in * cfg.num_speakers],
            );

            const compressed = try compressSpkcacheAosc(
                allocator,
                inp_buf[0 .. total_in * cfg.d_model],
                merged_preds_buf[0 .. total_in * cfg.num_speakers],
                total_in,
                cfg.d_model,
                cfg.num_speakers,
                cfg.spkcache_len,
                self.sil_emb,
                cfg.pred_score_threshold,
                cfg.scores_boost_latest,
                cfg.sil_frames_per_spk,
            );
            allocator.free(spkcache_embs);
            allocator.free(spkcache_preds);
            spkcache_embs = compressed.embs;
            spkcache_preds = compressed.preds;
            cache_n = compressed.n_frames;
        }

        return .{
            .probs_hires = out_hires,
            .n_frames = total_hires,
            .num_speakers = cfg.num_speakers,
        };
    }

    pub fn predictProbs(
        self: *NemotronDiarizer,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        streaming: bool,
    ) !ProbsResult {
        const pe = try self.preEncode(allocator, pcm_16k);
        defer allocator.free(pe.embs);
        return try self.predictProbsFromEmbs(allocator, pe.embs, pe.n_sub, streaming);
    }

    pub fn diarize(
        self: *NemotronDiarizer,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        opts: DiarOptions,
    ) ![]DiarSegment {
        var res = try self.predictProbs(allocator, pcm_16k, true);
        defer res.deinit(allocator);

        var eff_opts = opts;
        if (eff_opts.max_duration_s <= 0.0 and pcm_16k.len > 0) {
            eff_opts.max_duration_s = @as(f32, @floatFromInt(pcm_16k.len)) / @as(f32, @floatFromInt(self.cfg.sample_rate));
        }
        return try probsToSegments(allocator, res.probs_hires, res.n_frames, res.num_speakers, eff_opts);
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "stackMelFrames exact and tail zero-padding" {
    const allocator = std.testing.allocator;

    // Empty input
    const empty = try stackMelFrames(allocator, &.{}, 0, 4, 8);
    defer allocator.free(empty);
    try std.testing.expectEqual(@as(usize, 0), empty.len);

    // Exact multiple: 4 frames, n_mels=2, factor=2 -> 2 stacked frames of 4
    const exact_in = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const exact_out = try stackMelFrames(allocator, &exact_in, 4, 2, 2);
    defer allocator.free(exact_out);
    try std.testing.expectEqualSlices(f32, &exact_in, exact_out);

    // Tail zero-pad: 3 frames, n_mels=2, factor=4 -> 1 stacked frame of 8 with last 2 zeros
    const tail_in = [_]f32{ -1.5, -2.5, -3.5, -4.5, -5.5, -6.5 };
    const tail_out = try stackMelFrames(allocator, &tail_in, 3, 2, 4);
    defer allocator.free(tail_out);
    try std.testing.expectEqual(@as(usize, 8), tail_out.len);
    try std.testing.expectEqualSlices(f32, &tail_in, tail_out[0..6]);
    try std.testing.expectEqual(@as(f32, 0.0), tail_out[6]);
    try std.testing.expectEqual(@as(f32, 0.0), tail_out[7]);
}

test "compressSpkcacheAosc per-speaker selection, chronological order, silence rows, fallback" {
    const allocator = std.testing.allocator;
    const d_model: usize = 2;
    const num_spks: usize = 2;
    const n_frames: usize = 10;
    const spkcache_len: usize = 6;
    const sil_emb = [_]f32{ -99.0, -99.0 };

    // Build embs where emb[t] = {t, t*10} so we can verify chronological order
    var embs: [n_frames * d_model]f32 = undefined;
    var preds: [n_frames * num_spks]f32 = @splat(0.01);
    for (0..n_frames) |t| {
        embs[t * d_model] = @floatFromInt(t);
        embs[t * d_model + 1] = @floatFromInt(t * 10);
    }
    // Speaker 0 strong at frames 7, 2, 5 (budget = (6 - 2)/2 = 2 -> picks 7 and 5, re-sorted to 5, 7)
    preds[2 * num_spks + 0] = 0.60;
    preds[5 * num_spks + 0] = 0.80;
    preds[7 * num_spks + 0] = 0.90;
    // Speaker 1 strong at frames 8, 1 (picks 1, 8 in chronological order)
    preds[1 * num_spks + 1] = 0.85;
    preds[8 * num_spks + 1] = 0.75;

    var res = try compressSpkcacheAosc(
        allocator,
        &embs,
        &preds,
        n_frames,
        d_model,
        num_spks,
        spkcache_len,
        &sil_emb,
        0.25,
        0.05,
        1,
    );
    defer res.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 6), res.n_frames);
    // Expected order: spk0(5, 7), sil, spk1(1, 8), sil
    try std.testing.expectEqual(@as(f32, 5.0), res.embs[0 * d_model]);
    try std.testing.expectEqual(@as(f32, 7.0), res.embs[1 * d_model]);
    try std.testing.expectEqual(@as(f32, -99.0), res.embs[2 * d_model]);
    try std.testing.expectEqual(@as(f32, 0.0), res.preds[2 * num_spks + 0]);
    try std.testing.expectEqual(@as(f32, 0.0), res.preds[2 * num_spks + 1]);
    try std.testing.expectEqual(@as(f32, 1.0), res.embs[3 * d_model]);
    try std.testing.expectEqual(@as(f32, 8.0), res.embs[4 * d_model]);
    try std.testing.expectEqual(@as(f32, -99.0), res.embs[5 * d_model]);

    // Fallback when sil_frames_per_spk=0 and all preds < threshold
    var low_preds: [n_frames * num_spks]f32 = @splat(0.05);
    var fb_res = try compressSpkcacheAosc(
        allocator,
        &embs,
        &low_preds,
        n_frames,
        d_model,
        num_spks,
        spkcache_len,
        &sil_emb,
        0.25,
        0.05,
        0,
    );
    defer fb_res.deinit(allocator);
    try std.testing.expectEqual(spkcache_len, fb_res.n_frames);
    // Last 6 frames: 4, 5, 6, 7, 8, 9
    try std.testing.expectEqual(@as(f32, 4.0), fb_res.embs[0]);
    try std.testing.expectEqual(@as(f32, 9.0), fb_res.embs[(spkcache_len - 1) * d_model]);
}

test "probsToSegments hysteresis, padding, merging, clamping, and formatRttm" {
    const allocator = std.testing.allocator;
    const n_frames: usize = 100; // 1.0s at 10ms
    const num_spks: usize = 2;
    var probs: [n_frames * num_spks]f32 = @splat(0.0);

    // Speaker 0: frames 10..30 (0.10..0.30) and 35..50 (0.35..0.50) -> gap 0.05 <= 0.10 merged!
    for (10..30) |t| probs[t * num_spks + 0] = 0.8;
    for (35..50) |t| probs[t * num_spks + 0] = 0.8;

    // Speaker 1: frames 5..20 (0.05..0.20) -> earlier start, should sort first!
    for (5..20) |t| probs[t * num_spks + 1] = 0.9;

    const segs = try probsToSegments(allocator, &probs, n_frames, num_spks, .{
        .onset = 0.5,
        .offset = 0.5,
        .pad_onset = 0.0,
        .pad_offset = 0.0,
        .min_duration_on = 0.1,
        .min_duration_off = 0.1,
        .max_duration_s = 0.45,
        .frame_duration_s = 0.01,
    });
    defer allocator.free(segs);

    try std.testing.expectEqual(@as(usize, 2), segs.len);
    // First segment: speaker 1 (0.05..0.20)
    try std.testing.expectEqual(@as(u8, 1), segs[0].speaker);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), segs[0].start_s, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.20), segs[0].end_s, 1e-4);
    // Second segment: speaker 0 merged & clamped to 0.45 (0.10..0.45)
    try std.testing.expectEqual(@as(u8, 0), segs[1].speaker);
    try std.testing.expectApproxEqAbs(@as(f32, 0.10), segs[1].start_s, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.45), segs[1].end_s, 1e-4);

    const rttm = try formatRttm(allocator, segs, "rec1");
    defer allocator.free(rttm);
    try std.testing.expect(std.mem.indexOf(u8, rttm, "SPEAKER rec1 1 0.050 0.150 <NA> <NA> speaker_2 <NA> <NA>\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, rttm, "SPEAKER rec1 1 0.100 0.350 <NA> <NA> speaker_1 <NA> <NA>\n") != null);
}

// Helper to build a synthetic tiny GGUF v3 in memory for end-to-end testing
fn appendU32(list: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(allocator, &b);
}

fn appendU64(list: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try list.appendSlice(allocator, &b);
}

fn appendF32(list: *std.ArrayList(u8), allocator: std.mem.Allocator, v: f32) !void {
    try appendU32(list, allocator, @bitCast(v));
}

fn appendStr(list: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try appendU64(list, allocator, s.len);
    try list.appendSlice(allocator, s);
}

fn appendKvU32(list: *std.ArrayList(u8), allocator: std.mem.Allocator, k: []const u8, v: u32) !void {
    try appendStr(list, allocator, k);
    try appendU32(list, allocator, 4); // GGUF_TYPE_UINT32
    try appendU32(list, allocator, v);
}

const TinyTensorDesc = struct {
    name: []const u8,
    n_elems: usize,
    fill: f32,
};

fn buildTinySortformerGguf(allocator: std.mem.Allocator) ![]u8 {
    const d_model: usize = 32;
    const n_layers: usize = 2;
    const n_heads: usize = 2;
    const d_ff: usize = 64;
    const head_hidden: usize = 16;
    const num_speakers: usize = 4;
    const chunk_len: usize = 8;
    const spkcache_len: usize = 8;
    const subsampling_factor: usize = 2;
    const upsample_factor: usize = 2;
    const n_mels: usize = 8;
    const n_fft: usize = 16;
    const n_bins: usize = n_fft / 2 + 1;

    var descs = std.ArrayList(TinyTensorDesc).empty;
    defer descs.deinit(allocator);
    var owned_names = std.ArrayList([]u8).empty;
    defer {
        for (owned_names.items) |s| allocator.free(s);
        owned_names.deinit(allocator);
    }

    try descs.append(allocator, .{ .name = "preprocessor.fb", .n_elems = n_mels * n_bins, .fill = 0.01 });
    try descs.append(allocator, .{ .name = "learnable_sil_emb", .n_elems = d_model, .fill = 0.0 });
    try descs.append(allocator, .{ .name = "encoder.pre_encode.proj.weight", .n_elems = d_model * n_mels * subsampling_factor, .fill = 0.02 });
    try descs.append(allocator, .{ .name = "encoder.embed_norm.weight", .n_elems = d_model, .fill = 1.0 });
    try descs.append(allocator, .{ .name = "encoder.embed_norm.bias", .n_elems = d_model, .fill = 0.0 });

    for (0..n_layers) |i| {
        const specs = [_]struct { suffix: []const u8, n: usize, f: f32 }{
            .{ .suffix = "norm1.weight", .n = d_model, .f = 1.0 },
            .{ .suffix = "norm1.bias", .n = d_model, .f = 0.0 },
            .{ .suffix = "attn.w_qkv.weight", .n = 3 * d_model * d_model, .f = 0.01 },
            .{ .suffix = "attn.out_proj.weight", .n = d_model * d_model, .f = 0.01 },
            .{ .suffix = "attn.out_proj.bias", .n = d_model, .f = 0.0 },
            .{ .suffix = "norm2.weight", .n = d_model, .f = 1.0 },
            .{ .suffix = "norm2.bias", .n = d_model, .f = 0.0 },
            .{ .suffix = "ffn.net.0.weight", .n = d_ff * d_model, .f = 0.01 },
            .{ .suffix = "ffn.net.0.bias", .n = d_ff, .f = 0.0 },
            .{ .suffix = "ffn.net.3.weight", .n = d_model * d_ff, .f = 0.01 },
            .{ .suffix = "ffn.net.3.bias", .n = d_model, .f = 0.0 },
        };
        for (specs) |sp| {
            const name = try std.fmt.allocPrint(allocator, "encoder.layers.{d}.{s}", .{ i, sp.suffix });
            try owned_names.append(allocator, name);
            try descs.append(allocator, .{ .name = name, .n_elems = sp.n, .fill = sp.f });
        }
    }

    try descs.append(allocator, .{ .name = "encoder.final_norm.weight", .n_elems = d_model, .fill = 1.0 });
    try descs.append(allocator, .{ .name = "encoder.final_norm.bias", .n_elems = d_model, .fill = 0.0 });
    try descs.append(allocator, .{ .name = "encoder_proj.weight", .n_elems = head_hidden * d_model, .fill = 0.02 });
    try descs.append(allocator, .{ .name = "encoder_proj.bias", .n_elems = head_hidden, .fill = 0.0 });
    try descs.append(allocator, .{ .name = "subpixel_upsample.weight", .n_elems = upsample_factor * head_hidden * head_hidden * 3, .fill = 0.01 });
    try descs.append(allocator, .{ .name = "subpixel_upsample.bias", .n_elems = upsample_factor * head_hidden, .fill = 0.0 });
    try descs.append(allocator, .{ .name = "head.first_hidden_to_hidden.weight", .n_elems = head_hidden * head_hidden, .fill = 0.02 });
    try descs.append(allocator, .{ .name = "head.first_hidden_to_hidden.bias", .n_elems = head_hidden, .fill = 0.0 });
    try descs.append(allocator, .{ .name = "head.single_hidden_to_spks.weight", .n_elems = num_speakers * head_hidden, .fill = 0.02 });
    try descs.append(allocator, .{ .name = "head.single_hidden_to_spks.bias", .n_elems = num_speakers, .fill = 0.0 });

    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);

    try buf.appendSlice(allocator, "GGUF");
    try appendU32(&buf, allocator, 3);
    try appendU64(&buf, allocator, descs.items.len);
    try appendU64(&buf, allocator, 12); // n_kv

    try appendKvU32(&buf, allocator, "sortformer.encoder.d_model", d_model);
    try appendKvU32(&buf, allocator, "sortformer.encoder.n_layers", n_layers);
    try appendKvU32(&buf, allocator, "sortformer.encoder.n_heads", n_heads);
    try appendKvU32(&buf, allocator, "sortformer.encoder.d_ff", d_ff);
    try appendKvU32(&buf, allocator, "sortformer.head_hidden", head_hidden);
    try appendKvU32(&buf, allocator, "sortformer.num_speakers", num_speakers);
    try appendKvU32(&buf, allocator, "sortformer.streaming.chunk_len", chunk_len);
    try appendKvU32(&buf, allocator, "sortformer.streaming.spkcache_len", spkcache_len);
    try appendKvU32(&buf, allocator, "sortformer.encoder.subsampling_factor", subsampling_factor);
    try appendKvU32(&buf, allocator, "sortformer.upsample_factor", upsample_factor);
    try appendKvU32(&buf, allocator, "sortformer.preprocessor.n_mels", n_mels);
    try appendKvU32(&buf, allocator, "sortformer.preprocessor.n_fft", n_fft);

    // Tensor info table
    var offset: u64 = 0;
    for (descs.items) |desc| {
        try appendStr(&buf, allocator, desc.name);
        try appendU32(&buf, allocator, 1); // 1D flattened
        try appendU64(&buf, allocator, desc.n_elems);
        try appendU32(&buf, allocator, 0); // GGML_TYPE_F32
        try appendU64(&buf, allocator, offset);
        const bytes = @as(u64, desc.n_elems) * 4;
        offset = std.mem.alignForward(u64, offset + bytes, 32);
    }

    // Pad header to 32-byte alignment
    const aligned_hdr = std.mem.alignForward(usize, buf.items.len, 32);
    try buf.appendNTimes(allocator, 0, aligned_hdr - buf.items.len);

    // Tensor data
    for (descs.items) |desc| {
        for (0..desc.n_elems) |_| try appendF32(&buf, allocator, desc.fill);
        const aligned_cur = std.mem.alignForward(usize, buf.items.len, 32);
        try buf.appendNTimes(allocator, 0, aligned_cur - buf.items.len);
    }

    return try buf.toOwnedSlice(allocator);
}

test "NemotronDiarizer synthetic tiny-model end-to-end streaming" {
    const allocator = std.testing.allocator;
    const gguf_bytes = try buildTinySortformerGguf(allocator);
    defer allocator.free(gguf_bytes);

    var g = try GenericGguf.initFromBytes(allocator, gguf_bytes);
    defer g.deinit();

    var diar = try NemotronDiarizer.initFromGenericGguf(allocator, &g, 1);
    defer diar.deinit();

    const cases = [_]usize{ 0, 1, 4, 8, 9, 16 };
    for (cases) |n_sub| {
        const embs = try allocator.alloc(f32, n_sub * diar.cfg.d_model);
        defer allocator.free(embs);
        for (embs, 0..) |*v, idx| {
            v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.07) * 0.5;
        }

        var res = try diar.predictProbsFromEmbs(allocator, embs, n_sub, true);
        defer res.deinit(allocator);

        try std.testing.expectEqual(n_sub * diar.cfg.upsample_factor, res.n_frames);
        try std.testing.expectEqual(diar.cfg.num_speakers, res.num_speakers);
        for (res.probs_hires) |p| {
            try std.testing.expect(std.math.isFinite(p));
            try std.testing.expect(p >= 0.0 and p <= 1.0);
        }
    }
}

const TinyQ8TensorDesc = struct {
    name: []const u8,
    n_elems: usize,
    is_q8: bool,
    seed: usize,
    scale: f32,
    bias_offset: f32 = 0.0,
};

fn buildTinySortformerQ8_0Gguf(allocator: std.mem.Allocator) ![]u8 {
    const d_model: usize = 64;
    const n_layers: usize = 3;
    const n_heads: usize = 2;
    const d_ff: usize = 128;
    const head_hidden: usize = 32;
    const num_speakers: usize = 4;
    const chunk_len: usize = 12;
    const spkcache_len: usize = 12;
    const subsampling_factor: usize = 2;
    const upsample_factor: usize = 2;
    const n_mels: usize = 16;
    const n_fft: usize = 16;
    const n_bins: usize = n_fft / 2 + 1;

    var descs = std.ArrayList(TinyQ8TensorDesc).empty;
    defer descs.deinit(allocator);
    var owned_names = std.ArrayList([]u8).empty;
    defer {
        for (owned_names.items) |s| allocator.free(s);
        owned_names.deinit(allocator);
    }

    try descs.append(allocator, .{ .name = "preprocessor.fb", .n_elems = n_mels * n_bins, .is_q8 = false, .seed = 1, .scale = 0.02 });
    try descs.append(allocator, .{ .name = "learnable_sil_emb", .n_elems = d_model, .is_q8 = false, .seed = 2, .scale = 0.1 });
    try descs.append(allocator, .{ .name = "encoder.pre_encode.proj.weight", .n_elems = d_model * n_mels * subsampling_factor, .is_q8 = true, .seed = 3, .scale = 0.0004 });
    try descs.append(allocator, .{ .name = "encoder.embed_norm.weight", .n_elems = d_model, .is_q8 = false, .seed = 4, .scale = 0.1, .bias_offset = 1.0 });
    try descs.append(allocator, .{ .name = "encoder.embed_norm.bias", .n_elems = d_model, .is_q8 = false, .seed = 5, .scale = 0.05 });

    for (0..n_layers) |i| {
        const base_seed = 100 + i * 31;
        const specs = [_]struct { suffix: []const u8, n: usize, q8: bool, s: usize, sc: f32, off: f32 }{
            .{ .suffix = "norm1.weight", .n = d_model, .q8 = false, .s = base_seed + 1, .sc = 0.12, .off = 1.0 },
            .{ .suffix = "norm1.bias", .n = d_model, .q8 = false, .s = base_seed + 2, .sc = 0.05, .off = 0.0 },
            .{ .suffix = "attn.w_qkv.weight", .n = 3 * d_model * d_model, .q8 = true, .s = base_seed + 3, .sc = 0.00025, .off = 0.0 },
            .{ .suffix = "attn.out_proj.weight", .n = d_model * d_model, .q8 = true, .s = base_seed + 4, .sc = 0.00025, .off = 0.0 },
            .{ .suffix = "attn.out_proj.bias", .n = d_model, .q8 = false, .s = base_seed + 5, .sc = 0.05, .off = 0.0 },
            .{ .suffix = "norm2.weight", .n = d_model, .q8 = false, .s = base_seed + 6, .sc = 0.12, .off = 1.0 },
            .{ .suffix = "norm2.bias", .n = d_model, .q8 = false, .s = base_seed + 7, .sc = 0.05, .off = 0.0 },
            .{ .suffix = "ffn.net.0.weight", .n = d_ff * d_model, .q8 = true, .s = base_seed + 8, .sc = 0.00025, .off = 0.0 },
            .{ .suffix = "ffn.net.0.bias", .n = d_ff, .q8 = false, .s = base_seed + 9, .sc = 0.05, .off = 0.0 },
            .{ .suffix = "ffn.net.3.weight", .n = d_model * d_ff, .q8 = true, .s = base_seed + 10, .sc = 0.0002, .off = 0.0 },
            .{ .suffix = "ffn.net.3.bias", .n = d_model, .q8 = false, .s = base_seed + 11, .sc = 0.05, .off = 0.0 },
        };
        for (specs) |sp| {
            const name = try std.fmt.allocPrint(allocator, "encoder.layers.{d}.{s}", .{ i, sp.suffix });
            try owned_names.append(allocator, name);
            try descs.append(allocator, .{ .name = name, .n_elems = sp.n, .is_q8 = sp.q8, .seed = sp.s, .scale = sp.sc, .bias_offset = sp.off });
        }
    }

    try descs.append(allocator, .{ .name = "encoder.final_norm.weight", .n_elems = d_model, .is_q8 = false, .seed = 500, .scale = 0.1, .bias_offset = 1.0 });
    try descs.append(allocator, .{ .name = "encoder.final_norm.bias", .n_elems = d_model, .is_q8 = false, .seed = 501, .scale = 0.05 });
    try descs.append(allocator, .{ .name = "encoder_proj.weight", .n_elems = head_hidden * d_model, .is_q8 = true, .seed = 502, .scale = 0.0004 });
    try descs.append(allocator, .{ .name = "encoder_proj.bias", .n_elems = head_hidden, .is_q8 = false, .seed = 503, .scale = 0.05 });
    try descs.append(allocator, .{ .name = "subpixel_upsample.weight", .n_elems = upsample_factor * head_hidden * head_hidden * 3, .is_q8 = false, .seed = 504, .scale = 0.05 });
    try descs.append(allocator, .{ .name = "subpixel_upsample.bias", .n_elems = upsample_factor * head_hidden, .is_q8 = false, .seed = 505, .scale = 0.05 });
    try descs.append(allocator, .{ .name = "head.first_hidden_to_hidden.weight", .n_elems = head_hidden * head_hidden, .is_q8 = true, .seed = 506, .scale = 0.0005 });
    try descs.append(allocator, .{ .name = "head.first_hidden_to_hidden.bias", .n_elems = head_hidden, .is_q8 = false, .seed = 507, .scale = 0.05 });
    try descs.append(allocator, .{ .name = "head.single_hidden_to_spks.weight", .n_elems = num_speakers * head_hidden, .is_q8 = true, .seed = 508, .scale = 0.001 });
    try descs.append(allocator, .{ .name = "head.single_hidden_to_spks.bias", .n_elems = num_speakers, .is_q8 = false, .seed = 509, .scale = 0.4 });

    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);

    try buf.appendSlice(allocator, "GGUF");
    try appendU32(&buf, allocator, 3);
    try appendU64(&buf, allocator, descs.items.len);
    try appendU64(&buf, allocator, 12); // n_kv

    try appendKvU32(&buf, allocator, "sortformer.encoder.d_model", d_model);
    try appendKvU32(&buf, allocator, "sortformer.encoder.n_layers", n_layers);
    try appendKvU32(&buf, allocator, "sortformer.encoder.n_heads", n_heads);
    try appendKvU32(&buf, allocator, "sortformer.encoder.d_ff", d_ff);
    try appendKvU32(&buf, allocator, "sortformer.head_hidden", head_hidden);
    try appendKvU32(&buf, allocator, "sortformer.num_speakers", num_speakers);
    try appendKvU32(&buf, allocator, "sortformer.streaming.chunk_len", chunk_len);
    try appendKvU32(&buf, allocator, "sortformer.streaming.spkcache_len", spkcache_len);
    try appendKvU32(&buf, allocator, "sortformer.encoder.subsampling_factor", subsampling_factor);
    try appendKvU32(&buf, allocator, "sortformer.upsample_factor", upsample_factor);
    try appendKvU32(&buf, allocator, "sortformer.preprocessor.n_mels", n_mels);
    try appendKvU32(&buf, allocator, "sortformer.preprocessor.n_fft", n_fft);

    // Tensor info table
    var offset: u64 = 0;
    for (descs.items) |desc| {
        try appendStr(&buf, allocator, desc.name);
        try appendU32(&buf, allocator, 1); // 1D flattened
        try appendU64(&buf, allocator, desc.n_elems);
        try appendU32(&buf, allocator, if (desc.is_q8) 8 else 0); // GGML_TYPE_Q8_0 (8) or F32 (0)
        try appendU64(&buf, allocator, offset);
        const bytes: u64 = if (desc.is_q8)
            @as(u64, desc.n_elems / 32) * @sizeOf(BlockQ8_0)
        else
            @as(u64, desc.n_elems) * 4;
        offset = std.mem.alignForward(u64, offset + bytes, 32);
    }

    // Pad header to 32-byte alignment
    const aligned_hdr = std.mem.alignForward(usize, buf.items.len, 32);
    try buf.appendNTimes(allocator, 0, aligned_hdr - buf.items.len);

    // Tensor data
    for (descs.items) |desc| {
        if (desc.is_q8) {
            const n_blocks = desc.n_elems / 32;
            for (0..n_blocks) |b| {
                var blk: BlockQ8_0 = .{
                    .d = @floatCast(desc.scale * @as(f32, @floatFromInt(((desc.seed * 7 + b * 3) % 9) + 1))),
                    .qs = undefined,
                };
                for (0..32) |k| {
                    const v: i32 = @as(i32, @intCast((desc.seed * 19 + b * 29 + k * 13 + 7) % 241)) - 120;
                    blk.qs[k] = @intCast(v);
                }
                try buf.appendSlice(allocator, std.mem.asBytes(&blk));
            }
        } else {
            for (0..desc.n_elems) |k| {
                const raw: i32 = @as(i32, @intCast((desc.seed * 17 + k * 23 + 5) % 97)) - 48;
                const val = desc.bias_offset + (@as(f32, @floatFromInt(raw)) / 48.0) * desc.scale;
                try appendF32(&buf, allocator, val);
            }
        }
        const aligned_cur = std.mem.alignForward(usize, buf.items.len, 32);
        try buf.appendNTimes(allocator, 0, aligned_cur - buf.items.len);
    }

    return try buf.toOwnedSlice(allocator);
}

test "NemotronDiarizer Metal GPU vs CPU parity (1-pass Q8_0 encoder + streaming + segments)" {
    const allocator = std.testing.allocator;
    const gguf_bytes = try buildTinySortformerQ8_0Gguf(allocator);
    defer allocator.free(gguf_bytes);

    var g = try GenericGguf.initFromBytes(allocator, gguf_bytes);
    defer g.deinit();

    var diar = try NemotronDiarizer.initFromGenericGguf(allocator, &g, 1);
    defer diar.deinit();

    // All encoder layers are Q8_0 and head_dim=32 <= 256 -> GPU layer descriptors must be built.
    try std.testing.expect(diar.gpu_layers != null);

    // Test single-chunk (12 >= 8), streaming multi-chunk with AOSC (24 > chunk_len=12), and small fallback (4 < 8).
    for ([_]struct { n_sub: usize, streaming: bool }{
        .{ .n_sub = 12, .streaming = false },
        .{ .n_sub = 24, .streaming = true },
        .{ .n_sub = 4, .streaming = true },
    }) |tc| {
        const embs = try allocator.alloc(f32, tc.n_sub * diar.cfg.d_model);
        defer allocator.free(embs);
        for (embs, 0..) |*v, idx| {
            v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.13 + 0.3) * 0.8;
        }

        diar.force_cpu = true;
        var cpu_res = try diar.predictProbsFromEmbs(allocator, embs, tc.n_sub, tc.streaming);
        defer cpu_res.deinit(allocator);

        diar.force_cpu = false;
        var gpu_res = try diar.predictProbsFromEmbs(allocator, embs, tc.n_sub, tc.streaming);
        defer gpu_res.deinit(allocator);

        try std.testing.expectEqual(cpu_res.n_frames, gpu_res.n_frames);
        try std.testing.expectEqual(cpu_res.num_speakers, gpu_res.num_speakers);

        var dot_cg: f64 = 0.0;
        var norm_c: f64 = 0.0;
        var norm_g: f64 = 0.0;
        var max_abs_err: f32 = 0.0;
        for (cpu_res.probs_hires, gpu_res.probs_hires) |c, gv| {
            try std.testing.expect(std.math.isFinite(gv));
            try std.testing.expect(gv >= 0.0 and gv <= 1.0);
            const diff = @abs(c - gv);
            if (diff > max_abs_err) max_abs_err = diff;
            dot_cg += @as(f64, c) * @as(f64, gv);
            norm_c += @as(f64, c) * @as(f64, c);
            norm_g += @as(f64, gv) * @as(f64, gv);
        }
        const cos_sim = dot_cg / (@sqrt(norm_c * norm_g) + 1e-12);
        try std.testing.expect(cos_sim >= 0.999);
        try std.testing.expect(max_abs_err <= 1e-2);

        // Verify speaker segments match under hysteresis decoding
        const seg_opts = DiarOptions{
            .onset = 0.5,
            .offset = 0.5,
            .pad_onset = 0.0,
            .pad_offset = 0.0,
            .min_duration_on = 0.01,
            .min_duration_off = 0.02,
            .frame_duration_s = 0.01,
        };
        const cpu_segs = try probsToSegments(allocator, cpu_res.probs_hires, cpu_res.n_frames, cpu_res.num_speakers, seg_opts);
        defer allocator.free(cpu_segs);
        const gpu_segs = try probsToSegments(allocator, gpu_res.probs_hires, gpu_res.n_frames, gpu_res.num_speakers, seg_opts);
        defer allocator.free(gpu_segs);
        try std.testing.expectEqual(cpu_segs.len, gpu_segs.len);
        for (cpu_segs, gpu_segs) |cs, gs| {
            try std.testing.expectEqual(cs.speaker, gs.speaker);
            try std.testing.expectApproxEqAbs(cs.start_s, gs.start_s, 0.02);
            try std.testing.expectApproxEqAbs(cs.end_s, gs.end_s, 0.02);
        }
    }

    // Also verify standalone linearForward Q8_0 GPU path (>= 2M MACs) skips PackedAct4 & matches CPU
    {
        const n_tokens: usize = 32;
        const rows: usize = 256;
        const cols: usize = 256;
        const n_blocks = cols / 32;

        const w_blocks = try allocator.alloc(BlockQ8_0, rows * n_blocks);
        defer allocator.free(w_blocks);
        for (0..rows) |r| {
            for (0..n_blocks) |b| {
                var blk: BlockQ8_0 = .{
                    .d = @floatCast(0.0005 * @as(f32, @floatFromInt(((r * 5 + b * 3) % 7) + 1))),
                    .qs = undefined,
                };
                for (0..32) |k| {
                    const v: i32 = @as(i32, @intCast((r * 13 + b * 17 + k * 7) % 241)) - 120;
                    blk.qs[k] = @intCast(v);
                }
                w_blocks[r * n_blocks + b] = blk;
            }
        }
        const bias = try allocator.alloc(f32, rows);
        defer allocator.free(bias);
        for (bias, 0..) |*bv, r| bv.* = @as(f32, @floatFromInt(@as(i32, @intCast(r)) - 128)) * 0.01;

        const x_mat = try allocator.alloc(f32, n_tokens * cols);
        defer allocator.free(x_mat);
        for (x_mat, 0..) |*xv, i| xv.* = @sin(@as(f32, @floatFromInt(i)) * 0.05) * 0.5;

        const y_cpu = try allocator.alloc(f32, n_tokens * rows);
        defer allocator.free(y_cpu);
        const y_cpu_exact = try allocator.alloc(f32, n_tokens * rows);
        defer allocator.free(y_cpu_exact);
        const y_gpu = try allocator.alloc(f32, n_tokens * rows);
        defer allocator.free(y_gpu);

        const packed_buf = try allocator.alloc(kernels.PackedAct4, ((n_tokens + 3) / 4) * n_blocks);
        defer allocator.free(packed_buf);

        const wm = WeightMatrix{ .q8_0 = .{ .ptr = w_blocks.ptr, .rows = rows, .cols = cols } };
        linearForward(null, packed_buf, wm, bias, x_mat, y_cpu, n_tokens, false);
        linearForward(null, null, wm, bias, x_mat, y_cpu_exact, n_tokens, false);
        // Pass null x_packed_buf to prove GPU path requires zero PackedAct4 repacking.
        linearForward(null, null, wm, bias, x_mat, y_gpu, n_tokens, true);

        for ([_]struct { ref: []const f32, max_abs_tol: f32, min_cos: f64 }{
            .{ .ref = y_cpu_exact, .max_abs_tol = 1e-2, .min_cos = 0.99999 },
            .{ .ref = y_cpu, .max_abs_tol = 2e-2, .min_cos = 0.9999 },
        }) |chk| {
            var dot_cg: f64 = 0.0;
            var norm_c: f64 = 0.0;
            var norm_g: f64 = 0.0;
            var sum_sq_err: f64 = 0.0;
            var max_abs_err: f32 = 0.0;
            for (chk.ref, y_gpu) |c, gv| {
                const diff = @abs(c - gv);
                if (diff > max_abs_err) max_abs_err = diff;
                const d64 = @as(f64, c) - @as(f64, gv);
                sum_sq_err += d64 * d64;
                dot_cg += @as(f64, c) * @as(f64, gv);
                norm_c += @as(f64, c) * @as(f64, c);
                norm_g += @as(f64, gv) * @as(f64, gv);
            }
            const cos_sim = dot_cg / (@sqrt(norm_c * norm_g) + 1e-12);
            const nrmse = @sqrt(sum_sq_err / (norm_c + 1e-12));
            try std.testing.expect(cos_sim >= chk.min_cos);
            try std.testing.expect(nrmse < 5e-3);
            try std.testing.expect(max_abs_err <= chk.max_abs_tol);
        }
    }
}
