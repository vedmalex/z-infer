const std = @import("std");
const tts = @import("higgs_tts_v3.zig");
const conformer = @import("../core/conformer.zig");
const kernels = @import("../core/kernels.zig");

pub const SCHEMA_VERSION = "higgs-tts-analyze/v1";
pub const NUM_CODEBOOKS: usize = tts.NUM_CODEBOOKS;
pub const AUDIO_VOCAB_SIZE: usize = tts.AUDIO_VOCAB_SIZE;
pub const BOC_ID: u32 = tts.BOC_ID;
pub const EOC_ID: u32 = tts.EOC_ID;
pub const MAX_ACOUSTIC_CODE: u32 = tts.MAX_ACOUSTIC_CODE;
pub const GROUP_SIZE: usize = tts.DEFAULT_GROUP_SIZE;

pub const AnalyzeMode = enum {
    teacher_forcing,
    free,
    both,

    pub fn toString(self: AnalyzeMode) []const u8 {
        return switch (self) {
            .teacher_forcing => "teacher_forcing",
            .free => "free",
            .both => "both",
        };
    }

    pub fn fromString(s: []const u8) !AnalyzeMode {
        if (std.mem.eql(u8, s, "teacher_forcing")) return .teacher_forcing;
        if (std.mem.eql(u8, s, "free")) return .free;
        if (std.mem.eql(u8, s, "both")) return .both;
        return error.InvalidAnalyzeMode;
    }
};

pub const AnalyzeOptions = struct {
    mode: AnalyzeMode = .free,
    seed: u64 = 42,
    temperature: f32 = 0.0,
    top_k: usize = 50,
    max_frames: usize = 150,
    use_gpu: bool = false,
    voice_cache_path: ?[]const u8 = null,
    ref_text: ?[]const u8 = null,
    ref_codes: ?[]const [NUM_CODEBOOKS]u32 = null,
    teacher_codes: ?[]const [NUM_CODEBOOKS]u32 = null,
};

pub const ReportMeta = struct {
    schema: []const u8 = SCHEMA_VERSION,
    model_dir: []u8,
    bits_signature: []u8,
    mode: AnalyzeMode,
    seed: u64,
    temperature: f32,
    prefix_len: usize,
    n_frames: usize,
    eoc_step: ?usize,
};

pub const CodebookMetrics = struct {
    mean_nll: f64 = 0.0,
    top1_acc: f64 = 0.0,
    top5_acc: f64 = 0.0,
    mean_entropy: f64 = 0.0,
    eoc_margin_mean: f64 = 0.0,
};

pub const TemporalCosStats = struct {
    mean: f64 = 0.0,
    p10: f64 = 0.0,
    p50: f64 = 0.0,
    p90: f64 = 0.0,
};

pub const LayerMetrics = struct {
    attn_rel_delta: f64 = 0.0,
    mlp_rel_delta: f64 = 0.0,
    layer_cos_in_out: f64 = 0.0,
    mlp_temporal_cos: TemporalCosStats = .{},
    post_norm_temporal_cos: f64 = 0.0,
    ffn_channel_importance: []f32 = &.{},
};

pub const TfVsFreeDrift = struct {
    first_divergence_step: ?usize = null,
    per_codebook_match_rate: [NUM_CODEBOOKS]f64 = @splat(1.0),
    frame_diff: i64 = 0,
    eoc_diff: ?i64 = null,
};

pub const AnalyzeReport = struct {
    meta: ReportMeta,
    codebooks: [NUM_CODEBOOKS]CodebookMetrics,
    layers: []LayerMetrics,
    tf_vs_free_drift: ?TfVsFreeDrift = null,

    pub fn deinit(self: *AnalyzeReport, allocator: std.mem.Allocator) void {
        allocator.free(self.meta.model_dir);
        allocator.free(self.meta.bits_signature);
        for (self.layers) |l| {
            if (l.ffn_channel_importance.len > 0) {
                allocator.free(l.ffn_channel_importance);
            }
        }
        allocator.free(self.layers);
        self.* = undefined;
    }

    pub fn writeJson(self: *const AnalyzeReport, writer: anytype) !void {
        try writer.writeAll("{\n");

        // meta
        try writer.writeAll("  \"meta\": {\n");
        try writer.writeAll("    \"schema\": ");
        try writeJsonString(writer, self.meta.schema);
        try writer.writeAll(",\n    \"model_dir\": ");
        try writeJsonString(writer, self.meta.model_dir);
        try writer.writeAll(",\n    \"bits_signature\": ");
        try writeJsonString(writer, self.meta.bits_signature);
        try writer.writeAll(",\n    \"mode\": ");
        try writeJsonString(writer, self.meta.mode.toString());
        try writer.print(",\n    \"seed\": {d}", .{self.meta.seed});
        try writer.print(",\n    \"temperature\": {d:.6}", .{sanitizeFloat(@as(f64, self.meta.temperature))});
        try writer.print(",\n    \"prefix_len\": {d}", .{self.meta.prefix_len});
        try writer.print(",\n    \"n_frames\": {d}", .{self.meta.n_frames});
        if (self.meta.eoc_step) |eoc| {
            try writer.print(",\n    \"eoc_step\": {d}\n", .{eoc});
        } else {
            try writer.writeAll(",\n    \"eoc_step\": null\n");
        }
        try writer.writeAll("  },\n");

        // codebooks
        try writer.writeAll("  \"codebooks\": [\n");
        for (self.codebooks, 0..) |cb, idx| {
            try writer.print(
                "    {{\"mean_nll\": {d:.6}, \"top1_acc\": {d:.6}, \"top5_acc\": {d:.6}, \"mean_entropy\": {d:.6}, \"eoc_margin_mean\": {d:.6}}}",
                .{
                    sanitizeFloat(cb.mean_nll),
                    sanitizeFloat(cb.top1_acc),
                    sanitizeFloat(cb.top5_acc),
                    sanitizeFloat(cb.mean_entropy),
                    sanitizeFloat(cb.eoc_margin_mean),
                },
            );
            if (idx + 1 < NUM_CODEBOOKS) {
                try writer.writeAll(",\n");
            } else {
                try writer.writeAll("\n");
            }
        }
        try writer.writeAll("  ],\n");

        // layers
        try writer.writeAll("  \"layers\": [\n");
        for (self.layers, 0..) |layer, idx| {
            try writer.writeAll("    {\n");
            try writer.print("      \"attn_rel_delta\": {d:.6},\n", .{sanitizeFloat(layer.attn_rel_delta)});
            try writer.print("      \"mlp_rel_delta\": {d:.6},\n", .{sanitizeFloat(layer.mlp_rel_delta)});
            try writer.print("      \"layer_cos_in_out\": {d:.6},\n", .{sanitizeFloat(layer.layer_cos_in_out)});
            try writer.print(
                "      \"mlp_temporal_cos\": {{\"mean\": {d:.6}, \"p10\": {d:.6}, \"p50\": {d:.6}, \"p90\": {d:.6}}},\n",
                .{
                    sanitizeFloat(layer.mlp_temporal_cos.mean),
                    sanitizeFloat(layer.mlp_temporal_cos.p10),
                    sanitizeFloat(layer.mlp_temporal_cos.p50),
                    sanitizeFloat(layer.mlp_temporal_cos.p90),
                },
            );
            try writer.print("      \"post_norm_temporal_cos\": {d:.6},\n", .{sanitizeFloat(layer.post_norm_temporal_cos)});
            try writer.writeAll("      \"ffn_channel_importance\": [");
            for (layer.ffn_channel_importance, 0..) |val, g| {
                if (g > 0) try writer.writeAll(", ");
                try writer.print("{d:.6}", .{sanitizeFloat(@as(f64, val))});
            }
            try writer.writeAll("]\n    }");
            if (idx + 1 < self.layers.len) {
                try writer.writeAll(",\n");
            } else {
                try writer.writeAll("\n");
            }
        }
        try writer.writeAll("  ],\n");

        // tf_vs_free_drift
        if (self.tf_vs_free_drift) |drift| {
            try writer.writeAll("  \"tf_vs_free_drift\": {\n");
            if (drift.first_divergence_step) |step| {
                try writer.print("    \"first_divergence_step\": {d},\n", .{step});
            } else {
                try writer.writeAll("    \"first_divergence_step\": null,\n");
            }
            try writer.writeAll("    \"per_codebook_match_rate\": [");
            for (drift.per_codebook_match_rate, 0..) |rate, cb| {
                if (cb > 0) try writer.writeAll(", ");
                try writer.print("{d:.6}", .{sanitizeFloat(rate)});
            }
            try writer.writeAll("],\n");
            try writer.print("    \"frame_diff\": {d},\n", .{drift.frame_diff});
            if (drift.eoc_diff) |ed| {
                try writer.print("    \"eoc_diff\": {d}\n", .{ed});
            } else {
                try writer.writeAll("    \"eoc_diff\": null\n");
            }
            try writer.writeAll("  }\n");
        } else {
            try writer.writeAll("  \"tf_vs_free_drift\": null\n");
        }

        try writer.writeAll("}\n");
    }
};

fn sanitizeFloat(v: f64) f64 {
    if (!std.math.isFinite(v)) return 0.0;
    return v;
}

fn writeJsonString(writer: anytype, s: []const u8) !void {
    try writer.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try writer.print("\\u{x:0>4}", .{c});
                } else {
                    try writer.writeByte(c);
                }
            },
        }
    }
    try writer.writeByte('"');
}

/// Linear interpolation quantile R type 7 on a sorted ascending slice.
pub fn quantileR7(sorted: []const f64, p: f64) f64 {
    if (sorted.len == 0) return 0.0;
    if (sorted.len == 1) return sorted[0];
    const clamped_p = std.math.clamp(p, 0.0, 1.0);
    const pos = @as(f64, @floatFromInt(sorted.len - 1)) * clamped_p;
    const lo: usize = @intFromFloat(@floor(pos));
    const hi: usize = @min(lo + 1, sorted.len - 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

fn l2Norm(x: []const f32) f64 {
    var sum: f64 = 0.0;
    for (x) |v| {
        const d: f64 = v;
        sum += d * d;
    }
    return @sqrt(sum);
}

fn cosineSimF64(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const ad: f64 = av;
        const bd: f64 = bv;
        dot += ad * bd;
        na += ad * ad;
        nb += bd * bd;
    }
    const denom = @sqrt(na * nb);
    if (denom == 0.0 or !std.math.isFinite(denom)) return 0.0;
    return std.math.clamp(dot / denom, -1.0, 1.0);
}

const LayerAccum = struct {
    attn_rel_delta_sum: f64 = 0.0,
    mlp_rel_delta_sum: f64 = 0.0,
    cos_in_out_sum: f64 = 0.0,
    step_count: usize = 0,

    post_norm_temp_cos_sum: f64 = 0.0,
    temp_count: usize = 0,

    has_prev: bool = false,
    prev_mlp_out: []f32,
    prev_post_ln: []f32,
    mlp_temp_cos_vals: std.ArrayList(f64) = .empty,

    ffn_group_sum_sq: []f64,
    ffn_group_count: usize = 0,
};

const CodebookAccum = struct {
    nll_sum: f64 = 0.0,
    top1_hits: usize = 0,
    top5_hits: usize = 0,
    entropy_sum: f64 = 0.0,
    eoc_margin_sum: f64 = 0.0,
    active_count: usize = 0,
};

/// Stateful telemetry collector attached to `HiggsTtsV3.ForwardObserver`.
pub const AnalyzeCollector = struct {
    allocator: std.mem.Allocator,
    hidden_size: usize,
    intermediate_size: usize,
    n_groups: usize,
    prefix_len: usize = 0,
    eoc_step: ?usize = null,

    tmp_h_in: []f32,
    last_logits: []f32,
    layers: []LayerAccum,
    codebooks: [NUM_CODEBOOKS]CodebookAccum = @splat(.{}),

    teacher_codes: ?[]const [NUM_CODEBOOKS]u32 = null,
    recorded_codes: std.ArrayList([NUM_CODEBOOKS]u32) = .empty,
    oom: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        n_layers: usize,
        hidden_size: usize,
        intermediate_size: usize,
        teacher_codes: ?[]const [NUM_CODEBOOKS]u32,
    ) !AnalyzeCollector {
        const n_groups = intermediate_size / GROUP_SIZE;
        const tmp_h_in = try allocator.alloc(f32, hidden_size);
        errdefer allocator.free(tmp_h_in);

        const last_logits = try allocator.alloc(f32, NUM_CODEBOOKS * AUDIO_VOCAB_SIZE);
        errdefer allocator.free(last_logits);
        @memset(last_logits, 0.0);

        const layers = try allocator.alloc(LayerAccum, n_layers);
        var initialized: usize = 0;
        errdefer {
            for (0..initialized) |i| {
                allocator.free(layers[i].prev_mlp_out);
                allocator.free(layers[i].prev_post_ln);
                allocator.free(layers[i].ffn_group_sum_sq);
                layers[i].mlp_temp_cos_vals.deinit(allocator);
            }
            allocator.free(layers);
        }

        for (0..n_layers) |i| {
            const prev_mlp = try allocator.alloc(f32, hidden_size);
            errdefer allocator.free(prev_mlp);
            const prev_ln = try allocator.alloc(f32, hidden_size);
            errdefer allocator.free(prev_ln);
            const ffn_sq = try allocator.alloc(f64, n_groups);
            errdefer allocator.free(ffn_sq);
            @memset(ffn_sq, 0.0);

            layers[i] = .{
                .prev_mlp_out = prev_mlp,
                .prev_post_ln = prev_ln,
                .ffn_group_sum_sq = ffn_sq,
            };
            initialized += 1;
        }

        return .{
            .allocator = allocator,
            .hidden_size = hidden_size,
            .intermediate_size = intermediate_size,
            .n_groups = n_groups,
            .tmp_h_in = tmp_h_in,
            .last_logits = last_logits,
            .layers = layers,
            .teacher_codes = teacher_codes,
        };
    }

    pub fn deinit(self: *AnalyzeCollector) void {
        self.recorded_codes.deinit(self.allocator);
        for (self.layers) |*l| {
            self.allocator.free(l.prev_mlp_out);
            self.allocator.free(l.prev_post_ln);
            self.allocator.free(l.ffn_group_sum_sq);
            l.mlp_temp_cos_vals.deinit(self.allocator);
        }
        self.allocator.free(self.layers);
        self.allocator.free(self.last_logits);
        self.allocator.free(self.tmp_h_in);
    }

    pub fn observer(self: *AnalyzeCollector) tts.ForwardObserver {
        return .{
            .ctx = self,
            .on_prompt_ready = onPromptReady,
            .on_layer_attn = onLayerAttn,
            .on_layer_mlp = onLayerMlp,
            .on_layer_out = onLayerOut,
            .on_step_logits = onStepLogits,
            .inject_codes = if (self.teacher_codes != null) injectCodes else null,
            .on_step_codes = onStepCodes,
            .skip_dac = true,
        };
    }

    fn onPromptReady(ctx: *anyopaque, prefix_len: usize, _: usize) void {
        const self: *AnalyzeCollector = @ptrCast(@alignCast(ctx));
        self.prefix_len = prefix_len;
    }

    fn onLayerAttn(ctx: *anyopaque, layer_idx: usize, h_in: []const f32, delta_attn: []const f32) void {
        const self: *AnalyzeCollector = @ptrCast(@alignCast(ctx));
        if (layer_idx >= self.layers.len) return;
        @memcpy(self.tmp_h_in, h_in);
        const norm_in = l2Norm(h_in);
        const norm_da = l2Norm(delta_attn);
        self.layers[layer_idx].attn_rel_delta_sum += norm_da / (norm_in + 1e-8);
    }

    fn onLayerMlp(
        ctx: *anyopaque,
        layer_idx: usize,
        h_mid: []const f32,
        x_post_ln: []const f32,
        ffn_act: []const f32,
        delta_mlp: []const f32,
    ) void {
        const self: *AnalyzeCollector = @ptrCast(@alignCast(ctx));
        if (layer_idx >= self.layers.len) return;
        const l = &self.layers[layer_idx];

        const norm_mid = l2Norm(h_mid);
        const norm_dm = l2Norm(delta_mlp);
        l.mlp_rel_delta_sum += norm_dm / (norm_mid + 1e-8);

        if (l.has_prev) {
            const mlp_cos = cosineSimF64(delta_mlp, l.prev_mlp_out);
            const ln_cos = cosineSimF64(x_post_ln, l.prev_post_ln);
            l.mlp_temp_cos_vals.append(self.allocator, mlp_cos) catch {
                self.oom = true;
            };
            l.post_norm_temp_cos_sum += ln_cos;
            l.temp_count += 1;
        }
        @memcpy(l.prev_mlp_out, delta_mlp);
        @memcpy(l.prev_post_ln, x_post_ln);
        l.has_prev = true;

        // Per-64-group rms(silu(gate) * up)
        const n_groups = @min(l.ffn_group_sum_sq.len, ffn_act.len / GROUP_SIZE);
        for (0..n_groups) |g| {
            const base = g * GROUP_SIZE;
            var sq: f64 = 0.0;
            for (0..GROUP_SIZE) |k| {
                const v: f64 = ffn_act[base + k];
                sq += v * v;
            }
            l.ffn_group_sum_sq[g] += sq;
        }
        l.ffn_group_count += 1;
    }

    fn onLayerOut(ctx: *anyopaque, layer_idx: usize, h_out: []const f32) void {
        const self: *AnalyzeCollector = @ptrCast(@alignCast(ctx));
        if (layer_idx >= self.layers.len) return;
        const l = &self.layers[layer_idx];
        l.cos_in_out_sum += cosineSimF64(self.tmp_h_in, h_out);
        l.step_count += 1;
    }

    fn onStepLogits(
        ctx: *anyopaque,
        _: usize,
        logits: []const f32,
        _: bool,
        _: usize,
    ) void {
        const self: *AnalyzeCollector = @ptrCast(@alignCast(ctx));
        @memcpy(self.last_logits, logits[0..self.last_logits.len]);
    }

    fn injectCodes(
        ctx: *anyopaque,
        step: usize,
        _: [NUM_CODEBOOKS]u32,
    ) ?[NUM_CODEBOOKS]u32 {
        const self: *AnalyzeCollector = @ptrCast(@alignCast(ctx));
        const tc = self.teacher_codes orelse return null;
        if (step >= tc.len) return null;
        return tc[step];
    }

    fn onStepCodes(
        ctx: *anyopaque,
        step: usize,
        codes: [NUM_CODEBOOKS]u32,
        _: bool,
    ) void {
        const self: *AnalyzeCollector = @ptrCast(@alignCast(ctx));
        self.recorded_codes.append(self.allocator, codes) catch {
            self.oom = true;
        };

        if (self.eoc_step == null and codes[0] == EOC_ID) {
            self.eoc_step = step;
        }

        for (0..NUM_CODEBOOKS) |cb| {
            const target = codes[cb];
            // Inactive delay-pattern padding or EOC on cb > 0
            if (target == BOC_ID) continue;
            if (cb > 0 and target == EOC_ID) continue;
            if (target >= AUDIO_VOCAB_SIZE) continue;

            const cb_logits = self.last_logits[cb * AUDIO_VOCAB_SIZE ..][0..AUDIO_VOCAB_SIZE];
            const allow_eoc = (cb == 0);

            // Compute max over valid tokens
            var max_v: f64 = -std.math.inf(f64);
            var max_acoustic: f64 = -std.math.inf(f64);
            for (0..AUDIO_VOCAB_SIZE) |tok| {
                if (tok == BOC_ID) continue;
                if (tok == EOC_ID and !allow_eoc) continue;
                const v: f64 = cb_logits[tok];
                if (!std.math.isFinite(v)) continue;
                if (v > max_v) max_v = v;
                if (tok <= MAX_ACOUSTIC_CODE and v > max_acoustic) max_acoustic = v;
            }
            if (!std.math.isFinite(max_v)) continue;

            // Softmax partition and entropy
            var sum_exp: f64 = 0.0;
            for (0..AUDIO_VOCAB_SIZE) |tok| {
                if (tok == BOC_ID) continue;
                if (tok == EOC_ID and !allow_eoc) continue;
                const v: f64 = cb_logits[tok];
                if (!std.math.isFinite(v)) continue;
                sum_exp += @exp(v - max_v);
            }
            if (sum_exp <= 0.0 or !std.math.isFinite(sum_exp)) continue;
            const log_z = max_v + @log(sum_exp);

            var entropy: f64 = 0.0;
            var strictly_greater: usize = 0;
            const target_v: f64 = cb_logits[target];
            for (0..AUDIO_VOCAB_SIZE) |tok| {
                if (tok == BOC_ID) continue;
                if (tok == EOC_ID and !allow_eoc) continue;
                const v: f64 = cb_logits[tok];
                if (!std.math.isFinite(v)) continue;
                const log_p = v - log_z;
                const p = @exp(log_p);
                if (p > 0.0) entropy -= p * log_p;
                if (v > target_v) strictly_greater += 1;
            }

            const nll = -(target_v - log_z);
            var acc = &self.codebooks[cb];
            acc.nll_sum += nll;
            if (strictly_greater == 0) acc.top1_hits += 1;
            if (strictly_greater < 5) acc.top5_hits += 1;
            acc.entropy_sum += entropy;
            if (cb == 0 and std.math.isFinite(max_acoustic)) {
                const eoc_v: f64 = cb_logits[EOC_ID];
                if (std.math.isFinite(eoc_v)) {
                    acc.eoc_margin_sum += (eoc_v - max_acoustic);
                }
            }
            acc.active_count += 1;
        }
    }

    pub fn finalizeLayers(self: *AnalyzeCollector, allocator: std.mem.Allocator) ![]LayerMetrics {
        if (self.oom) return error.OutOfMemory;
        const out = try allocator.alloc(LayerMetrics, self.layers.len);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| allocator.free(out[i].ffn_channel_importance);
            allocator.free(out);
        }

        for (self.layers, 0..) |*l, i| {
            const denom_steps: f64 = if (l.step_count > 0) @floatFromInt(l.step_count) else 1.0;
            const denom_temp: f64 = if (l.temp_count > 0) @floatFromInt(l.temp_count) else 1.0;

            var temp_stats: TemporalCosStats = .{};
            if (l.mlp_temp_cos_vals.items.len > 0) {
                var sum: f64 = 0.0;
                for (l.mlp_temp_cos_vals.items) |v| sum += v;
                temp_stats.mean = sum / @as(f64, @floatFromInt(l.mlp_temp_cos_vals.items.len));

                const sorted = try allocator.dupe(f64, l.mlp_temp_cos_vals.items);
                defer allocator.free(sorted);
                std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
                temp_stats.p10 = quantileR7(sorted, 0.10);
                temp_stats.p50 = quantileR7(sorted, 0.50);
                temp_stats.p90 = quantileR7(sorted, 0.90);
            }

            const imp = try allocator.alloc(f32, l.ffn_group_sum_sq.len);
            const elem_count: f64 = @floatFromInt(@max(@as(usize, 1), l.ffn_group_count * GROUP_SIZE));
            for (l.ffn_group_sum_sq, 0..) |sq, g| {
                imp[g] = @floatCast(@sqrt(sq / elem_count));
            }

            out[i] = .{
                .attn_rel_delta = if (l.step_count > 0) l.attn_rel_delta_sum / denom_steps else 0.0,
                .mlp_rel_delta = if (l.step_count > 0) l.mlp_rel_delta_sum / denom_steps else 0.0,
                .layer_cos_in_out = if (l.step_count > 0) l.cos_in_out_sum / denom_steps else 0.0,
                .mlp_temporal_cos = temp_stats,
                .post_norm_temporal_cos = if (l.temp_count > 0) l.post_norm_temp_cos_sum / denom_temp else 0.0,
                .ffn_channel_importance = imp,
            };
            built += 1;
        }
        return out;
    }

    pub fn finalizeCodebooks(self: *const AnalyzeCollector) [NUM_CODEBOOKS]CodebookMetrics {
        var out: [NUM_CODEBOOKS]CodebookMetrics = @splat(.{});
        for (self.codebooks, 0..) |acc, cb| {
            if (acc.active_count == 0) continue;
            const n: f64 = @floatFromInt(acc.active_count);
            out[cb] = .{
                .mean_nll = acc.nll_sum / n,
                .top1_acc = @as(f64, @floatFromInt(acc.top1_hits)) / n,
                .top5_acc = @as(f64, @floatFromInt(acc.top5_hits)) / n,
                .mean_entropy = acc.entropy_sum / n,
                .eoc_margin_mean = if (cb == 0) acc.eoc_margin_sum / n else 0.0,
            };
        }
        return out;
    }
};

pub fn computeDrift(
    tf_codes: []const [NUM_CODEBOOKS]u32,
    tf_n_frames: usize,
    tf_eoc_step: ?usize,
    free_codes: []const [NUM_CODEBOOKS]u32,
    free_n_frames: usize,
    free_eoc_step: ?usize,
) TfVsFreeDrift {
    const min_len = @min(tf_codes.len, free_codes.len);
    const max_len = @max(tf_codes.len, free_codes.len);

    var first_div: ?usize = null;
    var matches: [NUM_CODEBOOKS]usize = @splat(0);

    for (0..min_len) |t| {
        for (0..NUM_CODEBOOKS) |cb| {
            if (tf_codes[t][cb] == free_codes[t][cb]) {
                matches[cb] += 1;
            } else if (first_div == null) {
                first_div = t;
            }
        }
    }
    if (first_div == null and tf_codes.len != free_codes.len) {
        first_div = min_len;
    }

    var rates: [NUM_CODEBOOKS]f64 = @splat(1.0);
    if (max_len > 0) {
        const denom: f64 = @floatFromInt(max_len);
        for (0..NUM_CODEBOOKS) |cb| {
            rates[cb] = @as(f64, @floatFromInt(matches[cb])) / denom;
        }
    }

    const frame_diff: i64 = @as(i64, @intCast(free_n_frames)) - @as(i64, @intCast(tf_n_frames));
    const eoc_diff: ?i64 = if (tf_eoc_step != null and free_eoc_step != null)
        @as(i64, @intCast(free_eoc_step.?)) - @as(i64, @intCast(tf_eoc_step.?))
    else
        null;

    return .{
        .first_divergence_step = first_div,
        .per_codebook_match_rate = rates,
        .frame_diff = frame_diff,
        .eoc_diff = eoc_diff,
    };
}

pub fn formatBitsSignature(allocator: std.mem.Allocator, layers: []const tts.TransformerLayer) ![]u8 {
    if (layers.len == 0) return allocator.dupe(u8, "empty");
    const q0 = layers[0].q_proj.bits;
    const g0 = layers[0].gate_proj.bits;
    const mid = if (layers.len > 4) layers[4].gate_proj.bits else g0;
    return std.fmt.allocPrint(allocator, "q{d}-g{d}-mid{d}-L{d}", .{ q0, g0, mid, layers.len });
}

pub fn analyze(
    allocator: std.mem.Allocator,
    model: *tts.HiggsTtsV3,
    model_dir: []const u8,
    text: []const u8,
    opts: AnalyzeOptions,
) !AnalyzeReport {
    if ((opts.mode == .teacher_forcing or opts.mode == .both) and opts.teacher_codes == null) {
        return error.MissingTeacherCodes;
    }

    const synth_opts: tts.SynthesizeOptions = .{
        .max_frames = opts.max_frames,
        .temperature = opts.temperature,
        .top_k = opts.top_k,
        .seed = opts.seed,
        .ref_text = opts.ref_text,
        .ref_codes = opts.ref_codes,
        .voice_cache_path = opts.voice_cache_path,
        .use_gpu = opts.use_gpu,
    };

    const primary_tc = if (opts.mode == .free) null else opts.teacher_codes;
    var collector = try AnalyzeCollector.init(
        allocator,
        model.layers.len,
        model.config.hidden_size,
        model.config.intermediate_size,
        primary_tc,
    );
    defer collector.deinit();

    var obs = collector.observer();
    var res = try model.synthesizeWithObserver(allocator, text, synth_opts, &obs);
    defer res.deinit(allocator);
    if (collector.oom) return error.OutOfMemory;

    var drift: ?TfVsFreeDrift = null;
    if (opts.mode == .both) {
        var free_collector = try AnalyzeCollector.init(
            allocator,
            model.layers.len,
            model.config.hidden_size,
            model.config.intermediate_size,
            null,
        );
        defer free_collector.deinit();

        var free_obs = free_collector.observer();
        var free_res = try model.synthesizeWithObserver(allocator, text, synth_opts, &free_obs);
        defer free_res.deinit(allocator);
        if (free_collector.oom) return error.OutOfMemory;

        drift = computeDrift(
            collector.recorded_codes.items,
            res.n_frames,
            collector.eoc_step,
            free_collector.recorded_codes.items,
            free_res.n_frames,
            free_collector.eoc_step,
        );
    }

    const model_dir_copy = try allocator.dupe(u8, model_dir);
    errdefer allocator.free(model_dir_copy);
    const bits_sig = try formatBitsSignature(allocator, model.layers);
    errdefer allocator.free(bits_sig);
    const layers = try collector.finalizeLayers(allocator);
    errdefer {
        for (layers) |l| allocator.free(l.ffn_channel_importance);
        allocator.free(layers);
    }

    return .{
        .meta = .{
            .schema = SCHEMA_VERSION,
            .model_dir = model_dir_copy,
            .bits_signature = bits_sig,
            .mode = opts.mode,
            .seed = opts.seed,
            .temperature = opts.temperature,
            .prefix_len = collector.prefix_len,
            .n_frames = res.n_frames,
            .eoc_step = collector.eoc_step,
        },
        .codebooks = collector.finalizeCodebooks(),
        .layers = layers,
        .tf_vs_free_drift = drift,
    };
}

// ---------------------------------------------------------------------------
// Synthetic 2L Unit Tests (Schema, Determinism, Zero Leaks)
// ---------------------------------------------------------------------------

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate(bits >> 16);
}

const SyntheticLinear = struct {
    weights: []u32,
    scales: []u16,
    biases: []u16,
    lin: tts.MlxAffineLinear,

    fn init(allocator: std.mem.Allocator, rows: usize, cols: usize, seed: u64) !SyntheticLinear {
        const packed_cols = cols / 4; // 8-bit MLX affine
        const n_groups = cols / GROUP_SIZE;
        const weights = try allocator.alloc(u32, rows * packed_cols);
        errdefer allocator.free(weights);
        const scales = try allocator.alloc(u16, rows * n_groups);
        errdefer allocator.free(scales);
        const biases = try allocator.alloc(u16, rows * n_groups);
        errdefer allocator.free(biases);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (weights) |*w| w.* = rng.int(u32);
        for (scales) |*s| s.* = f32ToBf16(0.002);
        for (biases) |*b| b.* = f32ToBf16(-0.256);

        return .{
            .weights = weights,
            .scales = scales,
            .biases = biases,
            .lin = .{
                .weight_u32 = weights.ptr,
                .scales_bf16 = scales.ptr,
                .biases_bf16 = biases.ptr,
                .rows = rows,
                .cols = cols,
                .bits = 8,
                .group_size = GROUP_SIZE,
            },
        };
    }

    fn deinit(self: *SyntheticLinear, allocator: std.mem.Allocator) void {
        allocator.free(self.weights);
        allocator.free(self.scales);
        allocator.free(self.biases);
    }
};

fn runSynthetic2L(allocator: std.mem.Allocator, seed: u64) !AnalyzeReport {
    const cfg: tts.HiggsV3Config = .{
        .n_layers = 2,
        .hidden_size = 64,
        .intermediate_size = 128,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 32,
        .group_size = GROUP_SIZE,
    };

    var q0 = try SyntheticLinear.init(allocator, 64, 64, seed + 1);
    defer q0.deinit(allocator);
    var k0 = try SyntheticLinear.init(allocator, 64, 64, seed + 2);
    defer k0.deinit(allocator);
    var v0 = try SyntheticLinear.init(allocator, 64, 64, seed + 3);
    defer v0.deinit(allocator);
    var o0 = try SyntheticLinear.init(allocator, 64, 64, seed + 4);
    defer o0.deinit(allocator);
    var gate0 = try SyntheticLinear.init(allocator, 128, 64, seed + 5);
    defer gate0.deinit(allocator);
    var up0 = try SyntheticLinear.init(allocator, 128, 64, seed + 6);
    defer up0.deinit(allocator);
    var down0 = try SyntheticLinear.init(allocator, 64, 128, seed + 7);
    defer down0.deinit(allocator);

    var q1 = try SyntheticLinear.init(allocator, 64, 64, seed + 11);
    defer q1.deinit(allocator);
    var k1 = try SyntheticLinear.init(allocator, 64, 64, seed + 12);
    defer k1.deinit(allocator);
    var v1 = try SyntheticLinear.init(allocator, 64, 64, seed + 13);
    defer v1.deinit(allocator);
    var o1 = try SyntheticLinear.init(allocator, 64, 64, seed + 14);
    defer o1.deinit(allocator);
    var gate1 = try SyntheticLinear.init(allocator, 128, 64, seed + 15);
    defer gate1.deinit(allocator);
    var up1 = try SyntheticLinear.init(allocator, 128, 64, seed + 16);
    defer up1.deinit(allocator);
    var down1 = try SyntheticLinear.init(allocator, 64, 128, seed + 17);
    defer down1.deinit(allocator);

    const ones64 = try allocator.alloc(f32, 64);
    defer allocator.free(ones64);
    @memset(ones64, 1.0);
    const ones32 = try allocator.alloc(f32, 32);
    defer allocator.free(ones32);
    @memset(ones32, 1.0);

    var layers = [2]tts.TransformerLayer{
        .{
            .input_layernorm = ones64,
            .post_attention_layernorm = ones64,
            .q_norm = ones32,
            .k_norm = ones32,
            .q_proj = q0.lin,
            .k_proj = k0.lin,
            .v_proj = v0.lin,
            .o_proj = o0.lin,
            .gate_proj = gate0.lin,
            .up_proj = up0.lin,
            .down_proj = down0.lin,
            .intermediate_size = gate0.lin.rows,
        },
        .{
            .input_layernorm = ones64,
            .post_attention_layernorm = ones64,
            .q_norm = ones32,
            .k_norm = ones32,
            .q_proj = q1.lin,
            .k_proj = k1.lin,
            .v_proj = v1.lin,
            .o_proj = o1.lin,
            .gate_proj = gate1.lin,
            .up_proj = up1.lin,
            .down_proj = down1.lin,
            .intermediate_size = gate1.lin.rows,
        },
    };

    var pool: kernels.ThreadPool = undefined;
    try pool.init(std.testing.io, 1);
    defer pool.deinit();

    var model: tts.HiggsTtsV3 = undefined;
    model.config = cfg;
    model.layers = &layers;
    model.pool = &pool;

    const max_seq: usize = 8;
    var rope = try conformer.RopeTable.init(allocator, max_seq, cfg.head_dim, cfg.rope_theta);
    defer rope.deinit(allocator);

    var kv = try tts.KvCache.init(allocator, cfg, max_seq);
    defer kv.deinit(allocator);

    var scratch = try tts.ScratchBuffers.init(allocator, cfg, max_seq);
    defer scratch.deinit(allocator);

    const teacher_codes = [_][NUM_CODEBOOKS]u32{
        .{ 10, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID },
        .{ 20, 11, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID },
        .{ 30, 21, 12, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID },
        .{ EOC_ID, 31, 22, 13, BOC_ID, BOC_ID, BOC_ID, BOC_ID },
    };

    var collector = try AnalyzeCollector.init(allocator, cfg.n_layers, cfg.hidden_size, cfg.intermediate_size, &teacher_codes);
    defer collector.deinit();
    var obs = collector.observer();

    if (obs.on_prompt_ready) |cb| cb(obs.ctx, 2, 4);

    // Deterministic synthetic logits
    const synth_logits = try allocator.alloc(f32, NUM_CODEBOOKS * AUDIO_VOCAB_SIZE);
    defer allocator.free(synth_logits);

    for (0..teacher_codes.len) |step| {
        for (0..cfg.hidden_size) |i| {
            scratch.hidden[i] = @sin(@as(f32, @floatFromInt(step * 17 + i)) * 0.13);
        }
        model.forwardStepObserved(step, &rope, &kv, &scratch, &obs);

        for (0..NUM_CODEBOOKS) |cb| {
            const base = cb * AUDIO_VOCAB_SIZE;
            for (0..AUDIO_VOCAB_SIZE) |tok| {
                synth_logits[base + tok] = @cos(@as(f32, @floatFromInt(step * 31 + cb * 7 + tok)) * 0.05);
            }
            // Boost target slightly to keep metrics non-trivial
            const tgt = teacher_codes[step][cb];
            if (tgt < AUDIO_VOCAB_SIZE) synth_logits[base + tgt] += 2.0;
        }
        if (obs.on_step_logits) |cb| cb(obs.ctx, step, synth_logits, false, 0);
        const injected = obs.inject_codes.?(obs.ctx, step, teacher_codes[step]).?;
        if (obs.on_step_codes) |cb| cb(obs.ctx, step, injected, false);
    }

    const free_codes = [_][NUM_CODEBOOKS]u32{
        .{ 10, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID },
        .{ 99, 11, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID },
        .{ 30, 21, 12, BOC_ID, BOC_ID, BOC_ID, BOC_ID, BOC_ID },
        .{ EOC_ID, 31, 22, 13, BOC_ID, BOC_ID, BOC_ID, BOC_ID },
    };

    const drift = computeDrift(&teacher_codes, 1, collector.eoc_step, &free_codes, 1, 3);
    const report_layers = try collector.finalizeLayers(allocator);
    errdefer {
        for (report_layers) |l| allocator.free(l.ffn_channel_importance);
        allocator.free(report_layers);
    }

    return .{
        .meta = .{
            .schema = SCHEMA_VERSION,
            .model_dir = try allocator.dupe(u8, "synthetic/2L"),
            .bits_signature = try formatBitsSignature(allocator, &layers),
            .mode = .both,
            .seed = seed,
            .temperature = 0.0,
            .prefix_len = collector.prefix_len,
            .n_frames = 1,
            .eoc_step = collector.eoc_step,
        },
        .codebooks = collector.finalizeCodebooks(),
        .layers = report_layers,
        .tf_vs_free_drift = drift,
    };
}

test "higgs_tts_analyze: quantileR7 matches R type 7 definition" {
    const vals = [_]f64{ 0.90, 0.91, 0.92, 0.93, 1.00 };
    try std.testing.expectApproxEqAbs(@as(f64, 0.904), quantileR7(&vals, 0.10), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.91), quantileR7(&vals, 0.25), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.92), quantileR7(&vals, 0.50), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.93), quantileR7(&vals, 0.75), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.972), quantileR7(&vals, 0.90), 1e-9);
}

test "higgs_tts_analyze: 2L synthetic schema, determinism, finite floats, zero leaks" {
    const allocator = std.testing.allocator;

    var r1 = try runSynthetic2L(allocator, 42);
    defer r1.deinit(allocator);
    var r2 = try runSynthetic2L(allocator, 42);
    defer r2.deinit(allocator);

    // Discrete fields exact match
    try std.testing.expectEqualStrings(SCHEMA_VERSION, r1.meta.schema);
    try std.testing.expectEqualStrings(r1.meta.bits_signature, r2.meta.bits_signature);
    try std.testing.expectEqual(r1.meta.mode, r2.meta.mode);
    try std.testing.expectEqual(r1.meta.seed, r2.meta.seed);
    try std.testing.expectEqual(r1.meta.prefix_len, r2.meta.prefix_len);
    try std.testing.expectEqual(r1.meta.n_frames, r2.meta.n_frames);
    try std.testing.expectEqual(r1.meta.eoc_step, r2.meta.eoc_step);
    try std.testing.expectEqual(@as(?usize, 3), r1.meta.eoc_step);

    // Codebooks: finite & abs diff <= 1e-5
    for (0..NUM_CODEBOOKS) |cb| {
        const a = r1.codebooks[cb];
        const b = r2.codebooks[cb];
        try std.testing.expect(std.math.isFinite(a.mean_nll));
        try std.testing.expect(std.math.isFinite(a.top1_acc));
        try std.testing.expect(std.math.isFinite(a.top5_acc));
        try std.testing.expect(std.math.isFinite(a.mean_entropy));
        try std.testing.expect(std.math.isFinite(a.eoc_margin_mean));
        try std.testing.expectApproxEqAbs(a.mean_nll, b.mean_nll, 1e-5);
        try std.testing.expectApproxEqAbs(a.top1_acc, b.top1_acc, 1e-5);
        try std.testing.expectApproxEqAbs(a.top5_acc, b.top5_acc, 1e-5);
        try std.testing.expectApproxEqAbs(a.mean_entropy, b.mean_entropy, 1e-5);
        try std.testing.expectApproxEqAbs(a.eoc_margin_mean, b.eoc_margin_mean, 1e-5);
    }

    // Layers: 2L, 2 FFN groups (128 / 64), finite & abs diff <= 1e-5
    try std.testing.expectEqual(@as(usize, 2), r1.layers.len);
    try std.testing.expectEqual(@as(usize, 2), r2.layers.len);
    for (0..2) |l| {
        const a = r1.layers[l];
        const b = r2.layers[l];
        try std.testing.expect(std.math.isFinite(a.attn_rel_delta) and a.attn_rel_delta > 0.0);
        try std.testing.expect(std.math.isFinite(a.mlp_rel_delta) and a.mlp_rel_delta > 0.0);
        try std.testing.expect(std.math.isFinite(a.layer_cos_in_out));
        try std.testing.expect(std.math.isFinite(a.mlp_temporal_cos.mean));
        try std.testing.expect(std.math.isFinite(a.mlp_temporal_cos.p10));
        try std.testing.expect(std.math.isFinite(a.mlp_temporal_cos.p50));
        try std.testing.expect(std.math.isFinite(a.mlp_temporal_cos.p90));
        try std.testing.expect(std.math.isFinite(a.post_norm_temporal_cos));

        try std.testing.expectApproxEqAbs(a.attn_rel_delta, b.attn_rel_delta, 1e-5);
        try std.testing.expectApproxEqAbs(a.mlp_rel_delta, b.mlp_rel_delta, 1e-5);
        try std.testing.expectApproxEqAbs(a.layer_cos_in_out, b.layer_cos_in_out, 1e-5);
        try std.testing.expectApproxEqAbs(a.mlp_temporal_cos.mean, b.mlp_temporal_cos.mean, 1e-5);
        try std.testing.expectApproxEqAbs(a.mlp_temporal_cos.p50, b.mlp_temporal_cos.p50, 1e-5);
        try std.testing.expectApproxEqAbs(a.post_norm_temporal_cos, b.post_norm_temporal_cos, 1e-5);

        try std.testing.expectEqual(@as(usize, 2), a.ffn_channel_importance.len);
        for (0..2) |g| {
            try std.testing.expect(std.math.isFinite(a.ffn_channel_importance[g]));
            try std.testing.expectApproxEqAbs(a.ffn_channel_importance[g], b.ffn_channel_importance[g], 1e-5);
        }
    }

    // Drift verification
    const drift = r1.tf_vs_free_drift.?;
    try std.testing.expectEqual(@as(?usize, 1), drift.first_divergence_step);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), drift.per_codebook_match_rate[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), drift.per_codebook_match_rate[1], 1e-9);
    try std.testing.expectEqual(@as(i64, 0), drift.frame_diff);
    try std.testing.expectEqual(@as(?i64, 0), drift.eoc_diff);

    // JSON serialization + valid JSON parse check
    var json_buf: std.Io.Writer.Allocating = .init(allocator);
    defer json_buf.deinit();
    try r1.writeJson(&json_buf.writer);
    const json_bytes = json_buf.written();

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    const root_obj = parsed.value.object;
    try std.testing.expectEqualStrings(SCHEMA_VERSION, root_obj.get("meta").?.object.get("schema").?.string);
    try std.testing.expectEqual(@as(usize, NUM_CODEBOOKS), root_obj.get("codebooks").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 2), root_obj.get("layers").?.array.items.len);
    try std.testing.expect(root_obj.get("tf_vs_free_drift").? == .object);
}
