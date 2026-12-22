const std = @import("std");
const tts = @import("higgs_tts_v3.zig");
const conformer = @import("../core/conformer.zig");
const kernels = @import("../core/kernels.zig");

/// Layer / MLP ablation bitmasks for Wave 11 W11-D.
/// Default `{}` (all zeros) has zero overhead in the hot path.
pub const AblationConfig = struct {
    /// Bit `l` set => skip MLP block (post_attention_layernorm + gate/up/swiglu/down + residual)
    /// of layer `l`, while keeping Attention and KV cache writes intact.
    skip_mlp_mask: u64 = 0,
    /// Bit `l` set => skip entire transformer layer `l` (both Attention/KV and MLP).
    skip_layer_mask: u64 = 0,

    pub inline fn isActive(self: AblationConfig) bool {
        return self.skip_mlp_mask != 0 or self.skip_layer_mask != 0;
    }

    pub inline fn shouldSkipLayer(self: AblationConfig, layer_idx: usize) bool {
        if (layer_idx >= 64) return false;
        return (self.skip_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
    }

    pub inline fn shouldSkipMlp(self: AblationConfig, layer_idx: usize) bool {
        if (layer_idx >= 64) return false;
        return ((self.skip_layer_mask | self.skip_mlp_mask) & (@as(u64, 1) << @intCast(layer_idx))) != 0;
    }

    /// Fail-closed validation:
    /// - `n_layers` must be in `1..64`.
    /// - No bits `>= n_layers` may be set in either mask.
    /// - Skipping all layers (`skip_layer_mask` covering `0..n_layers-1`) is forbidden.
    pub fn validate(self: AblationConfig, n_layers: usize) !void {
        if (n_layers == 0 or n_layers > 64) return error.InvalidLayerCount;
        const valid_mask: u64 = if (n_layers == 64)
            ~@as(u64, 0)
        else
            (@as(u64, 1) << @intCast(n_layers)) - 1;

        if ((self.skip_layer_mask & ~valid_mask) != 0 or (self.skip_mlp_mask & ~valid_mask) != 0) {
            return error.LayerMaskOutOfRange;
        }
        if ((self.skip_layer_mask & valid_mask) == valid_mask) {
            return error.AllLayersSkipped;
        }
    }

    pub fn skippedLayerCount(self: AblationConfig) usize {
        return @popCount(self.skip_layer_mask);
    }

    pub fn skippedMlpCount(self: AblationConfig) usize {
        return @popCount(self.skip_layer_mask | self.skip_mlp_mask);
    }

    pub fn skippedMlpOnlyCount(self: AblationConfig) usize {
        return @popCount(self.skip_mlp_mask & ~self.skip_layer_mask);
    }
};

/// Parse a comma-separated list of layer indices (e.g. `"10,12,14"`) into a `u64` bitmask.
/// Empty or whitespace-only input returns `0`.
/// Any empty token, negative number, non-integer, or index `>= 64` returns `error.InvalidLayerList`.
pub fn parseLayerList(spec: []const u8) !u64 {
    const trimmed_all = std.mem.trim(u8, spec, " \t\r\n");
    if (trimmed_all.len == 0) return 0;

    var mask: u64 = 0;
    var it = std.mem.splitScalar(u8, trimmed_all, ',');
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, " \t\r\n");
        if (tok.len == 0) return error.InvalidLayerList;
        const idx = std.fmt.parseInt(u6, tok, 10) catch return error.InvalidLayerList;
        mask |= (@as(u64, 1) << idx);
    }
    return mask;
}

/// Fail-closed check for `.vcache` compatibility with `AblationConfig` and `fresh_only`.
pub fn validateVoiceCacheOptions(
    ablation: AblationConfig,
    fresh_only: bool,
    voice_cache_path: ?[]const u8,
) !void {
    if (voice_cache_path != null) {
        if (ablation.isActive()) return error.VoiceCacheDisallowedWithAblation;
        if (fresh_only) return error.ConflictingVoiceCacheOptions;
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "higgs_tts_ablation: mask validation and queries" {
    const empty = AblationConfig{};
    try std.testing.expect(!empty.isActive());
    try empty.validate(36);
    try std.testing.expectEqual(@as(usize, 0), empty.skippedLayerCount());
    try std.testing.expectEqual(@as(usize, 0), empty.skippedMlpCount());
    try std.testing.expectEqual(@as(usize, 0), empty.skippedMlpOnlyCount());

    const cfg = AblationConfig{
        .skip_mlp_mask = (@as(u64, 1) << 10) | (@as(u64, 1) << 12),
        .skip_layer_mask = (@as(u64, 1) << 12) | (@as(u64, 1) << 14),
    };
    try std.testing.expect(cfg.isActive());
    try cfg.validate(36);
    try std.testing.expect(!cfg.shouldSkipLayer(10));
    try std.testing.expect(cfg.shouldSkipLayer(12));
    try std.testing.expect(cfg.shouldSkipLayer(14));
    try std.testing.expect(cfg.shouldSkipMlp(10));
    try std.testing.expect(cfg.shouldSkipMlp(12));
    try std.testing.expect(cfg.shouldSkipMlp(14));
    try std.testing.expect(!cfg.shouldSkipMlp(11));
    try std.testing.expectEqual(@as(usize, 2), cfg.skippedLayerCount());
    try std.testing.expectEqual(@as(usize, 3), cfg.skippedMlpCount());
    try std.testing.expectEqual(@as(usize, 1), cfg.skippedMlpOnlyCount());

    // Fail-closed: bit >= n_layers
    const oob_mlp = AblationConfig{ .skip_mlp_mask = @as(u64, 1) << 36 };
    try std.testing.expectError(error.LayerMaskOutOfRange, oob_mlp.validate(36));

    const oob_layer = AblationConfig{ .skip_layer_mask = @as(u64, 1) << 2 };
    try std.testing.expectError(error.LayerMaskOutOfRange, oob_layer.validate(2));

    // Fail-closed: all layers skipped
    const all_skipped = AblationConfig{ .skip_layer_mask = 0b11 };
    try std.testing.expectError(error.AllLayersSkipped, all_skipped.validate(2));

    // Fail-closed: invalid n_layers
    try std.testing.expectError(error.InvalidLayerCount, empty.validate(0));
    try std.testing.expectError(error.InvalidLayerCount, empty.validate(65));
}

test "higgs_tts_ablation: parseLayerList" {
    try std.testing.expectEqual(@as(u64, 0), try parseLayerList(""));
    try std.testing.expectEqual(@as(u64, 0), try parseLayerList("   "));
    try std.testing.expectEqual(@as(u64, 1), try parseLayerList("0"));
    try std.testing.expectEqual(
        (@as(u64, 1) << 10) | (@as(u64, 1) << 12) | (@as(u64, 1) << 14),
        try parseLayerList("10,12,14"),
    );
    try std.testing.expectEqual(
        (@as(u64, 1) << 1) | (@as(u64, 1) << 3) | (@as(u64, 1) << 63),
        try parseLayerList(" 1, 3 , 63 "),
    );

    try std.testing.expectError(error.InvalidLayerList, parseLayerList("64"));
    try std.testing.expectError(error.InvalidLayerList, parseLayerList("-1"));
    try std.testing.expectError(error.InvalidLayerList, parseLayerList("abc"));
    try std.testing.expectError(error.InvalidLayerList, parseLayerList("1,,2"));
    try std.testing.expectError(error.InvalidLayerList, parseLayerList("1,"));
}

const SynthLinear = struct {
    lin: tts.MlxAffineLinear,
    w_buf: []u8,
    s_buf: []u8,
    b_buf: []u8,

    fn init(allocator: std.mem.Allocator, rows: usize, cols: usize, seed: u64) !SynthLinear {
        const group_size: usize = 64;
        const words_per_row = cols / 8; // 4-bit: 8 weights per u32
        const groups_per_row = cols / group_size;

        const w_buf = try allocator.alloc(u8, rows * words_per_row * 4);
        const s_buf = try allocator.alloc(u8, rows * groups_per_row * 2);
        const b_buf = try allocator.alloc(u8, rows * groups_per_row * 2);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        rng.bytes(w_buf);

        // bf16 0.0625 = 0x3D80, bias 0.0 = 0x0000
        var i: usize = 0;
        while (i < s_buf.len) : (i += 2) {
            std.mem.writeInt(u16, s_buf[i..][0..2], 0x3D80, .little);
            std.mem.writeInt(u16, b_buf[i..][0..2], 0x0000, .little);
        }

        return .{
            .lin = .{
                .weight_u32 = @ptrCast(w_buf.ptr),
                .scales_bf16 = @ptrCast(s_buf.ptr),
                .biases_bf16 = @ptrCast(b_buf.ptr),
                .rows = rows,
                .cols = cols,
                .bits = 4,
                .group_size = group_size,
            },
            .w_buf = w_buf,
            .s_buf = s_buf,
            .b_buf = b_buf,
        };
    }

    fn deinit(self: *SynthLinear, allocator: std.mem.Allocator) void {
        allocator.free(self.w_buf);
        allocator.free(self.s_buf);
        allocator.free(self.b_buf);
    }
};

test "higgs_tts_ablation: 2L synthetic forwardStep parity, KV invariants, and voice cache conflicts" {
    const allocator = std.testing.allocator;
    const cfg = tts.HiggsV3Config{
        .n_layers = 2,
        .hidden_size = 64,
        .intermediate_size = 128,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 32,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .vocab_size = 32,
        .num_codebooks = tts.NUM_CODEBOOKS,
        .audio_vocab_size = tts.AUDIO_VOCAB_SIZE,
        .group_size = 64,
    };

    var q0 = try SynthLinear.init(allocator, 64, 64, 1);
    defer q0.deinit(allocator);
    var k0 = try SynthLinear.init(allocator, 64, 64, 2);
    defer k0.deinit(allocator);
    var v0 = try SynthLinear.init(allocator, 64, 64, 3);
    defer v0.deinit(allocator);
    var o0 = try SynthLinear.init(allocator, 64, 64, 4);
    defer o0.deinit(allocator);
    var gate0 = try SynthLinear.init(allocator, 128, 64, 5);
    defer gate0.deinit(allocator);
    var up0 = try SynthLinear.init(allocator, 128, 64, 6);
    defer up0.deinit(allocator);
    var down0 = try SynthLinear.init(allocator, 64, 128, 7);
    defer down0.deinit(allocator);

    var q1 = try SynthLinear.init(allocator, 64, 64, 11);
    defer q1.deinit(allocator);
    var k1 = try SynthLinear.init(allocator, 64, 64, 12);
    defer k1.deinit(allocator);
    var v1 = try SynthLinear.init(allocator, 64, 64, 13);
    defer v1.deinit(allocator);
    var o1 = try SynthLinear.init(allocator, 64, 64, 14);
    defer o1.deinit(allocator);
    var gate1 = try SynthLinear.init(allocator, 128, 64, 15);
    defer gate1.deinit(allocator);
    var up1 = try SynthLinear.init(allocator, 128, 64, 16);
    defer up1.deinit(allocator);
    var down1 = try SynthLinear.init(allocator, 64, 128, 17);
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

    const max_seq: usize = 4;
    var rope = try conformer.RopeTable.init(allocator, max_seq, cfg.head_dim, cfg.rope_theta);
    defer rope.deinit(allocator);

    // 1. Baseline forwardStepObserved vs mask 0: bit-for-bit identical
    var kv_base = try tts.KvCache.init(allocator, cfg, max_seq);
    defer kv_base.deinit(allocator);
    var s_base = try tts.ScratchBuffers.init(allocator, cfg, max_seq);
    defer s_base.deinit(allocator);

    var kv_zero = try tts.KvCache.init(allocator, cfg, max_seq);
    defer kv_zero.deinit(allocator);
    var s_zero = try tts.ScratchBuffers.init(allocator, cfg, max_seq);
    defer s_zero.deinit(allocator);

    for (0..cfg.hidden_size) |i| {
        const val = @sin(@as(f32, @floatFromInt(i + 1)) * 0.17);
        s_base.hidden[i] = val;
        s_zero.hidden[i] = val;
    }

    model.forwardStepObserved(0, &rope, &kv_base, &s_base, null);
    model.forwardStepObservedWithAblation(0, &rope, &kv_zero, &s_zero, null, .{});

    try std.testing.expectEqualSlices(f32, s_base.hidden, s_zero.hidden);
    for (0..cfg.n_layers) |l| {
        for (0..cfg.n_kv_heads) |kvh| {
            try std.testing.expectEqualSlices(f16, kv_base.kAt(l, kvh, 0), kv_zero.kAt(l, kvh, 0));
            try std.testing.expectEqualSlices(f16, kv_base.vAt(l, kvh, 0), kv_zero.vAt(l, kvh, 0));
        }
    }

    // 2. skip_mlp_mask = (1 << 0): layer 0 Attention + KV untouched (identical to baseline), output differs
    var kv_skip_mlp = try tts.KvCache.init(allocator, cfg, max_seq);
    defer kv_skip_mlp.deinit(allocator);
    var s_skip_mlp = try tts.ScratchBuffers.init(allocator, cfg, max_seq);
    defer s_skip_mlp.deinit(allocator);
    for (0..cfg.hidden_size) |i| {
        s_skip_mlp.hidden[i] = @sin(@as(f32, @floatFromInt(i + 1)) * 0.17);
    }

    model.forwardStepObservedWithAblation(0, &rope, &kv_skip_mlp, &s_skip_mlp, null, .{
        .skip_mlp_mask = 1 << 0,
    });
    for (0..cfg.n_kv_heads) |kvh| {
        try std.testing.expectEqualSlices(f16, kv_base.kAt(0, kvh, 0), kv_skip_mlp.kAt(0, kvh, 0));
        try std.testing.expectEqualSlices(f16, kv_base.vAt(0, kvh, 0), kv_skip_mlp.vAt(0, kvh, 0));
    }
    try std.testing.expect(!std.mem.eql(f32, s_base.hidden, s_skip_mlp.hidden));

    // 3. skip_layer_mask = (1 << 0): layer 0 completely skipped (sentinel KV untouched), layer 1 KV written
    var kv_skip_layer = try tts.KvCache.init(allocator, cfg, max_seq);
    defer kv_skip_layer.deinit(allocator);
    var s_skip_layer = try tts.ScratchBuffers.init(allocator, cfg, max_seq);
    defer s_skip_layer.deinit(allocator);
    for (0..cfg.hidden_size) |i| {
        s_skip_layer.hidden[i] = @sin(@as(f32, @floatFromInt(i + 1)) * 0.17);
    }
    const sentinel: f16 = @floatCast(123.5);
    for (0..cfg.n_kv_heads) |kvh| {
        @memset(kv_skip_layer.kAt(0, kvh, 0), sentinel);
        @memset(kv_skip_layer.vAt(0, kvh, 0), sentinel);
        @memset(kv_skip_layer.kAt(1, kvh, 0), sentinel);
        @memset(kv_skip_layer.vAt(1, kvh, 0), sentinel);
    }

    model.forwardStepObservedWithAblation(0, &rope, &kv_skip_layer, &s_skip_layer, null, .{
        .skip_layer_mask = 1 << 0,
    });
    for (0..cfg.n_kv_heads) |kvh| {
        for (kv_skip_layer.kAt(0, kvh, 0)) |v| try std.testing.expectEqual(sentinel, v);
        for (kv_skip_layer.vAt(0, kvh, 0)) |v| try std.testing.expectEqual(sentinel, v);
        // Layer 1 was NOT skipped, so its KV must have been overwritten
        var l1_changed = false;
        for (kv_skip_layer.kAt(1, kvh, 0)) |v| {
            if (v != sentinel) {
                l1_changed = true;
                break;
            }
        }
        try std.testing.expect(l1_changed);
    }
    try std.testing.expect(!std.mem.eql(f32, s_base.hidden, s_skip_layer.hidden));
    try std.testing.expect(!std.mem.eql(f32, s_skip_mlp.hidden, s_skip_layer.hidden));

    // 4. Fail-closed voice cache option conflicts via synthesize & synthesizeBatch
    try std.testing.expectError(
        error.ConflictingVoiceCacheOptions,
        model.synthesize(allocator, "test", .{
            .fresh_only = true,
            .voice_cache_path = "dummy.vcache",
        }),
    );
    try std.testing.expectError(
        error.VoiceCacheDisallowedWithAblation,
        model.synthesize(allocator, "test", .{
            .ablation = .{ .skip_mlp_mask = 1 << 0 },
            .voice_cache_path = "dummy.vcache",
        }),
    );
    const texts = [_][]const u8{ "a", "b" };
    try std.testing.expectError(
        error.ConflictingVoiceCacheOptions,
        model.synthesizeBatch(allocator, &texts, .{
            .fresh_only = true,
            .voice_cache_path = "dummy.vcache",
        }),
    );
    try std.testing.expectError(
        error.VoiceCacheDisallowedWithAblation,
        model.synthesizeBatch(allocator, &texts, .{
            .ablation = .{ .skip_layer_mask = 1 << 0 },
            .voice_cache_path = "dummy.vcache",
        }),
    );
}
