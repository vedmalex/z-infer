const std = @import("std");

pub const MAX_BATCH: usize = 8;
pub const MAX_LAYERS: usize = 64;

/// Temporal MLP delta reuse configuration (Wave 11 W11-E).
/// Default `{}` (`stride = 1`, `reuse_layer_mask = 0`) is inactive and has zero overhead.
pub const MlpReuseConfig = struct {
    /// Bit `l` set => layer `l` is eligible for temporal MLP delta reuse.
    reuse_layer_mask: u64 = 0,
    /// Static reuse stride (`1` = disabled, `2` or `3` = reuse up to `stride - 1` steps).
    stride: u32 = 1,
    /// Hard upper bound on consecutive reused steps (`stale_steps < max_reuse_stride`).
    max_reuse_stride: u32 = 3,

    pub inline fn isActive(self: MlpReuseConfig) bool {
        return self.stride > 1 and self.reuse_layer_mask != 0;
    }

    pub inline fn isLayerEligible(self: MlpReuseConfig, layer_idx: usize) bool {
        if (layer_idx >= MAX_LAYERS) return false;
        return (self.reuse_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
    }

    /// Fail-closed validation:
    /// - `n_layers` in `1..64`.
    /// - `stride >= 1`, `max_reuse_stride >= 1`, `stride <= max_reuse_stride`.
    /// - No bits `>= n_layers` set in `reuse_layer_mask`.
    /// - When `n_layers >= 8`, input layers `0..3` and output layers `n_layers-4..n_layers-1`
    ///   are protected and forbidden in `reuse_layer_mask`.
    pub fn validate(self: MlpReuseConfig, n_layers: usize) !void {
        if (n_layers == 0 or n_layers > MAX_LAYERS) return error.InvalidLayerCount;
        if (self.stride < 1) return error.InvalidReuseStride;
        if (self.max_reuse_stride < 1) return error.InvalidMaxReuseStride;
        if (self.stride > self.max_reuse_stride) return error.StrideExceedsMaxReuseStride;

        const valid_mask: u64 = if (n_layers == 64)
            ~@as(u64, 0)
        else
            (@as(u64, 1) << @intCast(n_layers)) - 1;
        if ((self.reuse_layer_mask & ~valid_mask) != 0) {
            return error.ReuseLayerMaskOutOfRange;
        }

        if (n_layers >= 8) {
            const low_guard: u64 = 0b1111;
            const high_guard: u64 = @as(u64, 0b1111) << @intCast(n_layers - 4);
            if ((self.reuse_layer_mask & (low_guard | high_guard)) != 0) {
                return error.ProtectedLayerInReuseMask;
            }
        }
    }

    pub fn reuseLayerCount(self: MlpReuseConfig) usize {
        return @popCount(self.reuse_layer_mask);
    }
};

/// Per-slot, per-layer temporal MLP reuse state machine.
/// Strictly enforces:
/// - KV cache is NEVER skipped (this state only governs MLP delta reuse).
/// - Reuse is strictly `false` in prefill, on `step == 0`, when `eos_seen` or `finished`,
///   when `!has_cache[slot][layer_idx]`, or when `stale_steps + 1 >= max_reuse_stride`.
/// - Complete isolation between batch slots `0..MAX_BATCH-1`.
pub const MlpReuseState = struct {
    config: MlpReuseConfig = .{},
    stale_steps: [MAX_BATCH][MAX_LAYERS]u32 = @splat(@splat(0)),
    has_cache: [MAX_BATCH][MAX_LAYERS]bool = @splat(@splat(false)),
    is_prefill: bool = true,
    step: u32 = 0,

    pub fn init(config: MlpReuseConfig) MlpReuseState {
        return .{
            .config = config,
            .stale_steps = @splat(@splat(0)),
            .has_cache = @splat(@splat(false)),
            .is_prefill = true,
            .step = 0,
        };
    }

    pub fn reset(self: *MlpReuseState) void {
        self.stale_steps = @splat(@splat(0));
        self.has_cache = @splat(@splat(false));
        self.is_prefill = true;
        self.step = 0;
    }

    pub inline fn setPrefill(self: *MlpReuseState, prefill: bool) void {
        self.is_prefill = prefill;
    }

    pub inline fn setStep(self: *MlpReuseState, step: u32) void {
        self.step = step;
    }

    /// Decide whether `slot` at `layer_idx` may reuse its cached MLP delta on `step`.
    pub inline fn shouldReuse(
        self: *const MlpReuseState,
        slot: usize,
        layer_idx: usize,
        step: u32,
        eos_seen: bool,
        finished: bool,
    ) bool {
        if (!self.config.isActive()) return false;
        if (self.is_prefill or step == 0 or eos_seen or finished) return false;
        if (slot >= MAX_BATCH or layer_idx >= MAX_LAYERS) return false;
        if (!self.config.isLayerEligible(layer_idx)) return false;
        if (!self.has_cache[slot][layer_idx]) return false;

        const next_stale = self.stale_steps[slot][layer_idx] + 1;
        if (next_stale >= self.config.max_reuse_stride) return false;
        if (next_stale >= self.config.stride) return false;

        // Static alternating even/odd layer schedule for balanced per-step latency.
        const phase = (step + @as(u32, @intCast(layer_idx))) % self.config.stride;
        return phase != 0;
    }

    /// Record a fresh MLP computation for `(slot, layer_idx)`.
    pub inline fn recordCompute(self: *MlpReuseState, slot: usize, layer_idx: usize) void {
        std.debug.assert(slot < MAX_BATCH);
        std.debug.assert(layer_idx < MAX_LAYERS);
        self.has_cache[slot][layer_idx] = true;
        self.stale_steps[slot][layer_idx] = 0;
    }

    /// Record a reuse of the cached MLP delta for `(slot, layer_idx)`.
    pub inline fn recordReuse(self: *MlpReuseState, slot: usize, layer_idx: usize) void {
        std.debug.assert(slot < MAX_BATCH);
        std.debug.assert(layer_idx < MAX_LAYERS);
        std.debug.assert(self.has_cache[slot][layer_idx]);
        self.stale_steps[slot][layer_idx] += 1;
        std.debug.assert(self.stale_steps[slot][layer_idx] <= self.config.max_reuse_stride);
    }
};

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "higgs_tts_mlp_reuse: config validation fail-closed" {
    // Default config is inactive and valid
    const def = MlpReuseConfig{};
    try std.testing.expect(!def.isActive());
    try def.validate(36);

    // Valid middle layers 4..31
    const mid_mask: u64 = ((@as(u64, 1) << 28) - 1) << 4;
    const valid = MlpReuseConfig{
        .reuse_layer_mask = mid_mask,
        .stride = 2,
        .max_reuse_stride = 3,
    };
    try std.testing.expect(valid.isActive());
    try valid.validate(36);
    try std.testing.expectEqual(@as(usize, 28), valid.reuseLayerCount());

    // stride = 1 is inactive even with non-zero mask
    const inactive = MlpReuseConfig{ .reuse_layer_mask = mid_mask, .stride = 1 };
    try std.testing.expect(!inactive.isActive());
    try inactive.validate(36);

    // Invalid stride = 0
    try std.testing.expectError(error.InvalidReuseStride, (MlpReuseConfig{ .stride = 0 }).validate(36));

    // stride > max_reuse_stride
    try std.testing.expectError(
        error.StrideExceedsMaxReuseStride,
        (MlpReuseConfig{ .reuse_layer_mask = mid_mask, .stride = 4, .max_reuse_stride = 3 }).validate(36),
    );

    // Bit >= n_layers
    try std.testing.expectError(
        error.ReuseLayerMaskOutOfRange,
        (MlpReuseConfig{ .reuse_layer_mask = @as(u64, 1) << 36, .stride = 2 }).validate(36),
    );

    // Protected input layers 0..3
    for (0..4) |l| {
        try std.testing.expectError(
            error.ProtectedLayerInReuseMask,
            (MlpReuseConfig{ .reuse_layer_mask = @as(u64, 1) << @intCast(l), .stride = 2 }).validate(36),
        );
    }

    // Protected output layers 32..35
    for (32..36) |l| {
        try std.testing.expectError(
            error.ProtectedLayerInReuseMask,
            (MlpReuseConfig{ .reuse_layer_mask = @as(u64, 1) << @intCast(l), .stride = 2 }).validate(36),
        );
    }
}

test "higgs_tts_mlp_reuse: strict guards (prefill, step 0, eos_seen, finished, stride=1)" {
    const mask: u64 = (@as(u64, 1) << 10) | (@as(u64, 1) << 11);

    // stride=1 never reuses
    var st_off = MlpReuseState.init(.{ .reuse_layer_mask = mask, .stride = 1 });
    st_off.setPrefill(false);
    st_off.recordCompute(0, 10);
    try std.testing.expect(!st_off.shouldReuse(0, 10, 1, false, false));

    // Active stride=2
    var st = MlpReuseState.init(.{ .reuse_layer_mask = mask, .stride = 2, .max_reuse_stride = 3 });
    // Even if cache is populated, prefill must forbid reuse
    st.recordCompute(0, 10);
    try std.testing.expect(!st.shouldReuse(0, 10, 1, false, false));

    // Switch to decode
    st.setPrefill(false);
    // step == 0 must forbid reuse
    try std.testing.expect(!st.shouldReuse(0, 10, 0, false, false));
    // eos_seen must forbid reuse
    try std.testing.expect(!st.shouldReuse(0, 10, 1, true, false));
    // finished must forbid reuse
    try std.testing.expect(!st.shouldReuse(0, 10, 1, false, true));
    // uninitialized layer 11 must forbid reuse
    try std.testing.expect(!st.shouldReuse(0, 11, 2, false, false));

    // Valid reuse on step 1 for layer 10: (1 + 10) % 2 == 1 != 0
    try std.testing.expect(st.shouldReuse(0, 10, 1, false, false));
    st.recordReuse(0, 10);
    try std.testing.expectEqual(@as(u32, 1), st.stale_steps[0][10]);

    // On next step, next_stale = 2 >= stride (2) -> must recompute
    try std.testing.expect(!st.shouldReuse(0, 10, 2, false, false));
    st.recordCompute(0, 10);
    try std.testing.expectEqual(@as(u32, 0), st.stale_steps[0][10]);
}

test "higgs_tts_mlp_reuse: batch slot isolation" {
    const mask: u64 = (@as(u64, 1) << 8);
    var st = MlpReuseState.init(.{ .reuse_layer_mask = mask, .stride = 2, .max_reuse_stride = 3 });
    st.setPrefill(false);

    // Populate only slot 0
    st.recordCompute(0, 8);
    // Slot 0 can reuse on step 1: (1 + 8) % 2 == 1
    try std.testing.expect(st.shouldReuse(0, 8, 1, false, false));
    // Slot 1 has no cache -> must NOT reuse
    try std.testing.expect(!st.shouldReuse(1, 8, 1, false, false));

    st.recordReuse(0, 8);
    try std.testing.expectEqual(@as(u32, 1), st.stale_steps[0][8]);
    try std.testing.expectEqual(@as(u32, 0), st.stale_steps[1][8]);
    try std.testing.expect(!st.has_cache[1][8]);
}
