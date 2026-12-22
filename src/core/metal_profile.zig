//! Metal GPU & TTS stage profiling types and statistics for Wave 11 (W11-B).
//!
//! Pure-Zig, 0 C/C++, 0 Python, 0 inline asm.
//! Provides:
//! - Level 1: `StageTimings` (`vcache_load_ms`, `suffix_prefill_ms`, `decode_gpu_ms`,
//!   `decode_host_sample_ms`, `dac_decode_ms`, `total_ms`) with `isConvergent()` (<= 2%).
//! - Level 2: `SingleCbTimings` (disjoint CPU encode/submit/wait + GPU exec without
//!   double-counting overlapping `cpu_wait_ms` and `gpu_exec_ms`).
//! - Level 2: `GpuKernelBreakdown` (6 split-pass groups + single-CB comparison + GB/s).
//! - Microbench: `MicroBenchResult` for paired Metal GPU probes (`fused_gemv`,
//!   `isolated_dequant`, `control_read`) with host-verified checksums (DCE-safe).

const std = @import("std");

/// Apple M1 LPDDR4X theoretical peak memory bandwidth (GB/s).
pub const M1_PEAK_BANDWIDTH_GBS: f64 = 68.25;

/// Level 1 end-to-end TTS stage timings (milliseconds).
/// When `SynthesizeOptions.stage_timings == null`, zero timing calls are made.
pub const StageTimings = struct {
    vcache_load_ms: f64 = 0.0,
    suffix_prefill_ms: f64 = 0.0,
    decode_gpu_ms: f64 = 0.0,
    decode_host_sample_ms: f64 = 0.0,
    dac_decode_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
    gpu_steps: usize = 0,
    n_frames: usize = 0,

    pub fn sumStagesMs(self: StageTimings) f64 {
        return self.vcache_load_ms +
            self.suffix_prefill_ms +
            self.decode_gpu_ms +
            self.decode_host_sample_ms +
            self.dac_decode_ms;
    }

    /// Relative difference `|sum(stages) - total_ms| / total_ms`, or `inf` if invalid.
    pub fn relativeError(self: StageTimings) f64 {
        if (!std.math.isFinite(self.total_ms) or self.total_ms <= 0.0) {
            return std.math.inf(f64);
        }
        const s = self.sumStagesMs();
        if (!std.math.isFinite(s)) return std.math.inf(f64);
        return @abs(s - self.total_ms) / self.total_ms;
    }

    /// Convergence check per Wave 11 §3 W11-B:
    /// All stage values must be finite and >= 0, `total_ms` finite and > 0,
    /// and `|sum(stages) - total_ms| / total_ms <= 0.02`.
    pub fn isConvergent(self: StageTimings) bool {
        const stages = [_]f64{
            self.vcache_load_ms,
            self.suffix_prefill_ms,
            self.decode_gpu_ms,
            self.decode_host_sample_ms,
            self.dac_decode_ms,
        };
        for (stages) |v| {
            if (!std.math.isFinite(v) or v < 0.0) return false;
        }
        if (!std.math.isFinite(self.total_ms) or self.total_ms <= 0.0) return false;
        return self.relativeError() <= 0.02;
    }
};

/// Single-CommandBuffer timing breakdown recorded in `MetalContext.endCommandPass`.
/// IMPORTANT: `cpu_wait_ms` and `gpu_exec_ms` overlap in wall-clock time; never sum them.
pub const SingleCbTimings = struct {
    cpu_encode_ms: f64 = 0.0,
    cpu_submit_ms: f64 = 0.0,
    cpu_wait_ms: f64 = 0.0,
    gpu_exec_ms: f64 = 0.0,

    pub fn isValid(self: SingleCbTimings) bool {
        return std.math.isFinite(self.cpu_encode_ms) and self.cpu_encode_ms >= 0.0 and
            std.math.isFinite(self.cpu_submit_ms) and self.cpu_submit_ms >= 0.0 and
            std.math.isFinite(self.cpu_wait_ms) and self.cpu_wait_ms >= 0.0 and
            std.math.isFinite(self.gpu_exec_ms) and self.gpu_exec_ms >= 0.0;
    }
};

/// Achieved memory bandwidth for a kernel group or microprobe.
pub const BandwidthStats = struct {
    bytes: u64 = 0,
    ms: f64 = 0.0,
    gb_per_s: f64 = 0.0,
    pct_of_m1_peak: f64 = 0.0,
};

/// Computes achieved GB/s (decimal GB = 1e9 bytes) and % of Apple M1 peak (68.25 GB/s).
pub fn computeBandwidth(bytes: u64, ms: f64) BandwidthStats {
    if (!std.math.isFinite(ms) or ms <= 0.0) {
        return .{ .bytes = bytes, .ms = ms, .gb_per_s = 0.0, .pct_of_m1_peak = 0.0 };
    }
    // bytes / (ms * 1e-3 s) / 1e9 = bytes / (ms * 1e6)
    const gbs = @as(f64, @floatFromInt(bytes)) / (ms * 1e6);
    const pct = (gbs / M1_PEAK_BANDWIDTH_GBS) * 100.0;
    return .{
        .bytes = bytes,
        .ms = ms,
        .gb_per_s = gbs,
        .pct_of_m1_peak = pct,
    };
}

/// Level 2 split-pass GPU kernel breakdown across 6 operation groups.
pub const GpuKernelBreakdown = struct {
    attn_qkv_o_ms: f64 = 0.0,
    mlp_gemv_ms: f64 = 0.0,
    gqa_attn_ms: f64 = 0.0,
    qk_norm_rope_kv_ms: f64 = 0.0,
    elem_norm_swiglu_ms: f64 = 0.0,
    audio_head_ms: f64 = 0.0,
    single_cb_gpu_ms: f64 = 0.0,
    cpu_submit_overhead_ms: f64 = 0.0,

    pub fn splitSumMs(self: GpuKernelBreakdown) f64 {
        return self.attn_qkv_o_ms +
            self.mlp_gemv_ms +
            self.gqa_attn_ms +
            self.qk_norm_rope_kv_ms +
            self.elem_norm_swiglu_ms +
            self.audio_head_ms;
    }

    /// Relative difference `|splitSumMs() / single_cb_gpu_ms - 1.0|`.
    pub fn splitVsSingleError(self: GpuKernelBreakdown) f64 {
        if (!std.math.isFinite(self.single_cb_gpu_ms) or self.single_cb_gpu_ms <= 0.0) {
            return std.math.inf(f64);
        }
        const s = self.splitSumMs();
        if (!std.math.isFinite(s)) return std.math.inf(f64);
        return @abs((s / self.single_cb_gpu_ms) - 1.0);
    }

    /// Per Wave 11 §3 W11-B: `|sum(split_gpu_ms) / single_cb_gpu_ms - 1| <= 0.05`.
    pub fn isSplitConsistent(self: GpuKernelBreakdown) bool {
        return self.splitVsSingleError() <= 0.05;
    }

    pub fn bandwidthForGroup(bytes: u64, group_ms: f64) BandwidthStats {
        return computeBandwidth(bytes, group_ms);
    }
};

/// Single GPU microbenchmark probe result with host-verified checksum (anti-DCE).
pub const MicroBenchProbe = struct {
    gpu_exec_ms: f64 = 0.0,
    cpu_wait_ms: f64 = 0.0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,
    gb_per_s: f64 = 0.0,
    pct_of_m1_peak: f64 = 0.0,
    checksum: f64 = 0.0,
    verified: bool = false,
};

/// Paired Metal GPU microbenchmark results for `group_size = 64` (e.g., `d=2560`, `d_ff=9728`):
/// (a) fused quantized GEMV, (b) isolated dequant, (c) control read.
/// Note: never compute naive `fused_gemv.gpu_exec_ms - isolated_dequant.gpu_exec_ms`.
pub const MicroBenchResult = struct {
    bits: u8 = 4,
    group_size: u32 = 64,
    rows: u32 = 0,
    cols: u32 = 0,
    warm: bool = true,
    fused_gemv: MicroBenchProbe = .{},
    isolated_dequant: MicroBenchProbe = .{},
    control_read: MicroBenchProbe = .{},

    pub fn allVerified(self: MicroBenchResult) bool {
        return self.fused_gemv.verified and
            self.isolated_dequant.verified and
            self.control_read.verified;
    }
};

/// R type 7 quantile on a pre-sorted ascending slice `sorted` (`p` in `[0, 1]`).
pub fn quantileR7(sorted: []const f64, p: f64) f64 {
    if (sorted.len == 0) return 0.0;
    if (sorted.len == 1) return sorted[0];
    const clamped_p = std.math.clamp(p, 0.0, 1.0);
    const pos = @as(f64, @floatFromInt(sorted.len - 1)) * clamped_p;
    const lo: usize = @intFromFloat(@floor(pos));
    const hi: usize = @min(lo + 1, sorted.len - 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

/// Nearest-rank p95 on a pre-sorted ascending slice `sorted`.
pub fn p95NearestRank(sorted: []const f64) f64 {
    if (sorted.len == 0) return 0.0;
    const rank: usize = @intFromFloat(@ceil(0.95 * @as(f64, @floatFromInt(sorted.len))));
    const idx = if (rank == 0) 0 else @min(rank - 1, sorted.len - 1);
    return sorted[idx];
}

/// Computes `IQR / median` on a pre-sorted ascending slice using R type 7 quartiles.
pub fn iqrOverMedian(sorted: []const f64) f64 {
    if (sorted.len == 0) return std.math.inf(f64);
    const med = quantileR7(sorted, 0.50);
    if (!std.math.isFinite(med) or med <= 0.0) return std.math.inf(f64);
    const q1 = quantileR7(sorted, 0.25);
    const q3 = quantileR7(sorted, 0.75);
    return (q3 - q1) / med;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "metal_profile: StageTimings convergence check" {
    const ok = StageTimings{
        .vcache_load_ms = 1.0,
        .suffix_prefill_ms = 50.0,
        .decode_gpu_ms = 900.0,
        .decode_host_sample_ms = 20.0,
        .dac_decode_ms = 25.0,
        .total_ms = 1000.0, // sum = 996.0 -> err = 0.4% <= 2%
        .gpu_steps = 100,
        .n_frames = 93,
    };
    try std.testing.expect(ok.isConvergent());
    try std.testing.expectApproxEqAbs(@as(f64, 0.004), ok.relativeError(), 1e-9);

    var bad_err = ok;
    bad_err.total_ms = 1050.0; // 996 / 1050 -> ~5.14% > 2%
    try std.testing.expect(!bad_err.isConvergent());

    var bad_neg = ok;
    bad_neg.vcache_load_ms = -0.1;
    try std.testing.expect(!bad_neg.isConvergent());

    var bad_zero = ok;
    bad_zero.total_ms = 0.0;
    try std.testing.expect(!bad_zero.isConvergent());

    var bad_nan = ok;
    bad_nan.decode_gpu_ms = std.math.nan(f64);
    try std.testing.expect(!bad_nan.isConvergent());
}

test "metal_profile: GpuKernelBreakdown and computeBandwidth" {
    const bw = computeBandwidth(68_250_000, 1.0); // 68.25 MB in 1 ms = 68.25 GB/s = 100%
    try std.testing.expectApproxEqAbs(@as(f64, 68.25), bw.gb_per_s, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), bw.pct_of_m1_peak, 1e-6);

    const zero_bw = computeBandwidth(1024, 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), zero_bw.gb_per_s);

    const br = GpuKernelBreakdown{
        .attn_qkv_o_ms = 1.0,
        .mlp_gemv_ms = 3.0,
        .gqa_attn_ms = 0.2,
        .qk_norm_rope_kv_ms = 0.1,
        .elem_norm_swiglu_ms = 0.2,
        .audio_head_ms = 0.5,
        .single_cb_gpu_ms = 4.9, // splitSum = 5.0 -> ~2.04% <= 5%
        .cpu_submit_overhead_ms = 0.3,
    };
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), br.splitSumMs(), 1e-9);
    try std.testing.expect(br.isSplitConsistent());
}

test "metal_profile: R type 7 quantiles and IQR/median" {
    const xs = [_]f64{ 0.90, 0.91, 0.92, 0.93, 1.00 };
    try std.testing.expectApproxEqAbs(@as(f64, 0.91), quantileR7(&xs, 0.25), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.92), quantileR7(&xs, 0.50), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.93), quantileR7(&xs, 0.75), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.00), p95NearestRank(&xs), 1e-12);
    try std.testing.expect(iqrOverMedian(&xs) <= 0.05);
}
