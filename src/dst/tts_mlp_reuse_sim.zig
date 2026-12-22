//! Deterministic Simulation Testing (DST) for Wave 11 W11-E Temporal MLP Reuse.
//!
//! Verifies all 6+ invariants from `docs/WAVE11_PLAN.md` §3 W11-E & §4 over
//! `50 seeds × 500 steps` with random batch sizes `B ∈ 1..8`, heterogeneous
//! `suffix_tokens[b]`, early `EOC_ID`, `eos_seen[b]` ramp tail, and `finished[b]`
//! dummy/service pass:
//!   1. `kv_written[b][l][pos]` is ALWAYS written exactly once before read on every active step.
//!   2. Zero reads of uninitialized `mlp_cache[b][l]`.
//!   3. `stale_steps[b][l] <= max_reuse_stride` at all times.
//!   4. `reuse == false` during prefill, on `step == 0`, during `eos_seen` ramp, and for `finished[b]`.
//!   5. Complete slot isolation `b != b'`: `finished[b]` service pass writes only to its own slot
//!      at `prompt_lens[b]`, without reuse, result discarded, logical state frozen; active slot
//!      outputs are bit-identical to an isolated single-slot control run.
//!   6. Reproducible `xor_hash` across repeated runs of the same seed.

const std = @import("std");
const reuse = @import("higgs_tts_mlp_reuse");

const SIM_LAYERS: usize = 12; // 0..3 protected, 4..7 eligible, 8..11 protected
const SIM_MAX_SEQ: usize = 600;
const SIM_EOC_RAMP_STEPS: u32 = 8; // 8 codebooks delay ramp after EOC_ID

const SlotModel = struct {
    prompt_len: u32,
    suffix_len: u32,
    eoc_trigger_step: u32,
    eos_seen: bool = false,
    eos_ramp_left: u32 = 0,
    finished: bool = false,
    /// Logical state hash of this slot (frozen once `finished == true`).
    logical_state: u64,
    /// Simulated KV write counts `[layer][pos]`.
    kv_write_count: [SIM_LAYERS][SIM_MAX_SEQ]u16 = @splat(@splat(0)),
    /// Simulated KV values `[layer][pos]` for isolation/integrity verification.
    kv_val: [SIM_LAYERS][SIM_MAX_SEQ]u64 = @splat(@splat(0)),
    /// Cached MLP delta per layer.
    mlp_cache: [SIM_LAYERS]u64 = @splat(0),
    mlp_cache_init: [SIM_LAYERS]bool = @splat(false),
    /// Per-step output hashes while active (for comparison with isolated control).
    active_out_hash: u64 = 0,
    active_steps: u32 = 0,
};

inline fn mix64(x: u64) u64 {
    var v = x +% 0x9E37_79B9_7F4A_7C15;
    v = (v ^ (v >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    v = (v ^ (v >> 27)) *% 0x94D0_49BB_1331_11EB;
    return v ^ (v >> 31);
}

fn stepSlotLayer(
    slot: *SlotModel,
    state: *reuse.MlpReuseState,
    slot_idx: usize,
    layer_idx: usize,
    pos: u32,
    step: u32,
    is_prefill: bool,
    h_in: u64,
) !u64 {
    // 1. Attention + KV write is ALWAYS executed.
    if (pos >= SIM_MAX_SEQ) return error.PosOutOfBounds;

    const k_val = mix64(h_in ^ (@as(u64, layer_idx) << 32) ^ @as(u64, pos) ^ 0x1111_2222);
    if (!slot.finished) {
        // Active slot: strictly 1 write per (slot, layer, pos) before read.
        if (slot.kv_write_count[layer_idx][pos] != 0) {
            return error.DuplicateKvWriteOnActiveSlot;
        }
        slot.kv_write_count[layer_idx][pos] += 1;
        slot.kv_val[layer_idx][pos] = k_val;
    } else {
        // Finished slot service pass: writes ONLY to its own slot at `prompt_len`.
        if (pos != slot.prompt_len) {
            return error.FinishedSlotWrongPos;
        }
        slot.kv_write_count[layer_idx][pos] +|= 1;
        slot.kv_val[layer_idx][pos] = k_val;
    }

    // Verify KV was written before read on active steps.
    if (!slot.finished and slot.kv_write_count[layer_idx][pos] != 1) {
        return error.KvNotWrittenBeforeRead;
    }

    // Simulated attention output mixes current KV.
    const h_mid = mix64(h_in ^ slot.kv_val[layer_idx][pos]);

    // 2. MLP block: decide compute vs reuse.
    const do_reuse = state.shouldReuse(slot_idx, layer_idx, step, slot.eos_seen, slot.finished);

    // Invariant 4: reuse MUST be false in prefill, step == 0, eos_seen, finished.
    if (do_reuse) {
        if (is_prefill) return error.ReuseInPrefill;
        if (step == 0) return error.ReuseAtStepZero;
        if (slot.eos_seen) return error.ReuseDuringEosRamp;
        if (slot.finished) return error.ReuseWhenFinished;
        // Invariant 2: never read uninitialized mlp_cache.
        if (!slot.mlp_cache_init[layer_idx]) return error.ReadUninitializedMlpCache;

        state.recordReuse(slot_idx, layer_idx);
        // Invariant 3: stale_steps <= max_reuse_stride.
        if (state.stale_steps[slot_idx][layer_idx] > state.config.max_reuse_stride) {
            return error.StaleStepsExceeded;
        }
        return mix64(h_mid ^ slot.mlp_cache[layer_idx]);
    } else {
        const mlp_delta = mix64(h_mid ^ (@as(u64, layer_idx) << 16) ^ 0x5555_AAAA);
        if (!slot.finished) {
            slot.mlp_cache[layer_idx] = mlp_delta;
            slot.mlp_cache_init[layer_idx] = true;
            state.recordCompute(slot_idx, layer_idx);
        }
        return mix64(h_mid ^ mlp_delta);
    }
}

fn runSingleIsolatedControl(
    cfg: reuse.MlpReuseConfig,
    prompt_len: u32,
    suffix_len: u32,
    eoc_trigger_step: u32,
    init_state: u64,
    max_steps: u32,
) !u64 {
    var slot = SlotModel{
        .prompt_len = prompt_len,
        .suffix_len = suffix_len,
        .eoc_trigger_step = eoc_trigger_step,
        .logical_state = init_state,
    };
    var state = reuse.MlpReuseState.init(cfg);

    // Prefill phase (suffix tokens)
    state.setPrefill(true);
    for (0..suffix_len) |t| {
        const pos: u32 = prompt_len - suffix_len + @as(u32, @intCast(t));
        var h = mix64(slot.logical_state ^ pos);
        for (0..SIM_LAYERS) |l| {
            h = try stepSlotLayer(&slot, &state, 0, l, pos, @intCast(t), true, h);
        }
        slot.logical_state = h;
    }

    // Decode phase
    state.setPrefill(false);
    var step: u32 = 0;
    while (step < max_steps) : (step += 1) {
        state.setStep(step);
        if (slot.finished) break;

        const pos = slot.prompt_len + step;
        var h = mix64(slot.logical_state ^ step);
        for (0..SIM_LAYERS) |l| {
            h = try stepSlotLayer(&slot, &state, 0, l, pos, step, false, h);
        }
        slot.logical_state = h;
        slot.active_out_hash ^= mix64(h ^ (@as(u64, step) << 24));
        slot.active_steps += 1;

        if (!slot.eos_seen and step >= slot.eoc_trigger_step) {
            slot.eos_seen = true;
            slot.eos_ramp_left = SIM_EOC_RAMP_STEPS;
        }
        if (slot.eos_seen) {
            if (slot.eos_ramp_left == 0) {
                slot.finished = true;
            } else {
                slot.eos_ramp_left -= 1;
            }
        }
    }
    return slot.active_out_hash;
}

pub fn runSeed(seed: u64, steps: u32) !u64 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    const batch_size: usize = rng.intRangeAtMost(usize, 1, reuse.MAX_BATCH);
    const stride: u32 = rng.intRangeAtMost(u32, 1, 3);
    // Eligible middle layers: 4..7 (0..3 and 8..11 are protected in SIM_LAYERS=12)
    const eligible_bits: u64 = (@as(u64, rng.intRangeAtMost(u8, 1, 0b1111))) << 4;
    const cfg = reuse.MlpReuseConfig{
        .reuse_layer_mask = eligible_bits,
        .stride = stride,
        .max_reuse_stride = 3,
    };
    try cfg.validate(SIM_LAYERS);

    var slots: [reuse.MAX_BATCH]SlotModel = undefined;
    var init_states: [reuse.MAX_BATCH]u64 = undefined;
    for (0..batch_size) |b| {
        const prefix_len: u32 = rng.intRangeAtMost(u32, 4, 24);
        const suffix_len: u32 = rng.intRangeAtMost(u32, 1, 16);
        const prompt_len = prefix_len + suffix_len;
        const eoc_trigger: u32 = rng.intRangeAtMost(u32, 2, @min(steps, 120));
        const st0 = mix64(seed ^ (@as(u64, b) *% 0x1234_5678_9ABC_DEF0));
        init_states[b] = st0;
        slots[b] = .{
            .prompt_len = prompt_len,
            .suffix_len = suffix_len,
            .eoc_trigger_step = eoc_trigger,
            .logical_state = st0,
        };
    }

    var state = reuse.MlpReuseState.init(cfg);

    // 1. Heterogeneous suffix prefill per slot
    state.setPrefill(true);
    var max_suffix: u32 = 0;
    for (0..batch_size) |b| {
        if (slots[b].suffix_len > max_suffix) max_suffix = slots[b].suffix_len;
    }
    for (0..max_suffix) |t| {
        for (0..batch_size) |b| {
            if (t >= slots[b].suffix_len) continue;
            const pos = slots[b].prompt_len - slots[b].suffix_len + @as(u32, @intCast(t));
            var h = mix64(slots[b].logical_state ^ pos);
            for (0..SIM_LAYERS) |l| {
                h = try stepSlotLayer(&slots[b], &state, b, l, pos, @intCast(t), true, h);
            }
            slots[b].logical_state = h;
        }
    }

    // 2. Lockstep batch decode with asynchronous EOC ramp & finished service pass
    state.setPrefill(false);
    var step: u32 = 0;
    while (step < steps) : (step += 1) {
        state.setStep(step);
        var all_finished = true;
        for (0..batch_size) |b| {
            if (!slots[b].finished) all_finished = false;
        }
        if (all_finished) break;

        for (0..batch_size) |b| {
            const frozen_logical_before = slots[b].logical_state;
            const frozen_out_before = slots[b].active_out_hash;

            // Active slot writes at `prompt_len + step`; finished slot runs service pass at `prompt_len`.
            const pos = if (slots[b].finished) slots[b].prompt_len else slots[b].prompt_len + step;
            var h = mix64(slots[b].logical_state ^ step);
            for (0..SIM_LAYERS) |l| {
                h = try stepSlotLayer(&slots[b], &state, b, l, pos, step, false, h);
            }

            if (slots[b].finished) {
                // Invariant 5: finished slot discards result and keeps logical state frozen.
                if (slots[b].logical_state != frozen_logical_before or slots[b].active_out_hash != frozen_out_before) {
                    return error.FinishedSlotStateMutated;
                }
            } else {
                slots[b].logical_state = h;
                slots[b].active_out_hash ^= mix64(h ^ (@as(u64, step) << 24));
                slots[b].active_steps += 1;

                if (!slots[b].eos_seen and step >= slots[b].eoc_trigger_step) {
                    slots[b].eos_seen = true;
                    slots[b].eos_ramp_left = SIM_EOC_RAMP_STEPS;
                }
                if (slots[b].eos_seen) {
                    if (slots[b].eos_ramp_left == 0) {
                        slots[b].finished = true;
                    } else {
                        slots[b].eos_ramp_left -= 1;
                    }
                }
            }
        }
    }

    // 3. Invariant 5: compare every batch slot against an isolated single-slot control run.
    var xor_hash: u64 = 0;
    for (0..batch_size) |b| {
        const expected_hash = try runSingleIsolatedControl(
            cfg,
            slots[b].prompt_len,
            slots[b].suffix_len,
            slots[b].eoc_trigger_step,
            init_states[b],
            steps,
        );
        if (slots[b].active_out_hash != expected_hash) {
            return error.BatchSlotIsolationViolated;
        }
        xor_hash ^= mix64(slots[b].active_out_hash ^ (@as(u64, b) *% 0x9E37_79B9));
    }

    return xor_hash;
}

pub fn main() !void {
    const n_seeds: u64 = 50;
    const n_steps: u32 = 500;
    var combined_xor: u64 = 0;

    for (0..n_seeds) |s| {
        const seed: u64 = 0x11E0_0000 +% s;
        const h1 = try runSeed(seed, n_steps);
        const h2 = try runSeed(seed, n_steps);
        if (h1 != h2) return error.NonDeterministicSim;
        combined_xor ^= h1;
    }

    std.debug.print(
        "tts_mlp_reuse_sim: PASS (seeds={d}, steps={d}, violations=0, xor_hash=0x{x:0>16})\n",
        .{ n_seeds, n_steps, combined_xor },
    );
}

test "dst: tts_mlp_reuse_sim 50 seeds x 500 steps" {
    const n_seeds: u64 = 50;
    const n_steps: u32 = 500;
    var combined_xor: u64 = 0;

    for (0..n_seeds) |s| {
        const seed: u64 = 0x11E0_0000 +% s;
        const h1 = try runSeed(seed, n_steps);
        const h2 = try runSeed(seed, n_steps);
        try std.testing.expectEqual(h1, h2);
        combined_xor ^= h1;
    }

    try std.testing.expect(combined_xor != 0);
}
