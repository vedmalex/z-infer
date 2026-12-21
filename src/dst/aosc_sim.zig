const std = @import("std");
const nd = @import("z_infer").nemotron_diarization;

const D_MODEL: usize = 8;
const NUM_SPEAKERS: usize = 4;
const SPKCACHE_LEN: usize = 16;
const SIL_FRAMES_PER_SPK: usize = 1;
const SIL_SENTINEL: f32 = -777.0;

pub fn runSim(allocator: std.mem.Allocator, seed: u64, steps: usize) !u64 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var sil_emb: [D_MODEL]f32 = @splat(SIL_SENTINEL);

    var cache_embs = try allocator.alloc(f32, 0);
    defer allocator.free(cache_embs);
    var cache_preds = try allocator.alloc(f32, 0);
    defer allocator.free(cache_preds);
    var cache_n: usize = 0;

    var trace = std.hash.Wyhash.init(seed);
    var frame_id: u32 = 0;

    for (0..steps) |step| {
        const chunk_len: usize = rng.intRangeAtMost(usize, 1, 24);
        const total_in = cache_n + chunk_len;

        const inp_embs = try allocator.alloc(f32, total_in * D_MODEL);
        defer allocator.free(inp_embs);
        const inp_preds = try allocator.alloc(f32, total_in * NUM_SPEAKERS);
        defer allocator.free(inp_preds);

        if (cache_n > 0) {
            @memcpy(inp_embs[0 .. cache_n * D_MODEL], cache_embs[0 .. cache_n * D_MODEL]);
            @memcpy(inp_preds[0 .. cache_n * NUM_SPEAKERS], cache_preds[0 .. cache_n * NUM_SPEAKERS]);
        }

        // Generate randomized chunk frames
        const mode = rng.intRangeLessThan(u8, 0, 5);
        for (0..chunk_len) |i| {
            const dst_idx = cache_n + i;
            frame_id +%= 1;
            for (0..D_MODEL) |d| {
                inp_embs[dst_idx * D_MODEL + d] = if (d == 0)
                    @floatFromInt(frame_id)
                else
                    rng.float(f32) * 2.0 - 1.0;
            }
            for (0..NUM_SPEAKERS) |s| {
                inp_preds[dst_idx * NUM_SPEAKERS + s] = switch (mode) {
                    0 => rng.float(f32) * 0.2, // all below threshold
                    1 => 0.8 + rng.float(f32) * 0.2, // all high overlap
                    2 => if (s == (step % NUM_SPEAKERS)) 0.9 else 0.02, // single dominant speaker
                    else => rng.float(f32), // uniform [0, 1)
                };
            }
        }

        const sil_per_spk: usize = if (step % 17 == 0) 0 else SIL_FRAMES_PER_SPK;
        const res = try nd.compressSpkcacheAosc(
            allocator,
            inp_embs,
            inp_preds,
            total_in,
            D_MODEL,
            NUM_SPEAKERS,
            SPKCACHE_LEN,
            &sil_emb,
            0.25,
            0.05,
            sil_per_spk,
        );

        // Invariant 1: bounded length
        if (res.n_frames > SPKCACHE_LEN) return error.InvariantCacheOverflow;
        if (res.embs.len != res.n_frames * D_MODEL) return error.InvariantEmbsLengthMismatch;
        if (res.preds.len != res.n_frames * NUM_SPEAKERS) return error.InvariantPredsLengthMismatch;

        // Invariant 2: all values finite; silence rows have exact zero preds
        var sil_count: usize = 0;
        for (0..res.n_frames) |t| {
            const e_row = res.embs[t * D_MODEL ..][0..D_MODEL];
            const p_row = res.preds[t * NUM_SPEAKERS ..][0..NUM_SPEAKERS];
            for (e_row) |v| {
                if (!std.math.isFinite(v)) return error.InvariantNonFiniteEmb;
            }
            for (p_row) |v| {
                if (!std.math.isFinite(v) or v < 0.0 or v > 1.0) return error.InvariantInvalidPred;
            }
            if (e_row[0] == SIL_SENTINEL) {
                sil_count += 1;
                for (p_row) |v| {
                    if (v != 0.0) return error.InvariantNonZeroSilPred;
                }
            }
        }

        const step_hash = [_]u64{
            @intCast(step),
            @intCast(total_in),
            @intCast(res.n_frames),
            @intCast(sil_count),
            if (res.n_frames > 0) @as(u32, @bitCast(res.embs[0])) else 0,
        };
        trace.update(std.mem.sliceAsBytes(&step_hash));

        allocator.free(cache_embs);
        allocator.free(cache_preds);
        cache_embs = res.embs;
        cache_preds = res.preds;
        cache_n = res.n_frames;
    }

    return trace.final();
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    if (init.environ_map.get("DST_SEED")) |seed_str| {
        const seed = try std.fmt.parseInt(u64, seed_str, 10);
        const h1 = try runSim(allocator, seed, 200);
        const h2 = try runSim(allocator, seed, 200);
        if (h1 != h2) return error.NonDeterministicReplay;
        std.debug.print("DST AOSC PASS: seed={d} steps=200 trace=0x{x}\n", .{ seed, h1 });
        return;
    }

    const num_seeds: u64 = 50;
    const steps: usize = 200;
    var combined: u64 = 0;
    for (1..num_seeds + 1) |s| {
        const h = try runSim(allocator, s, steps);
        combined ^= h;
    }
    const h1_a = try runSim(allocator, 1, steps);
    const h1_b = try runSim(allocator, 1, steps);
    if (h1_a != h1_b) return error.NonDeterministicReplay;

    std.debug.print("DST AOSC PASS: {d} seeds x {d} steps, 0 violations, xor_hash=0x{x}\n", .{ num_seeds, steps, combined });
}

test "DST aosc multi-seed" {
    const allocator = std.testing.allocator;
    const seeds = [_]u64{ 1, 42, 1337, 99999, 0xCAFE_BABE };
    for (seeds) |seed| {
        const h1 = try runSim(allocator, seed, 100);
        const h2 = try runSim(allocator, seed, 100);
        try std.testing.expectEqual(h1, h2);
    }
}
