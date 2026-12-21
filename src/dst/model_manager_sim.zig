const std = @import("std");
const mm = @import("model_manager");

const N_ACTORS = 16;
const N_MODELS = 8;
const MEMORY_BUDGET: usize = 600;
const TTL_NS: u64 = 500;
const LIVE_MAGIC: u64 = 0x5A49_4E46_4552_4C56;

const SimClock = struct {
    ns: u64 = 1_000,

    fn read(ctx: *anyopaque) u64 {
        const self: *SimClock = @ptrCast(@alignCast(ctx));
        return self.ns;
    }

    fn advance(self: *SimClock, delta: u64) void {
        self.ns +|= delta;
    }
};

const SimModel = struct {
    magic: u64,
    model_idx: usize,
    bytes: usize,
    live_counter: *usize,
};

const SimLoader = struct {
    prng: std.Random.DefaultPrng,
    live_models: usize = 0,
    faults_injected: u64 = 0,

    fn init(seed: u64) SimLoader {
        return .{
            .prng = std.Random.DefaultPrng.init(seed ^ 0xA5A5_5A5A_1234_5678),
        };
    }

    fn load(ctx: *anyopaque, allocator: std.mem.Allocator, spec: mm.ModelSpec) anyerror!mm.LoadedHandle {
        const self: *SimLoader = @ptrCast(@alignCast(ctx));
        const r = self.prng.random().intRangeLessThan(u32, 0, 100);
        if (r < 12) {
            self.faults_injected += 1;
            return error.OutOfMemory;
        }
        if (r < 20) {
            self.faults_injected += 1;
            return error.FileNotFound;
        }

        const m = try allocator.create(SimModel);
        m.* = .{
            .magic = LIVE_MAGIC,
            .model_idx = @intCast(spec.id[spec.id.len - 1] - '0'),
            .bytes = spec.estimated_bytes,
            .live_counter = &self.live_models,
        };
        self.live_models += 1;
        return .{
            .ptr = @ptrCast(m),
            .bytes = spec.estimated_bytes,
            .deinit_fn = destroySimModel,
        };
    }

    fn destroySimModel(ptr: *anyopaque, allocator: std.mem.Allocator) void {
        const m: *SimModel = @ptrCast(@alignCast(ptr));
        std.debug.assert(m.magic == LIVE_MAGIC);
        m.magic = 0;
        m.live_counter.* -= 1;
        allocator.destroy(m);
    }
};

const Actor = struct {
    id: usize,
    prng: std.Random.DefaultPrng,
    held_lease: ?mm.Lease = null,
    held_model_idx: usize = 0,
};

const MODEL_IDS = [N_MODELS][]const u8{
    "model-0", "model-1", "model-2", "model-3",
    "model-4", "model-5", "model-6", "model-7",
};

const MODEL_SIZES = [N_MODELS]usize{
    100, 150, 200, 250, 120, 180, 220, 160,
};

pub fn runSim(allocator: std.mem.Allocator, seed: u64, steps: usize) !u64 {
    var clock = SimClock{};
    var loader = SimLoader.init(seed);
    var mgr = mm.ModelManager.init(allocator, .{
        .memory_budget_bytes = MEMORY_BUDGET,
        .ttl_ns = TTL_NS,
        .clock = SimClock.read,
        .clock_ctx = &clock,
        .loader = SimLoader.load,
        .loader_ctx = &loader,
    });

    for (0..N_MODELS) |i| {
        try mgr.register(.{
            .id = MODEL_IDS[i],
            .kind = @enumFromInt(i % 5),
            .path = MODEL_IDS[i],
            .estimated_bytes = MODEL_SIZES[i],
        });
    }

    var actors: [N_ACTORS]Actor = undefined;
    for (0..N_ACTORS) |i| {
        actors[i] = .{
            .id = i,
            .prng = std.Random.DefaultPrng.init(seed +% (@as(u64, @intCast(i + 1)) *% 0x9E37_79B9_7F4A_7C15)),
        };
    }

    var sched_prng = std.Random.DefaultPrng.init(seed ^ 0xDEAD_BEEF_CAFE_BABE);
    var trace = std.hash.Wyhash.init(seed);

    for (0..steps) |step| {
        const actor_idx = sched_prng.random().intRangeLessThan(usize, 0, N_ACTORS);
        const actor = &actors[actor_idx];
        const op = actor.prng.random().intRangeLessThan(u32, 0, 100);

        var op_code: u8 = 0;
        var outcome: u8 = 0;

        if (op < 45) {
            // Acquire (if not already holding)
            op_code = 1;
            if (actor.held_lease == null) {
                const m_idx = actor.prng.random().intRangeLessThan(usize, 0, N_MODELS);
                if (mgr.acquire(MODEL_IDS[m_idx])) |lease| {
                    actor.held_lease = lease;
                    actor.held_model_idx = m_idx;
                    outcome = 1;
                } else |err| {
                    outcome = switch (err) {
                        error.MemoryBudgetExceeded => 2,
                        error.OutOfMemory => 3,
                        error.FileNotFound => 4,
                        else => return err,
                    };
                }
            } else {
                outcome = 5;
            }
        } else if (op < 78) {
            // Release (including occasional double-release to test idempotency)
            op_code = 2;
            if (actor.held_lease) |*lease| {
                lease.release();
                if (actor.prng.random().boolean()) {
                    lease.release(); // idempotent second call
                }
                actor.held_lease = null;
                outcome = 1;
            }
        } else if (op < 88) {
            // Unload random model
            op_code = 3;
            const m_idx = actor.prng.random().intRangeLessThan(usize, 0, N_MODELS);
            if (mgr.unload(MODEL_IDS[m_idx])) |_| {
                outcome = 1;
            } else |err| {
                outcome = switch (err) {
                    error.LeaseOutstanding => 2,
                    else => return err,
                };
            }
        } else if (op < 95) {
            // Advance clock
            op_code = 4;
            const delta = actor.prng.random().intRangeLessThan(u64, 1, 300);
            clock.advance(delta);
            outcome = @truncate(delta);
        } else {
            // Explicit TTL eviction
            op_code = 5;
            const evicted = mgr.evictExpired();
            outcome = @truncate(evicted);
        }

        // ---- Check ALL invariants after EVERY step ----
        const st = mgr.stats();
        const inv = mgr.debugCheckInvariants();

        // Invariant 1: idle resident bytes (and total resident bytes) <= budget
        if (inv.idle_resident_bytes > MEMORY_BUDGET or st.resident_bytes > MEMORY_BUDGET) {
            return error.InvariantBudgetExceeded;
        }

        // Invariant 2: active leases never evicted & refcounts match held leases
        var held_count: usize = 0;
        for (&actors) |*a| {
            if (a.held_lease) |lease| {
                held_count += 1;
                const m: *SimModel = @ptrCast(@alignCast(lease.ptr));
                if (m.magic != LIVE_MAGIC or m.model_idx != a.held_model_idx) {
                    return error.InvariantActiveLeaseEvicted;
                }
            }
        }
        if (held_count != st.active_leases or held_count != inv.active_refcount_sum) {
            return error.InvariantLeaseCountMismatch;
        }

        // Invariant 3: no .loading residue after fault
        if (inv.loading_count != 0) {
            return error.InvariantLoadingResidue;
        }

        // Invariant 3b: resident_count matches live_models allocated by SimLoader
        if (st.resident_count != loader.live_models) {
            return error.InvariantResidentCountMismatch;
        }

        // Hash step trace for replay determinism
        const trace_buf = [_]u64{
            @intCast(step),
            @intCast(actor_idx),
            op_code,
            outcome,
            st.resident_count,
            st.resident_bytes,
            st.active_leases,
            st.total_loads,
            st.total_evictions,
            clock.ns,
        };
        trace.update(std.mem.sliceAsBytes(&trace_buf));
    }

    // Release all remaining leases before deinit
    for (&actors) |*a| {
        if (a.held_lease) |*lease| {
            lease.release();
            a.held_lease = null;
        }
    }

    const final_stats = mgr.stats();
    if (final_stats.total_loads == 0 or final_stats.total_evictions == 0) {
        return error.InvariantInsufficientCoverage;
    }

    try mgr.deinit();
    if (loader.live_models != 0) {
        return error.InvariantLeakedModels;
    }

    return trace.final();
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    if (init.environ_map.get("DST_SEED")) |seed_str| {
        const seed = try std.fmt.parseInt(u64, seed_str, 10);
        const h1 = try runSim(allocator, seed, 1000);
        const h2 = try runSim(allocator, seed, 1000);
        if (h1 != h2) return error.NonDeterministicReplay;
        std.debug.print("DST PASS: seed={d} steps=1000 trace=0x{x}\n", .{ seed, h1 });
        return;
    }

    const num_seeds: u64 = 50;
    const steps: usize = 1000;
    var combined: u64 = 0;
    for (1..num_seeds + 1) |s| {
        const h = try runSim(allocator, s, steps);
        combined ^= h;
    }
    // Verify replay determinism on seed 1
    const h1_a = try runSim(allocator, 1, steps);
    const h1_b = try runSim(allocator, 1, steps);
    if (h1_a != h1_b) return error.NonDeterministicReplay;

    std.debug.print("DST PASS: {d} seeds x {d} steps, 0 violations, xor_hash=0x{x}\n", .{ num_seeds, steps, combined });
}

test "DST model_manager multi-seed" {
    const allocator = std.testing.allocator;
    const seeds = [_]u64{ 1, 42, 1337, 99999, 0xCAFE_BABE };
    for (seeds) |seed| {
        const h1 = try runSim(allocator, seed, 300);
        const h2 = try runSim(allocator, seed, 300);
        try std.testing.expectEqual(h1, h2);
    }
}
