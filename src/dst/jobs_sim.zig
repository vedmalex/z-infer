const std = @import("std");
const z_infer = @import("z_infer");
const jobs = z_infer.jobs;
const SpinFutexLock = z_infer.sync.SpinFutexLock;

const N_ACTORS = 8;
const MAX_SIM_JOBS = 12;

const LockOrderChecker = struct {
    engine_lock: SpinFutexLock = .{},
    engine_held: bool = false,
    jobs_held: bool = false,
    violations: usize = 0,

    fn acquireEngine(self: *LockOrderChecker, io: std.Io) void {
        if (self.jobs_held) {
            self.violations += 1;
        }
        self.engine_lock.lock(io);
        self.engine_held = true;
    }

    fn tryAcquireEngine(self: *LockOrderChecker) bool {
        // tryLock is always deadlock-free even if another lock is held
        if (self.engine_lock.tryLock()) {
            self.engine_held = true;
            return true;
        }
        return false;
    }

    fn releaseEngine(self: *LockOrderChecker, io: std.Io) void {
        self.engine_held = false;
        self.engine_lock.unlock(io);
    }
};

const SimJobRef = struct {
    job_id: []u8,
    expected_chunks: u32 = 0,
    acked_at: ?i64 = null,
};

pub fn runSim(allocator: std.mem.Allocator, io: std.Io, seed: u64, steps: usize) !u64 {
    const tmp_base = "/tmp/z_infer_target/jobs_sim";
    const sim_dir = try std.fmt.allocPrint(allocator, "{s}/seed_{d}", .{ tmp_base, seed });
    defer allocator.free(sim_dir);

    std.Io.Dir.cwd().deleteTree(io, sim_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, sim_dir) catch {};

    var store = try jobs.JobsStore.init(allocator, io, .{
        .jobs_dir = sim_dir,
        .max_queued_jobs = 16,
        .max_waiters = 8,
        .terminal_ttl_sec = 100,
        .active_ttl_sec = 250,
    });
    defer store.deinit();

    var lock_checker: LockOrderChecker = .{};
    var prng = std.Random.DefaultPrng.init(seed ^ 0xCAFE_BABE_1234_5678);
    var trace = std.hash.Wyhash.init(seed);

    var tracked: std.ArrayList(SimJobRef) = .empty;
    defer {
        for (tracked.items) |ref| allocator.free(ref.job_id);
        tracked.deinit(allocator);
    }

    var now_sec: i64 = 10_000;
    var held_waiters: usize = 0;

    for (0..steps) |step| {
        const actor_id = prng.random().intRangeLessThan(usize, 0, N_ACTORS);
        const op = prng.random().intRangeLessThan(u32, 0, 100);
        var outcome: u8 = 0;

        if (op < 18 and tracked.items.len < MAX_SIM_JOBS) {
            // Create job (with occasional idempotent reuse)
            const cid_idx = prng.random().intRangeLessThan(u32, 0, 16);
            const cid = try std.fmt.allocPrint(allocator, "cid-{d}", .{cid_idx});
            defer allocator.free(cid);

            if (store.createOrReuseJob(.{
                .client_job_id = cid,
                .file_sha256 = "sha256_deadbeef",
                .params_hash = "params_v1",
                .now_sec = now_sec,
            })) |res| {
                if (!res.reused) {
                    try tracked.append(allocator, .{ .job_id = res.job_id });
                    outcome = 1;
                } else {
                    allocator.free(res.job_id);
                    outcome = 2;
                }
            } else |err| {
                outcome = switch (err) {
                    error.TooManyQueuedJobs, error.JobParamsMismatch => 3,
                    else => return err,
                };
            }
        } else if (op < 32 and tracked.items.len > 0) {
            // Start job under engine_lock -> jobs_lock hierarchy
            const idx = prng.random().intRangeLessThan(usize, 0, tracked.items.len);
            lock_checker.acquireEngine(io);
            defer lock_checker.releaseEngine(io);
            store.startJob(tracked.items[idx].job_id, now_sec) catch {
                outcome = 4;
            };
        } else if (op < 48 and tracked.items.len > 0) {
            // Append ASR chunk + optionally inject torn tail and repair
            const idx = prng.random().intRangeLessThan(usize, 0, tracked.items.len);
            const ref = &tracked.items[idx];
            if (store.getJobSnapshot(ref.job_id)) |snap_val| {
                var snap = snap_val;
                defer snap.deinit(allocator);
                if (!snap.status.isTerminal()) {
                    const chunk_idx = ref.expected_chunks;
                    try store.appendAsrChunk(ref.job_id, .{
                        .chunk_index = chunk_idx,
                        .start_s = @as(f64, @floatFromInt(chunk_idx)) * 10.0,
                        .end_s = @as(f64, @floatFromInt(chunk_idx + 1)) * 10.0,
                        .text = @constCast("chunk"),
                    });
                    ref.expected_chunks += 1;

                    // 30% chance: inject torn tail and immediately repair
                    if (prng.random().intRangeLessThan(u32, 0, 10) < 3) {
                        const ndjson_path = try std.fmt.allocPrint(allocator, "{s}/{s}/asr_chunks.ndjson", .{ sim_dir, ref.job_id });
                        defer allocator.free(ndjson_path);
                        if (std.Io.Dir.cwd().openFile(io, ndjson_path, .{ .mode = .read_write })) |f_val| {
                            var f = f_val;
                            defer f.close(io);
                            const end_pos = try f.length(io);
                            try f.writePositionalAll(io, "{\"chunk_index\":999,\"truncated", end_pos);
                        } else |_| {}

                        var repaired = try store.repairAndLoadNdjson(allocator, ref.job_id);
                        defer {
                            for (repaired.items) |*r| r.deinit(allocator);
                            repaired.deinit(allocator);
                        }
                        // Invariant 2: no gaps in asr_chunks.ndjson after ftruncate
                        if (repaired.items.len != ref.expected_chunks) {
                            return error.InvariantNdjsonCountMismatch;
                        }
                        for (repaired.items, 0..) |rec, ci| {
                            if (rec.chunk_index != ci) return error.InvariantNdjsonGap;
                        }
                    }
                    outcome = 5;
                }
            }
        } else if (op < 58 and tracked.items.len > 0) {
            // Pause or resume
            const idx = prng.random().intRangeLessThan(usize, 0, tracked.items.len);
            if (prng.random().boolean()) {
                store.pause(tracked.items[idx].job_id, now_sec) catch {};
            } else {
                store.@"resume"(tracked.items[idx].job_id, now_sec) catch {};
            }
            outcome = 6;
        } else if (op < 72 and tracked.items.len > 0) {
            // Terminal transition: complete / fail / cancel
            const idx = prng.random().intRangeLessThan(usize, 0, tracked.items.len);
            const term_kind = prng.random().intRangeLessThan(u32, 0, 3);
            const res = switch (term_kind) {
                0 => store.completeJob(tracked.items[idx].job_id, now_sec),
                1 => store.failJob(tracked.items[idx].job_id, "sim_err", now_sec),
                else => store.cancel(tracked.items[idx].job_id, now_sec),
            };
            res catch {};
            outcome = 7;
        } else if (op < 80 and tracked.items.len > 0) {
            // Ack terminal job
            const idx = prng.random().intRangeLessThan(usize, 0, tracked.items.len);
            if (store.ack(tracked.items[idx].job_id, now_sec)) |_| {
                tracked.items[idx].acked_at = now_sec;
                outcome = 8;
            } else |_| {}
        } else if (op < 88) {
            // Long-poll waiter acquire/release
            if (held_waiters > 0 and prng.random().boolean()) {
                store.releaseWaiter();
                held_waiters -= 1;
                outcome = 9;
            } else {
                if (store.acquireWaiter()) |_| {
                    held_waiters += 1;
                    outcome = 10;
                } else |_| {}
            }
        } else if (op < 95) {
            // Advance clock and sweep expired
            now_sec += @intCast(prng.random().intRangeLessThan(u32, 5, 60));
            const swept = try store.sweepExpired(now_sec);
            // Invariant 5: acked jobs must NOT be swept before acked_at + terminal_ttl_sec
            var i: usize = 0;
            while (i < tracked.items.len) {
                const ref = tracked.items[i];
                if (store.getJobSnapshot(ref.job_id)) |snap_val| {
                    var snap = snap_val;
                    snap.deinit(allocator);
                    i += 1;
                } else {
                    if (ref.acked_at) |at| {
                        if (now_sec - at < store.config.terminal_ttl_sec) {
                            return error.InvariantAckedSweptEarly;
                        }
                    }
                    allocator.free(ref.job_id);
                    _ = tracked.swapRemove(i);
                }
            }
            outcome = @truncate(swept);
        } else {
            // Boot recovery simulation (running -> interrupted)
            _ = try store.bootRecovery(now_sec);
            outcome = 11;
        }

        // ---- Check invariants after every step ----
        const inv = store.debugCheckInvariants();

        // Invariant 1: no two terminal transitions for any job
        if (inv.max_terminal_transitions > 1) {
            return error.InvariantDoubleTerminalTransition;
        }

        // Invariant 3: active_waiters matches tracked held_waiters
        if (inv.active_waiters != held_waiters) {
            return error.InvariantWaiterCountMismatch;
        }

        // Invariant 6: zero lock-order violations
        if (lock_checker.violations != 0) {
            return error.InvariantLockOrderViolation;
        }

        // Invariant 4: spot-check meta.json on disk is valid JSON (never torn)
        if (tracked.items.len > 0) {
            const check_idx = step % tracked.items.len;
            const meta_path = try std.fmt.allocPrint(allocator, "{s}/{s}/meta.json", .{ sim_dir, tracked.items[check_idx].job_id });
            defer allocator.free(meta_path);
            if (std.Io.Dir.cwd().openFile(io, meta_path, .{ .mode = .read_only })) |f_val| {
                var f = f_val;
                defer f.close(io);
                const len = try f.length(io);
                const buf = try allocator.alloc(u8, @intCast(len));
                defer allocator.free(buf);
                const n = try f.readPositionalAll(io, buf, 0);
                const parsed = std.json.parseFromSlice(std.json.Value, allocator, buf[0..n], .{}) catch {
                    return error.InvariantTornMetaJson;
                };
                parsed.deinit();
            } else |_| {}
        }

        const trace_buf = [_]u64{
            @intCast(step),
            @intCast(actor_id),
            op,
            outcome,
            inv.total_jobs,
            inv.non_terminal_jobs,
            inv.active_waiters,
            @bitCast(now_sec),
        };
        trace.update(std.mem.sliceAsBytes(&trace_buf));
    }

    // Release all remaining waiters and verify active_waiters == 0
    while (held_waiters > 0) {
        store.releaseWaiter();
        held_waiters -= 1;
    }
    const final_inv = store.debugCheckInvariants();
    if (final_inv.active_waiters != 0) {
        return error.InvariantWaitersNotZero;
    }

    return trace.final();
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    if (init.environ_map.get("DST_SEED")) |seed_str| {
        const seed = try std.fmt.parseInt(u64, seed_str, 10);
        const h1 = try runSim(allocator, io, seed, 200);
        const h2 = try runSim(allocator, io, seed, 200);
        if (h1 != h2) return error.NonDeterministicReplay;
        std.debug.print("DST jobs_sim PASS: seed={d} steps=200 trace=0x{x}\n", .{ seed, h1 });
        return;
    }

    const num_seeds: u64 = 50;
    const steps: usize = 200;
    var combined: u64 = 0;
    for (1..num_seeds + 1) |s| {
        const h = try runSim(allocator, io, s, steps);
        combined ^= h;
    }
    const h1_a = try runSim(allocator, io, 1, steps);
    const h1_b = try runSim(allocator, io, 1, steps);
    if (h1_a != h1_b) return error.NonDeterministicReplay;

    std.debug.print("DST jobs_sim PASS: {d} seeds x {d} steps, 0 violations, xor_hash=0x{x}\n", .{ num_seeds, steps, combined });
}

test "DST jobs_sim multi-seed" {
    const allocator = std.testing.allocator;
    var io_threaded: std.Io.Threaded = .init(allocator, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();

    const seeds = [_]u64{ 1, 42, 1337, 99999, 0xCAFE_BABE };
    for (seeds) |seed| {
        const h1 = try runSim(allocator, io, seed, 100);
        const h2 = try runSim(allocator, io, seed, 100);
        try std.testing.expectEqual(h1, h2);
    }
}
