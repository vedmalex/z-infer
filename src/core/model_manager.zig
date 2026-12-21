const std = @import("std");

pub const ModelKind = enum {
    embedding,
    vad,
    diarization,
    stt,
    tts,
};

pub const ModelSpec = struct {
    id: []const u8,
    kind: ModelKind,
    path: []const u8,
    estimated_bytes: usize,
};

pub const EntryState = enum {
    absent,
    loading,
    ready,
    failed,
};

pub const LoadedHandle = struct {
    ptr: *anyopaque,
    bytes: usize,
    deinit_fn: *const fn (*anyopaque, std.mem.Allocator) void,
};

pub const LoaderFn = *const fn (ctx: *anyopaque, allocator: std.mem.Allocator, spec: ModelSpec) anyerror!LoadedHandle;
pub const ClockFn = *const fn (ctx: *anyopaque) u64;

pub const ManagerConfig = struct {
    memory_budget_bytes: usize,
    ttl_ns: u64 = 0,
    clock: ClockFn,
    clock_ctx: *anyopaque,
    loader: LoaderFn,
    loader_ctx: *anyopaque,
    io: ?std.Io = null,
};

pub const Error = error{
    DuplicateModel,
    UnknownModel,
    MemoryBudgetExceeded,
    LeaseOutstanding,
    LeakedLeases,
};

pub const Stats = struct {
    resident_count: usize,
    resident_bytes: usize,
    active_leases: usize,
    total_loads: u64,
    total_evictions: u64,
};

pub const Lease = struct {
    slot: u32,
    generation: u32,
    ptr: *anyopaque,
    manager: *ModelManager,
    released: bool = false,

    pub fn release(self: *Lease) void {
        if (self.released) return;
        self.released = true;
        self.manager.releaseLease(self.slot, self.generation);
    }
};

/// Lightweight spin-then-futex lock (Zig 0.17.1: no std.Thread.Mutex).
const SpinFutexLock = struct {
    // 0 = unlocked, 1 = locked (no waiters), 2 = locked (waiters present)
    state: std.atomic.Value(u32) = .init(0),

    fn lock(self: *SpinFutexLock, io: ?std.Io) void {
        if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;

        var spins: u32 = 0;
        while (spins < 64) : (spins += 1) {
            std.atomic.spinLoopHint();
            if (self.state.load(.monotonic) == 0) {
                if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
            }
        }

        while (true) {
            const prev = self.state.swap(2, .acquire);
            if (prev == 0) return;
            if (io) |i| {
                i.futexWaitUncancelable(u32, &self.state.raw, 2);
            } else {
                std.Thread.yield() catch std.atomic.spinLoopHint();
            }
        }
    }

    fn unlock(self: *SpinFutexLock, io: ?std.Io) void {
        if (self.state.swap(0, .release) == 2) {
            if (io) |i| {
                i.futexWake(u32, &self.state.raw, 1);
            }
        }
    }
};

const Entry = struct {
    spec: ModelSpec,
    state: EntryState = .absent,
    handle: ?LoadedHandle = null,
    refcount: u32 = 0,
    generation: u32 = 0,
    last_used_ns: u64 = 0,
    wait_seq: std.atomic.Value(u32) = .init(0),
};

const EvictBatch = struct {
    items: [32]LoadedHandle = undefined,
    len: usize = 0,

    fn push(self: *EvictBatch, h: LoadedHandle) bool {
        if (self.len >= self.items.len) return false;
        self.items[self.len] = h;
        self.len += 1;
        return true;
    }

    fn freeAll(self: *EvictBatch, allocator: std.mem.Allocator) void {
        for (self.items[0..self.len]) |h| {
            h.deinit_fn(h.ptr, allocator);
        }
        self.len = 0;
    }
};

pub const ModelManager = struct {
    allocator: std.mem.Allocator,
    config: ManagerConfig,
    mu: SpinFutexLock = .{},
    entries: std.ArrayListUnmanaged(*Entry) = .empty,
    index: std.StringHashMapUnmanaged(u32) = .empty,

    resident_count: usize = 0,
    resident_bytes: usize = 0,
    active_leases: usize = 0,
    total_loads: u64 = 0,
    total_evictions: u64 = 0,
    next_expiry_ns: u64 = std.math.maxInt(u64),

    pub fn init(allocator: std.mem.Allocator, config: ManagerConfig) ModelManager {
        return .{
            .allocator = allocator,
            .config = config,
        };
    }

    pub fn deinit(self: *ModelManager) !void {
        self.mu.lock(self.config.io);
        for (self.entries.items) |e| {
            if (e.refcount > 0 or e.state == .loading) {
                self.mu.unlock(self.config.io);
                return error.LeakedLeases;
            }
        }

        // Drain resident handles in batches so deinit_fn runs outside the lock
        // without heap allocation.
        while (true) {
            var batch: EvictBatch = .{};
            var more = false;
            for (self.entries.items) |e| {
                if (e.handle) |h| {
                    if (!batch.push(h)) {
                        more = true;
                        break;
                    }
                    e.handle = null;
                    e.state = .absent;
                    self.resident_count -= 1;
                    self.resident_bytes -= h.bytes;
                }
            }
            if (!more) {
                for (self.entries.items) |e| {
                    self.allocator.free(e.spec.id);
                    self.allocator.free(e.spec.path);
                    self.allocator.destroy(e);
                }
                self.entries.deinit(self.allocator);
                self.index.deinit(self.allocator);
                self.mu.unlock(self.config.io);
                batch.freeAll(self.allocator);
                return;
            }
            self.mu.unlock(self.config.io);
            batch.freeAll(self.allocator);
            self.mu.lock(self.config.io);
        }
    }

    pub fn register(self: *ModelManager, spec: ModelSpec) !void {
        self.mu.lock(self.config.io);
        defer self.mu.unlock(self.config.io);

        if (self.index.contains(spec.id)) {
            return error.DuplicateModel;
        }

        const id_copy = try self.allocator.dupe(u8, spec.id);
        errdefer self.allocator.free(id_copy);

        const path_copy = try self.allocator.dupe(u8, spec.path);
        errdefer self.allocator.free(path_copy);

        const entry = try self.allocator.create(Entry);
        errdefer self.allocator.destroy(entry);
        entry.* = .{
            .spec = .{
                .id = id_copy,
                .kind = spec.kind,
                .path = path_copy,
                .estimated_bytes = spec.estimated_bytes,
            },
        };

        const slot: u32 = @intCast(self.entries.items.len);
        try self.entries.append(self.allocator, entry);
        errdefer _ = self.entries.pop();

        try self.index.put(self.allocator, id_copy, slot);
    }

    pub fn acquire(self: *ModelManager, id: []const u8) !Lease {
        var ttl_batch: EvictBatch = .{};
        self.mu.lock(self.config.io);
        if (self.config.ttl_ns > 0 and self.next_expiry_ns != std.math.maxInt(u64)) {
            const t_now = self.now();
            if (t_now >= self.next_expiry_ns) {
                _ = self.evictExpiredLocked(t_now, &ttl_batch);
            }
        }

        const slot = self.index.get(id) orelse {
            self.mu.unlock(self.config.io);
            ttl_batch.freeAll(self.allocator);
            return error.UnknownModel;
        };

        while (true) {
            const entry = self.entries.items[slot];
            switch (entry.state) {
                .ready => {
                    entry.refcount += 1;
                    self.active_leases += 1;
                    const lease = Lease{
                        .slot = slot,
                        .generation = entry.generation,
                        .ptr = entry.handle.?.ptr,
                        .manager = self,
                        .released = false,
                    };
                    self.mu.unlock(self.config.io);
                    ttl_batch.freeAll(self.allocator);
                    return lease;
                },
                .loading => {
                    const seq = entry.wait_seq.load(.acquire);
                    const wait_ptr = &entry.wait_seq.raw;
                    self.mu.unlock(self.config.io);
                    ttl_batch.freeAll(self.allocator);
                    self.waitOnSeq(wait_ptr, seq);
                    self.mu.lock(self.config.io);
                    continue;
                },
                .absent, .failed => {
                    // Make room in budget for estimated_bytes before calling loader.
                    var pre_batch: EvictBatch = .{};
                    switch (self.evictLruLocked(entry.spec.estimated_bytes, &pre_batch)) {
                        .satisfied => {},
                        .batch_full => {
                            self.mu.unlock(self.config.io);
                            ttl_batch.freeAll(self.allocator);
                            pre_batch.freeAll(self.allocator);
                            self.mu.lock(self.config.io);
                            continue;
                        },
                        .budget_exceeded => {
                            self.mu.unlock(self.config.io);
                            ttl_batch.freeAll(self.allocator);
                            pre_batch.freeAll(self.allocator);
                            return error.MemoryBudgetExceeded;
                        },
                    }

                    entry.state = .loading;
                    const spec_copy = entry.spec;
                    self.mu.unlock(self.config.io);

                    // Free any TTL/LRU-evicted handles outside the lock.
                    ttl_batch.freeAll(self.allocator);
                    pre_batch.freeAll(self.allocator);

                    // Call user loader OUTSIDE the lock.
                    const load_res = self.config.loader(self.config.loader_ctx, self.allocator, spec_copy);

                    self.mu.lock(self.config.io);
                    const e_after = self.entries.items[slot];

                    const handle = load_res catch |err| {
                        e_after.state = .failed;
                        _ = e_after.wait_seq.fetchAdd(1, .release);
                        const wake_ptr = &e_after.wait_seq.raw;
                        self.mu.unlock(self.config.io);
                        self.wakeAll(wake_ptr);
                        return err;
                    };

                    // Re-check budget with actual loaded bytes (may exceed estimated_bytes).
                    var post_batch: EvictBatch = .{};
                    while (true) {
                        switch (self.evictLruLocked(handle.bytes, &post_batch)) {
                            .satisfied => break,
                            .batch_full => {
                                self.mu.unlock(self.config.io);
                                post_batch.freeAll(self.allocator);
                                self.mu.lock(self.config.io);
                            },
                            .budget_exceeded => {
                                e_after.state = .failed;
                                _ = e_after.wait_seq.fetchAdd(1, .release);
                                const wake_ptr = &e_after.wait_seq.raw;
                                self.mu.unlock(self.config.io);
                                self.wakeAll(wake_ptr);
                                post_batch.freeAll(self.allocator);
                                handle.deinit_fn(handle.ptr, self.allocator);
                                return error.MemoryBudgetExceeded;
                            },
                        }
                    }

                    e_after.state = .ready;
                    e_after.handle = handle;
                    e_after.generation +%= 1;
                    e_after.refcount = 1;
                    e_after.last_used_ns = self.now();
                    self.resident_count += 1;
                    self.resident_bytes += handle.bytes;
                    self.active_leases += 1;
                    self.total_loads += 1;
                    _ = e_after.wait_seq.fetchAdd(1, .release);
                    const wake_ptr = &e_after.wait_seq.raw;
                    const lease = Lease{
                        .slot = slot,
                        .generation = e_after.generation,
                        .ptr = handle.ptr,
                        .manager = self,
                        .released = false,
                    };
                    self.mu.unlock(self.config.io);
                    self.wakeAll(wake_ptr);
                    post_batch.freeAll(self.allocator);
                    return lease;
                },
            }
        }
    }

    pub fn unload(self: *ModelManager, id: []const u8) !void {
        self.mu.lock(self.config.io);
        const slot = self.index.get(id) orelse {
            self.mu.unlock(self.config.io);
            return error.UnknownModel;
        };

        const entry = self.entries.items[slot];
        if (entry.refcount > 0 or entry.state == .loading) {
            self.mu.unlock(self.config.io);
            return error.LeaseOutstanding;
        }

        var evicted: ?LoadedHandle = null;
        if (entry.state == .ready) {
            evicted = entry.handle;
            entry.handle = null;
            entry.state = .absent;
            if (evicted) |h| {
                self.resident_count -= 1;
                self.resident_bytes -= h.bytes;
                self.total_evictions += 1;
            }
        }
        self.mu.unlock(self.config.io);

        if (evicted) |h| {
            h.deinit_fn(h.ptr, self.allocator);
        }
    }

    pub fn evictExpired(self: *ModelManager) usize {
        if (self.config.ttl_ns == 0) return 0;

        var total_evicted: usize = 0;
        while (true) {
            var batch: EvictBatch = .{};
            self.mu.lock(self.config.io);
            if (self.next_expiry_ns == std.math.maxInt(u64)) {
                self.mu.unlock(self.config.io);
                break;
            }
            const t_now = self.now();
            if (t_now < self.next_expiry_ns) {
                self.mu.unlock(self.config.io);
                break;
            }
            const res = self.evictExpiredLocked(t_now, &batch);
            total_evicted += res.evicted;
            self.mu.unlock(self.config.io);
            batch.freeAll(self.allocator);
            if (!res.more) break;
        }
        return total_evicted;
    }

    fn evictExpiredLocked(self: *ModelManager, t_now: u64, batch: *EvictBatch) struct { evicted: usize, more: bool } {
        var evicted: usize = 0;
        var next_exp: u64 = std.math.maxInt(u64);
        for (self.entries.items) |e| {
            if (e.state == .ready and e.refcount == 0) {
                if (t_now >= e.last_used_ns and (t_now - e.last_used_ns) >= self.config.ttl_ns) {
                    const h = e.handle.?;
                    if (!batch.push(h)) {
                        return .{ .evicted = evicted, .more = true };
                    }
                    e.handle = null;
                    e.state = .absent;
                    self.resident_count -= 1;
                    self.resident_bytes -= h.bytes;
                    self.total_evictions += 1;
                    evicted += 1;
                } else {
                    const exp = e.last_used_ns +| self.config.ttl_ns;
                    if (exp < next_exp) next_exp = exp;
                }
            }
        }
        self.next_expiry_ns = next_exp;
        return .{ .evicted = evicted, .more = false };
    }

    pub fn stats(self: *ModelManager) Stats {
        self.mu.lock(self.config.io);
        defer self.mu.unlock(self.config.io);
        return .{
            .resident_count = self.resident_count,
            .resident_bytes = self.resident_bytes,
            .active_leases = self.active_leases,
            .total_loads = self.total_loads,
            .total_evictions = self.total_evictions,
        };
    }

    /// Diagnostic helper for DST invariant checks.
    pub fn debugCheckInvariants(self: *ModelManager) struct {
        loading_count: usize,
        idle_resident_bytes: usize,
        active_resident_bytes: usize,
        active_refcount_sum: usize,
    } {
        self.mu.lock(self.config.io);
        defer self.mu.unlock(self.config.io);
        var loading_count: usize = 0;
        var idle_bytes: usize = 0;
        var active_bytes: usize = 0;
        var ref_sum: usize = 0;
        for (self.entries.items) |e| {
            if (e.state == .loading) loading_count += 1;
            if (e.state == .ready) {
                const b = e.handle.?.bytes;
                if (e.refcount == 0) {
                    idle_bytes += b;
                } else {
                    active_bytes += b;
                }
            }
            ref_sum += e.refcount;
        }
        return .{
            .loading_count = loading_count,
            .idle_resident_bytes = idle_bytes,
            .active_resident_bytes = active_bytes,
            .active_refcount_sum = ref_sum,
        };
    }

    fn releaseLease(self: *ModelManager, slot: u32, generation: u32) void {
        var ttl_batch: EvictBatch = .{};
        self.mu.lock(self.config.io);
        var t_now_opt: ?u64 = null;
        if (slot < self.entries.items.len) {
            const entry = self.entries.items[slot];
            if (entry.generation == generation and entry.refcount > 0) {
                entry.refcount -= 1;
                self.active_leases -= 1;
                if (entry.refcount == 0) {
                    const t_now = self.now();
                    t_now_opt = t_now;
                    entry.last_used_ns = t_now;
                    if (self.config.ttl_ns > 0) {
                        const exp = t_now +| self.config.ttl_ns;
                        if (exp < self.next_expiry_ns) self.next_expiry_ns = exp;
                    }
                }
            }
        }
        if (self.config.ttl_ns > 0 and self.next_expiry_ns != std.math.maxInt(u64)) {
            const t_now = t_now_opt orelse self.now();
            if (t_now >= self.next_expiry_ns) {
                _ = self.evictExpiredLocked(t_now, &ttl_batch);
            }
        }
        self.mu.unlock(self.config.io);
        ttl_batch.freeAll(self.allocator);
    }

    const EvictResult = enum {
        satisfied,
        batch_full,
        budget_exceeded,
    };

    /// Evicts idle (.ready, refcount == 0) entries in LRU order until
    /// `self.resident_bytes + needed_bytes <= budget` (or budget == 0).
    /// Returns `.satisfied` if budget is met, `.batch_full` if the batch filled
    /// before budget was met (caller should unlock, free batch, re-lock, and retry),
    /// or `.budget_exceeded` if no idle victims remain.
    fn evictLruLocked(self: *ModelManager, needed_bytes: usize, batch: *EvictBatch) EvictResult {
        const budget = self.config.memory_budget_bytes;
        if (budget == 0) return .satisfied;
        if (needed_bytes > budget) return .budget_exceeded;

        while (self.resident_bytes + needed_bytes > budget) {
            var victim_idx: ?usize = null;
            var oldest_ns: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |e, i| {
                if (e.state == .ready and e.refcount == 0) {
                    if (victim_idx == null or e.last_used_ns < oldest_ns) {
                        oldest_ns = e.last_used_ns;
                        victim_idx = i;
                    }
                }
            }
            const idx = victim_idx orelse return .budget_exceeded;
            const victim = self.entries.items[idx];
            const h = victim.handle.?;
            if (!batch.push(h)) return .batch_full;
            victim.handle = null;
            victim.state = .absent;
            self.resident_count -= 1;
            self.resident_bytes -= h.bytes;
            self.total_evictions += 1;
        }
        return .satisfied;
    }

    inline fn now(self: *const ModelManager) u64 {
        return self.config.clock(self.config.clock_ctx);
    }

    fn waitOnSeq(self: *const ModelManager, ptr: *u32, expected: u32) void {
        var spins: u32 = 0;
        while (spins < 64) : (spins += 1) {
            if (@atomicLoad(u32, ptr, .acquire) != expected) return;
            std.atomic.spinLoopHint();
        }
        if (self.config.io) |io| {
            io.futexWaitUncancelable(u32, ptr, expected);
        } else {
            std.Thread.yield() catch std.atomic.spinLoopHint();
        }
    }

    fn wakeAll(self: *const ModelManager, ptr: *u32) void {
        if (self.config.io) |io| {
            io.futexWake(u32, ptr, std.math.maxInt(u32));
        }
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

const TestClock = struct {
    ns: u64 = 1_000,

    fn read(ctx: *anyopaque) u64 {
        const self: *TestClock = @ptrCast(@alignCast(ctx));
        return self.ns;
    }
};

const TestModel = struct {
    id_hash: u64,
    bytes: usize,
};

const TestLoader = struct {
    fail_next: bool = false,
    load_count: usize = 0,

    fn load(ctx: *anyopaque, allocator: std.mem.Allocator, spec: ModelSpec) anyerror!LoadedHandle {
        const self: *TestLoader = @ptrCast(@alignCast(ctx));
        if (self.fail_next) {
            self.fail_next = false;
            return error.OutOfMemory;
        }
        self.load_count += 1;
        const m = try allocator.create(TestModel);
        m.* = .{
            .id_hash = std.hash.Wyhash.hash(0, spec.id),
            .bytes = spec.estimated_bytes,
        };
        return .{
            .ptr = @ptrCast(m),
            .bytes = spec.estimated_bytes,
            .deinit_fn = destroyTestModel,
        };
    }

    fn destroyTestModel(ptr: *anyopaque, allocator: std.mem.Allocator) void {
        const m: *TestModel = @ptrCast(@alignCast(ptr));
        allocator.destroy(m);
    }
};

test "ModelManager lifecycle, duplicate, unknown, idempotent release, leaked leases" {
    var clock = TestClock{};
    var loader = TestLoader{};
    var mgr = ModelManager.init(std.testing.allocator, .{
        .memory_budget_bytes = 1024,
        .ttl_ns = 0,
        .clock = TestClock.read,
        .clock_ctx = &clock,
        .loader = TestLoader.load,
        .loader_ctx = &loader,
    });

    try mgr.register(.{ .id = "vad", .kind = .vad, .path = "/models/vad.bin", .estimated_bytes = 256 });
    try std.testing.expectError(error.DuplicateModel, mgr.register(.{
        .id = "vad",
        .kind = .vad,
        .path = "/models/vad.bin",
        .estimated_bytes = 256,
    }));
    try std.testing.expectError(error.UnknownModel, mgr.acquire("missing"));
    try std.testing.expectError(error.UnknownModel, mgr.unload("missing"));

    var lease1 = try mgr.acquire("vad");
    var lease2 = try mgr.acquire("vad");
    try std.testing.expectEqual(@as(usize, 1), loader.load_count);
    try std.testing.expectEqual(@as(usize, 2), mgr.stats().active_leases);

    // Unload while leased must fail.
    try std.testing.expectError(error.LeaseOutstanding, mgr.unload("vad"));
    // deinit while leased must fail with LeakedLeases.
    try std.testing.expectError(error.LeakedLeases, mgr.deinit());

    // Idempotent release.
    lease1.release();
    lease1.release();
    try std.testing.expectEqual(@as(usize, 1), mgr.stats().active_leases);

    lease2.release();
    try std.testing.expectEqual(@as(usize, 0), mgr.stats().active_leases);

    try mgr.unload("vad");
    try std.testing.expectEqual(@as(usize, 0), mgr.stats().resident_count);
    try std.testing.expectEqual(@as(usize, 0), mgr.stats().resident_bytes);

    try mgr.deinit();
}

test "ModelManager LRU eviction and MemoryBudgetExceeded" {
    var clock = TestClock{ .ns = 100 };
    var loader = TestLoader{};
    var mgr = ModelManager.init(std.testing.allocator, .{
        .memory_budget_bytes = 500,
        .ttl_ns = 0,
        .clock = TestClock.read,
        .clock_ctx = &clock,
        .loader = TestLoader.load,
        .loader_ctx = &loader,
    });
    defer mgr.deinit() catch unreachable;

    try mgr.register(.{ .id = "m1", .kind = .embedding, .path = "p1", .estimated_bytes = 200 });
    try mgr.register(.{ .id = "m2", .kind = .vad, .path = "p2", .estimated_bytes = 200 });
    try mgr.register(.{ .id = "m3", .kind = .stt, .path = "p3", .estimated_bytes = 200 });

    var l1 = try mgr.acquire("m1");
    clock.ns = 200;
    l1.release(); // last_used = 200

    clock.ns = 300;
    var l2 = try mgr.acquire("m2");
    clock.ns = 400;
    l2.release(); // last_used = 400

    // Acquiring m3 (200) with 400 resident and 500 budget must evict m1 (oldest).
    clock.ns = 500;
    var l3 = try mgr.acquire("m3");
    try std.testing.expectEqual(@as(usize, 2), mgr.stats().resident_count);
    try std.testing.expectEqual(@as(usize, 400), mgr.stats().resident_bytes);
    try std.testing.expectEqual(@as(u64, 1), mgr.stats().total_evictions);

    // Hold m2 and m3 active: acquiring m1 must fail with MemoryBudgetExceeded.
    var l2_again = try mgr.acquire("m2");
    try std.testing.expectError(error.MemoryBudgetExceeded, mgr.acquire("m1"));

    l2_again.release();
    l3.release();
}

test "ModelManager TTL eviction and fault injection" {
    var clock = TestClock{ .ns = 1_000 };
    var loader = TestLoader{};
    var mgr = ModelManager.init(std.testing.allocator, .{
        .memory_budget_bytes = 1024,
        .ttl_ns = 500,
        .clock = TestClock.read,
        .clock_ctx = &clock,
        .loader = TestLoader.load,
        .loader_ctx = &loader,
    });
    defer mgr.deinit() catch unreachable;

    try mgr.register(.{ .id = "m1", .kind = .vad, .path = "p1", .estimated_bytes = 128 });

    // Fault injection: loader fails, no .loading residue, subsequent acquire succeeds.
    loader.fail_next = true;
    try std.testing.expectError(error.OutOfMemory, mgr.acquire("m1"));
    const inv = mgr.debugCheckInvariants();
    try std.testing.expectEqual(@as(usize, 0), inv.loading_count);
    try std.testing.expectEqual(@as(usize, 0), mgr.stats().resident_bytes);

    var l1 = try mgr.acquire("m1");
    clock.ns = 2_000;
    l1.release(); // last_used = 2_000

    // Before TTL expires:
    clock.ns = 2_499;
    try std.testing.expectEqual(@as(usize, 0), mgr.evictExpired());
    try std.testing.expectEqual(@as(usize, 1), mgr.stats().resident_count);

    // At TTL boundary:
    clock.ns = 2_500;
    try std.testing.expectEqual(@as(usize, 1), mgr.evictExpired());
    try std.testing.expectEqual(@as(usize, 0), mgr.stats().resident_count);
}

test "ModelManager multi-batch LRU eviction (>32 victims)" {
    var clock = TestClock{ .ns = 100 };
    var loader = TestLoader{};
    var mgr = ModelManager.init(std.testing.allocator, .{
        .memory_budget_bytes = 400,
        .ttl_ns = 0,
        .clock = TestClock.read,
        .clock_ctx = &clock,
        .loader = TestLoader.load,
        .loader_ctx = &loader,
    });
    defer mgr.deinit() catch unreachable;

    var name_buf: [32]u8 = undefined;
    for (0..40) |i| {
        const id = std.fmt.bufPrint(&name_buf, "idle-{d}", .{i}) catch unreachable;
        try mgr.register(.{ .id = id, .kind = .embedding, .path = id, .estimated_bytes = 9 });
        clock.ns += 10;
        var l = try mgr.acquire(id);
        l.release();
    }
    try std.testing.expectEqual(@as(usize, 40), mgr.stats().resident_count);
    try std.testing.expectEqual(@as(usize, 360), mgr.stats().resident_bytes);

    try mgr.register(.{ .id = "newcomer", .kind = .stt, .path = "newcomer", .estimated_bytes = 350 });
    clock.ns += 10;
    var newcomer_lease = try mgr.acquire("newcomer");
    defer newcomer_lease.release();

    const st = mgr.stats();
    try std.testing.expect(st.resident_bytes <= 400);
    try std.testing.expect(st.total_evictions >= 35);
    try std.testing.expectEqual(@as(usize, 6), st.resident_count);
    try std.testing.expectEqual(@as(usize, 395), st.resident_bytes);
}

test "ModelManager concurrent single-flight acquire and register" {
    const AtomicClock = struct {
        ns: std.atomic.Value(u64) = .init(1_000),
        fn read(ctx: *anyopaque) u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.ns.fetchAdd(1, .monotonic);
        }
    };

    const SlowLoader = struct {
        load_count: std.atomic.Value(usize) = .init(0),
        gate: std.atomic.Value(u32) = .init(0),

        fn load(ctx: *anyopaque, allocator: std.mem.Allocator, spec: ModelSpec) anyerror!LoadedHandle {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.load_count.fetchAdd(1, .acq_rel);
            var spins: usize = 0;
            while (self.gate.load(.acquire) == 0 and spins < 10_000) : (spins += 1) {
                std.Thread.yield() catch std.atomic.spinLoopHint();
            }
            const m = try allocator.create(TestModel);
            m.* = .{
                .id_hash = std.hash.Wyhash.hash(0, spec.id),
                .bytes = spec.estimated_bytes,
            };
            return .{
                .ptr = @ptrCast(m),
                .bytes = spec.estimated_bytes,
                .deinit_fn = TestLoader.destroyTestModel,
            };
        }
    };

    var clock = AtomicClock{};
    var loader = SlowLoader{};
    var mgr = ModelManager.init(std.testing.allocator, .{
        .memory_budget_bytes = 4096,
        .ttl_ns = 0,
        .clock = AtomicClock.read,
        .clock_ctx = &clock,
        .loader = SlowLoader.load,
        .loader_ctx = &loader,
    });
    defer mgr.deinit() catch unreachable;

    try mgr.register(.{ .id = "contended", .kind = .stt, .path = "p", .estimated_bytes = 128 });

    const AcquirerCtx = struct {
        mgr: *ModelManager,
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            var lease = ctx.mgr.acquire("contended") catch |e| {
                ctx.err = e;
                return;
            };
            lease.release();
        }
    };

    const RegistrarCtx = struct {
        mgr: *ModelManager,
        gate: *std.atomic.Value(u32),
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            var buf: [32]u8 = undefined;
            for (0..48) |i| {
                const id = std.fmt.bufPrint(&buf, "extra-{d}", .{i}) catch unreachable;
                ctx.mgr.register(.{ .id = id, .kind = .embedding, .path = id, .estimated_bytes = 32 }) catch |e| {
                    ctx.err = e;
                    ctx.gate.store(1, .release);
                    return;
                };
                if (i == 24) {
                    ctx.gate.store(1, .release);
                }
            }
            ctx.gate.store(1, .release);
        }
    };

    var acq_ctxs: [4]AcquirerCtx = undefined;
    var acq_threads: [4]std.Thread = undefined;
    for (0..4) |i| {
        acq_ctxs[i] = .{ .mgr = &mgr };
        acq_threads[i] = try std.Thread.spawn(.{}, AcquirerCtx.run, .{&acq_ctxs[i]});
    }

    var reg_ctx = RegistrarCtx{ .mgr = &mgr, .gate = &loader.gate };
    var reg_thread = try std.Thread.spawn(.{}, RegistrarCtx.run, .{&reg_ctx});

    reg_thread.join();
    for (&acq_threads) |*t| t.join();

    if (reg_ctx.err) |e| return e;
    for (acq_ctxs) |c| {
        if (c.err) |e| return e;
    }

    try std.testing.expectEqual(@as(usize, 1), loader.load_count.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), mgr.stats().total_loads);
}
