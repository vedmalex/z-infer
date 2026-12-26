const std = @import("std");

/// Lightweight spin-then-futex lock (Zig 0.17.1: no std.Thread.Mutex).
pub const SpinFutexLock = struct {
    // 0 = unlocked, 1 = locked (no waiters), 2 = locked (waiters present)
    state: std.atomic.Value(u32) = .init(0),

    pub fn lock(self: *SpinFutexLock, io: ?std.Io) void {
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

    pub fn tryLock(self: *SpinFutexLock) bool {
        return self.state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null;
    }

    pub fn unlock(self: *SpinFutexLock, io: ?std.Io) void {
        if (self.state.swap(0, .release) == 2) {
            if (io) |i| {
                i.futexWake(u32, &self.state.raw, 1);
            }
        }
    }
};

test "SpinFutexLock basic lock, tryLock, unlock" {
    var lk: SpinFutexLock = .{};
    try std.testing.expect(lk.tryLock());
    try std.testing.expect(!lk.tryLock());
    lk.unlock(null);

    lk.lock(null);
    try std.testing.expect(!lk.tryLock());
    lk.unlock(null);
    try std.testing.expect(lk.tryLock());
    lk.unlock(null);
}
