const std = @import("std");
const SpinFutexLock = @import("../core/sync.zig").SpinFutexLock;

pub const PROTOCOL_VERSION = "stt-jobs/v1";

pub const DEFAULT_MAX_UPLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB
pub const DEFAULT_DISK_QUOTA_BYTES: u64 = 20 * 1024 * 1024 * 1024; // 20 GiB
pub const DEFAULT_MAX_QUEUED_JOBS: usize = 64;
pub const DEFAULT_MAX_WAITERS: usize = 16;
pub const DEFAULT_SWEEP_INTERVAL_SEC: i64 = 1800;
pub const TERMINAL_TTL_SEC: i64 = 72 * 3600;
pub const ACTIVE_TTL_SEC: i64 = 168 * 3600;

pub const Error = error{
    JobNotFound,
    JobParamsMismatch,
    JobAlreadyTerminal,
    JobNotTerminal,
    JobAlreadyAcked,
    InvalidStateTransition,
    TooManyQueuedJobs,
    TooManyWaiters,
    JobSchemaUnsupported,
    CorruptMetaJson,
};

pub const JobStatus = enum {
    queued,
    running,
    paused,
    interrupted,
    completed,
    failed,
    canceled,

    pub fn isTerminal(self: JobStatus) bool {
        return switch (self) {
            .completed, .failed, .canceled => true,
            .queued, .running, .paused, .interrupted => false,
        };
    }

    pub fn toString(self: JobStatus) []const u8 {
        return @tagName(self);
    }

    pub fn fromString(s: []const u8) ?JobStatus {
        return std.meta.stringToEnum(JobStatus, s);
    }
};

pub const JobStage = enum {
    preparing,
    asr,
    diarization,
    finalizing,
    done,

    pub fn toString(self: JobStage) []const u8 {
        return @tagName(self);
    }

    pub fn fromString(s: []const u8) ?JobStage {
        return std.meta.stringToEnum(JobStage, s);
    }
};

pub const JobMeta = struct {
    protocol: []const u8 = PROTOCOL_VERSION,
    job_id: []u8,
    client_job_id: ?[]u8 = null,
    file_sha256: []u8,
    params_hash: []u8,
    status: JobStatus,
    stage: JobStage,
    progress: f64 = 0.0,
    revision: u64 = 1,
    chunks_done: u32 = 0,
    chunks_total: u32 = 0,
    created_at: i64,
    updated_at: i64,
    acked_at: ?i64 = null,
    error_message: ?[]u8 = null,
    /// In-memory invariant counter: must never exceed 1.
    terminal_transitions: u32 = 0,

    pub fn deinit(self: *JobMeta, allocator: std.mem.Allocator) void {
        allocator.free(self.job_id);
        if (self.client_job_id) |c| allocator.free(c);
        allocator.free(self.file_sha256);
        allocator.free(self.params_hash);
        if (self.error_message) |e| allocator.free(e);
    }
};

pub const AsrChunkRecord = struct {
    chunk_index: u32,
    start_s: f64,
    end_s: f64,
    text: []u8,

    pub fn deinit(self: *AsrChunkRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
    }
};

pub const CreateJobRequest = struct {
    client_job_id: ?[]const u8 = null,
    file_sha256: []const u8,
    params_hash: []const u8,
    auto_start: bool = true,
    now_sec: i64,
};

pub const CreateJobResult = struct {
    job_id: []u8,
    reused: bool,
    revision: u64,
    status: JobStatus,
};

pub const BootRecoveryStats = struct {
    loaded_jobs: usize = 0,
    interrupted_jobs: usize = 0,
    queued_jobs: usize = 0,
    repaired_ndjson_files: usize = 0,
};

pub const StoreConfig = struct {
    jobs_dir: []const u8,
    max_queued_jobs: usize = DEFAULT_MAX_QUEUED_JOBS,
    max_waiters: usize = DEFAULT_MAX_WAITERS,
    disk_quota_bytes: u64 = DEFAULT_DISK_QUOTA_BYTES,
    terminal_ttl_sec: i64 = TERMINAL_TTL_SEC,
    active_ttl_sec: i64 = ACTIVE_TTL_SEC,
};

pub const InvariantsReport = struct {
    total_jobs: usize,
    non_terminal_jobs: usize,
    active_waiters: usize,
    max_terminal_transitions: u32,
};

const MetaJsonWire = struct {
    protocol: []const u8,
    job_id: []const u8,
    client_job_id: ?[]const u8 = null,
    file_sha256: []const u8,
    params_hash: []const u8,
    status: []const u8,
    stage: []const u8,
    progress: f64,
    revision: u64,
    chunks_done: u32,
    chunks_total: u32,
    created_at: i64,
    updated_at: i64,
    acked_at: ?i64 = null,
    error_message: ?[]const u8 = null,
};

const ChunkJsonWire = struct {
    chunk_index: u32,
    start_s: f64,
    end_s: f64,
    text: []const u8,
};

pub fn formatEtag(allocator: std.mem.Allocator, job_id: []const u8, revision: u64) ![]u8 {
    return std.fmt.allocPrint(allocator, "\"{s}:{d}\"", .{ job_id, revision });
}

pub const JobsStore = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    config: StoreConfig,
    jobs_dir_owned: []u8,
    lock: SpinFutexLock = .{},
    jobs: std.StringHashMapUnmanaged(JobMeta) = .empty,
    active_waiters: usize = 0,
    next_job_seq: u64 = 1,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, config: StoreConfig) !JobsStore {
        const dir_copy = try allocator.dupe(u8, config.jobs_dir);
        errdefer allocator.free(dir_copy);

        try std.Io.Dir.cwd().createDirPath(io, dir_copy);
        const incoming = try std.fmt.allocPrint(allocator, "{s}/.incoming", .{dir_copy});
        defer allocator.free(incoming);
        try std.Io.Dir.cwd().createDirPath(io, incoming);

        var cfg = config;
        cfg.jobs_dir = dir_copy;
        return .{
            .allocator = allocator,
            .io = io,
            .config = cfg,
            .jobs_dir_owned = dir_copy,
        };
    }

    pub fn deinit(self: *JobsStore) void {
        var it = self.jobs.iterator();
        while (it.next()) |entry| {
            entry.value_ptr.deinit(self.allocator);
        }
        self.jobs.deinit(self.allocator);
        self.allocator.free(self.jobs_dir_owned);
    }

    pub fn createOrReuseJob(self: *JobsStore, req: CreateJobRequest) !CreateJobResult {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        // 1. Idempotency check by client_job_id
        if (req.client_job_id) |cid| {
            var it = self.jobs.iterator();
            while (it.next()) |entry| {
                const m = entry.value_ptr;
                if (m.client_job_id) |existing_cid| {
                    if (std.mem.eql(u8, existing_cid, cid)) {
                        if (std.mem.eql(u8, m.file_sha256, req.file_sha256) and
                            std.mem.eql(u8, m.params_hash, req.params_hash))
                        {
                            return .{
                                .job_id = try self.allocator.dupe(u8, m.job_id),
                                .reused = true,
                                .revision = m.revision,
                                .status = m.status,
                            };
                        } else {
                            return error.JobParamsMismatch;
                        }
                    }
                }
            }
        }

        // 2. Enforce non-terminal job cap
        var non_terminal: usize = 0;
        var it = self.jobs.iterator();
        while (it.next()) |entry| {
            if (!entry.value_ptr.status.isTerminal()) non_terminal += 1;
        }
        if (non_terminal >= self.config.max_queued_jobs) {
            return error.TooManyQueuedJobs;
        }

        // 3. Allocate deterministic-friendly unique job_id
        const seq = self.next_job_seq;
        self.next_job_seq += 1;
        const job_id = try std.fmt.allocPrint(self.allocator, "job_{d}_{x:0>8}", .{ req.now_sec, seq });
        errdefer self.allocator.free(job_id);

        const job_dir = try self.jobDirPath(job_id);
        defer self.allocator.free(job_dir);
        try std.Io.Dir.cwd().createDirPath(self.io, job_dir);

        var meta = JobMeta{
            .job_id = job_id,
            .client_job_id = if (req.client_job_id) |c| try self.allocator.dupe(u8, c) else null,
            .file_sha256 = try self.allocator.dupe(u8, req.file_sha256),
            .params_hash = try self.allocator.dupe(u8, req.params_hash),
            .status = if (req.auto_start) .queued else .paused,
            .stage = .preparing,
            .progress = 0.0,
            .revision = 1,
            .chunks_done = 0,
            .chunks_total = 0,
            .created_at = req.now_sec,
            .updated_at = req.now_sec,
            .acked_at = null,
            .error_message = null,
            .terminal_transitions = 0,
        };
        errdefer meta.deinit(self.allocator);

        try self.writeMetaAtomicUnlocked(&meta);
        try self.jobs.put(self.allocator, meta.job_id, meta);

        return .{
            .job_id = try self.allocator.dupe(u8, meta.job_id),
            .reused = false,
            .revision = meta.revision,
            .status = meta.status,
        };
    }

    pub fn getJobSnapshot(self: *JobsStore, job_id: []const u8) ?JobMeta {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        const m = self.jobs.get(job_id) orelse return null;
        return JobMeta{
            .protocol = m.protocol,
            .job_id = self.allocator.dupe(u8, m.job_id) catch return null,
            .client_job_id = if (m.client_job_id) |c| (self.allocator.dupe(u8, c) catch return null) else null,
            .file_sha256 = self.allocator.dupe(u8, m.file_sha256) catch return null,
            .params_hash = self.allocator.dupe(u8, m.params_hash) catch return null,
            .status = m.status,
            .stage = m.stage,
            .progress = m.progress,
            .revision = m.revision,
            .chunks_done = m.chunks_done,
            .chunks_total = m.chunks_total,
            .created_at = m.created_at,
            .updated_at = m.updated_at,
            .acked_at = m.acked_at,
            .error_message = if (m.error_message) |e| (self.allocator.dupe(u8, e) catch return null) else null,
            .terminal_transitions = m.terminal_transitions,
        };
    }

    pub fn listJobSnapshots(self: *JobsStore, allocator: std.mem.Allocator) ![]JobMeta {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        var out = std.ArrayListUnmanaged(JobMeta).empty;
        errdefer {
            for (out.items) |*m| m.deinit(allocator);
            out.deinit(allocator);
        }
        var it = self.jobs.valueIterator();
        while (it.next()) |m| {
            try out.append(allocator, .{
                .protocol = m.protocol,
                .job_id = try allocator.dupe(u8, m.job_id),
                .client_job_id = if (m.client_job_id) |c| try allocator.dupe(u8, c) else null,
                .file_sha256 = try allocator.dupe(u8, m.file_sha256),
                .params_hash = try allocator.dupe(u8, m.params_hash),
                .status = m.status,
                .stage = m.stage,
                .progress = m.progress,
                .revision = m.revision,
                .chunks_done = m.chunks_done,
                .chunks_total = m.chunks_total,
                .created_at = m.created_at,
                .updated_at = m.updated_at,
                .acked_at = m.acked_at,
                .error_message = if (m.error_message) |e| try allocator.dupe(u8, e) else null,
                .terminal_transitions = m.terminal_transitions,
            });
        }
        return try out.toOwnedSlice(allocator);
    }

    pub fn startJob(self: *JobsStore, job_id: []const u8, now_sec: i64) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        const m = self.jobs.getPtr(job_id) orelse return error.JobNotFound;
        if (m.status != .queued and m.status != .interrupted) return error.InvalidStateTransition;
        m.status = .running;
        m.revision += 1;
        m.updated_at = now_sec;
        try self.writeMetaAtomicUnlocked(m);
    }

    pub fn updateProgress(
        self: *JobsStore,
        job_id: []const u8,
        stage: JobStage,
        progress: f64,
        chunks_done: u32,
        chunks_total: u32,
        now_sec: i64,
    ) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        const m = self.jobs.getPtr(job_id) orelse return error.JobNotFound;
        if (m.status.isTerminal()) return error.JobAlreadyTerminal;
        m.stage = stage;
        m.progress = progress;
        m.chunks_done = chunks_done;
        m.chunks_total = chunks_total;
        m.revision += 1;
        m.updated_at = now_sec;
        try self.writeMetaAtomicUnlocked(m);
    }

    pub fn completeJob(self: *JobsStore, job_id: []const u8, now_sec: i64) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        const m = self.jobs.getPtr(job_id) orelse return error.JobNotFound;
        if (m.status.isTerminal()) return error.JobAlreadyTerminal;
        m.status = .completed;
        m.stage = .done;
        m.progress = 100.0;
        m.revision += 1;
        m.updated_at = now_sec;
        m.terminal_transitions += 1;
        try self.writeMetaAtomicUnlocked(m);
    }

    pub fn failJob(self: *JobsStore, job_id: []const u8, err_msg: []const u8, now_sec: i64) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        const m = self.jobs.getPtr(job_id) orelse return error.JobNotFound;
        if (m.status.isTerminal()) return error.JobAlreadyTerminal;
        if (m.error_message) |old| self.allocator.free(old);
        m.error_message = try self.allocator.dupe(u8, err_msg);
        m.status = .failed;
        m.revision += 1;
        m.updated_at = now_sec;
        m.terminal_transitions += 1;
        try self.writeMetaAtomicUnlocked(m);
    }

    pub fn pause(self: *JobsStore, job_id: []const u8, now_sec: i64) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        const m = self.jobs.getPtr(job_id) orelse return error.JobNotFound;
        if (m.status.isTerminal()) return error.JobAlreadyTerminal;
        if (m.status == .paused) return;
        m.status = .paused;
        m.revision += 1;
        m.updated_at = now_sec;
        try self.writeMetaAtomicUnlocked(m);
    }

    pub fn @"resume"(self: *JobsStore, job_id: []const u8, now_sec: i64) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        const m = self.jobs.getPtr(job_id) orelse return error.JobNotFound;
        if (m.status.isTerminal()) return error.JobAlreadyTerminal;
        if (m.status != .paused and m.status != .interrupted) return error.InvalidStateTransition;
        m.status = .queued;
        m.revision += 1;
        m.updated_at = now_sec;
        try self.writeMetaAtomicUnlocked(m);
    }

    pub fn cancel(self: *JobsStore, job_id: []const u8, now_sec: i64) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        const m = self.jobs.getPtr(job_id) orelse return error.JobNotFound;
        if (m.status.isTerminal()) return error.JobAlreadyTerminal;
        m.status = .canceled;
        m.revision += 1;
        m.updated_at = now_sec;
        m.terminal_transitions += 1;
        try self.writeMetaAtomicUnlocked(m);
    }

    pub fn ack(self: *JobsStore, job_id: []const u8, now_sec: i64) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        const m = self.jobs.getPtr(job_id) orelse return error.JobNotFound;
        if (!m.status.isTerminal()) return error.JobNotTerminal;
        if (m.acked_at != null) return error.JobAlreadyAcked;

        // Delete heavy artifact files while preserving tombstone meta.json
        const heavy_files = [_][]const u8{
            "source_upload",
            "source_16k.wav",
            "upload.bin",
            "asr_chunks.ndjson",
            "asr_plan.json",
            "result.json",
        };
        for (heavy_files) |fname| {
            const p = try std.fmt.allocPrint(self.allocator, "{s}/{s}/{s}", .{ self.jobs_dir_owned, job_id, fname });
            defer self.allocator.free(p);
            std.Io.Dir.cwd().deleteFile(self.io, p) catch {};
        }

        m.acked_at = now_sec;
        m.revision += 1;
        m.updated_at = now_sec;
        try self.writeMetaAtomicUnlocked(m);
    }

    pub fn appendAsrChunk(self: *JobsStore, job_id: []const u8, rec: AsrChunkRecord) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        if (!self.jobs.contains(job_id)) return error.JobNotFound;

        const path = try std.fmt.allocPrint(self.allocator, "{s}/{s}/asr_chunks.ndjson", .{ self.jobs_dir_owned, job_id });
        defer self.allocator.free(path);

        const wire = ChunkJsonWire{
            .chunk_index = rec.chunk_index,
            .start_s = rec.start_s,
            .end_s = rec.end_s,
            .text = rec.text,
        };
        const line = try std.json.Stringify.valueAlloc(self.allocator, wire, .{});
        defer self.allocator.free(line);

        var file = std.Io.Dir.cwd().openFile(self.io, path, .{ .mode = .read_write }) catch |err| switch (err) {
            error.FileNotFound => try std.Io.Dir.cwd().createFile(self.io, path, .{ .read = true, .truncate = false }),
            else => return err,
        };
        defer file.close(self.io);

        const end_pos = try file.length(self.io);
        try file.writePositionalAll(self.io, line, end_pos);
        try file.writePositionalAll(self.io, "\n", end_pos + line.len);
        try file.sync(self.io);
    }

    /// Reads `asr_chunks.ndjson`, truncating any torn/corrupt tail line via `ftruncate` + `sync`.
    pub fn repairAndLoadNdjson(self: *JobsStore, allocator: std.mem.Allocator, job_id: []const u8) !std.ArrayList(AsrChunkRecord) {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);
        return self.repairAndLoadNdjsonUnlocked(allocator, job_id);
    }

    fn repairAndLoadNdjsonUnlocked(self: *JobsStore, allocator: std.mem.Allocator, job_id: []const u8) !std.ArrayList(AsrChunkRecord) {
        var out: std.ArrayList(AsrChunkRecord) = .empty;
        errdefer {
            for (out.items) |*r| r.deinit(allocator);
            out.deinit(allocator);
        }

        const path = try std.fmt.allocPrint(self.allocator, "{s}/{s}/asr_chunks.ndjson", .{ self.jobs_dir_owned, job_id });
        defer self.allocator.free(path);

        var file = std.Io.Dir.cwd().openFile(self.io, path, .{ .mode = .read_write }) catch |err| switch (err) {
            error.FileNotFound => return out,
            else => return err,
        };
        defer file.close(self.io);

        const len = try file.length(self.io);
        if (len == 0) return out;

        const data = try self.allocator.alloc(u8, @intCast(len));
        defer self.allocator.free(data);
        const nread = try file.readPositionalAll(self.io, data, 0);
        const content = data[0..nread];

        var valid_offset: usize = 0;
        var pos: usize = 0;
        var needs_truncate = false;

        while (pos < content.len) {
            const nl = std.mem.indexOfScalarPos(u8, content, pos, '\n') orelse {
                // Incomplete trailing line without newline -> torn tail
                needs_truncate = true;
                break;
            };
            const line = content[pos..nl];
            if (line.len == 0) {
                pos = nl + 1;
                valid_offset = pos;
                continue;
            }
            const parsed = std.json.parseFromSlice(ChunkJsonWire, self.allocator, line, .{ .ignore_unknown_fields = true }) catch {
                needs_truncate = true;
                break;
            };
            defer parsed.deinit();

            try out.append(allocator, .{
                .chunk_index = parsed.value.chunk_index,
                .start_s = parsed.value.start_s,
                .end_s = parsed.value.end_s,
                .text = try allocator.dupe(u8, parsed.value.text),
            });
            pos = nl + 1;
            valid_offset = pos;
        }

        if (needs_truncate and valid_offset < content.len) {
            try file.setLength(self.io, valid_offset);
            try file.sync(self.io);
        }

        return out;
    }

    pub fn bootRecovery(self: *JobsStore, now_sec: i64) !BootRecoveryStats {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        var stats: BootRecoveryStats = .{};

        // 1. Clean .incoming/
        const incoming = try std.fmt.allocPrint(self.allocator, "{s}/.incoming", .{self.jobs_dir_owned});
        defer self.allocator.free(incoming);
        std.Io.Dir.cwd().deleteTree(self.io, incoming) catch {};
        try std.Io.Dir.cwd().createDirPath(self.io, incoming);

        // 2. Scan job directories
        var dir = try std.Io.Dir.cwd().openDir(self.io, self.jobs_dir_owned, .{ .iterate = true });
        defer dir.close(self.io);

        var it = dir.iterate();
        while (try it.next(self.io)) |entry| {
            if (entry.kind != .directory) continue;
            if (std.mem.eql(u8, entry.name, ".incoming")) continue;

            const meta_path = try std.fmt.allocPrint(self.allocator, "{s}/{s}/meta.json", .{ self.jobs_dir_owned, entry.name });
            defer self.allocator.free(meta_path);

            var meta = self.readMetaFile(meta_path) catch continue;
            errdefer meta.deinit(self.allocator);

            if (meta.status == .running) {
                meta.status = .interrupted;
                meta.revision += 1;
                meta.updated_at = now_sec;
                try self.writeMetaAtomicUnlocked(&meta);
                stats.interrupted_jobs += 1;
            } else if (meta.status == .queued) {
                stats.queued_jobs += 1;
            }

            // Repair any torn ndjson tail
            var chunks = self.repairAndLoadNdjsonUnlocked(self.allocator, meta.job_id) catch null;
            if (chunks) |*list| {
                for (list.items) |*r| r.deinit(self.allocator);
                list.deinit(self.allocator);
                stats.repaired_ndjson_files += 1;
            }

            // Replace or insert into map
            if (self.jobs.fetchRemove(meta.job_id)) |old| {
                var old_val = old.value;
                old_val.deinit(self.allocator);
            }
            try self.jobs.put(self.allocator, meta.job_id, meta);
            stats.loaded_jobs += 1;
        }

        return stats;
    }

    /// Sweep expired jobs according to TTL policy:
    /// - Running jobs are never swept.
    /// - Acked tombstones are kept for `terminal_ttl_sec` after `acked_at`.
    /// - Other terminal jobs expire `terminal_ttl_sec` after `updated_at`.
    /// - Non-terminal (non-running) jobs expire `active_ttl_sec` after `updated_at`.
    pub fn sweepExpired(self: *JobsStore, now_sec: i64) !usize {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        var to_delete: std.ArrayList([]u8) = .empty;
        defer {
            for (to_delete.items) |id| self.allocator.free(id);
            to_delete.deinit(self.allocator);
        }

        var it = self.jobs.iterator();
        while (it.next()) |entry| {
            const m = entry.value_ptr;
            if (m.status == .running) continue;

            const expired = if (m.status.isTerminal()) blk: {
                const ref_time = m.acked_at orelse m.updated_at;
                break :blk (now_sec - ref_time) >= self.config.terminal_ttl_sec;
            } else blk: {
                break :blk (now_sec - m.updated_at) >= self.config.active_ttl_sec;
            };

            if (expired) {
                try to_delete.append(self.allocator, try self.allocator.dupe(u8, m.job_id));
            }
        }

        for (to_delete.items) |id| {
            const jdir = try self.jobDirPath(id);
            defer self.allocator.free(jdir);
            std.Io.Dir.cwd().deleteTree(self.io, jdir) catch {};
            if (self.jobs.fetchRemove(id)) |removed| {
                var val = removed.value;
                val.deinit(self.allocator);
            }
        }

        return to_delete.items.len;
    }

    pub fn acquireWaiter(self: *JobsStore) !void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);
        if (self.active_waiters >= self.config.max_waiters) return error.TooManyWaiters;
        self.active_waiters += 1;
    }

    pub fn releaseWaiter(self: *JobsStore) void {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);
        std.debug.assert(self.active_waiters > 0);
        self.active_waiters -= 1;
    }

    pub fn debugCheckInvariants(self: *JobsStore) InvariantsReport {
        self.lock.lock(self.io);
        defer self.lock.unlock(self.io);

        var non_terminal: usize = 0;
        var max_term: u32 = 0;
        var it = self.jobs.iterator();
        while (it.next()) |entry| {
            const m = entry.value_ptr;
            if (!m.status.isTerminal()) non_terminal += 1;
            if (m.terminal_transitions > max_term) max_term = m.terminal_transitions;
        }
        return .{
            .total_jobs = self.jobs.count(),
            .non_terminal_jobs = non_terminal,
            .active_waiters = self.active_waiters,
            .max_terminal_transitions = max_term,
        };
    }

    fn jobDirPath(self: *const JobsStore, job_id: []const u8) ![]u8 {
        return std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ self.jobs_dir_owned, job_id });
    }

    fn writeMetaAtomicUnlocked(self: *JobsStore, meta: *const JobMeta) !void {
        const tmp_path = try std.fmt.allocPrint(self.allocator, "{s}/{s}/meta.json.tmp", .{ self.jobs_dir_owned, meta.job_id });
        defer self.allocator.free(tmp_path);
        const final_path = try std.fmt.allocPrint(self.allocator, "{s}/{s}/meta.json", .{ self.jobs_dir_owned, meta.job_id });
        defer self.allocator.free(final_path);

        const wire = MetaJsonWire{
            .protocol = meta.protocol,
            .job_id = meta.job_id,
            .client_job_id = meta.client_job_id,
            .file_sha256 = meta.file_sha256,
            .params_hash = meta.params_hash,
            .status = meta.status.toString(),
            .stage = meta.stage.toString(),
            .progress = meta.progress,
            .revision = meta.revision,
            .chunks_done = meta.chunks_done,
            .chunks_total = meta.chunks_total,
            .created_at = meta.created_at,
            .updated_at = meta.updated_at,
            .acked_at = meta.acked_at,
            .error_message = meta.error_message,
        };
        const json_bytes = try std.json.Stringify.valueAlloc(self.allocator, wire, .{});
        defer self.allocator.free(json_bytes);

        var tmp_file = try std.Io.Dir.cwd().createFile(self.io, tmp_path, .{ .truncate = true });
        var closed = false;
        errdefer if (!closed) tmp_file.close(self.io);

        try tmp_file.writeStreamingAll(self.io, json_bytes);
        try tmp_file.sync(self.io);
        tmp_file.close(self.io);
        closed = true;

        try std.Io.Dir.rename(std.Io.Dir.cwd(), tmp_path, std.Io.Dir.cwd(), final_path, self.io);
    }

    fn readMetaFile(self: *JobsStore, meta_path: []const u8) !JobMeta {
        var file = try std.Io.Dir.cwd().openFile(self.io, meta_path, .{ .mode = .read_only });
        defer file.close(self.io);
        const len = try file.length(self.io);
        if (len == 0 or len > 1024 * 1024) return error.CorruptMetaJson;

        const buf = try self.allocator.alloc(u8, @intCast(len));
        defer self.allocator.free(buf);
        const n = try file.readPositionalAll(self.io, buf, 0);

        const parsed = std.json.parseFromSlice(MetaJsonWire, self.allocator, buf[0..n], .{ .ignore_unknown_fields = true }) catch {
            return error.CorruptMetaJson;
        };
        defer parsed.deinit();

        if (!std.mem.eql(u8, parsed.value.protocol, PROTOCOL_VERSION)) {
            return error.JobSchemaUnsupported;
        }
        const status = JobStatus.fromString(parsed.value.status) orelse return error.CorruptMetaJson;
        const stage = JobStage.fromString(parsed.value.stage) orelse return error.CorruptMetaJson;

        return JobMeta{
            .protocol = PROTOCOL_VERSION,
            .job_id = try self.allocator.dupe(u8, parsed.value.job_id),
            .client_job_id = if (parsed.value.client_job_id) |c| try self.allocator.dupe(u8, c) else null,
            .file_sha256 = try self.allocator.dupe(u8, parsed.value.file_sha256),
            .params_hash = try self.allocator.dupe(u8, parsed.value.params_hash),
            .status = status,
            .stage = stage,
            .progress = parsed.value.progress,
            .revision = parsed.value.revision,
            .chunks_done = parsed.value.chunks_done,
            .chunks_total = parsed.value.chunks_total,
            .created_at = parsed.value.created_at,
            .updated_at = parsed.value.updated_at,
            .acked_at = parsed.value.acked_at,
            .error_message = if (parsed.value.error_message) |e| try self.allocator.dupe(u8, e) else null,
            .terminal_transitions = if (status.isTerminal()) 1 else 0,
        };
    }
};

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "JobsStore idempotency, lifecycle, ndjson repair, bootRecovery, ack, sweep" {
    const allocator = std.testing.allocator;
    var io_threaded: std.Io.Threaded = .init(allocator, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();

    const tmp_dir = "/tmp/z_infer_jobs_test_1";
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    var store = try JobsStore.init(allocator, io, .{ .jobs_dir = tmp_dir });
    defer store.deinit();

    // 1. Create + idempotent reuse + mismatch
    const r1 = try store.createOrReuseJob(.{
        .client_job_id = "cid-1",
        .file_sha256 = "aaaa",
        .params_hash = "pppp",
        .now_sec = 1000,
    });
    defer allocator.free(r1.job_id);
    try std.testing.expect(!r1.reused);

    const r2 = try store.createOrReuseJob(.{
        .client_job_id = "cid-1",
        .file_sha256 = "aaaa",
        .params_hash = "pppp",
        .now_sec = 1001,
    });
    defer allocator.free(r2.job_id);
    try std.testing.expect(r2.reused);
    try std.testing.expectEqualStrings(r1.job_id, r2.job_id);

    try std.testing.expectError(error.JobParamsMismatch, store.createOrReuseJob(.{
        .client_job_id = "cid-1",
        .file_sha256 = "aaaa",
        .params_hash = "DIFFERENT",
        .now_sec = 1002,
    }));

    // 2. Append chunks + inject torn tail + repair
    try store.startJob(r1.job_id, 1005);
    try store.appendAsrChunk(r1.job_id, .{
        .chunk_index = 0,
        .start_s = 0.0,
        .end_s = 10.0,
        .text = @constCast("hello"),
    });
    const ndjson_path = try std.fmt.allocPrint(allocator, "{s}/{s}/asr_chunks.ndjson", .{ tmp_dir, r1.job_id });
    defer allocator.free(ndjson_path);
    {
        var f = try std.Io.Dir.cwd().openFile(io, ndjson_path, .{ .mode = .read_write });
        defer f.close(io);
        const end_pos = try f.length(io);
        try f.writePositionalAll(io, "{\"chunk_index\":1,\"start_s\":10.0", end_pos); // torn tail!
    }

    var chunks = try store.repairAndLoadNdjson(allocator, r1.job_id);
    defer {
        for (chunks.items) |*c| c.deinit(allocator);
        chunks.deinit(allocator);
    }
    try std.testing.expectEqual(@as(usize, 1), chunks.items.len);
    try std.testing.expectEqualStrings("hello", chunks.items[0].text);

    // 3. Boot recovery: running -> interrupted
    var store2 = try JobsStore.init(allocator, io, .{ .jobs_dir = tmp_dir });
    defer store2.deinit();
    const rec = try store2.bootRecovery(1020);
    try std.testing.expectEqual(@as(usize, 1), rec.loaded_jobs);
    try std.testing.expectEqual(@as(usize, 1), rec.interrupted_jobs);

    var snap = store2.getJobSnapshot(r1.job_id) orelse return error.TestUnexpectedResult;
    defer snap.deinit(allocator);
    try std.testing.expectEqual(JobStatus.interrupted, snap.status);

    // 4. Resume -> complete -> ack -> double ack fails -> sweep respects acked TTL
    try store2.@"resume"(r1.job_id, 1025);
    try store2.startJob(r1.job_id, 1026);
    try store2.completeJob(r1.job_id, 1030);
    try std.testing.expectError(error.JobAlreadyTerminal, store2.cancel(r1.job_id, 1031));
    try store2.ack(r1.job_id, 2000);
    try std.testing.expectError(error.JobAlreadyAcked, store2.ack(r1.job_id, 2001));

    // Not expired yet at 2000 + TERMINAL_TTL_SEC - 1
    try std.testing.expectEqual(@as(usize, 0), try store2.sweepExpired(2000 + TERMINAL_TTL_SEC - 1));
    // Expired at 2000 + TERMINAL_TTL_SEC
    try std.testing.expectEqual(@as(usize, 1), try store2.sweepExpired(2000 + TERMINAL_TTL_SEC));
}
