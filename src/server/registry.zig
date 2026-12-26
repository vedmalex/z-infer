//! Model registry and in-process ModelScheduler for `z-infer serve`.
//! Pure Zig 0.17.1: auto-discovers GGUF v3 and legacy GGML weights by
//! `(magic, general.architecture)` and serializes stateful model execution.

const std = @import("std");
const sync = @import("../core/sync.zig");
const gguf = @import("../core/gguf.zig");
const whisper = @import("../models/whisper.zig");
const qwen3_asr = @import("../models/qwen3_asr.zig");
const cohere_transcribe = @import("../models/cohere_transcribe.zig");
const gigaam = @import("../models/gigaam.zig");
const higgs_stt = @import("../models/higgs_stt.zig");
const silero_vad = @import("../models/silero_vad.zig");
const nemotron_diar = @import("../models/nemotron_diarization.zig");
const chunking = @import("chunking.zig");
const diarize_align = @import("diarize_align.zig");

pub const SpinFutexLock = sync.SpinFutexLock;

pub const ModelKind = enum {
    stt,
    vad,
    diarization,
};

pub const ModelFormat = enum {
    whisper_ggml,
    silero_ggml,
    gigaam_gguf,
    qwen3_asr_gguf,
    cohere_gguf,
    higgs_stt_gguf,
    nemotron_diar_gguf,
};

pub const WordsSource = enum {
    native,
    frames,
    estimated,
    none,

    pub fn toString(self: WordsSource) []const u8 {
        return switch (self) {
            .native => "native",
            .frames => "frames",
            .estimated => "estimated",
            .none => "none",
        };
    }
};

pub const ModelSpec = struct {
    id: []u8,
    target_path: []u8,
    backend: []const u8 = "z-infer",
    kind: ModelKind,
    format: ModelFormat,
    aliases: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *ModelSpec, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.target_path);
        for (self.aliases.items) |a| allocator.free(a);
        self.aliases.deinit(allocator);
    }
};

pub const ChunkInput = struct {
    pcm_16k: []const f32,
    start_s: f64,
    end_s: f64,
};

pub const ChunkTranscribeResult = struct {
    segments: []chunking.Segment,
    words_source: WordsSource,

    pub fn deinit(self: *ChunkTranscribeResult, allocator: std.mem.Allocator) void {
        chunking.deinitSegments(allocator, self.segments);
    }
};

pub const COHERE_MAX_BATCH_CHUNKS: usize = cohere_transcribe.MAX_DECODE_BATCH;

pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 8800 * 1024 * 1024; // ~8.8 GiB (0.55 × 16 GB)

pub const CachedSttModel = union(enum) {
    none: void,
    whisper: *whisper.WhisperModel,
    qwen3_asr: *qwen3_asr.Qwen3AsrModel,
    cohere: struct { g: *gguf.GenericGguf, m: *cohere_transcribe.CohereTranscribeModel },
    gigaam: struct { g: *gguf.GenericGguf, m: *gigaam.GigaamModel },
    higgs_stt: struct { g: *gguf.GenericGguf, m: *higgs_stt.HiggsSttModel },
};

pub const ModelScheduler = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    engine_lock: SpinFutexLock = .{},
    models: std.ArrayListUnmanaged(ModelSpec) = .empty,
    active_model_id: ?[]u8 = null,
    vad_model_path: ?[]u8 = null,
    diarize_model_path: ?[]u8 = null,
    memory_budget_bytes: usize = DEFAULT_MEMORY_BUDGET_BYTES,
    threads: usize = 0,
    active_leases: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    cached_stt_id: ?[]u8 = null,
    cached_stt: CachedSttModel = .none,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, memory_budget_bytes: usize, threads: usize) ModelScheduler {
        return .{
            .allocator = allocator,
            .io = io,
            .memory_budget_bytes = if (memory_budget_bytes == 0) DEFAULT_MEMORY_BUDGET_BYTES else memory_budget_bytes,
            .threads = threads,
        };
    }

    pub fn deinit(self: *ModelScheduler) void {
        self.unloadCachedSttUnlocked();
        for (self.models.items) |*m| m.deinit(self.allocator);
        self.models.deinit(self.allocator);
        if (self.active_model_id) |id| self.allocator.free(id);
        if (self.vad_model_path) |p| self.allocator.free(p);
        if (self.diarize_model_path) |p| self.allocator.free(p);
    }

    fn unloadCachedSttUnlocked(self: *ModelScheduler) void {
        switch (self.cached_stt) {
            .none => {},
            .whisper => |m| {
                m.deinit();
            },
            .qwen3_asr => |m| {
                m.deinit();
                self.allocator.destroy(m);
            },
            .cohere => |pair| {
                pair.m.deinit();
                self.allocator.destroy(pair.m);
                pair.g.deinit();
                self.allocator.destroy(pair.g);
            },
            .gigaam => |pair| {
                pair.m.deinit();
                self.allocator.destroy(pair.m);
                pair.g.deinit();
                self.allocator.destroy(pair.g);
            },
            .higgs_stt => |pair| {
                pair.m.deinit();
                self.allocator.destroy(pair.m);
                pair.g.deinit();
                self.allocator.destroy(pair.g);
            },
        }
        self.cached_stt = .none;
        if (self.cached_stt_id) |id| {
            self.allocator.free(id);
            self.cached_stt_id = null;
        }
    }

    fn ensureCachedSttUnlocked(self: *ModelScheduler, spec: *const ModelSpec) !void {
        if (self.cached_stt_id) |cid| {
            if (std.mem.eql(u8, cid, spec.id)) return;
        }
        self.unloadCachedSttUnlocked();
        switch (spec.format) {
            .whisper_ggml => {
                const m = try whisper.WhisperModel.initFromGgml(self.allocator, self.io, spec.target_path, self.threads);
                self.cached_stt = .{ .whisper = m };
            },
            .qwen3_asr_gguf => {
                const g = try gguf.GenericGguf.open(self.allocator, self.io, spec.target_path);
                const m = try self.allocator.create(qwen3_asr.Qwen3AsrModel);
                errdefer self.allocator.destroy(m);
                m.* = try qwen3_asr.Qwen3AsrModel.initFromGenericGguf(self.allocator, self.io, g, self.threads);
                self.cached_stt = .{ .qwen3_asr = m };
            },
            .cohere_gguf => {
                const g = try self.allocator.create(gguf.GenericGguf);
                errdefer self.allocator.destroy(g);
                g.* = try gguf.GenericGguf.open(self.allocator, self.io, spec.target_path);
                errdefer g.deinit();
                const m = try self.allocator.create(cohere_transcribe.CohereTranscribeModel);
                errdefer self.allocator.destroy(m);
                m.* = try cohere_transcribe.CohereTranscribeModel.initFromGenericGguf(self.allocator, self.io, g, self.threads);
                self.cached_stt = .{ .cohere = .{ .g = g, .m = m } };
            },
            .gigaam_gguf => {
                const g = try self.allocator.create(gguf.GenericGguf);
                errdefer self.allocator.destroy(g);
                g.* = try gguf.GenericGguf.open(self.allocator, self.io, spec.target_path);
                errdefer g.deinit();
                const m = try self.allocator.create(gigaam.GigaamModel);
                errdefer self.allocator.destroy(m);
                m.* = try gigaam.GigaamModel.initFromGenericGguf(self.allocator, self.io, g, self.threads);
                self.cached_stt = .{ .gigaam = .{ .g = g, .m = m } };
            },
            .higgs_stt_gguf => {
                const g = try self.allocator.create(gguf.GenericGguf);
                errdefer self.allocator.destroy(g);
                g.* = try gguf.GenericGguf.open(self.allocator, self.io, spec.target_path);
                errdefer g.deinit();
                const m = try self.allocator.create(higgs_stt.HiggsSttModel);
                errdefer self.allocator.destroy(m);
                m.* = try higgs_stt.HiggsSttModel.initFromGenericGguf(self.allocator, self.io, g, self.threads);
                self.cached_stt = .{ .higgs_stt = .{ .g = g, .m = m } };
            },
            else => return error.UnsupportedModelFormat,
        }
        self.cached_stt_id = try self.allocator.dupe(u8, spec.id);
    }

    pub fn registerModel(
        self: *ModelScheduler,
        id: []const u8,
        target_path: []const u8,
        kind: ModelKind,
        format: ModelFormat,
        extra_aliases: []const []const u8,
    ) !void {
        // Skip duplicate IDs
        for (self.models.items) |m| {
            if (std.ascii.eqlIgnoreCase(m.id, id)) return;
        }
        var spec = ModelSpec{
            .id = try self.allocator.dupe(u8, id),
            .target_path = try self.allocator.dupe(u8, target_path),
            .kind = kind,
            .format = format,
        };
        errdefer spec.deinit(self.allocator);
        for (extra_aliases) |a| {
            try spec.aliases.append(self.allocator, try self.allocator.dupe(u8, a));
        }
        try self.models.append(self.allocator, spec);

        if (kind == .vad and self.vad_model_path == null) {
            self.vad_model_path = try self.allocator.dupe(u8, target_path);
        } else if (kind == .diarization and self.diarize_model_path == null) {
            self.diarize_model_path = try self.allocator.dupe(u8, target_path);
        } else if (kind == .stt and self.active_model_id == null) {
            self.active_model_id = try self.allocator.dupe(u8, id);
        }
    }

    pub fn discoverInDir(self: *ModelScheduler, dir_path: []const u8) void {
        var dir = std.Io.Dir.cwd().openDir(self.io, dir_path, .{ .iterate = true }) catch return;
        defer dir.close(self.io);

        var it = dir.iterate();
        while (it.next(self.io) catch null) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            const name = entry.name;
            const is_gguf = std.mem.endsWith(u8, name, ".gguf");
            const is_bin = std.mem.endsWith(u8, name, ".bin");
            if (!is_gguf and !is_bin) continue;

            const full_path = std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ dir_path, name }) catch continue;
            defer self.allocator.free(full_path);

            self.classifyAndRegister(full_path, name) catch {};
        }
    }

    fn classifyAndRegister(self: *ModelScheduler, full_path: []const u8, filename: []const u8) !void {
        const file = try std.Io.Dir.cwd().openFile(self.io, full_path, .{});
        defer file.close(self.io);

        var buf: [4]u8 = undefined;
        var r = file.reader(self.io, &.{});
        try r.interface.readSliceAll(&buf);
        const magic = std.mem.readInt(u32, &buf, .little);

        if (magic == 0x46554747) {
            var g = gguf.GenericGguf.open(self.allocator, self.io, full_path) catch return;
            defer g.deinit();
            const arch = g.getString("general.architecture") orelse return;
            if (std.mem.eql(u8, arch, "qwen3_asr")) {
                const is_17b = containsIgnoreCase(filename, "1.7b");
                const id = if (is_17b) "qwen3-asr-1.7b" else "qwen3-asr-0.6b";
                try self.registerModel(id, full_path, .stt, .qwen3_asr_gguf, &.{"qwen3-asr"});
            } else if (std.mem.eql(u8, arch, "cohere_v2")) {
                const is_nano = containsIgnoreCase(filename, "nano");
                const id = if (is_nano) "cohere-transcribe-2.0-nano" else "cohere-transcribe-2.0";
                try self.registerModel(id, full_path, .stt, .cohere_gguf, &.{if (is_nano) "cohere-transcribe-nano" else "cohere-transcribe"});
            } else if (std.mem.eql(u8, arch, "gigaam")) {
                try self.registerModel("gigaam-v4-e2e-rnnt", full_path, .stt, .gigaam_gguf, &.{"gigaam"});
            } else if (std.mem.eql(u8, arch, "higgs_stt")) {
                try self.registerModel("higgs-audio-v3-stt", full_path, .stt, .higgs_stt_gguf, &.{"higgs-stt"});
            } else if (containsIgnoreCase(arch, "diar") or containsIgnoreCase(filename, "diarization")) {
                try self.registerModel("nemotron-3-diarization", full_path, .diarization, .nemotron_diar_gguf, &.{"nemotron-diarization"});
            }
        } else if (magic == 0x67676d6c) {
            if (containsIgnoreCase(filename, "silero")) {
                try self.registerModel("silero-vad", full_path, .vad, .silero_ggml, &.{"vad"});
            } else {
                const is_turbo = containsIgnoreCase(filename, "turbo");
                const id = if (is_turbo) "whisper-large-v3-turbo-q5_0" else "whisper-large-v3-q5_0";
                try self.registerModel(id, full_path, .stt, .whisper_ggml, &.{if (is_turbo) "whisper-large-v3-turbo" else "whisper-large-v3"});
            }
        }
    }

    pub fn resolveModel(self: *const ModelScheduler, requested: ?[]const u8) ?*const ModelSpec {
        const query = if (requested) |r| std.mem.trim(u8, r, " \r\n\t") else "";
        if (query.len == 0) {
            if (self.active_model_id) |aid| {
                for (self.models.items) |*m| {
                    if (std.ascii.eqlIgnoreCase(m.id, aid)) return m;
                }
            }
            for (self.models.items) |*m| {
                if (m.kind == .stt) return m;
            }
            return null;
        }
        for (self.models.items) |*m| {
            if (std.ascii.eqlIgnoreCase(m.id, query)) return m;
            for (m.aliases.items) |a| {
                if (std.ascii.eqlIgnoreCase(a, query)) return m;
            }
        }
        return null;
    }

    pub fn selectModel(self: *ModelScheduler, requested: []const u8, has_active_job: bool) ![]const u8 {
        if (has_active_job) return error.ModelSwitchBlockedByActiveJob;
        if (!self.engine_lock.tryLock()) return error.ModelBusy;
        defer self.engine_lock.unlock(self.io);

        const spec = self.resolveModel(requested) orelse return error.ModelNotFound;
        if (spec.kind != .stt) return error.ModelNotFound;

        const new_id = try self.allocator.dupe(u8, spec.id);
        if (self.active_model_id) |old| self.allocator.free(old);
        self.active_model_id = new_id;
        return new_id;
    }

    pub fn supportsBatchTranscribe(spec: *const ModelSpec) bool {
        return spec.format == .cohere_gguf;
    }

    pub fn transcribeChunk(
        self: *ModelScheduler,
        allocator: std.mem.Allocator,
        spec: *const ModelSpec,
        pcm_16k: []const f32,
        lang: ?[]const u8,
        chunk_offset_s: f64,
        chunk_end_s: f64,
    ) !ChunkTranscribeResult {
        self.engine_lock.lock(self.io);
        defer self.engine_lock.unlock(self.io);

        _ = self.active_leases.fetchAdd(1, .acq_rel);
        defer _ = self.active_leases.fetchSub(1, .acq_rel);

        try self.ensureCachedSttUnlocked(spec);
        return try self.transcribeChunkUnlocked(allocator, pcm_16k, lang, chunk_offset_s, chunk_end_s);
    }

    /// Transcribe a batch of audio chunks in a single engine lease.
    /// For `cohere_gguf` models, executes batched autoregressive decode (`B <= 8`)
    /// so decoder weights are read once per decode step across all active chunks.
    pub fn transcribeChunksBatch(
        self: *ModelScheduler,
        allocator: std.mem.Allocator,
        spec: *const ModelSpec,
        chunks: []const ChunkInput,
        lang: ?[]const u8,
    ) ![]ChunkTranscribeResult {
        if (chunks.len == 0) {
            return try allocator.alloc(ChunkTranscribeResult, 0);
        }

        self.engine_lock.lock(self.io);
        defer self.engine_lock.unlock(self.io);

        _ = self.active_leases.fetchAdd(1, .acq_rel);
        defer _ = self.active_leases.fetchSub(1, .acq_rel);

        try self.ensureCachedSttUnlocked(spec);

        const out = try allocator.alloc(ChunkTranscribeResult, chunks.len);
        var built: usize = 0;
        errdefer {
            for (out[0..built]) |*r| r.deinit(allocator);
            allocator.free(out);
        }

        switch (self.cached_stt) {
            .cohere => |pair| {
                var stack_pcms: [COHERE_MAX_BATCH_CHUNKS][]const f32 = undefined;
                const heap_pcms: ?[][]const f32 = if (chunks.len > COHERE_MAX_BATCH_CHUNKS)
                    try allocator.alloc([]const f32, chunks.len)
                else
                    null;
                defer if (heap_pcms) |hp| allocator.free(hp);
                const pcms: [][]const f32 = if (heap_pcms) |hp| hp else stack_pcms[0..chunks.len];
                for (chunks, 0..) |c, i| pcms[i] = c.pcm_16k;

                const batch_res = try pair.m.transcribeBatch(allocator, pcms, .{});
                defer {
                    for (batch_res) |*r| r.deinit(allocator);
                    allocator.free(batch_res);
                }

                for (batch_res, 0..) |res, i| {
                    out[i] = try buildSingleSegmentEstimated(allocator, res.text, chunks[i].start_s, chunks[i].end_s);
                    built += 1;
                }
                return out;
            },
            else => {
                for (chunks, 0..) |c, i| {
                    out[i] = try self.transcribeChunkUnlocked(allocator, c.pcm_16k, lang, c.start_s, c.end_s);
                    built += 1;
                }
                return out;
            },
        }
    }

    fn transcribeChunkUnlocked(
        self: *ModelScheduler,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        lang: ?[]const u8,
        chunk_offset_s: f64,
        chunk_end_s: f64,
    ) !ChunkTranscribeResult {
        switch (self.cached_stt) {
            .whisper => |model| {
                var det = try model.transcribeDetailed(allocator, pcm_16k, .{
                    .lang = lang orelse "ru",
                    .no_timestamps = false,
                });
                defer det.deinit(allocator);

                var segs = std.ArrayListUnmanaged(chunking.Segment).empty;
                errdefer {
                    for (segs.items) |*s| s.deinit(allocator);
                    segs.deinit(allocator);
                }

                for (det.segments, 0..) |s, idx| {
                    var words_list = std.ArrayListUnmanaged(chunking.Word).empty;
                    errdefer {
                        for (words_list.items) |*w| w.deinit(allocator);
                        words_list.deinit(allocator);
                    }
                    for (s.words) |w| {
                        try words_list.append(allocator, .{
                            .word = try allocator.dupe(u8, w.word),
                            .start = w.start_s,
                            .end = w.end_s,
                        });
                    }
                    try segs.append(allocator, .{
                        .id = idx,
                        .start = s.start_s,
                        .end = s.end_s,
                        .text = try allocator.dupe(u8, s.text),
                        .words = if (words_list.items.len > 0) try words_list.toOwnedSlice(allocator) else blk: {
                            words_list.deinit(allocator);
                            break :blk null;
                        },
                    });
                }
                const out = try segs.toOwnedSlice(allocator);
                chunking.shiftAndClipSegments(out, chunk_offset_s, chunk_end_s);
                return .{ .segments = out, .words_source = .native };
            },
            .qwen3_asr => |model| {
                var res = try model.transcribe(allocator, pcm_16k, .{});
                defer res.deinit(allocator);
                return try buildSingleSegmentEstimated(allocator, res.text, chunk_offset_s, chunk_end_s);
            },
            .cohere => |pair| {
                var res = try pair.m.transcribe(allocator, pcm_16k, .{});
                defer res.deinit(allocator);
                return try buildSingleSegmentEstimated(allocator, res.text, chunk_offset_s, chunk_end_s);
            },
            .gigaam => |pair| {
                var res = try pair.m.transcribe(allocator, pcm_16k, .{});
                defer res.deinit(allocator);
                var out = try buildSingleSegmentEstimated(allocator, res.text, chunk_offset_s, chunk_end_s);
                out.words_source = .frames;
                return out;
            },
            .higgs_stt => |pair| {
                var res = try pair.m.transcribe(allocator, pcm_16k, .{});
                defer res.deinit(allocator);
                return try buildSingleSegmentEstimated(allocator, res.text, chunk_offset_s, chunk_end_s);
            },
            .none => return error.UnsupportedModelFormat,
        }
    }

    pub fn runVad(
        self: *ModelScheduler,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        threshold: f32,
    ) ![]chunking.VadSegment {
        const vad_path = self.vad_model_path orelse return error.VadModelUnavailable;
        var model = try silero_vad.SileroVad.initFromGgml(allocator, self.io, vad_path);
        defer model.deinit();

        const raw_segs = try model.detectSegments(allocator, pcm_16k, .{ .threshold = threshold });
        defer allocator.free(raw_segs);

        const out = try allocator.alloc(chunking.VadSegment, raw_segs.len);
        for (raw_segs, 0..) |s, i| {
            out[i] = .{
                .start_sample = s.start_sample,
                .end_sample = s.end_sample,
            };
        }
        return out;
    }

    pub fn runDiarization(
        self: *ModelScheduler,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
    ) ![]diarize_align.DiarSegment {
        const diar_path = self.diarize_model_path orelse return error.DiarizationUnavailable;
        self.engine_lock.lock(self.io);
        defer self.engine_lock.unlock(self.io);

        // Release heavy STT weights from RAM before loading Nemotron-3-Diarization
        self.unloadCachedSttUnlocked();

        _ = self.active_leases.fetchAdd(1, .acq_rel);
        defer _ = self.active_leases.fetchSub(1, .acq_rel);

        var model = try nemotron_diar.NemotronDiarizer.initFromGguf(allocator, self.io, diar_path, self.threads);
        defer model.deinit();

        const raw = try model.diarize(allocator, pcm_16k, .{});
        defer allocator.free(raw);

        const out = try allocator.alloc(diarize_align.DiarSegment, raw.len);
        errdefer allocator.free(out);
        for (raw, 0..) |s, i| {
            out[i] = .{
                .start = s.start_s,
                .end = s.end_s,
                .speaker_id = try std.fmt.allocPrint(allocator, "speaker_{d}", .{s.speaker + 1}),
            };
        }
        return out;
    }
};

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn buildSingleSegmentEstimated(
    allocator: std.mem.Allocator,
    raw_text: []const u8,
    start_s: f64,
    end_s: f64,
) !ChunkTranscribeResult {
    const trimmed = std.mem.trim(u8, raw_text, " \r\n\t");
    if (trimmed.len == 0) {
        return .{ .segments = try allocator.alloc(chunking.Segment, 0), .words_source = .none };
    }
    var words_list = std.ArrayListUnmanaged(chunking.Word).empty;
    errdefer {
        for (words_list.items) |*w| w.deinit(allocator);
        words_list.deinit(allocator);
    }
    var it = std.mem.tokenizeAny(u8, trimmed, " \r\n\t");
    var total_chars: usize = 0;
    while (it.next()) |tok| {
        total_chars += tok.len;
        try words_list.append(allocator, .{
            .word = try allocator.dupe(u8, tok),
            .start = start_s,
            .end = end_s,
        });
    }
    const dur = @max(0.0, end_s - start_s);
    if (total_chars > 0 and words_list.items.len > 0) {
        var acc: usize = 0;
        for (words_list.items) |*w| {
            const frac0 = @as(f64, @floatFromInt(acc)) / @as(f64, @floatFromInt(total_chars));
            acc += w.word.len;
            const frac1 = @as(f64, @floatFromInt(acc)) / @as(f64, @floatFromInt(total_chars));
            w.start = start_s + dur * frac0;
            w.end = start_s + dur * frac1;
        }
    }
    const segs = try allocator.alloc(chunking.Segment, 1);
    segs[0] = .{
        .id = 0,
        .start = start_s,
        .end = end_s,
        .text = try allocator.dupe(u8, trimmed),
        .words = try words_list.toOwnedSlice(allocator),
    };
    return .{ .segments = segs, .words_source = .estimated };
}

test "ModelScheduler register, resolve aliases, and block selectModel on active job" {
    const alloc = std.testing.allocator;
    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();

    var sched = ModelScheduler.init(alloc, threaded.io(), 0, 1);
    defer sched.deinit();

    try sched.registerModel("qwen3-asr-0.6b", "/tmp/qwen3.gguf", .stt, .qwen3_asr_gguf, &.{"qwen3-asr"});
    try sched.registerModel("whisper-large-v3-turbo-q5_0", "/tmp/whisper.bin", .stt, .whisper_ggml, &.{"whisper-large-v3-turbo"});

    try std.testing.expectEqualStrings("qwen3-asr-0.6b", sched.resolveModel(null).?.id);
    try std.testing.expectEqualStrings("qwen3-asr-0.6b", sched.resolveModel("qwen3-asr").?.id);
    try std.testing.expectEqualStrings("whisper-large-v3-turbo-q5_0", sched.resolveModel("WHISPER-LARGE-V3-TURBO").?.id);

    try std.testing.expectError(error.ModelSwitchBlockedByActiveJob, sched.selectModel("whisper-large-v3-turbo", true));
    const selected = try sched.selectModel("whisper-large-v3-turbo", false);
    try std.testing.expectEqualStrings("whisper-large-v3-turbo-q5_0", selected);
    try std.testing.expectEqualStrings("whisper-large-v3-turbo-q5_0", sched.resolveModel(null).?.id);
}
