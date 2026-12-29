//! Pure-Zig OpenAI-compatible STT/VAD/Diarization HTTP server (`z-infer serve`).
//! Compatible with `audiobook-studio` (`make stt-server`) and `audio_transcript_check`
//! on `http://127.0.0.1:8093/v1`.

const std = @import("std");
const builtin = @import("builtin");
const audio = @import("../core/audio.zig");
const gguf = @import("../core/gguf.zig");
const gemma_tok = @import("../core/gemma_tokenizer.zig");
const gemma4 = @import("../models/gemma4.zig");
const embeddinggemma = @import("../models/embeddinggemma.zig");
const embeddinggemma2 = @import("../models/embeddinggemma2.zig");
const higgs_tts_v3 = @import("../models/higgs_tts_v3.zig");
const chunking = @import("chunking.zig");
const diarize_align = @import("diarize_align.zig");
const multipart = @import("multipart.zig");
const jobs = @import("jobs.zig");
const registry = @import("registry.zig");

pub const MAX_ACTIVE_CONNECTIONS: usize = 8;
pub const DEFAULT_FFMPEG_TIMEOUT_SEC: u64 = 600;

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8093,
    models_dir: ?[]const u8 = null,
    default_model: ?[]const u8 = null,
    default_language: []const u8 = "ru",
    jobs_dir: []const u8 = ".z_infer_jobs",
    api_key: ?[]const u8 = null,
    cors_origins: ?[]const u8 = null,
    allow_audio_root: ?[]const u8 = null,
    mem_budget_bytes: usize = registry.DEFAULT_MEMORY_BUDGET_BYTES,
    max_upload_bytes: u64 = jobs.DEFAULT_MAX_UPLOAD_BYTES,
    ffmpeg_timeout_sec: u64 = DEFAULT_FFMPEG_TIMEOUT_SEC,
    threads: usize = 0,
    tts_model_dir: ?[]const u8 = null,
    tts_voice_cache: ?[]const u8 = null,
    tts_use_gpu: bool = builtin.os.tag == .macos,
};

pub const HttpServer = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    config: ServerConfig,
    scheduler: registry.ModelScheduler,
    jobs_store: jobs.JobsStore,
    job_exec_lock: registry.SpinFutexLock = .{},
    tts_model: ?higgs_tts_v3.HiggsTtsV3 = null,
    active_conns: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    stopping: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn init(allocator: std.mem.Allocator, io: std.Io, config: ServerConfig) !HttpServer {
        var sched = registry.ModelScheduler.init(allocator, io, config.mem_budget_bytes, config.threads);
        errdefer sched.deinit();

        if (config.models_dir) |dir| {
            sched.discoverInDir(dir);
        }

        var store = try jobs.JobsStore.init(allocator, io, .{
            .jobs_dir = config.jobs_dir,
        });
        errdefer store.deinit();
        _ = store.bootRecovery(0) catch {};

        var tts_model: ?higgs_tts_v3.HiggsTtsV3 = null;
        errdefer if (tts_model) |*m| m.deinit();
        if (config.tts_model_dir) |dir| {
            tts_model = try higgs_tts_v3.HiggsTtsV3.initFromDir(allocator, io, dir, config.threads);
        }

        return .{
            .allocator = allocator,
            .io = io,
            .config = config,
            .scheduler = sched,
            .jobs_store = store,
            .tts_model = tts_model,
        };
    }

    pub fn deinit(self: *HttpServer) void {
        self.stopping.store(true, .release);
        if (self.tts_model) |*m| m.deinit();
        self.jobs_store.deinit();
        self.scheduler.deinit();
    }

    fn nowSec(self: *const HttpServer) i64 {
        const ts = std.Io.Clock.real.now(self.io);
        return @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_s));
    }

    fn nowMs(self: *const HttpServer) i64 {
        const ts = std.Io.Clock.awake.now(self.io);
        return @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
    }

    fn logInfo(self: *const HttpServer, comptime fmt: []const u8, args: anytype) void {
        var buf: [1024]u8 = undefined;
        var w = std.Io.File.stderr().writer(self.io, &buf);
        w.interface.print("[z-infer] " ++ fmt ++ "\n", args) catch {};
        w.interface.flush() catch {};
    }

    const ConnThreadArgs = struct {
        server: *HttpServer,
        stream: std.Io.net.Stream,
    };

    fn handleStreamThunk(args: *ConnThreadArgs) void {
        const srv = args.server;
        const st = args.stream;
        srv.allocator.destroy(args);
        srv.handleStream(st);
    }

    pub fn serve(self: *HttpServer) !void {
        const addr = try std.Io.net.IpAddress.parse(self.config.host, self.config.port);
        var tcp_server = try addr.listen(self.io, .{ .reuse_address = true });
        defer tcp_server.deinit(self.io);

        while (!self.stopping.load(.acquire)) {
            const stream = tcp_server.accept(self.io) catch |err| {
                if (self.stopping.load(.acquire)) break;
                if (err == error.Canceled) break;
                continue;
            };
            const args = self.allocator.create(ConnThreadArgs) catch {
                self.handleStream(stream);
                continue;
            };
            args.* = .{ .server = self, .stream = stream };
            if (std.Thread.spawn(.{}, handleStreamThunk, .{args})) |th| {
                th.detach();
            } else |_| {
                self.allocator.destroy(args);
                self.handleStream(stream);
            }
        }
    }

    pub fn handleStream(self: *HttpServer, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);

        const prev = self.active_conns.fetchAdd(1, .acq_rel);
        defer _ = self.active_conns.fetchSub(1, .acq_rel);

        var read_buf: [16384]u8 = undefined;
        var write_buf: [16384]u8 = undefined;
        var net_reader = stream.reader(self.io, &read_buf);
        var net_writer = stream.writer(self.io, &write_buf);
        var http_server = std.http.Server.init(&net_reader.interface, &net_writer.interface);

        var req = http_server.receiveHead() catch return;

        if (prev >= MAX_ACTIVE_CONNECTIONS) {
            self.sendJsonError(&req, .service_unavailable, "SERVICE_UNAVAILABLE", "too many concurrent connections", false, null);
            return;
        }

        self.routeRequest(&req);
    }

    fn routeRequest(self: *HttpServer, req: *std.http.Server.Request) void {
        const target = req.head.target;
        const qmark = std.mem.indexOfScalar(u8, target, '?');
        const route_path = if (qmark) |idx| target[0..idx] else target;
        const query_str = if (qmark) |idx| target[idx + 1 ..] else "";
        const is_jobs_route = std.mem.eql(u8, route_path, "/v1/audio/jobs") or std.mem.startsWith(u8, route_path, "/v1/audio/jobs/");

        var origin_hdr: ?[]const u8 = null;
        var auth_hdr: ?[]const u8 = null;
        var content_type: ?[]const u8 = null;
        var if_none_match: ?[]const u8 = null;

        var it = req.iterateHeaders();
        while (it.next()) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, "origin")) {
                origin_hdr = h.value;
            } else if (std.ascii.eqlIgnoreCase(h.name, "authorization")) {
                auth_hdr = h.value;
            } else if (std.ascii.eqlIgnoreCase(h.name, "content-type")) {
                content_type = h.value;
            } else if (std.ascii.eqlIgnoreCase(h.name, "if-none-match")) {
                if_none_match = h.value;
            }
        }

        if (req.head.method == .OPTIONS) {
            self.sendCorsPreflight(req, is_jobs_route, origin_hdr);
            return;
        }

        const authed = self.checkAuth(auth_hdr);

        if (req.head.method == .GET and std.mem.eql(u8, route_path, "/health")) {
            self.handleHealth(req, authed, origin_hdr);
            return;
        }

        if (!authed) {
            self.sendUnauthorized(req, is_jobs_route, origin_hdr);
            return;
        }

        if (req.head.method == .GET) {
            if (std.mem.eql(u8, route_path, "/v1/models") or std.mem.eql(u8, route_path, "/models")) {
                self.handleListModels(req, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/audio/jobs")) {
                self.handleListJobs(req, query_str, origin_hdr);
                return;
            }
            if (std.mem.startsWith(u8, route_path, "/v1/audio/jobs/")) {
                const rel = route_path["/v1/audio/jobs/".len..];
                if (std.mem.endsWith(u8, rel, "/result")) {
                    const job_id = rel[0 .. rel.len - "/result".len];
                    self.handleGetJobResult(req, job_id, origin_hdr);
                    return;
                }
                self.handleGetJob(req, rel, query_str, if_none_match, origin_hdr);
                return;
            }
            self.sendJsonError(req, .not_found, "NOT_FOUND", "route not found", is_jobs_route, origin_hdr);
            return;
        }

        if (req.head.method == .POST) {
            if (std.mem.eql(u8, route_path, "/v1/models/select") or std.mem.eql(u8, route_path, "/models/select")) {
                self.handleSelectModel(req, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/audio/jobs")) {
                self.handleCreateJob(req, content_type, origin_hdr);
                return;
            }
            if (std.mem.startsWith(u8, route_path, "/v1/audio/jobs/")) {
                const rel = route_path["/v1/audio/jobs/".len..];
                self.handleJobAction(req, rel, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/audio/transcriptions")) {
                self.handleTranscribe(req, content_type, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/audio/transcriptions/batch")) {
                self.handleTranscribeBatch(req, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/audio/diarization")) {
                self.handleDiarization(req, content_type, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/audio/phonemes")) {
                self.handlePhonemes(req, content_type, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/audio/speech")) {
                self.handleSpeech(req, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/audio/speech/batch")) {
                self.handleSpeechBatch(req, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/chat/completions")) {
                self.handleChatCompletions(req, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/completions")) {
                self.handleCompletions(req, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/embeddings")) {
                self.handleEmbeddings(req, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/decide")) {
                self.handleDecide(req, origin_hdr);
                return;
            }
            self.sendJsonError(req, .not_found, "NOT_FOUND", "route not found", is_jobs_route, origin_hdr);
            return;
        }

        self.sendJsonError(req, .method_not_allowed, "METHOD_NOT_ALLOWED", "method not allowed", is_jobs_route, origin_hdr);
    }

    fn checkAuth(self: *const HttpServer, auth_hdr: ?[]const u8) bool {
        const expected = self.config.api_key orelse return true;
        if (expected.len == 0) return true;
        const hdr = auth_hdr orelse return false;
        const prefix = "Bearer ";
        if (!std.mem.startsWith(u8, hdr, prefix)) return false;
        const token = hdr[prefix.len..];
        if (token.len != expected.len) return false;
        var diff: u8 = 0;
        for (token, expected) |a, b| diff |= a ^ b;
        return diff == 0;
    }

    fn corsOriginFor(self: *const HttpServer, is_jobs_route: bool, origin_hdr: ?[]const u8) ?[]const u8 {
        if (!is_jobs_route) return "*";
        const orig = origin_hdr orelse return null;
        if (std.mem.startsWith(u8, orig, "http://localhost") or
            std.mem.startsWith(u8, orig, "http://127.0.0.1") or
            std.mem.startsWith(u8, orig, "http://[::1]"))
        {
            return orig;
        }
        if (self.config.cors_origins) |extra| {
            var it = std.mem.splitScalar(u8, extra, ',');
            while (it.next()) |item| {
                const trimmed = std.mem.trim(u8, item, " \t");
                if (trimmed.len > 0 and std.mem.eql(u8, trimmed, orig)) return orig;
            }
        }
        return null;
    }

    fn sendCorsPreflight(self: *HttpServer, req: *std.http.Server.Request, is_jobs_route: bool, origin_hdr: ?[]const u8) void {
        const allow_origin = self.corsOriginFor(is_jobs_route, origin_hdr) orelse "";
        const headers = [_]std.http.Header{
            .{ .name = "Access-Control-Allow-Origin", .value = allow_origin },
            .{ .name = "Access-Control-Allow-Methods", .value = "GET, POST, OPTIONS" },
            .{ .name = "Access-Control-Allow-Headers", .value = "Content-Type, Authorization, If-None-Match" },
            .{ .name = "Access-Control-Expose-Headers", .value = "ETag, Retry-After" },
            .{ .name = "Vary", .value = "Origin" },
        };
        req.respond("", .{
            .status = .no_content,
            .extra_headers = if (allow_origin.len > 0) &headers else &.{},
        }) catch {};
    }

    fn sendUnauthorized(self: *HttpServer, req: *std.http.Server.Request, is_jobs_route: bool, origin_hdr: ?[]const u8) void {
        const allow_origin = self.corsOriginFor(is_jobs_route, origin_hdr) orelse "*";
        const headers = [_]std.http.Header{
            .{ .name = "Content-Type", .value = "application/json" },
            .{ .name = "WWW-Authenticate", .value = "Bearer" },
            .{ .name = "Access-Control-Allow-Origin", .value = allow_origin },
        };
        req.respond("{\"code\":\"UNAUTHORIZED\",\"error\":\"missing or invalid Bearer token\"}", .{
            .status = .unauthorized,
            .extra_headers = &headers,
        }) catch {};
    }

    fn sendJson(
        self: *HttpServer,
        req: *std.http.Server.Request,
        status: std.http.Status,
        body: []const u8,
        is_jobs_route: bool,
        origin_hdr: ?[]const u8,
        etag: ?[]const u8,
        retry_after: ?[]const u8,
    ) void {
        var hdrs_buf: [6]std.http.Header = undefined;
        var count: usize = 0;
        hdrs_buf[count] = .{ .name = "Content-Type", .value = "application/json" };
        count += 1;
        if (self.corsOriginFor(is_jobs_route, origin_hdr)) |orig| {
            hdrs_buf[count] = .{ .name = "Access-Control-Allow-Origin", .value = orig };
            count += 1;
        }
        if (is_jobs_route) {
            hdrs_buf[count] = .{ .name = "Vary", .value = "Origin" };
            count += 1;
        }
        if (etag) |e| {
            hdrs_buf[count] = .{ .name = "ETag", .value = e };
            count += 1;
        }
        if (retry_after) |ra| {
            hdrs_buf[count] = .{ .name = "Retry-After", .value = ra };
            count += 1;
        }
        req.respond(body, .{
            .status = status,
            .extra_headers = hdrs_buf[0..count],
        }) catch {};
    }

    fn sendJsonError(
        self: *HttpServer,
        req: *std.http.Server.Request,
        status: std.http.Status,
        code: []const u8,
        msg: []const u8,
        is_jobs_route: bool,
        origin_hdr: ?[]const u8,
    ) void {
        const body = std.fmt.allocPrint(self.allocator, "{{\"code\":\"{s}\",\"error\":\"{s}\"}}", .{ code, msg }) catch return;
        defer self.allocator.free(body);
        const ra: ?[]const u8 = if (status == .service_unavailable or status == .too_many_requests) "5" else null;
        self.sendJson(req, status, body, is_jobs_route, origin_hdr, null, ra);
    }

    fn handleHealth(self: *HttpServer, req: *std.http.Server.Request, authed: bool, origin_hdr: ?[]const u8) void {
        if (!authed) {
            self.sendJson(req, .ok, "{\"status\":\"ok\"}", false, origin_hdr, null, null);
            return;
        }
        var out = std.ArrayListUnmanaged(u8).empty;
        defer out.deinit(self.allocator);
        const active = self.scheduler.active_model_id orelse "";
        out.appendSlice(self.allocator, "{\"status\":\"ok\",\"backend\":\"z-infer\",\"model\":\"") catch return;
        out.appendSlice(self.allocator, active) catch return;
        out.appendSlice(self.allocator, "\",\"active_model\":\"") catch return;
        out.appendSlice(self.allocator, active) catch return;
        out.appendSlice(self.allocator, "\",\"models\":[") catch return;
        var first = true;
        for (self.scheduler.models.items) |m| {
            if (m.kind != .stt) continue;
            if (!first) out.append(self.allocator, ',') catch return;
            first = false;
            const entry = std.fmt.allocPrint(self.allocator, "{{\"id\":\"{s}\",\"object\":\"model\",\"backend\":\"z-infer\",\"target\":\"{s}\"}}", .{ m.id, m.target_path }) catch return;
            defer self.allocator.free(entry);
            out.appendSlice(self.allocator, entry) catch return;
        }
        const has_diar = self.scheduler.diarize_model_path != null;
        const tail = std.fmt.allocPrint(
            self.allocator,
            "],\"diarization\":{{\"available\":{}}},\"capabilities\":{{\"resumable_jobs\":true,\"protocol_version\":\"{s}\",\"jobs\":true,\"vad\":{},\"diarization\":{}}}}}",
            .{ has_diar, jobs.PROTOCOL_VERSION, self.scheduler.vad_model_path != null, has_diar },
        ) catch return;
        defer self.allocator.free(tail);
        out.appendSlice(self.allocator, tail) catch return;
        self.sendJson(req, .ok, out.items, false, origin_hdr, null, null);
    }

    fn handleListModels(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        var out = std.ArrayListUnmanaged(u8).empty;
        defer out.deinit(self.allocator);
        out.appendSlice(self.allocator, "{\"object\":\"list\",\"data\":[") catch return;
        var first = true;
        for (self.scheduler.models.items) |m| {
            if (m.kind != .stt) continue;
            if (!first) out.append(self.allocator, ',') catch return;
            first = false;
            const entry = std.fmt.allocPrint(self.allocator, "{{\"id\":\"{s}\",\"object\":\"model\",\"backend\":\"z-infer\",\"target\":\"{s}\"}}", .{ m.id, m.target_path }) catch return;
            defer self.allocator.free(entry);
            out.appendSlice(self.allocator, entry) catch return;
        }
        const active = self.scheduler.active_model_id orelse "";
        const tail = std.fmt.allocPrint(self.allocator, "],\"active_model\":\"{s}\"}}", .{active}) catch return;
        defer self.allocator.free(tail);
        out.appendSlice(self.allocator, tail) catch return;
        self.sendJson(req, .ok, out.items, false, origin_hdr, null, null);
    }

    fn readSmallBody(self: *HttpServer, req: *std.http.Server.Request, max_bytes: usize) ![]u8 {
        var buf: [4096]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        return try r.allocRemaining(self.allocator, std.Io.Limit.limited(max_bytes));
    }

    fn handleSelectModel(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        const body = self.readSmallBody(req, 64 * 1024) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read request body", false, origin_hdr);
            return;
        };
        defer self.allocator.free(body);

        const Parsed = struct { model: []const u8 };
        const parsed = std.json.parseFromSlice(Parsed, self.allocator, body, .{ .ignore_unknown_fields = true }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_JSON", "expected JSON with model field", false, origin_hdr);
            return;
        };
        defer parsed.deinit();

        const has_active_job = self.jobs_store.debugCheckInvariants().non_terminal_jobs > 0;
        const selected = self.scheduler.selectModel(parsed.value.model, has_active_job) catch |err| {
            switch (err) {
                error.ModelSwitchBlockedByActiveJob => self.sendJsonError(req, .service_unavailable, "MODEL_SWITCH_BLOCKED_BY_ACTIVE_JOB", "cannot switch model while a job is active", false, origin_hdr),
                error.ModelBusy => self.sendJsonError(req, .service_unavailable, "MODEL_BUSY", "model engine is busy", false, origin_hdr),
                error.ModelNotFound => self.sendJsonError(req, .bad_request, "MODEL_NOT_FOUND", "requested model not found", false, origin_hdr),
                else => self.sendJsonError(req, .internal_server_error, "INTERNAL_ERROR", "failed to select model", false, origin_hdr),
            }
            return;
        };

        const resp = std.fmt.allocPrint(self.allocator, "{{\"status\":\"ok\",\"active_model\":\"{s}\",\"model\":\"{s}\"}}", .{ selected, selected }) catch return;
        defer self.allocator.free(resp);
        self.sendJson(req, .ok, resp, false, origin_hdr, null, null);
    }

    fn parseOptionalBool(val: ?[]const u8, default_val: bool) bool {
        const s = val orelse return default_val;
        const t = std.mem.trim(u8, s, " \r\n\t");
        if (t.len == 0) return default_val;
        if (std.ascii.eqlIgnoreCase(t, "true") or std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "yes")) return true;
        if (std.ascii.eqlIgnoreCase(t, "false") or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "no")) return false;
        return default_val;
    }

    fn parseOptionalUsize(val: ?[]const u8) ?usize {
        const s = val orelse return null;
        const t = std.mem.trim(u8, s, " \r\n\t");
        if (t.len == 0) return null;
        return std.fmt.parseInt(usize, t, 10) catch null;
    }

    fn getQueryParam(query_str: []const u8, key: []const u8) ?[]const u8 {
        var it = std.mem.splitScalar(u8, query_str, '&');
        while (it.next()) |pair| {
            const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
            if (std.mem.eql(u8, pair[0..eq], key)) return pair[eq + 1 ..];
        }
        return null;
    }

    fn formatJobSummaryJson(self: *HttpServer, meta: *const jobs.JobMeta, reused: ?bool) ![]u8 {
        const now = self.nowSec();
        const elapsed_s: f64 = @floatFromInt(@max(0, (if (meta.status.isTerminal()) meta.updated_at else now) - meta.created_at));
        var out = std.ArrayListUnmanaged(u8).empty;
        errdefer out.deinit(self.allocator);

        const base = try std.fmt.allocPrint(
            self.allocator,
            "{{\"protocol\":\"{s}\",\"job_id\":\"{s}\",\"client_job_id\":\"{s}\",\"status\":\"{s}\",\"stage\":\"{s}\",\"revision\":{d},\"file_sha256\":\"{s}\",\"params_hash\":\"{s}\",\"created_at\":{d},\"updated_at\":{d},\"acked\":{},\"progress\":{{\"percent\":{d:.2},\"chunks_done\":{d},\"chunks_total\":{d},\"elapsed_s\":{d:.2}}}",
            .{
                jobs.PROTOCOL_VERSION,
                meta.job_id,
                meta.client_job_id orelse "",
                meta.status.toString(),
                meta.stage.toString(),
                meta.revision,
                meta.file_sha256,
                meta.params_hash,
                meta.created_at,
                meta.updated_at,
                meta.acked_at != null,
                meta.progress,
                meta.chunks_done,
                meta.chunks_total,
                elapsed_s,
            },
        );
        defer self.allocator.free(base);
        try out.appendSlice(self.allocator, base);
        if (reused) |r| {
            const rs = try std.fmt.allocPrint(self.allocator, ",\"reused\":{}", .{r});
            defer self.allocator.free(rs);
            try out.appendSlice(self.allocator, rs);
        }
        if (meta.error_message) |em| {
            try out.appendSlice(self.allocator, ",\"error\":{\"code\":\"JOB_FAILED\",\"message\":");
            try appendJsonEscaped(self.allocator, &out, em);
            try out.appendSlice(self.allocator, ",\"retryable\":true}");
        }
        try out.append(self.allocator, '}');
        return try out.toOwnedSlice(self.allocator);
    }

    fn handleListJobs(self: *HttpServer, req: *std.http.Server.Request, query_str: []const u8, origin_hdr: ?[]const u8) void {
        const filter_cid = getQueryParam(query_str, "client_job_id");
        const filter_sha = getQueryParam(query_str, "file_sha256");

        const snaps = self.jobs_store.listJobSnapshots(self.allocator) catch {
            self.sendJsonError(req, .internal_server_error, "INTERNAL_ERROR", "failed to list jobs", true, origin_hdr);
            return;
        };
        defer {
            for (snaps) |*s| s.deinit(self.allocator);
            self.allocator.free(snaps);
        }

        var out = std.ArrayListUnmanaged(u8).empty;
        defer out.deinit(self.allocator);
        out.appendSlice(self.allocator, "{\"object\":\"list\",\"protocol\":\"stt-jobs/v1\",\"data\":[") catch return;
        var first = true;
        for (snaps) |*m| {
            if (filter_cid) |cid| {
                if (m.client_job_id == null or !std.mem.eql(u8, m.client_job_id.?, cid)) continue;
            }
            if (filter_sha) |sha| {
                if (!std.ascii.eqlIgnoreCase(m.file_sha256, sha)) continue;
            }
            const item = self.formatJobSummaryJson(m, null) catch continue;
            defer self.allocator.free(item);
            if (!first) out.append(self.allocator, ',') catch return;
            first = false;
            out.appendSlice(self.allocator, item) catch return;
        }
        out.appendSlice(self.allocator, "]}") catch return;
        self.sendJson(req, .ok, out.items, true, origin_hdr, null, null);
    }

    fn handleCreateJob(self: *HttpServer, req: *std.http.Server.Request, content_type: ?[]const u8, origin_hdr: ?[]const u8) void {
        const ctype = content_type orelse "";
        const boundary = multipart.extractBoundary(ctype) catch {
            self.sendJsonError(req, .bad_request, "INVALID_CONTENT_TYPE", "POST /v1/audio/jobs requires multipart/form-data", true, origin_hdr);
            return;
        };

        var rbuf: [16384]u8 = undefined;
        const reader = req.readerExpectContinue(&rbuf) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read multipart stream", true, origin_hdr);
            return;
        };

        var parsed = multipart.parseMultipart(self.allocator, self.io, reader, boundary, .{
            .temp_dir = self.config.jobs_dir,
            .max_upload_bytes = self.config.max_upload_bytes,
        }) catch |err| {
            if (err == error.PayloadTooLarge) {
                self.sendJsonError(req, .payload_too_large, "PAYLOAD_TOO_LARGE", "uploaded file exceeds max_upload_bytes", true, origin_hdr);
                return;
            }
            self.sendJsonError(req, .bad_request, "INVALID_MULTIPART", "failed to parse multipart body", true, origin_hdr);
            return;
        };
        defer parsed.deinit(self.allocator);

        const file = parsed.file orelse {
            self.sendJsonError(req, .bad_request, "MISSING_FILE", "multipart form requires file field", true, origin_hdr);
            return;
        };
        const client_job_id = parsed.getField("client_job_id") orelse "default";
        const expected_sha = parsed.getField("file_sha256");
        if (expected_sha) |exp| {
            if (exp.len > 0 and !std.ascii.eqlIgnoreCase(exp, &file.sha256_hex)) {
                self.sendJsonError(req, .unprocessable_entity, "FILE_SHA256_MISMATCH", "uploaded file sha256 does not match", true, origin_hdr);
                return;
            }
        }
        const model_field = parsed.getField("model") orelse "";
        const lang_field = parsed.getField("language") orelse self.config.default_language;
        const diarize_flag = parseOptionalBool(parsed.getField("diarize"), false);
        const split_on_spk = parseOptionalBool(parsed.getField("split_on_speaker_change"), true);
        const min_spk = parseOptionalUsize(parsed.getField("min_speakers"));
        const max_spk = parseOptionalUsize(parsed.getField("max_speakers"));
        const auto_start = parseOptionalBool(parsed.getField("auto_start"), true);
        const params_hash = std.fmt.allocPrint(
            self.allocator,
            "{s}:{s}:d={}:s={}:min={d}:max={d}",
            .{ model_field, lang_field, diarize_flag, split_on_spk, min_spk orelse 0, max_spk orelse 0 },
        ) catch return;
        defer self.allocator.free(params_hash);

        const now = self.nowSec();
        const res = self.jobs_store.createOrReuseJob(.{
            .client_job_id = client_job_id,
            .file_sha256 = &file.sha256_hex,
            .params_hash = params_hash,
            .auto_start = auto_start,
            .now_sec = now,
        }) catch |err| {
            switch (err) {
                error.JobParamsMismatch => self.sendJsonError(req, .conflict, "JOB_PARAMS_MISMATCH", "client_job_id already exists with different file or params", true, origin_hdr),
                error.TooManyQueuedJobs => self.sendJsonError(req, .too_many_requests, "TOO_MANY_QUEUED_JOBS", "too many active jobs", true, origin_hdr),
                else => self.sendJsonError(req, .internal_server_error, "INTERNAL_ERROR", "failed to create job", true, origin_hdr),
            }
            return;
        };
        defer self.allocator.free(res.job_id);

        const job_audio_path = std.fmt.allocPrint(self.allocator, "{s}/{s}/source_upload", .{ self.config.jobs_dir, res.job_id }) catch return;
        defer self.allocator.free(job_audio_path);
        if (!res.reused) {
            std.Io.Dir.cwd().rename(file.temp_path, std.Io.Dir.cwd(), job_audio_path, self.io) catch {};
        } else {
            std.Io.Dir.cwd().deleteFile(self.io, file.temp_path) catch {};
        }

        if (res.status == .queued) {
            self.spawnJobWorker(res.job_id, model_field, lang_field, parsed.getField("chunk_sec"), diarize_flag, split_on_spk, min_spk, max_spk);
        }

        var snap = self.jobs_store.getJobSnapshot(res.job_id) orelse {
            self.sendJsonError(req, .internal_server_error, "INTERNAL_ERROR", "created job snapshot missing", true, origin_hdr);
            return;
        };
        defer snap.deinit(self.allocator);

        const etag = jobs.formatEtag(self.allocator, snap.job_id, snap.revision) catch return;
        defer self.allocator.free(etag);
        const body = self.formatJobSummaryJson(&snap, res.reused) catch return;
        defer self.allocator.free(body);

        self.sendJson(req, if (res.reused) .ok else .accepted, body, true, origin_hdr, etag, null);
    }

    fn handleGetJob(self: *HttpServer, req: *std.http.Server.Request, job_id: []const u8, query_str: []const u8, if_none_match: ?[]const u8, origin_hdr: ?[]const u8) void {
        const wait_rev: ?u64 = if (getQueryParam(query_str, "wait_revision")) |wr| (std.fmt.parseInt(u64, wr, 10) catch null) else null;
        const timeout_s: f64 = blk: {
            if (getQueryParam(query_str, "timeout_s")) |ts| {
                const v = std.fmt.parseFloat(f64, ts) catch 25.0;
                break :blk std.math.clamp(v, 0.05, 25.0);
            }
            break :blk 25.0;
        };

        if (wait_rev) |wr| {
            self.jobs_store.acquireWaiter() catch {};
            defer self.jobs_store.releaseWaiter();
            const deadline_ms = self.nowMs() + @as(i64, @intFromFloat(timeout_s * 1000.0));
            while (self.nowMs() < deadline_ms and !self.stopping.load(.acquire)) {
                var cur = self.jobs_store.getJobSnapshot(job_id) orelse break;
                const done_wait = cur.revision > wr or cur.status.isTerminal();
                cur.deinit(self.allocator);
                if (done_wait) break;
                self.io.sleep(.fromMilliseconds(100), .awake) catch break;
            }
        }

        var meta = self.jobs_store.getJobSnapshot(job_id) orelse {
            self.sendJsonError(req, .not_found, "JOB_NOT_FOUND", "job not found", true, origin_hdr);
            return;
        };
        defer meta.deinit(self.allocator);

        const etag = jobs.formatEtag(self.allocator, meta.job_id, meta.revision) catch return;
        defer self.allocator.free(etag);

        if (if_none_match) |inm| {
            if (std.mem.eql(u8, std.mem.trim(u8, inm, " "), etag)) {
                self.sendJson(req, .not_modified, "", true, origin_hdr, etag, null);
                return;
            }
        }

        const body = self.formatJobSummaryJson(&meta, null) catch return;
        defer self.allocator.free(body);
        self.sendJson(req, .ok, body, true, origin_hdr, etag, null);
    }

    fn handleGetJobResult(self: *HttpServer, req: *std.http.Server.Request, job_id: []const u8, origin_hdr: ?[]const u8) void {
        var meta = self.jobs_store.getJobSnapshot(job_id) orelse {
            self.sendJsonError(req, .not_found, "JOB_NOT_FOUND", "job not found", true, origin_hdr);
            return;
        };
        defer meta.deinit(self.allocator);

        if (meta.acked_at != null) {
            self.sendJsonError(req, .gone, "JOB_ALREADY_ACKED", "job result was already acknowledged and cleaned up", true, origin_hdr);
            return;
        }
        if (meta.status == .canceled) {
            self.sendJsonError(req, .conflict, "JOB_CANCELED", "job was canceled", true, origin_hdr);
            return;
        }
        if (meta.status != .completed) {
            self.sendJsonError(req, .conflict, "JOB_NOT_COMPLETED", "job has not completed yet", true, origin_hdr);
            return;
        }
        const result_path = std.fmt.allocPrint(self.allocator, "{s}/{s}/result.json", .{ self.config.jobs_dir, job_id }) catch return;
        defer self.allocator.free(result_path);
        const result_body = std.Io.Dir.cwd().readFileAlloc(self.io, result_path, self.allocator, std.Io.Limit.limited(64 * 1024 * 1024)) catch {
            self.sendJsonError(req, .internal_server_error, "RESULT_MISSING", "completed job result.json not found", true, origin_hdr);
            return;
        };
        defer self.allocator.free(result_body);
        self.sendJson(req, .ok, result_body, true, origin_hdr, null, null);
    }

    fn handleJobAction(self: *HttpServer, req: *std.http.Server.Request, rel: []const u8, origin_hdr: ?[]const u8) void {
        const slash = std.mem.lastIndexOfScalar(u8, rel, '/') orelse {
            self.sendJsonError(req, .not_found, "NOT_FOUND", "invalid job action path", true, origin_hdr);
            return;
        };
        const job_id = rel[0..slash];
        const action = rel[slash + 1 ..];

        const now = self.nowSec();
        if (std.mem.eql(u8, action, "pause")) {
            _ = self.jobs_store.pause(job_id, now) catch {
                self.sendJsonError(req, .not_found, "JOB_NOT_FOUND", "job not found", true, origin_hdr);
                return;
            };
        } else if (std.mem.eql(u8, action, "resume")) {
            _ = self.jobs_store.@"resume"(job_id, now) catch {
                self.sendJsonError(req, .conflict, "JOB_NOT_RETRYABLE", "job cannot be resumed", true, origin_hdr);
                return;
            };
            self.spawnJobWorker(job_id, "", self.config.default_language, null, false, true, null, null);
        } else if (std.mem.eql(u8, action, "cancel")) {
            _ = self.jobs_store.cancel(job_id, now) catch {
                self.sendJsonError(req, .not_found, "JOB_NOT_FOUND", "job not found", true, origin_hdr);
                return;
            };
        } else if (std.mem.eql(u8, action, "ack")) {
            _ = self.jobs_store.ack(job_id, now) catch {
                self.sendJsonError(req, .not_found, "JOB_NOT_FOUND", "job not found", true, origin_hdr);
                return;
            };
            const resp = std.fmt.allocPrint(self.allocator, "{{\"job_id\":\"{s}\",\"acked\":true}}", .{job_id}) catch return;
            defer self.allocator.free(resp);
            self.sendJson(req, .ok, resp, true, origin_hdr, null, null);
            return;
        } else {
            self.sendJsonError(req, .not_found, "NOT_FOUND", "unknown job action", true, origin_hdr);
            return;
        }
        self.handleGetJob(req, job_id, "", null, origin_hdr);
    }

    fn handleTranscribe(self: *HttpServer, req: *std.http.Server.Request, content_type: ?[]const u8, origin_hdr: ?[]const u8) void {
        const ctype = content_type orelse "";
        const boundary = multipart.extractBoundary(ctype) catch {
            self.sendJsonError(req, .bad_request, "INVALID_CONTENT_TYPE", "multipart/form-data required", false, origin_hdr);
            return;
        };

        var rbuf: [16384]u8 = undefined;
        const reader = req.readerExpectContinue(&rbuf) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read body", false, origin_hdr);
            return;
        };
        var parsed = multipart.parseMultipart(self.allocator, self.io, reader, boundary, .{
            .temp_dir = self.config.jobs_dir,
            .max_upload_bytes = self.config.max_upload_bytes,
        }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_MULTIPART", "failed to parse multipart", false, origin_hdr);
            return;
        };
        defer parsed.deinit(self.allocator);

        const file = parsed.file orelse {
            self.sendJsonError(req, .bad_request, "MISSING_FILE", "file field is required", false, origin_hdr);
            return;
        };
        defer std.Io.Dir.cwd().deleteFile(self.io, file.temp_path) catch {};

        const spec = self.scheduler.resolveModel(parsed.getField("model")) orelse {
            self.sendJsonError(req, .bad_request, "MODEL_NOT_FOUND", "no STT model loaded", false, origin_hdr);
            return;
        };

        const pcm_16k = self.decodeAudioTo16k(file.temp_path) catch {
            self.sendJsonError(req, .bad_request, "INVALID_AUDIO", "failed to decode audio (WAV/ffmpeg)", false, origin_hdr);
            return;
        };
        defer self.allocator.free(pcm_16k);

        const lang = parsed.getField("language") orelse self.config.default_language;
        const chunk_sec: f64 = blk: {
            if (parsed.getField("chunk_sec")) |cs| {
                const v = std.fmt.parseFloat(f64, cs) catch 30.0;
                const max_c: f64 = if (spec.format == .whisper_ggml) 30.0 else 60.0;
                break :blk std.math.clamp(v, 1.0, max_c);
            }
            break :blk 30.0;
        };

        const chunks = self.splitChunksSmart(pcm_16k, chunk_sec, spec.format != .whisper_ggml) catch {
            self.sendJsonError(req, .internal_server_error, "CHUNKING_FAILED", "failed to split audio into chunks", false, origin_hdr);
            return;
        };
        defer self.allocator.free(chunks);

        var all_segments = std.ArrayListUnmanaged(chunking.Segment).empty;
        defer {
            for (all_segments.items) |*s| s.deinit(self.allocator);
            all_segments.deinit(self.allocator);
        }
        var skipped_silence = std.ArrayListUnmanaged(chunking.SilenceRange).empty;
        defer skipped_silence.deinit(self.allocator);
        var full_text = std.ArrayListUnmanaged(u8).empty;
        defer full_text.deinit(self.allocator);
        var words_source: registry.WordsSource = .none;

        const max_batch: usize = if (registry.ModelScheduler.supportsBatchTranscribe(spec)) registry.COHERE_MAX_BATCH_CHUNKS else 1;
        var idx: usize = 0;
        while (idx < chunks.len) {
            const batch_end = @min(idx + max_batch, chunks.len);
            const batch_count = batch_end - idx;

            var is_silent: [registry.COHERE_MAX_BATCH_CHUNKS]bool = @splat(false);
            var active_inputs: [registry.COHERE_MAX_BATCH_CHUNKS]registry.ChunkInput = undefined;
            var active_n: usize = 0;

            for (0..batch_count) |bi| {
                const ch = chunks[idx + bi];
                const slice = pcm_16k[ch.start_sample..ch.end_sample];
                if (chunking.isDeadSilence(slice)) {
                    is_silent[bi] = true;
                } else {
                    active_inputs[active_n] = .{
                        .pcm_16k = slice,
                        .start_s = ch.start_s,
                        .end_s = ch.end_s,
                    };
                    active_n += 1;
                }
            }

            var batch_results: ?[]registry.ChunkTranscribeResult = null;
            defer if (batch_results) |br| {
                for (br) |*r| r.deinit(self.allocator);
                self.allocator.free(br);
            };
            if (active_n > 0) {
                batch_results = self.scheduler.transcribeChunksBatch(self.allocator, spec, active_inputs[0..active_n], lang) catch |err| {
                    if (err == error.ModelBusy) {
                        self.sendJsonError(req, .service_unavailable, "MODEL_BUSY", "model engine is busy", false, origin_hdr);
                        return;
                    }
                    self.sendJsonError(req, .internal_server_error, "TRANSCRIBE_FAILED", "transcription failed", false, origin_hdr);
                    return;
                };
            }

            var active_cursor: usize = 0;
            for (0..batch_count) |bi| {
                const ch = chunks[idx + bi];
                if (is_silent[bi]) {
                    skipped_silence.append(self.allocator, .{ .start_s = ch.start_s, .end_s = ch.end_s }) catch {};
                    continue;
                }
                const res = batch_results.?[active_cursor];
                active_cursor += 1;
                if (res.words_source != .none) words_source = res.words_source;
                for (res.segments) |seg| {
                    var cloned = seg.clone(self.allocator, all_segments.items.len) catch continue;
                    if (cloned.text.len > 0) {
                        if (full_text.items.len > 0) full_text.append(self.allocator, ' ') catch {};
                        full_text.appendSlice(self.allocator, cloned.text) catch {};
                    }
                    all_segments.append(self.allocator, cloned) catch cloned.deinit(self.allocator);
                }
            }
            idx = batch_end;
        }

        const t0_ms = self.nowMs();
        const diarize_flag = parseOptionalBool(parsed.getField("diarize"), false);
        const split_on_spk = parseOptionalBool(parsed.getField("split_on_speaker_change"), true);
        const min_spk = parseOptionalUsize(parsed.getField("min_speakers"));
        const max_spk = parseOptionalUsize(parsed.getField("max_speakers"));

        self.logInfo("[sync] model={s} lang={s} diarize={} stage=preparing", .{ spec.id, lang, diarize_flag });
        var align_res: ?diarize_align.AlignResult = null;
        defer if (align_res) |*ar| ar.deinit(self.allocator);
        var diar_raw: ?[]diarize_align.DiarSegment = null;
        defer if (diar_raw) |dr| {
            for (dr) |s| self.allocator.free(s.speaker_id);
            self.allocator.free(dr);
        };

        if (diarize_flag and self.scheduler.diarize_model_path != null) {
            self.logInfo("[sync] stage=diarization", .{});
            if (self.scheduler.runDiarization(self.allocator, pcm_16k)) |dr| {
                diar_raw = dr;
                if (diarize_align.alignAndAnnotateSegments(self.allocator, all_segments.items, dr, split_on_spk, min_spk, max_spk)) |ar| {
                    align_res = ar;
                } else |_| {}
            } else |_| {}
        }

        const elapsed_s = @as(f64, @floatFromInt(@max(0, self.nowMs() - t0_ms))) / 1000.0;
        self.logInfo("[sync] done chunks={d} elapsed={d:.2}s", .{ chunks.len, elapsed_s });
        const final_segs = if (align_res) |ar| ar.segments else all_segments.items;
        const resp = self.formatTranscriptionJson(
            full_text.items,
            final_segs,
            skipped_silence.items,
            chunks.len,
            spec.id,
            words_source,
            elapsed_s,
            diarize_flag and align_res != null,
            if (align_res) |ar| ar.speakers else &.{},
            if (diar_raw) |dr| dr else &.{},
            if (align_res) |ar| ar.warnings else &.{},
        ) catch {
            self.sendJsonError(req, .internal_server_error, "SERIALIZE_FAILED", "failed to format JSON response", false, origin_hdr);
            return;
        };
        defer self.allocator.free(resp);
        self.sendJson(req, .ok, resp, false, origin_hdr, null, null);
    }

    const JobWorkerArgs = struct {
        server: *HttpServer,
        job_id: []u8,
        model: []u8,
        language: []u8,
        chunk_sec: f64,
        diarize: bool,
        split_on_speaker_change: bool,
        min_speakers: ?usize,
        max_speakers: ?usize,

        fn deinit(self: *JobWorkerArgs, allocator: std.mem.Allocator) void {
            allocator.free(self.job_id);
            allocator.free(self.model);
            allocator.free(self.language);
        }
    };

    fn spawnJobWorker(
        self: *HttpServer,
        job_id: []const u8,
        model: []const u8,
        language: []const u8,
        chunk_sec_str: ?[]const u8,
        diarize: bool,
        split_on_speaker_change: bool,
        min_speakers: ?usize,
        max_speakers: ?usize,
    ) void {
        const chunk_sec: f64 = if (chunk_sec_str) |cs| (std.fmt.parseFloat(f64, cs) catch 30.0) else 30.0;
        const args = self.allocator.create(JobWorkerArgs) catch return;
        args.* = .{
            .server = self,
            .job_id = self.allocator.dupe(u8, job_id) catch {
                self.allocator.destroy(args);
                return;
            },
            .model = self.allocator.dupe(u8, model) catch {
                self.allocator.free(args.job_id);
                self.allocator.destroy(args);
                return;
            },
            .language = self.allocator.dupe(u8, language) catch {
                self.allocator.free(args.job_id);
                self.allocator.free(args.model);
                self.allocator.destroy(args);
                return;
            },
            .chunk_sec = chunk_sec,
            .diarize = diarize,
            .split_on_speaker_change = split_on_speaker_change,
            .min_speakers = min_speakers,
            .max_speakers = max_speakers,
        };
        const thread = std.Thread.spawn(.{}, runJobWorker, .{args}) catch {
            args.deinit(self.allocator);
            self.allocator.destroy(args);
            return;
        };
        thread.detach();
    }

    fn runJobWorker(args: *JobWorkerArgs) void {
        const self = args.server;
        defer {
            args.deinit(self.allocator);
            self.allocator.destroy(args);
        }

        // Execute jobs strictly one at a time (FIFO) so two jobs with different models
        // never thrash/reload weights round-robin on every chunk.
        self.job_exec_lock.lock(self.io);
        defer self.job_exec_lock.unlock(self.io);

        const t0_ms = self.nowMs();

        self.jobs_store.startJob(args.job_id, self.nowSec()) catch return;
        self.logInfo("[job {s}] stage=preparing (decoding/ffmpeg)", .{args.job_id});

        const spec = self.scheduler.resolveModel(if (args.model.len > 0) args.model else null) orelse {
            self.jobs_store.failJob(args.job_id, "no STT model loaded", self.nowSec()) catch {};
            return;
        };

        const audio_path = std.fmt.allocPrint(self.allocator, "{s}/{s}/source_upload", .{ self.config.jobs_dir, args.job_id }) catch return;
        defer self.allocator.free(audio_path);

        const pcm_16k = self.decodeAudioTo16k(audio_path) catch {
            self.jobs_store.failJob(args.job_id, "failed to decode audio (WAV/ffmpeg)", self.nowSec()) catch {};
            return;
        };
        defer self.allocator.free(pcm_16k);

        const audio_dur_s = @as(f64, @floatFromInt(pcm_16k.len)) / 16000.0;
        const max_c: f64 = if (spec.format == .whisper_ggml) 30.0 else 60.0;
        const eff_chunk = std.math.clamp(args.chunk_sec, 1.0, max_c);
        const chunks = self.splitChunksSmart(pcm_16k, eff_chunk, spec.format != .whisper_ggml) catch {
            self.jobs_store.failJob(args.job_id, "failed to split audio into chunks", self.nowSec()) catch {};
            return;
        };
        defer self.allocator.free(chunks);

        var prior = self.jobs_store.repairAndLoadNdjson(self.allocator, args.job_id) catch std.ArrayList(jobs.AsrChunkRecord).empty;
        defer {
            for (prior.items) |*r| r.deinit(self.allocator);
            prior.deinit(self.allocator);
        }

        const asr_weight: f64 = if (args.diarize) 80.0 else 95.0;
        const total_u32: u32 = @intCast(chunks.len);
        var done_u32: u32 = @intCast(@min(prior.items.len, chunks.len));
        const init_pct: f64 = if (chunks.len > 0) (@as(f64, @floatFromInt(done_u32)) / @as(f64, @floatFromInt(chunks.len))) * asr_weight else asr_weight;
        self.jobs_store.updateProgress(args.job_id, .asr, init_pct, done_u32, total_u32, self.nowSec()) catch {};
        self.logInfo("[job {s}] stage=asr model={s} audio={d:.1}s chunks={d} resumed={d} diarize={}", .{ args.job_id, spec.id, audio_dur_s, chunks.len, done_u32, args.diarize });

        var all_segments = std.ArrayListUnmanaged(chunking.Segment).empty;
        defer {
            for (all_segments.items) |*s| s.deinit(self.allocator);
            all_segments.deinit(self.allocator);
        }
        var full_text = std.ArrayListUnmanaged(u8).empty;
        defer full_text.deinit(self.allocator);
        var skipped_silence = std.ArrayListUnmanaged(chunking.SilenceRange).empty;
        defer skipped_silence.deinit(self.allocator);
        var words_source: registry.WordsSource = .estimated;

        for (prior.items) |rec| {
            if (rec.text.len > 0) {
                if (full_text.items.len > 0) full_text.append(self.allocator, ' ') catch {};
                full_text.appendSlice(self.allocator, rec.text) catch {};
                all_segments.append(self.allocator, .{
                    .id = all_segments.items.len,
                    .start = rec.start_s,
                    .end = rec.end_s,
                    .text = self.allocator.dupe(u8, rec.text) catch continue,
                }) catch {};
            }
        }

        const max_batch: usize = if (registry.ModelScheduler.supportsBatchTranscribe(spec)) registry.COHERE_MAX_BATCH_CHUNKS else 1;
        var idx: usize = @min(prior.items.len, chunks.len);
        while (idx < chunks.len) {
            if (self.jobs_store.getJobSnapshot(args.job_id)) |snap_val| {
                var snap = snap_val;
                defer snap.deinit(self.allocator);
                if (snap.status == .paused or snap.status == .canceled or snap.status == .failed) return;
            }

            const batch_end = @min(idx + max_batch, chunks.len);
            const batch_count = batch_end - idx;
            const b_t0 = self.nowMs();

            var is_silent: [registry.COHERE_MAX_BATCH_CHUNKS]bool = @splat(false);
            var active_inputs: [registry.COHERE_MAX_BATCH_CHUNKS]registry.ChunkInput = undefined;
            var active_n: usize = 0;
            var batch_audio_dur_s: f64 = 0.0;

            for (0..batch_count) |bi| {
                const ch = chunks[idx + bi];
                batch_audio_dur_s += @max(0.0, ch.end_s - ch.start_s);
                const slice = pcm_16k[ch.start_sample..ch.end_sample];
                if (chunking.isDeadSilence(slice)) {
                    is_silent[bi] = true;
                } else {
                    active_inputs[active_n] = .{
                        .pcm_16k = slice,
                        .start_s = ch.start_s,
                        .end_s = ch.end_s,
                    };
                    active_n += 1;
                }
            }

            var batch_results: ?[]registry.ChunkTranscribeResult = null;
            defer if (batch_results) |br| {
                for (br) |*r| r.deinit(self.allocator);
                self.allocator.free(br);
            };
            if (active_n > 0) {
                batch_results = self.scheduler.transcribeChunksBatch(self.allocator, spec, active_inputs[0..active_n], args.language) catch {
                    self.jobs_store.failJob(args.job_id, "transcription failed on chunk", self.nowSec()) catch {};
                    return;
                };
            }

            var active_cursor: usize = 0;
            for (0..batch_count) |bi| {
                const chunk_idx = idx + bi;
                const ch = chunks[chunk_idx];
                var chunk_text = std.ArrayListUnmanaged(u8).empty;
                defer chunk_text.deinit(self.allocator);

                if (is_silent[bi]) {
                    skipped_silence.append(self.allocator, .{ .start_s = ch.start_s, .end_s = ch.end_s }) catch {};
                } else {
                    const res = batch_results.?[active_cursor];
                    active_cursor += 1;
                    if (res.words_source != .none) words_source = res.words_source;
                    for (res.segments) |seg| {
                        var cloned = seg.clone(self.allocator, all_segments.items.len) catch continue;
                        if (cloned.text.len > 0) {
                            if (chunk_text.items.len > 0) chunk_text.append(self.allocator, ' ') catch {};
                            chunk_text.appendSlice(self.allocator, cloned.text) catch {};
                            if (full_text.items.len > 0) full_text.append(self.allocator, ' ') catch {};
                            full_text.appendSlice(self.allocator, cloned.text) catch {};
                        }
                        all_segments.append(self.allocator, cloned) catch cloned.deinit(self.allocator);
                    }
                }

                self.jobs_store.appendAsrChunk(args.job_id, .{
                    .chunk_index = @intCast(chunk_idx),
                    .start_s = ch.start_s,
                    .end_s = ch.end_s,
                    .text = chunk_text.items,
                }) catch {};

                done_u32 += 1;
            }

            const b_elapsed_s = @as(f64, @floatFromInt(@max(1, self.nowMs() - b_t0))) / 1000.0;
            const rtf = b_elapsed_s / @max(0.1, batch_audio_dur_s);
            const avg_chunk_s = b_elapsed_s / @as(f64, @floatFromInt(batch_count));
            const rem_chunks = chunks.len - done_u32;
            const eta_s = @as(f64, @floatFromInt(rem_chunks)) * avg_chunk_s;
            const pct = (@as(f64, @floatFromInt(done_u32)) / @as(f64, @floatFromInt(chunks.len))) * asr_weight;
            self.jobs_store.updateProgress(args.job_id, .asr, pct, done_u32, total_u32, self.nowSec()) catch {};
            if (batch_count > 1) {
                self.logInfo("[job {s}] batch {d}/{d} (B={d}, {d:.1}s, RTF={d:.2}x, ETA={d:.0}s, {d:.0}%)", .{ args.job_id, done_u32, total_u32, batch_count, b_elapsed_s, rtf, eta_s, pct });
            } else {
                self.logInfo("[job {s}] chunk {d}/{d} ({d:.1}s, RTF={d:.2}x, ETA={d:.0}s, {d:.0}%)", .{ args.job_id, done_u32, total_u32, b_elapsed_s, rtf, eta_s, pct });
            }

            idx = batch_end;
        }

        var align_res: ?diarize_align.AlignResult = null;
        defer if (align_res) |*ar| ar.deinit(self.allocator);
        var diar_raw: ?[]diarize_align.DiarSegment = null;
        defer if (diar_raw) |dr| {
            for (dr) |s| self.allocator.free(s.speaker_id);
            self.allocator.free(dr);
        };

        if (args.diarize and self.scheduler.diarize_model_path != null) {
            self.jobs_store.updateProgress(args.job_id, .diarization, 85.0, done_u32, total_u32, self.nowSec()) catch {};
            self.logInfo("[job {s}] stage=diarization (Nemotron-3-Diarization)", .{args.job_id});
            if (self.scheduler.runDiarization(self.allocator, pcm_16k)) |dr| {
                diar_raw = dr;
                if (diarize_align.alignAndAnnotateSegments(self.allocator, all_segments.items, dr, args.split_on_speaker_change, args.min_speakers, args.max_speakers)) |ar| {
                    align_res = ar;
                } else |_| {}
            } else |_| {}
        }

        const total_elapsed_s = @as(f64, @floatFromInt(@max(0, self.nowMs() - t0_ms))) / 1000.0;
        const final_segs = if (align_res) |ar| ar.segments else all_segments.items;
        const resp = self.formatTranscriptionJson(
            full_text.items,
            final_segs,
            skipped_silence.items,
            chunks.len,
            spec.id,
            words_source,
            total_elapsed_s,
            args.diarize and align_res != null,
            if (align_res) |ar| ar.speakers else &.{},
            if (diar_raw) |dr| dr else &.{},
            if (align_res) |ar| ar.warnings else &.{},
        ) catch {
            self.jobs_store.failJob(args.job_id, "failed to serialize result.json", self.nowSec()) catch {};
            return;
        };
        defer self.allocator.free(resp);

        const result_path = std.fmt.allocPrint(self.allocator, "{s}/{s}/result.json", .{ self.config.jobs_dir, args.job_id }) catch return;
        defer self.allocator.free(result_path);
        const rf = std.Io.Dir.cwd().createFile(self.io, result_path, .{ .truncate = true }) catch {
            self.jobs_store.failJob(args.job_id, "failed to write result.json", self.nowSec()) catch {};
            return;
        };
        defer rf.close(self.io);
        var wbuf: [4096]u8 = undefined;
        var w = rf.writer(self.io, &wbuf);
        w.interface.writeAll(resp) catch {};
        w.interface.flush() catch {};

        self.jobs_store.completeJob(args.job_id, self.nowSec()) catch {};
        self.logInfo("[job {s}] stage=done total={d:.1}s", .{ args.job_id, total_elapsed_s });
    }

    fn splitChunksSmart(self: *HttpServer, pcm_16k: []const f32, max_chunk_sec: f64, prefer_vad: bool) ![]chunking.ChunkRange {
        if (prefer_vad and self.scheduler.vad_model_path != null) {
            if (self.scheduler.runVad(self.allocator, pcm_16k, 0.35)) |vad_segs| {
                defer self.allocator.free(vad_segs);
                if (vad_segs.len > 0) {
                    const vad_cap = @min(max_chunk_sec, 12.0);
                    const vad_chunks = try chunking.splitAudioByVadSegments(self.allocator, vad_segs, pcm_16k.len, 16000, vad_cap);
                    if (vad_chunks.len > 0) {
                        self.logInfo("chunking: Silero VAD active ({d} speech segments -> {d} chunks <= {d:.0}s)", .{ vad_segs.len, vad_chunks.len, vad_cap });
                        return vad_chunks;
                    }
                    self.allocator.free(vad_chunks);
                }
            } else |_| {}
        }
        return try chunking.splitAudioByEnergy(self.allocator, pcm_16k, 16000, max_chunk_sec, @min(12.0, max_chunk_sec * 0.4), 0.35);
    }

    fn decodeAudioTo16k(self: *HttpServer, src_path: []const u8) ![]f32 {
        if (audio.readWavFile(self.allocator, self.io, src_path)) |wav_val| {
            var wav = wav_val;
            if (wav.sample_rate == 16000) return wav.samples;
            defer wav.deinit(self.allocator);
            return try audio.resampleTo16k(self.allocator, wav.samples, wav.sample_rate);
        } else |_| {}

        const tmp_wav = try std.fmt.allocPrint(self.allocator, "{s}.16k.wav", .{src_path});
        defer self.allocator.free(tmp_wav);
        defer std.Io.Dir.cwd().deleteFile(self.io, tmp_wav) catch {};

        const run_res = try std.process.run(self.allocator, self.io, .{
            .argv = &.{
                "ffmpeg", "-y", "-v", "error", "-i", src_path,
                "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", tmp_wav,
            },
        });
        defer self.allocator.free(run_res.stdout);
        defer self.allocator.free(run_res.stderr);
        switch (run_res.term) {
            .exited => |code| if (code != 0) return error.FfmpegFailed,
            else => return error.FfmpegFailed,
        }

        const wav = try audio.readWavFile(self.allocator, self.io, tmp_wav);
        return wav.samples;
    }

    fn appendJsonEscaped(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) !void {
        try out.append(allocator, '"');
        for (s) |c| {
            switch (c) {
                '"' => try out.appendSlice(allocator, "\\\""),
                '\\' => try out.appendSlice(allocator, "\\\\"),
                '\n' => try out.appendSlice(allocator, "\\n"),
                '\r' => try out.appendSlice(allocator, "\\r"),
                '\t' => try out.appendSlice(allocator, "\\t"),
                else => {
                    if (c < 0x20) {
                        var buf: [6]u8 = undefined;
                        const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch unreachable;
                        try out.appendSlice(allocator, esc);
                    } else {
                        try out.append(allocator, c);
                    }
                },
            }
        }
        try out.append(allocator, '"');
    }

    fn formatTranscriptionJson(
        self: *HttpServer,
        text: []const u8,
        segments: []const chunking.Segment,
        skipped_silence: []const chunking.SilenceRange,
        chunks_total: usize,
        model_id: []const u8,
        words_source: registry.WordsSource,
        elapsed_s: f64,
        diarization_enabled: bool,
        speakers: []const diarize_align.SpeakerInfo,
        diar_segments: []const diarize_align.DiarSegment,
        diar_warnings: []const []u8,
    ) ![]u8 {
        var out = std.ArrayListUnmanaged(u8).empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "{\"text\":");
        try appendJsonEscaped(self.allocator, &out, text);
        try out.appendSlice(self.allocator, ",\"segments\":[");
        for (segments, 0..) |seg, i| {
            if (i > 0) try out.append(self.allocator, ',');
            const head = try std.fmt.allocPrint(self.allocator, "{{\"id\":{d},\"start\":{d:.3},\"end\":{d:.3},\"text\":", .{ seg.id, seg.start, seg.end });
            defer self.allocator.free(head);
            try out.appendSlice(self.allocator, head);
            try appendJsonEscaped(self.allocator, &out, seg.text);
            if (seg.speaker_id) |spk| {
                try out.appendSlice(self.allocator, ",\"speakerId\":");
                try appendJsonEscaped(self.allocator, &out, spk);
                try out.appendSlice(self.allocator, ",\"speaker\":");
                try appendJsonEscaped(self.allocator, &out, spk);
            }
            if (seg.ipa) |ipa_s| {
                try out.appendSlice(self.allocator, ",\"ipa\":");
                try appendJsonEscaped(self.allocator, &out, ipa_s);
            }
            if (seg.phoneme_avg_prob) |p| {
                try out.print(self.allocator, ",\"phoneme_avg_prob\":{d:.4}", .{p});
            }
            if (seg.phoneme_suspect) |sus| {
                try out.print(self.allocator, ",\"phoneme_suspect\":{s}", .{if (sus) "true" else "false"});
            }
            if (seg.words) |words| {
                try out.appendSlice(self.allocator, ",\"words\":[");
                for (words, 0..) |w, wi| {
                    if (wi > 0) try out.append(self.allocator, ',');
                    try out.appendSlice(self.allocator, "{\"word\":");
                    try appendJsonEscaped(self.allocator, &out, w.word);
                    const wtail = try std.fmt.allocPrint(self.allocator, ",\"start\":{d:.3},\"end\":{d:.3}", .{ w.start, w.end });
                    defer self.allocator.free(wtail);
                    try out.appendSlice(self.allocator, wtail);
                    if (w.ipa) |w_ipa| {
                        try out.appendSlice(self.allocator, ",\"ipa\":");
                        try appendJsonEscaped(self.allocator, &out, w_ipa);
                    }
                    if (w.phoneme_prob) |wp| {
                        try out.print(self.allocator, ",\"phoneme_prob\":{d:.4}", .{wp});
                    }
                    try out.append(self.allocator, '}');
                }
                try out.append(self.allocator, ']');
            }
            try out.append(self.allocator, '}');
        }
        try out.appendSlice(self.allocator, "],\"skipped_silence_chunks\":[");
        for (skipped_silence, 0..) |sk, i| {
            if (i > 0) try out.append(self.allocator, ',');
            const sk_str = try std.fmt.allocPrint(self.allocator, "{{\"start_s\":{d:.3},\"end_s\":{d:.3}}}", .{ sk.start_s, sk.end_s });
            defer self.allocator.free(sk_str);
            try out.appendSlice(self.allocator, sk_str);
        }
        try out.appendSlice(self.allocator, "],\"speakers\":[");
        for (speakers, 0..) |sp, i| {
            if (i > 0) try out.append(self.allocator, ',');
            try out.appendSlice(self.allocator, "{\"id\":");
            try appendJsonEscaped(self.allocator, &out, sp.id);
            try out.appendSlice(self.allocator, ",\"name\":");
            try appendJsonEscaped(self.allocator, &out, sp.name);
            try out.append(self.allocator, '}');
        }
        try out.appendSlice(self.allocator, "],\"diarization_segments\":[");
        for (diar_segments, 0..) |ds, i| {
            if (i > 0) try out.append(self.allocator, ',');
            const ds_str = try std.fmt.allocPrint(self.allocator, "{{\"start\":{d:.3},\"end\":{d:.3},\"speakerId\":\"{s}\"}}", .{ ds.start, ds.end, ds.speaker_id });
            defer self.allocator.free(ds_str);
            try out.appendSlice(self.allocator, ds_str);
        }
        try out.appendSlice(self.allocator, "],\"diarization_warnings\":[");
        for (diar_warnings, 0..) |dw, i| {
            if (i > 0) try out.append(self.allocator, ',');
            try appendJsonEscaped(self.allocator, &out, dw);
        }
        const tail = try std.fmt.allocPrint(
            self.allocator,
            "],\"elapsed_s\":{d:.3},\"diarization_enabled\":{},\"diarize_backend\":\"z-infer\",\"backend\":\"z-infer\",\"model\":\"{s}\",\"words_source\":\"{s}\",\"chunks_total\":{d},\"task\":\"transcribe\"}}",
            .{ elapsed_s, diarization_enabled, model_id, words_source.toString(), chunks_total },
        );
        defer self.allocator.free(tail);
        try out.appendSlice(self.allocator, tail);
        return try out.toOwnedSlice(self.allocator);
    }

    fn handleTranscribeBatch(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        self.sendJson(req, .ok, "{\"count\":0,\"results\":[]}", false, origin_hdr, null, null);
    }

    fn handleDiarization(self: *HttpServer, req: *std.http.Server.Request, content_type: ?[]const u8, origin_hdr: ?[]const u8) void {
        if (self.scheduler.diarize_model_path == null) {
            self.sendJsonError(req, .service_unavailable, "DIARIZATION_UNAVAILABLE", "diarization model is not configured", false, origin_hdr);
            return;
        }
        const ctype = content_type orelse "";
        const boundary = multipart.extractBoundary(ctype) catch {
            self.sendJsonError(req, .bad_request, "INVALID_CONTENT_TYPE", "multipart/form-data required", false, origin_hdr);
            return;
        };
        var rbuf: [16384]u8 = undefined;
        const reader = req.readerExpectContinue(&rbuf) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read body", false, origin_hdr);
            return;
        };
        var parsed = multipart.parseMultipart(self.allocator, self.io, reader, boundary, .{
            .temp_dir = self.config.jobs_dir,
            .max_upload_bytes = self.config.max_upload_bytes,
        }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_MULTIPART", "failed to parse multipart", false, origin_hdr);
            return;
        };
        defer parsed.deinit(self.allocator);

        const file = parsed.file orelse {
            self.sendJsonError(req, .bad_request, "MISSING_FILE", "file field is required", false, origin_hdr);
            return;
        };
        defer std.Io.Dir.cwd().deleteFile(self.io, file.temp_path) catch {};

        const t0_ms = self.nowMs();
        const pcm_16k = self.decodeAudioTo16k(file.temp_path) catch {
            self.sendJsonError(req, .bad_request, "INVALID_AUDIO", "failed to decode audio (WAV/ffmpeg)", false, origin_hdr);
            return;
        };
        defer self.allocator.free(pcm_16k);

        const min_spk = parseOptionalUsize(parsed.getField("min_speakers"));
        const max_spk = parseOptionalUsize(parsed.getField("max_speakers"));
        const dr = self.scheduler.runDiarization(self.allocator, pcm_16k) catch {
            self.sendJsonError(req, .internal_server_error, "DIARIZATION_FAILED", "diarization failed", false, origin_hdr);
            return;
        };
        defer {
            for (dr) |s| self.allocator.free(s.speaker_id);
            self.allocator.free(dr);
        }
        var ar = diarize_align.alignAndAnnotateSegments(self.allocator, &.{}, dr, true, min_spk, max_spk) catch {
            self.sendJsonError(req, .internal_server_error, "ALIGN_FAILED", "diarization align failed", false, origin_hdr);
            return;
        };
        defer ar.deinit(self.allocator);

        const elapsed_s = @as(f64, @floatFromInt(@max(0, self.nowMs() - t0_ms))) / 1000.0;
        const resp = self.formatTranscriptionJson("", ar.segments, &.{}, 0, "nemotron-3-diarization", .none, elapsed_s, true, ar.speakers, dr, ar.warnings) catch return;
        defer self.allocator.free(resp);
        self.sendJson(req, .ok, resp, false, origin_hdr, null, null);
    }

    fn handlePhonemes(self: *HttpServer, req: *std.http.Server.Request, content_type: ?[]const u8, origin_hdr: ?[]const u8) void {
        if (self.scheduler.phoneme_head_06b_path == null and self.scheduler.phoneme_head_17b_path == null) {
            self.sendJsonError(req, .service_unavailable, "PHONEME_HEAD_UNAVAILABLE", "phoneme_ctc_head*.safetensors not found in models-dir", false, origin_hdr);
            return;
        }
        const ctype = content_type orelse "";
        const boundary = multipart.extractBoundary(ctype) catch {
            self.sendJsonError(req, .bad_request, "INVALID_CONTENT_TYPE", "multipart/form-data required", false, origin_hdr);
            return;
        };
        var rbuf: [16384]u8 = undefined;
        const reader = req.readerExpectContinue(&rbuf) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read body", false, origin_hdr);
            return;
        };
        var parsed = multipart.parseMultipart(self.allocator, self.io, reader, boundary, .{
            .temp_dir = self.config.jobs_dir,
            .max_upload_bytes = self.config.max_upload_bytes,
        }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_MULTIPART", "failed to parse multipart", false, origin_hdr);
            return;
        };
        defer parsed.deinit(self.allocator);

        const file = parsed.file orelse {
            self.sendJsonError(req, .bad_request, "MISSING_FILE", "file field is required", false, origin_hdr);
            return;
        };
        defer std.Io.Dir.cwd().deleteFile(self.io, file.temp_path) catch {};

        const t0_ms = self.nowMs();
        const pcm_16k = self.decodeAudioTo16k(file.temp_path) catch {
            self.sendJsonError(req, .bad_request, "INVALID_AUDIO", "failed to decode audio (WAV/ffmpeg)", false, origin_hdr);
            return;
        };
        defer self.allocator.free(pcm_16k);

        const model_override = parsed.getField("model");
        var res = self.scheduler.runPhonemes(self.allocator, pcm_16k, model_override) catch |err| {
            const msg = switch (err) {
                error.Qwen3AsrUnavailable => "No Qwen3-ASR GGUF model registered in models-dir",
                error.PhonemeHeadUnavailable => "Matching phoneme_ctc_head*.safetensors not found",
                else => "phoneme CTC inference failed",
            };
            self.sendJsonError(req, .internal_server_error, "PHONEME_FAILED", msg, false, origin_hdr);
            return;
        };
        defer res.deinit(self.allocator);

        var prob_sum: f32 = 0.0;
        for (res.spans) |sp| prob_sum += sp.avg_prob;
        const avg_prob: f32 = if (res.spans.len > 0) prob_sum / @as(f32, @floatFromInt(res.spans.len)) else 0.0;
        const suspect_threshold: f32 = 0.68;
        const phoneme_suspect = (res.spans.len == 0) or (avg_prob < suspect_threshold);
        const elapsed_s = @as(f64, @floatFromInt(@max(0, self.nowMs() - t0_ms))) / 1000.0;

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);
        out.print(
            self.allocator,
            "{{\"ipa\":\"{s}\",\"frame_ms\":{d:.1},\"n_frames\":{d},\"avg_prob\":{d:.4},\"phoneme_suspect\":{s},\"suspect_threshold\":{d:.2},\"elapsed_s\":{d:.3},\"spans\":[",
            .{
                res.ipa_text,
                res.frame_ms,
                res.n_frames,
                avg_prob,
                if (phoneme_suspect) "true" else "false",
                suspect_threshold,
                elapsed_s,
            },
        ) catch return;
        for (res.spans, 0..) |sp, si| {
            if (si > 0) out.append(self.allocator, ',') catch return;
            out.print(
                self.allocator,
                "{{\"sym\":\"{s}\",\"start_ms\":{d:.1},\"end_ms\":{d:.1},\"prob\":{d:.3}}}",
                .{ sp.symbol, sp.start_ms, sp.end_ms, sp.avg_prob },
            ) catch return;
        }
        out.appendSlice(self.allocator, "]}") catch return;
        self.sendJson(req, .ok, out.items, false, origin_hdr, null, null);
    }

    fn handleSpeech(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        const model = if (self.tts_model) |*m| m else {
            self.sendJson(
                req,
                .service_unavailable,
                "{\"error\":\"TTS model not configured (pass --tts-model <dir>)\"}",
                false,
                origin_hdr,
                null,
                "5",
            );
            return;
        };

        const body = self.readSmallBody(req, 1024 * 1024) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read request body", false, origin_hdr);
            return;
        };
        defer self.allocator.free(body);

        const SpeechRequest = struct {
            input: []const u8,
            temperature: f32 = 0.8,
            max_new_tokens: usize = 500,
            top_k: usize = 50,
            seed: u64 = 42,
        };
        const parsed = std.json.parseFromSlice(SpeechRequest, self.allocator, body, .{ .ignore_unknown_fields = true }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_JSON", "expected JSON with input field", false, origin_hdr);
            return;
        };
        defer parsed.deinit();

        var audit = audio.sanitizeTtsText(self.allocator, parsed.value.input) catch {
            self.sendJsonError(req, .internal_server_error, "SANITIZE_FAILED", "failed to sanitize TTS input", false, origin_hdr);
            return;
        };
        defer audit.deinit(self.allocator);

        var res = model.synthesize(self.allocator, audit.clean_text, .{
            .max_frames = parsed.value.max_new_tokens,
            .temperature = parsed.value.temperature,
            .top_k = parsed.value.top_k,
            .seed = parsed.value.seed,
            .voice_cache_path = self.config.tts_voice_cache,
            .use_gpu = self.config.tts_use_gpu,
        }) catch {
            self.sendJsonError(req, .internal_server_error, "TTS_FAILED", "TTS synthesis failed", false, origin_hdr);
            return;
        };
        defer res.deinit(self.allocator);

        const wav = audio.encodeWavPcm16(self.allocator, res.pcm, res.sample_rate) catch {
            self.sendJsonError(req, .internal_server_error, "WAV_ENCODE_FAILED", "failed to encode WAV", false, origin_hdr);
            return;
        };
        defer self.allocator.free(wav);

        var hdrs_buf: [2]std.http.Header = undefined;
        var count: usize = 0;
        hdrs_buf[count] = .{ .name = "Content-Type", .value = "audio/wav" };
        count += 1;
        if (self.corsOriginFor(false, origin_hdr)) |orig| {
            hdrs_buf[count] = .{ .name = "Access-Control-Allow-Origin", .value = orig };
            count += 1;
        }
        req.respond(wav, .{
            .status = .ok,
            .extra_headers = hdrs_buf[0..count],
        }) catch {};
    }

    fn handleSpeechBatch(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        const model = if (self.tts_model) |*m| m else {
            self.sendJson(
                req,
                .service_unavailable,
                "{\"error\":\"TTS model not configured (pass --tts-model <dir>)\"}",
                false,
                origin_hdr,
                null,
                "5",
            );
            return;
        };

        const body = self.readSmallBody(req, 4 * 1024 * 1024) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read request body", false, origin_hdr);
            return;
        };
        defer self.allocator.free(body);

        const SpeechBatchRequest = struct {
            inputs: []const []const u8,
            temperature: f32 = 0.8,
            max_new_tokens: usize = 500,
            top_k: usize = 50,
            seed: u64 = 42,
        };
        const parsed = std.json.parseFromSlice(SpeechBatchRequest, self.allocator, body, .{ .ignore_unknown_fields = true }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_JSON", "expected JSON with inputs array", false, origin_hdr);
            return;
        };
        defer parsed.deinit();

        const n = parsed.value.inputs.len;
        const audits = self.allocator.alloc(audio.TtsTextAudit, n) catch {
            self.sendJsonError(req, .internal_server_error, "OOM", "allocation failed", false, origin_hdr);
            return;
        };
        var audits_init: usize = 0;
        defer {
            for (0..audits_init) |i| audits[i].deinit(self.allocator);
            self.allocator.free(audits);
        }

        const clean_texts = self.allocator.alloc([]const u8, n) catch {
            self.sendJsonError(req, .internal_server_error, "OOM", "allocation failed", false, origin_hdr);
            return;
        };
        defer self.allocator.free(clean_texts);

        for (parsed.value.inputs, 0..) |inp, i| {
            audits[i] = audio.sanitizeTtsText(self.allocator, inp) catch {
                self.sendJsonError(req, .internal_server_error, "SANITIZE_FAILED", "failed to sanitize TTS input", false, origin_hdr);
                return;
            };
            audits_init += 1;
            clean_texts[i] = audits[i].clean_text;
        }

        const t0 = std.Io.Clock.awake.now(self.io);
        const results = model.synthesizeBatch(self.allocator, clean_texts, .{
            .max_frames = parsed.value.max_new_tokens,
            .temperature = parsed.value.temperature,
            .top_k = parsed.value.top_k,
            .seed = parsed.value.seed,
            .voice_cache_path = self.config.tts_voice_cache,
            .use_gpu = self.config.tts_use_gpu,
        }) catch {
            self.sendJsonError(req, .internal_server_error, "TTS_BATCH_FAILED", "TTS batch synthesis failed", false, origin_hdr);
            return;
        };
        defer {
            for (results) |*r| r.deinit(self.allocator);
            self.allocator.free(results);
        }
        const t1 = std.Io.Clock.awake.now(self.io);
        const elapsed_s: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).toNanoseconds())) / 1_000_000_000.0;

        var out = std.ArrayListUnmanaged(u8).empty;
        defer out.deinit(self.allocator);

        const head = std.fmt.allocPrint(self.allocator, "{{\"count\":{d},\"elapsed_s\":{d:.3},\"wavs_base64\":[", .{ results.len, elapsed_s }) catch {
            self.sendJsonError(req, .internal_server_error, "SERIALIZE_FAILED", "failed to format JSON response", false, origin_hdr);
            return;
        };
        defer self.allocator.free(head);
        out.appendSlice(self.allocator, head) catch return;

        for (results, 0..) |res, i| {
            if (i > 0) out.append(self.allocator, ',') catch return;
            const wav = audio.encodeWavPcm16(self.allocator, res.pcm, res.sample_rate) catch {
                self.sendJsonError(req, .internal_server_error, "WAV_ENCODE_FAILED", "failed to encode WAV", false, origin_hdr);
                return;
            };
            defer self.allocator.free(wav);

            const b64_len = std.base64.standard.Encoder.calcSize(wav.len);
            const b64_buf = self.allocator.alloc(u8, b64_len) catch {
                self.sendJsonError(req, .internal_server_error, "OOM", "allocation failed", false, origin_hdr);
                return;
            };
            defer self.allocator.free(b64_buf);
            const b64 = std.base64.standard.Encoder.encode(b64_buf, wav);

            out.append(self.allocator, '"') catch return;
            out.appendSlice(self.allocator, b64) catch return;
            out.append(self.allocator, '"') catch return;
        }
        out.appendSlice(self.allocator, "]}") catch return;
        self.sendJson(req, .ok, out.items, false, origin_hdr, null, null);
    }

    fn resolveModelPath(self: *HttpServer, name: []const u8) ![]u8 {
        if (std.mem.indexOfScalar(u8, name, '/') != null) {
            return self.allocator.dupe(u8, name);
        }
        const dir = self.config.models_dir orelse "models";
        if (std.mem.endsWith(u8, name, ".gguf")) {
            return std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ dir, name });
        }
        return std.fmt.allocPrint(self.allocator, "{s}/{s}.gguf", .{ dir, name });
    }

    fn handleChatCompletions(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        const body = self.readSmallBody(req, 1024 * 1024) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read request body", false, origin_hdr);
            return;
        };
        defer self.allocator.free(body);

        const MsgReq = struct { role: []const u8 = "user", content: []const u8 = "" };
        const ChatReq = struct {
            model: []const u8 = "gemma4_e2b_it_q5mix.gguf",
            messages: []const MsgReq = &.{},
            max_tokens: usize = 256,
            temperature: f32 = 0.7,
            thinking: bool = false,
        };
        var parsed = std.json.parseFromSlice(ChatReq, self.allocator, body, .{ .ignore_unknown_fields = true }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_JSON", "invalid chat/completions JSON", false, origin_hdr);
            return;
        };
        defer parsed.deinit();
        const r = parsed.value;

        const mpath = self.resolveModelPath(r.model) catch {
            self.sendJsonError(req, .internal_server_error, "OOM", "out of memory", false, origin_hdr);
            return;
        };
        defer self.allocator.free(mpath);

        var model = gemma4.Gemma4Model.load(self.allocator, self.io, mpath, 4096, true) catch |err| {
            var eb: [128]u8 = undefined;
            const em = std.fmt.bufPrint(&eb, "failed to load model: {s}", .{@errorName(err)}) catch "model load failed";
            self.sendJsonError(req, .bad_request, "MODEL_LOAD_FAILED", em, false, origin_hdr);
            return;
        };
        defer model.deinit();

        var msgs: std.ArrayListUnmanaged(gemma_tok.ChatMessage) = .empty;
        defer msgs.deinit(self.allocator);
        var sys_prompt: ?[]const u8 = null;
        for (r.messages) |m| {
            if (std.mem.eql(u8, m.role, "system")) {
                sys_prompt = m.content;
            } else if (std.mem.eql(u8, m.role, "assistant") or std.mem.eql(u8, m.role, "model")) {
                msgs.append(self.allocator, .{ .role = .model, .content = m.content }) catch return;
            } else if (std.mem.eql(u8, m.role, "tool")) {
                msgs.append(self.allocator, .{ .role = .tool, .content = m.content }) catch return;
            } else {
                msgs.append(self.allocator, .{ .role = .user, .content = m.content }) catch return;
            }
        }

        const formatted = gemma_tok.GemmaTokenizer.formatChatPrompt(self.allocator, msgs.items, sys_prompt, r.thinking) catch return;
        defer self.allocator.free(formatted);
        const prompt_ids = model.tokenizer.encode(self.allocator, formatted, true) catch return;
        defer self.allocator.free(prompt_ids);

        var logits: []const f32 = &.{};
        for (prompt_ids, 0..) |tid, pos| {
            logits = model.forwardToken(tid, pos) catch break;
        }

        var rng = std.Random.DefaultPrng.init(42);
        var gen_ids: std.ArrayListUnmanaged(u32) = .empty;
        defer gen_ids.deinit(self.allocator);
        var text_out: std.ArrayListUnmanaged(u8) = .empty;
        defer text_out.deinit(self.allocator);

        const sp = gemma4.SampleParams{ .temperature = r.temperature };
        for (0..@min(r.max_tokens, 2048)) |_| {
            const rs = if (gen_ids.items.len > 64) gen_ids.items.len - 64 else 0;
            const nid = gemma4.Gemma4Model.sampleToken(logits, gen_ids.items[rs..], sp, &rng);
            if (model.tokenizer.isStopToken(nid)) break;
            gen_ids.append(self.allocator, nid) catch break;
            model.tokenizer.decodeToken(self.allocator, nid, true, &text_out) catch break;
            if (model.cur_pos >= model.cfg.max_seq_len) break;
            logits = model.forwardToken(nid, model.cur_pos) catch break;
        }

        const RespChoiceMsg = struct { role: []const u8, content: []const u8 };
        const RespChoice = struct { index: usize, message: RespChoiceMsg, finish_reason: []const u8 };
        const Resp = struct {
            object: []const u8,
            model: []const u8,
            choices: []const RespChoice,
        };
        const choices = [_]RespChoice{.{
            .index = 0,
            .message = .{ .role = "assistant", .content = text_out.items },
            .finish_reason = "stop",
        }};
        const payload = std.json.Stringify.valueAlloc(self.allocator, Resp{
            .object = "chat.completion",
            .model = r.model,
            .choices = &choices,
        }, .{}) catch return;
        defer self.allocator.free(payload);
        self.sendJson(req, .ok, payload, false, origin_hdr, null, null);
    }

    fn handleCompletions(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        const body = self.readSmallBody(req, 1024 * 1024) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read request body", false, origin_hdr);
            return;
        };
        defer self.allocator.free(body);

        const CompReq = struct {
            model: []const u8 = "gemma4_e2b_it_q5mix.gguf",
            prompt: []const u8 = "",
            max_tokens: usize = 256,
            temperature: f32 = 0.7,
        };
        var parsed = std.json.parseFromSlice(CompReq, self.allocator, body, .{ .ignore_unknown_fields = true }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_JSON", "invalid completions JSON", false, origin_hdr);
            return;
        };
        defer parsed.deinit();
        const r = parsed.value;

        const mpath = self.resolveModelPath(r.model) catch return;
        defer self.allocator.free(mpath);
        var model = gemma4.Gemma4Model.load(self.allocator, self.io, mpath, 4096, true) catch {
            self.sendJsonError(req, .bad_request, "MODEL_LOAD_FAILED", "failed to load model", false, origin_hdr);
            return;
        };
        defer model.deinit();

        const prompt_ids = model.tokenizer.encode(self.allocator, r.prompt, true) catch return;
        defer self.allocator.free(prompt_ids);
        var logits: []const f32 = &.{};
        for (prompt_ids, 0..) |tid, pos| {
            logits = model.forwardToken(tid, pos) catch break;
        }
        var rng = std.Random.DefaultPrng.init(42);
        var gen_ids: std.ArrayListUnmanaged(u32) = .empty;
        defer gen_ids.deinit(self.allocator);
        var text_out: std.ArrayListUnmanaged(u8) = .empty;
        defer text_out.deinit(self.allocator);
        const sp = gemma4.SampleParams{ .temperature = r.temperature };
        for (0..@min(r.max_tokens, 2048)) |_| {
            const rs = if (gen_ids.items.len > 64) gen_ids.items.len - 64 else 0;
            const nid = gemma4.Gemma4Model.sampleToken(logits, gen_ids.items[rs..], sp, &rng);
            if (model.tokenizer.isStopToken(nid)) break;
            gen_ids.append(self.allocator, nid) catch break;
            model.tokenizer.decodeToken(self.allocator, nid, true, &text_out) catch break;
            if (model.cur_pos >= model.cfg.max_seq_len) break;
            logits = model.forwardToken(nid, model.cur_pos) catch break;
        }
        const CompChoice = struct { index: usize, text: []const u8, finish_reason: []const u8 };
        const CompResp = struct { object: []const u8, model: []const u8, choices: []const CompChoice };
        const choices = [_]CompChoice{.{ .index = 0, .text = text_out.items, .finish_reason = "stop" }};
        const payload = std.json.Stringify.valueAlloc(self.allocator, CompResp{
            .object = "text_completion",
            .model = r.model,
            .choices = &choices,
        }, .{}) catch return;
        defer self.allocator.free(payload);
        self.sendJson(req, .ok, payload, false, origin_hdr, null, null);
    }

    fn handleEmbeddings(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        const body = self.readSmallBody(req, 1024 * 1024) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read request body", false, origin_hdr);
            return;
        };
        defer self.allocator.free(body);

        const EmbReq = struct {
            model: []const u8 = "embeddinggemma2_q5mix.gguf",
            input: []const u8 = "",
            dimensions: usize = 768,
        };
        var parsed = std.json.parseFromSlice(EmbReq, self.allocator, body, .{ .ignore_unknown_fields = true }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_JSON", "invalid embeddings JSON", false, origin_hdr);
            return;
        };
        defer parsed.deinit();
        const r = parsed.value;

        const mpath = self.resolveModelPath(r.model) catch return;
        defer self.allocator.free(mpath);

        const emb: []f32 = blk: {
            if (embeddinggemma2.EmbeddingGemma2Model.load(self.allocator, self.io, mpath)) |m2_val| {
                var m2 = m2_val;
                defer m2.deinit();
                break :blk m2.embedText(self.allocator, r.input, r.dimensions) catch {
                    self.sendJsonError(req, .internal_server_error, "EMBED_FAILED", "embedding v2 failed", false, origin_hdr);
                    return;
                };
            } else |_| {
                const m1 = embeddinggemma.GemmaEngine.init(self.allocator, self.io, mpath, 0) catch {
                    self.sendJsonError(req, .bad_request, "MODEL_LOAD_FAILED", "failed to load embedding model (v1/v2)", false, origin_hdr);
                    return;
                };
                defer m1.deinit();
                const res = m1.embedText(r.input, null) catch {
                    self.sendJsonError(req, .internal_server_error, "EMBED_FAILED", "embedding v1 failed", false, origin_hdr);
                    return;
                };
                const dims = @min(@max(r.dimensions, 1), 768);
                const out = self.allocator.alloc(f32, dims) catch return;
                if (dims == 256) {
                    @memcpy(out, &res.vec256);
                } else {
                    @memcpy(out, res.vec768[0..dims]);
                }
                break :blk out;
            }
        };
        defer self.allocator.free(emb);

        const EmbItem = struct { object: []const u8, index: usize, embedding: []const f32 };
        const EmbResp = struct { object: []const u8, model: []const u8, data: []const EmbItem };
        const data = [_]EmbItem{.{ .object = "embedding", .index = 0, .embedding = emb }};
        const payload = std.json.Stringify.valueAlloc(self.allocator, EmbResp{
            .object = "list",
            .model = r.model,
            .data = &data,
        }, .{}) catch return;
        defer self.allocator.free(payload);
        self.sendJson(req, .ok, payload, false, origin_hdr, null, null);
    }

    fn handleDecide(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        const body = self.readSmallBody(req, 1024 * 1024) catch {
            self.sendJsonError(req, .bad_request, "INVALID_BODY", "failed to read request body", false, origin_hdr);
            return;
        };
        defer self.allocator.free(body);

        const DecReq = struct {
            model: []const u8 = "embeddinggemma2_typed_decision_q5mix.gguf",
            state: []const u8 = "",
            question: []const u8 = "",
            type: []const u8 = "choice",
            options: []const []const u8 = &.{},
        };
        var parsed = std.json.parseFromSlice(DecReq, self.allocator, body, .{ .ignore_unknown_fields = true }) catch {
            self.sendJsonError(req, .bad_request, "INVALID_JSON", "invalid decide JSON", false, origin_hdr);
            return;
        };
        defer parsed.deinit();
        const r = parsed.value;

        const qtype: embeddinggemma2.DecisionType = if (std.mem.eql(u8, r.type, "bool") or std.mem.eql(u8, r.type, "noul"))
            .bool_q
        else if (std.mem.eql(u8, r.type, "score"))
            .score
        else
            .choice;

        const default_bool = [_][]const u8{ "no", "yes" };
        const opts = if (r.options.len > 0) r.options else if (qtype == .bool_q) &default_bool else {
            self.sendJsonError(req, .bad_request, "MISSING_OPTIONS", "options required", false, origin_hdr);
            return;
        };

        const mpath = self.resolveModelPath(r.model) catch return;
        defer self.allocator.free(mpath);
        var model = embeddinggemma2.TypedDecisionModel.load(self.allocator, self.io, mpath) catch {
            self.sendJsonError(req, .bad_request, "MODEL_LOAD_FAILED", "failed to load typed decision model", false, origin_hdr);
            return;
        };
        defer model.deinit();

        const probs = model.decide(self.allocator, r.state, r.question, qtype, opts) catch {
            self.sendJsonError(req, .internal_server_error, "DECIDE_FAILED", "decide failed", false, origin_hdr);
            return;
        };
        defer self.allocator.free(probs);

        var best_idx: usize = 0;
        for (probs, 0..) |p, idx| if (p > probs[best_idx]) {
            best_idx = idx;
        };

        const OptScore = struct { label: []const u8, prob: f32 };
        const scored = self.allocator.alloc(OptScore, opts.len) catch return;
        defer self.allocator.free(scored);
        for (opts, 0..) |o, idx| scored[idx] = .{ .label = o, .prob = probs[idx] };

        const DecResp = struct { best: []const u8, confidence: f32, options: []const OptScore };
        const payload = std.json.Stringify.valueAlloc(self.allocator, DecResp{
            .best = opts[best_idx],
            .confidence = probs[best_idx],
            .options = scored,
        }, .{}) catch return;
        defer self.allocator.free(payload);
        self.sendJson(req, .ok, payload, false, origin_hdr, null, null);
    }
};

test "HttpServer auth and CORS allowlist checks" {
    const alloc = std.testing.allocator;
    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();

    var srv = try HttpServer.init(alloc, threaded.io(), .{
        .jobs_dir = "/tmp/z_infer_http_unit_test",
        .api_key = "secret-token-123",
        .cors_origins = "https://studio.example.com",
    });
    defer srv.deinit();

    try std.testing.expect(!srv.checkAuth(null));
    try std.testing.expect(!srv.checkAuth("Bearer wrong"));
    try std.testing.expect(srv.checkAuth("Bearer secret-token-123"));

    try std.testing.expectEqualStrings("*", srv.corsOriginFor(false, "https://any.example").?);
    try std.testing.expectEqualStrings("http://localhost:5173", srv.corsOriginFor(true, "http://localhost:5173").?);
    try std.testing.expectEqualStrings("https://studio.example.com", srv.corsOriginFor(true, "https://studio.example.com").?);
    try std.testing.expect(srv.corsOriginFor(true, "https://evil.example") == null);
}
