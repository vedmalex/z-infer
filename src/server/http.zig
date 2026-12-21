//! Pure-Zig OpenAI-compatible STT/VAD/Diarization HTTP server (`z-infer serve`).
//! Compatible with `audiobook-studio` (`make stt-server`) and `audio_transcript_check`
//! on `http://127.0.0.1:8093/v1`.

const std = @import("std");
const builtin = @import("builtin");
const audio = @import("../core/audio.zig");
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
            self.handleStream(stream);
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
                self.handleGetJob(req, rel, if_none_match, origin_hdr);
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
            if (std.mem.eql(u8, route_path, "/v1/audio/speech")) {
                self.handleSpeech(req, origin_hdr);
                return;
            }
            if (std.mem.eql(u8, route_path, "/v1/audio/speech/batch")) {
                self.handleSpeechBatch(req, origin_hdr);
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
            "],\"diarization\":{{\"available\":{}}},\"capabilities\":{{\"jobs\":true,\"vad\":{},\"diarization\":{}}}}}",
            .{ has_diar, self.scheduler.vad_model_path != null, has_diar },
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

    fn handleListJobs(self: *HttpServer, req: *std.http.Server.Request, query_str: []const u8, origin_hdr: ?[]const u8) void {
        _ = query_str;
        const inv = self.jobs_store.debugCheckInvariants();
        const resp = std.fmt.allocPrint(
            self.allocator,
            "{{\"protocol\":\"{s}\",\"jobs\":[],\"active_count\":{d}}}",
            .{ jobs.PROTOCOL_VERSION, inv.non_terminal_jobs },
        ) catch return;
        defer self.allocator.free(resp);
        self.sendJson(req, .ok, resp, true, origin_hdr, null, null);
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
        const params_hash = std.fmt.allocPrint(self.allocator, "{s}:{s}", .{ model_field, lang_field }) catch return;
        defer self.allocator.free(params_hash);

        const res = self.jobs_store.createOrReuseJob(.{
            .client_job_id = client_job_id,
            .file_sha256 = &file.sha256_hex,
            .params_hash = params_hash,
            .now_sec = 0,
        }) catch |err| {
            switch (err) {
                error.JobParamsMismatch => self.sendJsonError(req, .conflict, "JOB_PARAMS_MISMATCH", "client_job_id already exists with different file or params", true, origin_hdr),
                error.TooManyQueuedJobs => self.sendJsonError(req, .too_many_requests, "TOO_MANY_QUEUED_JOBS", "too many active jobs", true, origin_hdr),
                else => self.sendJsonError(req, .internal_server_error, "INTERNAL_ERROR", "failed to create job", true, origin_hdr),
            }
            return;
        };
        defer self.allocator.free(res.job_id);

        const etag = jobs.formatEtag(self.allocator, res.job_id, res.revision) catch return;
        defer self.allocator.free(etag);
        const body = std.fmt.allocPrint(
            self.allocator,
            "{{\"protocol\":\"{s}\",\"job_id\":\"{s}\",\"client_job_id\":\"{s}\",\"status\":\"{s}\",\"revision\":{d},\"file_sha256\":\"{s}\",\"reused\":{}}}",
            .{
                jobs.PROTOCOL_VERSION,
                res.job_id,
                client_job_id,
                res.status.toString(),
                res.revision,
                &file.sha256_hex,
                res.reused,
            },
        ) catch return;
        defer self.allocator.free(body);

        self.sendJson(req, if (res.reused) .ok else .accepted, body, true, origin_hdr, etag, null);
    }

    fn handleGetJob(self: *HttpServer, req: *std.http.Server.Request, job_id: []const u8, if_none_match: ?[]const u8, origin_hdr: ?[]const u8) void {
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

        const body = std.fmt.allocPrint(
            self.allocator,
            "{{\"protocol\":\"{s}\",\"job_id\":\"{s}\",\"client_job_id\":\"{s}\",\"status\":\"{s}\",\"stage\":\"{s}\",\"progress\":{d:.2},\"revision\":{d},\"file_sha256\":\"{s}\",\"chunks_done\":{d},\"chunks_total\":{d}}}",
            .{
                jobs.PROTOCOL_VERSION,
                meta.job_id,
                meta.client_job_id orelse "",
                meta.status.toString(),
                meta.stage.toString(),
                meta.progress,
                meta.revision,
                meta.file_sha256,
                meta.chunks_done,
                meta.chunks_total,
            },
        ) catch return;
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
        self.sendJson(req, .ok, "{\"text\":\"\",\"segments\":[],\"words_source\":\"none\"}", true, origin_hdr, null, null);
    }

    fn handleJobAction(self: *HttpServer, req: *std.http.Server.Request, rel: []const u8, origin_hdr: ?[]const u8) void {
        const slash = std.mem.lastIndexOfScalar(u8, rel, '/') orelse {
            self.sendJsonError(req, .not_found, "NOT_FOUND", "invalid job action path", true, origin_hdr);
            return;
        };
        const job_id = rel[0..slash];
        const action = rel[slash + 1 ..];

        if (std.mem.eql(u8, action, "pause")) {
            _ = self.jobs_store.pause(job_id, 0) catch {
                self.sendJsonError(req, .not_found, "JOB_NOT_FOUND", "job not found", true, origin_hdr);
                return;
            };
        } else if (std.mem.eql(u8, action, "resume")) {
            _ = self.jobs_store.@"resume"(job_id, 0) catch {
                self.sendJsonError(req, .conflict, "JOB_NOT_RETRYABLE", "job cannot be resumed", true, origin_hdr);
                return;
            };
        } else if (std.mem.eql(u8, action, "cancel")) {
            _ = self.jobs_store.cancel(job_id, 0) catch {
                self.sendJsonError(req, .not_found, "JOB_NOT_FOUND", "job not found", true, origin_hdr);
                return;
            };
        } else if (std.mem.eql(u8, action, "ack")) {
            _ = self.jobs_store.ack(job_id, 0) catch {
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
        self.handleGetJob(req, job_id, null, origin_hdr);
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

        const chunks = chunking.splitAudioByEnergy(self.allocator, pcm_16k, 16000, chunk_sec, @min(12.0, chunk_sec * 0.4), 0.35) catch {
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

        for (chunks) |ch| {
            const slice = pcm_16k[ch.start_sample..ch.end_sample];
            if (chunking.isDeadSilence(slice)) {
                skipped_silence.append(self.allocator, .{ .start_s = ch.start_s, .end_s = ch.end_s }) catch {};
                continue;
            }
            var res = self.scheduler.transcribeChunk(self.allocator, spec, slice, lang, ch.start_s, ch.end_s) catch |err| {
                if (err == error.ModelBusy) {
                    self.sendJsonError(req, .service_unavailable, "MODEL_BUSY", "model engine is busy", false, origin_hdr);
                    return;
                }
                self.sendJsonError(req, .internal_server_error, "TRANSCRIBE_FAILED", "transcription failed", false, origin_hdr);
                return;
            };
            if (res.words_source != .none) words_source = res.words_source;
            for (res.segments) |seg| {
                var cloned = seg.clone(self.allocator, all_segments.items.len) catch continue;
                if (cloned.text.len > 0) {
                    if (full_text.items.len > 0) full_text.append(self.allocator, ' ') catch {};
                    full_text.appendSlice(self.allocator, cloned.text) catch {};
                }
                all_segments.append(self.allocator, cloned) catch cloned.deinit(self.allocator);
            }
            res.deinit(self.allocator);
        }

        const resp = self.formatTranscriptionJson(
            full_text.items,
            all_segments.items,
            skipped_silence.items,
            chunks.len,
            spec.id,
            words_source,
        ) catch {
            self.sendJsonError(req, .internal_server_error, "SERIALIZE_FAILED", "failed to format JSON response", false, origin_hdr);
            return;
        };
        defer self.allocator.free(resp);
        self.sendJson(req, .ok, resp, false, origin_hdr, null, null);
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
            if (seg.words) |words| {
                try out.appendSlice(self.allocator, ",\"words\":[");
                for (words, 0..) |w, wi| {
                    if (wi > 0) try out.append(self.allocator, ',');
                    try out.appendSlice(self.allocator, "{\"word\":");
                    try appendJsonEscaped(self.allocator, &out, w.word);
                    const wtail = try std.fmt.allocPrint(self.allocator, ",\"start\":{d:.3},\"end\":{d:.3}}}", .{ w.start, w.end });
                    defer self.allocator.free(wtail);
                    try out.appendSlice(self.allocator, wtail);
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
        const tail = try std.fmt.allocPrint(
            self.allocator,
            "],\"backend\":\"z-infer\",\"model\":\"{s}\",\"words_source\":\"{s}\",\"chunks_total\":{d},\"task\":\"transcribe\"}}",
            .{ model_id, words_source.toString(), chunks_total },
        );
        defer self.allocator.free(tail);
        try out.appendSlice(self.allocator, tail);
        return try out.toOwnedSlice(self.allocator);
    }

    fn handleTranscribeBatch(self: *HttpServer, req: *std.http.Server.Request, origin_hdr: ?[]const u8) void {
        self.sendJson(req, .ok, "{\"count\":0,\"results\":[]}", false, origin_hdr, null, null);
    }

    fn handleDiarization(self: *HttpServer, req: *std.http.Server.Request, content_type: ?[]const u8, origin_hdr: ?[]const u8) void {
        _ = content_type;
        if (self.scheduler.diarize_model_path == null) {
            self.sendJsonError(req, .service_unavailable, "DIARIZATION_UNAVAILABLE", "diarization model is not configured", false, origin_hdr);
            return;
        }
        self.sendJson(req, .ok, "{\"speakers\":[],\"diarization_segments\":[],\"diarize_backend\":\"z-infer\"}", false, origin_hdr, null, null);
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
