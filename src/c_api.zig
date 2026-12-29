const std = @import("std");
const z_infer = @import("z_infer");

const SpinFutexLock = z_infer.core.sync.SpinFutexLock;
const GenericGguf = z_infer.core.gguf.GenericGguf;
const GigaamModel = z_infer.models.gigaam.GigaamModel;
const Qwen3AsrModel = z_infer.models.qwen3_asr.Qwen3AsrModel;
const CohereTranscribeModel = z_infer.models.cohere_transcribe.CohereTranscribeModel;
const WhisperModel = z_infer.models.whisper.WhisperModel;

pub const Z_INFER_ABI_VERSION: u32 = 1;

const SttEngine = union(enum) {
    gigaam: GigaamModel,
    qwen3_asr: Qwen3AsrModel,
    cohere_v2: CohereTranscribeModel,
    whisper: *WhisperModel,

    fn deinit(self: *SttEngine) void {
        switch (self.*) {
            .gigaam => |*m| m.deinit(),
            .qwen3_asr => |*m| m.deinit(),
            .cohere_v2 => |*m| m.deinit(),
            .whisper => |m| m.deinit(),
        }
    }

    fn archName(self: *const SttEngine) [*:0]const u8 {
        return switch (self.*) {
            .gigaam => "gigaam",
            .qwen3_asr => "qwen3_asr",
            .cohere_v2 => "cohere_v2",
            .whisper => "whisper",
        };
    }
};

pub const ZInferStt = struct {
    allocator: std.mem.Allocator,
    io_threaded: std.Io.Threaded,
    lock: SpinFutexLock = .{},
    engine: SttEngine,

    fn io(self: *ZInferStt) std.Io {
        return self.io_threaded.io();
    }
};

fn stripAsrMetaPrefix(raw: []const u8) []const u8 {
    const tag = "<asr_text>";
    const after_tag = if (std.mem.indexOf(u8, raw, tag)) |idx|
        raw[idx + tag.len ..]
    else
        raw;
    return std.mem.trim(u8, after_tag, " \t\r\n");
}

fn dupCString(slice: []const u8) ?[*:0]u8 {
    const raw = std.c.malloc(slice.len + 1) orelse return null;
    const dst: [*]u8 = @ptrCast(raw);
    if (slice.len > 0) @memcpy(dst[0..slice.len], slice);
    dst[slice.len] = 0;
    return @ptrCast(dst);
}

fn setErr(err_out: ?*?[*:0]u8, msg: []const u8) void {
    if (err_out) |out| {
        out.* = dupCString(msg);
    }
}

fn setErrFmt(err_out: ?*?[*:0]u8, comptime fmt: []const u8, args: anytype) void {
    if (err_out == null) return;
    var buf: [512]u8 = undefined;
    const msg = std.fmt.bufPrint(&buf, fmt, args) catch "z_infer: internal error";
    setErr(err_out, msg);
}

fn resolveThreads(n_threads: u32) usize {
    if (n_threads > 0) return @intCast(n_threads);
    const cpus = std.Thread.getCpuCount() catch 4;
    return @min(@as(usize, 8), @max(@as(usize, 1), cpus));
}

fn readMagic(io: std.Io, path: []const u8) !u32 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var buf: [4]u8 = undefined;
    var r = file.reader(io, &.{});
    try r.interface.readSliceAll(&buf);
    return std.mem.readInt(u32, &buf, .little);
}

pub export fn z_infer_abi_version() callconv(.c) u32 {
    return Z_INFER_ABI_VERSION;
}

pub export fn z_infer_string_free(s: ?[*:0]u8) callconv(.c) void {
    if (s) |ptr| {
        std.c.free(@ptrCast(ptr));
    }
}

pub export fn z_infer_stt_model_arch(handle: ?*const ZInferStt) callconv(.c) [*:0]const u8 {
    const h = handle orelse return "unknown";
    return h.engine.archName();
}

pub export fn z_infer_stt_open(
    model_path: ?[*:0]const u8,
    n_threads: u32,
    err_out: ?*?[*:0]u8,
) callconv(.c) ?*ZInferStt {
    if (err_out) |out| out.* = null;
    const path_z = model_path orelse {
        setErr(err_out, "z_infer_stt_open: model_path is NULL");
        return null;
    };
    const path = std.mem.span(path_z);
    if (path.len == 0) {
        setErr(err_out, "z_infer_stt_open: model_path is empty");
        return null;
    }

    const allocator = std.heap.c_allocator;
    const handle = allocator.create(ZInferStt) catch {
        setErr(err_out, "z_infer_stt_open: out of memory");
        return null;
    };
    errdefer allocator.destroy(handle);

    handle.allocator = allocator;
    handle.io_threaded = std.Io.Threaded.init(allocator, .{ .environ = .empty });
    errdefer handle.io_threaded.deinit();
    handle.lock = .{};

    const io = handle.io();
    const threads = resolveThreads(n_threads);

    const magic = readMagic(io, path) catch |e| {
        setErrFmt(err_out, "z_infer_stt_open: cannot read '{s}': {s}", .{ path, @errorName(e) });
        return null;
    };

    if (magic == 0x46554747) {
        // GGUF: detect architecture via metadata
        var g = GenericGguf.open(allocator, io, path) catch |e| {
            setErrFmt(err_out, "z_infer_stt_open: invalid GGUF '{s}': {s}", .{ path, @errorName(e) });
            return null;
        };
        const arch = g.getString("general.architecture") orelse {
            g.deinit();
            setErr(err_out, "z_infer_stt_open: GGUF missing general.architecture");
            return null;
        };

        if (std.mem.eql(u8, arch, "gigaam")) {
            g.deinit();
            const m = GigaamModel.initFromGguf(allocator, io, path, threads) catch |e| {
                setErrFmt(err_out, "z_infer_stt_open: gigaam init failed: {s}", .{@errorName(e)});
                return null;
            };
            handle.engine = .{ .gigaam = m };
            return handle;
        } else if (std.mem.eql(u8, arch, "qwen3_asr")) {
            const m = Qwen3AsrModel.initFromGenericGguf(allocator, io, g, threads) catch |e| {
                g.deinit();
                setErrFmt(err_out, "z_infer_stt_open: qwen3_asr init failed: {s}", .{@errorName(e)});
                return null;
            };
            handle.engine = .{ .qwen3_asr = m };
            return handle;
        } else if (std.mem.eql(u8, arch, "cohere_v2")) {
            g.deinit();
            const m = CohereTranscribeModel.initFromGguf(allocator, io, path, threads) catch |e| {
                setErrFmt(err_out, "z_infer_stt_open: cohere_v2 init failed: {s}", .{@errorName(e)});
                return null;
            };
            handle.engine = .{ .cohere_v2 = m };
            return handle;
        } else {
            var arch_buf: [64]u8 = undefined;
            const arch_len = @min(arch.len, arch_buf.len);
            @memcpy(arch_buf[0..arch_len], arch[0..arch_len]);
            g.deinit();
            setErrFmt(err_out, "z_infer_stt_open: unsupported GGUF architecture '{s}'", .{arch_buf[0..arch_len]});
            return null;
        }
    } else if (magic == 0x67676d6c) {
        // GGML: Whisper
        const m = WhisperModel.initFromGgml(allocator, io, path, threads) catch |e| {
            setErrFmt(err_out, "z_infer_stt_open: whisper init failed: {s}", .{@errorName(e)});
            return null;
        };
        handle.engine = .{ .whisper = m };
        return handle;
    } else {
        setErrFmt(err_out, "z_infer_stt_open: unknown model magic 0x{x:0>8}", .{magic});
        return null;
    }
}

pub export fn z_infer_stt_transcribe_f32(
    handle: ?*ZInferStt,
    pcm_16k: ?[*]const f32,
    n_samples: usize,
    lang: ?[*:0]const u8,
    text_out: ?*?[*:0]u8,
    err_out: ?*?[*:0]u8,
) callconv(.c) i32 {
    if (text_out) |out| out.* = null;
    if (err_out) |out| out.* = null;

    const h = handle orelse {
        setErr(err_out, "z_infer_stt_transcribe_f32: handle is NULL");
        return -1;
    };
    const out_ptr = text_out orelse {
        setErr(err_out, "z_infer_stt_transcribe_f32: text_out is NULL");
        return -1;
    };

    if (n_samples == 0 or pcm_16k == null) {
        out_ptr.* = dupCString("") orelse {
            setErr(err_out, "z_infer_stt_transcribe_f32: out of memory");
            return -2;
        };
        return 0;
    }

    const samples = pcm_16k.?[0..n_samples];
    const lang_slice: ?[]const u8 = if (lang) |l| blk: {
        const s = std.mem.span(l);
        break :blk if (s.len > 0) s else null;
    } else null;

    const io = h.io();
    h.lock.lock(io);
    defer h.lock.unlock(io);

    switch (h.engine) {
        .gigaam => |*m| {
            var res = m.transcribe(h.allocator, samples, .{}) catch |e| {
                setErrFmt(err_out, "gigaam transcribe failed: {s}", .{@errorName(e)});
                return -3;
            };
            defer res.deinit(h.allocator);
            out_ptr.* = dupCString(stripAsrMetaPrefix(res.text)) orelse {
                setErr(err_out, "out of memory");
                return -2;
            };
        },
        .qwen3_asr => |*m| {
            var res = m.transcribe(h.allocator, samples, .{}) catch |e| {
                setErrFmt(err_out, "qwen3_asr transcribe failed: {s}", .{@errorName(e)});
                return -3;
            };
            defer res.deinit(h.allocator);
            out_ptr.* = dupCString(stripAsrMetaPrefix(res.text)) orelse {
                setErr(err_out, "out of memory");
                return -2;
            };
        },
        .cohere_v2 => |*m| {
            var res = m.transcribe(h.allocator, samples, .{
                .lang = lang_slice,
            }) catch |e| {
                setErrFmt(err_out, "cohere_v2 transcribe failed: {s}", .{@errorName(e)});
                return -3;
            };
            defer res.deinit(h.allocator);
            out_ptr.* = dupCString(stripAsrMetaPrefix(res.text)) orelse {
                setErr(err_out, "out of memory");
                return -2;
            };
        },
        .whisper => |m| {
            const text = m.transcribe(h.allocator, samples, .{
                .lang = lang_slice orelse "ru",
                .no_timestamps = true,
            }) catch |e| {
                setErrFmt(err_out, "whisper transcribe failed: {s}", .{@errorName(e)});
                return -3;
            };
            defer h.allocator.free(text);
            out_ptr.* = dupCString(stripAsrMetaPrefix(text)) orelse {
                setErr(err_out, "out of memory");
                return -2;
            };
        },
    }

    return 0;
}

pub export fn z_infer_stt_close(handle: ?*ZInferStt) callconv(.c) void {
    const h = handle orelse return;
    const allocator = h.allocator;
    h.engine.deinit();
    h.io_threaded.deinit();
    allocator.destroy(h);
}

test "c_api: abi version and null safety" {
    try std.testing.expectEqual(@as(u32, 1), z_infer_abi_version());
    try std.testing.expectEqualStrings("unknown", std.mem.span(z_infer_stt_model_arch(null)));

    var err_msg: ?[*:0]u8 = null;
    try std.testing.expect(z_infer_stt_open(null, 0, &err_msg) == null);
    try std.testing.expect(err_msg != null);
    z_infer_string_free(err_msg);

    err_msg = null;
    try std.testing.expect(z_infer_stt_open("/nonexistent/model_does_not_exist.gguf", 1, &err_msg) == null);
    try std.testing.expect(err_msg != null);
    z_infer_string_free(err_msg);

    var text_out: ?[*:0]u8 = null;
    err_msg = null;
    try std.testing.expectEqual(@as(i32, -1), z_infer_stt_transcribe_f32(null, null, 0, null, &text_out, &err_msg));
    try std.testing.expect(err_msg != null);
    z_infer_string_free(err_msg);

    z_infer_stt_close(null);
    z_infer_string_free(null);

    try std.testing.expectEqualStrings(
        "Привет мир.",
        stripAsrMetaPrefix("language Russian<asr_text>Привет мир."),
    );
    try std.testing.expectEqualStrings(
        "Plain text",
        stripAsrMetaPrefix("  Plain text \n"),
    );
}
