const std = @import("std");

pub const CHUNK_SIZE: usize = 64 * 1024;
pub const DEFAULT_MAX_UPLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB
pub const DEFAULT_MAX_TEXT_BYTES: usize = 1024 * 1024; // 1 MiB
pub const MAX_BOUNDARY_LEN: usize = 128;
pub const MAX_HEADER_BYTES: usize = 16 * 1024;

pub const Error = error{
    InvalidContentType,
    MissingBoundary,
    BoundaryTooLong,
    MalformedMultipart,
    UnexpectedEof,
    PayloadTooLarge,
    FieldTooLarge,
    TooManyFields,
    HeaderTooLarge,
};

pub const FormField = struct {
    name: []u8,
    value: []u8,
};

pub const UploadedFile = struct {
    field_name: []u8,
    filename: []u8,
    content_type: []u8,
    temp_path: []u8,
    bytes_written: u64,
    sha256_hex: [64]u8,
};

pub const ParsedMultipart = struct {
    fields: std.ArrayList(FormField),
    file: ?UploadedFile,

    pub fn deinit(self: *ParsedMultipart, allocator: std.mem.Allocator) void {
        for (self.fields.items) |f| {
            allocator.free(f.name);
            allocator.free(f.value);
        }
        self.fields.deinit(allocator);
        if (self.file) |uf| {
            allocator.free(uf.field_name);
            allocator.free(uf.filename);
            allocator.free(uf.content_type);
            allocator.free(uf.temp_path);
        }
        self.file = null;
    }

    pub fn getField(self: *const ParsedMultipart, name: []const u8) ?[]const u8 {
        var found: ?[]const u8 = null;
        for (self.fields.items) |f| {
            if (std.mem.eql(u8, f.name, name)) {
                found = f.value;
            }
        }
        return found;
    }

    pub fn getFields(self: *const ParsedMultipart, allocator: std.mem.Allocator, name: []const u8) ![][]const u8 {
        var out: std.ArrayList([]const u8) = .empty;
        errdefer out.deinit(allocator);
        for (self.fields.items) |f| {
            if (std.mem.eql(u8, f.name, name)) {
                try out.append(allocator, f.value);
            }
        }
        return out.toOwnedSlice(allocator);
    }
};

pub const ParseOptions = struct {
    temp_dir: []const u8,
    temp_prefix: []const u8 = "upload_",
    max_upload_bytes: u64 = DEFAULT_MAX_UPLOAD_BYTES,
    max_text_bytes: usize = DEFAULT_MAX_TEXT_BYTES,
    max_fields: usize = 128,
    /// Optional unique suffix for temp file name (if null, uses a monotonic counter).
    temp_id: ?u64 = null,
};

var temp_file_seq: std.atomic.Value(u64) = .init(1);

/// Extract `boundary` parameter from a `Content-Type: multipart/form-data; boundary=...` header.
pub fn extractBoundary(content_type: []const u8) Error![]const u8 {
    // Check that media type starts with multipart/form-data (case-insensitive)
    const semi = std.mem.indexOfScalar(u8, content_type, ';') orelse return error.MissingBoundary;
    const media = std.mem.trim(u8, content_type[0..semi], " \t");
    if (!std.ascii.eqlIgnoreCase(media, "multipart/form-data")) {
        return error.InvalidContentType;
    }

    var rest = content_type[semi + 1 ..];
    while (rest.len > 0) {
        const next_semi = std.mem.indexOfScalar(u8, rest, ';');
        const param = std.mem.trim(u8, if (next_semi) |i| rest[0..i] else rest, " \t");
        rest = if (next_semi) |i| rest[i + 1 ..] else "";

        if (std.mem.indexOfScalar(u8, param, '=')) |eq| {
            const key = std.mem.trim(u8, param[0..eq], " \t");
            if (std.ascii.eqlIgnoreCase(key, "boundary")) {
                var val = std.mem.trim(u8, param[eq + 1 ..], " \t");
                if (val.len >= 2 and val[0] == '"' and val[val.len - 1] == '"') {
                    val = val[1 .. val.len - 1];
                }
                if (val.len == 0) return error.MissingBoundary;
                if (val.len > MAX_BOUNDARY_LEN) return error.BoundaryTooLong;
                return val;
            }
        }
    }
    return error.MissingBoundary;
}

const PartDisposition = struct {
    name: []const u8 = "",
    filename: ?[]const u8 = null,
    content_type: []const u8 = "application/octet-stream",
};

fn parsePartHeaders(header_bytes: []const u8) PartDisposition {
    var disp: PartDisposition = .{};
    var it = std.mem.splitSequence(u8, header_bytes, "\r\n");
    while (it.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const hname = std.mem.trim(u8, line[0..colon], " \t");
        const hval = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(hname, "content-disposition")) {
            var pit = std.mem.splitScalar(u8, hval, ';');
            _ = pit.next(); // "form-data"
            while (pit.next()) |raw_param| {
                const param = std.mem.trim(u8, raw_param, " \t");
                const eq = std.mem.indexOfScalar(u8, param, '=') orelse continue;
                const k = std.mem.trim(u8, param[0..eq], " \t");
                var v = std.mem.trim(u8, param[eq + 1 ..], " \t");
                if (v.len >= 2 and v[0] == '"' and v[v.len - 1] == '"') {
                    v = v[1 .. v.len - 1];
                }
                if (std.ascii.eqlIgnoreCase(k, "name")) {
                    disp.name = v;
                } else if (std.ascii.eqlIgnoreCase(k, "filename")) {
                    disp.filename = v;
                }
            }
        } else if (std.ascii.eqlIgnoreCase(hname, "content-type")) {
            disp.content_type = hval;
        }
    }
    return disp;
}

fn sanitizeExt(filename: []const u8) []const u8 {
    const dot = std.mem.lastIndexOfScalar(u8, filename, '.') orelse return ".bin";
    const ext = filename[dot..];
    if (ext.len < 2 or ext.len > 12) return ".bin";
    for (ext[1..]) |c| {
        if (!std.ascii.isAlphanumeric(c)) return ".bin";
    }
    return ext;
}

const StreamBuf = struct {
    reader: *std.Io.Reader,
    buf: [CHUNK_SIZE + MAX_BOUNDARY_LEN + 16]u8 = undefined,
    filled: usize = 0,
    eof: bool = false,

    fn fill(self: *StreamBuf) !void {
        if (self.eof or self.filled == self.buf.len) return;
        while (self.filled < self.buf.len) {
            const n = self.reader.readSliceShort(self.buf[self.filled..]) catch |err| switch (err) {
                error.ReadFailed => return error.ReadFailed,
            };
            if (n == 0) {
                self.eof = true;
                return;
            }
            self.filled += n;
            // Read at least one chunk at a time; break once we have >= CHUNK_SIZE or buffer full
            if (self.filled >= CHUNK_SIZE) return;
        }
    }

    fn consume(self: *StreamBuf, n: usize) void {
        std.debug.assert(n <= self.filled);
        const rem = self.filled - n;
        if (rem > 0) {
            std.mem.copyForwards(u8, self.buf[0..rem], self.buf[n..self.filled]);
        }
        self.filled = rem;
    }

    fn data(self: *const StreamBuf) []const u8 {
        return self.buf[0..self.filled];
    }
};

/// Stream-parse a `multipart/form-data` body using a 64 KiB buffer.
/// File parts are streamed directly to `opts.temp_dir` with on-the-fly SHA-256.
/// On `error.PayloadTooLarge` (or any error), any partially written temp file is deleted.
pub fn parseMultipart(
    allocator: std.mem.Allocator,
    io: std.Io,
    reader: *std.Io.Reader,
    boundary: []const u8,
    opts: ParseOptions,
) !ParsedMultipart {
    if (boundary.len == 0) return error.MissingBoundary;
    if (boundary.len > MAX_BOUNDARY_LEN) return error.BoundaryTooLong;

    var init_delim_buf: [MAX_BOUNDARY_LEN + 2]u8 = undefined;
    init_delim_buf[0] = '-';
    init_delim_buf[1] = '-';
    @memcpy(init_delim_buf[2 .. 2 + boundary.len], boundary);
    const init_delim = init_delim_buf[0 .. 2 + boundary.len];

    var part_delim_buf: [MAX_BOUNDARY_LEN + 4]u8 = undefined;
    part_delim_buf[0] = '\r';
    part_delim_buf[1] = '\n';
    part_delim_buf[2] = '-';
    part_delim_buf[3] = '-';
    @memcpy(part_delim_buf[4 .. 4 + boundary.len], boundary);
    const part_delim = part_delim_buf[0 .. 4 + boundary.len];

    var result: ParsedMultipart = .{
        .fields = .empty,
        .file = null,
    };
    errdefer {
        if (result.file) |uf| {
            std.Io.Dir.cwd().deleteFile(io, uf.temp_path) catch {};
        }
        result.deinit(allocator);
    }

    var sb = StreamBuf{ .reader = reader };
    try sb.fill();

    // Locate initial boundary `--<boundary>`
    while (true) {
        if (std.mem.indexOf(u8, sb.data(), init_delim)) |pos| {
            sb.consume(pos + init_delim.len);
            break;
        }
        if (sb.eof) return error.MalformedMultipart;
        const keep = @min(sb.filled, init_delim.len - 1);
        sb.consume(sb.filled - keep);
        try sb.fill();
    }

    // Expect `\r\n` or `--` after initial boundary
    while (sb.filled < 2 and !sb.eof) try sb.fill();
    if (sb.filled < 2) return error.UnexpectedEof;
    if (std.mem.eql(u8, sb.data()[0..2], "--")) {
        return result; // empty multipart
    }
    if (!std.mem.eql(u8, sb.data()[0..2], "\r\n")) {
        return error.MalformedMultipart;
    }
    sb.consume(2);

    var total_text_bytes: usize = 0;

    // Parse parts loop
    while (true) {
        // 1. Read part headers until `\r\n\r\n`
        var hdr_end: ?usize = null;
        while (true) {
            if (std.mem.indexOf(u8, sb.data(), "\r\n\r\n")) |pos| {
                hdr_end = pos;
                break;
            }
            if (sb.filled >= MAX_HEADER_BYTES) return error.HeaderTooLarge;
            if (sb.eof) return error.UnexpectedEof;
            try sb.fill();
        }
        const h_end = hdr_end.?;
        const disp = parsePartHeaders(sb.data()[0..h_end]);

        // Copy header metadata before consuming sb
        const field_name = try allocator.dupe(u8, disp.name);
        errdefer allocator.free(field_name);
        const filename_opt: ?[]u8 = if (disp.filename) |fnm| try allocator.dupe(u8, fnm) else null;
        errdefer if (filename_opt) |fnm| allocator.free(fnm);
        const content_type = try allocator.dupe(u8, disp.content_type);
        errdefer allocator.free(content_type);

        sb.consume(h_end + 4);

        const is_file = filename_opt != null or std.mem.eql(u8, field_name, "file");

        var is_final = false;

        if (is_file) {
            // Stream file to disk + SHA-256
            try std.Io.Dir.cwd().createDirPath(io, opts.temp_dir);
            const seq = opts.temp_id orelse temp_file_seq.fetchAdd(1, .monotonic);
            const ext = if (filename_opt) |fnm| sanitizeExt(fnm) else ".bin";
            const temp_path = try std.fmt.allocPrint(allocator, "{s}/{s}{x:0>16}{s}", .{
                opts.temp_dir,
                opts.temp_prefix,
                seq,
                ext,
            });
            errdefer {
                std.Io.Dir.cwd().deleteFile(io, temp_path) catch {};
                allocator.free(temp_path);
            }

            var out_file = try std.Io.Dir.cwd().createFile(io, temp_path, .{ .truncate = true });
            var file_closed = false;
            errdefer if (!file_closed) out_file.close(io);

            var hasher = std.crypto.hash.sha2.Sha256.init(.{});
            var bytes_written: u64 = 0;

            const writeChunk = struct {
                fn run(
                    f: std.Io.File,
                    io_inner: std.Io,
                    h: *std.crypto.hash.sha2.Sha256,
                    written: *u64,
                    max_bytes: u64,
                    chunk: []const u8,
                ) !void {
                    if (chunk.len == 0) return;
                    if (written.* + chunk.len > max_bytes) return error.PayloadTooLarge;
                    try f.writeStreamingAll(io_inner, chunk);
                    h.update(chunk);
                    written.* += chunk.len;
                }
            }.run;

            while (true) {
                // Ensure we have enough bytes to check delimiter + 2-byte trailer
                if (sb.filled < part_delim.len + 2 and !sb.eof) {
                    try sb.fill();
                }

                if (std.mem.indexOf(u8, sb.data(), part_delim)) |pos| {
                    // Check if we have 2 bytes after part_delim
                    const after_pos = pos + part_delim.len;
                    if (sb.filled < after_pos + 2 and !sb.eof) {
                        // Emit everything before `pos` to make room, then refill
                        try writeChunk(out_file, io, &hasher, &bytes_written, opts.max_upload_bytes, sb.data()[0..pos]);
                        sb.consume(pos);
                        try sb.fill();
                        continue;
                    }
                    if (sb.filled < after_pos + 2) {
                        return error.UnexpectedEof;
                    }
                    const trailer = sb.data()[after_pos .. after_pos + 2];
                    if (std.mem.eql(u8, trailer, "\r\n")) {
                        try writeChunk(out_file, io, &hasher, &bytes_written, opts.max_upload_bytes, sb.data()[0..pos]);
                        sb.consume(after_pos + 2);
                        is_final = false;
                        break;
                    } else if (std.mem.eql(u8, trailer, "--")) {
                        try writeChunk(out_file, io, &hasher, &bytes_written, opts.max_upload_bytes, sb.data()[0..pos]);
                        sb.consume(after_pos + 2);
                        is_final = true;
                        break;
                    } else {
                        // False-positive boundary-like bytes inside binary payload
                        try writeChunk(out_file, io, &hasher, &bytes_written, opts.max_upload_bytes, sb.data()[0..after_pos]);
                        sb.consume(after_pos);
                        continue;
                    }
                } else {
                    if (sb.eof) return error.UnexpectedEof;
                    const overlap = part_delim.len - 1;
                    if (sb.filled > overlap) {
                        const safe = sb.filled - overlap;
                        try writeChunk(out_file, io, &hasher, &bytes_written, opts.max_upload_bytes, sb.data()[0..safe]);
                        sb.consume(safe);
                    }
                    try sb.fill();
                }
            }

            try out_file.sync(io);
            out_file.close(io);
            file_closed = true;

            var digest: [32]u8 = undefined;
            hasher.final(&digest);
            const hex = std.fmt.bytesToHex(digest, .lower);

            // If a previous file existed, clean it up
            if (result.file) |old| {
                std.Io.Dir.cwd().deleteFile(io, old.temp_path) catch {};
                allocator.free(old.field_name);
                allocator.free(old.filename);
                allocator.free(old.content_type);
                allocator.free(old.temp_path);
            }

            result.file = .{
                .field_name = field_name,
                .filename = filename_opt orelse try allocator.dupe(u8, "upload.bin"),
                .content_type = content_type,
                .temp_path = temp_path,
                .bytes_written = bytes_written,
                .sha256_hex = hex,
            };
        } else {
            // Text field
            allocator.free(content_type);
            if (filename_opt) |fnm| allocator.free(fnm);

            if (result.fields.items.len >= opts.max_fields) {
                return error.TooManyFields;
            }

            var val_buf: std.ArrayList(u8) = .empty;
            errdefer val_buf.deinit(allocator);

            const appendText = struct {
                fn run(
                    alloc: std.mem.Allocator,
                    list: *std.ArrayList(u8),
                    total: *usize,
                    max_text: usize,
                    chunk: []const u8,
                ) !void {
                    if (chunk.len == 0) return;
                    if (total.* + chunk.len > max_text) return error.FieldTooLarge;
                    try list.appendSlice(alloc, chunk);
                    total.* += chunk.len;
                }
            }.run;

            while (true) {
                if (sb.filled < part_delim.len + 2 and !sb.eof) {
                    try sb.fill();
                }

                if (std.mem.indexOf(u8, sb.data(), part_delim)) |pos| {
                    const after_pos = pos + part_delim.len;
                    if (sb.filled < after_pos + 2 and !sb.eof) {
                        try appendText(allocator, &val_buf, &total_text_bytes, opts.max_text_bytes, sb.data()[0..pos]);
                        sb.consume(pos);
                        try sb.fill();
                        continue;
                    }
                    if (sb.filled < after_pos + 2) return error.UnexpectedEof;
                    const trailer = sb.data()[after_pos .. after_pos + 2];
                    if (std.mem.eql(u8, trailer, "\r\n")) {
                        try appendText(allocator, &val_buf, &total_text_bytes, opts.max_text_bytes, sb.data()[0..pos]);
                        sb.consume(after_pos + 2);
                        is_final = false;
                        break;
                    } else if (std.mem.eql(u8, trailer, "--")) {
                        try appendText(allocator, &val_buf, &total_text_bytes, opts.max_text_bytes, sb.data()[0..pos]);
                        sb.consume(after_pos + 2);
                        is_final = true;
                        break;
                    } else {
                        try appendText(allocator, &val_buf, &total_text_bytes, opts.max_text_bytes, sb.data()[0..after_pos]);
                        sb.consume(after_pos);
                        continue;
                    }
                } else {
                    if (sb.eof) return error.UnexpectedEof;
                    const overlap = part_delim.len - 1;
                    if (sb.filled > overlap) {
                        const safe = sb.filled - overlap;
                        try appendText(allocator, &val_buf, &total_text_bytes, opts.max_text_bytes, sb.data()[0..safe]);
                        sb.consume(safe);
                    }
                    try sb.fill();
                }
            }

            try result.fields.append(allocator, .{
                .name = field_name,
                .value = try val_buf.toOwnedSlice(allocator),
            });
        }

        if (is_final) break;
    }

    return result;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "extractBoundary parses quoted and unquoted boundaries" {
    try std.testing.expectEqualStrings("abc123", try extractBoundary("multipart/form-data; boundary=abc123"));
    try std.testing.expectEqualStrings("----WebKitFormBoundaryXYZ", try extractBoundary("Multipart/Form-Data; charset=utf-8; boundary=\"----WebKitFormBoundaryXYZ\""));
    try std.testing.expectError(error.InvalidContentType, extractBoundary("application/json; boundary=abc"));
    try std.testing.expectError(error.MissingBoundary, extractBoundary("multipart/form-data"));
}

test "multipart streaming: boundary across 64 KiB split, binary boundary-like bytes, SHA-256, repeated fields" {
    const allocator = std.testing.allocator;
    var io_threaded: std.Io.Threaded = .init(allocator, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();

    const tmp_dir = "/tmp/z_infer_multipart_test_1";
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    const boundary = "ZINFER_BOUNDARY_77";

    // Construct binary payload slightly larger than 64 KiB with boundary-like bytes inside
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(allocator);
    for (0..CHUNK_SIZE - 10) |i| {
        try payload.append(allocator, @truncate(i *% 31 +% 7));
    }
    // Embed a false-positive boundary-like sequence right near the 64 KiB boundary!
    try payload.appendSlice(allocator, "\r\n--ZINFER_BOUNDARY_77_NOT_REAL\r\n");
    for (0..1024) |i| {
        try payload.append(allocator, @truncate(i ^ 0xA5));
    }

    var expected_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload.items, &expected_digest, .{});
    const expected_hex = std.fmt.bytesToHex(expected_digest, .lower);

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    try body.appendSlice(allocator, "--" ++ boundary ++ "\r\n");
    try body.appendSlice(allocator, "Content-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nword\r\n");
    try body.appendSlice(allocator, "--" ++ boundary ++ "\r\n");
    try body.appendSlice(allocator, "Content-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nsegment\r\n");
    try body.appendSlice(allocator, "--" ++ boundary ++ "\r\n");
    try body.appendSlice(allocator, "Content-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\nContent-Type: audio/wav\r\n\r\n");
    try body.appendSlice(allocator, payload.items);
    try body.appendSlice(allocator, "\r\n--" ++ boundary ++ "--\r\n");

    var reader = std.Io.Reader.fixed(body.items);
    var parsed = try parseMultipart(allocator, io, &reader, boundary, .{
        .temp_dir = tmp_dir,
        .temp_id = 42,
    });
    defer parsed.deinit(allocator);

    const grans = try parsed.getFields(allocator, "timestamp_granularities[]");
    defer allocator.free(grans);
    try std.testing.expectEqual(@as(usize, 2), grans.len);
    try std.testing.expectEqualStrings("word", grans[0]);
    try std.testing.expectEqualStrings("segment", grans[1]);

    const uf = parsed.file orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, payload.items.len), uf.bytes_written);
    try std.testing.expectEqualStrings(&expected_hex, &uf.sha256_hex);
    try std.testing.expectEqualStrings("sample.wav", uf.filename);
    try std.testing.expect(std.mem.endsWith(u8, uf.temp_path, ".wav"));
}

test "multipart streaming: PayloadTooLarge deletes temp file" {
    const allocator = std.testing.allocator;
    var io_threaded: std.Io.Threaded = .init(allocator, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();

    const tmp_dir = "/tmp/z_infer_multipart_test_2";
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    const boundary = "B_LIMIT";
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    try body.appendSlice(allocator, "--" ++ boundary ++ "\r\n");
    try body.appendSlice(allocator, "Content-Disposition: form-data; name=\"file\"; filename=\"big.wav\"\r\n\r\n");
    try body.appendNTimes(allocator, 'X', 2048);
    try body.appendSlice(allocator, "\r\n--" ++ boundary ++ "--\r\n");

    var reader = std.Io.Reader.fixed(body.items);
    const res = parseMultipart(allocator, io, &reader, boundary, .{
        .temp_dir = tmp_dir,
        .max_upload_bytes = 1024,
        .temp_id = 99,
    });
    try std.testing.expectError(error.PayloadTooLarge, res);

    // Verify temp file was deleted
    const expected_path = tmp_dir ++ "/upload_0000000000000063.wav";
    const open_res = std.Io.Dir.cwd().openFile(io, expected_path, .{ .mode = .read_only });
    try std.testing.expectError(error.FileNotFound, open_res);
}
