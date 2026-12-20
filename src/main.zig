const std = @import("std");
const z_infer = @import("z_infer");

const usage =
    \\z-infer — pure-Zig inference engine
    \\
    \\Usage:
    \\  z-infer embed  --model <gguf> --text <text> [--dims <256|768>] [--threads <n>]
    \\  z-infer search --model <gguf> --index <npy> --query <text> [--ids <jsonl>] [--top-k <n>] [--threads <n>]
    \\  z-infer --help
    \\
;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var stdout_buf: [8192]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buf);
    const stdout = &stdout_writer.interface;

    var stderr_buf: [4096]u8 = undefined;
    var stderr_writer = std.Io.File.stderr().writer(io, &stderr_buf);
    const stderr = &stderr_writer.interface;

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2 or std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h")) {
        try stdout.writeAll(usage);
        try stdout.flush();
        return;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "embed")) {
        try cmdEmbed(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "search")) {
        try cmdSearch(gpa, io, args[2..], stdout, stderr);
    } else {
        try stderr.print("Unknown command: {s}\n\n{s}", .{ cmd, usage });
        try stderr.flush();
        std.process.exit(2);
    }
}

fn cmdEmbed(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var text: ?[]const u8 = null;
    var dims: usize = 256;
    var threads: usize = 0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--text") and i + 1 < args.len) {
            i += 1;
            text = args[i];
        } else if (std.mem.eql(u8, args[i], "--dims") and i + 1 < args.len) {
            i += 1;
            dims = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            i += 1;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            try stderr.print("Unknown or incomplete flag: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    if (model_path == null or text == null) {
        try stderr.writeAll("embed requires --model <gguf> and --text <text>\n");
        try stderr.flush();
        std.process.exit(2);
    }

    const engine = try z_infer.embeddinggemma.GemmaEngine.init(allocator, io, model_path.?, threads);
    defer engine.deinit();

    const res = try engine.embedText(text.?, null);
    const vec: []const f32 = if (dims == 768) &res.vec768 else &res.vec256;

    try stdout.writeByte('[');
    for (vec, 0..) |v, idx| {
        if (idx > 0) try stdout.writeByte(',');
        try stdout.print("{d:.6}", .{v});
    }
    try stdout.writeAll("]\n");
    try stdout.flush();
}

fn cmdSearch(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var index_path: ?[]const u8 = null;
    var ids_path: ?[]const u8 = null;
    var query: ?[]const u8 = null;
    var top_k: usize = 10;
    var threads: usize = 0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--index") and i + 1 < args.len) {
            i += 1;
            index_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--ids") and i + 1 < args.len) {
            i += 1;
            ids_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--query") and i + 1 < args.len) {
            i += 1;
            query = args[i];
        } else if (std.mem.eql(u8, args[i], "--top-k") and i + 1 < args.len) {
            i += 1;
            top_k = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            i += 1;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            try stderr.print("Unknown or incomplete flag: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    if (model_path == null or index_path == null or query == null) {
        try stderr.writeAll("search requires --model <gguf>, --index <npy>, and --query <text>\n");
        try stderr.flush();
        std.process.exit(2);
    }

    const engine = try z_infer.embeddinggemma.GemmaEngine.init(allocator, io, model_path.?, threads);
    defer engine.deinit();

    const res = try engine.embedText(query.?, null);
    const index = try z_infer.vector_index.MappedSemanticIndex.open(io, index_path.?);
    defer index.deinit(io);

    const hits = try index.searchTopK(allocator, &res.vec256, top_k, threads);
    defer allocator.free(hits);

    if (ids_path) |ip| {
        const resolved = try z_infer.vector_index.resolveHitsFromIdsJsonl(io, allocator, ip, hits);
        defer {
            for (resolved) |*r| r.deinit(allocator);
            allocator.free(resolved);
        }
        for (resolved) |r| {
            try stdout.print("{d}\t{d:.6}\t{d}\t{s}\t{s}\n", .{ r.row, r.score, r.entry_id, r.key_slp1, r.key_iast });
        }
    } else {
        for (hits) |h| {
            try stdout.print("{d}\t{d:.6}\n", .{ h.row, h.score });
        }
    }
    try stdout.flush();
}
