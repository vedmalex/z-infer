const std = @import("std");
const z_infer = @import("z_infer");

const usage =
    \\z-infer — pure-Zig inference engine
    \\
    \\Usage:
    \\  z-infer embed   --model <gguf> --text <text> [--dims <256|768>] [--threads <n>]
    \\  z-infer search  --model <gguf> --index <npy> --query <text> [--ids <jsonl>] [--top-k <n>] [--threads <n>]
    \\  z-infer vad     --model <ggml.bin> --audio <wav> [--threshold <f>] [--min-speech-ms <n>] [--min-silence-ms <n>]
    \\  z-infer diarize --model <gguf> --audio <wav> [--format rttm|jsonl] [--onset <f>] [--offset <f>] [--min-duration-on <f>] [--min-duration-off <f>] [--threads <n>]
    \\  z-infer stt     --model <ggml.bin|gguf> --audio <wav> [--lang <code>] [--threads <n>]
    \\  z-infer turn    --model <gguf> --audio <wav> [--threads <n>]
    \\  z-infer langid  --model <gguf> --audio <wav> [--top-k <n>] [--threads <n>]
    \\  z-infer tts      --model <gguf|dir> --text <text> --out <wav> [--voice-cache <vcache> [--ref-codes <npy> --ref-text <txt>]] [--gpu] [--threads <n>]
    \\                   (Note: --voice-cache is REQUIRED whenever --ref-codes or --ref-text is used)
    \\  z-infer quantize --src <model_dir> --dst <out_dir> [--bits 2|3]
    \\  z-infer serve   [--host 127.0.0.1] [--port 8093] [--models-dir <dir>] [--model <id>] [--language ru] [--jobs-dir <dir>] [--api-key <key>] [--cors-origin <origins>] [--allow-audio-root <dir>] [--tts-model <dir>] [--voice-cache <vcache>] [--no-gpu] [--threads <n>]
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
    } else if (std.mem.eql(u8, cmd, "vad")) {
        try cmdVad(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "diarize")) {
        try cmdDiarize(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "stt")) {
        try cmdStt(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "turn")) {
        try cmdTurn(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "langid")) {
        try cmdLangId(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "tts")) {
        try cmdTts(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "quantize")) {
        try cmdQuantize(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "serve")) {
        try cmdServe(gpa, io, args[2..], stdout, stderr);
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

fn cmdVad(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var audio_path: ?[]const u8 = null;
    var opts: z_infer.silero_vad.VadOptions = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--audio") and i + 1 < args.len) {
            i += 1;
            audio_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--threshold") and i + 1 < args.len) {
            i += 1;
            opts.threshold = try std.fmt.parseFloat(f32, args[i]);
            opts.neg_threshold = @max(0.05, opts.threshold - 0.15);
        } else if (std.mem.eql(u8, args[i], "--min-speech-ms") and i + 1 < args.len) {
            i += 1;
            opts.min_speech_ms = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--min-silence-ms") and i + 1 < args.len) {
            i += 1;
            opts.min_silence_ms = try std.fmt.parseInt(u32, args[i], 10);
        } else {
            try stderr.print("Unknown or incomplete flag: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    if (model_path == null or audio_path == null) {
        try stderr.writeAll("vad requires --model <ggml.bin> and --audio <wav>\n");
        try stderr.flush();
        std.process.exit(2);
    }

    var wav = try z_infer.audio.readWavFile(allocator, io, audio_path.?);
    defer wav.deinit(allocator);

    const pcm_16k = if (wav.sample_rate == 16000)
        wav.samples
    else
        try z_infer.audio.resampleTo16k(allocator, wav.samples, wav.sample_rate);
    defer if (wav.sample_rate != 16000) allocator.free(pcm_16k);

    var vad = try z_infer.silero_vad.SileroVad.initFromGgml(allocator, io, model_path.?);
    defer vad.deinit();

    const segments = try vad.detectSegments(allocator, pcm_16k, opts);
    defer allocator.free(segments);

    for (segments) |seg| {
        try stdout.print(
            "{{\"start_ms\":{d},\"end_ms\":{d},\"start_sample\":{d},\"end_sample\":{d}}}\n",
            .{ seg.start_ms, seg.end_ms, seg.start_sample, seg.end_sample },
        );
    }
    try stdout.flush();
}

fn cmdDiarize(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var audio_path: ?[]const u8 = null;
    var format: []const u8 = "jsonl";
    var threads: usize = 0;
    var opts: z_infer.nemotron_diarization.DiarOptions = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--audio") and i + 1 < args.len) {
            i += 1;
            audio_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--format") and i + 1 < args.len) {
            i += 1;
            format = args[i];
        } else if (std.mem.eql(u8, args[i], "--onset") and i + 1 < args.len) {
            i += 1;
            opts.onset = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--offset") and i + 1 < args.len) {
            i += 1;
            opts.offset = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--min-duration-on") and i + 1 < args.len) {
            i += 1;
            opts.min_duration_on = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--min-duration-off") and i + 1 < args.len) {
            i += 1;
            opts.min_duration_off = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            i += 1;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            try stderr.print("Unknown or incomplete flag: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    if (!std.mem.eql(u8, format, "jsonl") and !std.mem.eql(u8, format, "rttm")) {
        try stderr.print("Invalid --format: {s} (expected 'jsonl' or 'rttm')\n", .{format});
        try stderr.flush();
        std.process.exit(2);
    }

    if (model_path == null or audio_path == null) {
        try stderr.writeAll("diarize requires --model <gguf> and --audio <wav>\n");
        try stderr.flush();
        std.process.exit(2);
    }

    var wav = try z_infer.audio.readWavFile(allocator, io, audio_path.?);
    defer wav.deinit(allocator);

    const pcm_16k = if (wav.sample_rate == 16000)
        wav.samples
    else
        try z_infer.audio.resampleTo16k(allocator, wav.samples, wav.sample_rate);
    defer if (wav.sample_rate != 16000) allocator.free(pcm_16k);

    var diarizer = try z_infer.nemotron_diarization.NemotronDiarizer.initFromGguf(allocator, io, model_path.?, threads);
    defer diarizer.deinit();

    const segments = try diarizer.diarize(allocator, pcm_16k, opts);
    defer allocator.free(segments);

    if (std.mem.eql(u8, format, "rttm")) {
        const rttm = try z_infer.nemotron_diarization.formatRttm(allocator, segments, "audio");
        defer allocator.free(rttm);
        try stdout.writeAll(rttm);
    } else {
        for (segments) |seg| {
            try stdout.print(
                "{{\"speaker\":\"speaker_{d}\",\"start_s\":{d:.3},\"end_s\":{d:.3}}}\n",
                .{ @as(usize, seg.speaker) + 1, seg.start_s, seg.end_s },
            );
        }
    }
    try stdout.flush();
}

fn cmdStt(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var audio_path: ?[]const u8 = null;
    var lang: ?[]const u8 = null;
    var threads: usize = 0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--audio") and i + 1 < args.len) {
            i += 1;
            audio_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--lang") and i + 1 < args.len) {
            i += 1;
            lang = args[i];
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            i += 1;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            try stderr.print("Unknown or incomplete flag: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    if (model_path == null or audio_path == null) {
        try stderr.writeAll("stt requires --model <ggml.bin> and --audio <wav>\n");
        try stderr.flush();
        std.process.exit(2);
    }

    var wav = try z_infer.audio.readWavFile(allocator, io, audio_path.?);
    defer wav.deinit(allocator);

    const pcm_16k = if (wav.sample_rate == 16000)
        wav.samples
    else
        try z_infer.audio.resampleTo16k(allocator, wav.samples, wav.sample_rate);
    defer if (wav.sample_rate != 16000) allocator.free(pcm_16k);

    const magic = try sniffFileMagic(io, model_path.?);
    if (magic == 0x46554747) {
        // GGUF v3 -> single-open dispatch by `general.architecture`
        var g = try z_infer.gguf.GenericGguf.open(allocator, io, model_path.?);
        var g_owned = true;
        defer if (g_owned) g.deinit();

        const arch = g.getString("general.architecture") orelse {
            try stderr.writeAll("Missing required GGUF metadata key: general.architecture\n");
            try stderr.flush();
            std.process.exit(2);
        };
        if (std.mem.eql(u8, arch, "gigaam")) {
            var model = try z_infer.gigaam.GigaamModel.initFromGenericGguf(allocator, io, &g, threads);
            defer model.deinit();

            var res = try model.transcribe(allocator, pcm_16k, .{});
            defer res.deinit(allocator);

            try stdout.print("{s}\n", .{std.mem.trim(u8, res.text, " \r\n\t")});
            try stdout.flush();
        } else if (std.mem.eql(u8, arch, "qwen3_asr")) {
            g_owned = false;
            var model = try z_infer.qwen3_asr.Qwen3AsrModel.initFromGenericGguf(allocator, io, g, threads);
            defer model.deinit();

            var res = try model.transcribe(allocator, pcm_16k, .{});
            defer res.deinit(allocator);

            try stdout.print("{s}\n", .{std.mem.trim(u8, res.text, " \r\n\t")});
            try stdout.flush();
        } else if (std.mem.eql(u8, arch, "cohere_v2")) {
            var model = try z_infer.cohere_transcribe.CohereTranscribeModel.initFromGenericGguf(allocator, io, &g, threads);
            defer model.deinit();

            var res = try model.transcribe(allocator, pcm_16k, .{ .lang = lang });
            defer res.deinit(allocator);

            try stdout.print("{s}\n", .{std.mem.trim(u8, res.text, " \r\n\t")});
            try stdout.flush();
        } else if (std.mem.eql(u8, arch, "higgs_stt")) {
            var model = try z_infer.higgs_stt.HiggsSttModel.initFromGenericGguf(allocator, io, &g, threads);
            defer model.deinit();

            var res = try model.transcribe(allocator, pcm_16k, .{});
            defer res.deinit(allocator);

            try stdout.print("{s}\n", .{std.mem.trim(u8, res.text, " \r\n\t")});
            try stdout.flush();
        } else {
            try stderr.print("Unsupported GGUF STT architecture: {s}\n", .{arch});
            try stderr.flush();
            std.process.exit(2);
        }
    } else if (magic == 0x67676d6c) {
        // Legacy GGML -> Whisper
        var model = try z_infer.whisper.WhisperModel.initFromGgml(allocator, io, model_path.?, threads);
        defer model.deinit();

        const text = try model.transcribe(allocator, pcm_16k, .{ .lang = lang orelse "en" });
        defer allocator.free(text);

        try stdout.print("{s}\n", .{std.mem.trim(u8, text, " \r\n\t")});
        try stdout.flush();
    } else {
        try stderr.print("Unsupported STT model format (magic=0x{x:0>8}; expected GGUF or GGML)\n", .{magic});
        try stderr.flush();
        std.process.exit(2);
    }
}

fn sniffFileMagic(io: std.Io, path: []const u8) !u32 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var buf: [4]u8 = undefined;
    var r = file.reader(io, &.{});
    try r.interface.readSliceAll(&buf);
    return std.mem.readInt(u32, &buf, .little);
}

fn cmdTurn(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var audio_path: ?[]const u8 = null;
    var threads: usize = 0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--audio") and i + 1 < args.len) {
            i += 1;
            audio_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            i += 1;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            try stderr.print("Unknown or incomplete flag: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    if (model_path == null or audio_path == null) {
        try stderr.writeAll("turn requires --model <gguf> and --audio <wav>\n");
        try stderr.flush();
        std.process.exit(2);
    }

    var wav = try z_infer.audio.readWavFile(allocator, io, audio_path.?);
    defer wav.deinit(allocator);
    const pcm_16k = if (wav.sample_rate == 16000) wav.samples else try z_infer.audio.resampleTo16k(allocator, wav.samples, wav.sample_rate);
    defer if (wav.sample_rate != 16000) allocator.free(pcm_16k);

    var g = try z_infer.gguf.GenericGguf.open(allocator, io, model_path.?);
    defer g.deinit();

    const arch = g.getString("general.architecture") orelse {
        try stderr.writeAll("Missing required GGUF metadata key: general.architecture\n");
        try stderr.flush();
        std.process.exit(2);
    };

    if (std.mem.eql(u8, arch, "smart_turn")) {
        var model = try z_infer.smart_turn.SmartTurnModel.initFromGenericGguf(allocator, io, &g, threads);
        defer model.deinit();
        const res = try model.predict(allocator, pcm_16k);
        try stdout.print("{{\"probability\":{d:.6},\"is_complete\":{}}}\n", .{ res.probability, res.is_complete });
    } else if (std.mem.eql(u8, arch, "sava")) {
        var model = try z_infer.sava.SavaModel.initFromGenericGguf(allocator, io, &g, threads);
        defer model.deinit();
        const res = try model.predict(allocator, pcm_16k);
        try stdout.print("{{\"speech_prob\":{d:.6},\"lookahead_prob\":{d:.6},\"turn_prob\":{d:.6},\"is_complete\":{}}}\n", .{ res.speech_prob, res.lookahead_prob, res.turn_prob, res.is_complete });
    } else {
        try stderr.print("Unsupported turn architecture: {s}\n", .{arch});
        try stderr.flush();
        std.process.exit(2);
    }
    try stdout.flush();
}

fn cmdLangId(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var audio_path: ?[]const u8 = null;
    var top_k: usize = 5;
    var threads: usize = 0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--audio") and i + 1 < args.len) {
            i += 1;
            audio_path = args[i];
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

    if (model_path == null or audio_path == null) {
        try stderr.writeAll("langid requires --model <gguf> and --audio <wav>\n");
        try stderr.flush();
        std.process.exit(2);
    }

    var wav = try z_infer.audio.readWavFile(allocator, io, audio_path.?);
    defer wav.deinit(allocator);
    const pcm_16k = if (wav.sample_rate == 16000) wav.samples else try z_infer.audio.resampleTo16k(allocator, wav.samples, wav.sample_rate);
    defer if (wav.sample_rate != 16000) allocator.free(pcm_16k);

    var model = try z_infer.ecapa_langid.EcapaLangIdModel.initFromGguf(allocator, io, model_path.?, threads);
    defer model.deinit();

    const preds = try model.identify(allocator, pcm_16k, top_k);
    defer allocator.free(preds);

    for (preds) |p| {
        try stdout.print("{{\"label\":\"{s}\",\"class_id\":{d},\"prob\":{d:.6}}}\n", .{ p.label, p.class_id, p.prob });
    }
    try stdout.flush();
}

fn cmdTts(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var text: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var threads: usize = 0;
    var max_frames: usize = 500;
    var temperature: f32 = 0.8;
    var top_k: usize = 50;
    var seed: u64 = 42;
    var ref_codes_path: ?[]const u8 = null;
    var ref_text_arg: ?[]const u8 = null;
    var voice_cache_path: ?[]const u8 = null;
    var use_gpu: bool = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--text") and i + 1 < args.len) {
            i += 1;
            text = args[i];
        } else if (std.mem.eql(u8, args[i], "--out") and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            i += 1;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--max-frames") and i + 1 < args.len) {
            i += 1;
            max_frames = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--temperature") and i + 1 < args.len) {
            i += 1;
            temperature = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--top-k") and i + 1 < args.len) {
            i += 1;
            top_k = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--seed") and i + 1 < args.len) {
            i += 1;
            seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--ref-codes") and i + 1 < args.len) {
            i += 1;
            ref_codes_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--ref-text") and i + 1 < args.len) {
            i += 1;
            ref_text_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--voice-cache") and i + 1 < args.len) {
            i += 1;
            voice_cache_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--gpu")) {
            use_gpu = true;
        } else {
            try stderr.print("Unknown or incomplete flag: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    if (model_path == null or text == null or out_path == null) {
        try stderr.writeAll("tts requires --model <gguf|dir>, --text <text>, and --out <wav>\n");
        try stderr.flush();
        std.process.exit(2);
    }

    if ((ref_codes_path != null or ref_text_arg != null) and voice_cache_path == null) {
        try stderr.writeAll(
            "Error: --voice-cache <file.vcache> is REQUIRED for voice cloning (--ref-codes / --ref-text).\n" ++
                "Example:\n" ++
                "  z-infer tts --model <dir> --ref-codes voice.npy --ref-text voice.txt --voice-cache voice.vcache --text \"...\" --out out.wav\n",
        );
        try stderr.flush();
        std.process.exit(2);
    }

    var text_audit = try z_infer.audio.sanitizeTtsText(allocator, text.?);
    defer text_audit.deinit(allocator);
    if (text_audit.had_combining_acute or text_audit.had_plus) {
        try stderr.print(
            "Warning: sanitized TTS input (removed U+0301={}, removed '+'={})\n",
            .{ text_audit.had_combining_acute, text_audit.had_plus },
        );
        try stderr.flush();
    }

    // Dispatch: directory (or safetensors) -> Higgs Audio v3 4B Safetensors; .gguf -> GenericGguf
    if (!std.mem.endsWith(u8, model_path.?, ".gguf")) {
        const dir_path = if (std.mem.endsWith(u8, model_path.?, ".safetensors"))
            (std.fs.path.dirname(model_path.?) orelse ".")
        else
            model_path.?;

        var ref_codes: ?[][8]u32 = null;
        defer if (ref_codes) |rc| allocator.free(rc);
        if (ref_codes_path) |rcp| {
            ref_codes = try z_infer.higgs_tts_v3.loadRefCodesNpy(allocator, io, rcp);
        }

        var ref_text_owned: ?[]u8 = null;
        defer if (ref_text_owned) |rt| allocator.free(rt);
        var ref_text_slice: ?[]const u8 = ref_text_arg;
        if (ref_text_arg) |rta| {
            if (std.mem.endsWith(u8, rta, ".txt")) {
                const rf = try std.Io.Dir.cwd().openFile(io, rta, .{ .mode = .read_only });
                defer rf.close(io);
                const rstat = try rf.stat(io);
                const rlen: usize = @intCast(rstat.size);
                const rbuf = try allocator.alloc(u8, rlen);
                _ = try rf.readPositionalAll(io, rbuf, 0);
                ref_text_owned = rbuf;
                ref_text_slice = std.mem.trim(u8, rbuf, " \t\r\n");
            }
        }

        var model = try z_infer.higgs_tts_v3.HiggsTtsV3.initFromDir(allocator, io, dir_path, threads);
        defer model.deinit();
        var res = try model.synthesize(allocator, text_audit.clean_text, .{
            .max_frames = max_frames,
            .temperature = temperature,
            .top_k = top_k,
            .seed = seed,
            .ref_text = ref_text_slice,
            .ref_codes = ref_codes,
            .voice_cache_path = voice_cache_path,
            .use_gpu = use_gpu,
        });
        defer res.deinit(allocator);
        const q = z_infer.audio.analyzeAudioQuality(res.pcm, 0.35);
        if (!q.isClean()) {
            try stderr.print(
                "Warning: TTS audio quality check failed (is_silent={}, clicks={}, clipped={}, full_scale={d:.4}, dc={d:.4}, non_finite={})\n",
                .{ q.is_silent, q.click_count, q.clipped_samples, q.full_scale_fraction, q.dc_offset, q.non_finite_samples },
            );
            try stderr.flush();
        }
        try z_infer.audio.writeWavFile(allocator, io, out_path.?, res.pcm, res.sample_rate);
        try stdout.print(
            "{{\"out\":\"{s}\",\"frames\":{d},\"samples\":{d},\"sample_rate\":{d},\"is_clean\":{},\"click_count\":{d},\"clipped_samples\":{d},\"full_scale_fraction\":{d:.6},\"is_silent\":{}}}\n",
            .{ out_path.?, res.n_frames, res.pcm.len, res.sample_rate, q.isClean(), q.click_count, q.clipped_samples, q.full_scale_fraction, q.is_silent },
        );
        try stdout.flush();
        return;
    }

    var g = try z_infer.gguf.GenericGguf.open(allocator, io, model_path.?);
    defer g.deinit();

    const arch = g.getString("general.architecture") orelse {
        try stderr.writeAll("Missing required GGUF metadata key: general.architecture\n");
        try stderr.flush();
        std.process.exit(2);
    };

    if (std.mem.eql(u8, arch, "qwen3_tts")) {
        var model = try z_infer.qwen3_tts.Qwen3TtsModel.initFromGenericGguf(allocator, io, &g, threads);
        defer model.deinit();
        var res = try model.synthesize(allocator, text_audit.clean_text, .{});
        defer res.deinit(allocator);
        const q = z_infer.audio.analyzeAudioQuality(res.pcm, 0.35);
        if (!q.isClean()) {
            try stderr.print(
                "Warning: TTS audio quality check failed (is_silent={}, clicks={}, clipped={}, full_scale={d:.4}, dc={d:.4}, non_finite={})\n",
                .{ q.is_silent, q.click_count, q.clipped_samples, q.full_scale_fraction, q.dc_offset, q.non_finite_samples },
            );
            try stderr.flush();
        }
        try z_infer.audio.writeWavFile(allocator, io, out_path.?, res.pcm, res.sample_rate);
        try stdout.print(
            "{{\"out\":\"{s}\",\"samples\":{d},\"sample_rate\":{d},\"is_clean\":{},\"click_count\":{d},\"clipped_samples\":{d},\"full_scale_fraction\":{d:.6},\"is_silent\":{}}}\n",
            .{ out_path.?, res.pcm.len, res.sample_rate, q.isClean(), q.click_count, q.clipped_samples, q.full_scale_fraction, q.is_silent },
        );
    } else if (std.mem.eql(u8, arch, "higgs_tts")) {
        var model = try z_infer.higgs_tts.HiggsTtsModel.initFromGenericGguf(allocator, io, &g, threads);
        defer model.deinit();
        var res = try model.synthesize(allocator, text_audit.clean_text, .{});
        defer res.deinit(allocator);
        const q = z_infer.audio.analyzeAudioQuality(res.pcm, 0.35);
        if (!q.isClean()) {
            try stderr.print(
                "Warning: TTS audio quality check failed (is_silent={}, clicks={}, clipped={}, full_scale={d:.4}, dc={d:.4}, non_finite={})\n",
                .{ q.is_silent, q.click_count, q.clipped_samples, q.full_scale_fraction, q.dc_offset, q.non_finite_samples },
            );
            try stderr.flush();
        }
        try z_infer.audio.writeWavFile(allocator, io, out_path.?, res.pcm, res.sample_rate);
        try stdout.print(
            "{{\"out\":\"{s}\",\"samples\":{d},\"sample_rate\":{d},\"is_clean\":{},\"click_count\":{d},\"clipped_samples\":{d},\"full_scale_fraction\":{d:.6},\"is_silent\":{}}}\n",
            .{ out_path.?, res.pcm.len, res.sample_rate, q.isClean(), q.click_count, q.clipped_samples, q.full_scale_fraction, q.is_silent },
        );
    } else {
        try stderr.print("Unsupported TTS architecture: {s}\n", .{arch});
        try stderr.flush();
        std.process.exit(2);
    }
    try stdout.flush();
}

fn cmdQuantize(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var src_dir: ?[]const u8 = null;
    var dst_dir: ?[]const u8 = null;
    var bits: u8 = 2;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--src") and i + 1 < args.len) {
            i += 1;
            src_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--dst") and i + 1 < args.len) {
            i += 1;
            dst_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--bits") and i + 1 < args.len) {
            i += 1;
            bits = try std.fmt.parseInt(u8, args[i], 10);
        } else {
            try stderr.print("Unknown or incomplete flag: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    if (src_dir == null or dst_dir == null) {
        try stderr.writeAll("quantize requires --src <model_dir> and --dst <out_dir>\n");
        try stderr.flush();
        std.process.exit(2);
    }
    if (bits != 2 and bits != 3) {
        try stderr.print("Unsupported target --bits {d} (currently supported: 2, 3)\n", .{bits});
        try stderr.flush();
        std.process.exit(2);
    }

    const stats = try z_infer.quantize_safetensors.quantizeDir(allocator, io, src_dir.?, dst_dir.?, bits);
    try stdout.print(
        "{{\"src\":\"{s}\",\"dst\":\"{s}\",\"bits\":{d},\"total_tensors\":{d},\"quantized_tensors\":{d},\"src_bytes\":{d},\"dst_bytes\":{d}}}\n",
        .{ src_dir.?, dst_dir.?, bits, stats.total_tensors, stats.quantized_tensors, stats.src_bytes, stats.dst_bytes },
    );
    try stdout.flush();
}


fn cmdServe(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var cfg = z_infer.http.ServerConfig{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--host") and i + 1 < args.len) {
            i += 1;
            cfg.host = args[i];
        } else if (std.mem.eql(u8, args[i], "--port") and i + 1 < args.len) {
            i += 1;
            cfg.port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--models-dir") and i + 1 < args.len) {
            i += 1;
            cfg.models_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            cfg.default_model = args[i];
        } else if (std.mem.eql(u8, args[i], "--language") and i + 1 < args.len) {
            i += 1;
            cfg.default_language = args[i];
        } else if (std.mem.eql(u8, args[i], "--jobs-dir") and i + 1 < args.len) {
            i += 1;
            cfg.jobs_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--api-key") and i + 1 < args.len) {
            i += 1;
            cfg.api_key = args[i];
        } else if (std.mem.eql(u8, args[i], "--cors-origin") and i + 1 < args.len) {
            i += 1;
            cfg.cors_origins = args[i];
        } else if (std.mem.eql(u8, args[i], "--allow-audio-root") and i + 1 < args.len) {
            i += 1;
            cfg.allow_audio_root = args[i];
        } else if (std.mem.eql(u8, args[i], "--tts-model") and i + 1 < args.len) {
            i += 1;
            cfg.tts_model_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--voice-cache") and i + 1 < args.len) {
            i += 1;
            cfg.tts_voice_cache = args[i];
        } else if (std.mem.eql(u8, args[i], "--no-gpu")) {
            cfg.tts_use_gpu = false;
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            i += 1;
            cfg.threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--backend") and i + 1 < args.len) {
            // Accepted for compatibility with legacy `make stt-server`
            i += 1;
        } else {
            try stderr.print("Unknown or incomplete flag for serve: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    var srv = try z_infer.http.HttpServer.init(allocator, io, cfg);
    defer srv.deinit();

    if (cfg.default_model) |m| {
        _ = srv.scheduler.selectModel(m, false) catch {};
    }

    try stdout.print(
        "z-infer serve listening on http://{s}:{d} (models={d}, active={s})\n",
        .{ cfg.host, cfg.port, srv.scheduler.models.items.len, srv.scheduler.active_model_id orelse "none" },
    );
    try stdout.flush();

    try srv.serve();
}
