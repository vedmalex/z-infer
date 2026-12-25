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
    \\  z-infer tts      [--arch higgs|f5|pocket] --model <gguf|dir|safetensors> --text <text> --out <wav>
    \\                   (higgs: [--voice-cache <vcache> [--ref-codes <npy> --ref-text <txt>]] [--gpu] [--threads <n>])
    \\                   (f5: --vocab <vocab.txt> --vocos <vocos.safetensors> --ref-audio <wav> --ref-text <txt> [--speed <f>] [--nfe-steps <n>] [--cfg <f>] [--teacache <f>] [--seed <n>] [--gpu])
    \\                   (pocket: [--tokenizer <tokenizer.json>] --ref-audio <wav> [--temp <f>] [--max-frames <n>] [--seed <n>] [--gpu]
    \\                            [--vc-model <openvoice_v2.safetensors> --vc-ref <wav> [--vc-cache <vce>] [--vc-tau <f>]]
    \\                            [--master [--master-hp-hz <f>] [--master-denoise <f>] [--master-lufs <f>] [--master-peak-db <f>] [--master-sr <n>]]
    \\                            [--pause-ms <n>] [--single-danda-pause-ms <n>] [--target-duration <f>])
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
    var tts_arch: []const u8 = "higgs";
    var model_path: ?[]const u8 = null;
    var vocab_path: ?[]const u8 = null;
    var vocos_path: ?[]const u8 = null;
    var tokenizer_path: ?[]const u8 = null;
    var ref_audio_path: ?[]const u8 = null;
    var text: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var threads: usize = 0;
    var max_frames: usize = 500;
    var max_frames_set: bool = false;
    var temperature: f32 = 0.8;
    var pocket_temp: f32 = 0.3;
    var top_k: usize = 50;
    var seed: u64 = 42;
    var speed: f32 = 1.0;
    var nfe_steps: u32 = 32;
    var cfg_strength: f32 = 2.0;
    var teacache_thresh: f32 = 0.0;
    var ref_codes_path: ?[]const u8 = null;
    var ref_text_arg: ?[]const u8 = null;
    var voice_cache_path: ?[]const u8 = null;
    var use_gpu: bool = false;
    var master_cfg: z_infer.audio_master.MasterConfig = .{};
    var vc_model_path: ?[]const u8 = null;
    var vc_ref_path: ?[]const u8 = null;
    var vc_cache_path: ?[]const u8 = null;
    var vc_tau: f32 = 0.3;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--arch") and i + 1 < args.len) {
            i += 1;
            tts_arch = args[i];
        } else if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--vocab") and i + 1 < args.len) {
            i += 1;
            vocab_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--vocos") and i + 1 < args.len) {
            i += 1;
            vocos_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--tokenizer") and i + 1 < args.len) {
            i += 1;
            tokenizer_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--ref-audio") and i + 1 < args.len) {
            i += 1;
            ref_audio_path = args[i];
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
            max_frames_set = true;
        } else if (std.mem.eql(u8, args[i], "--temperature") and i + 1 < args.len) {
            i += 1;
            temperature = try std.fmt.parseFloat(f32, args[i]);
            pocket_temp = temperature;
        } else if (std.mem.eql(u8, args[i], "--temp") and i + 1 < args.len) {
            i += 1;
            pocket_temp = try std.fmt.parseFloat(f32, args[i]);
            temperature = pocket_temp;
        } else if (std.mem.eql(u8, args[i], "--top-k") and i + 1 < args.len) {
            i += 1;
            top_k = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--seed") and i + 1 < args.len) {
            i += 1;
            seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--speed") and i + 1 < args.len) {
            i += 1;
            speed = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--nfe-steps") and i + 1 < args.len) {
            i += 1;
            nfe_steps = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--cfg") and i + 1 < args.len) {
            i += 1;
            cfg_strength = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--teacache") and i + 1 < args.len) {
            i += 1;
            teacache_thresh = try std.fmt.parseFloat(f32, args[i]);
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
        } else if (std.mem.eql(u8, args[i], "--master")) {
            master_cfg.enabled = true;
        } else if (std.mem.eql(u8, args[i], "--master-hp-hz") and i + 1 < args.len) {
            i += 1;
            master_cfg.hp_hz = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--master-denoise") and i + 1 < args.len) {
            i += 1;
            master_cfg.denoise_strength = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--master-lufs") and i + 1 < args.len) {
            i += 1;
            master_cfg.target_lufs = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--master-peak-db") and i + 1 < args.len) {
            i += 1;
            master_cfg.peak_limit_db = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--master-sr") and i + 1 < args.len) {
            i += 1;
            master_cfg.output_sr = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--pause-ms") and i + 1 < args.len) {
            i += 1;
            master_cfg.double_danda_pause_ms = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--single-danda-pause-ms") and i + 1 < args.len) {
            i += 1;
            master_cfg.single_danda_pause_ms = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--target-duration") and i + 1 < args.len) {
            i += 1;
            master_cfg.target_duration_s = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--vc-model") and i + 1 < args.len) {
            i += 1;
            vc_model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--vc-ref") and i + 1 < args.len) {
            i += 1;
            vc_ref_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--vc-cache") and i + 1 < args.len) {
            i += 1;
            vc_cache_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--vc-tau") and i + 1 < args.len) {
            i += 1;
            vc_tau = try std.fmt.parseFloat(f32, args[i]);
        } else {
            try stderr.print("Unknown or incomplete flag: {s}\n", .{args[i]});
            try stderr.flush();
            std.process.exit(2);
        }
    }

    if (std.mem.eql(u8, tts_arch, "f5")) {
        try cmdTtsF5(
            allocator,
            io,
            model_path,
            vocab_path,
            vocos_path,
            ref_audio_path,
            ref_text_arg,
            text,
            out_path,
            speed,
            nfe_steps,
            cfg_strength,
            teacache_thresh,
            seed,
            use_gpu,
            stdout,
            stderr,
        );
        return;
    } else if (std.mem.eql(u8, tts_arch, "pocket")) {
        try cmdTtsPocket(
            allocator,
            io,
            model_path,
            tokenizer_path,
            ref_audio_path,
            voice_cache_path,
            text,
            out_path,
            pocket_temp,
            if (max_frames_set) max_frames else 375,
            seed,
            use_gpu,
            master_cfg,
            vc_model_path,
            vc_ref_path,
            vc_cache_path,
            vc_tau,
            stdout,
            stderr,
        );
        return;
    } else if (!std.mem.eql(u8, tts_arch, "higgs")) {
        try stderr.print("Unsupported --arch: {s} (expected 'higgs', 'f5', or 'pocket')\n", .{tts_arch});
        try stderr.flush();
        std.process.exit(2);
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

fn cmdTtsF5(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: ?[]const u8,
    vocab_path: ?[]const u8,
    vocos_path: ?[]const u8,
    ref_audio_path: ?[]const u8,
    ref_text_arg: ?[]const u8,
    text: ?[]const u8,
    out_path: ?[]const u8,
    speed: f32,
    nfe_steps: u32,
    cfg_strength: f32,
    teacache_thresh: f32,
    seed: u64,
    use_gpu: bool,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    if (model_path == null or vocab_path == null or vocos_path == null or
        ref_audio_path == null or ref_text_arg == null or text == null or out_path == null)
    {
        try stderr.writeAll(
            "tts --arch f5 requires --model <f5.safetensors>, --vocab <vocab.txt>, --vocos <vocos.safetensors>, " ++
                "--ref-audio <ref_24k.wav>, --ref-text <text>, --text <text>, and --out <out.wav>\n",
        );
        try stderr.flush();
        std.process.exit(2);
    }

    // 1. Read ref_audio (24 kHz mono WAV) -> Vocos mel [100, T_ref] -> transpose to [T_ref, 100]
    var ref_wav = try z_infer.audio.readWavFile(allocator, io, ref_audio_path.?);
    defer ref_wav.deinit(allocator);
    if (ref_wav.sample_rate != z_infer.vocos.SAMPLE_RATE) {
        try stderr.print(
            "Warning: ref_audio sample_rate={d} Hz (expected {d} Hz for F5-TTS/Vocos)\n",
            .{ ref_wav.sample_rate, z_infer.vocos.SAMPLE_RATE },
        );
        try stderr.flush();
    }

    var ref_mel_cm = try z_infer.vocos.Vocos.extractMel(allocator, ref_wav.samples);
    defer ref_mel_cm.deinit(allocator);
    const ref_mel_len = ref_mel_cm.n_frames;
    const mel_dim = z_infer.vocos.N_MELS;

    const ref_mel_tm = try allocator.alloc(f32, ref_mel_len * mel_dim);
    defer allocator.free(ref_mel_tm);
    for (0..mel_dim) |m| {
        const src = ref_mel_cm.data[m * ref_mel_len .. (m + 1) * ref_mel_len];
        for (0..ref_mel_len) |t| {
            ref_mel_tm[t * mel_dim + m] = src[t];
        }
    }

    // 2. Load F5-TTS model + vocab + Vocos vocoder
    var vocab = try z_infer.f5_tts.Vocab.loadFromFile(allocator, io, vocab_path.?);
    defer vocab.deinit();

    var f5_model = try z_infer.f5_tts.F5TtsModel.load(allocator, io, model_path.?);
    defer f5_model.deinit();

    var vocos_model = try z_infer.vocos.Vocos.load(allocator, io, vocos_path.?);
    defer vocos_model.deinit();

    // Support ref_text from .txt file or literal string
    var ref_text_owned: ?[]u8 = null;
    defer if (ref_text_owned) |rt| allocator.free(rt);
    var ref_text_slice: []const u8 = ref_text_arg.?;
    if (std.mem.endsWith(u8, ref_text_arg.?, ".txt")) {
        const rf = try std.Io.Dir.cwd().openFile(io, ref_text_arg.?, .{ .mode = .read_only });
        defer rf.close(io);
        const rstat = try rf.stat(io);
        const rlen: usize = @intCast(rstat.size);
        const rbuf = try allocator.alloc(u8, rlen);
        _ = try rf.readPositionalAll(io, rbuf, 0);
        ref_text_owned = rbuf;
        ref_text_slice = std.mem.trim(u8, rbuf, " \t\r\n");
    }

    const ref_ids = try vocab.tokenize(allocator, ref_text_slice, true);
    defer allocator.free(ref_ids);
    const gen_ids = try vocab.tokenize(allocator, text.?, true);
    defer allocator.free(gen_ids);

    const total_len = try z_infer.f5_tts.computeDuration(ref_mel_len, ref_ids.len, gen_ids.len, speed);
    const gen_len = total_len - ref_mel_len;

    // 3. Run ODE sampling (Metal GPU or CPU)
    var metal_ctx: ?z_infer.metal.MetalContext = null;
    defer if (metal_ctx) |*mc| mc.deinit();
    var metal_model: ?z_infer.metal_f5.MetalF5Model = null;
    defer if (metal_model) |*mm| mm.deinit();

    if (use_gpu) {
        metal_ctx = try z_infer.metal.MetalContext.init(allocator);
        metal_model = try z_infer.metal_f5.MetalF5Model.init(allocator, &metal_ctx.?, &f5_model);
    }

    const t_start = std.Io.Clock.awake.now(io);

    const gen_mel_tm = if (use_gpu)
        try z_infer.metal_f5.sampleMetalWithTeaCache(
            allocator,
            &metal_model.?,
            &f5_model,
            ref_mel_tm,
            ref_ids,
            gen_ids,
            total_len,
            nfe_steps,
            cfg_strength,
            -1.0,
            seed,
            teacache_thresh,
        )
    else
        try f5_model.sample(
            allocator,
            &vocab,
            ref_mel_tm,
            ref_mel_len,
            ref_text_slice,
            text.?,
            .{
                .speed = speed,
                .nfe_steps = nfe_steps,
                .cfg_strength = cfg_strength,
                .seed = seed,
            },
        );
    defer allocator.free(gen_mel_tm);

    // 4. Transpose generated_mel [T_gen, 100] -> [100, T_gen] and decode via Vocos
    const gen_mel_cm = try allocator.alloc(f32, mel_dim * gen_len);
    defer allocator.free(gen_mel_cm);
    for (0..gen_len) |t| {
        const src = gen_mel_tm[t * mel_dim .. (t + 1) * mel_dim];
        for (0..mel_dim) |m| {
            gen_mel_cm[m * gen_len + t] = src[m];
        }
    }

    const pcm = try vocos_model.decode(allocator, gen_mel_cm, gen_len);
    defer allocator.free(pcm);

    const t_end = std.Io.Clock.awake.now(io);
    const gen_ns: f64 = @floatFromInt(t_start.durationTo(t_end).nanoseconds);
    const gen_ms: f64 = gen_ns / 1_000_000.0;
    const audio_s: f64 = @as(f64, @floatFromInt(pcm.len)) / @as(f64, @floatFromInt(z_infer.vocos.SAMPLE_RATE));
    const rtf: f64 = if (audio_s > 0.0) (gen_ms / 1000.0) / audio_s else 0.0;

    // 5. Write 24 kHz WAV + print metrics
    try z_infer.audio.writeWavFile(allocator, io, out_path.?, pcm, z_infer.vocos.SAMPLE_RATE);

    try stderr.print(
        "F5-TTS ({s}): gen_ms={d:.1} audio_s={d:.2} RTF={d:.3} (ref_frames={d}, gen_frames={d}, nfe={d})\n",
        .{ if (use_gpu) "metal" else "cpu", gen_ms, audio_s, rtf, ref_mel_len, gen_len, nfe_steps },
    );
    try stderr.flush();

    try stdout.print(
        "{{\"arch\":\"f5\",\"backend\":\"{s}\",\"out\":\"{s}\",\"gen_frames\":{d},\"samples\":{d},\"sample_rate\":{d},\"gen_ms\":{d:.1},\"audio_s\":{d:.3},\"rtf\":{d:.4}}}\n",
        .{ if (use_gpu) "metal" else "cpu", out_path.?, gen_len, pcm.len, z_infer.vocos.SAMPLE_RATE, gen_ms, audio_s, rtf },
    );
    try stdout.flush();
}

fn cmdTtsPocket(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
    ref_audio_path: ?[]const u8,
    voice_cache_path: ?[]const u8,
    text: ?[]const u8,
    out_path: ?[]const u8,
    temp: f32,
    max_frames: usize,
    seed: u64,
    use_gpu: bool,
    master_cfg: z_infer.audio_master.MasterConfig,
    vc_model_path: ?[]const u8,
    vc_ref_path: ?[]const u8,
    vc_cache_path: ?[]const u8,
    vc_tau: f32,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    if (model_path == null or (ref_audio_path == null and voice_cache_path == null) or text == null or out_path == null) {
        try stderr.writeAll(
            "tts --arch pocket requires --model <model.safetensors>, --ref-audio <ref_24k.wav> (or --voice-cache <path>), " ++
                "--text <ipa_text>, and --out <out.wav> [--tokenizer <tokenizer.json>] [--voice-cache <path>] [--temp <f>] [--max-frames <n>] [--seed <n>] [--gpu]\n",
        );
        try stderr.flush();
        std.process.exit(2);
    }

    var tok_path_owned: ?[]u8 = null;
    defer if (tok_path_owned) |p| allocator.free(p);
    const resolved_tok_path: []const u8 = if (tokenizer_path) |tp| tp else blk: {
        const dir = std.fs.path.dirname(model_path.?) orelse ".";
        const joined = try std.fs.path.join(allocator, &.{ dir, "tokenizer.json" });
        tok_path_owned = joined;
        break :blk joined;
    };

    // 1. Load FlowLM, Mimi (reusing FlowLM's mmap'd safetensors), UnigramTokenizer, and optional Metal backend
    var flow_model = try z_infer.pocket_tts.FlowLmModel.loadFromFile(allocator, io, model_path.?);
    defer flow_model.deinit();

    var mimi_model = try z_infer.mimi.MimiModel.loadFromSafetensors(allocator, &flow_model.sf);
    defer mimi_model.deinit();

    var tok = try z_infer.pocket_tts.UnigramTokenizer.initFromFile(allocator, io, resolved_tok_path);
    defer tok.deinit();

    var metal_model: ?z_infer.metal_pocket.MetalPocketModel = null;
    defer if (metal_model) |*mm| mm.deinit();
    if (use_gpu) {
        metal_model = try z_infer.metal_pocket.MetalPocketModel.init(allocator, &flow_model);
    }

    const t_start = std.Io.Clock.awake.now(io);

    // 2. Load voice_latents from --voice-cache if it exists, otherwise encode --ref-audio via Mimi
    var voice_latents: []f32 = undefined;
    var loaded_from_cache = false;
    if (voice_cache_path) |vc_path| {
        if (std.Io.Dir.cwd().openFile(io, vc_path, .{ .mode = .read_only })) |vc_file| {
            defer vc_file.close(io);
            const stat = try vc_file.stat(io);
            const file_size: usize = @intCast(stat.size);
            if (file_size >= 4) {
                const raw = try allocator.alloc(u8, file_size);
                defer allocator.free(raw);
                var nread: usize = 0;
                while (nread < file_size) {
                    const r = try vc_file.readPositionalAll(io, raw[nread..], nread);
                    if (r == 0) break;
                    nread += r;
                }
                if (nread >= 4) {
                    const vf: usize = std.mem.readInt(u32, raw[0..4], .little);
                    const expected_bytes = 4 + vf * z_infer.mimi.LATENT_DIM * @sizeOf(f32);
                    if (vf > 0 and nread == expected_bytes) {
                        voice_latents = try allocator.alloc(f32, vf * z_infer.mimi.LATENT_DIM);
                        @memcpy(std.mem.sliceAsBytes(voice_latents), raw[4..expected_bytes]);
                        loaded_from_cache = true;
                    }
                }
            }
        } else |_| {}
    }

    if (!loaded_from_cache) {
        if (ref_audio_path == null) {
            try stderr.writeAll("Error: --voice-cache file not found (or invalid) and --ref-audio was not provided.\n");
            try stderr.flush();
            std.process.exit(2);
        }
        var ref_wav = try z_infer.audio.readWavFile(allocator, io, ref_audio_path.?);
        defer ref_wav.deinit(allocator);
        if (ref_wav.sample_rate != z_infer.mimi.SAMPLE_RATE) {
            try stderr.print(
                "Warning: ref_audio sample_rate={d} Hz (expected {d} Hz for Pocket-TTS/Mimi)\n",
                .{ ref_wav.sample_rate, z_infer.mimi.SAMPLE_RATE },
            );
            try stderr.flush();
        }
        voice_latents = try mimi_model.encodeToLatent(allocator, ref_wav.samples);

        // Save to --voice-cache if requested
        if (voice_cache_path) |vc_path| {
            const vf: u32 = @intCast(voice_latents.len / z_infer.mimi.LATENT_DIM);
            const vc_file = try std.Io.Dir.cwd().createFile(io, vc_path, .{});
            defer vc_file.close(io);
            var hdr: [4]u8 = undefined;
            std.mem.writeInt(u32, &hdr, vf, .little);
            try vc_file.writePositionalAll(io, &hdr, 0);
            try vc_file.writePositionalAll(io, std.mem.sliceAsBytes(voice_latents), 4);
        }
    }
    defer allocator.free(voice_latents);
    const voice_frames = voice_latents.len / z_infer.mimi.LATENT_DIM;

    const t_enc_end = std.Io.Clock.awake.now(io);

    // 3. Split on double danda (`||`/`॥`) and sanitize single danda (`|`/`।`)
    const segs = try z_infer.audio_master.splitDandaSegments(
        allocator,
        text.?,
        master_cfg.single_danda_pause_ms,
        master_cfg.double_danda_pause_ms,
    );
    defer z_infer.audio_master.freeSegments(allocator, segs);

    // 4-5. Generate latents + decode each segment, then concat with exact pauses
    const t_flow_start = std.Io.Clock.awake.now(io);
    var total_tokens: usize = 0;
    var total_gen_frames: usize = 0;

    var chunks = try allocator.alloc([]f32, segs.len);
    var pauses = try allocator.alloc(u32, segs.len);
    var chunks_built: usize = 0;
    defer {
        for (chunks[0..chunks_built]) |c| allocator.free(c);
        allocator.free(chunks);
        allocator.free(pauses);
    }

    for (segs, 0..) |seg, s_idx| {
        const text_tokens = try tok.encode(allocator, seg.text);
        defer allocator.free(text_tokens);
        total_tokens += text_tokens.len;

        const seg_seed = seed +% @as(u64, @intCast(s_idx));
        const latents = if (use_gpu)
            try z_infer.metal_pocket.generateLatentsMetal(
                allocator,
                &metal_model.?,
                &flow_model,
                voice_latents,
                voice_frames,
                text_tokens,
                temp,
                max_frames,
                seg_seed,
            )
        else
            try flow_model.generateLatents(
                allocator,
                voice_latents,
                voice_frames,
                text_tokens,
                temp,
                max_frames,
                seg_seed,
            );
        defer allocator.free(latents);

        const seg_frames = latents.len / z_infer.mimi.LATENT_DIM;
        total_gen_frames += seg_frames;
        chunks[s_idx] = if (seg_frames > 0)
            try mimi_model.decodeFromLatent(allocator, latents, seg_frames)
        else
            try allocator.alloc(f32, 0);
        pauses[s_idx] = seg.pause_after_ms;
        chunks_built = s_idx + 1;
    }
    const t_flow_end = std.Io.Clock.awake.now(io);

    if (total_gen_frames == 0) {
        try stderr.writeAll("Error: Pocket-TTS generated 0 latent frames\n");
        try stderr.flush();
        std.process.exit(1);
    }

    const raw_pcm = if (segs.len == 1 and pauses[0] == 0)
        try allocator.dupe(f32, chunks[0])
    else
        try z_infer.audio_master.concatWithPauses(allocator, chunks, pauses, z_infer.mimi.SAMPLE_RATE);
    defer allocator.free(raw_pcm);

    // 5b. Optional OpenVoice v2 ToneColorConverter (Stage 2)
    var vc_used = false;
    var vc_ms: f64 = 0.0;
    const stage2_pcm: []f32 = if (vc_model_path) |vmp| blk: {
        if (vc_cache_path == null and vc_ref_path == null) {
            try stderr.writeAll("Error: --vc-model requires --vc-ref <wav> or --vc-cache <vce>\n");
            try stderr.flush();
            std.process.exit(2);
        }
        const t_vc0 = std.Io.Clock.awake.now(io);
        var vc = try z_infer.openvoice_v2.OpenVoiceV2.init(allocator, io, vmp);
        defer vc.deinit();

        var tgt_se: [z_infer.openvoice_v2.SE_DIM]f32 = undefined;
        var loaded_vce = false;
        if (vc_cache_path) |vcp| {
            loaded_vce = try z_infer.openvoice_v2.OpenVoiceV2.loadVce(io, vcp, &tgt_se);
        }
        if (!loaded_vce) {
            const vrp = vc_ref_path orelse {
                try stderr.writeAll("Error: --vc-cache not found and --vc-ref was not provided.\n");
                try stderr.flush();
                std.process.exit(2);
            };
            const ref_bytes = try std.Io.Dir.cwd().readFileAlloc(io, vrp, allocator, .limited(64 * 1024 * 1024));
            defer allocator.free(ref_bytes);
            var ref_wav = try z_infer.audio.decodeWav(allocator, ref_bytes);
            defer ref_wav.deinit(allocator);
            const ref_22k = if (ref_wav.sample_rate != z_infer.openvoice_v2.SAMPLE_RATE)
                try z_infer.audio_master.resampleLinear(allocator, ref_wav.samples, ref_wav.sample_rate, z_infer.openvoice_v2.SAMPLE_RATE)
            else
                try allocator.dupe(f32, ref_wav.samples);
            defer allocator.free(ref_22k);
            try vc.extractSpeakerEmbedding(allocator, ref_22k, &tgt_se);
            if (vc_cache_path) |vcp| {
                try z_infer.openvoice_v2.OpenVoiceV2.saveVce(io, vcp, &tgt_se);
            }
        }
        const conv_pcm = if (use_gpu) blk_gpu: {
            var pool: z_infer.kernels.ThreadPool = undefined;
            try pool.init(io, 4);
            defer pool.deinit();
            pool.beginBurst();
            defer pool.endBurst();

            const lat = try vc.encodeTargetLatents(allocator, raw_pcm, z_infer.mimi.SAMPLE_RATE, &tgt_se, vc_tau, seed, &pool);
            defer allocator.free(lat.z);

            var gpu_dec = try z_infer.metal_openvoice.MetalOpenVoiceDec.init(allocator, &vc);
            defer gpu_dec.deinit();
            const out_22k = try gpu_dec.decode(allocator, lat.z, lat.frames);
            defer allocator.free(out_22k);
            break :blk_gpu try z_infer.audio_master.resampleLinear(allocator, out_22k, z_infer.openvoice_v2.SAMPLE_RATE, z_infer.mimi.SAMPLE_RATE);
        } else try vc.convert(allocator, io, raw_pcm, z_infer.mimi.SAMPLE_RATE, &tgt_se, vc_tau, seed);
        const t_vc1 = std.Io.Clock.awake.now(io);
        vc_ms = @as(f64, @floatFromInt(t_vc0.durationTo(t_vc1).nanoseconds)) / 1_000_000.0;
        vc_used = true;
        break :blk conv_pcm;
    } else try allocator.dupe(f32, raw_pcm);
    defer allocator.free(stage2_pcm);

    // 6. Optional DSP Mastering / WSOLA / Resampling (Stage 3)
    const master_res = if (master_cfg.enabled or master_cfg.target_duration_s > 0.0 or master_cfg.output_sr != 0)
        try z_infer.audio_master.process(allocator, stage2_pcm, z_infer.mimi.SAMPLE_RATE, master_cfg)
    else
        z_infer.audio_master.MasterOutput{ .samples = try allocator.dupe(f32, stage2_pcm), .sample_rate = z_infer.mimi.SAMPLE_RATE };
    defer allocator.free(master_res.samples);
    const pcm = master_res.samples;
    const out_sr = master_res.sample_rate;
    const t_end = std.Io.Clock.awake.now(io);

    const enc_ns: f64 = @floatFromInt(t_start.durationTo(t_enc_end).nanoseconds);
    const flow_ns: f64 = @floatFromInt(t_flow_start.durationTo(t_flow_end).nanoseconds);
    const dec_ns: f64 = @floatFromInt(t_flow_end.durationTo(t_end).nanoseconds);
    const gen_ns: f64 = @floatFromInt(t_start.durationTo(t_end).nanoseconds);

    const flow_ms: f64 = flow_ns / 1_000_000.0;
    const mimi_ms: f64 = (enc_ns + dec_ns) / 1_000_000.0;
    const gen_ms: f64 = gen_ns / 1_000_000.0;
    const audio_s: f64 = @as(f64, @floatFromInt(pcm.len)) / @as(f64, @floatFromInt(out_sr));
    const rtf: f64 = if (audio_s > 0.0) (gen_ms / 1000.0) / audio_s else 0.0;

    try z_infer.audio.writeWavFile(allocator, io, out_path.?, pcm, out_sr);

    try stderr.print(
        "Pocket-TTS ({s}{s}{s}): gen_ms={d:.1} flow_ms={d:.1} vc_ms={d:.1} post_ms={d:.1} audio_s={d:.2} RTF={d:.3} (segs={d}, voice_frames={d}, text_tokens={d}, gen_frames={d}, sr={d})\n",
        .{
            if (use_gpu) "metal" else "cpu",
            if (vc_used) "+ov2" else "",
            if (master_cfg.enabled) "+master" else "",
            gen_ms,
            flow_ms,
            vc_ms,
            mimi_ms,
            audio_s,
            rtf,
            segs.len,
            voice_frames,
            total_tokens,
            total_gen_frames,
            out_sr,
        },
    );
    try stderr.flush();

    try stdout.print(
        "{{\"arch\":\"pocket\",\"backend\":\"{s}\",\"vc\":{},\"master\":{},\"out\":\"{s}\",\"voice_frames\":{d},\"text_tokens\":{d},\"gen_frames\":{d},\"samples\":{d},\"sample_rate\":{d},\"flow_ms\":{d:.1},\"vc_ms\":{d:.1},\"mimi_ms\":{d:.1},\"gen_ms\":{d:.1},\"audio_s\":{d:.3},\"rtf\":{d:.4}}}\n",
        .{ if (use_gpu) "metal" else "cpu", vc_used, master_cfg.enabled, out_path.?, voice_frames, total_tokens, total_gen_frames, pcm.len, out_sr, flow_ms, vc_ms, mimi_ms, gen_ms, audio_s, rtf },
    );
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
