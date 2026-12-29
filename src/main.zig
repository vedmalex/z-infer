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
    \\  z-infer panini  morph --model <gguf> (--slp1 <word> [--aligned-ipa-json <path>] | --ipa-ids <csv>) [--beam-size <1..8>] [--max-len <1..63>] [--gpu] [--ref-f32]
    \\  z-infer panini  phon  --model <gguf> (--slp1 <word> [--aligned-ipa-json <path>] | --ipa-ids <csv>) [--index-dir <dir>] [--dtype i8|f16] [--allow-cross-modal] [--top-k <n>] [--threads <n>] [--gpu] [--ref-f32]
    \\  z-infer panini  ctx    --model <gguf> --candidates-json <path> [--mask-pos <n>] [--gpu] [--ref-f32]
    \\  z-infer panini  sandhi --model <gguf> [--surface <str>] [--batch] [--cpu] [--ref-f32]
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
    } else if (std.mem.eql(u8, cmd, "panini")) {
        try cmdPanini(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "serve")) {
        try cmdServe(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "phoneme")) {
        try cmdPhoneme(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "models")) {
        try cmdModels(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "complete")) {
        try cmdComplete(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "chat")) {
        try cmdChat(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "embed2")) {
        try cmdEmbed2(gpa, io, args[2..], stdout, stderr);
    } else if (std.mem.eql(u8, cmd, "decide")) {
        try cmdDecide(gpa, io, args[2..], stdout, stderr);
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
    // Qwen3-TTS options (Wave 19)
    var speaker_arg: ?[]const u8 = null;
    var lang_arg: []const u8 = "russian";
    var top_p: f32 = 1.0;
    var rep_penalty: f32 = 1.05;
    var max_seq_len: usize = 1024;
    var streaming_mode: bool = false;
    var batch_path: ?[]const u8 = null;
    var batch_size: usize = 8;
    var out_dir_path: ?[]const u8 = null;
    var temp_set: bool = false;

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
        } else if (std.mem.eql(u8, args[i], "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_frames = try std.fmt.parseInt(usize, args[i], 10);
            max_frames_set = true;
        } else if (std.mem.eql(u8, args[i], "--temperature") and i + 1 < args.len) {
            i += 1;
            temperature = try std.fmt.parseFloat(f32, args[i]);
            pocket_temp = temperature;
            temp_set = true;
        } else if (std.mem.eql(u8, args[i], "--temp") and i + 1 < args.len) {
            i += 1;
            pocket_temp = try std.fmt.parseFloat(f32, args[i]);
            temperature = pocket_temp;
            temp_set = true;
        } else if (std.mem.eql(u8, args[i], "--top-k") and i + 1 < args.len) {
            i += 1;
            top_k = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--top-p") and i + 1 < args.len) {
            i += 1;
            top_p = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--rep-penalty") and i + 1 < args.len) {
            i += 1;
            rep_penalty = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--speaker") and i + 1 < args.len) {
            i += 1;
            speaker_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--lang") and i + 1 < args.len) {
            i += 1;
            lang_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--max-seq") and i + 1 < args.len) {
            i += 1;
            max_seq_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--stream")) {
            streaming_mode = true;
        } else if (std.mem.eql(u8, args[i], "--batch") and i + 1 < args.len) {
            i += 1;
            batch_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--batch-size") and i + 1 < args.len) {
            i += 1;
            batch_size = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--out-dir") and i + 1 < args.len) {
            i += 1;
            out_dir_path = args[i];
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
    } else if (std.mem.eql(u8, tts_arch, "qwen3_tts") or std.mem.eql(u8, tts_arch, "qwen3")) {
        try cmdTtsQwen3(
            allocator,
            io,
            model_path,
            text,
            out_path,
            batch_path,
            out_dir_path,
            batch_size,
            speaker_arg,
            lang_arg,
            threads,
            .{
                .speaker = speaker_arg,
                .language = lang_arg,
                .max_audio_tokens = if (max_frames_set) max_frames else 256,
                .use_gpu = use_gpu,
                .temperature = if (temp_set) temperature else 0.9,
                .top_k = @intCast(top_k),
                .top_p = top_p,
                .repetition_penalty = rep_penalty,
                .subtalker_dosample = (if (temp_set) temperature else 0.9) > 0.0,
                .subtalker_temperature = if (temp_set) temperature else 0.9,
                .subtalker_top_k = @intCast(top_k),
                .subtalker_top_p = top_p,
                .seed = seed,
                .non_streaming_mode = !streaming_mode,
                .max_seq_len = max_seq_len,
            },
            stdout,
            stderr,
        );
        return;
    } else if (!std.mem.eql(u8, tts_arch, "higgs")) {
        try stderr.print("Unsupported --arch: {s} (expected 'higgs', 'f5', 'pocket', or 'qwen3_tts')\n", .{tts_arch});
        try stderr.flush();
        std.process.exit(2);
    }

    // Auto-dispatch Qwen3-TTS GGUF BEFORE sanitizeTtsText (so '+' stress & '[emotion]' tags are preserved!)
    if (model_path != null and std.mem.endsWith(u8, model_path.?, ".gguf")) {
        var g_probe = try z_infer.gguf.GenericGguf.openWithOptions(allocator, io, model_path.?, .{ .register_metal = false });
        const probe_arch = g_probe.getString("general.architecture");
        const is_qwen3 = probe_arch != null and std.mem.eql(u8, probe_arch.?, "qwen3_tts");
        g_probe.deinit();
        if (is_qwen3) {
            try cmdTtsQwen3(
                allocator,
                io,
                model_path,
                text,
                out_path,
                batch_path,
                out_dir_path,
                batch_size,
                speaker_arg,
                lang_arg,
                threads,
                .{
                    .speaker = speaker_arg,
                    .language = lang_arg,
                    .max_audio_tokens = if (max_frames_set) max_frames else 256,
                    .use_gpu = use_gpu,
                    .temperature = if (temp_set) temperature else 0.9,
                    .top_k = @intCast(top_k),
                    .top_p = top_p,
                    .repetition_penalty = rep_penalty,
                    .subtalker_dosample = (if (temp_set) temperature else 0.9) > 0.0,
                    .subtalker_temperature = if (temp_set) temperature else 0.9,
                    .subtalker_top_k = @intCast(top_k),
                    .subtalker_top_p = top_p,
                    .seed = seed,
                    .non_streaming_mode = !streaming_mode,
                    .max_seq_len = max_seq_len,
                },
                stdout,
                stderr,
            );
            return;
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

    if (std.mem.eql(u8, arch, "higgs_tts")) {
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

const ParsedBatchLine = struct {
    text: []u8,
    speaker: ?[]u8 = null,
    language: ?[]u8 = null,
    out_name: ?[]u8 = null,

    fn deinit(self: *ParsedBatchLine, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        if (self.speaker) |s| allocator.free(s);
        if (self.language) |l| allocator.free(l);
        if (self.out_name) |o| allocator.free(o);
    }
};

fn parseQwen3BatchJsonl(
    allocator: std.mem.Allocator,
    content: []const u8,
) !std.ArrayList(ParsedBatchLine) {
    var list: std.ArrayList(ParsedBatchLine) = .empty;
    errdefer {
        for (list.items) |*it| it.deinit(allocator);
        list.deinit(allocator);
    }

    const LineJson = struct {
        text: []const u8,
        speaker: ?[]const u8 = null,
        lang: ?[]const u8 = null,
        language: ?[]const u8 = null,
        out: ?[]const u8 = null,
    };

    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        if (line[0] == '{') {
            var parsed = try std.json.parseFromSlice(LineJson, allocator, line, .{ .ignore_unknown_fields = true });
            defer parsed.deinit();
            const v = parsed.value;
            const txt_dup = try allocator.dupe(u8, v.text);
            errdefer allocator.free(txt_dup);
            const spk_dup: ?[]u8 = if (v.speaker) |s| try allocator.dupe(u8, s) else null;
            errdefer if (spk_dup) |s| allocator.free(s);
            const lang_src = v.language orelse v.lang;
            const lang_dup: ?[]u8 = if (lang_src) |l| try allocator.dupe(u8, l) else null;
            errdefer if (lang_dup) |l| allocator.free(l);
            const out_dup: ?[]u8 = if (v.out) |o| try allocator.dupe(u8, o) else null;
            errdefer if (out_dup) |o| allocator.free(o);
            try list.append(allocator, .{
                .text = txt_dup,
                .speaker = spk_dup,
                .language = lang_dup,
                .out_name = out_dup,
            });
        } else {
            // Plain text line: preserve '+' stress and '[emotion]' tags verbatim!
            try list.append(allocator, .{ .text = try allocator.dupe(u8, line) });
        }
    }
    return list;
}

fn cmdTtsQwen3(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: ?[]const u8,
    text: ?[]const u8,
    out_path: ?[]const u8,
    batch_path: ?[]const u8,
    out_dir_path: ?[]const u8,
    batch_size: usize,
    default_speaker: ?[]const u8,
    default_lang: []const u8,
    threads: usize,
    opts: z_infer.qwen3_tts.SynthOptions,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    if (model_path == null) {
        try stderr.writeAll("qwen3_tts requires --model <model.gguf>\n");
        try stderr.flush();
        std.process.exit(2);
    }
    if (batch_path == null and (text == null or out_path == null)) {
        try stderr.writeAll(
            "qwen3_tts requires either:\n" ++
                "  --model <gguf> --text \"...\" --out <out.wav> [--speaker <name>] [--lang russian|auto] [--gpu]\n" ++
                "or:\n" ++
                "  --model <gguf> --batch <lines.jsonl> --out-dir <dir> [--batch-size 1..8] [--gpu]\n",
        );
        try stderr.flush();
        std.process.exit(2);
    }

    const t_load0 = std.Io.Clock.awake.now(io);
    var g = try z_infer.gguf.GenericGguf.openWithOptions(allocator, io, model_path.?, .{
        .register_metal = opts.use_gpu,
    });
    defer g.deinit();

    var model = try z_infer.qwen3_tts.Qwen3TtsModel.initFromGenericGguf(allocator, io, &g, threads);
    defer model.deinit();
    const t_load1 = std.Io.Clock.awake.now(io);
    const load_ms: f64 = @as(f64, @floatFromInt(t_load0.durationTo(t_load1).nanoseconds)) / 1_000_000.0;

    if (batch_path) |bp| {
        const bf = try std.Io.Dir.cwd().openFile(io, bp, .{ .mode = .read_only });
        defer bf.close(io);
        const bstat = try bf.stat(io);
        const blen: usize = @intCast(bstat.size);
        const bbuf = try allocator.alloc(u8, blen);
        defer allocator.free(bbuf);
        _ = try bf.readPositionalAll(io, bbuf, 0);

        var parsed_lines = try parseQwen3BatchJsonl(allocator, bbuf);
        defer {
            for (parsed_lines.items) |*it| it.deinit(allocator);
            parsed_lines.deinit(allocator);
        }

        const target_dir = out_dir_path orelse ".";
        std.Io.Dir.cwd().createDirPath(io, target_dir) catch {};

        var items = try allocator.alloc(z_infer.qwen3_tts.BatchItem, parsed_lines.items.len);
        defer allocator.free(items);
        for (parsed_lines.items, 0..) |pl, idx| {
            items[idx] = .{
                .text = pl.text,
                .speaker = pl.speaker orelse default_speaker,
                .language = pl.language orelse default_lang,
            };
        }

        const eff_bs = @max(@as(usize, 1), @min(batch_size, z_infer.qwen3_tts.MAX_BATCH));
        const t0 = std.Io.Clock.awake.now(io);
        const results = try model.synthesizeBatch(allocator, items, opts, eff_bs);
        defer {
            for (results) |*r| r.deinit(allocator);
            allocator.free(results);
        }
        const t1 = std.Io.Clock.awake.now(io);
        const elapsed_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1_000_000.0;

        var total_samples: usize = 0;
        var total_frames: usize = 0;
        var clean_count: usize = 0;
        for (results, 0..) |r, idx| {
            total_samples += r.pcm.len;
            total_frames += r.n_frames;
            const q = z_infer.audio.analyzeAudioQuality(r.pcm, 0.35);
            if (q.isClean()) clean_count += 1;
            const fname = if (parsed_lines.items[idx].out_name) |on|
                try std.fmt.allocPrint(allocator, "{s}/{s}", .{ target_dir, on })
            else
                try std.fmt.allocPrint(allocator, "{s}/line_{d:0>4}.wav", .{ target_dir, idx });
            defer allocator.free(fname);
            try z_infer.audio.writeWavFile(allocator, io, fname, r.pcm, r.sample_rate);
        }
        const sr_f: f64 = @floatFromInt(model.hp.sample_rate);
        const audio_s: f64 = @as(f64, @floatFromInt(total_samples)) / sr_f;
        const elapsed_s: f64 = elapsed_ms / 1000.0;
        const xrt: f64 = if (elapsed_s > 0.0) audio_s / elapsed_s else 0.0;
        const rtf: f64 = if (audio_s > 0.0) elapsed_s / audio_s else 0.0;

        try stdout.print(
            "{{\"arch\":\"qwen3_tts\",\"mode\":\"batch\",\"items\":{d},\"batch_size\":{d},\"backend\":\"{s}\",\"load_ms\":{d:.1},\"elapsed_ms\":{d:.1},\"frames\":{d},\"audio_s\":{d:.2},\"xrt\":{d:.2},\"rtf\":{d:.4},\"clean_items\":{d},\"out_dir\":\"{s}\"}}\n",
            .{ results.len, eff_bs, if (opts.use_gpu) "metal" else "cpu", load_ms, elapsed_ms, total_frames, audio_s, xrt, rtf, clean_count, target_dir },
        );
        try stdout.flush();
        return;
    }

    // Single-utterance synthesis (preserves '+' stress & '[emotion]' tags verbatim!)
    const t0 = std.Io.Clock.awake.now(io);
    var res = try model.synthesize(allocator, text.?, opts);
    defer res.deinit(allocator);
    const t1 = std.Io.Clock.awake.now(io);
    const elapsed_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1_000_000.0;

    const q = z_infer.audio.analyzeAudioQuality(res.pcm, 0.35);
    if (!q.isClean()) {
        try stderr.print(
            "Warning: Qwen3-TTS audio quality check failed (is_silent={}, clicks={}, clipped={}, full_scale={d:.4}, dc={d:.4}, non_finite={})\n",
            .{ q.is_silent, q.click_count, q.clipped_samples, q.full_scale_fraction, q.dc_offset, q.non_finite_samples },
        );
        try stderr.flush();
    }
    try z_infer.audio.writeWavFile(allocator, io, out_path.?, res.pcm, res.sample_rate);
    const audio_s: f64 = @as(f64, @floatFromInt(res.pcm.len)) / @as(f64, @floatFromInt(res.sample_rate));
    const elapsed_s: f64 = elapsed_ms / 1000.0;
    const xrt: f64 = if (elapsed_s > 0.0) audio_s / elapsed_s else 0.0;
    const rtf: f64 = if (audio_s > 0.0) elapsed_s / audio_s else 0.0;

    try stdout.print(
        "{{\"arch\":\"qwen3_tts\",\"backend\":\"{s}\",\"out\":\"{s}\",\"load_ms\":{d:.1},\"elapsed_ms\":{d:.1},\"frames\":{d},\"samples\":{d},\"sample_rate\":{d},\"audio_s\":{d:.2},\"xrt\":{d:.2},\"rtf\":{d:.4},\"is_clean\":{},\"click_count\":{d},\"clipped_samples\":{d},\"is_silent\":{}}}\n",
        .{ if (opts.use_gpu) "metal" else "cpu", out_path.?, load_ms, elapsed_ms, res.n_frames, res.pcm.len, res.sample_rate, audio_s, xrt, rtf, q.isClean(), q.click_count, q.clipped_samples, q.is_silent },
    );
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

// ============================================================================
// Panini Sanskrit ML Suite CLI (`z-infer panini morph|phon|ctx`) — Wave 17 W17-E
// ============================================================================

const panini_usage =
    \\Usage:
    \\  z-infer panini morph --model <gguf> (--slp1 <word> [--aligned-ipa-json <path>] | --ipa-ids <csv>) [--beam-size <1..8>] [--max-len <1..63>] [--gpu] [--ref-f32]
    \\  z-infer panini phon  --model <gguf> (--slp1 <word> [--aligned-ipa-json <path>] | --ipa-ids <csv>) [--index-dir <dir>] [--dtype i8|f16] [--allow-cross-modal] [--top-k <n>] [--threads <n>] [--gpu] [--ref-f32]
    \\  z-infer panini ctx    --model <gguf> --candidates-json <path> [--mask-pos <n>] [--gpu] [--ref-f32]
    \\  z-infer panini sandhi --model <gguf> [--surface <str>] [--batch] [--cpu] [--ref-f32]
    \\
;

const kSchemaMorphInfer = "panini-morph-infer/v1";
const kSchemaPhonEmbed = "panini-phon-embed/v1";
const kSchemaPhonSearch = "panini-phon-search/v1";
const kSchemaCtxRank = "panini-ctx-rank/v1";
const kSchemaSandhiSplit = "panini-sandhi-v1";

const PaniniErrorEnvelope = struct {
    schema_version: []const u8,
    status: []const u8 = "error",
    @"error": []const u8,
    detail: []const u8,
};

fn writePaniniErrorEnvelope(
    writer: *std.Io.Writer,
    schema_version: []const u8,
    err_code: []const u8,
    detail: []const u8,
) !void {
    const env = PaniniErrorEnvelope{
        .schema_version = schema_version,
        .@"error" = err_code,
        .detail = detail,
    };
    try writer.print("{f}\n", .{std.json.fmt(env, .{})});
}

fn parseCliFlagValue(args: []const []const u8, index: *usize, name: []const u8) error{MissingCliValue}!?[]const u8 {
    const arg = args[index.*];
    if (std.mem.eql(u8, arg, name)) {
        if (index.* + 1 >= args.len) return error.MissingCliValue;
        index.* += 1;
        return args[index.*];
    }
    if (arg.len > name.len and std.mem.startsWith(u8, arg, name) and arg[name.len] == '=') {
        return arg[name.len + 1 ..];
    }
    return null;
}

pub const PaniniCliParseError = error{
    DisplayHelp,
    MissingCliValue,
    InvalidCliValue,
    ConflictingCliArguments,
    UnknownCliArgument,
};

/// Parse comma-separated IPA phoneme IDs (`0..61`). Fails closed on empty string,
/// empty parts, negative/non-digit tokens, or IDs `>= 62`.
pub fn parseIpaIdsCsv(allocator: std.mem.Allocator, csv: []const u8) (std.mem.Allocator.Error || error{InvalidCliValue})![]u8 {
    if (csv.len == 0) return error.InvalidCliValue;
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(allocator);

    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |raw_part| {
        const part = std.mem.trim(u8, raw_part, " \t");
        if (part.len == 0) return error.InvalidCliValue;
        for (part) |ch| {
            if (ch < '0' or ch > '9') return error.InvalidCliValue;
        }
        const val = std.fmt.parseInt(u8, part, 10) catch return error.InvalidCliValue;
        if (val >= z_infer.panini_common.IPA_COUNT) return error.InvalidCliValue;
        try list.append(allocator, val);
    }
    if (list.items.len == 0) return error.InvalidCliValue;
    return list.toOwnedSlice(allocator);
}

/// Strictly parse `--aligned-ipa-json` payload:
/// Outer JSON array length must equal `expected_len` (`slp1_word.len`).
/// Each position must be an array of `0..2` pairs `[phoneme_id, coarse_id]` where both
/// elements are strict JSON integers (`0 <= phoneme_id < 62`, `0 <= coarse_id < 14`).
pub fn parseAlignedIpaJson(
    allocator: std.mem.Allocator,
    raw: []const u8,
    expected_len: usize,
) (std.mem.Allocator.Error || error{InvalidAlignedIpaJson})![][z_infer.panini_common.MAX_ALIGNED_PHONEMES]?z_infer.panini_common.AlignedIpa {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidAlignedIpaJson,
    };
    defer parsed.deinit();

    if (parsed.value != .array) return error.InvalidAlignedIpaJson;
    const outer = parsed.value.array.items;
    if (outer.len != expected_len) return error.InvalidAlignedIpaJson;

    const out = try allocator.alloc([z_infer.panini_common.MAX_ALIGNED_PHONEMES]?z_infer.panini_common.AlignedIpa, expected_len);
    errdefer allocator.free(out);

    for (outer, 0..) |pos_val, i| {
        if (pos_val != .array) return error.InvalidAlignedIpaJson;
        const pairs = pos_val.array.items;
        if (pairs.len > z_infer.panini_common.MAX_ALIGNED_PHONEMES) return error.InvalidAlignedIpaJson;

        var slot: [z_infer.panini_common.MAX_ALIGNED_PHONEMES]?z_infer.panini_common.AlignedIpa = .{ null, null };
        for (pairs, 0..) |pair_val, j| {
            if (pair_val != .array) return error.InvalidAlignedIpaJson;
            const elems = pair_val.array.items;
            if (elems.len != 2) return error.InvalidAlignedIpaJson;

            if (elems[0] != .integer or elems[1] != .integer) return error.InvalidAlignedIpaJson;
            const ph = elems[0].integer;
            const co = elems[1].integer;
            if (ph < 0 or ph >= z_infer.panini_common.IPA_COUNT) return error.InvalidAlignedIpaJson;
            if (co < 0 or co >= z_infer.panini_common.COARSE_COUNT) return error.InvalidAlignedIpaJson;

            slot[j] = .{
                .phoneme_id = @intCast(ph),
                .coarse_id = @intCast(co),
            };
        }
        out[i] = slot;
    }

    return out;
}

pub const PaniniMorphCliArgs = struct {
    model_path: []const u8,
    slp1_word: ?[]const u8 = null,
    aligned_ipa_json: ?[]const u8 = null,
    ipa_ids_csv: ?[]const u8 = null,
    beam_size: usize = 4,
    max_len: usize = 48,
    use_gpu: bool = false,
    ref_f32: bool = false,
};

pub fn parsePaniniMorphArgs(args: []const []const u8) PaniniCliParseError!PaniniMorphCliArgs {
    var model_path: ?[]const u8 = null;
    var slp1_word: ?[]const u8 = null;
    var aligned_ipa_json: ?[]const u8 = null;
    var ipa_ids_csv: ?[]const u8 = null;
    var beam_size: usize = 4;
    var max_len: usize = 48;
    var use_gpu = false;
    var ref_f32 = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return error.DisplayHelp;
        } else if (std.mem.eql(u8, arg, "--gpu")) {
            use_gpu = true;
        } else if (std.mem.eql(u8, arg, "--ref-f32")) {
            ref_f32 = true;
        } else if (try parseCliFlagValue(args, &i, "--model")) |val| {
            if (val.len == 0) return error.MissingCliValue;
            model_path = val;
        } else if (try parseCliFlagValue(args, &i, "--slp1")) |val| {
            slp1_word = val;
        } else if (try parseCliFlagValue(args, &i, "--aligned-ipa-json")) |val| {
            if (val.len == 0) return error.MissingCliValue;
            aligned_ipa_json = val;
        } else if (try parseCliFlagValue(args, &i, "--ipa-ids")) |val| {
            if (val.len == 0) return error.InvalidCliValue;
            ipa_ids_csv = val;
        } else if (try parseCliFlagValue(args, &i, "--beam-size")) |val| {
            const parsed = std.fmt.parseInt(usize, val, 10) catch return error.InvalidCliValue;
            if (parsed < 1 or parsed > z_infer.panini_morph.MAX_BEAM_SIZE) return error.InvalidCliValue;
            beam_size = parsed;
        } else if (try parseCliFlagValue(args, &i, "--max-len")) |val| {
            const parsed = std.fmt.parseInt(usize, val, 10) catch return error.InvalidCliValue;
            if (parsed < 1 or parsed > 63) return error.InvalidCliValue;
            max_len = parsed;
        } else {
            return error.UnknownCliArgument;
        }
    }

    const mp = model_path orelse return error.MissingCliValue;
    const has_slp1 = slp1_word != null;
    const has_ipa = ipa_ids_csv != null;
    if (has_slp1 == has_ipa) return error.ConflictingCliArguments;
    if (aligned_ipa_json != null and !has_slp1) return error.ConflictingCliArguments;

    return .{
        .model_path = mp,
        .slp1_word = slp1_word,
        .aligned_ipa_json = aligned_ipa_json,
        .ipa_ids_csv = ipa_ids_csv,
        .beam_size = beam_size,
        .max_len = max_len,
        .use_gpu = use_gpu,
        .ref_f32 = ref_f32,
    };
}

pub const PaniniPhonCliArgs = struct {
    model_path: []const u8,
    slp1_word: ?[]const u8 = null,
    aligned_ipa_json: ?[]const u8 = null,
    ipa_ids_csv: ?[]const u8 = null,
    index_dir: ?[]const u8 = null,
    dtype: z_infer.vector_index.NpyDtype = .i8,
    allow_cross_modal: bool = false,
    top_k: usize = 10,
    threads: usize = 4,
    use_gpu: bool = false,
    ref_f32: bool = false,
};

pub fn parsePaniniPhonArgs(args: []const []const u8) PaniniCliParseError!PaniniPhonCliArgs {
    var model_path: ?[]const u8 = null;
    var slp1_word: ?[]const u8 = null;
    var aligned_ipa_json: ?[]const u8 = null;
    var ipa_ids_csv: ?[]const u8 = null;
    var index_dir: ?[]const u8 = null;
    var dtype: z_infer.vector_index.NpyDtype = .i8;
    var allow_cross_modal = false;
    var top_k: usize = 10;
    var threads: usize = 4;
    var use_gpu = false;
    var ref_f32 = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return error.DisplayHelp;
        } else if (std.mem.eql(u8, arg, "--allow-cross-modal")) {
            allow_cross_modal = true;
        } else if (std.mem.eql(u8, arg, "--gpu")) {
            use_gpu = true;
        } else if (std.mem.eql(u8, arg, "--ref-f32")) {
            ref_f32 = true;
        } else if (try parseCliFlagValue(args, &i, "--model")) |val| {
            if (val.len == 0) return error.MissingCliValue;
            model_path = val;
        } else if (try parseCliFlagValue(args, &i, "--slp1")) |val| {
            slp1_word = val;
        } else if (try parseCliFlagValue(args, &i, "--aligned-ipa-json")) |val| {
            if (val.len == 0) return error.MissingCliValue;
            aligned_ipa_json = val;
        } else if (try parseCliFlagValue(args, &i, "--ipa-ids")) |val| {
            if (val.len == 0) return error.InvalidCliValue;
            ipa_ids_csv = val;
        } else if (try parseCliFlagValue(args, &i, "--index-dir")) |val| {
            if (val.len == 0) return error.MissingCliValue;
            index_dir = val;
        } else if (try parseCliFlagValue(args, &i, "--dtype")) |val| {
            if (std.mem.eql(u8, val, "i8")) {
                dtype = .i8;
            } else if (std.mem.eql(u8, val, "f16")) {
                dtype = .f16;
            } else {
                return error.InvalidCliValue;
            }
        } else if (try parseCliFlagValue(args, &i, "--top-k")) |val| {
            const parsed = std.fmt.parseInt(usize, val, 10) catch return error.InvalidCliValue;
            if (parsed == 0) return error.InvalidCliValue;
            top_k = parsed;
        } else if (try parseCliFlagValue(args, &i, "--threads")) |val| {
            const parsed = std.fmt.parseInt(usize, val, 10) catch return error.InvalidCliValue;
            if (parsed == 0) return error.InvalidCliValue;
            threads = parsed;
        } else {
            return error.UnknownCliArgument;
        }
    }

    const mp = model_path orelse return error.MissingCliValue;
    const has_slp1 = slp1_word != null;
    const has_ipa = ipa_ids_csv != null;
    if (has_slp1 == has_ipa) return error.ConflictingCliArguments;
    if (aligned_ipa_json != null and !has_slp1) return error.ConflictingCliArguments;

    return .{
        .model_path = mp,
        .slp1_word = slp1_word,
        .aligned_ipa_json = aligned_ipa_json,
        .ipa_ids_csv = ipa_ids_csv,
        .index_dir = index_dir,
        .dtype = dtype,
        .allow_cross_modal = allow_cross_modal,
        .top_k = top_k,
        .threads = threads,
        .use_gpu = use_gpu,
        .ref_f32 = ref_f32,
    };
}

pub const PaniniCtxCliArgs = struct {
    model_path: []const u8,
    candidates_json: []const u8,
    mask_pos: ?usize = null,
    use_gpu: bool = false,
    ref_f32: bool = false,
};

pub fn parsePaniniCtxArgs(args: []const []const u8) PaniniCliParseError!PaniniCtxCliArgs {
    var model_path: ?[]const u8 = null;
    var candidates_json: ?[]const u8 = null;
    var mask_pos: ?usize = null;
    var use_gpu = false;
    var ref_f32 = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return error.DisplayHelp;
        } else if (std.mem.eql(u8, arg, "--gpu")) {
            use_gpu = true;
        } else if (std.mem.eql(u8, arg, "--ref-f32")) {
            ref_f32 = true;
        } else if (try parseCliFlagValue(args, &i, "--model")) |val| {
            if (val.len == 0) return error.MissingCliValue;
            model_path = val;
        } else if (try parseCliFlagValue(args, &i, "--candidates-json")) |val| {
            if (val.len == 0) return error.MissingCliValue;
            candidates_json = val;
        } else if (try parseCliFlagValue(args, &i, "--mask-pos")) |val| {
            mask_pos = std.fmt.parseInt(usize, val, 10) catch return error.InvalidCliValue;
        } else {
            return error.UnknownCliArgument;
        }
    }

    const mp = model_path orelse return error.MissingCliValue;
    const cj = candidates_json orelse return error.MissingCliValue;

    return .{
        .model_path = mp,
        .candidates_json = cj,
        .mask_pos = mask_pos,
        .use_gpu = use_gpu,
        .ref_f32 = ref_f32,
    };
}

pub const PaniniSandhiCliArgs = struct {
    model_path: []const u8,
    surface: ?[]const u8 = null,
    batch: bool = false,
    use_gpu: bool = true,
    ref_f32: bool = false,
};

pub fn parsePaniniSandhiArgs(args: []const []const u8) PaniniCliParseError!PaniniSandhiCliArgs {
    var model_path: ?[]const u8 = null;
    var surface: ?[]const u8 = null;
    var batch = false;
    var use_gpu = true;
    var ref_f32 = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return error.DisplayHelp;
        } else if (std.mem.eql(u8, arg, "--batch")) {
            batch = true;
        } else if (std.mem.eql(u8, arg, "--cpu")) {
            use_gpu = false;
        } else if (std.mem.eql(u8, arg, "--gpu")) {
            use_gpu = true;
        } else if (std.mem.eql(u8, arg, "--ref-f32")) {
            ref_f32 = true;
        } else if (try parseCliFlagValue(args, &i, "--model")) |val| {
            if (val.len == 0) return error.MissingCliValue;
            model_path = val;
        } else if (try parseCliFlagValue(args, &i, "--surface")) |val| {
            if (val.len == 0) return error.InvalidCliValue;
            surface = val;
        } else {
            return error.UnknownCliArgument;
        }
    }

    const mp = model_path orelse return error.MissingCliValue;
    return .{
        .model_path = mp,
        .surface = surface,
        .batch = batch,
        .use_gpu = use_gpu,
        .ref_f32 = ref_f32,
    };
}

fn runPaniniMorph(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !u8 {
    const opts = parsePaniniMorphArgs(args) catch |err| switch (err) {
        error.DisplayHelp => {
            try stdout.writeAll(panini_usage);
            return 0;
        },
        else => {
            try stderr.print("Invalid arguments for panini morph: {s}\n{s}", .{ @errorName(err), panini_usage });
            return 2;
        },
    };

    var ipa_ids_owned: ?[]u8 = null;
    defer if (ipa_ids_owned) |ids| allocator.free(ids);

    var aligned_owned: ?[][z_infer.panini_common.MAX_ALIGNED_PHONEMES]?z_infer.panini_common.AlignedIpa = null;
    defer if (aligned_owned) |al| allocator.free(al);

    if (opts.ipa_ids_csv) |csv| {
        ipa_ids_owned = parseIpaIdsCsv(allocator, csv) catch |err| {
            try stderr.print("Invalid --ipa-ids value: {s}\n", .{@errorName(err)});
            return 2;
        };
    } else if (opts.aligned_ipa_json) |json_path| {
        const raw = std.Io.Dir.cwd().readFileAlloc(io, json_path, allocator, .limited(1024 * 1024)) catch |err| {
            try stderr.print("Failed to read --aligned-ipa-json ({s}): {s}\n", .{ json_path, @errorName(err) });
            return 2;
        };
        defer allocator.free(raw);
        aligned_owned = parseAlignedIpaJson(allocator, raw, opts.slp1_word.?.len) catch |err| {
            try stderr.print("Invalid --aligned-ipa-json ({s}): {s}\n", .{ json_path, @errorName(err) });
            return 2;
        };
    }

    var model = z_infer.panini_morph.PaniniMorphModel.init(allocator, io, opts.model_path) catch |err| {
        const err_code: []const u8 = switch (err) {
            error.SchemaHashMismatch => "schema_hash_mismatch",
            error.SchemaVersionMismatch => "schema_version_mismatch",
            error.UnsupportedArchitecture => "unsupported_architecture",
            else => "model_load_failed",
        };
        try writePaniniErrorEnvelope(stdout, kSchemaMorphInfer, err_code, @errorName(err));
        return 1;
    };
    defer model.deinit();

    const infer_opts = z_infer.panini_morph.InferOptions{
        .beam_size = opts.beam_size,
        .max_len = opts.max_len,
        .ref_f32 = opts.ref_f32,
        .use_gpu = opts.use_gpu,
    };

    var res = if (opts.slp1_word) |word|
        model.inferSlp1(allocator, word, aligned_owned, infer_opts) catch |err| {
            try writePaniniErrorEnvelope(stdout, kSchemaMorphInfer, "infer_error", @errorName(err));
            return 1;
        }
    else
        model.inferIpa(allocator, ipa_ids_owned.?, infer_opts) catch |err| {
            try writePaniniErrorEnvelope(stdout, kSchemaMorphInfer, "infer_error", @errorName(err));
            return 1;
        };
    defer res.deinit(allocator);

    const LemmaOut = struct {
        lemma: []const u8,
        log_prob: f32,
    };
    const lemmas = try allocator.alloc(LemmaOut, res.beams.len);
    defer allocator.free(lemmas);
    for (res.beams, 0..) |b, idx| {
        lemmas[idx] = .{ .lemma = b.lemma, .log_prob = b.log_prob };
    }

    var op_argmax_u16: [z_infer.panini_common.NUM_SLOTS]u16 = undefined;
    var op_logits_const: [z_infer.panini_common.NUM_SLOTS][]const f32 = undefined;
    for (0..z_infer.panini_common.NUM_SLOTS) |s| {
        op_argmax_u16[s] = res.op_argmax[s];
        op_logits_const[s] = res.op_logits[s];
    }

    const op_tag = if (res.op_argmax[0] < z_infer.panini_common.OP_TAG_NAMES.len)
        z_infer.panini_common.OP_TAG_NAMES[res.op_argmax[0]]
    else
        "unknown";

    const MorphPayload = struct {
        schema_version: []const u8 = kSchemaMorphInfer,
        status: []const u8 = "ok",
        mode: []const u8,
        input: []const u8,
        file_type: u32,
        ref_f32: bool,
        use_gpu: bool,
        beam_size: usize,
        elapsed_ms: f64,
        lemmas: []const LemmaOut,
        op_argmax: [z_infer.panini_common.NUM_SLOTS]u16,
        op_tag: []const u8,
        op_logits: [z_infer.panini_common.NUM_SLOTS][]const f32,
    };

    const payload = MorphPayload{
        .mode = if (opts.slp1_word != null) "slp1" else "ipa",
        .input = opts.slp1_word orelse opts.ipa_ids_csv.?,
        .file_type = model.fileType(),
        .ref_f32 = opts.ref_f32,
        .use_gpu = opts.use_gpu,
        .beam_size = opts.beam_size,
        .elapsed_ms = @as(f64, @floatFromInt(res.elapsed_ns)) / 1_000_000.0,
        .lemmas = lemmas,
        .op_argmax = op_argmax_u16,
        .op_tag = op_tag,
        .op_logits = op_logits_const,
    };
    try stdout.print("{f}\n", .{std.json.fmt(payload, .{})});
    return 0;
}

fn runPaniniPhon(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !u8 {
    const opts = parsePaniniPhonArgs(args) catch |err| switch (err) {
        error.DisplayHelp => {
            try stdout.writeAll(panini_usage);
            return 0;
        },
        else => {
            try stderr.print("Invalid arguments for panini phon: {s}\n{s}", .{ @errorName(err), panini_usage });
            return 2;
        },
    };

    var ipa_ids_owned: ?[]u8 = null;
    defer if (ipa_ids_owned) |ids| allocator.free(ids);

    var aligned_owned: ?[][z_infer.panini_common.MAX_ALIGNED_PHONEMES]?z_infer.panini_common.AlignedIpa = null;
    defer if (aligned_owned) |al| allocator.free(al);

    if (opts.ipa_ids_csv) |csv| {
        ipa_ids_owned = parseIpaIdsCsv(allocator, csv) catch |err| {
            try stderr.print("Invalid --ipa-ids value: {s}\n", .{@errorName(err)});
            return 2;
        };
    } else if (opts.aligned_ipa_json) |json_path| {
        const raw = std.Io.Dir.cwd().readFileAlloc(io, json_path, allocator, .limited(1024 * 1024)) catch |err| {
            try stderr.print("Failed to read --aligned-ipa-json ({s}): {s}\n", .{ json_path, @errorName(err) });
            return 2;
        };
        defer allocator.free(raw);
        aligned_owned = parseAlignedIpaJson(allocator, raw, opts.slp1_word.?.len) catch |err| {
            try stderr.print("Invalid --aligned-ipa-json ({s}): {s}\n", .{ json_path, @errorName(err) });
            return 2;
        };
    }

    const query_mode: z_infer.vector_index.PhonEmbedMode = if (opts.ipa_ids_csv != null) .ipa else .slp1;
    const mode_label: []const u8 = if (query_mode == .ipa) "ipa" else "slp1";
    const err_schema: []const u8 = if (opts.index_dir != null) kSchemaPhonSearch else kSchemaPhonEmbed;

    // Validate index meta.json and cross-modal policy BEFORE loading model/index
    var index_meta: ?z_infer.vector_index.PhonIndexMeta = null;
    if (opts.index_dir) |dir_path| {
        const meta = z_infer.vector_index.loadPhonIndexMeta(
            allocator,
            io,
            dir_path,
            z_infer.panini_common.EXPECTED_SCHEMA_SHA256,
        ) catch |err| {
            const err_code: []const u8 = switch (err) {
                error.SchemaMismatch => "schema_mismatch",
                error.InvalidMetaJson => "invalid_meta_json",
                error.InvalidScale => "invalid_scale",
                error.UnsupportedIndexDtype => "unsupported_index_dtype",
                else => "meta_load_failed",
            };
            try writePaniniErrorEnvelope(stdout, kSchemaPhonSearch, err_code, @errorName(err));
            return 1;
        };

        const dtype_available = switch (opts.dtype) {
            .i8 => meta.has_i8,
            .f16 => meta.has_f16,
        };
        if (!dtype_available) {
            try writePaniniErrorEnvelope(
                stdout,
                kSchemaPhonSearch,
                "unsupported_index_dtype",
                "requested --dtype is not listed in meta.json available_dtypes",
            );
            return 1;
        }

        if (query_mode != meta.embed_mode and !opts.allow_cross_modal) {
            try stderr.print(
                "Cross-modal search rejected: query mode '{s}' does not match index embed_mode '{s}' (pass --allow-cross-modal to override)\n",
                .{ mode_label, @tagName(meta.embed_mode) },
            );
            return 2;
        }

        index_meta = meta;
    }

    var model = z_infer.panini_phon.PaniniPhonModel.init(allocator, io, opts.model_path) catch |err| {
        const err_code: []const u8 = switch (err) {
            error.SchemaHashMismatch => "schema_hash_mismatch",
            error.SchemaVersionMismatch => "schema_version_mismatch",
            error.UnsupportedArchitecture => "unsupported_architecture",
            error.UnsupportedEmbedDim => "unsupported_embed_dim",
            else => "model_load_failed",
        };
        try writePaniniErrorEnvelope(stdout, err_schema, err_code, @errorName(err));
        return 1;
    };
    defer model.deinit();

    const embed_opts = z_infer.panini_phon.EmbedOptions{
        .ref_f32 = opts.ref_f32,
        .use_gpu = opts.use_gpu,
    };

    if (opts.index_dir == null) {
        var embed_res = if (opts.slp1_word) |word|
            model.embedSlp1(allocator, word, aligned_owned, embed_opts) catch |err| {
                try writePaniniErrorEnvelope(stdout, kSchemaPhonEmbed, "embed_error", @errorName(err));
                return 1;
            }
        else
            model.embedIpa(allocator, ipa_ids_owned.?, embed_opts) catch |err| {
                try writePaniniErrorEnvelope(stdout, kSchemaPhonEmbed, "embed_error", @errorName(err));
                return 1;
            };
        defer embed_res.deinit(allocator);

        const EmbedPayload = struct {
            schema_version: []const u8 = kSchemaPhonEmbed,
            status: []const u8 = "ok",
            mode: []const u8,
            dims: usize,
            file_type: u32,
            ref_f32: bool,
            use_gpu: bool,
            elapsed_ms: f64,
            vector: []const f32,
        };
        const payload = EmbedPayload{
            .mode = mode_label,
            .dims = model.embedDim(),
            .file_type = model.fileType(),
            .ref_f32 = opts.ref_f32,
            .use_gpu = opts.use_gpu,
            .elapsed_ms = @as(f64, @floatFromInt(embed_res.elapsed_ns)) / 1_000_000.0,
            .vector = embed_res.vector,
        };
        try stdout.print("{f}\n", .{std.json.fmt(payload, .{})});
        return 0;
    }

    // Search mode (`--index-dir` set)
    const dir_path = opts.index_dir.?;
    const meta = index_meta.?;

    var fname_buf: [64]u8 = undefined;
    const fname = z_infer.vector_index.phonIndexNpyFilename(meta.dims, opts.dtype, &fname_buf) catch |err| {
        try writePaniniErrorEnvelope(stdout, kSchemaPhonSearch, "index_load_failed", @errorName(err));
        return 1;
    };
    const npy_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, fname });
    defer allocator.free(npy_path);

    var index = z_infer.vector_index.MappedVectorIndex.open(io, npy_path, meta.i8_scale) catch |err| {
        try writePaniniErrorEnvelope(stdout, kSchemaPhonSearch, "index_load_failed", @errorName(err));
        return 1;
    };
    defer index.deinit(io);

    if (index.dims != meta.dims or index.rows != meta.rows or index.dtype != opts.dtype or index.dims != model.embedDim()) {
        try writePaniniErrorEnvelope(
            stdout,
            kSchemaPhonSearch,
            "index_mismatch",
            "npy dims/rows/dtype does not match meta.json, --dtype, or model embed_dim",
        );
        return 1;
    }

    const t_e0 = std.Io.Timestamp.now(io, .awake);
    var embed_res = if (opts.slp1_word) |word|
        model.embedSlp1(allocator, word, aligned_owned, embed_opts) catch |err| {
            try writePaniniErrorEnvelope(stdout, kSchemaPhonSearch, "embed_error", @errorName(err));
            return 1;
        }
    else
        model.embedIpa(allocator, ipa_ids_owned.?, embed_opts) catch |err| {
            try writePaniniErrorEnvelope(stdout, kSchemaPhonSearch, "embed_error", @errorName(err));
            return 1;
        };
    defer embed_res.deinit(allocator);
    const t_e1 = std.Io.Timestamp.now(io, .awake);

    const hits = if (index.dims == 128) blk: {
        const q_ptr: *const [128]f32 = @ptrCast(embed_res.vector.ptr);
        break :blk index.searchTopK128(allocator, q_ptr, opts.top_k, opts.threads) catch |err| {
            try writePaniniErrorEnvelope(stdout, kSchemaPhonSearch, "search_failed", @errorName(err));
            return 1;
        };
    } else blk: {
        const q_ptr: *const [256]f32 = @ptrCast(embed_res.vector.ptr);
        break :blk index.searchTopK256(allocator, q_ptr, opts.top_k, opts.threads) catch |err| {
            try writePaniniErrorEnvelope(stdout, kSchemaPhonSearch, "search_failed", @errorName(err));
            return 1;
        };
    };
    defer allocator.free(hits);
    const t_s1 = std.Io.Timestamp.now(io, .awake);

    const ids_path = try std.fmt.allocPrint(allocator, "{s}/ids.jsonl", .{dir_path});
    defer allocator.free(ids_path);

    const resolved = z_infer.vector_index.resolveHitsFromIdsJsonl(io, allocator, ids_path, hits) catch |err| {
        try writePaniniErrorEnvelope(stdout, kSchemaPhonSearch, "ids_load_failed", @errorName(err));
        return 1;
    };
    defer {
        for (resolved) |*r| r.deinit(allocator);
        allocator.free(resolved);
    }

    for (resolved) |r| {
        if (r.key_slp1.len == 0 or r.key_iast.len == 0) {
            try writePaniniErrorEnvelope(
                stdout,
                kSchemaPhonSearch,
                "ids_unresolved_hit",
                "ids.jsonl missing or empty key_slp1/key_iast for matched row",
            );
            return 1;
        }
    }

    const HitOut = struct {
        row: usize,
        score: f32,
        entry_id: u64,
        key_slp1: []const u8,
        key_iast: []const u8,
    };
    const json_hits = try allocator.alloc(HitOut, resolved.len);
    defer allocator.free(json_hits);
    for (resolved, 0..) |r, idx| {
        json_hits[idx] = .{
            .row = r.row,
            .score = r.score,
            .entry_id = r.entry_id,
            .key_slp1 = r.key_slp1,
            .key_iast = r.key_iast,
        };
    }

    const e_ns = t_e0.durationTo(t_e1).toNanoseconds();
    const s_ns = t_e1.durationTo(t_s1).toNanoseconds();
    const embed_ms: f64 = if (e_ns > 0) @as(f64, @floatFromInt(e_ns)) / 1_000_000.0 else 0.0;
    const search_ms: f64 = if (s_ns > 0) @as(f64, @floatFromInt(s_ns)) / 1_000_000.0 else 0.0;

    const SearchPayload = struct {
        schema_version: []const u8 = kSchemaPhonSearch,
        status: []const u8 = "ok",
        mode: []const u8,
        dims: usize,
        dtype: []const u8,
        rows: usize,
        embed_ms: f64,
        search_ms: f64,
        hits: []const HitOut,
    };
    const payload = SearchPayload{
        .mode = mode_label,
        .dims = index.dims,
        .dtype = if (opts.dtype == .i8) "i8" else "f16",
        .rows = index.rows,
        .embed_ms = embed_ms,
        .search_ms = search_ms,
        .hits = json_hits,
    };
    try stdout.print("{f}\n", .{std.json.fmt(payload, .{})});
    return 0;
}

fn runPaniniCtx(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !u8 {
    const opts = parsePaniniCtxArgs(args) catch |err| switch (err) {
        error.DisplayHelp => {
            try stdout.writeAll(panini_usage);
            return 0;
        },
        else => {
            try stderr.print("Invalid arguments for panini ctx: {s}\n{s}", .{ @errorName(err), panini_usage });
            return 2;
        },
    };

    var model = z_infer.panini_ctx.PaniniCtxModel.init(allocator, io, opts.model_path) catch |err| {
        const err_code: []const u8 = switch (err) {
            error.SchemaHashMismatch => "schema_hash_mismatch",
            error.SchemaVersionMismatch => "schema_version_mismatch",
            error.UnsupportedArchitecture => "unsupported_architecture",
            else => "model_load_failed",
        };
        try writePaniniErrorEnvelope(stdout, kSchemaCtxRank, err_code, @errorName(err));
        return 1;
    };
    defer model.deinit();

    const raw = std.Io.Dir.cwd().readFileAlloc(io, opts.candidates_json, allocator, .limited(16 * 1024 * 1024)) catch |err| {
        try writePaniniErrorEnvelope(stdout, kSchemaCtxRank, @errorName(err), "failed to read --candidates-json file");
        return 1;
    };
    defer allocator.free(raw);

    const JsonCand = struct {
        lemma: []const u8,
        op_slots: [z_infer.panini_ctx.NUM_SLOTS]u8,
    };
    const JsonPos = struct {
        pos: usize,
        candidates: []const JsonCand,
    };
    const CandidatesJsonDoc = struct {
        verse_words: []const []const u8,
        positions: []const JsonPos,
    };

    var parsed = std.json.parseFromSlice(CandidatesJsonDoc, allocator, raw, .{ .ignore_unknown_fields = true }) catch |err| {
        try writePaniniErrorEnvelope(stdout, kSchemaCtxRank, @errorName(err), "failed to parse --candidates-json");
        return 1;
    };
    defer parsed.deinit();
    const doc = parsed.value;

    if (doc.verse_words.len == 0) {
        try writePaniniErrorEnvelope(stdout, kSchemaCtxRank, "InvalidInput", "verse_words must not be empty");
        return 1;
    }

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const queries = try aa.alloc(z_infer.panini_ctx.PositionQuery, doc.positions.len);
    for (doc.positions, 0..) |jp, idx| {
        if (jp.pos >= doc.verse_words.len) {
            try writePaniniErrorEnvelope(stdout, kSchemaCtxRank, "InvalidInput", "position index out of range for verse_words");
            return 1;
        }
        const cands = try aa.alloc(z_infer.panini_ctx.CandidateInput, jp.candidates.len);
        for (jp.candidates, 0..) |jc, ci| {
            cands[ci] = .{ .lemma = jc.lemma, .op_slots = jc.op_slots };
        }
        queries[idx] = .{
            .pos = jp.pos,
            .candidates = cands,
        };
    }

    const rank_results = model.rankVerse(allocator, doc.verse_words, queries, .{
        .ref_f32 = opts.ref_f32,
        .use_gpu = opts.use_gpu,
        .mask_pos = opts.mask_pos,
    }) catch |err| {
        try writePaniniErrorEnvelope(stdout, kSchemaCtxRank, @errorName(err), "ctx ranking failed");
        return 1;
    };
    defer {
        for (rank_results) |*r| r.deinit(allocator);
        if (rank_results.len > 0) allocator.free(rank_results);
    }

    const RankedCandidateOut = struct {
        lemma: []const u8,
        op_slots: [z_infer.panini_ctx.NUM_SLOTS]u16,
        logit: f32,
        prob: f32,
    };
    const PositionOut = struct {
        pos: usize,
        word: []const u8,
        best_idx: ?usize = null,
        candidates: []const RankedCandidateOut,
    };
    const CtxRankPayload = struct {
        schema_version: []const u8 = kSchemaCtxRank,
        status: []const u8 = "ok",
        mode: []const u8 = "candidates_json",
        file_type: u32,
        ref_f32: bool,
        use_gpu: bool,
        verse_words: []const []const u8,
        positions: []const PositionOut,
    };

    const out_positions = try aa.alloc(PositionOut, doc.positions.len);
    for (doc.positions, 0..) |jp, idx| {
        const res = rank_results[idx];
        const out_cands = try aa.alloc(RankedCandidateOut, jp.candidates.len);
        for (jp.candidates, 0..) |jc, ci| {
            var slots_u16: [z_infer.panini_ctx.NUM_SLOTS]u16 = undefined;
            for (jc.op_slots, 0..) |v, s| slots_u16[s] = v;
            out_cands[ci] = .{
                .lemma = jc.lemma,
                .op_slots = slots_u16,
                .logit = res.logits[ci],
                .prob = res.probs[ci],
            };
        }
        out_positions[idx] = .{
            .pos = jp.pos,
            .word = doc.verse_words[jp.pos],
            .best_idx = if (jp.candidates.len > 0) res.best_idx else null,
            .candidates = out_cands,
        };
    }

    const payload = CtxRankPayload{
        .file_type = model.fileType(),
        .ref_f32 = opts.ref_f32,
        .use_gpu = opts.use_gpu,
        .verse_words = doc.verse_words,
        .positions = out_positions,
    };
    try stdout.print("{f}\n", .{std.json.fmt(payload, .{})});
    return 0;
}

fn emitSandhiBatchJsonl(
    allocator: std.mem.Allocator,
    model: *const z_infer.panini_sandhi.PaniniSandhiModel,
    surfaces: []const []const u8,
    infer_opts: z_infer.panini_sandhi.InferOptions,
    stdout: *std.Io.Writer,
) !void {
    if (surfaces.len == 0) return;

    const logits_batch = try model.predictLogitsBatch(allocator, surfaces, infer_opts);
    defer {
        for (logits_batch) |row| allocator.free(row);
        allocator.free(logits_batch);
    }

    const BoundaryOut = struct {
        pos: usize,
        class: u8,
        prob: f32,
    };
    const SandhiLineOut = struct {
        surface: []const u8,
        boundaries: []const BoundaryOut,
    };

    const num_classes = model.config.num_classes;
    var prob_buf: [64]f32 = undefined;
    var boundaries: std.ArrayList(BoundaryOut) = .empty;
    defer boundaries.deinit(allocator);

    for (surfaces, 0..) |s, si| {
        boundaries.clearRetainingCapacity();
        const logits = logits_batch[si];
        for (0..s.len) |pos| {
            const p = prob_buf[0..num_classes];
            @memcpy(p, logits[pos * num_classes ..][0..num_classes]);
            z_infer.panini_common.softmaxInPlace(p);
            const cls = z_infer.panini_common.argmaxU8(p);
            if (cls != 0) {
                try boundaries.append(allocator, .{
                    .pos = pos,
                    .class = cls,
                    .prob = p[cls],
                });
            }
        }
        const line = SandhiLineOut{
            .surface = s,
            .boundaries = boundaries.items,
        };
        try stdout.print("{f}\n", .{std.json.fmt(line, .{})});
    }
}

fn runPaniniSandhi(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !u8 {
    const opts = parsePaniniSandhiArgs(args) catch |err| switch (err) {
        error.DisplayHelp => {
            try stdout.writeAll(panini_usage);
            return 0;
        },
        else => {
            try stderr.print("Invalid arguments for panini sandhi: {s}\n{s}", .{ @errorName(err), panini_usage });
            return 2;
        },
    };

    var model = z_infer.panini_sandhi.PaniniSandhiModel.init(allocator, io, opts.model_path) catch |err| {
        const err_code: []const u8 = switch (err) {
            error.SchemaVersionMismatch => "schema_version_mismatch",
            error.UnsupportedArchitecture => "unsupported_architecture",
            else => "model_load_failed",
        };
        try writePaniniErrorEnvelope(stdout, kSchemaSandhiSplit, err_code, @errorName(err));
        return 1;
    };
    defer model.deinit();

    const infer_opts = z_infer.panini_sandhi.InferOptions{
        .ref_f32 = opts.ref_f32,
        .use_gpu = opts.use_gpu,
    };

    if (opts.surface) |surf| {
        emitSandhiBatchJsonl(allocator, &model, &.{surf}, infer_opts, stdout) catch |err| {
            try writePaniniErrorEnvelope(stdout, kSchemaSandhiSplit, "infer_error", @errorName(err));
            return 1;
        };
        return 0;
    }

    // Batch mode: read 1 SLP1 surface per line from stdin, batching up to 256 surfaces per GPU call.
    var stdin_buf: [16384]u8 = undefined;
    var stdin_reader = std.Io.File.stdin().reader(io, &stdin_buf);
    const reader = &stdin_reader.interface;

    var batch: std.ArrayList([]u8) = .empty;
    defer {
        for (batch.items) |s| allocator.free(s);
        batch.deinit(allocator);
    }

    while (true) {
        const maybe_line = reader.takeDelimiter('\n') catch |err| {
            try writePaniniErrorEnvelope(stdout, kSchemaSandhiSplit, "stdin_read_error", @errorName(err));
            return 1;
        };
        if (maybe_line) |raw_line| {
            const trimmed = std.mem.trim(u8, raw_line, " \t\r\n");
            if (trimmed.len == 0) continue;
            try batch.append(allocator, try allocator.dupe(u8, trimmed));
            if (batch.items.len >= z_infer.panini_sandhi.MAX_BATCH_SIZE) {
                emitSandhiBatchJsonl(allocator, &model, batch.items, infer_opts, stdout) catch |err| {
                    try writePaniniErrorEnvelope(stdout, kSchemaSandhiSplit, "infer_error", @errorName(err));
                    return 1;
                };
                for (batch.items) |s| allocator.free(s);
                batch.clearRetainingCapacity();
            }
        } else {
            break;
        }
    }

    if (batch.items.len > 0) {
        emitSandhiBatchJsonl(allocator, &model, batch.items, infer_opts, stdout) catch |err| {
            try writePaniniErrorEnvelope(stdout, kSchemaSandhiSplit, "infer_error", @errorName(err));
            return 1;
        };
    }
    return 0;
}

fn cmdPanini(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    if (args.len == 0) {
        try stderr.print("Missing panini subcommand (expected morph, phon, ctx, or sandhi)\n{s}", .{panini_usage});
        try stderr.flush();
        std.process.exit(2);
    }
    const subcmd = args[0];
    if (std.mem.eql(u8, subcmd, "--help") or std.mem.eql(u8, subcmd, "-h")) {
        try stdout.writeAll(panini_usage);
        try stdout.flush();
        return;
    }

    const rc: u8 = if (std.mem.eql(u8, subcmd, "morph"))
        try runPaniniMorph(allocator, io, args[1..], stdout, stderr)
    else if (std.mem.eql(u8, subcmd, "phon"))
        try runPaniniPhon(allocator, io, args[1..], stdout, stderr)
    else if (std.mem.eql(u8, subcmd, "ctx"))
        try runPaniniCtx(allocator, io, args[1..], stdout, stderr)
    else if (std.mem.eql(u8, subcmd, "sandhi"))
        try runPaniniSandhi(allocator, io, args[1..], stdout, stderr)
    else blk: {
        try stderr.print("Unknown panini subcommand: {s}\n{s}", .{ subcmd, panini_usage });
        break :blk 2;
    };

    try stdout.flush();
    try stderr.flush();
    if (rc != 0) std.process.exit(rc);
}

// ============================================================================
// Unit Tests — Panini CLI Parsers & End-to-End Fail-Closed Contracts (W17-E)
// ============================================================================

test "W17-E Panini: parseIpaIdsCsv valid and fail-closed inputs" {
    const allocator = std.testing.allocator;

    const ok = try parseIpaIdsCsv(allocator, "0, 12, 61");
    defer allocator.free(ok);
    try std.testing.expectEqualSlices(u8, &.{ 0, 12, 61 }, ok);

    const single = try parseIpaIdsCsv(allocator, "5");
    defer allocator.free(single);
    try std.testing.expectEqualSlices(u8, &.{5}, single);

    // Fail-closed: empty, OOB 62, negative, garbage, empty parts
    try std.testing.expectError(error.InvalidCliValue, parseIpaIdsCsv(allocator, ""));
    try std.testing.expectError(error.InvalidCliValue, parseIpaIdsCsv(allocator, "0,62"));
    try std.testing.expectError(error.InvalidCliValue, parseIpaIdsCsv(allocator, "-1"));
    try std.testing.expectError(error.InvalidCliValue, parseIpaIdsCsv(allocator, "1,-5,2"));
    try std.testing.expectError(error.InvalidCliValue, parseIpaIdsCsv(allocator, "abc"));
    try std.testing.expectError(error.InvalidCliValue, parseIpaIdsCsv(allocator, "1,,2"));
    try std.testing.expectError(error.InvalidCliValue, parseIpaIdsCsv(allocator, "1,"));
    try std.testing.expectError(error.InvalidCliValue, parseIpaIdsCsv(allocator, "+1"));
}

test "W17-E Panini: parseAlignedIpaJson valid ([], 1 pair, 2 pairs) and fail-closed inputs" {
    const allocator = std.testing.allocator;

    // Valid: 4 positions with [], 1 pair, 2 pairs, 1 pair
    const valid_json = "[[], [[3, 1]], [[7, 2], [61, 13]], [[0, 0]]]";
    const parsed = try parseAlignedIpaJson(allocator, valid_json, 4);
    defer allocator.free(parsed);
    try std.testing.expectEqual(@as(usize, 4), parsed.len);
    try std.testing.expect(parsed[0][0] == null and parsed[0][1] == null);
    try std.testing.expectEqual(@as(u8, 3), parsed[1][0].?.phoneme_id);
    try std.testing.expectEqual(@as(u8, 1), parsed[1][0].?.coarse_id);
    try std.testing.expect(parsed[1][1] == null);
    try std.testing.expectEqual(@as(u8, 7), parsed[2][0].?.phoneme_id);
    try std.testing.expectEqual(@as(u8, 2), parsed[2][0].?.coarse_id);
    try std.testing.expectEqual(@as(u8, 61), parsed[2][1].?.phoneme_id);
    try std.testing.expectEqual(@as(u8, 13), parsed[2][1].?.coarse_id);
    try std.testing.expectEqual(@as(u8, 0), parsed[3][0].?.phoneme_id);
    try std.testing.expectEqual(@as(u8, 0), parsed[3][0].?.coarse_id);

    // Fail-closed: outer length != slp1_word.len
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, valid_json, 3));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, valid_json, 5));

    // Fail-closed: > 2 pairs per position
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[0,0],[1,1],[2,2]]]", 1));

    // Fail-closed: pair length != 2
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[0]]]", 1));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[0,1,2]]]", 1));

    // Fail-closed: non-integer values (float 1.5, float 1.0, string "a", bool, null)
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[1.5, 0]]]", 1));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[1.0, 0]]]", 1));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[\"a\", 0]]]", 1));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[0, true]]]", 1));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[null, 0]]]", 1));

    // Fail-closed: phoneme_id >= 62 or < 0, coarse_id >= 14 or < 0
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[62, 0]]]", 1));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[-1, 0]]]", 1));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[0, 14]]]", 1));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "[[[0, -1]]]", 1));

    // Fail-closed: non-array root / malformed JSON
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "{}", 0));
    try std.testing.expectError(error.InvalidAlignedIpaJson, parseAlignedIpaJson(allocator, "not json", 1));
}

test "W17-E Panini: parsePaniniMorphArgs validation and defaults" {
    // Valid SLP1 + aligned-ipa-json
    const ok1 = try parsePaniniMorphArgs(&.{
        "--model",            "m.gguf",
        "--slp1",             "rAmeRa",
        "--aligned-ipa-json", "al.json",
        "--beam-size",        "4",
        "--max-len",          "48",
        "--gpu",
        "--ref-f32",
    });
    try std.testing.expectEqualStrings("m.gguf", ok1.model_path);
    try std.testing.expectEqualStrings("rAmeRa", ok1.slp1_word.?);
    try std.testing.expectEqualStrings("al.json", ok1.aligned_ipa_json.?);
    try std.testing.expectEqual(@as(usize, 4), ok1.beam_size);
    try std.testing.expectEqual(@as(usize, 48), ok1.max_len);
    try std.testing.expect(ok1.use_gpu);
    try std.testing.expect(ok1.ref_f32);

    // Valid IPA IDs
    const ok2 = try parsePaniniMorphArgs(&.{ "--model=m.gguf", "--ipa-ids=0,1,2" });
    try std.testing.expectEqualStrings("0,1,2", ok2.ipa_ids_csv.?);
    try std.testing.expectEqual(@as(usize, 4), ok2.beam_size);
    try std.testing.expectEqual(@as(usize, 48), ok2.max_len);
    try std.testing.expect(!ok2.use_gpu);
    try std.testing.expect(!ok2.ref_f32);

    // --aligned-ipa-json without --slp1 -> error
    try std.testing.expectError(
        error.ConflictingCliArguments,
        parsePaniniMorphArgs(&.{ "--model", "m.gguf", "--ipa-ids", "0,1", "--aligned-ipa-json", "al.json" }),
    );
    // Both --slp1 and --ipa-ids -> error
    try std.testing.expectError(
        error.ConflictingCliArguments,
        parsePaniniMorphArgs(&.{ "--model", "m.gguf", "--slp1", "rAma", "--ipa-ids", "0,1" }),
    );
    // Neither --slp1 nor --ipa-ids -> error
    try std.testing.expectError(error.ConflictingCliArguments, parsePaniniMorphArgs(&.{ "--model", "m.gguf" }));
    // --beam-size 0 / 9 -> error
    try std.testing.expectError(
        error.InvalidCliValue,
        parsePaniniMorphArgs(&.{ "--model", "m.gguf", "--slp1", "rAma", "--beam-size", "0" }),
    );
    try std.testing.expectError(
        error.InvalidCliValue,
        parsePaniniMorphArgs(&.{ "--model", "m.gguf", "--slp1", "rAma", "--beam-size", "9" }),
    );
    // --max-len 0 / 64 -> error
    try std.testing.expectError(
        error.InvalidCliValue,
        parsePaniniMorphArgs(&.{ "--model", "m.gguf", "--slp1", "rAma", "--max-len", "0" }),
    );
    try std.testing.expectError(
        error.InvalidCliValue,
        parsePaniniMorphArgs(&.{ "--model", "m.gguf", "--slp1", "rAma", "--max-len", "64" }),
    );
}

test "W17-E Panini: parsePaniniPhonArgs validation and defaults" {
    // Defaults: dtype == .i8, top_k == 10, threads == 4
    const ok1 = try parsePaniniPhonArgs(&.{ "--model", "p.gguf", "--ipa-ids", "0,1,2" });
    try std.testing.expectEqual(z_infer.vector_index.NpyDtype.i8, ok1.dtype);
    try std.testing.expectEqual(@as(usize, 10), ok1.top_k);
    try std.testing.expectEqual(@as(usize, 4), ok1.threads);
    try std.testing.expect(!ok1.allow_cross_modal);
    try std.testing.expect(ok1.index_dir == null);

    const ok2 = try parsePaniniPhonArgs(&.{
        "--model",            "p.gguf",
        "--slp1",             "rAma",
        "--aligned-ipa-json", "al.json",
        "--index-dir",        "idx",
        "--dtype",            "f16",
        "--allow-cross-modal",
        "--top-k",            "5",
        "--threads",          "2",
        "--gpu",
        "--ref-f32",
    });
    try std.testing.expectEqual(z_infer.vector_index.NpyDtype.f16, ok2.dtype);
    try std.testing.expectEqual(@as(usize, 5), ok2.top_k);
    try std.testing.expectEqual(@as(usize, 2), ok2.threads);
    try std.testing.expect(ok2.allow_cross_modal);
    try std.testing.expectEqualStrings("idx", ok2.index_dir.?);

    // --aligned-ipa-json without --slp1 -> error
    try std.testing.expectError(
        error.ConflictingCliArguments,
        parsePaniniPhonArgs(&.{ "--model", "p.gguf", "--ipa-ids", "0,1", "--aligned-ipa-json", "al.json" }),
    );
    // --top-k 0 / --threads 0 / invalid --dtype -> error
    try std.testing.expectError(
        error.InvalidCliValue,
        parsePaniniPhonArgs(&.{ "--model", "p.gguf", "--ipa-ids", "0", "--top-k", "0" }),
    );
    try std.testing.expectError(
        error.InvalidCliValue,
        parsePaniniPhonArgs(&.{ "--model", "p.gguf", "--ipa-ids", "0", "--threads", "0" }),
    );
    try std.testing.expectError(
        error.InvalidCliValue,
        parsePaniniPhonArgs(&.{ "--model", "p.gguf", "--ipa-ids", "0", "--dtype", "fp32" }),
    );
}

test "W17-E Panini: parsePaniniCtxArgs validation and defaults" {
    const ok = try parsePaniniCtxArgs(&.{
        "--model",           "c.gguf",
        "--candidates-json", "cands.json",
        "--mask-pos",        "2",
        "--gpu",
        "--ref-f32",
    });
    try std.testing.expectEqualStrings("c.gguf", ok.model_path);
    try std.testing.expectEqualStrings("cands.json", ok.candidates_json);
    try std.testing.expectEqual(@as(?usize, 2), ok.mask_pos);
    try std.testing.expect(ok.use_gpu);
    try std.testing.expect(ok.ref_f32);

    try std.testing.expectError(error.MissingCliValue, parsePaniniCtxArgs(&.{ "--model", "c.gguf" }));
    try std.testing.expectError(error.MissingCliValue, parsePaniniCtxArgs(&.{ "--candidates-json", "c.json" }));
    try std.testing.expectError(
        error.InvalidCliValue,
        parsePaniniCtxArgs(&.{ "--model", "c.gguf", "--candidates-json", "c.json", "--mask-pos", "-1" }),
    );
    try std.testing.expectError(
        error.UnknownCliArgument,
        parsePaniniCtxArgs(&.{ "--model", "c.gguf", "--candidates-json", "c.json", "--bogus" }),
    );
}

test "W17-E Panini: end-to-end synthetic CLI runners and fail-closed exit codes" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_root);

    // 1. Nonexistent model -> JSON error envelope on stdout, exit 1
    {
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        var errw: std.Io.Writer.Allocating = .init(allocator);
        defer errw.deinit();
        const rc = try runPaniniMorph(allocator, io, &.{ "--model", "nonexistent_w17e.gguf", "--slp1", "rAma" }, &out.writer, &errw.writer);
        try std.testing.expectEqual(@as(u8, 1), rc);
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"schema_version\":\"panini-morph-infer/v1\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"status\":\"error\"") != null);
    }

    // 2. Synthetic panini phon embed + search + cross-modal exit 2 + missing f16 dtype exit 1
    {
        const phon_bytes = try z_infer.panini_phon.buildSyntheticPhonGguf(allocator, .{ .embed_dim = 128, .weight_dtype = .f32 });
        defer allocator.free(phon_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "phon.gguf", .data = phon_bytes });
        const phon_path = try std.fmt.allocPrint(allocator, "{s}/phon.gguf", .{tmp_root});
        defer allocator.free(phon_path);

        // Write mini meta.json with only ["i8"] and embed_mode "ipa"
        const meta_json = try std.fmt.allocPrint(
            allocator,
            "{{\"schema_version\":\"panini-phon-index/v1\",\"dims\":128,\"dtype\":\"i8\",\"available_dtypes\":[\"i8\"],\"i8_scale\":0.4,\"rows\":2,\"model_schema_sha256\":\"{s}\",\"embed_mode\":\"ipa\"}}\n",
            .{z_infer.panini_common.EXPECTED_SCHEMA_SHA256},
        );
        defer allocator.free(meta_json);
        try tmp.dir.writeFile(io, .{ .sub_path = "meta.json", .data = meta_json });

        // Embed mode (no --index-dir)
        {
            var out: std.Io.Writer.Allocating = .init(allocator);
            defer out.deinit();
            var errw: std.Io.Writer.Allocating = .init(allocator);
            defer errw.deinit();
            const rc = try runPaniniPhon(allocator, io, &.{ "--model", phon_path, "--ipa-ids", "0,1,2" }, &out.writer, &errw.writer);
            try std.testing.expectEqual(@as(u8, 0), rc);
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"schema_version\":\"panini-phon-embed/v1\"") != null);
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"dims\":128") != null);
        }

        // Cross-modal rejected -> stderr + exit 2
        {
            var out: std.Io.Writer.Allocating = .init(allocator);
            defer out.deinit();
            var errw: std.Io.Writer.Allocating = .init(allocator);
            defer errw.deinit();
            const rc = try runPaniniPhon(allocator, io, &.{ "--model", phon_path, "--slp1", "rAma", "--index-dir", tmp_root }, &out.writer, &errw.writer);
            try std.testing.expectEqual(@as(u8, 2), rc);
            try std.testing.expect(errw.written().len > 0);
            try std.testing.expectEqual(@as(usize, 0), out.written().len);
        }

        // Unsupported dtype f16 -> JSON error envelope on stdout + exit 1
        {
            var out: std.Io.Writer.Allocating = .init(allocator);
            defer out.deinit();
            var errw: std.Io.Writer.Allocating = .init(allocator);
            defer errw.deinit();
            const rc = try runPaniniPhon(allocator, io, &.{ "--model", phon_path, "--ipa-ids", "0,1", "--index-dir", tmp_root, "--dtype", "f16" }, &out.writer, &errw.writer);
            try std.testing.expectEqual(@as(u8, 1), rc);
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"unsupported_index_dtype\"") != null);
        }
    }

    // 3. Synthetic panini ctx with --candidates-json -> exit 0, valid JSON with op_slots array
    {
        const ctx_bytes = try z_infer.panini_ctx.buildSyntheticCtxGguf(allocator, .{ .weight_dtype = .f32 });
        defer allocator.free(ctx_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "ctx.gguf", .data = ctx_bytes });
        const ctx_path = try std.fmt.allocPrint(allocator, "{s}/ctx.gguf", .{tmp_root});
        defer allocator.free(ctx_path);

        const cands_json =
            \\{
            \\  "verse_words": ["aham", "te", "vadAmi"],
            \\  "positions": [
            \\    {
            \\      "pos": 1,
            \\      "candidates": [
            \\        {"lemma": "yuzmad", "op_slots": [13,0,6,1,0,0,0,0,0,0,0,0,0,0,2,0]},
            \\        {"lemma": "tad",    "op_slots": [14,0,1,3,1,0,0,0,0,0,0,0,0,0,3,0]}
            \\      ]
            \\    }
            \\  ]
            \\}
        ;
        try tmp.dir.writeFile(io, .{ .sub_path = "cands.json", .data = cands_json });
        const cands_path = try std.fmt.allocPrint(allocator, "{s}/cands.json", .{tmp_root});
        defer allocator.free(cands_path);

        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        var errw: std.Io.Writer.Allocating = .init(allocator);
        defer errw.deinit();
        const rc = try runPaniniCtx(allocator, io, &.{ "--model", ctx_path, "--candidates-json", cands_path, "--ref-f32" }, &out.writer, &errw.writer);
        try std.testing.expectEqual(@as(u8, 0), rc);
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"schema_version\":\"panini-ctx-rank/v1\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"op_slots\":[13,0,6,1,0,0,0,0,0,0,0,0,0,0,2,0]") != null);
    }
}

test "W19-D: Qwen3-TTS batch JSONL parser preserves '+' stress and [emotion] tags" {
    const allocator = std.testing.allocator;
    const sample =
        \\{"text": "[calm] Возвращ+аясь дом+ой, ц+арь ч+увствовал печ+аль.", "speaker": "owner_vedmalex", "lang": "russian", "out": "s01.wav"}
        \\{"text": "[joy] Сл+ушай, +это же неверо+ятно!", "speaker": "dialogs_m", "language": "russian"}
        \\[neutral] Пр+осто стр+ока б+ез JSON.
    ;
    var parsed = try parseQwen3BatchJsonl(allocator, sample);
    defer {
        for (parsed.items) |*it| it.deinit(allocator);
        parsed.deinit(allocator);
    }
    try std.testing.expectEqual(@as(usize, 3), parsed.items.len);
    try std.testing.expect(std.mem.indexOf(u8, parsed.items[0].text, "[calm]") != null);
    try std.testing.expect(std.mem.indexOf(u8, parsed.items[0].text, "Возвращ+аясь") != null);
    try std.testing.expectEqualStrings("owner_vedmalex", parsed.items[0].speaker.?);
    try std.testing.expectEqualStrings("s01.wav", parsed.items[0].out_name.?);
    try std.testing.expect(std.mem.indexOf(u8, parsed.items[1].text, "[joy]") != null);
    try std.testing.expectEqualStrings("dialogs_m", parsed.items[1].speaker.?);
    try std.testing.expect(std.mem.indexOf(u8, parsed.items[2].text, "стр+ока") != null);
}

fn cmdPhoneme(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var head_path: ?[]const u8 = null;
    var audio_path: ?[]const u8 = null;
    var n_threads: usize = 4;
    var json_out: bool = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--head") and i + 1 < args.len) {
            i += 1;
            head_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--audio") and i + 1 < args.len) {
            i += 1;
            audio_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            i += 1;
            n_threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json_out = true;
        }
    }

    const mp = model_path orelse {
        try stderr.print("Usage: z-infer phoneme --model <qwen3_asr.gguf> --head <phoneme_ctc_head.safetensors> --audio <file.wav> [--threads N] [--json]\n", .{});
        try stderr.flush();
        std.process.exit(2);
    };
    const hp = head_path orelse {
        try stderr.print("Missing --head <phoneme_ctc_head.safetensors>\n", .{});
        try stderr.flush();
        std.process.exit(2);
    };
    const ap = audio_path orelse {
        try stderr.print("Missing --audio <file.wav>\n", .{});
        try stderr.flush();
        std.process.exit(2);
    };

    var asr = try z_infer.models.qwen3_asr.Qwen3AsrModel.initFromGguf(allocator, io, mp, n_threads);
    defer asr.deinit();

    var head = try z_infer.models.phoneme_ctc.PhonemeCtcHead.initFromSafetensors(allocator, io, hp);
    defer head.deinit();

    var wav = try z_infer.audio.readWavFile(allocator, io, ap);
    defer wav.deinit(allocator);
    const pcm_16k = if (wav.sample_rate == 16000)
        wav.samples
    else
        try z_infer.audio.resampleTo16k(allocator, wav.samples, wav.sample_rate);
    defer if (wav.sample_rate != 16000) allocator.free(pcm_16k);

    var res = try head.inferFromPcm16k(allocator, &asr, pcm_16k);
    defer res.deinit(allocator);

    if (json_out) {
        try stdout.print("{{\"ipa\":\"{s}\",\"frame_ms\":{d:.1},\"n_frames\":{d},\"n_spans\":{d},\"spans\":[", .{
            res.ipa_text,
            res.frame_ms,
            res.n_frames,
            res.spans.len,
        });
        for (res.spans, 0..) |sp, si| {
            if (si > 0) try stdout.print(",", .{});
            try stdout.print("{{\"sym\":\"{s}\",\"start_ms\":{d:.1},\"end_ms\":{d:.1},\"prob\":{d:.3}}}", .{
                sp.symbol,
                sp.start_ms,
                sp.end_ms,
                sp.avg_prob,
            });
        }
        try stdout.print("]}}\n", .{});
    } else {
        try stdout.print("IPA: {s}\n", .{res.ipa_text});
    }
    try stdout.flush();
}

fn cmdModels(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    _ = stderr;
    var dir_path: []const u8 = "models";
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if ((std.mem.eql(u8, args[i], "--dir") or std.mem.eql(u8, args[i], "-d")) and i + 1 < args.len) {
            i += 1;
            dir_path = args[i];
        }
    }

    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| {
        try stdout.print("No models directory '{s}' ({s})\n", .{ dir_path, @errorName(err) });
        try stdout.flush();
        return;
    };
    defer dir.close(io);

    try stdout.print("{s:<38} {s:<10} {s:<12} {s:<10} {s}\n", .{ "MODEL", "SIZE", "ARCH", "QUANT", "MODALITIES" });
    try stdout.print("{s}\n", .{"----------------------------------------------------------------------------------------"});

    var it = dir.iterate();
    var count: usize = 0;
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".gguf")) continue;

        const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, entry.name });
        defer allocator.free(full_path);

        const st = dir.statFile(io, entry.name, .{}) catch continue;
        const size_gb = @as(f64, @floatFromInt(st.size)) / 1e9;

        var g = z_infer.gguf.GenericGguf.openWithOptions(allocator, io, full_path, .{ .register_metal = false }) catch {
            try stdout.print("{s:<38} {d:>6.2} GB  {s:<12} {s:<10} {s}\n", .{ entry.name, size_gb, "invalid", "-", "-" });
            continue;
        };
        defer g.deinit();

        const raw_arch = g.getString("general.architecture") orelse "unknown";
        const arch = if (g.getTensor("head.state_proj.weight") != null)
            "typed_decision"
        else if (g.getTensor("language_model.embedding_projection.weight") != null)
            "embeddinggemma2"
        else
            raw_arch;
        const quant = g.getString("gemma4.quant_scheme") orelse "-";
        const has_audio = (g.getU32Opt("gemma4.has_audio") orelse 0) != 0;
        const has_vision = (g.getU32Opt("gemma4.has_vision") orelse 0) != 0;
        var mod_buf: [64]u8 = undefined;
        const mods = if (std.mem.eql(u8, arch, "gemma4"))
            try std.fmt.bufPrint(&mod_buf, "text{s}{s}", .{
                if (has_audio) "+audio" else "",
                if (has_vision) "+vision/video" else "",
            })
        else
            "default";

        try stdout.print("{s:<38} {d:>6.2} GB  {s:<12} {s:<10} {s}\n", .{ entry.name, size_gb, arch, quant, mods });
        count += 1;
    }
    if (count == 0) {
        try stdout.print("(no .gguf models found in '{s}')\n", .{dir_path});
    }
    try stdout.flush();
}

fn cmdComplete(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var max_tokens: usize = 256;
    var max_seq: u32 = 2048;
    var temp: f32 = 0.7;
    var top_k: u32 = 40;
    var top_p: f32 = 0.95;
    var use_metal: bool = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if ((std.mem.eql(u8, args[i], "--model") or std.mem.eql(u8, args[i], "-m")) and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if ((std.mem.eql(u8, args[i], "--prompt") or std.mem.eql(u8, args[i], "-p")) and i + 1 < args.len) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, args[i], "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--ctx") and i + 1 < args.len) {
            i += 1;
            max_seq = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--temp") and i + 1 < args.len) {
            i += 1;
            temp = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--top-k") and i + 1 < args.len) {
            i += 1;
            top_k = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--top-p") and i + 1 < args.len) {
            i += 1;
            top_p = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--no-metal")) {
            use_metal = false;
        }
    }

    const mp = model_path orelse {
        try stderr.writeAll("Usage: z-infer complete --model <path.gguf> --prompt <text> [--max-tokens 256 --temp 0.7 --no-metal]\n");
        try stderr.flush();
        std.process.exit(2);
    };
    const pr = prompt orelse {
        try stderr.writeAll("Missing --prompt\n");
        try stderr.flush();
        std.process.exit(2);
    };

    var model = try z_infer.models.gemma4.Gemma4Model.load(allocator, io, mp, max_seq, use_metal);
    defer model.deinit();

    const prompt_ids = try model.tokenizer.encode(allocator, pr, true);
    defer allocator.free(prompt_ids);

    var logits: []const f32 = &.{};
    for (prompt_ids, 0..) |tid, pos| {
        logits = try model.forwardToken(tid, pos);
    }

    var rng = std.Random.DefaultPrng.init(42);
    var generated: std.ArrayListUnmanaged(u32) = .empty;
    defer generated.deinit(allocator);
    var piece_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer piece_buf.deinit(allocator);

    const sample_params = z_infer.models.gemma4.SampleParams{
        .temperature = temp,
        .top_k = top_k,
        .top_p = top_p,
    };

    var step: usize = 0;
    while (step < max_tokens) : (step += 1) {
        const recent_start = if (generated.items.len > 64) generated.items.len - 64 else 0;
        const next_id = z_infer.models.gemma4.Gemma4Model.sampleToken(logits, generated.items[recent_start..], sample_params, &rng);
        if (model.tokenizer.isStopToken(next_id)) break;
        try generated.append(allocator, next_id);

        piece_buf.clearRetainingCapacity();
        try model.tokenizer.decodeToken(allocator, next_id, true, &piece_buf);
        try stdout.writeAll(piece_buf.items);
        try stdout.flush();

        if (model.cur_pos >= model.cfg.max_seq_len) break;
        logits = try model.forwardToken(next_id, model.cur_pos);
    }
    try stdout.writeAll("\n");
    try stdout.flush();
}

fn cmdChat(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var system_prompt: ?[]const u8 = null;
    var user_prompt: ?[]const u8 = null;
    var max_tokens: usize = 512;
    var max_seq: u32 = 4096;
    var temp: f32 = 0.7;
    var thinking: bool = false;
    var use_metal: bool = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if ((std.mem.eql(u8, args[i], "--model") or std.mem.eql(u8, args[i], "-m")) and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if ((std.mem.eql(u8, args[i], "--system") or std.mem.eql(u8, args[i], "-s")) and i + 1 < args.len) {
            i += 1;
            system_prompt = args[i];
        } else if ((std.mem.eql(u8, args[i], "--prompt") or std.mem.eql(u8, args[i], "-p")) and i + 1 < args.len) {
            i += 1;
            user_prompt = args[i];
        } else if (std.mem.eql(u8, args[i], "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--ctx") and i + 1 < args.len) {
            i += 1;
            max_seq = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--temp") and i + 1 < args.len) {
            i += 1;
            temp = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--thinking")) {
            thinking = true;
        } else if (std.mem.eql(u8, args[i], "--no-metal")) {
            use_metal = false;
        }
    }

    const mp = model_path orelse {
        try stderr.writeAll("Usage: z-infer chat --model <path.gguf> --prompt <text> [--system <text> --thinking --max-tokens 512 --temp 0.7 --no-metal]\n");
        try stderr.flush();
        std.process.exit(2);
    };
    const up = user_prompt orelse {
        try stderr.writeAll("Missing --prompt\n");
        try stderr.flush();
        std.process.exit(2);
    };

    var model = try z_infer.models.gemma4.Gemma4Model.load(allocator, io, mp, max_seq, use_metal);
    defer model.deinit();

    const msgs = [_]z_infer.gemma_tokenizer.ChatMessage{
        .{ .role = .user, .content = up },
    };
    const formatted = try z_infer.gemma_tokenizer.GemmaTokenizer.formatChatPrompt(allocator, &msgs, system_prompt, thinking);
    defer allocator.free(formatted);

    const prompt_ids = try model.tokenizer.encode(allocator, formatted, true);
    defer allocator.free(prompt_ids);

    var logits: []const f32 = &.{};
    for (prompt_ids, 0..) |tid, pos| {
        logits = try model.forwardToken(tid, pos);
    }

    var rng = std.Random.DefaultPrng.init(42);
    var generated: std.ArrayListUnmanaged(u32) = .empty;
    defer generated.deinit(allocator);
    var piece_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer piece_buf.deinit(allocator);

    const sample_params = z_infer.models.gemma4.SampleParams{
        .temperature = temp,
        .top_k = 40,
        .top_p = 0.95,
    };

    var step: usize = 0;
    while (step < max_tokens) : (step += 1) {
        const recent_start = if (generated.items.len > 64) generated.items.len - 64 else 0;
        const next_id = z_infer.models.gemma4.Gemma4Model.sampleToken(logits, generated.items[recent_start..], sample_params, &rng);
        if (model.tokenizer.isStopToken(next_id)) break;
        try generated.append(allocator, next_id);

        piece_buf.clearRetainingCapacity();
        try model.tokenizer.decodeToken(allocator, next_id, true, &piece_buf);
        try stdout.writeAll(piece_buf.items);
        try stdout.flush();

        if (model.cur_pos >= model.cfg.max_seq_len) break;
        logits = try model.forwardToken(next_id, model.cur_pos);
    }
    try stdout.writeAll("\n");
    try stdout.flush();
}

fn cmdEmbed2(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var text: ?[]const u8 = null;
    var dims: usize = 768;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if ((std.mem.eql(u8, args[i], "--model") or std.mem.eql(u8, args[i], "-m")) and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if ((std.mem.eql(u8, args[i], "--text") or std.mem.eql(u8, args[i], "-t")) and i + 1 < args.len) {
            i += 1;
            text = args[i];
        } else if (std.mem.eql(u8, args[i], "--dims") and i + 1 < args.len) {
            i += 1;
            dims = try std.fmt.parseInt(usize, args[i], 10);
        }
    }

    const mp = model_path orelse {
        try stderr.writeAll("Usage: z-infer embed2 --model <path.gguf> --text <text> [--dims 768|512|256|128]\n");
        try stderr.flush();
        std.process.exit(2);
    };
    const txt = text orelse {
        try stderr.writeAll("Missing --text\n");
        try stderr.flush();
        std.process.exit(2);
    };

    var model = try z_infer.models.embeddinggemma2.EmbeddingGemma2Model.load(allocator, io, mp);
    defer model.deinit();

    const emb = try model.embedText(allocator, txt, dims);
    defer allocator.free(emb);

    try stdout.print("{{\"dims\":{d},\"embedding\":[", .{emb.len});
    for (emb, 0..) |v, idx| {
        if (idx > 0) try stdout.writeAll(",");
        try stdout.print("{d:.6}", .{v});
    }
    try stdout.writeAll("]}\n");
    try stdout.flush();
}

fn cmdDecide(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
) !void {
    var model_path: ?[]const u8 = null;
    var state_text: ?[]const u8 = null;
    var question_text: ?[]const u8 = null;
    var opts_csv: ?[]const u8 = null;
    var qtype: z_infer.models.embeddinggemma2.DecisionType = .choice;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if ((std.mem.eql(u8, args[i], "--model") or std.mem.eql(u8, args[i], "-m")) and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--state") and i + 1 < args.len) {
            i += 1;
            state_text = args[i];
        } else if (std.mem.eql(u8, args[i], "--question") and i + 1 < args.len) {
            i += 1;
            question_text = args[i];
        } else if (std.mem.eql(u8, args[i], "--options") and i + 1 < args.len) {
            i += 1;
            opts_csv = args[i];
        } else if (std.mem.eql(u8, args[i], "--type") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "bool") or std.mem.eql(u8, args[i], "noul")) {
                qtype = .bool_q;
            } else if (std.mem.eql(u8, args[i], "score")) {
                qtype = .score;
            } else {
                qtype = .choice;
            }
        }
    }

    const mp = model_path orelse {
        try stderr.writeAll("Usage: z-infer decide --model <path.gguf> --state <text> --question <text> --options <a,b,c> [--type choice|bool|score]\n");
        try stderr.flush();
        std.process.exit(2);
    };
    const st = state_text orelse {
        try stderr.writeAll("Missing --state\n");
        try stderr.flush();
        std.process.exit(2);
    };
    const qu = question_text orelse {
        try stderr.writeAll("Missing --question\n");
        try stderr.flush();
        std.process.exit(2);
    };

    var opt_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer opt_list.deinit(allocator);
    if (opts_csv) |csv| {
        var it = std.mem.splitScalar(u8, csv, ',');
        while (it.next()) |tok| {
            const trimmed = std.mem.trim(u8, tok, " \t\r\n");
            if (trimmed.len > 0) try opt_list.append(allocator, trimmed);
        }
    } else if (qtype == .bool_q) {
        try opt_list.append(allocator, "no");
        try opt_list.append(allocator, "yes");
    } else {
        try stderr.writeAll("Missing --options\n");
        try stderr.flush();
        std.process.exit(2);
    }

    var model = try z_infer.models.embeddinggemma2.TypedDecisionModel.load(allocator, io, mp);
    defer model.deinit();

    const probs = try model.decide(allocator, st, qu, qtype, opt_list.items);
    defer allocator.free(probs);

    var best_idx: usize = 0;
    for (probs, 0..) |p, idx| {
        if (p > probs[best_idx]) best_idx = idx;
    }

    try stdout.print("{{\"best\":\"{s}\",\"confidence\":{d:.4},\"options\":[", .{ opt_list.items[best_idx], probs[best_idx] });
    for (opt_list.items, 0..) |opt, idx| {
        if (idx > 0) try stdout.writeAll(",");
        try stdout.print("{{\"label\":\"{s}\",\"prob\":{d:.4}}}", .{ opt, probs[idx] });
    }
    try stdout.writeAll("]}\n");
    try stdout.flush();
}
