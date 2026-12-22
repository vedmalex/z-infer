const std = @import("std");
const higgs = @import("models/higgs_tts_v3.zig");
const audio = @import("core/audio.zig");

const usage =
    \\w11-tts — isolated Wave 11 TTS benchmark & diagnostic harness
    \\
    \\Usage:
    \\  w11-tts bench --model <dir> --text <t1> [--text <t2> ...]
    \\                [--voice-cache <path>] [--no-voice-cache]
    \\                [--ref-codes <npy>] [--ref-text <txt_file>]
    \\                [--batch <1|4>] [--max-frames <n>]
    \\                [--temperature <f>] [--top-k <n>] [--seed <u64>]
    \\                [--threads <n>] [--gpu] [--warmup <n>] [--repeats <n>]
    \\                [--out-wav-dir <dir>]
    \\
;

fn readTextFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const size: usize = std.math.cast(usize, stat.size) orelse return error.FileTooBig;
    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    const n = try file.readPositionalAll(io, buf, 0);
    if (n != size) return error.ShortRead;
    return buf;
}

fn writeWavPcm16(io: std.Io, path: []const u8, samples: []const f32, sample_rate: u32) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);

    const data_bytes: u32 = @intCast(samples.len * 2);
    const riff_size: u32 = 36 + data_bytes;
    const byte_rate: u32 = sample_rate * 2;

    var hdr: [44]u8 = undefined;
    @memcpy(hdr[0..4], "RIFF");
    std.mem.writeInt(u32, hdr[4..8], riff_size, .little);
    @memcpy(hdr[8..12], "WAVE");
    @memcpy(hdr[12..16], "fmt ");
    std.mem.writeInt(u32, hdr[16..20], 16, .little);
    std.mem.writeInt(u16, hdr[20..22], 1, .little);
    std.mem.writeInt(u16, hdr[22..24], 1, .little);
    std.mem.writeInt(u32, hdr[24..28], sample_rate, .little);
    std.mem.writeInt(u32, hdr[28..32], byte_rate, .little);
    std.mem.writeInt(u16, hdr[32..34], 2, .little);
    std.mem.writeInt(u16, hdr[34..36], 16, .little);
    @memcpy(hdr[36..40], "data");
    std.mem.writeInt(u32, hdr[40..44], data_bytes, .little);

    var write_buf: [8192]u8 = undefined;
    var w = file.writer(io, &write_buf);
    try w.interface.writeAll(&hdr);
    for (samples) |s| {
        const clamped = std.math.clamp(s, -1.0, 1.0);
        const pcm16: i16 = @intFromFloat(@round(clamped * 32767.0));
        var b: [2]u8 = undefined;
        std.mem.writeInt(i16, &b, pcm16, .little);
        try w.interface.writeAll(&b);
    }
    try w.interface.flush();
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var stdout_buf: [16384]u8 = undefined;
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

    if (!std.mem.eql(u8, args[1], "bench")) {
        try stderr.print("Unknown subcommand: {s}\n", .{args[1]});
        try stderr.flush();
        std.process.exit(1);
    }

    var model_dir: ?[]const u8 = null;
    var voice_cache: ?[]const u8 = null;
    var no_voice_cache = false;
    var ref_codes_path: ?[]const u8 = null;
    var ref_text_path: ?[]const u8 = null;
    var batch_size: usize = 1;
    var max_frames: usize = 150;
    var temperature: f32 = 0.0;
    var top_k: usize = 50;
    var seed: u64 = 42;
    var threads: usize = 8;
    var use_gpu = false;
    var warmup: usize = 1;
    var repeats: usize = 5;
    var out_wav_dir: ?[]const u8 = null;
    var mlp_reuse_stride: u32 = 1;
    var mlp_reuse_mask: u64 = 0;

    var texts = std.ArrayList([]const u8).empty;
    defer texts.deinit(gpa);

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--text") and i + 1 < args.len) {
            i += 1;
            try texts.append(gpa, args[i]);
        } else if (std.mem.eql(u8, arg, "--voice-cache") and i + 1 < args.len) {
            i += 1;
            voice_cache = args[i];
        } else if (std.mem.eql(u8, arg, "--no-voice-cache")) {
            no_voice_cache = true;
        } else if (std.mem.eql(u8, arg, "--ref-codes") and i + 1 < args.len) {
            i += 1;
            ref_codes_path = args[i];
        } else if (std.mem.eql(u8, arg, "--ref-text") and i + 1 < args.len) {
            i += 1;
            ref_text_path = args[i];
        } else if (std.mem.eql(u8, arg, "--batch") and i + 1 < args.len) {
            i += 1;
            batch_size = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--max-frames") and i + 1 < args.len) {
            i += 1;
            max_frames = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--temperature") and i + 1 < args.len) {
            i += 1;
            temperature = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--top-k") and i + 1 < args.len) {
            i += 1;
            top_k = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--seed") and i + 1 < args.len) {
            i += 1;
            seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--threads") and i + 1 < args.len) {
            i += 1;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--gpu")) {
            use_gpu = true;
        } else if (std.mem.eql(u8, arg, "--warmup") and i + 1 < args.len) {
            i += 1;
            warmup = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--repeats") and i + 1 < args.len) {
            i += 1;
            repeats = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--out-wav-dir") and i + 1 < args.len) {
            i += 1;
            out_wav_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--mlp-reuse-stride") and i + 1 < args.len) {
            i += 1;
            mlp_reuse_stride = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--mlp-reuse-mask") and i + 1 < args.len) {
            i += 1;
            const s = if (std.mem.startsWith(u8, args[i], "0x")) args[i][2..] else args[i];
            mlp_reuse_mask = try std.fmt.parseInt(u64, s, 16);
        } else {
            try stderr.print("Unknown or incomplete argument: {s}\n", .{arg});
            try stderr.flush();
            std.process.exit(1);
        }
    }

    if (model_dir == null or texts.items.len == 0) {
        try stderr.writeAll("Error: --model and at least one --text are required.\n");
        try stderr.flush();
        std.process.exit(1);
    }

    if (no_voice_cache and voice_cache != null) {
        try stderr.writeAll("Error: --no-voice-cache conflicts with --voice-cache.\n");
        try stderr.flush();
        std.process.exit(1);
    }

    var ref_codes_owned: ?[][higgs.NUM_CODEBOOKS]u32 = null;
    defer if (ref_codes_owned) |rc| gpa.free(rc);
    if (ref_codes_path) |rcp| {
        ref_codes_owned = try higgs.loadRefCodesNpy(gpa, io, rcp);
    }

    var ref_text_owned: ?[]u8 = null;
    defer if (ref_text_owned) |rt| gpa.free(rt);
    if (ref_text_path) |rtp| {
        const raw = try readTextFile(gpa, io, rtp);
        ref_text_owned = raw;
    }

    const t_load_start = std.Io.Clock.awake.now(io);
    var model = try higgs.HiggsTtsV3.initFromDir(gpa, io, model_dir.?, threads);
    defer model.deinit();
    const t_load_end = std.Io.Clock.awake.now(io);
    const load_ms = @as(f64, @floatFromInt(t_load_start.durationTo(t_load_end).nanoseconds)) / 1e6;

    const opts = higgs.SynthesizeOptions{
        .max_frames = max_frames,
        .temperature = temperature,
        .top_k = top_k,
        .seed = seed,
        .ref_text = if (ref_text_owned) |rt| std.mem.trim(u8, rt, " \t\r\n") else null,
        .ref_codes = if (ref_codes_owned) |rc| rc else null,
        .voice_cache_path = if (no_voice_cache) null else voice_cache,
        .use_gpu = use_gpu,
        .mlp_reuse = .{
            .reuse_layer_mask = mlp_reuse_mask,
            .stride = mlp_reuse_stride,
        },
    };

    try stdout.print(
        "{{\"event\":\"model_loaded\",\"model\":\"{s}\",\"load_ms\":{d:.2},\"batch\":{d},\"n_texts\":{d},\"max_frames\":{d},\"temperature\":{d:.3},\"top_k\":{d},\"seed\":{d},\"threads\":{d},\"gpu\":{}}}\n",
        .{ model_dir.?, load_ms, batch_size, texts.items.len, max_frames, temperature, top_k, seed, threads, use_gpu },
    );
    try stdout.flush();

    const total_runs = warmup + repeats;
    for (0..total_runs) |run_idx| {
        const is_warmup = run_idx < warmup;
        if (batch_size == 1) {
            for (texts.items, 0..) |text, ti| {
                const t0 = std.Io.Clock.awake.now(io);
                var res = try model.synthesize(gpa, text, opts);
                const t1 = std.Io.Clock.awake.now(io);
                defer res.deinit(gpa);

                const wall_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
                const pcm_dur_s = @as(f64, @floatFromInt(res.pcm.len)) / @as(f64, @floatFromInt(res.sample_rate));
                const rtf = if (pcm_dur_s > 0.0) (wall_ms / 1000.0) / pcm_dur_s else 0.0;
                const cap_hit = res.n_frames >= max_frames;
                const q = audio.analyzeAudioQuality(res.pcm, 0.25);

                if (out_wav_dir) |dir| {
                    if (run_idx == total_runs - 1) {
                        var path_buf: [512]u8 = undefined;
                        const wav_path = try std.fmt.bufPrint(&path_buf, "{s}/b1_t{d}.wav", .{ dir, ti });
                        try writeWavPcm16(io, wav_path, res.pcm, res.sample_rate);
                    }
                }

                try stdout.print(
                    "{{\"event\":\"run\",\"warmup\":{},\"run\":{d},\"batch\":1,\"slot\":{d},\"wall_ms\":{d:.3},\"n_frames\":{d},\"pcm_samples\":{d},\"sample_rate\":{d},\"pcm_dur_s\":{d:.4},\"rtf\":{d:.5},\"cap_hit\":{},\"is_clean\":{},\"dc_offset\":{d:.6},\"peak\":{d:.5},\"rms\":{d:.5}}}\n",
                    .{ is_warmup, run_idx, ti, wall_ms, res.n_frames, res.pcm.len, res.sample_rate, pcm_dur_s, rtf, cap_hit, q.isClean(), q.dc_offset, q.peak, q.rms },
                );
                try stdout.flush();
            }
        } else {
            const t0 = std.Io.Clock.awake.now(io);
            const results = try model.synthesizeBatch(gpa, texts.items, opts);
            const t1 = std.Io.Clock.awake.now(io);
            defer {
                for (results) |*r| r.deinit(gpa);
                gpa.free(results);
            }

            const wall_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
            var total_pcm_dur_s: f64 = 0.0;
            var total_frames: usize = 0;
            for (results, 0..) |res, si| {
                const pcm_dur_s = @as(f64, @floatFromInt(res.pcm.len)) / @as(f64, @floatFromInt(res.sample_rate));
                total_pcm_dur_s += pcm_dur_s;
                total_frames += res.n_frames;
                const cap_hit = res.n_frames >= max_frames;
                const q = audio.analyzeAudioQuality(res.pcm, 0.25);

                if (out_wav_dir) |dir| {
                    if (run_idx == total_runs - 1) {
                        var path_buf: [512]u8 = undefined;
                        const wav_path = try std.fmt.bufPrint(&path_buf, "{s}/b{d}_s{d}.wav", .{ dir, batch_size, si });
                        try writeWavPcm16(io, wav_path, res.pcm, res.sample_rate);
                    }
                }

                try stdout.print(
                    "{{\"event\":\"batch_slot\",\"warmup\":{},\"run\":{d},\"batch\":{d},\"slot\":{d},\"n_frames\":{d},\"pcm_samples\":{d},\"sample_rate\":{d},\"pcm_dur_s\":{d:.4},\"cap_hit\":{},\"is_clean\":{},\"dc_offset\":{d:.6},\"peak\":{d:.5},\"rms\":{d:.5}}}\n",
                    .{ is_warmup, run_idx, batch_size, si, res.n_frames, res.pcm.len, res.sample_rate, pcm_dur_s, cap_hit, q.isClean(), q.dc_offset, q.peak, q.rms },
                );
            }
            const rtf_agg = if (total_pcm_dur_s > 0.0) (wall_ms / 1000.0) / total_pcm_dur_s else 0.0;
            try stdout.print(
                "{{\"event\":\"batch_run\",\"warmup\":{},\"run\":{d},\"batch\":{d},\"wall_ms\":{d:.3},\"total_frames\":{d},\"total_pcm_dur_s\":{d:.4},\"rtf_agg\":{d:.5}}}\n",
                .{ is_warmup, run_idx, batch_size, wall_ms, total_frames, total_pcm_dur_s, rtf_agg },
            );
            try stdout.flush();
        }
    }
}
