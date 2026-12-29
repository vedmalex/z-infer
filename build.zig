const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Exported Zig package module: `@import("z_infer")`
    const z_infer_mod = b.addModule("z_infer", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Standalone CLI executable: `z-infer`
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "z_infer", .module = z_infer_mod },
        },
    });

    const exe = b.addExecutable(.{
        .name = "z-infer",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    // C-ABI shared library: `libz_infer.dylib` / `libz_infer.so`
    const c_api_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "z_infer", .module = z_infer_mod },
        },
    });
    const c_lib = b.addLibrary(.{
        .name = "z_infer",
        .linkage = .dynamic,
        .root_module = c_api_mod,
    });
    b.installArtifact(c_lib);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run the z-infer CLI");
    run_step.dependOn(&run_cmd.step);

    // Unit tests for library + CLI
    const test_filter = b.option([]const u8, "test-filter", "Filter tests by substring");
    const lib_tests = b.addTest(.{
        .root_module = z_infer_mod,
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    const run_lib_tests = b.addRunArtifact(lib_tests);

    const exe_tests = b.addTest(.{
        .root_module = exe_mod,
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);

    const c_api_tests = b.addTest(.{
        .root_module = c_api_mod,
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    const run_c_api_tests = b.addRunArtifact(c_api_tests);

    // DST module & smoke test
    const model_manager_mod = b.createModule(.{
        .root_source_file = b.path("src/core/model_manager.zig"),
        .target = target,
        .optimize = optimize,
    });
    const dst_mod = b.createModule(.{
        .root_source_file = b.path("src/dst/model_manager_sim.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "model_manager", .module = model_manager_mod },
        },
    });
    const dst_tests = b.addTest(.{
        .root_module = dst_mod,
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    const run_dst_tests = b.addRunArtifact(dst_tests);

    const dst_exe = b.addExecutable(.{
        .name = "z-infer-dst",
        .root_module = dst_mod,
    });
    const run_dst = b.addRunArtifact(dst_exe);

    // AOSC DST module & smoke test
    const aosc_dst_mod = b.createModule(.{
        .root_source_file = b.path("src/dst/aosc_sim.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "z_infer", .module = z_infer_mod },
        },
    });
    const aosc_dst_tests = b.addTest(.{
        .root_module = aosc_dst_mod,
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    const run_aosc_dst_tests = b.addRunArtifact(aosc_dst_tests);

    const aosc_dst_exe = b.addExecutable(.{
        .name = "z-infer-aosc-dst",
        .root_module = aosc_dst_mod,
    });
    const run_aosc_dst = b.addRunArtifact(aosc_dst_exe);

    // Jobs DST module & smoke test
    const jobs_dst_mod = b.createModule(.{
        .root_source_file = b.path("src/dst/jobs_sim.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "z_infer", .module = z_infer_mod },
        },
    });
    const jobs_dst_tests = b.addTest(.{
        .root_module = jobs_dst_mod,
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    const run_jobs_dst_tests = b.addRunArtifact(jobs_dst_tests);

    const jobs_dst_exe = b.addExecutable(.{
        .name = "z-infer-jobs-dst",
        .root_module = jobs_dst_mod,
    });
    const run_jobs_dst = b.addRunArtifact(jobs_dst_exe);

    // TTS MLP Reuse DST module & test (Wave 11 Rule 8)
    const mlp_reuse_mod = b.createModule(.{
        .root_source_file = b.path("src/models/higgs_tts_mlp_reuse.zig"),
        .target = target,
        .optimize = optimize,
    });
    const tts_mlp_reuse_dst_mod = b.createModule(.{
        .root_source_file = b.path("src/dst/tts_mlp_reuse_sim.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "higgs_tts_mlp_reuse", .module = mlp_reuse_mod },
        },
    });
    const tts_mlp_reuse_dst_tests = b.addTest(.{
        .root_module = tts_mlp_reuse_dst_mod,
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    const run_tts_mlp_reuse_dst_tests = b.addRunArtifact(tts_mlp_reuse_dst_tests);

    const tts_mlp_reuse_dst_exe = b.addExecutable(.{
        .name = "z-infer-tts-mlp-reuse-dst",
        .root_module = tts_mlp_reuse_dst_mod,
    });
    const run_tts_mlp_reuse_dst = b.addRunArtifact(tts_mlp_reuse_dst_exe);

    // Qwen3-TTS Continuous-Batching DST module & test (Wave 19 Rule 8)
    const qwen3_batch_dst_mod = b.createModule(.{
        .root_source_file = b.path("src/dst/qwen3_batch_sim.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "z_infer", .module = z_infer_mod },
        },
    });
    const qwen3_batch_dst_tests = b.addTest(.{
        .root_module = qwen3_batch_dst_mod,
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    const run_qwen3_batch_dst_tests = b.addRunArtifact(qwen3_batch_dst_tests);

    const qwen3_batch_dst_exe = b.addExecutable(.{
        .name = "z-infer-qwen3-batch-dst",
        .root_module = qwen3_batch_dst_mod,
    });
    const run_qwen3_batch_dst = b.addRunArtifact(qwen3_batch_dst_exe);

    const dst_step = b.step("dst", "Run multi-seed DST simulation suite");
    dst_step.dependOn(&run_dst.step);
    dst_step.dependOn(&run_aosc_dst.step);
    dst_step.dependOn(&run_jobs_dst.step);
    dst_step.dependOn(&run_tts_mlp_reuse_dst.step);
    dst_step.dependOn(&run_qwen3_batch_dst.step);

    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_lib_tests.step);
    test_step.dependOn(&run_exe_tests.step);
    test_step.dependOn(&run_c_api_tests.step);
    test_step.dependOn(&run_tts_mlp_reuse_dst_tests.step);
    test_step.dependOn(&run_qwen3_batch_dst_tests.step);
    test_step.dependOn(&run_dst_tests.step);
    test_step.dependOn(&run_aosc_dst_tests.step);
    test_step.dependOn(&run_jobs_dst_tests.step);

    // Release build: fixed ReleaseSafe + strip + check for build-machine path leaks
    const release_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .strip = true,
    });
    const release_exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .strip = true,
        .imports = &.{
            .{ .name = "z_infer", .module = release_mod },
        },
    });
    const release_exe = b.addExecutable(.{
        .name = "z-infer",
        .root_module = release_exe_mod,
    });
    const install_release = b.addInstallArtifact(release_exe, .{
        .dest_dir = .{ .override = .{ .custom = "release" } },
    });
    const path_check = b.addSystemCommand(&.{
        "sh", "-c",
        \\if grep -aEq '(/Users/|/tmp/|/home/)' "$1"; then
        \\  echo "ERROR: build-machine path leaked into release binary: $1" >&2
        \\  exit 1
        \\fi
        , "--",
    });
    path_check.addFileArg(release_exe.getEmittedBin());
    path_check.step.dependOn(&install_release.step);

    const release_step = b.step("release", "Build stripped ReleaseSafe binary and verify no host path leaks");
    release_step.dependOn(&path_check.step);
}
