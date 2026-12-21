//! Pure-Zig Apple Metal GPU Backend (0 C/C++, 0 Objective-C, 0 Python, 0 inline asm).
//!
//! Uses `std.DynLib` to bind `libobjc.A.dylib`, `Metal.framework`, and `Foundation.framework`
//! directly on macOS, providing zero-copy unified-memory compute dispatch for `MlxAffineLinear`
//! (4-bit and 8-bit, `group_size = 64`). On non-macOS targets, compiles cleanly and returns
//! `error.MetalUnavailable`.

const std = @import("std");
const builtin = @import("builtin");

pub const MetalError = error{
    MetalUnavailable,
    ObjCRuntimeLoadFailed,
    MetalFrameworkLoadFailed,
    DeviceCreationFailed,
    CommandQueueCreationFailed,
    ShaderCompilationFailed,
    KernelFunctionNotFound,
    PipelineCreationFailed,
    BufferCreationFailed,
    CommandBufferCreationFailed,
    CommandEncoderCreationFailed,
    UnsupportedBitWidth,
};

pub const MTLResourceStorageModeShared: usize = 0;

pub const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

const MatVecParams = extern struct {
    rows: u32,
    cols: u32,
};

/// Embedded Metal Shading Language (MSL) compute kernels for MLX affine quantized matvec
/// (`group_size = 64`, BF16 scales and biases, little-endian packed `u32` weights).
const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct MatVecParams {
    \\    uint rows;
    \\    uint cols;
    \\};
    \\
    \\kernel void mlx_affine4_matvec(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint words_per_row = (cols + 7u) >> 3u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc = 0.0f;
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 3u;
    \\        uint g = w_idx >> 3u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx = 0.0f;
    \\        float sum_x  = 0.0f;
    \\        if (col_base + 8u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                float xv = x[col_base + k];
    \\                float q  = float((w >> (k * 4u)) & 0xFu);
    \\                sum_qx = fma(q, xv, sum_qx);
    \\                sum_x += xv;
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 8u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float xv = x[col];
    \\                    float q  = float((w >> (k * 4u)) & 0xFu);
    \\                    sum_qx = fma(q, xv, sum_qx);
    \\                    sum_x += xv;
    \\                }
    \\            }
    \\        }
    \\        acc = fma(scale, sum_qx, fma(bias, sum_x, acc));
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        out[row] = total;
    \\    }
    \\}
    \\
    \\kernel void mlx_affine8_matvec(
    \\    device const uint*   weights [[buffer(0)]],
    \\    device const ushort* scales  [[buffer(1)]],
    \\    device const ushort* biases  [[buffer(2)]],
    \\    device const float*  x       [[buffer(3)]],
    \\    device float*        out     [[buffer(4)]],
    \\    constant MatVecParams& params [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint row = tgid;
    \\    if (row >= params.rows) return;
    \\
    \\    uint cols = params.cols;
    \\    uint words_per_row = (cols + 3u) >> 2u;
    \\    uint groups_per_row = (cols + 63u) >> 6u;
    \\
    \\    device const uint*   row_w = weights + row * words_per_row;
    \\    device const ushort* row_s = scales  + row * groups_per_row;
    \\    device const ushort* row_b = biases  + row * groups_per_row;
    \\
    \\    float acc = 0.0f;
    \\    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
    \\        uint w = row_w[w_idx];
    \\        uint col_base = w_idx << 2u;
    \\        uint g = w_idx >> 4u;
    \\        float scale = as_type<float>(uint(row_s[g]) << 16u);
    \\        float bias  = as_type<float>(uint(row_b[g]) << 16u);
    \\
    \\        float sum_qx = 0.0f;
    \\        float sum_x  = 0.0f;
    \\        if (col_base + 4u <= cols) {
    \\            #pragma unroll
    \\            for (uint k = 0u; k < 4u; ++k) {
    \\                float xv = x[col_base + k];
    \\                float q  = float((w >> (k * 8u)) & 0xFFu);
    \\                sum_qx = fma(q, xv, sum_qx);
    \\                sum_x += xv;
    \\            }
    \\        } else {
    \\            for (uint k = 0u; k < 4u; ++k) {
    \\                uint col = col_base + k;
    \\                if (col < cols) {
    \\                    float xv = x[col];
    \\                    float q  = float((w >> (k * 8u)) & 0xFFu);
    \\                    sum_qx = fma(q, xv, sum_qx);
    \\                    sum_x += xv;
    \\                }
    \\            }
    \\        }
    \\        acc = fma(scale, sum_qx, fma(bias, sum_x, acc));
    \\    }
    \\
    \\    float total = simd_sum(acc);
    \\    if (lane == 0u) {
    \\        out[row] = total;
    \\    }
    \\}
;

const ObjCRuntime = struct {
    pub const Id = *anyopaque;
    pub const Sel = *anyopaque;

    const SelRegisterNameFn = *const fn ([*:0]const u8) callconv(.c) Sel;
    const ObjcGetClassFn = *const fn ([*:0]const u8) callconv(.c) ?Id;
    const AutoreleasePushFn = *const fn () callconv(.c) *anyopaque;
    const AutoreleasePopFn = *const fn (*anyopaque) callconv(.c) void;
    const CreateSystemDefaultDeviceFn = *const fn () callconv(.c) ?Id;

    libobjc: std.DynLib,
    foundation_lib: std.DynLib,
    metal_lib: std.DynLib,

    sel_registerName: SelRegisterNameFn,
    objc_getClass: ObjcGetClassFn,
    objc_msgSend: *const anyopaque,
    autoreleasePoolPush: AutoreleasePushFn,
    autoreleasePoolPop: AutoreleasePopFn,
    mtlCreateSystemDefaultDevice: CreateSystemDefaultDeviceFn,

    // Cached selectors
    sel_release: Sel,
    sel_stringWithUTF8String: Sel,
    sel_newCommandQueue: Sel,
    sel_newLibraryWithSource: Sel,
    sel_newFunctionWithName: Sel,
    sel_newComputePipelineStateWithFunction: Sel,
    sel_newBufferWithLength: Sel,
    sel_newBufferWithBytes: Sel,
    sel_newBufferWithBytesNoCopy: Sel,
    sel_contents: Sel,
    sel_commandBuffer: Sel,
    sel_computeCommandEncoder: Sel,
    sel_setComputePipelineState: Sel,
    sel_setBufferOffsetAtIndex: Sel,
    sel_setBytesLengthAtIndex: Sel,
    sel_dispatchThreadgroups: Sel,
    sel_endEncoding: Sel,
    sel_commit: Sel,
    sel_waitUntilCompleted: Sel,

    nsstring_class: Id,

    fn load() MetalError!ObjCRuntime {
        var libobjc = std.DynLib.open("/usr/lib/libobjc.A.dylib") catch return MetalError.ObjCRuntimeLoadFailed;
        errdefer libobjc.close();

        var foundation_lib = std.DynLib.open("/System/Library/Frameworks/Foundation.framework/Foundation") catch return MetalError.ObjCRuntimeLoadFailed;
        errdefer foundation_lib.close();

        var metal_lib = std.DynLib.open("/System/Library/Frameworks/Metal.framework/Metal") catch return MetalError.MetalFrameworkLoadFailed;
        errdefer metal_lib.close();

        const sel_reg = libobjc.lookup(SelRegisterNameFn, "sel_registerName") orelse return MetalError.ObjCRuntimeLoadFailed;
        const get_cls = libobjc.lookup(ObjcGetClassFn, "objc_getClass") orelse return MetalError.ObjCRuntimeLoadFailed;
        const msg_send = libobjc.lookup(*const anyopaque, "objc_msgSend") orelse return MetalError.ObjCRuntimeLoadFailed;
        const pool_push = libobjc.lookup(AutoreleasePushFn, "objc_autoreleasePoolPush") orelse return MetalError.ObjCRuntimeLoadFailed;
        const pool_pop = libobjc.lookup(AutoreleasePopFn, "objc_autoreleasePoolPop") orelse return MetalError.ObjCRuntimeLoadFailed;
        const create_dev = metal_lib.lookup(CreateSystemDefaultDeviceFn, "MTLCreateSystemDefaultDevice") orelse return MetalError.MetalFrameworkLoadFailed;

        const nsstring_class = get_cls("NSString") orelse return MetalError.ObjCRuntimeLoadFailed;

        return .{
            .libobjc = libobjc,
            .foundation_lib = foundation_lib,
            .metal_lib = metal_lib,
            .sel_registerName = sel_reg,
            .objc_getClass = get_cls,
            .objc_msgSend = msg_send,
            .autoreleasePoolPush = pool_push,
            .autoreleasePoolPop = pool_pop,
            .mtlCreateSystemDefaultDevice = create_dev,
            .sel_release = sel_reg("release"),
            .sel_stringWithUTF8String = sel_reg("stringWithUTF8String:"),
            .sel_newCommandQueue = sel_reg("newCommandQueue"),
            .sel_newLibraryWithSource = sel_reg("newLibraryWithSource:options:error:"),
            .sel_newFunctionWithName = sel_reg("newFunctionWithName:"),
            .sel_newComputePipelineStateWithFunction = sel_reg("newComputePipelineStateWithFunction:error:"),
            .sel_newBufferWithLength = sel_reg("newBufferWithLength:options:"),
            .sel_newBufferWithBytes = sel_reg("newBufferWithBytes:length:options:"),
            .sel_newBufferWithBytesNoCopy = sel_reg("newBufferWithBytesNoCopy:length:options:deallocator:"),
            .sel_contents = sel_reg("contents"),
            .sel_commandBuffer = sel_reg("commandBuffer"),
            .sel_computeCommandEncoder = sel_reg("computeCommandEncoder"),
            .sel_setComputePipelineState = sel_reg("setComputePipelineState:"),
            .sel_setBufferOffsetAtIndex = sel_reg("setBuffer:offset:atIndex:"),
            .sel_setBytesLengthAtIndex = sel_reg("setBytes:length:atIndex:"),
            .sel_dispatchThreadgroups = sel_reg("dispatchThreadgroups:threadsPerThreadgroup:"),
            .sel_endEncoding = sel_reg("endEncoding"),
            .sel_commit = sel_reg("commit"),
            .sel_waitUntilCompleted = sel_reg("waitUntilCompleted"),
            .nsstring_class = nsstring_class,
        };
    }

    fn close(self: *ObjCRuntime) void {
        self.metal_lib.close();
        self.foundation_lib.close();
        self.libobjc.close();
    }

    inline fn msgSendVoid(self: *const ObjCRuntime, obj: Id, sel: Sel) void {
        const f: *const fn (Id, Sel) callconv(.c) void = @ptrCast(@alignCast(self.objc_msgSend));
        f(obj, sel);
    }

    inline fn msgSendId(self: *const ObjCRuntime, obj: Id, sel: Sel) ?Id {
        const f: *const fn (Id, Sel) callconv(.c) ?Id = @ptrCast(@alignCast(self.objc_msgSend));
        return f(obj, sel);
    }

    inline fn msgSendId1(self: *const ObjCRuntime, obj: Id, sel: Sel, a1: Id) ?Id {
        const f: *const fn (Id, Sel, Id) callconv(.c) ?Id = @ptrCast(@alignCast(self.objc_msgSend));
        return f(obj, sel, a1);
    }

    inline fn msgSendVoidId(self: *const ObjCRuntime, obj: Id, sel: Sel, a1: Id) void {
        const f: *const fn (Id, Sel, Id) callconv(.c) void = @ptrCast(@alignCast(self.objc_msgSend));
        f(obj, sel, a1);
    }

    inline fn nsString(self: *const ObjCRuntime, c_str: [*:0]const u8) ?Id {
        const f: *const fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id = @ptrCast(@alignCast(self.objc_msgSend));
        return f(self.nsstring_class, self.sel_stringWithUTF8String, c_str);
    }

    inline fn release(self: *const ObjCRuntime, obj: Id) void {
        self.msgSendVoid(obj, self.sel_release);
    }
};

pub const MetalContext = if (builtin.os.tag == .macos) struct {
    allocator: std.mem.Allocator,
    objc: ObjCRuntime,
    device: *anyopaque,
    command_queue: *anyopaque,
    library: *anyopaque,
    pipeline_4bit: *anyopaque,
    pipeline_8bit: *anyopaque,

    pub fn init(allocator: std.mem.Allocator) MetalError!MetalContext {
        var objc = try ObjCRuntime.load();
        errdefer objc.close();

        const pool = objc.autoreleasePoolPush();
        defer objc.autoreleasePoolPop(pool);

        const device = objc.mtlCreateSystemDefaultDevice() orelse return MetalError.DeviceCreationFailed;
        errdefer objc.release(device);

        const command_queue = objc.msgSendId(device, objc.sel_newCommandQueue) orelse return MetalError.CommandQueueCreationFailed;
        errdefer objc.release(command_queue);

        const src_ns = objc.nsString(msl_source.ptr) orelse return MetalError.ShaderCompilationFailed;
        var err_obj: ?*anyopaque = null;
        const newLibFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, ?*anyopaque, *?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(objc.objc_msgSend));
        const library = newLibFn(device, objc.sel_newLibraryWithSource, src_ns, null, &err_obj) orelse
            return MetalError.ShaderCompilationFailed;
        errdefer objc.release(library);

        const fn4_name = objc.nsString("mlx_affine4_matvec") orelse return MetalError.KernelFunctionNotFound;
        const fn4 = objc.msgSendId1(library, objc.sel_newFunctionWithName, fn4_name) orelse return MetalError.KernelFunctionNotFound;
        defer objc.release(fn4);

        const fn8_name = objc.nsString("mlx_affine8_matvec") orelse return MetalError.KernelFunctionNotFound;
        const fn8 = objc.msgSendId1(library, objc.sel_newFunctionWithName, fn8_name) orelse return MetalError.KernelFunctionNotFound;
        defer objc.release(fn8);

        const newPipeFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, *?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(objc.objc_msgSend));

        err_obj = null;
        const pipeline_4bit = newPipeFn(device, objc.sel_newComputePipelineStateWithFunction, fn4, &err_obj) orelse
            return MetalError.PipelineCreationFailed;
        errdefer objc.release(pipeline_4bit);

        err_obj = null;
        const pipeline_8bit = newPipeFn(device, objc.sel_newComputePipelineStateWithFunction, fn8, &err_obj) orelse
            return MetalError.PipelineCreationFailed;
        errdefer objc.release(pipeline_8bit);

        return .{
            .allocator = allocator,
            .objc = objc,
            .device = device,
            .command_queue = command_queue,
            .library = library,
            .pipeline_4bit = pipeline_4bit,
            .pipeline_8bit = pipeline_8bit,
        };
    }

    pub fn deinit(self: *MetalContext) void {
        self.objc.release(self.pipeline_8bit);
        self.objc.release(self.pipeline_4bit);
        self.objc.release(self.library);
        self.objc.release(self.command_queue);
        self.objc.release(self.device);
        self.objc.close();
        self.* = undefined;
    }

    /// Creates a zero-copy shared Metal buffer wrapping page-aligned unified memory
    /// (e.g. an `mmap`-ed `model.safetensors` region).
    pub fn createSharedBufferNoCopy(self: *MetalContext, ptr: *anyopaque, len: usize) MetalError!*anyopaque {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize, ?*anyopaque) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return f(self.device, self.objc.sel_newBufferWithBytesNoCopy, ptr, len, MTLResourceStorageModeShared, null) orelse
            MetalError.BufferCreationFailed;
    }

    /// Allocates a new shared Metal buffer of `len` bytes.
    pub fn createSharedBuffer(self: *MetalContext, len: usize) MetalError!*anyopaque {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, usize, usize) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return f(self.device, self.objc.sel_newBufferWithLength, len, MTLResourceStorageModeShared) orelse
            MetalError.BufferCreationFailed;
    }

    /// Allocates a new shared Metal buffer initialized with `len` bytes copied from `ptr`.
    pub fn createSharedBufferWithBytes(self: *MetalContext, ptr: *const anyopaque, len: usize) MetalError!*anyopaque {
        const f: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) ?*anyopaque =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        return f(self.device, self.objc.sel_newBufferWithBytes, ptr, len, MTLResourceStorageModeShared) orelse
            MetalError.BufferCreationFailed;
    }

    /// Returns the CPU-accessible pointer for a shared Metal buffer.
    pub fn bufferContents(self: *const MetalContext, buf: *anyopaque) ?*anyopaque {
        return self.objc.msgSendId(buf, self.objc.sel_contents);
    }

    /// Releases a Metal buffer created by this context.
    pub fn releaseBuffer(self: *const MetalContext, buf: *anyopaque) void {
        self.objc.release(buf);
    }

    /// Encodes a single `mlx_affine{4,8}_matvec` dispatch into an active `MTLComputeCommandEncoder`.
    pub fn encodeMatVec(
        self: *const MetalContext,
        encoder: *anyopaque,
        bits: u8,
        w_buf: *anyopaque,
        w_off: usize,
        s_buf: *anyopaque,
        s_off: usize,
        b_buf: *anyopaque,
        b_off: usize,
        x_buf: *anyopaque,
        out_buf: *anyopaque,
        rows: u32,
        cols: u32,
    ) MetalError!void {
        if (rows == 0 or cols == 0) return;

        const pipeline = switch (bits) {
            4 => self.pipeline_4bit,
            8 => self.pipeline_8bit,
            else => return MetalError.UnsupportedBitWidth,
        };

        self.objc.msgSendVoidId(encoder, self.objc.sel_setComputePipelineState, pipeline);

        const setBufFn: *const fn (*anyopaque, ObjCRuntime.Sel, *anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, w_buf, w_off, 0);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, s_buf, s_off, 1);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, b_buf, b_off, 2);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, x_buf, 0, 3);
        setBufFn(encoder, self.objc.sel_setBufferOffsetAtIndex, out_buf, 0, 4);

        const params = MatVecParams{ .rows = rows, .cols = cols };
        const setBytesFn: *const fn (*anyopaque, ObjCRuntime.Sel, *const anyopaque, usize, usize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        setBytesFn(encoder, self.objc.sel_setBytesLengthAtIndex, &params, @sizeOf(MatVecParams), 5);

        const dispatchFn: *const fn (*anyopaque, ObjCRuntime.Sel, MTLSize, MTLSize) callconv(.c) void =
            @ptrCast(@alignCast(self.objc.objc_msgSend));
        const grid = MTLSize{ .width = rows, .height = 1, .depth = 1 };
        const tg = MTLSize{ .width = 32, .height = 1, .depth = 1 };
        dispatchFn(encoder, self.objc.sel_dispatchThreadgroups, grid, tg);
    }

    /// Dispatches a single `mlx_affine{4,8}_matvec` kernel and waits for completion.
    pub fn dispatchMatVec(
        self: *MetalContext,
        bits: u8,
        w_buf: *anyopaque,
        w_off: usize,
        s_buf: *anyopaque,
        s_off: usize,
        b_buf: *anyopaque,
        b_off: usize,
        x_buf: *anyopaque,
        out_buf: *anyopaque,
        rows: u32,
        cols: u32,
    ) MetalError!void {
        if (rows == 0 or cols == 0) return;

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse
            return MetalError.CommandBufferCreationFailed;
        const encoder = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse
            return MetalError.CommandEncoderCreationFailed;

        try self.encodeMatVec(encoder, bits, w_buf, w_off, s_buf, s_off, b_buf, b_off, x_buf, out_buf, rows, cols);

        self.objc.msgSendVoid(encoder, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);
    }
    /// Dispatches 2 `mlx_affine{4,8}_matvec` kernels sharing the same input `x_buf` in a single
    /// `MTLCommandBuffer` (1 GPU sync instead of 2).
    pub fn dispatchMatVec2(
        self: *MetalContext,
        bits: u8,
        w_buf: *anyopaque,
        w0_off: usize,
        s0_off: usize,
        b0_off: usize,
        out0_buf: *anyopaque,
        rows0: u32,
        w1_off: usize,
        s1_off: usize,
        b1_off: usize,
        out1_buf: *anyopaque,
        rows1: u32,
        x_buf: *anyopaque,
        cols: u32,
    ) MetalError!void {
        if (cols == 0) return;

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse
            return MetalError.CommandBufferCreationFailed;
        const encoder = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse
            return MetalError.CommandEncoderCreationFailed;

        try self.encodeMatVec(encoder, bits, w_buf, w0_off, w_buf, s0_off, w_buf, b0_off, x_buf, out0_buf, rows0, cols);
        try self.encodeMatVec(encoder, bits, w_buf, w1_off, w_buf, s1_off, w_buf, b1_off, x_buf, out1_buf, rows1, cols);

        self.objc.msgSendVoid(encoder, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);
    }

    /// Dispatches 3 `mlx_affine{4,8}_matvec` kernels sharing the same input `x_buf` in a single
    /// `MTLCommandBuffer` (1 GPU sync instead of 3).
    pub fn dispatchMatVec3(
        self: *MetalContext,
        bits: u8,
        w_buf: *anyopaque,
        w0_off: usize,
        s0_off: usize,
        b0_off: usize,
        out0_buf: *anyopaque,
        rows0: u32,
        w1_off: usize,
        s1_off: usize,
        b1_off: usize,
        out1_buf: *anyopaque,
        rows1: u32,
        w2_off: usize,
        s2_off: usize,
        b2_off: usize,
        out2_buf: *anyopaque,
        rows2: u32,
        x_buf: *anyopaque,
        cols: u32,
    ) MetalError!void {
        if (cols == 0) return;

        const pool = self.objc.autoreleasePoolPush();
        defer self.objc.autoreleasePoolPop(pool);

        const cmd_buf = self.objc.msgSendId(self.command_queue, self.objc.sel_commandBuffer) orelse
            return MetalError.CommandBufferCreationFailed;
        const encoder = self.objc.msgSendId(cmd_buf, self.objc.sel_computeCommandEncoder) orelse
            return MetalError.CommandEncoderCreationFailed;

        try self.encodeMatVec(encoder, bits, w_buf, w0_off, w_buf, s0_off, w_buf, b0_off, x_buf, out0_buf, rows0, cols);
        try self.encodeMatVec(encoder, bits, w_buf, w1_off, w_buf, s1_off, w_buf, b1_off, x_buf, out1_buf, rows1, cols);
        try self.encodeMatVec(encoder, bits, w_buf, w2_off, w_buf, s2_off, w_buf, b2_off, x_buf, out2_buf, rows2, cols);

        self.objc.msgSendVoid(encoder, self.objc.sel_endEncoding);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_commit);
        self.objc.msgSendVoid(cmd_buf, self.objc.sel_waitUntilCompleted);
    }
} else struct {
    pub fn init(_: std.mem.Allocator) MetalError!MetalContext {
        return MetalError.MetalUnavailable;
    }

    pub fn deinit(_: *MetalContext) void {}

    pub fn createSharedBufferNoCopy(_: *MetalContext, _: *anyopaque, _: usize) MetalError!*anyopaque {
        return MetalError.MetalUnavailable;
    }

    pub fn createSharedBuffer(_: *MetalContext, _: usize) MetalError!*anyopaque {
        return MetalError.MetalUnavailable;
    }

    pub fn createSharedBufferWithBytes(_: *MetalContext, _: *const anyopaque, _: usize) MetalError!*anyopaque {
        return MetalError.MetalUnavailable;
    }

    pub fn bufferContents(_: *const MetalContext, _: *anyopaque) ?*anyopaque {
        return null;
    }

    pub fn releaseBuffer(_: *const MetalContext, _: *anyopaque) void {}

    pub fn dispatchMatVec(
        _: *MetalContext,
        _: u8,
        _: *anyopaque,
        _: usize,
        _: *anyopaque,
        _: usize,
        _: *anyopaque,
        _: usize,
        _: *anyopaque,
        _: *anyopaque,
        _: u32,
        _: u32,
    ) MetalError!void {
        return MetalError.MetalUnavailable;
    }

    pub fn dispatchMatVec2(
        _: *MetalContext,
        _: u8,
        _: *anyopaque,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: *anyopaque,
        _: u32,
    ) MetalError!void {
        return MetalError.MetalUnavailable;
    }

    pub fn dispatchMatVec3(
        _: *MetalContext,
        _: u8,
        _: *anyopaque,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: usize,
        _: usize,
        _: usize,
        _: *anyopaque,
        _: u32,
        _: *anyopaque,
        _: u32,
    ) MetalError!void {
        return MetalError.MetalUnavailable;
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    return @truncate(bits >> 16);
}

fn bf16ToF32(val: u16) f32 {
    return @bitCast(@as(u32, val) << 16);
}

fn cpuRefAffineMatVec(
    bits: u8,
    weights: []const u32,
    scales: []const u16,
    biases: []const u16,
    x: []const f32,
    out: []f32,
    rows: usize,
    cols: usize,
) void {
    const group_size: usize = 64;
    const groups_per_row = (cols + group_size - 1) / group_size;
    const vals_per_word: usize = if (bits == 4) 8 else 4;
    const words_per_row = (cols + vals_per_word - 1) / vals_per_word;
    const mask: u32 = if (bits == 4) 0xF else 0xFF;

    for (0..rows) |r| {
        var acc: f32 = 0.0;
        for (0..cols) |c| {
            const w = weights[r * words_per_row + (c / vals_per_word)];
            const shift: u5 = @intCast((c % vals_per_word) * @as(usize, bits));
            const q: f32 = @floatFromInt((w >> shift) & mask);
            const g = c / group_size;
            const scale = bf16ToF32(scales[r * groups_per_row + g]);
            const bias = bf16ToF32(biases[r * groups_per_row + g]);
            acc += (q * scale + bias) * x[c];
        }
        out[r] = acc;
    }
}

test "metal: mlx_affine4_matvec and mlx_affine8_matvec parity vs CPU" {
    if (builtin.os.tag != .macos) {
        try std.testing.expectError(MetalError.MetalUnavailable, MetalContext.init(std.testing.allocator));
        return;
    }

    const allocator = std.testing.allocator;
    var ctx = try MetalContext.init(allocator);
    defer ctx.deinit();

    const rows: usize = 256;
    const cols: usize = 256;
    const group_size: usize = 64;
    const groups_per_row = cols / group_size;

    var prng = std.Random.DefaultPrng.init(0x5A17_0008);
    const rand = prng.random();

    // Shared input vector x
    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    for (x) |*v| v.* = (rand.float(f32) * 2.0) - 1.0;

    // Shared scales & biases (BF16)
    const scales = try allocator.alloc(u16, rows * groups_per_row);
    defer allocator.free(scales);
    const biases = try allocator.alloc(u16, rows * groups_per_row);
    defer allocator.free(biases);
    for (scales) |*s| s.* = f32ToBf16((rand.float(f32) * 0.2) + 0.01);
    for (biases) |*b| b.* = f32ToBf16((rand.float(f32) * 0.4) - 0.2);

    const x_buf = try ctx.createSharedBufferWithBytes(x.ptr, x.len * @sizeOf(f32));
    defer ctx.releaseBuffer(x_buf);
    const s_buf = try ctx.createSharedBufferWithBytes(scales.ptr, scales.len * @sizeOf(u16));
    defer ctx.releaseBuffer(s_buf);
    const b_buf = try ctx.createSharedBufferWithBytes(biases.ptr, biases.len * @sizeOf(u16));
    defer ctx.releaseBuffer(b_buf);
    const out_buf = try ctx.createSharedBuffer(rows * @sizeOf(f32));
    defer ctx.releaseBuffer(out_buf);

    const cpu_out = try allocator.alloc(f32, rows);
    defer allocator.free(cpu_out);

    // --- 4-bit test ---
    {
        const words_per_row = cols / 8;
        const w4 = try allocator.alloc(u32, rows * words_per_row);
        defer allocator.free(w4);
        for (w4) |*w| w.* = rand.int(u32);

        const w4_buf = try ctx.createSharedBufferWithBytes(w4.ptr, w4.len * @sizeOf(u32));
        defer ctx.releaseBuffer(w4_buf);

        try ctx.dispatchMatVec(4, w4_buf, 0, s_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols));
        cpuRefAffineMatVec(4, w4, scales, biases, x, cpu_out, rows, cols);

        const gpu_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));
        var max_diff: f32 = 0.0;
        for (0..rows) |r| {
            const diff = @abs(gpu_ptr[r] - cpu_out[r]);
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff < 1e-4);
    }

    // --- 8-bit test ---
    {
        const scales8 = try allocator.alloc(u16, rows * groups_per_row);
        defer allocator.free(scales8);
        for (scales8) |*s| s.* = f32ToBf16((rand.float(f32) * 0.01) + 0.001);
        const s8_buf = try ctx.createSharedBufferWithBytes(scales8.ptr, scales8.len * @sizeOf(u16));
        defer ctx.releaseBuffer(s8_buf);

        const words_per_row = cols / 4;
        const w8 = try allocator.alloc(u32, rows * words_per_row);
        defer allocator.free(w8);
        for (w8) |*w| w.* = rand.int(u32);

        const w8_buf = try ctx.createSharedBufferWithBytes(w8.ptr, w8.len * @sizeOf(u32));
        defer ctx.releaseBuffer(w8_buf);

        try ctx.dispatchMatVec(8, w8_buf, 0, s8_buf, 0, b_buf, 0, x_buf, out_buf, @intCast(rows), @intCast(cols));
        cpuRefAffineMatVec(8, w8, scales8, biases, x, cpu_out, rows, cols);

        const gpu_ptr: [*]const f32 = @ptrCast(@alignCast(ctx.bufferContents(out_buf).?));
        var max_diff: f32 = 0.0;
        for (0..rows) |r| {
            const diff = @abs(gpu_ptr[r] - cpu_out[r]);
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff < 1e-4);
    }
}
