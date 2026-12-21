//! Pure-Zig VoxLingua107 ECAPA-TDNN Language Identification model (GGUF v3).
//!
//! Architecture (`general.architecture == "ecapa_tdnn"`):
//!   16 kHz PCM -> Hamming Log-Mel (`sentence_mean` norm)
//!   -> Stage 0: TDNNBlock (Conv1d k=5, d=1 + ReLU + BN)
//!   -> Stages 1..3: SE-Res2Net blocks (tdnn1 k=1 -> S-chunk dilated Res2Net k=3, d={2,3,4}
//!      -> tdnn2 k=1 -> Squeeze-Excitation channel gating + residual)
//!   -> MFA (mfa.w1/w2/w3 concat + ReLU + BN)
//!   -> Attentive Statistics Pooling (ASP: global mean/std concat -> asp.tdnn + tanh
//!      -> asp.attn + time softmax -> weighted mean & weighted std [2 * Cm])
//!   -> FC (`2 * Cm -> embedding_dim`)
//!   -> Classifier (`cls.l1` + ReLU -> `cls.out` -> softmax -> top-K sorted descending)
//!
//! 0 C/C++, 0 Python, 0 inline asm.

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const audio = @import("../core/audio.zig");
const kernels = @import("../core/kernels.zig");
const conformer = @import("../core/conformer.zig");

const GenericGguf = gguf.GenericGguf;
const TensorView = gguf.TensorView;
const WeightMatrix = conformer.WeightMatrix;
const PackedAct4 = kernels.PackedAct4;

// ============================================================================
// 1. Hyperparameters & Output Types
// ============================================================================

pub const EcapaHParams = struct {
    mel_n_fft: u32 = 400,
    mel_hop: u32 = 160,
    mel_n_mels: u32 = 60,
    mel_log_clamp_min: f32 = 1e-10,
    mel_top_db: f32 = 80.0,
    channels: u32 = 1024,
    mfa_channels: u32 = 3072,
    dilations: [3]u32 = .{ 2, 3, 4 },
    res2net_scale: u32 = 8,
    se_channels: u32 = 128,
    attention_channels: u32 = 128,
    embedding_dim: u32 = 256,
    cls_hidden: u32 = 512,
    cls_leaky_slope: f32 = 0.01,
    n_classes: u32 = 107,
    asp_eps: f32 = 1e-12,

    pub fn fromGguf(g: *const GenericGguf) !EcapaHParams {
        const arch = g.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "ecapa_tdnn")) {
            return error.UnsupportedArchitecture;
        }

        var hp = EcapaHParams{
            .mel_n_fft = getMetaU32(g, "stt.frontend.n_fft", "ecapa_tdnn.mel_n_fft", 400),
            .mel_hop = getMetaU32(g, "stt.frontend.hop_length", "ecapa_tdnn.mel_hop", 160),
            .mel_n_mels = getMetaU32(g, "stt.frontend.num_mels", "ecapa_tdnn.mel_n_mels", 60),
            .mel_log_clamp_min = getMetaF32(g, "stt.frontend.log_clamp_min", "ecapa_tdnn.log_clamp_min", 1e-10),
            .mel_top_db = getMetaF32(g, "stt.frontend.top_db", "ecapa_tdnn.top_db", 80.0),
            .channels = getMetaU32(g, "ecapa_tdnn.channels", "channels", 1024),
            .mfa_channels = getMetaU32(g, "ecapa_tdnn.mfa_channels", "mfa_channels", 3072),
            .res2net_scale = getMetaU32(g, "stt.ecapa_tdnn.res2net_scale", "ecapa_tdnn.res2net_scale", 8),
            .se_channels = getMetaU32(g, "stt.ecapa_tdnn.se_channels", "ecapa_tdnn.se_channels", 128),
            .attention_channels = getMetaU32(g, "stt.ecapa_tdnn.attention_channels", "ecapa_tdnn.attention_channels", 128),
            .embedding_dim = getMetaU32(g, "stt.ecapa_tdnn.embedding_dim", "ecapa_tdnn.embedding_dim", 256),
            .cls_hidden = getMetaU32(g, "stt.ecapa_tdnn.classifier_hidden", "ecapa_tdnn.cls_hidden", 512),
            .cls_leaky_slope = getMetaF32(g, "stt.ecapa_tdnn.classifier_leaky_slope", "ecapa_tdnn.cls_leaky_slope", 0.01),
            .n_classes = getMetaU32(g, "ecapa_tdnn.n_classes", "n_classes", 107),
            .asp_eps = getMetaF32(g, "stt.ecapa_tdnn.asp_eps", "ecapa_tdnn.asp_eps", 1e-12),
        };

        var ch_buf: [8]i32 = undefined;
        if (findGgufI32Array(g.bytes, "stt.ecapa_tdnn.channels", &ch_buf)) |n_ch| {
            if (n_ch >= 5 and ch_buf[0] > 0 and ch_buf[4] > 0) {
                hp.channels = @intCast(ch_buf[0]);
                hp.mfa_channels = @intCast(ch_buf[4]);
            }
        }

        var dil_buf: [8]i32 = undefined;
        if (findGgufI32Array(g.bytes, "stt.ecapa_tdnn.dilations", &dil_buf)) |n_dil| {
            if (n_dil >= 4 and dil_buf[1] > 0 and dil_buf[2] > 0 and dil_buf[3] > 0) {
                hp.dilations = .{
                    @intCast(dil_buf[1]),
                    @intCast(dil_buf[2]),
                    @intCast(dil_buf[3]),
                };
            }
        }

        if (findGgufStringArrayLen(g.bytes, "stt.langid.labels.codes")) |n_lbl| {
            if (n_lbl > 0) hp.n_classes = @intCast(n_lbl);
        } else if (g.getTensor("cls.out.bias")) |tv| {
            if (tv.dims[0] > 0) hp.n_classes = @intCast(tv.dims[0]);
        }

        if (hp.mel_n_fft == 0 or hp.mel_hop == 0 or hp.mel_n_mels == 0) return error.InvalidHParams;
        if (hp.channels == 0 or hp.mfa_channels == 0) return error.InvalidHParams;
        if (hp.res2net_scale < 2 or hp.channels % hp.res2net_scale != 0) return error.InvalidHParams;
        if (hp.se_channels == 0 or hp.attention_channels == 0) return error.InvalidHParams;
        if (hp.embedding_dim == 0 or hp.cls_hidden == 0 or hp.n_classes == 0) return error.InvalidHParams;
        if (!std.math.isFinite(hp.asp_eps) or hp.asp_eps <= 0.0) return error.InvalidHParams;

        return hp;
    }
};

const GgufScanCursor = struct {
    buf: []const u8,
    pos: usize = 0,

    fn readBytes(self: *GgufScanCursor, n: usize) ?[]const u8 {
        if (self.pos + n > self.buf.len) return null;
        const s = self.buf[self.pos .. self.pos + n];
        self.pos += n;
        return s;
    }

    fn readInt(self: *GgufScanCursor, comptime T: type) ?T {
        const b = self.readBytes(@sizeOf(T)) orelse return null;
        return std.mem.readInt(T, b[0..@sizeOf(T)], .little);
    }

    fn readStr(self: *GgufScanCursor) ?[]const u8 {
        const len = self.readInt(u64) orelse return null;
        const n = std.math.cast(usize, len) orelse return null;
        return self.readBytes(n);
    }

    fn skipVal(self: *GgufScanCursor, vtype: u32) bool {
        return switch (vtype) {
            0, 1, 7 => self.readBytes(1) != null,
            2, 3 => self.readBytes(2) != null,
            4, 5, 6 => self.readBytes(4) != null,
            10, 11, 12 => self.readBytes(8) != null,
            8 => self.readStr() != null,
            9 => blk: {
                const et = self.readInt(u32) orelse break :blk false;
                const len = self.readInt(u64) orelse break :blk false;
                var i: u64 = 0;
                while (i < len) : (i += 1) {
                    if (!self.skipVal(et)) break :blk false;
                }
                break :blk true;
            },
            else => false,
        };
    }
};

fn findGgufI32Array(bytes: []const u8, target_key: []const u8, out: []i32) ?usize {
    var c = GgufScanCursor{ .buf = bytes };
    _ = c.readBytes(4) orelse return null; // magic
    _ = c.readInt(u32) orelse return null; // version
    _ = c.readInt(u64) orelse return null; // n_tensors
    const n_kv = c.readInt(u64) orelse return null;
    var i: u64 = 0;
    while (i < n_kv) : (i += 1) {
        const key = c.readStr() orelse return null;
        const vtype = c.readInt(u32) orelse return null;
        if (vtype == 9 and std.mem.eql(u8, key, target_key)) {
            const et = c.readInt(u32) orelse return null;
            const len = c.readInt(u64) orelse return null;
            if (et != 5 and et != 4) return null;
            const n: usize = @min(std.math.cast(usize, len) orelse return null, out.len);
            for (0..n) |j| {
                out[j] = if (et == 5) (c.readInt(i32) orelse return null) else @intCast(c.readInt(u32) orelse return null);
            }
            return n;
        }
        if (!c.skipVal(vtype)) return null;
    }
    return null;
}

fn findGgufStringArrayLen(bytes: []const u8, target_key: []const u8) ?usize {
    var c = GgufScanCursor{ .buf = bytes };
    _ = c.readBytes(4) orelse return null;
    _ = c.readInt(u32) orelse return null;
    _ = c.readInt(u64) orelse return null;
    const n_kv = c.readInt(u64) orelse return null;
    var i: u64 = 0;
    while (i < n_kv) : (i += 1) {
        const key = c.readStr() orelse return null;
        const vtype = c.readInt(u32) orelse return null;
        if (vtype == 9 and std.mem.eql(u8, key, target_key)) {
            const et = c.readInt(u32) orelse return null;
            const len = c.readInt(u64) orelse return null;
            if (et != 8) return null;
            return std.math.cast(usize, len);
        }
        if (!c.skipVal(vtype)) return null;
    }
    return null;
}

fn readGgufStringArray(allocator: std.mem.Allocator, bytes: []const u8, target_key: []const u8) !?[][]u8 {
    var c = GgufScanCursor{ .buf = bytes };
    _ = c.readBytes(4) orelse return null;
    _ = c.readInt(u32) orelse return null;
    _ = c.readInt(u64) orelse return null;
    const n_kv = c.readInt(u64) orelse return null;
    var i: u64 = 0;
    while (i < n_kv) : (i += 1) {
        const key = c.readStr() orelse return null;
        const vtype = c.readInt(u32) orelse return null;
        if (vtype == 9 and std.mem.eql(u8, key, target_key)) {
            const et = c.readInt(u32) orelse return null;
            const len = c.readInt(u64) orelse return null;
            if (et != 8) return null;
            const n = std.math.cast(usize, len) orelse return null;
            const arr = try allocator.alloc([]u8, n);
            var inited: usize = 0;
            errdefer {
                for (arr[0..inited]) |s| allocator.free(s);
                allocator.free(arr);
            }
            for (0..n) |j| {
                const s = c.readStr() orelse return error.TruncatedGgufFile;
                arr[j] = try allocator.dupe(u8, s);
                inited += 1;
            }
            return arr;
        }
        if (!c.skipVal(vtype)) return null;
    }
    return null;
}

fn getMetaU32(g: *const GenericGguf, primary: []const u8, fallback: []const u8, default: u32) u32 {
    if (g.metadata.contains(primary)) return g.getU32(primary, default);
    return g.getU32(fallback, default);
}

fn getMetaF32(g: *const GenericGguf, primary: []const u8, fallback: []const u8, default: f32) f32 {
    if (g.metadata.contains(primary)) return g.getF32(primary, default);
    return g.getF32(fallback, default);
}

pub const LangPrediction = struct {
    label: []const u8,
    class_id: u32,
    prob: f32,
};

// ============================================================================
// 2. Weight Structures
// ============================================================================

const TdnnWeights = struct {
    /// Repacked `[out_c, k, in_c]` for contiguous SIMD dot products over `in_c`.
    weight: []f32,
    bias: []f32,
    bn_scale: []f32,
    bn_shift: []f32,
    out_c: usize,
    in_c: usize,
    k: usize,

    fn deinit(self: *TdnnWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        allocator.free(self.bias);
        allocator.free(self.bn_scale);
        allocator.free(self.bn_shift);
    }
};

const Tdnn1x1Weights = struct {
    /// Zero-copy `[out_c, in_c]` (supports F32, F16, Q8_0, Q5_0 directly).
    weight: WeightMatrix,
    bias: []f32,
    bn_scale: []f32,
    bn_shift: []f32,

    fn deinit(self: *Tdnn1x1Weights, allocator: std.mem.Allocator) void {
        allocator.free(self.bias);
        allocator.free(self.bn_scale);
        allocator.free(self.bn_shift);
    }
};

const LinearWeights = struct {
    /// Zero-copy `[out_c, in_c]` (supports F32, F16, Q8_0, Q5_0 directly).
    weight: WeightMatrix,
    bias: []f32,

    fn deinit(self: *LinearWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.bias);
    }
};

const SeRes2NetWeights = struct {
    tdnn1: Tdnn1x1Weights,
    res2: []TdnnWeights, // length = res2net_scale - 1
    tdnn2: Tdnn1x1Weights,
    se_c1: LinearWeights,
    se_c2: LinearWeights,
    dilation: usize,

    fn deinit(self: *SeRes2NetWeights, allocator: std.mem.Allocator) void {
        self.tdnn1.deinit(allocator);
        for (self.res2) |*r| r.deinit(allocator);
        allocator.free(self.res2);
        self.tdnn2.deinit(allocator);
        self.se_c1.deinit(allocator);
        self.se_c2.deinit(allocator);
    }
};

// ============================================================================
// 3. Tensor Loading Helpers
// ============================================================================

fn copyTensorToF32(allocator: std.mem.Allocator, tv: TensorView) ![]f32 {
    if (tv.dtype == .q8_0) {
        const ne = try tv.numElements();
        if (ne % 32 != 0) return error.InvalidTensorShape;
        const n_blocks = ne / 32;
        const nbytes = n_blocks * @sizeOf(gguf.BlockQ8_0);
        if (tv.data.len < nbytes) return error.TruncatedTensorData;
        const out = try allocator.alloc(f32, ne);
        const blocks = tv.asQ8_0Ptr();
        for (0..n_blocks) |bi| {
            const blk = blocks[bi];
            const scale: f32 = @floatCast(blk.d);
            const base = bi * 32;
            for (0..32) |j| {
                out[base + j] = scale * @as(f32, @floatFromInt(blk.qs[j]));
            }
        }
        return out;
    }
    return tv.copyToF32(allocator);
}

fn loadTensorExact(
    allocator: std.mem.Allocator,
    g: *const GenericGguf,
    name: []const u8,
    expected_elems: usize,
) ![]f32 {
    const tv = g.getTensor(name) orelse return error.MissingTensor;
    const ne = try tv.numElements();
    if (ne != expected_elems) return error.InvalidTensorShape;
    return copyTensorToF32(allocator, tv);
}

fn loadOptionalTensor(
    allocator: std.mem.Allocator,
    g: *const GenericGguf,
    name: []const u8,
    expected_elems: usize,
    fill_val: f32,
) ![]f32 {
    if (g.getTensor(name)) |tv| {
        const ne = try tv.numElements();
        if (ne != expected_elems) return error.InvalidTensorShape;
        return copyTensorToF32(allocator, tv);
    }
    const buf = try allocator.alloc(f32, expected_elems);
    @memset(buf, fill_val);
    return buf;
}

/// Repack Conv1d weight from GGUF `[k, out_c, in_c]` (dims `(in_c, out_c, k)`)
/// to `[out_c, k, in_c]` for contiguous SIMD dot products over `in_c`.
fn repackConv1d(
    allocator: std.mem.Allocator,
    raw: []const f32,
    out_c: usize,
    in_c: usize,
    k: usize,
) ![]f32 {
    if (k == 1) {
        const out = try allocator.alloc(f32, raw.len);
        @memcpy(out, raw);
        return out;
    }
    const out = try allocator.alloc(f32, out_c * k * in_c);
    for (0..out_c) |oc| {
        for (0..k) |ki| {
            const src_base = (ki * out_c + oc) * in_c;
            const dst_base = (oc * k + ki) * in_c;
            @memcpy(out[dst_base .. dst_base + in_c], raw[src_base .. src_base + in_c]);
        }
    }
    return out;
}

fn loadTdnn(
    allocator: std.mem.Allocator,
    g: *const GenericGguf,
    conv_prefix: []const u8,
    bn_prefix: []const u8,
    out_c: usize,
    in_c: usize,
    k: usize,
) !TdnnWeights {
    var name_buf: [128]u8 = undefined;

    const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{conv_prefix});
    const raw_w = try loadTensorExact(allocator, g, w_name, out_c * in_c * k);
    defer allocator.free(raw_w);
    const weight = try repackConv1d(allocator, raw_w, out_c, in_c, k);
    errdefer allocator.free(weight);

    const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{conv_prefix});
    const bias = try loadOptionalTensor(allocator, g, b_name, out_c, 0.0);
    errdefer allocator.free(bias);

    const s_name = try std.fmt.bufPrint(&name_buf, "{s}.bn.scale", .{bn_prefix});
    const bn_scale = try loadOptionalTensor(allocator, g, s_name, out_c, 1.0);
    errdefer allocator.free(bn_scale);

    const sh_name = try std.fmt.bufPrint(&name_buf, "{s}.bn.shift", .{bn_prefix});
    const bn_shift = try loadOptionalTensor(allocator, g, sh_name, out_c, 0.0);
    errdefer allocator.free(bn_shift);

    return .{
        .weight = weight,
        .bias = bias,
        .bn_scale = bn_scale,
        .bn_shift = bn_shift,
        .out_c = out_c,
        .in_c = in_c,
        .k = k,
    };
}

fn loadWeightMatrix(
    g: *const GenericGguf,
    name: []const u8,
    out_c: usize,
    in_c: usize,
) !WeightMatrix {
    const tv = g.getTensor(name) orelse return error.MissingTensor;
    return WeightMatrix.fromTensorView(tv, out_c, in_c);
}

fn loadTdnn1x1(
    allocator: std.mem.Allocator,
    g: *const GenericGguf,
    conv_prefix: []const u8,
    bn_prefix: []const u8,
    out_c: usize,
    in_c: usize,
) !Tdnn1x1Weights {
    var name_buf: [128]u8 = undefined;

    const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{conv_prefix});
    const weight = try loadWeightMatrix(g, w_name, out_c, in_c);

    const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{conv_prefix});
    const bias = try loadOptionalTensor(allocator, g, b_name, out_c, 0.0);
    errdefer allocator.free(bias);

    const s_name = try std.fmt.bufPrint(&name_buf, "{s}.bn.scale", .{bn_prefix});
    const bn_scale = try loadOptionalTensor(allocator, g, s_name, out_c, 1.0);
    errdefer allocator.free(bn_scale);

    const sh_name = try std.fmt.bufPrint(&name_buf, "{s}.bn.shift", .{bn_prefix});
    const bn_shift = try loadOptionalTensor(allocator, g, sh_name, out_c, 0.0);
    errdefer allocator.free(bn_shift);

    return .{
        .weight = weight,
        .bias = bias,
        .bn_scale = bn_scale,
        .bn_shift = bn_shift,
    };
}

fn loadLinear(
    allocator: std.mem.Allocator,
    g: *const GenericGguf,
    prefix: []const u8,
    out_c: usize,
    in_c: usize,
) !LinearWeights {
    var name_buf: [128]u8 = undefined;

    const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{prefix});
    const weight = try loadWeightMatrix(g, w_name, out_c, in_c);

    const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{prefix});
    const bias = try loadOptionalTensor(allocator, g, b_name, out_c, 0.0);
    errdefer allocator.free(bias);

    return .{
        .weight = weight,
        .bias = bias,
    };
}

// ============================================================================
// 4. SIMD Math & Layer Primitives (0 C/C++, 0 inline asm)
// ============================================================================

inline fn dotF32(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    var acc0: @Vector(4, f32) = @splat(0.0);
    var acc1: @Vector(4, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const a0: @Vector(4, f32) = a[i..][0..4].*;
        const b0: @Vector(4, f32) = b[i..][0..4].*;
        const a1: @Vector(4, f32) = a[i + 4 ..][0..4].*;
        const b1: @Vector(4, f32) = b[i + 4 ..][0..4].*;
        acc0 += a0 * b0;
        acc1 += a1 * b1;
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn tanhF32(x: f32) f32 {
    const ax = @abs(x);
    const e = @exp(-2.0 * ax);
    const mag = (1.0 - e) / (1.0 + e);
    return if (x < 0.0) -mag else mag;
}

/// Conv1d (same-padded with reflect/zero clamp) + ReLU + BN (scale/shift).
/// `input`: `[T, in_c]`, `output`: `[T, out_c]`.
fn runTdnn(
    input: []const f32,
    output: []f32,
    t_len: usize,
    w: *const TdnnWeights,
    dilation: usize,
) void {
    const in_c = w.in_c;
    const out_c = w.out_c;
    const k = w.k;
    const half_k: isize = @intCast((k - 1) / 2);
    const dil_i: isize = @intCast(dilation);
    const t_max: isize = @intCast(t_len);

    for (0..t_len) |t| {
        const t_i: isize = @intCast(t);
        const out_row = output[t * out_c .. (t + 1) * out_c];
        for (0..out_c) |oc| {
            var acc: f32 = w.bias[oc];
            const w_oc_base = oc * k * in_c;
            for (0..k) |ki| {
                const off = (@as(isize, @intCast(ki)) - half_k) * dil_i;
                const src_t = t_i + off;
                if (src_t >= 0 and src_t < t_max) {
                    const ut: usize = @intCast(src_t);
                    const in_row = input[ut * in_c .. (ut + 1) * in_c];
                    const w_row = w.weight[w_oc_base + ki * in_c .. w_oc_base + (ki + 1) * in_c];
                    acc += dotF32(in_row, w_row);
                }
            }
            const relu_v: f32 = if (acc > 0.0) acc else 0.0;
            out_row[oc] = relu_v * w.bn_scale[oc] + w.bn_shift[oc];
        }
    }
}

fn maybePack(
    packed_buf: []PackedAct4,
    x_mat: []const f32,
    n_tokens: usize,
    in_dim: usize,
    needed: bool,
) ?[]const PackedAct4 {
    if (!needed or in_dim % 32 != 0 or packed_buf.len == 0) return null;
    const n_blocks = in_dim / 32;
    const n_chunks = (n_tokens + 3) / 4;
    const count = n_chunks * n_blocks;
    if (count > packed_buf.len) return null;
    kernels.quantizeMatrixPacked4(x_mat.ptr, packed_buf.ptr, n_tokens, in_dim);
    return packed_buf[0..count];
}

fn applyReluBnInPlace(
    data: []f32,
    t_len: usize,
    out_c: usize,
    bn_scale: []const f32,
    bn_shift: []const f32,
) void {
    const V4 = @Vector(4, f32);
    const zeros: V4 = @splat(0.0);
    for (0..t_len) |t| {
        const row = data[t * out_c .. (t + 1) * out_c];
        var ch: usize = 0;
        while (ch + 4 <= out_c) : (ch += 4) {
            const v: V4 = row[ch..][0..4].*;
            const relu_v = @max(v, zeros);
            const sc: V4 = bn_scale[ch..][0..4].*;
            const sh: V4 = bn_shift[ch..][0..4].*;
            row[ch..][0..4].* = @mulAdd(V4, relu_v, sc, sh);
        }
        while (ch < out_c) : (ch += 1) {
            const relu_v: f32 = if (row[ch] > 0.0) row[ch] else 0.0;
            row[ch] = relu_v * bn_scale[ch] + bn_shift[ch];
        }
    }
}

fn runTdnn1x1(
    pool: ?*kernels.ThreadPool,
    input: []const f32,
    packed_buf: []PackedAct4,
    output: []f32,
    t_len: usize,
    w: *const Tdnn1x1Weights,
) void {
    const packed_x = maybePack(packed_buf, input, t_len, w.weight.in_dim, w.weight.needsPacked());
    w.weight.matMul(pool, output, input, packed_x, t_len, w.bias);
    applyReluBnInPlace(output, t_len, w.weight.out_dim, w.bn_scale, w.bn_shift);
}

/// Linear projection `y = x W^T + b` for a single vector via zero-copy `WeightMatrix`.
fn runLinearVec(
    pool: ?*kernels.ThreadPool,
    input: []const f32,
    packed_buf: []PackedAct4,
    output: []f32,
    w: *const LinearWeights,
) void {
    const packed_x = maybePack(packed_buf, input, 1, w.weight.in_dim, w.weight.needsPacked());
    w.weight.matMul(pool, output, input, packed_x, 1, w.bias);
}

/// Softmax over a contiguous slice in-place (numerically stable).
fn softmaxInPlace(vals: []f32) void {
    if (vals.len == 0) return;
    var max_v: f32 = vals[0];
    for (vals[1..]) |v| {
        if (v > max_v) max_v = v;
    }
    var sum: f32 = 0.0;
    for (vals) |*v| {
        const e = @exp(v.* - max_v);
        v.* = e;
        sum += e;
    }
    const inv = if (sum > 0.0) 1.0 / sum else 0.0;
    for (vals) |*v| {
        v.* *= inv;
    }
}

// ============================================================================
// 5. Hamming Log-Mel Frontend + sentence_mean Normalization
// ============================================================================

/// Compute SpeechBrain Hamming-windowed Log-Mel spectrogram `[T, n_mels]` with
/// `10 * log10`, `top_db` clamping, and `sentence_mean` per-feature normalization.
fn computeEcapaLogMel(
    allocator: std.mem.Allocator,
    pcm_16k: []const f32,
    n_fft: usize,
    hop: usize,
    n_mels: usize,
    log_clamp_min: f32,
    top_db: f32,
    fb: []const f32,
) !struct { data: []f32, n_frames: usize } {
    const n_bins = n_fft / 2 + 1;

    // Ensure at least 1 frame even for short/empty audio by zero-padding to n_fft.
    const pad_len = @max(pcm_16k.len, n_fft);
    const n_frames: usize = (pad_len - n_fft) / hop + 1;

    // Precompute periodic Hamming window: w[n] = 0.54 - 0.46 * cos(2*pi*n / N)
    const win = try allocator.alloc(f32, n_fft);
    defer allocator.free(win);
    const denom: f64 = @floatFromInt(n_fft);
    for (0..n_fft) |i| {
        const w = 0.54 - 0.46 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / denom);
        win[i] = @floatCast(w);
    }

    // Sparse non-zero spans for mel filterbank rows.
    const Span = struct { start: usize, end: usize };
    const spans = try allocator.alloc(Span, n_mels);
    defer allocator.free(spans);
    for (0..n_mels) |m| {
        const row = fb[m * n_bins .. (m + 1) * n_bins];
        var s: usize = 0;
        while (s < n_bins and row[s] == 0.0) : (s += 1) {}
        var e: usize = n_bins;
        while (e > s and row[e - 1] == 0.0) : (e -= 1) {}
        spans[m] = .{ .start = s, .end = e };
    }

    const out = try allocator.alloc(f32, n_frames * n_mels);
    errdefer allocator.free(out);

    const frame_buf = try allocator.alloc(f32, n_fft);
    defer allocator.free(frame_buf);
    const spec_buf = try allocator.alloc(audio.Complex, n_bins);
    defer allocator.free(spec_buf);
    const power_buf = try allocator.alloc(f32, n_bins);
    defer allocator.free(power_buf);

    const clamp_min_f64: f64 = @floatCast(log_clamp_min);
    var global_max: f32 = -std.math.inf(f32);

    for (0..n_frames) |f| {
        const start = f * hop;
        for (0..n_fft) |i| {
            const idx = start + i;
            const s = if (idx < pcm_16k.len) pcm_16k[idx] else 0.0;
            frame_buf[i] = s * win[i];
        }

        try audio.rfft(frame_buf, spec_buf);

        for (0..n_bins) |k| {
            power_buf[k] = spec_buf[k].magSq();
        }

        const out_row = out[f * n_mels .. (f + 1) * n_mels];
        for (0..n_mels) |m| {
            const sp = spans[m];
            const fb_row = fb[m * n_bins .. (m + 1) * n_bins];
            var acc: f64 = 0.0;
            for (sp.start..sp.end) |k| {
                acc += @as(f64, power_buf[k]) * @as(f64, fb_row[k]);
            }
            const db: f32 = @floatCast(10.0 * std.math.log10(@max(acc, clamp_min_f64)));
            out_row[m] = db;
            if (db > global_max) global_max = db;
        }
    }

    if (top_db > 0.0 and std.math.isFinite(global_max)) {
        const floor_db = global_max - top_db;
        for (out) |*v| {
            if (v.* < floor_db) v.* = floor_db;
        }
    }

    // sentence_mean per-feature normalization across time
    const inv_t: f32 = 1.0 / @as(f32, @floatFromInt(n_frames));
    for (0..n_mels) |m| {
        var sum: f32 = 0.0;
        for (0..n_frames) |f| {
            sum += out[f * n_mels + m];
        }
        const mean = sum * inv_t;
        for (0..n_frames) |f| {
            out[f * n_mels + m] -= mean;
        }
    }

    return .{ .data = out, .n_frames = n_frames };
}

// ============================================================================
// 6. EcapaLangIdModel
// ============================================================================

pub const EcapaLangIdModel = struct {
    allocator: std.mem.Allocator,
    owned_gguf: ?GenericGguf = null,
    pool: ?*kernels.ThreadPool = null,
    hp: EcapaHParams,
    mel_fb: []f32,
    labels: [][]u8,

    // Stage 0: TDNN0 (mel_n_mels -> channels, k=5, d=1)
    tdnn0: TdnnWeights,

    // Stages 1..3: SE-Res2Net blocks (dilations = 2, 3, 4)
    blocks: [3]SeRes2NetWeights,

    // MFA: zero-copy mfa.w1, mfa.w2, mfa.w3 ([mfa_channels, channels]) + b + BN
    mfa_w1: WeightMatrix,
    mfa_w2: WeightMatrix,
    mfa_w3: WeightMatrix,
    mfa_b: []f32,
    mfa_bn_scale: []f32,
    mfa_bn_shift: []f32,

    // Attentive Statistics Pooling (ASP): zero-copy weights
    asp_tdnn_x: WeightMatrix, // [attention_channels, mfa_channels]
    asp_tdnn_mean: WeightMatrix, // [attention_channels, mfa_channels]
    asp_tdnn_std: WeightMatrix, // [attention_channels, mfa_channels]
    asp_tdnn_b: []f32,
    asp_tdnn_bn_scale: []f32,
    asp_tdnn_bn_shift: []f32,
    asp_attn: LinearWeights, // [mfa_channels, attention_channels]

    // FC embedding (`2 * mfa_channels -> embedding_dim`)
    fc: LinearWeights,

    // Classifier (`embedding_dim -> cls_hidden -> n_classes`)
    cls_l1: LinearWeights,
    cls_out: LinearWeights,

    pub fn initFromGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        n_threads: usize,
    ) !EcapaLangIdModel {
        var g = try GenericGguf.open(allocator, io, path);
        errdefer g.deinit();
        var model = try initFromGenericGguf(allocator, io, &g, n_threads);
        model.owned_gguf = g;
        return model;
    }

    pub fn initFromGenericGguf(
        allocator: std.mem.Allocator,
        io: std.Io,
        g: *const GenericGguf,
        n_threads: usize,
    ) !EcapaLangIdModel {
        const hp = try EcapaHParams.fromGguf(g);

        const c: usize = hp.channels;
        const cm: usize = hp.mfa_channels;
        const s_scale: usize = hp.res2net_scale;
        const chunk_c: usize = c / s_scale;
        const se_c: usize = hp.se_channels;
        const attn_c: usize = hp.attention_channels;
        const emb_d: usize = hp.embedding_dim;
        const cls_h: usize = hp.cls_hidden;
        const n_cls: usize = hp.n_classes;

        // Load mel filterbank from GGUF if present, otherwise build it
        const n_bins: usize = hp.mel_n_fft / 2 + 1;
        const mel_fb = if (g.getTensor("frontend.mel_filterbank")) |_|
            try loadTensorExact(allocator, g, "frontend.mel_filterbank", hp.mel_n_mels * n_bins)
        else
            try audio.buildMelFilterbank(
                allocator,
                16000,
                hp.mel_n_fft,
                hp.mel_n_mels,
                0.0,
                8000.0,
                true,
            );
        errdefer allocator.free(mel_fb);

        // Load class labels from stt.langid.labels.codes (or fallback to tokenizer.ggml.tokens / synthetic)
        const labels: [][]u8 = blk_lbl: {
            if (try readGgufStringArray(allocator, g.bytes, "stt.langid.labels.codes")) |codes| {
                if (codes.len == n_cls) break :blk_lbl codes;
                for (codes) |s| allocator.free(s);
                allocator.free(codes);
            }
            const arr = try allocator.alloc([]u8, n_cls);
            var inited: usize = 0;
            errdefer {
                for (arr[0..inited]) |lbl| allocator.free(lbl);
                allocator.free(arr);
            }
            for (0..n_cls) |i| {
                if (i < g.tokens.len and g.tokens[i].len > 0) {
                    arr[i] = try allocator.dupe(u8, g.tokens[i]);
                } else {
                    arr[i] = try std.fmt.allocPrint(allocator, "lang_{d}", .{i});
                }
                inited += 1;
            }
            break :blk_lbl arr;
        };
        errdefer {
            for (labels) |lbl| allocator.free(lbl);
            allocator.free(labels);
        }

        // Stage 0: blk.0.conv.{weight,bias} + blk.0.bn.{scale,shift}
        var tdnn0 = try loadTdnn(allocator, g, "blk.0.conv", "blk.0", c, hp.mel_n_mels, 5);
        errdefer tdnn0.deinit(allocator);

        // Stages 1..3: blk.{1,2,3} SE-Res2Net
        var blocks: [3]SeRes2NetWeights = undefined;
        var blocks_inited: usize = 0;
        errdefer {
            for (blocks[0..blocks_inited]) |*blk| blk.deinit(allocator);
        }

        var conv_buf: [64]u8 = undefined;
        var bn_buf: [64]u8 = undefined;
        for (0..3) |bi| {
            const blk_idx = bi + 1;
            const p_tdnn1 = try std.fmt.bufPrint(&conv_buf, "blk.{d}.tdnn1", .{blk_idx});
            var tdnn1 = try loadTdnn1x1(allocator, g, p_tdnn1, p_tdnn1, c, c);
            errdefer tdnn1.deinit(allocator);

            const n_sub = s_scale - 1;
            const res2 = try allocator.alloc(TdnnWeights, n_sub);
            var res2_inited: usize = 0;
            errdefer {
                for (res2[0..res2_inited]) |*r| r.deinit(allocator);
                allocator.free(res2);
            }
            for (0..n_sub) |si| {
                const p_res2_conv = try std.fmt.bufPrint(&conv_buf, "blk.{d}.res2.{d}.conv", .{ blk_idx, si });
                const p_res2_bn = try std.fmt.bufPrint(&bn_buf, "blk.{d}.res2.{d}", .{ blk_idx, si });
                res2[si] = try loadTdnn(allocator, g, p_res2_conv, p_res2_bn, chunk_c, chunk_c, 3);
                res2_inited += 1;
            }

            const p_tdnn2 = try std.fmt.bufPrint(&conv_buf, "blk.{d}.tdnn2", .{blk_idx});
            var tdnn2 = try loadTdnn1x1(allocator, g, p_tdnn2, p_tdnn2, c, c);
            errdefer tdnn2.deinit(allocator);

            const p_se1 = try std.fmt.bufPrint(&conv_buf, "blk.{d}.se.c1", .{blk_idx});
            var se_c1 = try loadLinear(allocator, g, p_se1, se_c, c);
            errdefer se_c1.deinit(allocator);

            const p_se2 = try std.fmt.bufPrint(&conv_buf, "blk.{d}.se.c2", .{blk_idx});
            var se_c2 = try loadLinear(allocator, g, p_se2, c, se_c);
            errdefer se_c2.deinit(allocator);

            blocks[bi] = .{
                .tdnn1 = tdnn1,
                .res2 = res2,
                .tdnn2 = tdnn2,
                .se_c1 = se_c1,
                .se_c2 = se_c2,
                .dilation = hp.dilations[bi],
            };
            blocks_inited += 1;
        }

        // MFA (zero-copy WeightMatrix)
        const mfa_w1 = try loadWeightMatrix(g, "mfa.w1.weight", cm, c);
        const mfa_w2 = try loadWeightMatrix(g, "mfa.w2.weight", cm, c);
        const mfa_w3 = try loadWeightMatrix(g, "mfa.w3.weight", cm, c);
        const mfa_b = try loadOptionalTensor(allocator, g, "mfa.bias", cm, 0.0);
        errdefer allocator.free(mfa_b);
        const mfa_bn_scale = try loadOptionalTensor(allocator, g, "mfa.bn.scale", cm, 1.0);
        errdefer allocator.free(mfa_bn_scale);
        const mfa_bn_shift = try loadOptionalTensor(allocator, g, "mfa.bn.shift", cm, 0.0);
        errdefer allocator.free(mfa_bn_shift);

        // ASP (zero-copy WeightMatrix for x, mean, std)
        const asp_tdnn_x = try loadWeightMatrix(g, "asp.tdnn.x.weight", attn_c, cm);
        const asp_tdnn_mean = try loadWeightMatrix(g, "asp.tdnn.mean.weight", attn_c, cm);
        const asp_tdnn_std = try loadWeightMatrix(g, "asp.tdnn.std.weight", attn_c, cm);
        const asp_tdnn_b = try loadOptionalTensor(allocator, g, "asp.tdnn.bias", attn_c, 0.0);
        errdefer allocator.free(asp_tdnn_b);
        const asp_tdnn_bn_scale = try loadOptionalTensor(allocator, g, "asp.tdnn.bn.scale", attn_c, 1.0);
        errdefer allocator.free(asp_tdnn_bn_scale);
        const asp_tdnn_bn_shift = try loadOptionalTensor(allocator, g, "asp.tdnn.bn.shift", attn_c, 0.0);
        errdefer allocator.free(asp_tdnn_bn_shift);

        var asp_attn = try loadLinear(allocator, g, "asp.attn", cm, attn_c);
        errdefer asp_attn.deinit(allocator);

        // FC
        var fc = try loadLinear(allocator, g, "fc", emb_d, 2 * cm);
        errdefer fc.deinit(allocator);

        // Classifier
        var cls_l1 = try loadLinear(allocator, g, "cls.l1", cls_h, emb_d);
        errdefer cls_l1.deinit(allocator);
        var cls_out = try loadLinear(allocator, g, "cls.out", n_cls, cls_h);
        errdefer cls_out.deinit(allocator);

        // ThreadPool (allocated when n_threads != 1; n_threads == 0 auto-detects CPU count)
        const effective_threads: usize = if (n_threads == 0)
            (std.Thread.getCpuCount() catch 4)
        else
            n_threads;
        var pool: ?*kernels.ThreadPool = null;
        if (effective_threads > 1) {
            const p = try allocator.create(kernels.ThreadPool);
            errdefer allocator.destroy(p);
            try p.init(io, effective_threads);
            pool = p;
        }

        return .{
            .allocator = allocator,
            .owned_gguf = null,
            .pool = pool,
            .hp = hp,
            .mel_fb = mel_fb,
            .labels = labels,
            .tdnn0 = tdnn0,
            .blocks = blocks,
            .mfa_w1 = mfa_w1,
            .mfa_w2 = mfa_w2,
            .mfa_w3 = mfa_w3,
            .mfa_b = mfa_b,
            .mfa_bn_scale = mfa_bn_scale,
            .mfa_bn_shift = mfa_bn_shift,
            .asp_tdnn_x = asp_tdnn_x,
            .asp_tdnn_mean = asp_tdnn_mean,
            .asp_tdnn_std = asp_tdnn_std,
            .asp_tdnn_b = asp_tdnn_b,
            .asp_tdnn_bn_scale = asp_tdnn_bn_scale,
            .asp_tdnn_bn_shift = asp_tdnn_bn_shift,
            .asp_attn = asp_attn,
            .fc = fc,
            .cls_l1 = cls_l1,
            .cls_out = cls_out,
        };
    }

    pub fn deinit(self: *EcapaLangIdModel) void {
        if (self.pool) |p| {
            p.deinit();
            self.allocator.destroy(p);
            self.pool = null;
        }
        self.allocator.free(self.mel_fb);
        for (self.labels) |lbl| self.allocator.free(lbl);
        self.allocator.free(self.labels);
        self.tdnn0.deinit(self.allocator);
        for (&self.blocks) |*blk| blk.deinit(self.allocator);
        self.allocator.free(self.mfa_b);
        self.allocator.free(self.mfa_bn_scale);
        self.allocator.free(self.mfa_bn_shift);
        self.allocator.free(self.asp_tdnn_b);
        self.allocator.free(self.asp_tdnn_bn_scale);
        self.allocator.free(self.asp_tdnn_bn_shift);
        self.asp_attn.deinit(self.allocator);
        self.fc.deinit(self.allocator);
        self.cls_l1.deinit(self.allocator);
        self.cls_out.deinit(self.allocator);
        if (self.owned_gguf) |*g| {
            g.deinit();
            self.owned_gguf = null;
        }
    }

    /// Run SE-Res2Net block:
    /// `input`: `[T, C]` -> `output`: `[T, C]`.
    fn runSeRes2NetBlock(
        self: *const EcapaLangIdModel,
        allocator: std.mem.Allocator,
        blk: *const SeRes2NetWeights,
        input: []const f32,
        output: []f32,
        t_len: usize,
        packed_buf: []PackedAct4,
    ) !void {
        const c: usize = self.hp.channels;
        const s_scale: usize = self.hp.res2net_scale;
        const chunk_c: usize = c / s_scale;
        const se_c: usize = self.hp.se_channels;

        const h1 = try allocator.alloc(f32, t_len * c);
        defer allocator.free(h1);
        const h2 = try allocator.alloc(f32, t_len * c);
        defer allocator.free(h2);

        // 1. tdnn1 (k=1) via zero-copy WeightMatrix.matMul
        runTdnn1x1(self.pool, input, packed_buf, h1, t_len, &blk.tdnn1);

        // 2. Res2Net split into S chunks + residual chain across S-1 dilated sub-blocks
        const chunk_in = try allocator.alloc(f32, t_len * chunk_c);
        defer allocator.free(chunk_in);
        const chunk_out = try allocator.alloc(f32, t_len * chunk_c);
        defer allocator.free(chunk_out);
        const prev_out = try allocator.alloc(f32, t_len * chunk_c);
        defer allocator.free(prev_out);

        // Chunk 0: passthrough
        for (0..t_len) |t| {
            const src = h1[t * c .. t * c + chunk_c];
            const dst = h2[t * c .. t * c + chunk_c];
            @memcpy(dst, src);
        }

        // Chunks 1 .. S-1
        for (1..s_scale) |si| {
            const c_off = si * chunk_c;
            if (si == 1) {
                for (0..t_len) |t| {
                    @memcpy(
                        chunk_in[t * chunk_c .. (t + 1) * chunk_c],
                        h1[t * c + c_off .. t * c + c_off + chunk_c],
                    );
                }
            } else {
                for (0..t_len) |t| {
                    const dst = chunk_in[t * chunk_c .. (t + 1) * chunk_c];
                    const src = h1[t * c + c_off .. t * c + c_off + chunk_c];
                    const prv = prev_out[t * chunk_c .. (t + 1) * chunk_c];
                    for (0..chunk_c) |k| dst[k] = src[k] + prv[k];
                }
            }

            runTdnn(chunk_in, chunk_out, t_len, &blk.res2[si - 1], blk.dilation);

            @memcpy(prev_out, chunk_out);
            for (0..t_len) |t| {
                @memcpy(
                    h2[t * c + c_off .. t * c + c_off + chunk_c],
                    chunk_out[t * chunk_c .. (t + 1) * chunk_c],
                );
            }
        }

        // 3. tdnn2 (k=1) -> output via zero-copy WeightMatrix.matMul
        runTdnn1x1(self.pool, h2, packed_buf, output, t_len, &blk.tdnn2);

        // 4. Squeeze-Excitation: global mean -> c1 -> ReLU -> c2 -> sigmoid
        const se_mean = try allocator.alloc(f32, c);
        defer allocator.free(se_mean);
        @memset(se_mean, 0.0);
        for (0..t_len) |t| {
            const row = output[t * c .. (t + 1) * c];
            for (0..c) |ch| se_mean[ch] += row[ch];
        }
        const inv_t: f32 = 1.0 / @as(f32, @floatFromInt(t_len));
        for (se_mean) |*v| v.* *= inv_t;

        const se_mid = try allocator.alloc(f32, se_c);
        defer allocator.free(se_mid);
        runLinearVec(self.pool, se_mean, packed_buf, se_mid, &blk.se_c1);
        for (se_mid) |*v| {
            if (v.* < 0.0) v.* = 0.0;
        }

        const se_gate = try allocator.alloc(f32, c);
        defer allocator.free(se_gate);
        runLinearVec(self.pool, se_mid, packed_buf, se_gate, &blk.se_c2);
        for (se_gate) |*v| v.* = sigmoid(v.*);

        // 5. Channel gating + residual connection
        for (0..t_len) |t| {
            const out_row = output[t * c .. (t + 1) * c];
            const in_row = input[t * c .. (t + 1) * c];
            for (0..c) |ch| {
                out_row[ch] = out_row[ch] * se_gate[ch] + in_row[ch];
            }
        }
    }

    /// Identify spoken language from 16 kHz mono PCM samples.
    /// Returns top-K predictions sorted by descending `prob`.
    /// Caller owns the returned slice (`allocator.free(preds)`).
    pub fn identify(
        self: *EcapaLangIdModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        top_k: usize,
    ) ![]LangPrediction {
        const c: usize = self.hp.channels;
        const cm: usize = self.hp.mfa_channels;
        const attn_c: usize = self.hp.attention_channels;
        const emb_d: usize = self.hp.embedding_dim;
        const cls_h: usize = self.hp.cls_hidden;
        const n_cls: usize = self.hp.n_classes;

        if (self.pool) |p| p.beginBurst();
        defer if (self.pool) |p| p.endBurst();

        // 1. Hamming Log-Mel + sentence_mean normalization
        const mel = try computeEcapaLogMel(
            allocator,
            pcm_16k,
            self.hp.mel_n_fft,
            self.hp.mel_hop,
            self.hp.mel_n_mels,
            self.hp.mel_log_clamp_min,
            self.hp.mel_top_db,
            self.mel_fb,
        );
        defer allocator.free(mel.data);
        const t_len = mel.n_frames;

        // Shared PackedAct4 scratch buffer for Q8_0/Q5_0 WeightMatrix.matMul
        const max_batched_in = @max(c, @max(cm, attn_c));
        const max_single_in = @max(2 * cm, @max(emb_d, cls_h));
        const n_packed = @max(((t_len + 3) / 4) * (max_batched_in / 32), max_single_in / 32);
        const packed_buf: []PackedAct4 = if (n_packed > 0) try allocator.alloc(PackedAct4, n_packed) else &.{};
        defer if (packed_buf.len > 0) allocator.free(packed_buf);

        // 2. Stage 0: TDNN0
        const s0 = try allocator.alloc(f32, t_len * c);
        defer allocator.free(s0);
        runTdnn(mel.data, s0, t_len, &self.tdnn0, 1);

        // 3. Stages 1..3: SE-Res2Net blocks
        const s1 = try allocator.alloc(f32, t_len * c);
        defer allocator.free(s1);
        const s2 = try allocator.alloc(f32, t_len * c);
        defer allocator.free(s2);
        const s3 = try allocator.alloc(f32, t_len * c);
        defer allocator.free(s3);

        try self.runSeRes2NetBlock(allocator, &self.blocks[0], s0, s1, t_len, packed_buf);
        try self.runSeRes2NetBlock(allocator, &self.blocks[1], s1, s2, t_len, packed_buf);
        try self.runSeRes2NetBlock(allocator, &self.blocks[2], s2, s3, t_len, packed_buf);

        // 4. MFA: mfa.w1(s1) + mfa.w2(s2) + mfa.w3(s3) + mfa.b -> ReLU -> BN
        const mfa_out = try allocator.alloc(f32, t_len * cm);
        defer allocator.free(mfa_out);
        const mfa_tmp = try allocator.alloc(f32, t_len * cm);
        defer allocator.free(mfa_tmp);

        const p_s1 = maybePack(packed_buf, s1, t_len, c, self.mfa_w1.needsPacked());
        self.mfa_w1.matMul(self.pool, mfa_out, s1, p_s1, t_len, self.mfa_b);

        const p_s2 = maybePack(packed_buf, s2, t_len, c, self.mfa_w2.needsPacked());
        self.mfa_w2.matMul(self.pool, mfa_tmp, s2, p_s2, t_len, null);
        {
            const V4 = @Vector(4, f32);
            var i: usize = 0;
            while (i + 4 <= mfa_out.len) : (i += 4) {
                const a: V4 = mfa_out[i..][0..4].*;
                const b: V4 = mfa_tmp[i..][0..4].*;
                mfa_out[i..][0..4].* = a + b;
            }
            while (i < mfa_out.len) : (i += 1) mfa_out[i] += mfa_tmp[i];
        }

        const p_s3 = maybePack(packed_buf, s3, t_len, c, self.mfa_w3.needsPacked());
        self.mfa_w3.matMul(self.pool, mfa_tmp, s3, p_s3, t_len, null);
        {
            const V4 = @Vector(4, f32);
            var i: usize = 0;
            while (i + 4 <= mfa_out.len) : (i += 4) {
                const a: V4 = mfa_out[i..][0..4].*;
                const b: V4 = mfa_tmp[i..][0..4].*;
                mfa_out[i..][0..4].* = a + b;
            }
            while (i < mfa_out.len) : (i += 1) mfa_out[i] += mfa_tmp[i];
        }
        applyReluBnInPlace(mfa_out, t_len, cm, self.mfa_bn_scale, self.mfa_bn_shift);

        // 5. Attentive Statistics Pooling (ASP)
        const inv_t: f32 = 1.0 / @as(f32, @floatFromInt(t_len));
        const g_mean = try allocator.alloc(f32, cm);
        defer allocator.free(g_mean);
        const g_std = try allocator.alloc(f32, cm);
        defer allocator.free(g_std);
        @memset(g_mean, 0.0);
        @memset(g_std, 0.0);

        for (0..t_len) |t| {
            const row = mfa_out[t * cm .. (t + 1) * cm];
            for (0..cm) |ch| g_mean[ch] += row[ch];
        }
        for (g_mean) |*v| v.* *= inv_t;

        for (0..t_len) |t| {
            const row = mfa_out[t * cm .. (t + 1) * cm];
            for (0..cm) |ch| {
                const d = row[ch] - g_mean[ch];
                g_std[ch] += d * d;
            }
        }
        for (g_std) |*v| v.* = @sqrt(v.* * inv_t + self.hp.asp_eps);

        // Batched ASP: base_bias = asp.tdnn.mean(g_mean) + asp.tdnn.std(g_std) + asp.tdnn.b
        const asp_base_bias = try allocator.alloc(f32, attn_c);
        defer allocator.free(asp_base_bias);
        const asp_std_proj = try allocator.alloc(f32, attn_c);
        defer allocator.free(asp_std_proj);

        const p_gm = maybePack(packed_buf, g_mean, 1, cm, self.asp_tdnn_mean.needsPacked());
        self.asp_tdnn_mean.matMul(self.pool, asp_base_bias, g_mean, p_gm, 1, self.asp_tdnn_b);
        const p_gs = maybePack(packed_buf, g_std, 1, cm, self.asp_tdnn_std.needsPacked());
        self.asp_tdnn_std.matMul(self.pool, asp_std_proj, g_std, p_gs, 1, null);
        for (0..attn_c) |i| asp_base_bias[i] += asp_std_proj[i];

        // asp_mid_mat[T, attn_c] = asp.tdnn.x(mfa_out) + asp_base_bias -> ReLU -> BN -> tanh
        const asp_mid_mat = try allocator.alloc(f32, t_len * attn_c);
        defer allocator.free(asp_mid_mat);
        const p_mfa = maybePack(packed_buf, mfa_out, t_len, cm, self.asp_tdnn_x.needsPacked());
        self.asp_tdnn_x.matMul(self.pool, asp_mid_mat, mfa_out, p_mfa, t_len, asp_base_bias);
        applyReluBnInPlace(asp_mid_mat, t_len, attn_c, self.asp_tdnn_bn_scale, self.asp_tdnn_bn_shift);
        for (asp_mid_mat) |*v| v.* = tanhF32(v.*);

        // attn_logits[T, cm] = asp.attn(asp_mid_mat)
        const attn_logits = try allocator.alloc(f32, t_len * cm);
        defer allocator.free(attn_logits);
        const p_asp_mid = maybePack(packed_buf, asp_mid_mat, t_len, attn_c, self.asp_attn.weight.needsPacked());
        self.asp_attn.weight.matMul(self.pool, attn_logits, asp_mid_mat, p_asp_mid, t_len, self.asp_attn.bias);

        // Vectorized ASP time-softmax over contiguous channels with kernels.fastExp4
        // (0 strided column gathers, 0 scalar @exp calls)
        const pooled = try allocator.alloc(f32, 2 * cm);
        defer allocator.free(pooled);
        const max_logit = try allocator.alloc(f32, cm);
        defer allocator.free(max_logit);
        const sum_exp = try allocator.alloc(f32, cm);
        defer allocator.free(sum_exp);
        const w_mean = pooled[0..cm];
        const w_var = pooled[cm .. 2 * cm];
        @memset(sum_exp, 0.0);
        @memset(w_mean, 0.0);
        @memset(w_var, 0.0);

        const V4 = @Vector(4, f32);
        // Pass 1: channel-wise max over time
        @memcpy(max_logit, attn_logits[0..cm]);
        for (1..t_len) |t| {
            const row = attn_logits[t * cm .. (t + 1) * cm];
            var ch: usize = 0;
            while (ch + 4 <= cm) : (ch += 4) {
                const cur: V4 = max_logit[ch..][0..4].*;
                const val: V4 = row[ch..][0..4].*;
                max_logit[ch..][0..4].* = @max(cur, val);
            }
            while (ch < cm) : (ch += 1) {
                if (row[ch] > max_logit[ch]) max_logit[ch] = row[ch];
            }
        }

        // Pass 2: fastExp4(logit - max), accumulate sum_exp and unnormalized weighted mean
        for (0..t_len) |t| {
            const a_row = attn_logits[t * cm .. (t + 1) * cm];
            const m_row = mfa_out[t * cm .. (t + 1) * cm];
            var ch: usize = 0;
            while (ch + 4 <= cm) : (ch += 4) {
                const lg: V4 = a_row[ch..][0..4].*;
                const mx: V4 = max_logit[ch..][0..4].*;
                const e = kernels.fastExp4(lg - mx);
                a_row[ch..][0..4].* = e;
                const se: V4 = sum_exp[ch..][0..4].*;
                sum_exp[ch..][0..4].* = se + e;
                const mv: V4 = m_row[ch..][0..4].*;
                const wm: V4 = w_mean[ch..][0..4].*;
                w_mean[ch..][0..4].* = @mulAdd(V4, e, mv, wm);
            }
            while (ch < cm) : (ch += 1) {
                const v4: V4 = .{ a_row[ch] - max_logit[ch], 0.0, 0.0, 0.0 };
                const e = kernels.fastExp4(v4)[0];
                a_row[ch] = e;
                sum_exp[ch] += e;
                w_mean[ch] += e * m_row[ch];
            }
        }

        // Normalize weighted mean and invert sum_exp in-place
        for (0..cm) |ch| {
            const inv = if (sum_exp[ch] > 0.0) 1.0 / sum_exp[ch] else 0.0;
            sum_exp[ch] = inv;
            w_mean[ch] *= inv;
        }

        // Pass 3: accumulate weighted variance over contiguous channels
        for (0..t_len) |t| {
            const a_row = attn_logits[t * cm .. (t + 1) * cm];
            const m_row = mfa_out[t * cm .. (t + 1) * cm];
            var ch: usize = 0;
            while (ch + 4 <= cm) : (ch += 4) {
                const e: V4 = a_row[ch..][0..4].*;
                const mv: V4 = m_row[ch..][0..4].*;
                const wm: V4 = w_mean[ch..][0..4].*;
                const d = mv - wm;
                const wv: V4 = w_var[ch..][0..4].*;
                w_var[ch..][0..4].* = @mulAdd(V4, e, d * d, wv);
            }
            while (ch < cm) : (ch += 1) {
                const d = m_row[ch] - w_mean[ch];
                w_var[ch] += a_row[ch] * d * d;
            }
        }
        for (0..cm) |ch| {
            w_var[ch] = @sqrt(@max(0.0, w_var[ch] * sum_exp[ch]) + self.hp.asp_eps);
        }

        // 6. FC (`2 * Cm -> embedding_dim`)
        const emb = try allocator.alloc(f32, emb_d);
        defer allocator.free(emb);
        runLinearVec(self.pool, pooled, packed_buf, emb, &self.fc);

        // 7. Classifier (`cls.l1` + LeakyReLU -> `cls.out` -> softmax)
        const cls_mid = try allocator.alloc(f32, cls_h);
        defer allocator.free(cls_mid);
        runLinearVec(self.pool, emb, packed_buf, cls_mid, &self.cls_l1);
        const leaky = self.hp.cls_leaky_slope;
        for (cls_mid) |*v| {
            if (v.* < 0.0) v.* *= leaky;
        }

        const probs = try allocator.alloc(f32, n_cls);
        defer allocator.free(probs);
        runLinearVec(self.pool, cls_mid, packed_buf, probs, &self.cls_out);
        softmaxInPlace(probs);

        // 8. Sort descending and return top-K
        const k = @min(top_k, n_cls);
        const all_preds = try allocator.alloc(LangPrediction, n_cls);
        defer allocator.free(all_preds);
        for (0..n_cls) |i| {
            all_preds[i] = .{
                .label = self.labels[i],
                .class_id = @intCast(i),
                .prob = probs[i],
            };
        }

        std.mem.sort(LangPrediction, all_preds, {}, struct {
            fn lessThan(_: void, a: LangPrediction, b: LangPrediction) bool {
                if (a.prob != b.prob) return a.prob > b.prob;
                return a.class_id < b.class_id;
            }
        }.lessThan);

        const result = try allocator.alloc(LangPrediction, k);
        @memcpy(result, all_preds[0..k]);
        return result;
    }
};

// ============================================================================
// 7. Unit Tests (Synthetic GGUF v3)
// ============================================================================

const TestGgufBuilder = struct {
    allocator: std.mem.Allocator,
    kvs: std.ArrayList(u8) = .empty,
    n_kv: u64 = 0,
    tensor_infos: std.ArrayList(u8) = .empty,
    tensor_data: std.ArrayList(u8) = .empty,
    n_tensors: u64 = 0,

    fn deinit(self: *TestGgufBuilder) void {
        self.kvs.deinit(self.allocator);
        self.tensor_infos.deinit(self.allocator);
        self.tensor_data.deinit(self.allocator);
    }

    fn writeU32(list: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u32) !void {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, v, .little);
        try list.appendSlice(allocator, &b);
    }

    fn writeU64(list: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u64) !void {
        var b: [8]u8 = undefined;
        std.mem.writeInt(u64, &b, v, .little);
        try list.appendSlice(allocator, &b);
    }

    fn writeF32(list: *std.ArrayList(u8), allocator: std.mem.Allocator, v: f32) !void {
        try writeU32(list, allocator, @bitCast(v));
    }

    fn writeStr(list: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
        try writeU64(list, allocator, s.len);
        try list.appendSlice(allocator, s);
    }

    fn addStr(self: *TestGgufBuilder, key: []const u8, val: []const u8) !void {
        try writeStr(&self.kvs, self.allocator, key);
        try writeU32(&self.kvs, self.allocator, 8); // STRING
        try writeStr(&self.kvs, self.allocator, val);
        self.n_kv += 1;
    }

    fn addU32(self: *TestGgufBuilder, key: []const u8, val: u32) !void {
        try writeStr(&self.kvs, self.allocator, key);
        try writeU32(&self.kvs, self.allocator, 4); // UINT32
        try writeU32(&self.kvs, self.allocator, val);
        self.n_kv += 1;
    }

    fn addF32(self: *TestGgufBuilder, key: []const u8, val: f32) !void {
        try writeStr(&self.kvs, self.allocator, key);
        try writeU32(&self.kvs, self.allocator, 6); // FLOAT32
        try writeF32(&self.kvs, self.allocator, val);
        self.n_kv += 1;
    }

    fn addI32Array(self: *TestGgufBuilder, key: []const u8, items: []const i32) !void {
        try writeStr(&self.kvs, self.allocator, key);
        try writeU32(&self.kvs, self.allocator, 9); // ARRAY
        try writeU32(&self.kvs, self.allocator, 5); // elem type = INT32
        try writeU64(&self.kvs, self.allocator, items.len);
        for (items) |it| {
            var b: [4]u8 = undefined;
            std.mem.writeInt(i32, &b, it, .little);
            try self.kvs.appendSlice(self.allocator, &b);
        }
        self.n_kv += 1;
    }

    fn addStringArray(self: *TestGgufBuilder, key: []const u8, items: []const []const u8) !void {
        try writeStr(&self.kvs, self.allocator, key);
        try writeU32(&self.kvs, self.allocator, 9); // ARRAY
        try writeU32(&self.kvs, self.allocator, 8); // elem type = STRING
        try writeU64(&self.kvs, self.allocator, items.len);
        for (items) |it| try writeStr(&self.kvs, self.allocator, it);
        self.n_kv += 1;
    }

    fn addTensorF32(self: *TestGgufBuilder, name: []const u8, dims: []const u64, values: []const f32) !void {
        while (self.tensor_data.items.len % 32 != 0) {
            try self.tensor_data.append(self.allocator, 0);
        }
        const offset: u64 = self.tensor_data.items.len;

        try writeStr(&self.tensor_infos, self.allocator, name);
        try writeU32(&self.tensor_infos, self.allocator, @intCast(dims.len));
        for (dims) |d| try writeU64(&self.tensor_infos, self.allocator, d);
        try writeU32(&self.tensor_infos, self.allocator, 0); // f32
        try writeU64(&self.tensor_infos, self.allocator, offset);

        for (values) |v| try writeF32(&self.tensor_data, self.allocator, v);
        self.n_tensors += 1;
    }

    fn build(self: *TestGgufBuilder) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "GGUF");
        try writeU32(&out, self.allocator, 3);
        try writeU64(&out, self.allocator, self.n_tensors);
        try writeU64(&out, self.allocator, self.n_kv);
        try out.appendSlice(self.allocator, self.kvs.items);
        try out.appendSlice(self.allocator, self.tensor_infos.items);
        while (out.items.len % 32 != 0) {
            try out.append(self.allocator, 0);
        }
        try out.appendSlice(self.allocator, self.tensor_data.items);
        return out.toOwnedSlice(self.allocator);
    }
};

fn makePatternF32(allocator: std.mem.Allocator, len: usize, seed: usize) ![]f32 {
    const buf = try allocator.alloc(f32, len);
    for (0..len) |i| {
        const v: i32 = @as(i32, @intCast((i * 17 + seed * 31) % 23)) - 11;
        buf[i] = @as(f32, @floatFromInt(v)) * 0.05;
    }
    return buf;
}

fn addTestTdnn(
    b: *TestGgufBuilder,
    allocator: std.mem.Allocator,
    conv_prefix: []const u8,
    bn_prefix: []const u8,
    out_c: usize,
    in_c: usize,
    k: usize,
    seed: usize,
) !void {
    var name_buf: [128]u8 = undefined;

    const w = try makePatternF32(allocator, out_c * in_c * k, seed);
    defer allocator.free(w);
    const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{conv_prefix});
    if (k == 1) {
        try b.addTensorF32(w_name, &.{ @intCast(in_c), @intCast(out_c) }, w);
    } else {
        try b.addTensorF32(w_name, &.{ @intCast(in_c), @intCast(out_c), @intCast(k) }, w);
    }

    const bias = try makePatternF32(allocator, out_c, seed + 1);
    defer allocator.free(bias);
    const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{conv_prefix});
    try b.addTensorF32(b_name, &.{@intCast(out_c)}, bias);

    const bn_s = try allocator.alloc(f32, out_c);
    defer allocator.free(bn_s);
    @memset(bn_s, 1.0);
    const s_name = try std.fmt.bufPrint(&name_buf, "{s}.bn.scale", .{bn_prefix});
    try b.addTensorF32(s_name, &.{@intCast(out_c)}, bn_s);

    const bn_sh = try allocator.alloc(f32, out_c);
    defer allocator.free(bn_sh);
    @memset(bn_sh, 0.0);
    const sh_name = try std.fmt.bufPrint(&name_buf, "{s}.bn.shift", .{bn_prefix});
    try b.addTensorF32(sh_name, &.{@intCast(out_c)}, bn_sh);
}

fn addTestLinear(
    b: *TestGgufBuilder,
    allocator: std.mem.Allocator,
    prefix: []const u8,
    out_c: usize,
    in_c: usize,
    seed: usize,
) !void {
    var name_buf: [128]u8 = undefined;

    const w = try makePatternF32(allocator, out_c * in_c, seed);
    defer allocator.free(w);
    const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{prefix});
    try b.addTensorF32(w_name, &.{ @intCast(in_c), @intCast(out_c) }, w);

    const bias = try makePatternF32(allocator, out_c, seed + 3);
    defer allocator.free(bias);
    const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{prefix});
    try b.addTensorF32(b_name, &.{@intCast(out_c)}, bias);
}

test "EcapaHParams rejects unsupported architecture" {
    const allocator = std.testing.allocator;
    var b = TestGgufBuilder{ .allocator = allocator };
    defer b.deinit();

    try b.addStr("general.architecture", "whisper");
    const bytes = try b.build();
    defer allocator.free(bytes);

    var g = try GenericGguf.initFromBytes(allocator, bytes);
    defer g.deinit();

    try std.testing.expectError(error.UnsupportedArchitecture, EcapaHParams.fromGguf(&g));
}

test "EcapaLangIdModel synthetic tiny GGUF end-to-end" {
    const allocator = std.testing.allocator;
    var b = TestGgufBuilder{ .allocator = allocator };
    defer b.deinit();

    const n_mels: usize = 8;
    const c: usize = 8;
    const cm: usize = 12;
    const s_scale: usize = 4;
    const chunk_c: usize = c / s_scale;
    const se_c: usize = 4;
    const attn_c: usize = 4;
    const emb_d: usize = 6;
    const cls_h: usize = 8;
    const n_cls: usize = 5;

    try b.addStr("general.architecture", "ecapa_tdnn");
    try b.addU32("stt.frontend.n_fft", 400);
    try b.addU32("stt.frontend.hop_length", 160);
    try b.addU32("stt.frontend.num_mels", n_mels);
    try b.addF32("stt.frontend.log_clamp_min", 1e-10);
    try b.addF32("stt.frontend.top_db", 80.0);
    try b.addI32Array("stt.ecapa_tdnn.channels", &.{ @intCast(c), @intCast(c), @intCast(c), @intCast(c), @intCast(cm) });
    try b.addI32Array("stt.ecapa_tdnn.dilations", &.{ 1, 2, 3, 4, 1 });
    try b.addU32("stt.ecapa_tdnn.res2net_scale", s_scale);
    try b.addU32("stt.ecapa_tdnn.se_channels", se_c);
    try b.addU32("stt.ecapa_tdnn.attention_channels", attn_c);
    try b.addU32("stt.ecapa_tdnn.embedding_dim", emb_d);
    try b.addU32("stt.ecapa_tdnn.classifier_hidden", cls_h);
    try b.addF32("stt.ecapa_tdnn.classifier_leaky_slope", 0.01);
    try b.addF32("stt.ecapa_tdnn.asp_eps", 1e-12);
    try b.addStringArray("stt.langid.labels.codes", &.{ "en", "ru", "sa", "de", "fr" });

    // Stage 0
    try addTestTdnn(&b, allocator, "blk.0.conv", "blk.0", c, n_mels, 5, 1);

    // Stages 1..3
    var cbuf: [64]u8 = undefined;
    var bbuf: [64]u8 = undefined;
    for (0..3) |bi| {
        const blk_idx = bi + 1;
        const p1 = try std.fmt.bufPrint(&cbuf, "blk.{d}.tdnn1", .{blk_idx});
        try addTestTdnn(&b, allocator, p1, p1, c, c, 1, 10 + bi * 20);
        for (0..(s_scale - 1)) |si| {
            const pr_c = try std.fmt.bufPrint(&cbuf, "blk.{d}.res2.{d}.conv", .{ blk_idx, si });
            const pr_b = try std.fmt.bufPrint(&bbuf, "blk.{d}.res2.{d}", .{ blk_idx, si });
            try addTestTdnn(&b, allocator, pr_c, pr_b, chunk_c, chunk_c, 3, 15 + bi * 20 + si);
        }
        const p2 = try std.fmt.bufPrint(&cbuf, "blk.{d}.tdnn2", .{blk_idx});
        try addTestTdnn(&b, allocator, p2, p2, c, c, 1, 25 + bi * 20);

        const pse1 = try std.fmt.bufPrint(&cbuf, "blk.{d}.se.c1", .{blk_idx});
        try addTestLinear(&b, allocator, pse1, se_c, c, 30 + bi * 20);
        const pse2 = try std.fmt.bufPrint(&cbuf, "blk.{d}.se.c2", .{blk_idx});
        try addTestLinear(&b, allocator, pse2, c, se_c, 35 + bi * 20);
    }

    // MFA
    inline for (.{ "mfa.w1.weight", "mfa.w2.weight", "mfa.w3.weight" }, 0..) |name, idx| {
        const mw = try makePatternF32(allocator, cm * c, 100 + idx);
        defer allocator.free(mw);
        try b.addTensorF32(name, &.{ @intCast(c), @intCast(cm) }, mw);
    }
    const mb = try makePatternF32(allocator, cm, 105);
    defer allocator.free(mb);
    try b.addTensorF32("mfa.bias", &.{@intCast(cm)}, mb);

    // ASP
    inline for (.{ "asp.tdnn.x.weight", "asp.tdnn.mean.weight", "asp.tdnn.std.weight" }, 0..) |name, idx| {
        const aw = try makePatternF32(allocator, attn_c * cm, 110 + idx);
        defer allocator.free(aw);
        try b.addTensorF32(name, &.{ @intCast(cm), @intCast(attn_c) }, aw);
    }
    const ab = try makePatternF32(allocator, attn_c, 114);
    defer allocator.free(ab);
    try b.addTensorF32("asp.tdnn.bias", &.{@intCast(attn_c)}, ab);
    try addTestLinear(&b, allocator, "asp.attn", cm, attn_c, 115);

    // FC & Classifier
    try addTestLinear(&b, allocator, "fc", emb_d, 2 * cm, 120);
    try addTestLinear(&b, allocator, "cls.l1", cls_h, emb_d, 125);
    try addTestLinear(&b, allocator, "cls.out", n_cls, cls_h, 130);

    const bytes = try b.build();
    defer allocator.free(bytes);

    var g = try GenericGguf.initFromBytes(allocator, bytes);
    defer g.deinit();

    var model = try EcapaLangIdModel.initFromGenericGguf(allocator, std.testing.io, &g, 1);
    defer model.deinit();

    // Synthetic 0.1s 440 Hz sine wave at 16 kHz (1600 samples)
    var pcm: [1600]f32 = undefined;
    for (0..pcm.len) |i| {
        pcm[i] = 0.3 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    }

    const preds = try model.identify(allocator, &pcm, n_cls);
    defer allocator.free(preds);

    try std.testing.expectEqual(n_cls, preds.len);

    var prob_sum: f32 = 0.0;
    for (preds, 0..) |p, idx| {
        try std.testing.expect(std.math.isFinite(p.prob));
        try std.testing.expect(p.prob >= 0.0 and p.prob <= 1.0);
        try std.testing.expect(p.label.len > 0);
        prob_sum += p.prob;
        if (idx > 0) {
            try std.testing.expect(preds[idx - 1].prob >= p.prob);
        }
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), prob_sum, 1e-4);

    // Verify top_k truncation matches top-2 of full predictions
    const top2 = try model.identify(allocator, &pcm, 2);
    defer allocator.free(top2);
    try std.testing.expectEqual(@as(usize, 2), top2.len);
    try std.testing.expectEqual(preds[0].class_id, top2[0].class_id);
    try std.testing.expectEqual(preds[1].class_id, top2[1].class_id);
}
