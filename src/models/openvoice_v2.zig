//! Pure-Zig OpenVoice v2 ToneColorConverter (32.79M params, 0 Whisper, 0 diffusion).
//!
//! 0 C/C++, 0 Python, 0 inline asm.
//! Expects pre-folded FP32 safetensors produced by `scripts/export_openvoice_v2.py`
//! (all PyTorch weight_norm pairs folded into `*.weight`).
//!
//! Architecture (`converter/config.json`, `zero_g = true`):
//!   - sample_rate = 22050, n_fft = 1024, hop = 256, win = 1024, n_freqs = 513
//!   - `ref_enc` (0.81M): LayerNorm(513) -> 6x Conv2d(k=3,s=2,p=1)+ReLU -> GRU(1152->128) -> Linear(128->256)
//!   - `enc_q`   (8.82M): Conv1d(513->192,k=1) -> WN(16 layers,k=5,d=1,gin=256) -> Conv1d(192->384,k=1)
//!   - `flow`    (8.69M): 4x [ResidualCouplingLayer(192,k=5,4 layers,mean_only) + Flip]
//!   - `dec`    (14.47M): HiFi-GAN Generator (512->256->128->64->32, ups=[8,8,2,2], k=[16,16,4,4], ResBlock1 k=[3,7,11])

const std = @import("std");
const math = std.math;
const st = @import("../core/safetensors.zig");
const audio_master = @import("../core/audio_master.zig");
const kernels = @import("../core/kernels.zig");

pub const SAMPLE_RATE: u32 = 22050;
pub const N_FFT: usize = 1024;
pub const HOP_LEN: usize = 256;
pub const WIN_LEN: usize = 1024;
pub const N_FREQS: usize = N_FFT / 2 + 1; // 513
pub const SE_DIM: usize = 256;
pub const INTER_CH: usize = 192;
pub const HALF_CH: usize = INTER_CH / 2; // 96
pub const ENC_Q_LAYERS: usize = 16;
pub const FLOW_BLOCKS: usize = 4;
pub const FLOW_WN_LAYERS: usize = 4;
pub const LRELU_SLOPE: f32 = 0.1;
pub const LRELU_POST_SLOPE: f32 = 0.01; // PyTorch default F.leaky_relu slope before conv_post

const Vec4 = @Vector(4, f32);
const Vec8 = @Vector(8, f32);
const TILE_T: usize = 2048;

/// Comptime-computed periodic Hann window matching `torch.hann_window(1024)`.
const HANN_WIN_1024: [N_FFT]f32 = blk: {
    @setEvalBranchQuota(10000);
    var w: [N_FFT]f32 = undefined;
    for (0..N_FFT) |i| {
        w[i] = 0.5 * (1.0 - @cos(2.0 * math.pi * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(N_FFT))));
    }
    break :blk w;
};

const Conv1dW = struct {
    w: []f32, // [out_c, in_c, k]
    b: ?[]f32, // [out_c]
    out_c: usize,
    in_c: usize,
    k: usize,
};

const Conv2dW = struct {
    w: []f32, // [out_c, in_c, 3, 3]
    b: []f32, // [out_c]
    out_c: usize,
    in_c: usize,
};

const WNLayer = struct {
    in_w: Conv1dW, // [2*H, H, 5]
    rs_w: Conv1dW, // [2*H or H, H, 1]
};

const WNBlock = struct {
    cond_w: []f32, // [2*H*L, 256]
    cond_b: []f32, // [2*H*L]
    layers: []WNLayer,
    h_ch: usize,
};

const ResCoupling = struct {
    pre: Conv1dW, // [192, 96, 1]
    enc: WNBlock, // H=192, L=4
    post: Conv1dW, // [96, 192, 1]
};

const ResBlock1W = struct {
    convs1: [3]Conv1dW,
    convs2: [3]Conv1dW,
    dilations: [3]usize,
};

pub const OpenVoiceV2 = struct {
    allocator: std.mem.Allocator,
    sf: st.SafetensorsFile,
    owned_bufs: std.ArrayList([]f32),

    // ref_enc
    ref_ln_w: []f32, // [513]
    ref_ln_b: []f32, // [513]
    ref_convs: [6]Conv2dW,
    ref_gru_w_ih: []f32, // [384, 1152]
    ref_gru_w_hh: []f32, // [384, 128]
    ref_gru_b_ih: []f32, // [384]
    ref_gru_b_hh: []f32, // [384]
    ref_proj_w: []f32, // [256, 128]
    ref_proj_b: []f32, // [256]

    // enc_q
    enc_q_pre: Conv1dW, // [192, 513, 1]
    enc_q_wn: WNBlock, // H=192, L=16
    enc_q_proj: Conv1dW, // [384, 192, 1]

    // flow (flows.0, 2, 4, 6; odd indices are Flip)
    flows: [FLOW_BLOCKS]ResCoupling,

    // dec (HiFi-GAN)
    dec_conv_pre: Conv1dW, // [512, 192, 7]
    dec_cond_w: []f32, // [512, 256]
    dec_cond_b: []f32, // [512]
    dec_ups: [4]Conv1dW, // ConvTranspose1d layout [in_c, out_c, k]
    dec_resblocks: [12]ResBlock1W,
    dec_conv_post: Conv1dW, // [1, 32, 7], no bias

    fn loadF32(self: *OpenVoiceV2, name: []const u8) ![]f32 {
        const info = try self.sf.requireTensor(name);
        const buf = try info.copyToF32(self.allocator);
        try self.owned_bufs.append(self.allocator, buf);
        return buf;
    }

    fn loadConv1d(self: *OpenVoiceV2, comptime prefix: []const u8, has_bias: bool, out_c: usize, in_c: usize, k: usize) !Conv1dW {
        const w = try self.loadF32(prefix ++ ".weight");
        const b = if (has_bias) try self.loadF32(prefix ++ ".bias") else null;
        return .{ .w = w, .b = b, .out_c = out_c, .in_c = in_c, .k = k };
    }

    fn loadConv1dFmt(self: *OpenVoiceV2, prefix: []const u8, has_bias: bool, out_c: usize, in_c: usize, k: usize) !Conv1dW {
        var name_buf: [128]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{prefix});
        const w = try self.loadF32(w_name);
        var b: ?[]f32 = null;
        if (has_bias) {
            const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{prefix});
            b = try self.loadF32(b_name);
        }
        return .{ .w = w, .b = b, .out_c = out_c, .in_c = in_c, .k = k };
    }

    fn loadWN(self: *OpenVoiceV2, prefix: []const u8, h_ch: usize, n_layers: usize) !WNBlock {
        var name_buf: [128]u8 = undefined;
        const cw = try self.loadF32(try std.fmt.bufPrint(&name_buf, "{s}.cond_layer.weight", .{prefix}));
        const cb = try self.loadF32(try std.fmt.bufPrint(&name_buf, "{s}.cond_layer.bias", .{prefix}));
        const layers = try self.allocator.alloc(WNLayer, n_layers);
        errdefer self.allocator.free(layers);
        for (0..n_layers) |l| {
            var pbuf: [128]u8 = undefined;
            const in_p = try std.fmt.bufPrint(&pbuf, "{s}.in_layers.{d}", .{ prefix, l });
            const in_w = try self.loadConv1dFmt(in_p, true, 2 * h_ch, h_ch, 5);
            const rs_p = try std.fmt.bufPrint(&pbuf, "{s}.res_skip_layers.{d}", .{ prefix, l });
            const rs_out = if (l + 1 < n_layers) 2 * h_ch else h_ch;
            const rs_w = try self.loadConv1dFmt(rs_p, true, rs_out, h_ch, 1);
            layers[l] = .{ .in_w = in_w, .rs_w = rs_w };
        }
        return .{ .cond_w = cw, .cond_b = cb, .layers = layers, .h_ch = h_ch };
    }

    pub fn init(allocator: std.mem.Allocator, io: std.Io, safetensors_path: []const u8) !OpenVoiceV2 {
        var self = OpenVoiceV2{
            .allocator = allocator,
            .sf = try st.SafetensorsFile.open(allocator, io, safetensors_path),
            .owned_bufs = .empty,
            .ref_ln_w = &.{},
            .ref_ln_b = &.{},
            .ref_convs = undefined,
            .ref_gru_w_ih = &.{},
            .ref_gru_w_hh = &.{},
            .ref_gru_b_ih = &.{},
            .ref_gru_b_hh = &.{},
            .ref_proj_w = &.{},
            .ref_proj_b = &.{},
            .enc_q_pre = undefined,
            .enc_q_wn = .{ .cond_w = &.{}, .cond_b = &.{}, .layers = &.{}, .h_ch = INTER_CH },
            .enc_q_proj = undefined,
            .flows = undefined,
            .dec_conv_pre = undefined,
            .dec_cond_w = &.{},
            .dec_cond_b = &.{},
            .dec_ups = undefined,
            .dec_resblocks = undefined,
            .dec_conv_post = undefined,
        };
        errdefer self.deinit();

        // ref_enc
        self.ref_ln_w = try self.loadF32("ref_enc.layernorm.weight");
        self.ref_ln_b = try self.loadF32("ref_enc.layernorm.bias");
        const ref_filters = [7]usize{ 1, 32, 32, 64, 64, 128, 128 };
        for (0..6) |i| {
            var buf: [64]u8 = undefined;
            const w = try self.loadF32(try std.fmt.bufPrint(&buf, "ref_enc.convs.{d}.weight", .{i}));
            const b = try self.loadF32(try std.fmt.bufPrint(&buf, "ref_enc.convs.{d}.bias", .{i}));
            self.ref_convs[i] = .{ .w = w, .b = b, .out_c = ref_filters[i + 1], .in_c = ref_filters[i] };
        }
        self.ref_gru_w_ih = try self.loadF32("ref_enc.gru.weight_ih_l0");
        self.ref_gru_w_hh = try self.loadF32("ref_enc.gru.weight_hh_l0");
        self.ref_gru_b_ih = try self.loadF32("ref_enc.gru.bias_ih_l0");
        self.ref_gru_b_hh = try self.loadF32("ref_enc.gru.bias_hh_l0");
        self.ref_proj_w = try self.loadF32("ref_enc.proj.weight");
        self.ref_proj_b = try self.loadF32("ref_enc.proj.bias");

        // enc_q
        self.enc_q_pre = try self.loadConv1d("enc_q.pre", true, INTER_CH, N_FREQS, 1);
        self.enc_q_wn = try self.loadWN("enc_q.enc", INTER_CH, ENC_Q_LAYERS);
        self.enc_q_proj = try self.loadConv1d("enc_q.proj", true, INTER_CH * 2, INTER_CH, 1);

        // flow
        for (0..FLOW_BLOCKS) |fi| {
            const idx = fi * 2;
            var pbuf: [64]u8 = undefined;
            const pre_p = try std.fmt.bufPrint(&pbuf, "flow.flows.{d}.pre", .{idx});
            const pre = try self.loadConv1dFmt(pre_p, true, INTER_CH, HALF_CH, 1);
            const enc_p = try std.fmt.bufPrint(&pbuf, "flow.flows.{d}.enc", .{idx});
            const enc = try self.loadWN(enc_p, INTER_CH, FLOW_WN_LAYERS);
            const post_p = try std.fmt.bufPrint(&pbuf, "flow.flows.{d}.post", .{idx});
            const post = try self.loadConv1dFmt(post_p, true, HALF_CH, INTER_CH, 1);
            self.flows[fi] = .{ .pre = pre, .enc = enc, .post = post };
        }

        // dec
        self.dec_conv_pre = try self.loadConv1d("dec.conv_pre", true, 512, INTER_CH, 7);
        self.dec_cond_w = try self.loadF32("dec.cond.weight");
        self.dec_cond_b = try self.loadF32("dec.cond.bias");
        const up_in = [4]usize{ 512, 256, 128, 64 };
        const up_out = [4]usize{ 256, 128, 64, 32 };
        const up_k = [4]usize{ 16, 16, 4, 4 };
        for (0..4) |i| {
            var pbuf: [64]u8 = undefined;
            const p = try std.fmt.bufPrint(&pbuf, "dec.ups.{d}", .{i});
            // ConvTranspose1d weights have shape [in_c, out_c, k]
            self.dec_ups[i] = try self.loadConv1dFmt(p, true, up_out[i], up_in[i], up_k[i]);
        }
        const rb_k = [3]usize{ 3, 7, 11 };
        const rb_d = [3]usize{ 1, 3, 5 };
        for (0..4) |stage| {
            const ch = up_out[stage];
            for (0..3) |ki| {
                const rb_idx = stage * 3 + ki;
                var rb: ResBlock1W = undefined;
                rb.dilations = rb_d;
                for (0..3) |j| {
                    var pbuf: [80]u8 = undefined;
                    rb.convs1[j] = try self.loadConv1dFmt(
                        try std.fmt.bufPrint(&pbuf, "dec.resblocks.{d}.convs1.{d}", .{ rb_idx, j }),
                        true,
                        ch,
                        ch,
                        rb_k[ki],
                    );
                    rb.convs2[j] = try self.loadConv1dFmt(
                        try std.fmt.bufPrint(&pbuf, "dec.resblocks.{d}.convs2.{d}", .{ rb_idx, j }),
                        true,
                        ch,
                        ch,
                        rb_k[ki],
                    );
                }
                self.dec_resblocks[rb_idx] = rb;
            }
        }
        self.dec_conv_post = try self.loadConv1d("dec.conv_post", false, 1, 32, 7);

        return self;
    }

    pub fn deinit(self: *OpenVoiceV2) void {
        if (self.enc_q_wn.layers.len > 0) self.allocator.free(self.enc_q_wn.layers);
        for (&self.flows) |*fl| {
            if (fl.enc.layers.len > 0) self.allocator.free(fl.enc.layers);
        }
        for (self.owned_bufs.items) |b| self.allocator.free(b);
        self.owned_bufs.deinit(self.allocator);
        self.sf.deinit();
    }

    // -----------------------------------------------------------------------
    // .vce Speaker Embedding Cache (256 x f32 = 1024 bytes)
    // -----------------------------------------------------------------------

    pub fn saveVce(io: std.Io, path: []const u8, se: *const [SE_DIM]f32) !void {
        const f = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        try f.writePositionalAll(io, std.mem.sliceAsBytes(se), 0);
    }

    pub fn loadVce(io: std.Io, path: []const u8, out: *[SE_DIM]f32) !bool {
        const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
        defer f.close(io);
        const bytes = std.mem.sliceAsBytes(out);
        const n = f.readPositionalAll(io, bytes, 0) catch return false;
        return n == bytes.len;
    }

    // -----------------------------------------------------------------------
    // Spectrogram (matches `openvoice.mel_processing.spectrogram_torch`)
    // -----------------------------------------------------------------------

    /// Returns linear magnitude spectrogram [N_FREQS, T] = [513, T].
    pub fn spectrogram22k(allocator: std.mem.Allocator, pcm: []const f32) !struct { data: []f32, frames: usize } {
        const pad: usize = (N_FFT - HOP_LEN) / 2; // 384
        const padded_len = pcm.len + 2 * pad;
        const padded = try allocator.alloc(f32, padded_len);
        defer allocator.free(padded);

        // Reflect pad matching torch.nn.functional.pad(mode="reflect")
        for (0..pad) |i| {
            const src_idx = if (pcm.len > 1) pad - i else 0;
            padded[i] = pcm[@min(src_idx, pcm.len - 1)];
        }
        @memcpy(padded[pad .. pad + pcm.len], pcm);
        for (0..pad) |i| {
            const src_idx = if (pcm.len > 1) pcm.len - 2 - i else 0;
            padded[pad + pcm.len + i] = pcm[src_idx];
        }

        const frames: usize = if (padded_len >= N_FFT) (padded_len - N_FFT) / HOP_LEN + 1 else 0;
        const out = try allocator.alloc(f32, N_FREQS * frames);

        var re: [N_FFT]f32 = undefined;
        var im: [N_FFT]f32 = undefined;
        for (0..frames) |t| {
            const off = t * HOP_LEN;
            for (0..N_FFT) |k| {
                re[k] = padded[off + k] * HANN_WIN_1024[k];
                im[k] = 0.0;
            }
            fft1024(&re, &im);
            for (0..N_FREQS) |f| {
                out[f * frames + t] = @sqrt(re[f] * re[f] + im[f] * im[f] + 1e-6);
            }
        }
        return .{ .data = out, .frames = frames };
    }

    // -----------------------------------------------------------------------
    // ref_enc: ReferenceEncoder (0.81M) -> [256]f32
    // -----------------------------------------------------------------------

    pub fn extractSpeakerEmbeddingFromSpec(
        self: *const OpenVoiceV2,
        allocator: std.mem.Allocator,
        spec: []const f32, // [513, T]
        frames: usize,
        out_se: *[SE_DIM]f32,
    ) !void {
        // Transpose [513, T] -> [T, 513] + LayerNorm(513, eps=1e-5)
        var cur = try allocator.alloc(f32, frames * N_FREQS);
        for (0..frames) |t| {
            var sum: f32 = 0.0;
            for (0..N_FREQS) |f| {
                const v = spec[f * frames + t];
                cur[t * N_FREQS + f] = v;
                sum += v;
            }
            const mean = sum / @as(f32, @floatFromInt(N_FREQS));
            var vsum: f32 = 0.0;
            for (0..N_FREQS) |f| {
                const d = cur[t * N_FREQS + f] - mean;
                vsum += d * d;
            }
            const inv_std = 1.0 / @sqrt(vsum / @as(f32, @floatFromInt(N_FREQS)) + 1e-5);
            for (0..N_FREQS) |f| {
                cur[t * N_FREQS + f] = (cur[t * N_FREQS + f] - mean) * inv_std * self.ref_ln_w[f] + self.ref_ln_b[f];
            }
        }

        var cur_c: usize = 1;
        var cur_h: usize = frames;
        var cur_w: usize = N_FREQS;

        for (0..6) |li| {
            const conv = self.ref_convs[li];
            const out_h = (cur_h + 2 - 3) / 2 + 1;
            const out_w = (cur_w + 2 - 3) / 2 + 1;
            const next = try allocator.alloc(f32, conv.out_c * out_h * out_w);
            for (0..conv.out_c) |oc| {
                const bias = conv.b[oc];
                for (0..out_h) |oh| {
                    for (0..out_w) |ow| {
                        var acc: f32 = bias;
                        for (0..cur_c) |ic| {
                            const w_base = (oc * cur_c + ic) * 9;
                            const in_c_base = ic * cur_h * cur_w;
                            inline for (0..3) |kh| {
                                const ih_s: isize = @as(isize, @intCast(oh * 2 + kh)) - 1;
                                if (ih_s >= 0 and ih_s < @as(isize, @intCast(cur_h))) {
                                    const ih: usize = @intCast(ih_s);
                                    const row_off = in_c_base + ih * cur_w;
                                    inline for (0..3) |kw| {
                                        const iw_s: isize = @as(isize, @intCast(ow * 2 + kw)) - 1;
                                        if (iw_s >= 0 and iw_s < @as(isize, @intCast(cur_w))) {
                                            const iw: usize = @intCast(iw_s);
                                            acc += conv.w[w_base + kh * 3 + kw] * cur[row_off + iw];
                                        }
                                    }
                                }
                            }
                        }
                        next[(oc * out_h + oh) * out_w + ow] = if (acc > 0.0) acc else 0.0;
                    }
                }
            }
            allocator.free(cur);
            cur = next;
            cur_c = conv.out_c;
            cur_h = out_h;
            cur_w = out_w;
        }
        defer allocator.free(cur);

        // cur is [128, T_out, 9] -> GRU input [T_out, 1152] where feature = c * 9 + w
        const t_out = cur_h;
        const in_dim = cur_c * cur_w; // 1152
        const h_dim: usize = 128;
        var h: [h_dim]f32 = @splat(0.0);
        var x_t = try allocator.alloc(f32, in_dim);
        defer allocator.free(x_t);
        var gi: [3 * h_dim]f32 = undefined;
        var gh: [3 * h_dim]f32 = undefined;

        for (0..t_out) |t| {
            for (0..cur_c) |c| {
                const src_off = (c * t_out + t) * cur_w;
                @memcpy(x_t[c * cur_w .. (c + 1) * cur_w], cur[src_off .. src_off + cur_w]);
            }
            for (0..3 * h_dim) |g| {
                gi[g] = dotSimd(self.ref_gru_w_ih[g * in_dim .. (g + 1) * in_dim], x_t) + self.ref_gru_b_ih[g];
                gh[g] = dotSimd(self.ref_gru_w_hh[g * h_dim .. (g + 1) * h_dim], &h) + self.ref_gru_b_hh[g];
            }
            var h_next: [h_dim]f32 = undefined;
            for (0..h_dim) |j| {
                const r = sigmoid(gi[j] + gh[j]);
                const z = sigmoid(gi[h_dim + j] + gh[h_dim + j]);
                const n = math.tanh(gi[2 * h_dim + j] + r * gh[2 * h_dim + j]);
                h_next[j] = (1.0 - z) * n + z * h[j];
            }
            h = h_next;
        }

        // Linear(128 -> 256)
        for (0..SE_DIM) |o| {
            out_se[o] = dotSimd(self.ref_proj_w[o * h_dim .. (o + 1) * h_dim], &h) + self.ref_proj_b[o];
        }
    }

    pub fn extractSpeakerEmbedding(self: *const OpenVoiceV2, allocator: std.mem.Allocator, pcm_22k: []const f32, out_se: *[SE_DIM]f32) !void {
        const spec = try spectrogram22k(allocator, pcm_22k);
        defer allocator.free(spec.data);
        try self.extractSpeakerEmbeddingFromSpec(allocator, spec.data, spec.frames, out_se);
    }

    // -----------------------------------------------------------------------
    // enc_q, flow, dec
    // -----------------------------------------------------------------------

    fn runWN(
        allocator: std.mem.Allocator,
        wn: *const WNBlock,
        x_in: []const f32,
        t_len: usize,
        g_se: *const [SE_DIM]f32,
        out: []f32,
        pool: ?*kernels.ThreadPool,
    ) !void {
        const h = wn.h_ch;
        const n_layers = wn.layers.len;
        const g_dim = 2 * h * n_layers;

        // cond_layer(g): 1x1 conv on [256, 1] -> [2*h*L]
        const g_cond = try allocator.alloc(f32, g_dim);
        defer allocator.free(g_cond);
        for (0..g_dim) |o| {
            g_cond[o] = dotSimd(wn.cond_w[o * SE_DIM .. (o + 1) * SE_DIM], g_se) + wn.cond_b[o];
        }

        const x = try allocator.alloc(f32, h * t_len);
        defer allocator.free(x);
        @memcpy(x, x_in);

        const acts_in = try allocator.alloc(f32, 2 * h * t_len);
        defer allocator.free(acts_in);
        const acts = try allocator.alloc(f32, h * t_len);
        defer allocator.free(acts);
        const rs_buf = try allocator.alloc(f32, 2 * h * t_len);
        defer allocator.free(rs_buf);

        @memset(out, 0.0);

        for (0..n_layers) |l| {
            const layer = wn.layers[l];
            conv1dForward(layer.in_w, x, t_len, 1, 2, acts_in, pool);

            const g_off = l * 2 * h;
            for (0..h) |c| {
                const g_t = g_cond[g_off + c];
                const g_s = g_cond[g_off + h + c];
                const row_a = c * t_len;
                const row_b = (h + c) * t_len;
                for (0..t_len) |t| {
                    const ta = math.tanh(acts_in[row_a + t] + g_t);
                    const sa = sigmoid(acts_in[row_b + t] + g_s);
                    acts[row_a + t] = ta * sa;
                }
            }

            const rs_slice = rs_buf[0 .. layer.rs_w.out_c * t_len];
            conv1dForward(layer.rs_w, acts, t_len, 1, 0, rs_slice, pool);

            if (l + 1 < n_layers) {
                for (0..h * t_len) |idx| {
                    x[idx] += rs_slice[idx];
                    out[idx] += rs_slice[h * t_len + idx];
                }
            } else {
                for (0..h * t_len) |idx| {
                    out[idx] += rs_slice[idx];
                }
            }
        }
    }

    /// PosteriorEncoder forward with `zero_g = true` (`g = zeros`).
    /// Returns `m_q` ([192, T]) plus optional Gaussian noise scaled by `tau` * `exp(logs_q)`.
    pub fn encodePosterior(
        self: *const OpenVoiceV2,
        allocator: std.mem.Allocator,
        spec: []const f32, // [513, T]
        t_len: usize,
        tau: f32,
        seed: u64,
        out_z: []f32, // [192, T]
        pool: ?*kernels.ThreadPool,
    ) !void {
        const zero_g: [SE_DIM]f32 = @splat(0.0);
        const h = try allocator.alloc(f32, INTER_CH * t_len);
        defer allocator.free(h);
        conv1dForward(self.enc_q_pre, spec, t_len, 1, 0, h, pool);

        const wn_out = try allocator.alloc(f32, INTER_CH * t_len);
        defer allocator.free(wn_out);
        try runWN(allocator, &self.enc_q_wn, h, t_len, &zero_g, wn_out, pool);

        const stats = try allocator.alloc(f32, INTER_CH * 2 * t_len);
        defer allocator.free(stats);
        conv1dForward(self.enc_q_proj, wn_out, t_len, 1, 0, stats, pool);

        const sz = INTER_CH * t_len;
        if (tau == 0.0) {
            @memcpy(out_z[0..sz], stats[0..sz]);
        } else {
            var rng = std.Random.DefaultPrng.init(seed);
            const rand = rng.random();
            for (0..sz) |i| {
                const m = stats[i];
                const logs = stats[sz + i];
                out_z[i] = m + rand.floatNorm(f32) * tau * @exp(logs);
            }
        }
    }

    pub fn runFlow(
        self: *const OpenVoiceV2,
        allocator: std.mem.Allocator,
        x_io: []f32, // [192, T], modified in-place
        t_len: usize,
        g_se: *const [SE_DIM]f32,
        reverse: bool,
        pool: ?*kernels.ThreadPool,
    ) !void {
        const h_buf = try allocator.alloc(f32, INTER_CH * t_len);
        defer allocator.free(h_buf);
        const wn_out = try allocator.alloc(f32, INTER_CH * t_len);
        defer allocator.free(wn_out);
        const m_buf = try allocator.alloc(f32, HALF_CH * t_len);
        defer allocator.free(m_buf);
        const flip_tmp = try allocator.alloc(f32, t_len);
        defer allocator.free(flip_tmp);

        for (0..FLOW_BLOCKS) |step| {
            const fi = if (!reverse) step else FLOW_BLOCKS - 1 - step;
            if (reverse) {
                // Reverse order: Flip comes BEFORE ResidualCouplingLayer
                flipChannels(x_io, INTER_CH, t_len, flip_tmp);
            }

            const fl = &self.flows[fi];
            const x0 = x_io[0 .. HALF_CH * t_len];
            const x1 = x_io[HALF_CH * t_len .. INTER_CH * t_len];

            conv1dForward(fl.pre, x0, t_len, 1, 0, h_buf, pool);
            try runWN(allocator, &fl.enc, h_buf, t_len, g_se, wn_out, pool);
            conv1dForward(fl.post, wn_out, t_len, 1, 0, m_buf, pool);

            if (!reverse) {
                for (0..HALF_CH * t_len) |i| x1[i] += m_buf[i];
                flipChannels(x_io, INTER_CH, t_len, flip_tmp);
            } else {
                for (0..HALF_CH * t_len) |i| x1[i] -= m_buf[i];
            }
        }
    }

    /// HiFi-GAN Generator with `zero_g = true` (`g = zeros`).
    /// Input `z`: [192, T], returns PCM [T * 256] at 22050 Hz.
    pub fn decodeHiFiGAN(
        self: *const OpenVoiceV2,
        allocator: std.mem.Allocator,
        z: []const f32,
        t_len: usize,
        pool: ?*kernels.ThreadPool,
    ) ![]f32 {
        const zero_g: [SE_DIM]f32 = @splat(0.0);
        var cur_c: usize = 512;
        var cur_t: usize = t_len;
        var cur = try allocator.alloc(f32, cur_c * cur_t);
        conv1dForward(self.dec_conv_pre, z, t_len, 1, 3, cur, pool);

        // + cond(zero_g)
        for (0..cur_c) |c| {
            const gb = dotSimd(self.dec_cond_w[c * SE_DIM .. (c + 1) * SE_DIM], &zero_g) + self.dec_cond_b[c];
            const off = c * cur_t;
            for (0..cur_t) |t| cur[off + t] += gb;
        }

        const up_rates = [4]usize{ 8, 8, 2, 2 };
        for (0..4) |stage| {
            leakyReluInPlace(cur, LRELU_SLOPE);
            const up = self.dec_ups[stage];
            const stride = up_rates[stage];
            const pad = (up.k - stride) / 2;
            const next_t = (cur_t - 1) * stride - 2 * pad + up.k;
            const next = try allocator.alloc(f32, up.out_c * next_t);
            convTranspose1dForward(up, cur, cur_t, stride, pad, next, pool);
            allocator.free(cur);
            cur = next;
            cur_c = up.out_c;
            cur_t = next_t;

            // Average 3 ResBlock1 outputs
            const acc = try allocator.alloc(f32, cur_c * cur_t);
            defer allocator.free(acc);
            @memset(acc, 0.0);
            const rb_out = try allocator.alloc(f32, cur_c * cur_t);
            defer allocator.free(rb_out);
            const rb_tmp = try allocator.alloc(f32, cur_c * cur_t);
            defer allocator.free(rb_tmp);
            const rb_mid = try allocator.alloc(f32, cur_c * cur_t);
            defer allocator.free(rb_mid);

            for (0..3) |ki| {
                const rb = self.dec_resblocks[stage * 3 + ki];
                @memcpy(rb_out, cur);
                for (0..3) |j| {
                    const c1 = rb.convs1[j];
                    const c2 = rb.convs2[j];
                    const d1 = rb.dilations[j];
                    const p1 = (c1.k * d1 - d1) / 2;
                    const p2 = (c2.k - 1) / 2;

                    @memcpy(rb_tmp, rb_out);
                    leakyReluInPlace(rb_tmp, LRELU_SLOPE);
                    conv1dForward(c1, rb_tmp, cur_t, d1, p1, rb_mid, pool);
                    leakyReluInPlace(rb_mid, LRELU_SLOPE);
                    conv1dForward(c2, rb_mid, cur_t, 1, p2, rb_tmp, pool);
                    for (0..cur_c * cur_t) |idx| rb_out[idx] += rb_tmp[idx];
                }
                for (0..cur_c * cur_t) |idx| acc[idx] += rb_out[idx];
            }
            const inv3: f32 = 1.0 / 3.0;
            for (0..cur_c * cur_t) |idx| cur[idx] = acc[idx] * inv3;
        }
        defer allocator.free(cur);

        leakyReluInPlace(cur, LRELU_POST_SLOPE);
        const pcm = try allocator.alloc(f32, cur_t);
        conv1dForward(self.dec_conv_post, cur, cur_t, 1, 3, pcm, pool);
        for (pcm) |*s| s.* = math.tanh(s.*);
        return pcm;
    }

    /// Run stages 1..3 (`resample -> spec -> ref_enc -> enc_q -> flow fwd -> flow inv`)
    /// returning target latents `z` [192, frames] so decoding can run on CPU or Metal GPU.
    pub fn encodeTargetLatents(
        self: *const OpenVoiceV2,
        allocator: std.mem.Allocator,
        src_pcm: []const f32,
        src_sr: u32,
        tgt_se: *const [SE_DIM]f32,
        tau: f32,
        seed: u64,
        pool: ?*kernels.ThreadPool,
    ) !struct { z: []f32, frames: usize } {
        const pcm_22k = if (src_sr != SAMPLE_RATE)
            try audio_master.resampleLinear(allocator, src_pcm, src_sr, SAMPLE_RATE)
        else
            try allocator.dupe(f32, src_pcm);
        defer allocator.free(pcm_22k);

        const spec = try spectrogram22k(allocator, pcm_22k);
        defer allocator.free(spec.data);

        var src_se: [SE_DIM]f32 = undefined;
        try self.extractSpeakerEmbeddingFromSpec(allocator, spec.data, spec.frames, &src_se);

        const z = try allocator.alloc(f32, INTER_CH * spec.frames);
        errdefer allocator.free(z);
        try self.encodePosterior(allocator, spec.data, spec.frames, tau, seed, z, pool);
        try self.runFlow(allocator, z, spec.frames, &src_se, false, pool);
        try self.runFlow(allocator, z, spec.frames, tgt_se, true, pool);
        return .{ .z = z, .frames = spec.frames };
    }

    /// Convert mono PCM from `src_sr` into target speaker timbre (`tgt_se`) and return PCM at `src_sr`.
    pub fn convert(
        self: *const OpenVoiceV2,
        allocator: std.mem.Allocator,
        io: std.Io,
        src_pcm: []const f32,
        src_sr: u32,
        tgt_se: *const [SE_DIM]f32,
        tau: f32,
        seed: u64,
    ) ![]f32 {
        var pool: kernels.ThreadPool = undefined;
        try pool.init(io, 4);
        defer pool.deinit();
        pool.beginBurst();
        defer pool.endBurst();

        const lat = try self.encodeTargetLatents(allocator, src_pcm, src_sr, tgt_se, tau, seed, &pool);
        defer allocator.free(lat.z);

        const out_22k = try self.decodeHiFiGAN(allocator, lat.z, lat.frames, &pool);
        defer allocator.free(out_22k);

        if (src_sr != SAMPLE_RATE) {
            return audio_master.resampleLinear(allocator, out_22k, SAMPLE_RATE, src_sr);
        }
        return allocator.dupe(f32, out_22k);
    }
};

// ---------------------------------------------------------------------------
// Math & Conv Helpers (SIMD @Vector(4, f32))
// ---------------------------------------------------------------------------

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn leakyReluInPlace(x: []f32, slope: f32) void {
    const zero: Vec8 = @splat(0.0);
    const sv: Vec8 = @splat(slope);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: Vec8 = x[i..][0..8].*;
        x[i..][0..8].* = @select(f32, v > zero, v, v * sv);
    }
    while (i < x.len) : (i += 1) {
        if (x[i] < 0.0) x[i] *= slope;
    }
}

fn flipChannels(x: []f32, ch: usize, t_len: usize, tmp: []f32) void {
    var lo: usize = 0;
    var hi: usize = ch - 1;
    while (lo < hi) : ({
        lo += 1;
        hi -= 1;
    }) {
        const a = x[lo * t_len .. (lo + 1) * t_len];
        const b = x[hi * t_len .. (hi + 1) * t_len];
        @memcpy(tmp[0..t_len], a);
        @memcpy(a, b);
        @memcpy(b, tmp[0..t_len]);
    }
}

fn dotSimd(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    var acc: Vec4 = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        const va: Vec4 = a[i..][0..4].*;
        const vb: Vec4 = b[i..][0..4].*;
        acc += va * vb;
    }
    var sum: f32 = acc[0] + acc[1] + acc[2] + acc[3];
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

fn axpyVec8(o_row: []f32, x_row: []const f32, t_lo: usize, t_hi: usize, shift: isize, wv: f32) void {
    const vw: Vec8 = @splat(wv);
    var t: usize = t_lo;
    while (t + 16 <= t_hi) : (t += 16) {
        const xi: usize = @intCast(@as(isize, @intCast(t)) + shift);
        const vo0: Vec8 = o_row[t..][0..8].*;
        const vx0: Vec8 = x_row[xi..][0..8].*;
        const vo1: Vec8 = o_row[t + 8 ..][0..8].*;
        const vx1: Vec8 = x_row[xi + 8 ..][0..8].*;
        o_row[t..][0..8].* = vo0 + vx0 * vw;
        o_row[t + 8 ..][0..8].* = vo1 + vx1 * vw;
    }
    while (t + 8 <= t_hi) : (t += 8) {
        const xi: usize = @intCast(@as(isize, @intCast(t)) + shift);
        const vo: Vec8 = o_row[t..][0..8].*;
        const vx: Vec8 = x_row[xi..][0..8].*;
        o_row[t..][0..8].* = vo + vx * vw;
    }
    while (t < t_hi) : (t += 1) {
        const xi: usize = @intCast(@as(isize, @intCast(t)) + shift);
        o_row[t] += x_row[xi] * wv;
    }
}

fn conv1dTile(cw: Conv1dW, x: []const f32, t_len: usize, dilation: usize, pad: usize, out: []f32, oc: usize, t0: usize, t1: usize) void {
    const in_c = cw.in_c;
    const k = cw.k;
    const o_row = out[oc * t_len .. (oc + 1) * t_len];
    const bias: f32 = if (cw.b) |b| b[oc] else 0.0;
    @memset(o_row[t0..t1], bias);

    if (k == 1 and pad == 0) {
        for (0..in_c) |ic| {
            axpyVec8(o_row, x[ic * t_len .. (ic + 1) * t_len], t0, t1, 0, cw.w[oc * in_c + ic]);
        }
        return;
    }

    for (0..in_c) |ic| {
        const x_row = x[ic * t_len .. (ic + 1) * t_len];
        const w_slice = cw.w[(oc * in_c + ic) * k ..][0..k];
        for (0..k) |ki| {
            const shift: isize = @as(isize, @intCast(ki * dilation)) - @as(isize, @intCast(pad));
            const valid_lo: usize = if (shift < 0) @intCast(-shift) else 0;
            const valid_hi_s: isize = @as(isize, @intCast(t_len)) - shift;
            if (valid_hi_s <= 0) continue;
            const valid_hi: usize = @min(t_len, @as(usize, @intCast(valid_hi_s)));
            const lo = @max(t0, valid_lo);
            const hi = @min(t1, valid_hi);
            if (lo < hi) {
                axpyVec8(o_row, x_row, lo, hi, shift, w_slice[ki]);
            }
        }
    }
}

const Conv1dCtx = struct {
    cw: Conv1dW,
    x: []const f32,
    t_len: usize,
    dilation: usize,
    pad: usize,
    out: []f32,
    split_time: bool,
};

fn conv1dTile4(cw: Conv1dW, x: []const f32, t_len: usize, dilation: usize, pad: usize, out: []f32, oc0: usize, t0: usize, t1: usize) void {
    const in_c = cw.in_c;
    const k = cw.k;
    const o0 = out[(oc0 + 0) * t_len .. (oc0 + 1) * t_len];
    const o1 = out[(oc0 + 1) * t_len .. (oc0 + 2) * t_len];
    const o2 = out[(oc0 + 2) * t_len .. (oc0 + 3) * t_len];
    const o3 = out[(oc0 + 3) * t_len .. (oc0 + 4) * t_len];
    if (cw.b) |b| {
        @memset(o0[t0..t1], b[oc0 + 0]);
        @memset(o1[t0..t1], b[oc0 + 1]);
        @memset(o2[t0..t1], b[oc0 + 2]);
        @memset(o3[t0..t1], b[oc0 + 3]);
    } else {
        @memset(o0[t0..t1], 0.0);
        @memset(o1[t0..t1], 0.0);
        @memset(o2[t0..t1], 0.0);
        @memset(o3[t0..t1], 0.0);
    }

    const w0_base = (oc0 + 0) * in_c * k;
    const w1_base = (oc0 + 1) * in_c * k;
    const w2_base = (oc0 + 2) * in_c * k;
    const w3_base = (oc0 + 3) * in_c * k;

    for (0..in_c) |ic| {
        const x_row = x[ic * t_len .. (ic + 1) * t_len];
        const ik = ic * k;
        for (0..k) |ki| {
            const shift: isize = @as(isize, @intCast(ki * dilation)) - @as(isize, @intCast(pad));
            const valid_lo: usize = if (shift < 0) @intCast(-shift) else 0;
            const valid_hi_s: isize = @as(isize, @intCast(t_len)) - shift;
            if (valid_hi_s <= 0) continue;
            const valid_hi: usize = @min(t_len, @as(usize, @intCast(valid_hi_s)));
            const lo = @max(t0, valid_lo);
            const hi = @min(t1, valid_hi);
            if (lo >= hi) continue;

            const s0 = cw.w[w0_base + ik + ki];
            const s1 = cw.w[w1_base + ik + ki];
            const s2 = cw.w[w2_base + ik + ki];
            const s3 = cw.w[w3_base + ik + ki];
            const vw0: Vec8 = @splat(s0);
            const vw1: Vec8 = @splat(s1);
            const vw2: Vec8 = @splat(s2);
            const vw3: Vec8 = @splat(s3);

            var t: usize = lo;
            while (t + 8 <= hi) : (t += 8) {
                const xi: usize = @intCast(@as(isize, @intCast(t)) + shift);
                const vx: Vec8 = x_row[xi..][0..8].*;
                o0[t..][0..8].* = @mulAdd(Vec8, vx, vw0, o0[t..][0..8].*);
                o1[t..][0..8].* = @mulAdd(Vec8, vx, vw1, o1[t..][0..8].*);
                o2[t..][0..8].* = @mulAdd(Vec8, vx, vw2, o2[t..][0..8].*);
                o3[t..][0..8].* = @mulAdd(Vec8, vx, vw3, o3[t..][0..8].*);
            }
            while (t < hi) : (t += 1) {
                const xi: usize = @intCast(@as(isize, @intCast(t)) + shift);
                const xv = x_row[xi];
                o0[t] += xv * s0;
                o1[t] += xv * s1;
                o2[t] += xv * s2;
                o3[t] += xv * s3;
            }
        }
    }
}

fn conv1dWorker(raw_ctx: *const anyopaque, worker_id: usize, n_workers: usize) void {
    const ctx: *const Conv1dCtx = @ptrCast(@alignCast(raw_ctx));
    if (ctx.split_time) {
        const n_tiles = (ctx.t_len + TILE_T - 1) / TILE_T;
        var ti = worker_id;
        while (ti < n_tiles) : (ti += n_workers) {
            const t0 = ti * TILE_T;
            const t1 = @min(ctx.t_len, t0 + TILE_T);
            var oc: usize = 0;
            while (oc + 4 <= ctx.cw.out_c) : (oc += 4) {
                conv1dTile4(ctx.cw, ctx.x, ctx.t_len, ctx.dilation, ctx.pad, ctx.out, oc, t0, t1);
            }
            while (oc < ctx.cw.out_c) : (oc += 1) {
                conv1dTile(ctx.cw, ctx.x, ctx.t_len, ctx.dilation, ctx.pad, ctx.out, oc, t0, t1);
            }
        }
    } else {
        // Group output channels in blocks of 4 so each worker loads x_row once per 4 outputs
        const n_blocks = ctx.cw.out_c / 4;
        var bi = worker_id;
        while (bi < n_blocks) : (bi += n_workers) {
            const oc0 = bi * 4;
            var t0: usize = 0;
            while (t0 < ctx.t_len) : (t0 += TILE_T) {
                const t1 = @min(ctx.t_len, t0 + TILE_T);
                conv1dTile4(ctx.cw, ctx.x, ctx.t_len, ctx.dilation, ctx.pad, ctx.out, oc0, t0, t1);
            }
        }
        if (worker_id == 0) {
            var oc = n_blocks * 4;
            while (oc < ctx.cw.out_c) : (oc += 1) {
                var t0: usize = 0;
                while (t0 < ctx.t_len) : (t0 += TILE_T) {
                    const t1 = @min(ctx.t_len, t0 + TILE_T);
                    conv1dTile(ctx.cw, ctx.x, ctx.t_len, ctx.dilation, ctx.pad, ctx.out, oc, t0, t1);
                }
            }
        }
    }
}

fn conv1dForward(cw: Conv1dW, x: []const f32, t_len: usize, dilation: usize, pad: usize, out: []f32, pool: ?*kernels.ThreadPool) void {
    const split_time = (cw.out_c < 4 and t_len >= TILE_T * 2);
    const ctx = Conv1dCtx{
        .cw = cw,
        .x = x,
        .t_len = t_len,
        .dilation = dilation,
        .pad = pad,
        .out = out,
        .split_time = split_time,
    };
    if (pool) |p| {
        if (cw.out_c >= 4 or split_time) {
            p.dispatch(conv1dWorker, &ctx);
            return;
        }
    }
    conv1dWorker(&ctx, 0, 1);
}

const ConvT1dCtx = struct {
    cw: Conv1dW,
    x: []const f32,
    in_t: usize,
    stride: usize,
    pad: usize,
    out_t: usize,
    out: []f32,
};

fn convTranspose1dWorker(raw_ctx: *const anyopaque, worker_id: usize, n_workers: usize) void {
    const ctx: *const ConvT1dCtx = @ptrCast(@alignCast(raw_ctx));
    const cw = ctx.cw;
    const in_c = cw.in_c;
    const out_c = cw.out_c;
    const k = cw.k;
    const in_t = ctx.in_t;
    const stride = ctx.stride;
    const pad = ctx.pad;
    const out_t = ctx.out_t;

    var oc = worker_id;
    while (oc < out_c) : (oc += n_workers) {
        const o_row = ctx.out[oc * out_t .. (oc + 1) * out_t];
        const bias: f32 = if (cw.b) |b| b[oc] else 0.0;
        @memset(o_row, bias);

        for (0..in_c) |ic| {
            const x_row = ctx.x[ic * in_t .. (ic + 1) * in_t];
            const w_slice = cw.w[(ic * out_c + oc) * k ..][0..k];
            for (0..k) |ki| {
                const wv = w_slice[ki];
                // Valid t satisfies: 0 <= t * stride + ki - pad < out_t
                const t_start: usize = if (ki < pad) (pad - ki + stride - 1) / stride else 0;
                const hi_num = out_t + pad;
                const t_end: usize = if (hi_num > ki) @min(in_t, (hi_num - ki + stride - 1) / stride) else 0;
                var o_idx: usize = @intCast(@as(isize, @intCast(t_start * stride)) + @as(isize, @intCast(ki)) - @as(isize, @intCast(pad)));
                for (t_start..t_end) |t| {
                    o_row[o_idx] += x_row[t] * wv;
                    o_idx += stride;
                }
            }
        }
    }
}

fn convTranspose1dForward(cw: Conv1dW, x: []const f32, in_t: usize, stride: usize, pad: usize, out: []f32, pool: ?*kernels.ThreadPool) void {
    // PyTorch ConvTranspose1d weight layout: [in_c, out_c, k]
    const out_t = (in_t - 1) * stride - 2 * pad + cw.k;
    const ctx = ConvT1dCtx{
        .cw = cw,
        .x = x,
        .in_t = in_t,
        .stride = stride,
        .pad = pad,
        .out_t = out_t,
        .out = out,
    };
    if (pool) |p| {
        if (cw.out_c >= 4) {
            p.dispatch(convTranspose1dWorker, &ctx);
            return;
        }
    }
    convTranspose1dWorker(&ctx, 0, 1);
}

fn fft1024(re: *[N_FFT]f32, im: *[N_FFT]f32) void {
    // Bit-reversal permutation
    var j: usize = 0;
    for (1..N_FFT) |i| {
        var bit: usize = N_FFT >> 1;
        while (j & bit != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std.mem.swap(f32, &re[i], &re[j]);
            std.mem.swap(f32, &im[i], &im[j]);
        }
    }
    var len: usize = 2;
    while (len <= N_FFT) : (len <<= 1) {
        const ang: f32 = -2.0 * math.pi / @as(f32, @floatFromInt(len));
        const wlen_re = @cos(ang);
        const wlen_im = @sin(ang);
        var i: usize = 0;
        while (i < N_FFT) : (i += len) {
            var w_re: f32 = 1.0;
            var w_im: f32 = 0.0;
            const half = len >> 1;
            for (0..half) |k| {
                const u_re = re[i + k];
                const u_im = im[i + k];
                const v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                const v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                const next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Parity Test Helper (reads NumPy .npy f32 dumps when present)
// ---------------------------------------------------------------------------

fn readNpyF32(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const stat = try f.stat(io);
    const bytes = try allocator.alloc(u8, @intCast(stat.size));
    defer allocator.free(bytes);
    const n = try f.readPositionalAll(io, bytes, 0);
    if (n < 10 or !std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const major = bytes[6];
    const hdr_len: usize = if (major == 1)
        std.mem.readInt(u16, bytes[8..10], .little)
    else
        std.mem.readInt(u32, bytes[8..12], .little);
    const data_off: usize = (if (major == 1) @as(usize, 10) else @as(usize, 12)) + hdr_len;
    const count = (n - data_off) / 4;
    const out = try allocator.alloc(f32, count);
    @memcpy(std.mem.sliceAsBytes(out), bytes[data_off .. data_off + count * 4]);
    return out;
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
    const n = @min(a.len, b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..n) |i| {
        const av: f64 = a[i];
        const bv: f64 = b[i];
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom < 1e-12) return 0.0;
    return dot / denom;
}

test "OpenVoiceV2 parity against Python references (if exported)" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const model_path = "/Users/vedmalex/work/tts-ipa-pipeline/checkpoints/experts_v1/openvoice_v2.safetensors";
    const tmp = if (std.c.getenv("TMPDIR")) |p| std.mem.trimEnd(u8, std.mem.span(p), "/") else return;
    var dir_buf: [512]u8 = undefined;
    const pdir = try std.fmt.bufPrint(&dir_buf, "{s}/openvoice_test/parity_refs", .{tmp});

    var pbuf: [640]u8 = undefined;
    const y_src_path = try std.fmt.bufPrint(&pbuf, "{s}/y_src.npy", .{pdir});
    const probe = std.Io.Dir.cwd().openFile(io, y_src_path, .{}) catch return;
    probe.close(io);

    var m = try OpenVoiceV2.init(allocator, io, model_path);
    defer m.deinit();

    const y_src = try readNpyF32(allocator, io, y_src_path);
    defer allocator.free(y_src);
    const y_ref = try readNpyF32(allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/y_ref.npy", .{pdir}));
    defer allocator.free(y_ref);
    const ref_spec_src = try readNpyF32(allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/spec_src.npy", .{pdir}));
    defer allocator.free(ref_spec_src);
    const ref_tgt_se = try readNpyF32(allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/tgt_se.npy", .{pdir}));
    defer allocator.free(ref_tgt_se);
    const ref_src_se = try readNpyF32(allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/src_se.npy", .{pdir}));
    defer allocator.free(ref_src_se);
    const ref_z = try readNpyF32(allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/z.npy", .{pdir}));
    defer allocator.free(ref_z);
    const ref_z_p = try readNpyF32(allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/z_p.npy", .{pdir}));
    defer allocator.free(ref_z_p);
    const ref_z_hat = try readNpyF32(allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/z_hat.npy", .{pdir}));
    defer allocator.free(ref_z_hat);
    const ref_o_hat = try readNpyF32(allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/o_hat.npy", .{pdir}));
    defer allocator.free(ref_o_hat);

    const spec_src = try OpenVoiceV2.spectrogram22k(allocator, y_src);
    defer allocator.free(spec_src.data);
    const cos_spec = cosineSim(spec_src.data, ref_spec_src);
    std.debug.print("\n[parity] spec_src len={d}/{d} cos={d:.6}\n", .{ spec_src.data.len, ref_spec_src.len, cos_spec });
    try std.testing.expectEqual(ref_spec_src.len, spec_src.data.len);
    try std.testing.expect(cos_spec >= 0.999);

    var tgt_se: [SE_DIM]f32 = undefined;
    try m.extractSpeakerEmbedding(allocator, y_ref, &tgt_se);
    const cos_tgt = cosineSim(&tgt_se, ref_tgt_se);
    std.debug.print("[parity] tgt_se cos={d:.6}\n", .{cos_tgt});
    try std.testing.expect(cos_tgt >= 0.999);

    var src_se: [SE_DIM]f32 = undefined;
    try m.extractSpeakerEmbeddingFromSpec(allocator, spec_src.data, spec_src.frames, &src_se);
    const cos_src = cosineSim(&src_se, ref_src_se);
    std.debug.print("[parity] src_se cos={d:.6}\n", .{cos_src});
    try std.testing.expect(cos_src >= 0.999);

    const z = try allocator.alloc(f32, INTER_CH * spec_src.frames);
    defer allocator.free(z);
    try m.encodePosterior(allocator, spec_src.data, spec_src.frames, 0.0, 42, z, null);
    const cos_z = cosineSim(z, ref_z);
    std.debug.print("[parity] z cos={d:.6}\n", .{cos_z});
    try std.testing.expect(cos_z >= 0.999);

    try m.runFlow(allocator, z, spec_src.frames, &src_se, false, null);
    const cos_zp = cosineSim(z, ref_z_p);
    std.debug.print("[parity] z_p cos={d:.6}\n", .{cos_zp});
    try std.testing.expect(cos_zp >= 0.999);

    try m.runFlow(allocator, z, spec_src.frames, &tgt_se, true, null);
    const cos_zhat = cosineSim(z, ref_z_hat);
    std.debug.print("[parity] z_hat cos={d:.6}\n", .{cos_zhat});
    try std.testing.expect(cos_zhat >= 0.999);

    const o_hat = try m.decodeHiFiGAN(allocator, z, spec_src.frames, null);
    defer allocator.free(o_hat);
    const cos_o = cosineSim(o_hat, ref_o_hat);
    std.debug.print("[parity] o_hat len={d}/{d} cos={d:.6}\n", .{ o_hat.len, ref_o_hat.len, cos_o });
    try std.testing.expectEqual(ref_o_hat.len, o_hat.len);
    try std.testing.expect(cos_o >= 0.999);
}
