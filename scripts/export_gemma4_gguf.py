#!/usr/bin/env python3
"""Export HuggingFace Google Gemma 4 (E2B-it / E4B-it) safetensors -> GGUF v3 for z-infer.

Zero torch/transformers dependency: reads safetensors via mmap + numpy (chunked for large
embedding/PLE tables so peak RAM stays < 1.5 GB).

Supports:
  --quant q5_mix (default): embed_tokens=Q8_0, 2D weights=Q5_0, PLE=Q4_0, 1D/scalars=F32
  --quant q5_0 | q4_0 | q8_0 | f16
  --text-only / --no-audio / --no-vision (default: full multimodal text + audio + vision)
  --hf-repo google/gemma-4-E2B-it --download-clean (downloads into $TMPDIR, converts, cleans up)
"""
from __future__ import annotations
import argparse
import json
import mmap
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile
import time
import numpy as np

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q8_0 = 8


def bf16_to_f32(raw: memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32).reshape(shape)


def load_slice_f32(mm: mmap.mmap, base_off: int, dtype: str, byte_start: int, byte_end: int, shape: tuple[int, ...]) -> np.ndarray:
    raw = mm[base_off + byte_start : base_off + byte_end]
    if dtype == "BF16":
        return bf16_to_f32(raw, shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def quantize_q8_0(w: np.ndarray) -> bytes:
    """GGML Q8_0: 32 elems -> f16 scale (2B) + 32 x int8 (32B) = 34B."""
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    d = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float32)
    inv_d = np.where(d > 0, 1.0 / d, 0.0)
    qs = np.clip(np.round(w * inv_d), -127, 127).astype(np.int8)
    d_f16 = d.squeeze(-1).astype(np.float16)
    out = np.empty((w.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q5_0(w: np.ndarray) -> bytes:
    """GGML Q5_0: 32 elems -> f16 scale (2B) + 4B qh + 16B qs = 22B."""
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    d = np.where(amax > 0, amax / 15.0, 0.0).astype(np.float32)
    inv_d = np.where(d > 0, 1.0 / d, 0.0)
    q = np.clip(np.round(w * inv_d + 16.0), 0, 31).astype(np.uint8)
    lo4 = q & 0x0F
    hi1 = (q >> 4) & 0x01
    qs = lo4[:, :16] | (lo4[:, 16:] << 4)
    bits = (hi1.astype(np.uint32) << np.arange(32, dtype=np.uint32)[None, :]).sum(axis=1).astype(np.uint32)
    d_f16 = d.squeeze(-1).astype(np.float16)
    out = np.empty((w.shape[0], 22), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:6] = bits.view(np.uint8).reshape(-1, 4)
    out[:, 6:22] = qs
    return out.tobytes()


def quantize_q4_0(w: np.ndarray) -> bytes:
    """GGML Q4_0: 32 elems -> f16 scale (2B) + 16B qs (lo=0..15, hi=16..31, offset +8) = 18B."""
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    d = np.where(amax > 0, amax / 7.0, 0.0).astype(np.float32)
    inv_d = np.where(d > 0, 1.0 / d, 0.0)
    q = np.clip(np.round(w * inv_d + 8.0), 0, 15).astype(np.uint8)
    qs = q[:, :16] | (q[:, 16:] << 4)
    d_f16 = d.squeeze(-1).astype(np.float16)
    out = np.empty((w.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:18] = qs
    return out.tobytes()


def write_string(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def write_kv_u32(buf: bytearray, k: str, v: int) -> None:
    write_string(buf, k)
    buf.extend(struct.pack("<II", GGUF_TYPE_UINT32, int(v)))


def write_kv_f32(buf: bytearray, k: str, v: float) -> None:
    write_string(buf, k)
    buf.extend(struct.pack("<If", GGUF_TYPE_FLOAT32, float(v)))


def write_kv_str(buf: bytearray, k: str, v: str) -> None:
    write_string(buf, k)
    buf.extend(struct.pack("<I", GGUF_TYPE_STRING))
    write_string(buf, v)


def write_kv_u32_array(buf: bytearray, k: str, items: list[int]) -> None:
    write_string(buf, k)
    buf.extend(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT32, len(items)))
    for it in items:
        buf.extend(struct.pack("<I", int(it)))


def write_kv_str_array(buf: bytearray, k: str, items: list[str]) -> None:
    write_string(buf, k)
    buf.extend(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(items)))
    for it in items:
        write_string(buf, it)


def choose_ggml_type(name: str, shape: list[int], quant: str) -> int:
    # 1D tensors, scalars, conv kernels -> F32
    if len(shape) != 2 or shape[1] % 32 != 0:
        return GGML_TYPE_F32
    if quant == "f16":
        return GGML_TYPE_F16
    if quant == "q8_0":
        return GGML_TYPE_Q8_0
    if quant == "q5_0":
        return GGML_TYPE_Q5_0
    if quant == "q4_0":
        return GGML_TYPE_Q4_0
    # q5_mix: minimal quality loss with compact size
    if name == "model.language_model.embed_tokens.weight":
        return GGML_TYPE_Q8_0
    if name == "model.language_model.embed_tokens_per_layer.weight":
        return GGML_TYPE_Q4_0
    return GGML_TYPE_Q5_0


def tensor_nbytes(shape: list[int], gtype: int) -> int:
    nelem = 1
    for d in shape:
        nelem *= d
    if gtype == GGML_TYPE_F32:
        return nelem * 4
    if gtype == GGML_TYPE_F16:
        return nelem * 2
    if gtype == GGML_TYPE_Q4_0:
        assert nelem % 32 == 0
        return (nelem // 32) * 18
    if gtype == GGML_TYPE_Q5_0:
        assert nelem % 32 == 0
        return (nelem // 32) * 22
    if gtype == GGML_TYPE_Q8_0:
        assert nelem % 32 == 0
        return (nelem // 32) * 34
    raise ValueError(f"Unknown gtype {gtype}")


def elem_bytes(st_dtype: str) -> int:
    if st_dtype in ("BF16", "F16"):
        return 2
    if st_dtype == "F32":
        return 4
    raise ValueError(f"Unsupported dtype {st_dtype}")


def stream_quantize_tensor(out_f, mm: mmap.mmap, data_offset: int, meta: dict, gtype: int) -> int:
    s0, s1 = meta["data_offsets"]
    shape = tuple(meta["shape"])
    st_dtype = meta["dtype"]
    eb = elem_bytes(st_dtype)

    if len(shape) == 2 and shape[0] * shape[1] > 16_000_000:
        rows, cols = shape
        chunk_rows = max(1, min(rows, 4096))
        written = 0
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            b0 = s0 + r0 * cols * eb
            b1 = s0 + r1 * cols * eb
            arr = load_slice_f32(mm, data_offset, st_dtype, b0, b1, (r1 - r0, cols))
            if gtype == GGML_TYPE_F32:
                raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            elif gtype == GGML_TYPE_F16:
                raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
            elif gtype == GGML_TYPE_Q8_0:
                raw = quantize_q8_0(arr)
            elif gtype == GGML_TYPE_Q5_0:
                raw = quantize_q5_0(arr)
            elif gtype == GGML_TYPE_Q4_0:
                raw = quantize_q4_0(arr)
            else:
                raise ValueError(gtype)
            out_f.write(raw)
            written += len(raw)
        return written

    arr = load_slice_f32(mm, data_offset, st_dtype, s0, s1, shape)
    if gtype == GGML_TYPE_F32:
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    elif gtype == GGML_TYPE_F16:
        raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
    elif gtype == GGML_TYPE_Q8_0:
        raw = quantize_q8_0(arr)
    elif gtype == GGML_TYPE_Q5_0:
        raw = quantize_q5_0(arr)
    elif gtype == GGML_TYPE_Q4_0:
        raw = quantize_q4_0(arr)
    else:
        raise ValueError(gtype)
    out_f.write(raw)
    return len(raw)


def load_tokenizer_data(model_dir: pathlib.Path, vocab_size: int) -> tuple[str, list[str], list[str]]:
    tj = model_dir / "tokenizer.json"
    toks = [""] * vocab_size
    merges: list[str] = []
    tok_model = "bpe"
    if not tj.exists():
        return tok_model, toks, merges
    data = json.loads(tj.read_text(encoding="utf-8"))
    model = data.get("model", {})
    mtype = str(model.get("type", "BPE")).lower()
    tok_model = "spm" if "unigram" in mtype else "bpe"
    vocab = model.get("vocab", {})
    if isinstance(vocab, dict):
        for piece, idx in vocab.items():
            if 0 <= idx < vocab_size:
                toks[idx] = piece
    elif isinstance(vocab, list):
        for idx, item in enumerate(vocab):
            if idx < vocab_size:
                toks[idx] = item[0] if isinstance(item, list) else str(item)
    for added in data.get("added_tokens", []):
        idx = added.get("id", -1)
        if 0 <= idx < vocab_size:
            toks[idx] = added.get("content", "")
    raw_merges = model.get("merges", [])
    for m in raw_merges:
        if isinstance(m, list) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")
        elif isinstance(m, str):
            merges.append(m)
    return tok_model, toks, merges


def download_hf_files(repo_id: str, dst_dir: pathlib.Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        tok_path = pathlib.Path.home() / ".cache/huggingface/token"
        if tok_path.exists():
            hf_token = tok_path.read_text().strip()
    for fname in files:
        out = dst_dir / fname
        if out.exists() and out.stat().st_size > 0:
            print(f"[dl] cached {fname} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
            continue
        part = dst_dir / (fname + ".part")
        url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
        cmd = [
            "curl", "-fL", "--http1.1", "-C", "-",
            "--connect-timeout", "20", "--speed-limit", "10240", "--speed-time", "30",
            "-o", str(part), url,
        ]
        if hf_token:
            cmd.insert(1, "-H")
            cmd.insert(2, f"Authorization: Bearer {hf_token}")
        print(f"[dl] fetching {repo_id}/{fname} (true-resume loop) ...", flush=True)
        t0 = time.time()
        for attempt in range(1, 201):
            cur_mb = part.stat().st_size / 1e6 if part.exists() else 0.0
            print(f"[dl] attempt {attempt} from {cur_mb:.1f} MB", flush=True)
            res = subprocess.run(cmd)
            if res.returncode == 0:
                break
            time.sleep(3)
        else:
            raise RuntimeError(f"Failed to download {fname} after 200 attempts")
        os.replace(part, out)
        print(f"[dl] done {fname} ({out.stat().st_size / 1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)


def export_gemma4(model_dir: pathlib.Path, out_path: pathlib.Path, quant: str, include_audio: bool, include_vision: bool, name: str) -> None:
    t0 = time.time()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config") or (cfg.get("encoder_config") or {}).get("text_config") or (cfg.get("backbone_config") or {}).get("text_config") or cfg

    st_path = model_dir / "model.safetensors"
    with open(st_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack("<Q", mm[:8])[0]
        data_offset = 8 + hdr_len
        st_hdr = json.loads(mm[8:data_offset].decode("utf-8"))
        st_hdr.pop("__metadata__", None)

        # Filter tensors according to --no-audio / --no-vision
        selected: list[tuple[str, dict, int]] = []
        for k in sorted(st_hdr.keys()):
            if not include_audio and (k.startswith("model.audio_tower.") or k.startswith("model.embed_audio.")):
                continue
            if not include_vision and (k.startswith("model.vision_tower.") or k.startswith("model.embed_vision.")):
                continue
            meta = st_hdr[k]
            gtype = choose_ggml_type(k, meta["shape"], quant)
            selected.append((k, meta, gtype))

        vocab_size = int(tc["vocab_size"])
        tok_model, toks, merges = load_tokenizer_data(model_dir, vocab_size)

        layer_types_str = tc.get("layer_types", [])
        layer_types_u32 = [1 if lt == "full_attention" else 0 for lt in layer_types_str]
        rope_p = tc.get("rope_parameters", {})
        rope_sliding = float(rope_p.get("sliding_attention", {}).get("rope_theta", 10000.0))
        rope_full = float(rope_p.get("full_attention", {}).get("rope_theta", 1000000.0))
        partial_rotary_full = float(rope_p.get("full_attention", {}).get("partial_rotary_factor", 0.25))

        kv_buf = bytearray()
        kv_count = 0

        def add_u32(k: str, v: int) -> None:
            nonlocal kv_count
            write_kv_u32(kv_buf, k, v)
            kv_count += 1

        def add_f32(k: str, v: float) -> None:
            nonlocal kv_count
            write_kv_f32(kv_buf, k, v)
            kv_count += 1

        def add_str(k: str, v: str) -> None:
            nonlocal kv_count
            write_kv_str(kv_buf, k, v)
            kv_count += 1

        def add_u32_arr(k: str, v: list[int]) -> None:
            nonlocal kv_count
            write_kv_u32_array(kv_buf, k, v)
            kv_count += 1

        def add_str_arr(k: str, v: list[str]) -> None:
            nonlocal kv_count
            write_kv_str_array(kv_buf, k, v)
            kv_count += 1

        add_str("general.architecture", "gemma4")
        add_str("general.name", name)
        add_str("gemma4.quant_scheme", quant)
        add_u32("gemma4.has_audio", 1 if include_audio else 0)
        add_u32("gemma4.has_vision", 1 if include_vision else 0)

        add_u32("gemma4.embedding_length", int(tc["hidden_size"]))
        add_u32("gemma4.block_count", int(tc["num_hidden_layers"]))
        add_u32("gemma4.attention.head_count", int(tc["num_attention_heads"]))
        add_u32("gemma4.attention.head_count_kv", int(tc["num_key_value_heads"]))
        add_u32("gemma4.attention.key_length", int(tc["head_dim"]))
        add_u32("gemma4.attention.key_length_global", int(tc.get("global_head_dim", tc["head_dim"])))
        add_u32("gemma4.feed_forward_length", int(tc["intermediate_size"]))
        add_u32("gemma4.use_double_wide_mlp", 1 if tc.get("use_double_wide_mlp", False) else 0)
        add_u32("gemma4.num_kv_shared_layers", int(tc.get("num_kv_shared_layers", 0)))
        add_u32("gemma4.embedding_length_per_layer_input", int(tc.get("hidden_size_per_layer_input", 0)))
        add_u32("gemma4.vocab_size", vocab_size)
        add_u32("gemma4.vocab_size_per_layer_input", int(tc.get("vocab_size_per_layer_input", vocab_size)))
        add_u32("gemma4.attention.sliding_window", int(tc.get("sliding_window", 512)))
        add_u32("gemma4.context_length", int(tc.get("max_position_embeddings", 131072)))
        add_f32("gemma4.attention.layer_norm_rms_epsilon", float(tc.get("rms_norm_eps") or 1e-6))
        add_f32("gemma4.final_logit_softcapping", float(tc.get("final_logit_softcapping") or 0.0))
        add_f32("gemma4.rope.freq_base_sliding", rope_sliding)
        add_f32("gemma4.rope.freq_base_full", rope_full)
        add_f32("gemma4.rope.partial_rotary_factor_full", partial_rotary_full)
        add_u32_arr("gemma4.layer_types", layer_types_u32)

        eos_raw = tc.get("eos_token_id", 1)
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
        add_u32("tokenizer.ggml.bos_token_id", int(tc.get("bos_token_id", 2)))
        add_u32("tokenizer.ggml.eos_token_id", eos_id)
        add_u32("tokenizer.ggml.padding_token_id", int(tc.get("pad_token_id", 0)))
        for tk in ("boi_token_id", "eoi_token_id", "image_token_id", "boa_token_id", "eoa_token_id", "audio_token_id", "video_token_id"):
            if tk in cfg and cfg[tk] is not None:
                add_u32(f"gemma4.{tk}", int(cfg[tk]))

        if include_audio and "audio_config" in cfg:
            add_str("gemma4.audio_config_json", json.dumps(cfg["audio_config"], separators=(",", ":")))
        if include_vision and "vision_config" in cfg:
            add_str("gemma4.vision_config_json", json.dumps(cfg["vision_config"], separators=(",", ":")))

        add_str("tokenizer.ggml.model", tok_model)
        add_str_arr("tokenizer.ggml.tokens", toks)
        if merges:
            add_str_arr("tokenizer.ggml.merges", merges)

        # Build tensor info table
        tinfo_buf = bytearray()
        cur_off = 0
        for k, meta, gtype in selected:
            shape = meta["shape"]
            dims = list(reversed(shape))  # GGUF stores innermost dim first
            write_string(tinfo_buf, k)
            tinfo_buf.extend(struct.pack("<I", len(dims)))
            for d in dims:
                tinfo_buf.extend(struct.pack("<Q", int(d)))
            tinfo_buf.extend(struct.pack("<IQ", gtype, cur_off))
            nb = tensor_nbytes(shape, gtype)
            cur_off += (nb + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(".gguf.tmp")
        with open(tmp_out, "wb") as out_f:
            out_f.write(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(selected), kv_count))
            out_f.write(kv_buf)
            out_f.write(tinfo_buf)
            pos = out_f.tell()
            pad = (GGUF_ALIGN - (pos % GGUF_ALIGN)) % GGUF_ALIGN
            if pad:
                out_f.write(b"\x00" * pad)

            total_bytes = 0
            for idx, (k, meta, gtype) in enumerate(selected):
                nb = stream_quantize_tensor(out_f, mm, data_offset, meta, gtype)
                total_bytes += nb
                pad = (GGUF_ALIGN - (nb % GGUF_ALIGN)) % GGUF_ALIGN
                if pad:
                    out_f.write(b"\x00" * pad)
                if (idx + 1) % 250 == 0 or idx + 1 == len(selected):
                    print(f"[export] {idx+1}/{len(selected)} tensors ({total_bytes/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)

        mm.close()
        os.replace(tmp_out, out_path)
        print(f"[export] DONE -> {out_path} ({out_path.stat().st_size / 1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Google Gemma 4 E2B/E4B safetensors -> GGUF v3 for z-infer")
    ap.add_argument("--model-dir", type=pathlib.Path, help="Local HF model directory")
    ap.add_argument("--hf-repo", type=str, help="HuggingFace repo ID (e.g. google/gemma-4-E2B-it)")
    ap.add_argument("--download-clean", action="store_true", help="Download into $TMPDIR, convert, then delete raw safetensors")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output GGUF file path")
    ap.add_argument("--name", type=str, default="", help="Model display name in GGUF metadata")
    ap.add_argument("--quant", choices=["q5_mix", "q5_0", "q4_0", "q8_0", "f16"], default="q5_mix")
    ap.add_argument("--text-only", action="store_true", help="Exclude both audio and vision towers")
    ap.add_argument("--no-audio", action="store_true", help="Exclude audio tower")
    ap.add_argument("--no-vision", action="store_true", help="Exclude vision tower")
    args = ap.parse_args()

    include_audio = not (args.text_only or args.no_audio)
    include_vision = not (args.text_only or args.no_vision)

    tmp_dir: pathlib.Path | None = None
    try:
        if args.hf_repo:
            base_tmp = pathlib.Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "z_infer_target" / "gemma4_dl"
            tmp_dir = base_tmp / args.hf_repo.replace("/", "_")
            download_hf_files(args.hf_repo, tmp_dir)
            model_dir = tmp_dir
            model_name = args.name or args.hf_repo.split("/")[-1]
        elif args.model_dir:
            model_dir = args.model_dir
            model_name = args.name or model_dir.name
        else:
            ap.error("Specify either --model-dir or --hf-repo")

        export_gemma4(model_dir, args.out, args.quant, include_audio, include_vision, model_name)
        if args.download_clean and tmp_dir and tmp_dir.exists():
            print(f"[clean] removing {tmp_dir}", flush=True)
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        if tmp_dir and tmp_dir.exists():
            print(f"[keep] preserving partial download in {tmp_dir} for resume", flush=True)
        raise


if __name__ == "__main__":
    main()
