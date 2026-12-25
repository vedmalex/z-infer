#!/usr/bin/env python3
"""Export OpenVoice v2 ToneColorConverter checkpoint.pth -> pre-folded safetensors
and optionally dump layer-by-layer parity reference tensors (.npy) for z-infer."""

import argparse
import os
import sys
import types
import numpy as np
import torch
from safetensors.torch import save_file


def fold_weight_norm(sd: dict) -> dict:
    """Fold every (prefix.weight_g, prefix.weight_v) pair into prefix.weight."""
    out = {}
    g_keys = {k[:-9] for k in sd.keys() if k.endswith(".weight_g")}
    for k, v in sd.items():
        if k.endswith(".weight_g") or k.endswith(".weight_v"):
            continue
        out[k] = v.detach().cpu().contiguous().float()
    for prefix in sorted(g_keys):
        g = sd[prefix + ".weight_g"].detach().cpu().float()
        v = sd[prefix + ".weight_v"].detach().cpu().float()
        # PyTorch weight_norm defaults to dim=0: norm over all dims except 0
        dims = tuple(range(1, v.ndim))
        norm = torch.linalg.vector_norm(v, dim=dims, keepdim=True).clamp_min(1e-12)
        w = g * (v / norm)
        out[prefix + ".weight"] = w.contiguous().float()
    return out


def dump_parity_refs(openvoice_repo: str, ckpt_dir: str, ref_wav: str, src_wav: str, out_dir: str):
    sys.path.insert(0, openvoice_repo)
    for m in ["openvoice.text", "openvoice.text.symbols", "wavmark"]:
        mod = types.ModuleType(m)
        mod.text_to_sequence = None
        mod.symbols = []
        mod.load_model = lambda: types.SimpleNamespace(to=lambda d: None)
        sys.modules[m] = mod

    import librosa
    from openvoice.api import ToneColorConverter
    from openvoice.mel_processing import spectrogram_torch

    os.makedirs(out_dir, exist_ok=True)
    conv = ToneColorConverter(os.path.join(ckpt_dir, "config.json"), device="cpu")
    conv.load_ckpt(os.path.join(ckpt_dir, "checkpoint.pth"))
    model = conv.model
    hps = conv.hps

    # Take first 1.5s of src and ref at 22050 Hz for fast deterministic parity test
    sr = hps.data.sampling_rate
    y_ref, _ = librosa.load(ref_wav, sr=sr, duration=1.5)
    y_src, _ = librosa.load(src_wav, sr=sr, duration=1.5)
    np.save(os.path.join(out_dir, "y_ref.npy"), y_ref.astype(np.float32))
    np.save(os.path.join(out_dir, "y_src.npy"), y_src.astype(np.float32))

    with torch.no_grad():
        t_ref = torch.FloatTensor(y_ref).unsqueeze(0)
        spec_ref = spectrogram_torch(t_ref, hps.data.filter_length, sr, hps.data.hop_length, hps.data.win_length, center=False)
        tgt_se = model.ref_enc(spec_ref.transpose(1, 2)).unsqueeze(-1)

        t_src = torch.FloatTensor(y_src).unsqueeze(0)
        spec_src = spectrogram_torch(t_src, hps.data.filter_length, sr, hps.data.hop_length, hps.data.win_length, center=False)
        src_se = model.ref_enc(spec_src.transpose(1, 2)).unsqueeze(-1)

        spec_len = torch.LongTensor([spec_src.size(-1)])
        o_hat, y_mask, (z, z_p, z_hat) = model.voice_conversion(
            spec_src, spec_len, sid_src=src_se, sid_tgt=tgt_se, tau=0.0
        )

    np.save(os.path.join(out_dir, "spec_ref.npy"), spec_ref.squeeze(0).numpy().astype(np.float32))
    np.save(os.path.join(out_dir, "spec_src.npy"), spec_src.squeeze(0).numpy().astype(np.float32))
    np.save(os.path.join(out_dir, "tgt_se.npy"), tgt_se.squeeze().numpy().astype(np.float32))
    np.save(os.path.join(out_dir, "src_se.npy"), src_se.squeeze().numpy().astype(np.float32))
    np.save(os.path.join(out_dir, "z.npy"), z.squeeze(0).numpy().astype(np.float32))
    np.save(os.path.join(out_dir, "z_p.npy"), z_p.squeeze(0).numpy().astype(np.float32))
    np.save(os.path.join(out_dir, "z_hat.npy"), z_hat.squeeze(0).numpy().astype(np.float32))
    np.save(os.path.join(out_dir, "o_hat.npy"), o_hat.squeeze().numpy().astype(np.float32))
    print(f"[parity] dumped refs to {out_dir} | spec={tuple(spec_src.shape)} z={tuple(z.shape)} o_hat={tuple(o_hat.shape)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to OpenVoice v2 converter/checkpoint.pth")
    ap.add_argument("--out", required=True, help="Output .safetensors path")
    ap.add_argument("--parity-dir", default=None)
    ap.add_argument("--openvoice-repo", default=None)
    ap.add_argument("--ref-wav", default=None)
    ap.add_argument("--src-wav", default=None)
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model_sd = sd.get("model", sd)
    folded = fold_weight_norm(model_sd)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(folded, args.out)
    mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[export] {len(model_sd)} raw -> {len(folded)} folded tensors saved to {args.out} ({mb:.1f} MB)")

    if args.parity_dir:
        dump_parity_refs(args.openvoice_repo, os.path.dirname(args.ckpt), args.ref_wav, args.src_wav, args.parity_dir)


if __name__ == "__main__":
    main()
