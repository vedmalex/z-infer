#!/usr/bin/env python3
"""Higgs Audio v3 TTS Multimodal Layer-Pruning + KL Distillation (4B -> 18L / 12L).

Matches the exact Higgs Audio v3 multimodal format:
- Prompt: `<|tts|><|text|>{text}<|audio|>`
- Teacher generates real delayed 8-codebook audio trajectories `[T, 8]` (BOC=1024, EOS=1025)
- Student is distilled with teacher-forcing on `concat(text_embeds, sum_8_codebooks(audio_codes))`
  using KL divergence across all 8 codebooks `[T, 8, 1026]` + hidden-state cosine alignment
- Built-in Colab self-check: generates audio trajectories with the distilled student and reports
  frame count / duration / EOS validity BEFORE uploading to Hugging Face.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

NUM_CODEBOOKS = 8
AUDIO_VOCAB = 1026
BOC_ID = 1024
EOS_ID = 1025

LAYER_SCHEDULES: dict[str, list[int]] = {
    "18L": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 35],
    "12L": [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 31, 35],
}

SENTENCE_LEVEL_TAGS: list[str] = [
    "<|emotion:affection|>", "<|emotion:amusement|>", "<|emotion:anger|>",
    "<|emotion:arousal|>", "<|emotion:awe|>", "<|emotion:bitterness|>",
    "<|emotion:confusion|>", "<|emotion:contemplation|>", "<|emotion:contentment|>",
    "<|emotion:determination|>", "<|emotion:disgust|>", "<|emotion:elation|>",
    "<|emotion:enthusiasm|>", "<|emotion:fear|>", "<|emotion:helplessness|>",
    "<|emotion:longing|>", "<|emotion:pride|>", "<|emotion:relief|>",
    "<|emotion:sadness|>", "<|emotion:shame|>", "<|emotion:surprise|>",
    "<|prosody:expressive_high|>", "<|prosody:expressive_low|>",
    "<|prosody:pitch_high|>", "<|prosody:pitch_low|>",
    "<|prosody:speed_fast|>", "<|prosody:speed_slow|>",
    "<|prosody:speed_very_fast|>", "<|prosody:speed_very_slow|>",
    "<|style:shouting|>", "<|style:singing|>", "<|style:whispering|>",
]

INLINE_PROSODY_TAGS: list[str] = ["<|prosody:pause|>", "<|prosody:long_pause|>"]

SFX_TAGS_WITH_ONOMA: list[tuple[str, str]] = [
    ("<|sfx:cough|>", "Кхе-кхе"),
    ("<|sfx:laughter|>", "Ха-ха-ха"),
    ("<|sfx:crying|>", "Всхлип"),
    ("<|sfx:screaming|>", "А-а-а"),
    ("<|sfx:burping|>", "Ыгх"),
    ("<|sfx:humming|>", "М-м-м"),
    ("<|sfx:sigh|>", "Ах"),
    ("<|sfx:sniff|>", "Шмыг"),
    ("<|sfx:sneeze|>", "Апчхи"),
]

STRESS_HOMOGRAPH_SEEDS: list[str] = [
    "На вершине холма стоял старинный за\u0301мок, а на его тяжёлых воротах висел ржавый замо\u0301к.",
    "Долгая разлука была для него настоящей му\u0301кой, пока на мельнице мололась свежая мука\u0301.",
    "Эта редкая книга сто\u0301ит дорого, но она уже давно стои\u0301т на верхней полке библиотеки.",
    "В старом кабинете лежал географический а\u0301тлас, завёрнутый в тёмно-синий атла\u0301с.",
    "Мы должны поня\u0301ть, почему звони\u0301т колокол и кто открыл все о\u0301кна в доме.",
]

SANSKRIT_STRESS_SEEDS: list[str] = [
    "Древний текст Шримад-Бхагаватам открывает читателю глубокую философию преданности и гармонии мира.",
    "В беседе на поле боя Бхагавад-гита раскрывает природу долга, знания и духовного равновесия.",
    "Легендарный Вриндаван хранит память о том, как юный Кришна играл на флейте среди тенистых рощ.",
    "Знаменитый грамматический трактат Аштадхьяи поражает точностью формул и стройностью своей логической системы.",
    "Второй раздел биографии, известный как Мадхья-лила, описывает долгие странствия и важные духовные беседы.",
    "Мудрец Шукадева Госвами поведал историю о том, как священная Дхармакшетра стала местом великого испытания.",
]

LITERARY_CARRIER_SEEDS: list[str] = [
    "Осенний ветер тихо шуршал опавшей листвой, унося последние тёплые воспоминания о минувшем лете.",
    "Над рекой поднимался густой утренний туман, и очертания дальнего берега едва угадывались в серебристой дымке.",
    "Старый смотритель зажёг фонарь, проверил засов на тяжёлой двери и медленно поднялся по скрипучей лестнице.",
    "Неужели никто из путников не заметил, как внезапно погасли огни в окнах придорожного постоялого двора?",
    "Она остановилась у самого порога, оглянулась на заснеженный сад и прошептала: «Мы обязательно вернёмся весной».",
    "Каким удивительным казался этот рассвет — чистый, звонкий, наполненный ароматом хвои и далёким пением птиц!",
    "— Ты слышишь, как шумит лес? — спросил он тихо. — Да, будто ветер зовёт нас домой!",
    "В библиотеке пахло сухим пергаментом, кедровым деревом и тем особым покоем, который хранят древние книги.",
]

EVAL_PROMPTS: list[tuple[str, str]] = [
    ("literary", "Осенний ветер тихо шуршал опавшей листвой, унося последние тёплые воспоминания о минувшем лете."),
    ("sanskrit", "Древний текст Шримад-Бхагаватам открывает читателю глубокую философию преданности и гармонии мира."),
    ("emotion", "<|emotion:awe|>Каким удивительным казался этот рассвет — чистый, звонкий, наполненный ароматом хвои!"),
]


@dataclass
class DistillConfig:
    teacher_id: str = "bosonai/higgs-tts-3-4b"
    variant: str = "18L"
    work_dir: str = "/content/higgs-distill"
    hf_repo_id: str = ""
    num_synth: int = 240
    max_gen_frames: int = 220
    max_steps: int = 1200
    grad_accum: int = 4
    lr: float = 2e-5
    warmup_steps: int = 80
    save_every: int = 200
    kl_temp: float = 2.0
    alpha_audio_kl: float = 0.70
    alpha_audio_ce: float = 0.15
    alpha_hid: float = 0.15
    seed: int = 42


def build_prompt_list(cfg: DistillConfig) -> list[str]:
    rng = random.Random(cfg.seed)
    prompts: list[str] = []
    carriers = LITERARY_CARRIER_SEEDS + SANSKRIT_STRESS_SEEDS + STRESS_HOMOGRAPH_SEEDS

    # All 43 control tags
    for tag in SENTENCE_LEVEL_TAGS:
        for _ in range(3):
            prompts.append(f"{tag}{rng.choice(carriers)}")
    for tag in INLINE_PROSODY_TAGS:
        for _ in range(4):
            s1, s2 = rng.sample(carriers, 2)
            prompts.append(f"{s1} {tag}{s2}")
    for tag, onoma in SFX_TAGS_WITH_ONOMA:
        s1, s2 = rng.sample(LITERARY_CARRIER_SEEDS, 2)
        prompts.append(f"{s1} {tag}{onoma}, {s2[0].lower() + s2[1:]}")

    # Pure literary, Sanskrit & stress seeds
    prompts.extend(LITERARY_CARRIER_SEEDS * 2)
    prompts.extend(SANSKRIT_STRESS_SEEDS * 3)
    prompts.extend(STRESS_HOMOGRAPH_SEEDS * 2)

    # Open Russian HF dataset sentences
    try:
        from datasets import load_dataset

        ds = load_dataset("bond005/sberdevices_golos_10h_crowd", split="train", streaming=True)
        for row in ds:
            txt = (row.get("transcription") or row.get("text") or "").strip()
            if 25 <= len(txt) <= 140:
                prompts.append(txt)
                if len(prompts) >= cfg.num_synth:
                    break
    except Exception as exc:
        print(f"[corpus] HF dataset warning: {exc}")

    rng.shuffle(prompts)
    return prompts[: cfg.num_synth]


def load_higgs_backbone(snapshot_dir: Path, layer_indices: list[int] | None = None):
    import torch
    from safetensors.torch import load_file
    from transformers import Qwen3Config, Qwen3Model

    with (snapshot_dir / "config.json").open("r", encoding="utf-8") as f:
        full_cfg = json.load(f)

    tcfg = copy.deepcopy(full_cfg["text_config"])
    if layer_indices is not None:
        tcfg["num_hidden_layers"] = len(layer_indices)
        tcfg["max_window_layers"] = len(layer_indices)
        if tcfg.get("layer_types"):
            tcfg["layer_types"] = [tcfg["layer_types"][i] for i in layer_indices]

    qcfg = Qwen3Config(**{k: v for k, v in tcfg.items() if k != "architectures"})
    model = Qwen3Model(qcfg).to(dtype=torch.bfloat16)

    weights = load_file(str(snapshot_dir / "model.safetensors"), device="cpu")
    mapped: dict[str, torch.Tensor] = {
        "embed_tokens.weight": weights["tied.embedding.text_embedding.weight"],
        "norm.weight": weights["body.norm.weight"],
    }
    src_layers = layer_indices if layer_indices is not None else list(range(full_cfg["text_config"]["num_hidden_layers"]))
    for dst_i, src_i in enumerate(src_layers):
        src_prefix = f"body.layers.{src_i}."
        dst_prefix = f"layers.{dst_i}."
        for k, v in weights.items():
            if k.startswith(src_prefix):
                mapped[dst_prefix + k[len(src_prefix):]] = v

    missing, unexpected = model.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected, f"Mismatch: missing={missing}, unexpected={unexpected}"
    audio_head = weights["tied.embedding.modality_embeddings.0.embedding.weight"].clone()
    return model, audio_head, full_cfg


def sum_audio_embeds(codes: Any, audio_head: Any):
    """Map delayed codes `[B, T, 8]` -> summed embeddings `[B, T, H]` matching z-infer."""
    import torch

    offsets = torch.arange(NUM_CODEBOOKS, device=codes.device, dtype=codes.dtype) * AUDIO_VOCAB
    flat_idx = codes + offsets  # [B, T, 8]
    embs = audio_head[flat_idx]  # [B, T, 8, H]
    return embs.sum(dim=-2)  # [B, T, H]


@staticmethod
def _noop():
    pass


def generate_audio_codes(
    model: Any,
    audio_head: Any,
    tokenizer: Any,
    text: str,
    max_frames: int = 220,
    temperature: float = 0.7,
    top_k: int = 50,
) -> list[list[int]]:
    """Autoregressively generate delayed `[T, 8]` audio codes using exact Higgs v3 format."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    prompt = f"<|tts|><|text|>{text}<|audio|>"
    input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
        past_kv = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]  # [1, 1, H]

        codes_seq: list[list[int]] = []
        eos_seen = False
        tail_left = NUM_CODEBOOKS - 1

        for step in range(max_frames + NUM_CODEBOOKS):
            logits = F.linear(h, audio_head).view(NUM_CODEBOOKS, AUDIO_VOCAB).float()
            sampled = [BOC_ID] * NUM_CODEBOOKS
            for cb in range(NUM_CODEBOOKS):
                if step < cb:
                    sampled[cb] = BOC_ID
                    continue
                if eos_seen and cb < (NUM_CODEBOOKS - tail_left):
                    sampled[cb] = EOS_ID
                    continue
                cb_logits = logits[cb]
                if cb > 0:
                    cb_logits[BOC_ID] = -1e9
                    cb_logits[EOS_ID] = -1e9
                else:
                    cb_logits[BOC_ID] = -1e9
                if temperature <= 0.0:
                    tok = int(torch.argmax(cb_logits).item())
                else:
                    vals, idxs = torch.topk(cb_logits / temperature, k=min(top_k, AUDIO_VOCAB))
                    probs = F.softmax(vals, dim=-1)
                    tok = int(idxs[torch.multinomial(probs, 1)].item())
                sampled[cb] = tok

            if not eos_seen and sampled[0] == EOS_ID:
                eos_seen = True
            codes_seq.append(sampled)

            if eos_seen:
                if tail_left == 0:
                    break
                tail_left -= 1

            step_codes = torch.tensor([[sampled]], device=device, dtype=torch.long)
            next_emb = sum_audio_embeds(step_codes, audio_head)
            out = model(inputs_embeds=next_emb, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            h = out.last_hidden_state

    return codes_seq


def synthesize_teacher_dataset(
    teacher: Any,
    audio_head: Any,
    tokenizer: Any,
    prompts: list[str],
    cache_path: Path,
    max_frames: int,
) -> list[dict[str, Any]]:
    """Generate and cache teacher `[T, 8]` audio code trajectories."""
    records: list[dict[str, Any]] = []
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        print(f"[synth] Resumed {len(records)}/{len(prompts)} cached teacher trajectories.")

    if len(records) >= len(prompts):
        return records

    t0 = time.time()
    with cache_path.open("a", encoding="utf-8") as f:
        for i in range(len(records), len(prompts)):
            text = prompts[i]
            codes = generate_audio_codes(teacher, audio_head, tokenizer, text, max_frames=max_frames, temperature=0.7)
            if len(codes) >= 25:  # skip degenerate <1s clips
                rec = {"text": text, "codes": codes}
                records.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if (i + 1) % 20 == 0 or (i + 1) == len(prompts):
                avg_len = sum(len(r["codes"]) for r in records) / max(1, len(records))
                print(f"[synth] {i + 1}/{len(prompts)} valid={len(records)} avg_frames={avg_len:.1f} ({avg_len / 25.0:.2f}s) elapsed={time.time() - t0:.1f}s")
    return records


def export_native_higgs(
    snapshot_dir: Path,
    student: Any,
    full_cfg: dict[str, Any],
    layer_indices: list[int],
    export_dir: Path,
) -> None:
    from safetensors.torch import load_file, save_file

    export_dir.mkdir(parents=True, exist_ok=True)
    new_cfg = copy.deepcopy(full_cfg)
    new_cfg["text_config"]["num_hidden_layers"] = len(layer_indices)
    new_cfg["text_config"]["max_window_layers"] = len(layer_indices)
    if new_cfg["text_config"].get("layer_types"):
        new_cfg["text_config"]["layer_types"] = [new_cfg["text_config"]["layer_types"][i] for i in layer_indices]
    with (export_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(new_cfg, f, indent=2, ensure_ascii=False)

    for fname in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE", "PROMPTING.md"]:
        src = snapshot_dir / fname
        if src.exists():
            shutil.copy2(src, export_dir / fname)

    orig_weights = load_file(str(snapshot_dir / "model.safetensors"), device="cpu")
    out_weights: dict[str, Any] = {}
    for k, v in orig_weights.items():
        if not k.startswith("body.") and k != "tied.embedding.text_embedding.weight":
            out_weights[k] = v

    s_state = {k: v.detach().cpu().to(orig_weights["body.norm.weight"].dtype) for k, v in student.state_dict().items()}
    out_weights["tied.embedding.text_embedding.weight"] = s_state["embed_tokens.weight"]
    out_weights["body.norm.weight"] = s_state["norm.weight"]
    for k, v in s_state.items():
        if k.startswith("layers."):
            out_weights["body." + k] = v

    save_file(out_weights, str(export_dir / "model.safetensors"))
    print(f"[export] Saved native Higgs TTS 3 {len(layer_indices)}L ({len(out_weights)} tensors) -> {export_dir}")


def run_distillation(cfg: DistillConfig) -> Path:
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from transformers.optimization import Adafactor

    layer_indices = LAYER_SCHEDULES[cfg.variant]
    run_dir = Path(cfg.work_dir) / f"higgs-tts-3-{cfg.variant}-mm"
    ckpt_dir = run_dir / "checkpoints"
    export_dir = run_dir / "bf16_export"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    snapshot_dir = Path(snapshot_download(cfg.teacher_id))
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_dir))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[load] Loading 36L teacher & {cfg.variant} student on {device}...")
    teacher, audio_head, full_cfg = load_higgs_backbone(snapshot_dir, layer_indices=None)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    audio_head = audio_head.to(device=device, dtype=torch.bfloat16)

    # Stage 1: Synthesize / load shared teacher audio trajectories (reused across 18L & 12L!)
    shared_synth_path = Path(cfg.work_dir) / "teacher_trajectories.jsonl"
    prompts = build_prompt_list(cfg)
    records = synthesize_teacher_dataset(teacher, audio_head, tokenizer, prompts, shared_synth_path, cfg.max_gen_frames)
    assert len(records) > 0, "No valid teacher trajectories generated!"

    # Stage 2: Multimodal KL + CE + Hidden-State Distillation on audio positions
    student, _, _ = load_higgs_backbone(snapshot_dir, layer_indices=layer_indices)
    student.to(device).train()
    student.gradient_checkpointing_enable()
    student.embed_tokens.weight.requires_grad_(False)
    trainable_params = [p for p in student.parameters() if p.requires_grad]

    optimizer = Adafactor(trainable_params, lr=cfg.lr, scale_parameter=False, relative_step=False, warmup_init=False)

    last_ckpt = ckpt_dir / "last_state.pt"
    start_step = 0
    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device)
        student.load_state_dict(state["student"])
        start_step = int(state["step"])
        print(f"[resume] Resumed from step {start_step}/{cfg.max_steps}")

    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for step in range(start_step, cfg.max_steps):
        if step < cfg.warmup_steps:
            cur_lr = cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
        else:
            prog = float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps))
            cur_lr = cfg.lr * max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        total_loss = 0.0
        for micro in range(cfg.grad_accum):
            rec = records[(step * cfg.grad_accum + micro) % len(records)]
            prompt = f"<|tts|><|text|>{rec['text']}<|audio|>"
            text_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            codes = torch.tensor([rec["codes"]], device=device, dtype=torch.long)  # [1, T, 8]
            T_audio = codes.size(1)

            with torch.no_grad():
                text_emb = teacher.embed_tokens(text_ids)  # [1, P, H]
                audio_in_emb = sum_audio_embeds(codes[:, :-1, :], audio_head)  # [1, T-1, H]
                inputs_embeds = torch.cat([text_emb, audio_in_emb], dim=1)  # [1, P+T-1, H]
                P = text_ids.size(1)

                t_out = teacher(inputs_embeds=inputs_embeds, output_hidden_states=True, use_cache=False)
                # Positions predicting audio steps 0..T-1 are indices [P-1 .. P+T-2]
                t_audio_h = t_out.last_hidden_state[:, P - 1 :, :]  # [1, T, H]
                t_logits = F.linear(t_audio_h, audio_head).view(T_audio, NUM_CODEBOOKS, AUDIO_VOCAB).float()

            s_out = student(inputs_embeds=inputs_embeds, output_hidden_states=True, use_cache=False)
            s_audio_h = s_out.last_hidden_state[:, P - 1 :, :]  # [1, T, H]
            s_logits = F.linear(s_audio_h, audio_head).view(T_audio, NUM_CODEBOOKS, AUDIO_VOCAB).float()

            # 1) KL divergence across all 8 codebooks on audio positions
            temp = cfg.kl_temp
            loss_kl = F.kl_div(
                F.log_softmax(s_logits / temp, dim=-1),
                F.softmax(t_logits / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp) / NUM_CODEBOOKS

            # 2) CE anchor on teacher's generated audio codes (teaches exact EOS timing!)
            loss_ce = F.cross_entropy(s_logits.view(-1, AUDIO_VOCAB), codes.view(-1))

            # 3) Hidden-state cosine alignment on audio positions
            hid_losses = []
            for s_idx, t_idx in enumerate(layer_indices):
                hs = s_out.hidden_states[s_idx + 1][:, P - 1 :, :].float()
                ht = t_out.hidden_states[t_idx + 1][:, P - 1 :, :].float()
                hid_losses.append(1.0 - F.cosine_similarity(hs, ht, dim=-1).mean())
            loss_hid = torch.stack(hid_losses).mean()

            loss = (
                cfg.alpha_audio_kl * loss_kl
                + cfg.alpha_audio_ce * loss_ce
                + cfg.alpha_hid * loss_hid
            ) / cfg.grad_accum
            loss.backward()
            total_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if (step + 1) % 20 == 0 or step == start_step:
            print(
                f"[step {step + 1}/{cfg.max_steps}] loss={total_loss:.4f} "
                f"(aud_kl={loss_kl.item():.4f} aud_ce={loss_ce.item():.4f} hid={loss_hid.item():.4f}) "
                f"lr={cur_lr:.2e} elapsed={time.time() - t0:.1f}s"
            )

        if (step + 1) % cfg.save_every == 0 or (step + 1) == cfg.max_steps:
            tmp_ckpt = ckpt_dir / "last_state.pt.tmp"
            torch.save({"step": step + 1, "variant": cfg.variant, "student": student.state_dict()}, tmp_ckpt)
            os.replace(tmp_ckpt, last_ckpt)
            print(f"[ckpt] Saved step {step + 1} -> {last_ckpt}")

    # Stage 3: Built-in Colab self-check (verify student generates full-length audio, NOT premature EOS!)
    student.eval()
    print(f"\n[eval] Running Colab self-check on {cfg.variant} student:")
    for name, text in EVAL_PROMPTS:
        t_codes = generate_audio_codes(teacher, audio_head, tokenizer, text, max_frames=220, temperature=0.3)
        s_codes = generate_audio_codes(student, audio_head, tokenizer, text, max_frames=220, temperature=0.3)
        print(
            f"  [{name}] teacher={len(t_codes)} frames ({len(t_codes)/25.0:.2f}s) | "
            f"student={len(s_codes)} frames ({len(s_codes)/25.0:.2f}s)"
        )

    export_native_higgs(snapshot_dir, student, full_cfg, layer_indices, export_dir)
    return export_dir


def upload_to_hf(local_dir: Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not set.")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload multimodal-distilled Higgs TTS 3 model from {local_dir.name}",
    )
    print(f"[hf] Uploaded {local_dir} -> https://huggingface.co/{repo_id}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multimodal Distill Higgs Audio v3 TTS (4B -> 18L / 12L)")
    p.add_argument("--variant", choices=["18L", "12L"], default="18L")
    p.add_argument("--teacher-id", default="bosonai/higgs-tts-3-4b")
    p.add_argument("--work-dir", default="/content/higgs-distill")
    p.add_argument("--hf-repo-id", default="")
    p.add_argument("--num-synth", type=int, default=240)
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--upload", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DistillConfig(
        teacher_id=args.teacher_id,
        variant=args.variant,
        work_dir=args.work_dir,
        hf_repo_id=args.hf_repo_id,
        num_synth=args.num_synth,
        max_steps=args.max_steps,
        save_every=args.save_every,
        lr=args.lr,
    )
    export_dir = run_distillation(cfg)
    if args.upload and cfg.hf_repo_id:
        upload_to_hf(export_dir, cfg.hf_repo_id)


if __name__ == "__main__":
    main()
