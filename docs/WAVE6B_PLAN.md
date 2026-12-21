# Wave 6b Plan — Higgs Audio v3 4B Pure-Zig Inference (`model.safetensors`)

**Status:** APPROVED (user confirmed: «да, давай, и там же в чатах можем взять текст для теста, там есть уже обработанные тексты в разметкой эмоций»)  
**Baseline HEAD:** `a6e81d1` (77/77 tests pass, 0 DST violations, `zig build release` / `ReleaseFast` exit 0)  
**Target Model:** `/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-8bit/` (`model.safetensors` 4.39 GiB, 1433 tensors, MLX affine 8-bit `group_size=64` + BF16/F32)

---

## 1. Architecture Contract (from `higgs_v3_architecture.md` & `config.json`)

1. **Tokenizer (`tokenizer.json`):** Qwen3 byte-level BPE (`vocab_size = 151936`) + `added_tokens` (`<|im_start|>`, `<|im_end|>`, `<|tts|>`, `<|emotion:*|>`, `<|prosody:*|>`, `<|style:*|>`, `<|sfx:*|>`).
2. **Stage 0 — Talker (`Qwen3-4B`):**
   - 36 layers, `hidden_size=2560`, `intermediate_size=9728` (SwiGLU), GQA `32/8`, `head_dim=128`, QK-RMSNorm (`q_norm`, `k_norm`), `rms_norm_eps=1e-6`, `rope_theta=1_000_000`.
   - Linear projections & `embed_tokens`: MLX affine 8-bit (`weight` packed `U32` 4×u8, `scales` BF16, `biases` BF16, `group_size=64`).
   - `multimodal_embedding.weight` `[8208, 2560]` (`8 × 1026`, `BOC=1024`, `EOC=1025`): MusicGen delay pattern `[0..7]`.
3. **Stage 1 — Code2Wav (`tied.embedding.modality_embeddings.0.model.*`):**
   - `HiggsAudioRVQ` (`quantizer.quantizers.0..7`: `codebook.embed` + `project_out`) → `fc2` → `acoustic_decoder` (`BosonDacDecoder`: `conv1` → 5× upsampling blocks `snake1 + conv_t1 + 3×ResUnit` → `snake1 + conv2 + tanh`).
   - Output: `24000 Hz` mono `f32`, `hop_length = 960` (`25 fps`). Strictly `f32` compute to prevent `fp16` `-32768` overflow.

---

## 2. Tracks & Exclusive File Locks

| Track | Exclusive File Lock(s) | Deliverable |
|---|---|---|
| **W6B-A** | `src/core/hf_tokenizer.zig` | Pure-Zig `tokenizer.json` (byte-level BPE + special tokens) with unit test on real `higgs-tts-3-4b-8bit/tokenizer.json` |
| **W6B-B** | `src/core/dac_decoder.zig` | Pure-Zig `HiggsAudioRVQ` + `BosonDacDecoder` (SIMD `f32` + `ThreadPool`) with synthetic & real-weights tests |
| **W6B-C** | `src/models/higgs_tts_v3.zig` | Pure-Zig Talker (`Qwen3-4B` MLX affine 8-bit + delay pattern + sampling) + Stage 1 Code2Wav integration |
| **Coord** | `src/root.zig`, `src/main.zig`, `DEVLOG.md`, `RISK_REGISTER.md` | CLI `z-infer tts --model <dir|safetensors>` dispatch, `tts_controls` WAV synthesis, quality gate + user ear-check (`R-012`) |

---

## 3. Acceptance Gates

1. `zig build test --summary all` — 0 fail (including real `tokenizer.json` and `dac_decoder` tests).
2. `zig build dst` — 0 violations.
3. `zig build release` & `zig build -Doptimize=ReleaseFast` — exit 0, 0 host-path leaks.
4. Real WAV synthesized from `tts_controls` text via `z-infer tts`, passes `analyzeAudioQuality(pcm, 0.35).isClean()`, and presented to user for ear-check (`R-012`).
