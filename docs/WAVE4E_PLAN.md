# Wave 4e Plan — Higgs Audio v3 STT + Qwen3-TTS + Higgs TTS 3 4B + CLI `z-infer tts`

```yaml
workflow_state:
  workflow: wave-coding
  wave: W4E
  phase: CLOSED
  plan_gate: APPROVED
  da_verify: CLOSED (72/72 pass, 0 leaks, R-012 logged)
  dev_model: vedmalex/gemini-4-neon
```

## 1. Цель и треки (Exclusive File Locks)

| Трек | Файл | Архитектура |
|---|---|---|
| **W4E-A** | `src/models/higgs_stt.zig` | **Higgs Audio v3 STT** (`general.architecture == "higgs_stt"`): Whisper-style 128-mel Audio Encoder (`conv1`/`conv2` + bidirectional Transformer + `audio_proj`) + `causal_lm.CausalLm` (Llama/Qwen3 GQA, SwiGLU, NEOX RoPE, bounded KV-Cache) + audio-token injection + BPE detokenizer. |
| **W4E-B** | `src/models/qwen3_tts.zig` | **Qwen3-TTS-12Hz (`0.6B` / `1.7B`)** (`general.architecture == "qwen3_tts"`): `causal_lm.CausalLm` Talker (text tokens → multi-codebook 12 Hz audio tokens) + lightweight 12 Hz Neural Audio Codec Decoder (codebook lookup + residual Conv1d + upsampling transposed Conv1d → 24 kHz PCM `[]f32`). |
| **W4E-C** | `src/models/higgs_tts.zig` | **Higgs TTS 3 4B** (`general.architecture == "higgs_tts"`): `causal_lm.CausalLm` (Llama-3 / Boson backbone, GQA, SwiGLU, RoPE) + Dual-FFN / multi-codebook RVQ audio head (`n_codebooks` delay-pattern generation) + RVQ Audio Codec Decoder → 24 kHz PCM `[]f32`. |
| **Coord** | `src/core/audio.zig`, `src/root.zig`, `src/main.zig` | `audio.writeWavFile` (16-bit PCM WAV writer), `refAllDecls`, `"higgs_stt"` в `z-infer stt`, новая команда `z-infer tts --model <gguf> --text <text> --out <wav> [--threads <n>]` (автодетект `"qwen3_tts"` / `"higgs_tts"`). |

## 2. Критерии приёмки
1. `zig build test --summary all` — 0 fail (synthetic tiny GGUF end-to-end тесты для всех 3 моделей + `writeWavFile` round-trip тест + 0 утечек под `std.testing.allocator`).
2. `zig build dst` — 0 violations (`DST: N/A` — детерминированный инференс).
3. `zig build release` и `zig build -Doptimize=ReleaseFast` — exit 0.
4. **0 C/C++, 0 Python, 0 inline `asm`** в `src/`.
