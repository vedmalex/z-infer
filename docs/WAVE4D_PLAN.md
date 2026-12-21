# Wave 4d Plan — End-of-Turn (`Smart Turn v3.2`, `SAVA`) & LangID (`VoxLingua107 ECAPA-TDNN`)

```yaml
workflow_state:
  workflow: wave-coding
  wave: W4D
  phase: CLOSED
  plan_gate: APPROVED
  da_verify: CLOSED (66/66 pass, 0 leaks, R-011 logged)
  dev_model: vedmalex/gemini-4-neon
```

## 1. Цель и треки (Exclusive File Locks)

| Трек | Файл | Архитектура (из `transcribe.cpp`) |
|---|---|---|
| **W4D-A** | `src/models/smart_turn.zig` | **Smart Turn v3.2** (`general.architecture == "smart_turn"`): 8s normalized waveform → Whisper Log-Mel + Whisper Encoder → Attention Pooling (`pool0` + `tanh` + `pool2` + `softmax`) → MLP Classifier (`cls0` + `LN` + `GELU` + `cls4` + `GELU` + `cls6` + `sigmoid`) → `end_of_turn_prob` + `is_complete`. |
| **W4D-B** | `src/models/sava.zig` | **Inworld SAVA** (`general.architecture == "sava"`): streaming 640-sample (40 ms) step → causal 128-mel (4×400-pt Hann, hop 160) + `ln rms` → 2-frame mixer (`RMSNorm`) → hybrid trunk (Mamba-2 SSM + Sliding-Window Attention + SwiGLU) → VAD head (`speech_prob`, `lookahead_prob`) + Turn head (`horizon_probs[n_horizons]`). |
| **W4D-C** | `src/models/ecapa_langid.zig` | **VoxLingua107 ECAPA-TDNN** (`general.architecture == "ecapa_tdnn"`): Hamming Log-Mel (`sentence_mean` norm) → TDNN0 → 3× SE-Res2Net blocks (`tdnn1` + `res2` dilated Conv1d + `tdnn2` + Squeeze-Excitation) → MFA → Attentive Statistics Pooling (ASP) → FC embedding + 2-layer Classifier → top-K language IDs + `probs`. |
| **Coord** | `src/root.zig`, `src/main.zig` | `refAllDecls` + CLI `z-infer turn --model <gguf> --audio <wav>` (auto-detect `smart_turn` / `sava`) и `z-infer langid --model <gguf> --audio <wav> [--top-k 5]`. |

## 2. Критерии приёмки
1. `zig build test --summary all` — 0 fail (synthetic tiny GGUF end-to-end тесты для всех 3 моделей + 0 утечек под `std.testing.allocator`).
2. `zig build dst` — 0 violations (`DST: N/A` — детерминированный инференс).
3. `zig build release` и `zig build -Doptimize=ReleaseFast` — exit 0.
4. **0 C/C++, 0 Python, 0 inline `asm`** в `src/`.
