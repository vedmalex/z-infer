# Wave 4c Plan — Cohere Transcribe 2.0 / 2.0-nano (`cohere_transcribe.zig`) (Rev 2 — Post-Critic R1)

```yaml
workflow_state:
  workflow: wave-coding
  wave: W4C
  phase: CLOSED
  plan_gate: APPROVED
  critic_r1: ADDRESSED (CONCERNS -> Rev 2 fixes H1-H7, M1-M7, L1-L4)
  perf_audit: DESIGN_BUILT_IN (PackedAct4 sdot.4s, fastExp4, bounded KV, tile stealing)
  da_verify: CLOSED (60/60 pass, 0 leaks, bitwise 1t==4t on d_model=32, R-010 logged)
  dev_model: vedmalex/gemini-4-neon
  perf_model: vedmalex/gemini-4-neon (thought_level=high)
  critic_model: pi/openrouter/~deepseek/deepseek-flash-latest (thinking=high)
```

## 1. Цель и контекст

Реализовать pure-Zig движок **Cohere Transcribe 2.0 / 2.0-nano** (`src/models/cohere_transcribe.zig`), совместимый с GGUF v3 чекпоинтами [`handy-computer/transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) (источник: `transcribe.cpp/src/arch/cohere_v2/weights.h:26-140`, `general.architecture == "cohere_v2"`).

Все размерности (`nano`: 768×24, `2B`: 1280×48) читаются из GGUF KV `stt.cohere_v2.*` без хардкода.

## 2. Треки и Exclusive File Locks (H2, H3)

| Трек | Зона ответственности | Exclusive File Locks | Temp Dir (Rule 7) |
|---|---|---|---|
| **W4C-A** | `CohereTranscribeModel`: DW-sep Conv2d subsampler, RMSNorm+SwiGLU+RoPE Conformer Encoder, GQA+Cross-Attn KV-Cache Decoder, detokenizer | `src/models/cohere_transcribe.zig` | `$TMPDIR/z_infer_target/w4c-a` |
| **Coord** | `refAllDecls` в `src/root.zig`, роутинг `"cohere_v2"` в `src/main.zig` (без дефолта на `"gigaam"` при отсутствии `general.architecture`, L1), `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `src/root.zig`, `src/main.zig`, `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `$TMPDIR/z_infer_target/w4c-int` |

> **Переиспользование (H2, H3):** `cohere_transcribe.zig` переиспользует `conformer.WeightMatrix`, `conformer.RopeTable`, `kernels.{rmsNorm, siluInPlace, fastExp4, ropeNeoxInPlace, addBiasInPlace, conv2dF32}` и реализует локальные `depthwiseConv2dRelu` + `reluInPlace` без модификации общих ядер.

## 3. Архитектурные контракты и Optimization-by-Design

- **Frontend & Pre-Encode Geometry (H1):**
  - `audio.computeLogMel` выдаёт frame-major `[T, F]` (`F = n_mels`). Это напрямую `[C=1, H=T, W=F]` для `kernels.conv2dF32` (0 лишних транспонирований!).
  - `conv0`: `[1, T, F]` → `[C, T1, F1]` (`k=3, s=2, p=1`) + bias + ReLU.
  - `sub_n_stages - 1` стадий: `depthwiseConv2dRelu` (`k=3, s=2, p=1`) → `pointwise 1×1 Conv2d` (`C → C`) + bias + ReLU → `[C, T', F']`.
  - Переупаковка `[C, T', F']` → `[T', C * F']` → линейная проекция `pre_encode.out` (`C * F' → enc_d_model`).
- **Conformer Encoder (`enc_n_layers` блоков):**
  - Pre-RMSNorm (`enc_rms_eps`) + Macaron SwiGLU FF1 (`enc_ffn_scale = 0.5`)
  - Pre-RMSNorm + MHSA (NEOX RoPE, `conformer.RopeTable`, head-major online softmax с `kernels.fastExp4`, 0 runtime `@sin`/`@cos`)
  - Pre-RMSNorm + Conv Module (`pw1` → GLU → depthwise `Conv1d(k=enc_conv_kernel)` → `bn`/`ln` → `siluInPlace` → `pw2`)
  - Pre-RMSNorm + Macaron SwiGLU FF2 + `final_norm` (`RMSNorm`).
  - Все линейные слои через `conformer.WeightMatrix` (`F32`/`F16`/`Q8_0`/`Q5_0`, `PackedAct4` `sdot.4s` + dynamic tile stealing через `kernels.ThreadPool`).
- **Transformer Decoder (`dec_n_layers` блоков) с Cross-Attn + Self-Attn KV-Cache (M3, M4):**
  - Cross-Attention K/V предвычисляются 1 раз на аудио-чанк (GQA `dec_n_heads / dec_n_kv_heads`).
  - Bounded `effective_max_seq = @min(dec_max_pos, gen_max_length + prompt_len)` (проверка `pos + 1 <= effective_max_seq`, иначе `error.ContextExceeded`), 0 аллокаций в `decodeStep`, сброс KV-Cache между чанками, long-form chunking по `chunk_max_audio_clip_s` (дефолт 30 с).
- **`GenericGguf` Ownership (H4):** `initFromGenericGguf(allocator, io, g: *const gguf.GenericGguf, n_threads)` **заимствует** `&g` (как `GigaamModel` — исключает double-`munmap`).
- **Word Timestamps (H5):** вынесены в follow-up `R-010` в `RISK_REGISTER.md` (базовая транскрибация — в Wave 4c).
- **Unit tests (H6):**
  - `general.architecture != "cohere_v2"` → `error.UnsupportedArchitecture`.
  - Synthetic tiny Cohere Transcribe 2 GGUF v3 с **`d_model = 32, d_ff = 64, head_dim = 16, n_heads = 2, n_kv_heads = 1, vocab = 32`** (`out_dim = 32 > tile_rows(16)` и `in_dim % 32 == 0` — реально прогоняет `ThreadPool`!) + побитовый тест `1 thread == 4 threads` + 0 утечек под `std.testing.allocator`.

## 4. Критерии приёмки и Quality Gates

1. `zig build test --summary all` — 0 fail (`refAllDecls(models.cohere_transcribe)`, synthetic tiny `d_model=32` end-to-end, `1t == 4t` bitwise determinism, 0 утечек).
2. `zig build dst` — `model_manager_sim` + `aosc_sim`, 0 violations (`DST: N/A` — детерминированный fork-join, подтверждено `1t == 4t`).
3. `zig build release` (с проверкой отсутствия `/Users/`, `/tmp/`, `/home/`) и `zig build -Doptimize=ReleaseFast` — exit 0.
4. **0 C/C++, 0 Python, 0 inline `asm`** в `src/`.
5. **Реальные веса и word timestamps:** фиксируются в `RISK_REGISTER.md` (`R-010`) до загрузки `COHERE_V2_GGUF`.
