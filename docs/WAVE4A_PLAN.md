# Wave 4a Plan — Shared Conformer + RNN-T/CTC Core + GigaAM v3/v4 E2E-RNN-T (Rev 2 — Post-Critic R1)

```yaml
workflow_state:
  workflow: wave-coding
  wave: W4A
  phase: CLOSED
  plan_gate: APPROVED
  critic_r1: ADDRESSED (CONCERNS -> Rev 2 fixes H1-H5, M1-M7, L1-L5)
  perf_audit: DESIGN_BUILT_IN (PackedAct4 sdot.4s, comptime rfft320, fastExp4, tile stealing)
  da_verify: CLOSED (50/50 pass, 0 leaks, bitwise 1t==4t determinism, R-008 logged)
  dev_model: vedmalex/gemini-4-neon
  perf_model: vedmalex/gemini-4-neon (thought_level=high)
  critic_model: pi/openrouter/~deepseek/deepseek-flash-latest (thinking=high)
```

## 1. Цель и контекст

Реализовать переиспользуемое ядро **Conformer + RNN-T/CTC** (`src/core/conformer.zig`) и первую модель на его базе — **`GigaAM v3/v4 E2E-RNN-T` / `CTC`** (`src/models/gigaam.zig`) в формате GGUF v3 (совместимом с верифицированными чекпоинтами [`handy-computer/transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) на HuggingFace).

> **Подтверждено по исходникам `transcribe.cpp/src/arch/gigaam/weights.h:8-22` (ответ на Critic R1 H1, M1):**
> - GigaAM использует **RoPE** (не Transformer-XL rel-pos: нет `linear_pos`/`pos_bias_u`/`pos_bias_v`).
> - Conv-модуль GigaAM использует **LayerNorm** (`conv.ln.{weight,bias}`), а не BatchNorm1d.
> - `frontend.mel_filterbank` (`[64, 161]`) и `frontend.window` (`[320]`) хранятся как **GGUF-тензоры**, а не метаданные.
> - Pre-encode: 2× `Conv1d(k=5, stride=2)` + `ReLU`.

## 2. Треки, зависимости и Exclusive File Locks (H3)

Граф зависимостей:
- `W4A-0` (`GenericGguf` `getString` + `tokens` array в `src/core/gguf.zig`, `rfft320` в `src/core/audio.zig`, `siluInPlace` в `src/core/kernels.zig`) — аддитивные правки, без регрессий существующих моделей.
- `W4A-A` (`src/core/conformer.zig`) — зависит от `W4A-0`.
- `W4A-B` (`src/models/gigaam.zig`) — зависит от `W4A-0` и `W4A-A`.
- `Coord` — интеграция `src/root.zig` (`refAllDecls(core.conformer)` + `refAllDecls(models.gigaam)`), `src/main.zig` (4-байтный sniff magic `GGUF` vs `lmgg` в `z-infer stt`), `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md`.

| Трек | Зона ответственности | Exclusive File Locks | Temp Dir (Rule 7) |
|---|---|---|---|
| **W4A-0** | `GenericGguf.getString` + `getStringArray` (vocab); `rfft320` (`64×5` `comptime`); `siluInPlace` | `src/core/gguf.zig`, `src/core/audio.zig`, `src/core/kernels.zig` | `$TMPDIR/z_infer_target/w4a-0` |
| **W4A-A** | `src/core/conformer.zig` (Conformer block, depthwise Conv1d + GLU, RNN-T & CTC greedy decoders) | `src/core/conformer.zig` | `$TMPDIR/z_infer_target/w4a-a` |
| **W4A-B** | `src/models/gigaam.zig` (GGUF loader, 64-mel `n_fft=320`, 2×Conv1d subsampling, encoder/decoder wiring) | `src/models/gigaam.zig` | `$TMPDIR/z_infer_target/w4a-b` |
| **Coord** | `refAllDecls`, CLI `z-infer stt` magic sniff, журналы | `src/root.zig`, `src/main.zig`, `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `$TMPDIR/z_infer_target/w4a-int` |

## 3. Архитектурные контракты и Optimization-by-Design

### 3.1. Аддитивные расширения `W4A-0` (H2, H3, L4)
- **`src/core/gguf.zig`:**
  - `GenericGguf.getString(key) ?[]const u8` (и валидация `general.architecture` при загрузке).
  - `GenericGguf.tokens: [][]const u8` — сохранение строкового массива `tokenizer.ggml.tokens` (zero-copy срезы в `mapped`), остальные массивы пропускаются.
- **`src/core/audio.zig`:**
  - `rfft320` (`320 = 64 × 5` mixed-radix с `comptime` SoA twiddle-таблицами, 0 runtime `@sin`/`@cos`, юнит-тест против прямого DFT `< 1e-4`).
- **`src/core/kernels.zig`:**
  - `pub fn siluInPlace(x: []f32) void` — `x / (1 + fastExp(-x))` в `@Vector(4, f32)` / `@Vector(8, f32)` (0 `bl _expf`).

### 3.2. `src/core/conformer.zig` (W4A-A — H1, M1, M2, M5, M7, L5)
- **Conformer Block (Macaron-style, `LayerNorm eps = 1e-5`, `attn scale = 1/sqrt(head_dim)`):**
  1. `FFN1`: `LayerNorm` → `lin1` (`d_model → d_ff`) + `siluInPlace` → `lin2` (`d_ff → d_model`) → `+ 0.5 * residual`.
  2. `MHSA (RoPE)`: `LayerNorm` → `Q, K, V` → предвычисленный NEOX RoPE (0 runtime `@sin`/`@cos`) → head-major online softmax Attention (`fastExp4`, `scale = 1/sqrt(head_dim)`) → `out_proj` + residual.
  3. `Conv Module`: `LayerNorm` → pointwise `Conv1d(d_model → 2*d_model)` → **GLU** (`a * sigmoid(b)`) → depthwise `Conv1d(k=conv_kernel, pad=k/2)` → `LayerNorm` → `siluInPlace` → pointwise `Conv1d(d_model → d_model)` + residual.
  4. `FFN2`: `LayerNorm` → `lin1` + `siluInPlace` → `lin2` → `+ 0.5 * residual` → `final_norm`.
- **RNN-T Greedy Decoder (`decodeRnntGreedy`, M2):**
  - `blank_id = joint_n_classes - 1`.
  - Warm-start: начальный вход предиктора = `pred_embed[blank_id]`, нулевое состояние LSTM (`h = 0, c = 0`).
  - `pred_n_layers` слоёв `LSTM(pred_hidden)` (PyTorch `i, f, g, o` gate order, `@Vector(8, f32)`).
  - Joint network: `ReLU(enc_proj(h_t) + pred_proj(g_u))` → `joint_out` → `argmax`.
  - До `max_symbols_per_step` (из метаданных, дефолт 10) не-blank эмиссий на кадр энкодера; возвращает `tokens: []u32` и `frames: []u32`.
- **CTC Greedy Decoder (`decodeCtcGreedy`):**
  - `W @ h_t + b` → `argmax` → схлопывание повторов и удаление `blank_id`; возвращает `tokens` и `frames`.
- **Dtype Matrix (M7):** `F32` и `F16` обязательны, `Q8_0` и `Q5_0` поддерживаются через `PackedAct4` `sdot.4s` + dynamic tile stealing; fail-closed `error.UnsupportedDtype` на неизвестных типах.
- **Детерминизм (M5):** независимые тайлы без кросс-записей → побитовая идентичность `1 thread == 4 threads` проверяется в юнит-тесте.

### 3.3. `src/models/gigaam.zig` (W4A-B — H5, M3, M4, L2)
- **Frontend (H5):** `n_fft = 320`, `win_len = 320`, `hop_len = 160`, `n_mels = 64`, `preemph = 0.0`, `center = false`, `power = 2`, `ln(clamp(x, 1e-9, 1e9))`, запечённые тензоры `frontend.mel_filterbank [64, 161]` и `frontend.window [320]` (с fallback на вычисляемые только для синтетических тестов).
- **Pre-Encode:** 2× `Conv1d(k=5, stride=2)` + `ReLU` (`64 → d_model → d_model`, шаг кадра 40 мс).
- **Long-form policy (M4):** чанкование аудио по `max_chunk_secs` (дефолт 25 с) для ограничения `O(T²)` attention и пикового RSS.
- **Detokenizer (M3):** склейка токенов из `GenericGguf.tokens` с заменой SentencePiece `▁` (`\xe2\x96\x81`) на пробел и обрезкой крайних пробелов.
- **CLI `z-infer stt` (L2):** 4-байтный sniff magic файла: `0x67676d6c` (`"lmgg"`) → `WhisperModel`, `0x46554747` (`"GGUF"`) → `GigaamModel`, иначе fail-closed `error.UnsupportedModelFormat`.

## 4. Критерии приёмки и Quality Gates

1. `zig build test --summary all` — 0 fail (включая `refAllDecls` для `conformer` и `gigaam`, `rfft320` vs naive DFT `< 1e-4`, `siluInPlace`, `GenericGguf` `getString` + `tokens`, synthetic tiny GigaAM GGUF v3 end-to-end для RNN-T и CTC + побитовый тест `1 thread == 4 threads`, 0 утечек под `std.testing.allocator`).
2. `zig build dst` — `model_manager_sim` + `aosc_sim`, 0 violations.
3. `zig build release` и `zig build -Doptimize=ReleaseFast` — exit 0.
4. **0 C/C++, 0 Python, 0 inline `asm`** в `src/`.
5. **Perf Audit (`vedmalex / gemini-4-neon`, `thought_level: high`)** + **DA_VERIFY (`pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking: high`)** против `HEAD`.
6. **Реальные веса:** при наличии локального `GIGAAM_GGUF` — parity-тест (`cos >= 0.999` / совпадение транскрипта); до загрузки файла фиксируется в `RISK_REGISTER.md`.
