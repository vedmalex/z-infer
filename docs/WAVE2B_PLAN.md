# Wave 2b Plan — Generic GGUF, Core Kernels, and Nemotron-3-Diarization (Rev 2 — Post-Critic R1)

```yaml
workflow_state:
  workflow: wave-coding
  wave: W2B
  phase: CLOSED
  plan_gate: APPROVED
  critic_r1: ADDRESSED (CONCERNS -> Rev 2 fixes H1-H6, M1-M9, L1-L6)
  perf_audit: DONE (neon high on 678436f — 0 runtime trig, 0 per-layer allocs)
  da_verify: CLOSED (678436f — 0 functional defects, AOSC bit-exact, 30/30 pass, R-006 logged)
  dev_model: vedmalex/gemini-4-neon
  perf_model: vedmalex/gemini-4-neon (thought_level=high)
  critic_model: pi/openrouter/~deepseek/deepseek-flash-latest (thinking=high)
```

## 1. Цель и контекст

Реализовать pure-Zig диаризацию речи **Nemotron-3-Diarization (Sortformer v3, Q8_0 GGUF)** для `audiobook-studio` и `audio_transcript_check`, опираясь на `src/core/audio.zig` (NeMo 128-mel) и `src/core/kernels.zig` (`ThreadPool`, `@Vector` Q8_0/F32 GEMM, NEOX RoPE).

Референс архитектуры: `/Users/vedmalex/work/audiobook-studio/packages/speech/src/diarize_max_engine.py` (`SortformerMaxEngine`, строки 146–314, 893–1348).

## 2. Треки, зависимости и Exclusive File Locks (H2)

Граф зависимостей:
- `W2B-A` (`GenericGguf` в `src/core/gguf.zig`) и `W2B-K` (новые ядра в `src/core/kernels.zig`) — независимы, идут параллельно.
- `W2B-B` (`src/models/nemotron_diarization.zig` + `src/dst/aosc_sim.zig`) — зависит от `W2B-A` и `W2B-K`.
- `Coord` — интеграция `src/root.zig`, `src/main.zig` (`z-infer diarize`), `build.zig` (`aosc_sim` в `zig build dst`), `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md`.

| Трек | Зона ответственности | Exclusive File Locks | Temp Dir (Rule 7) |
|---|---|---|---|
| **W2B-A** | `GenericGguf` (mmap, heap tensor map, KV meta, checked offsets, f16→f32 helper) | `src/core/gguf.zig` | `$TMPDIR/z_infer_target/w2b-a` |
| **W2B-K** | `layerNorm`, `geluExact` (erf A&S 7.1.26 `@Vector(8,f32)`), `softmaxInPlace`, `sigmoidInPlace`, `addBias` | `src/core/kernels.zig` | `$TMPDIR/z_infer_target/w2b-k` |
| **W2B-B** | `NemotronDiarizer` (Sortformer v3) + AOSC + `probsToSegments` + RTTM + `aosc_sim.zig` | `src/models/nemotron_diarization.zig`, `src/dst/aosc_sim.zig` | `$TMPDIR/z_infer_target/w2b-b` |
| **Coord** | Экспорт, CLI `z-infer diarize`, `build.zig` (`aosc_sim`), журналы | `src/root.zig`, `src/main.zig`, `build.zig`, `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `$TMPDIR/z_infer_target/w2b-int` |

## 3. Архитектурные контракты и Optimization-by-Design

### 3.1. `src/core/gguf.zig` — `GenericGguf` (W2B-A — M6, M7, M8, L3)
- Не ломает существующий `GgufFile` (используется `embeddinggemma.zig`); переиспользует `Cursor` / `skipValue`.
- `GenericGguf.open(allocator, io, path)` + `initFromBytes(allocator, bytes)` (для in-memory тестов):
  - Проверяет `version == 3` (`error.UnsupportedGgufVersion`) и `n_dims <= 4` (`error.TooManyDims`).
  - Не использует стек `[512]RawTensor` — хранит все тензоры в `std.StringHashMapUnmanaged(TensorView)` (поддерживает 356+ тензоров Sortformer и произвольные будущие модели).
  - Проверяет смещения через `std.math.add(usize, data_start, off)` и `std.math.add(usize, abs_off, nbytes)` (`error.Overflow` / `error.TruncatedTensorData`).
  - Лениво валидирует dtype/size при `requireTensor(name)` (не падает на неиспользуемых тензорах неизвестного dtype).
  - Парсит скалярные KV-метаданные (`u32`, `i32`, `u64`, `f32`, `bool`, `string`), пропуская массивы/`f64` без ошибки (`getU32`, `getF32`).
  - Добавляет `TensorView.copyToF32(self, allocator) ![]f32` (поддерживает `.f32` и `.f16`, M8).

### 3.2. `src/core/kernels.zig` — Новые SIMD-ядра (W2B-K — H2, H3)
Все функции pure-Zig `@Vector(8, f32)` (0 C/C++, 0 inline `asm`):
- `pub fn layerNorm(out: []f32, x: []const f32, gamma: []const f32, beta: []const f32, eps: f32) void` (`eps = 1e-5`).
- `pub fn geluExactInPlace(x: []f32) void` — точный erf-GELU `0.5 * x * (1 + erf(x / sqrt(2)))` через аппроксимацию Abramowitz & Stegun 7.1.26 в `@Vector(8, f32)` (max abs err `< 1.5e-7`, соответствует MAX `ops.gelu`, H3).
- `pub fn softmaxInPlace(x: []f32) void` — numerically stable `x - max`, `@Vector(8, f32)`.
- `pub fn sigmoidInPlace(x: []f32) void` — `1 / (1 + @exp(-x))`, `@Vector(8, f32)`.
- `pub fn addBiasInPlace(y: []f32, bias: []const f32) void` — `@Vector(8, f32)`.

### 3.3. `src/models/nemotron_diarization.zig` + `src/dst/aosc_sim.zig` (W2B-B — H1, H4–H6, M1–M5, M9, L1–L6)
- **Гиперпараметры:** `d_model=512`, `n_layers=31`, `n_heads=8`, `head_dim = d_model / n_heads` (derived + assert `n_heads * head_dim == d_model`, M9), `d_ff=2048`, `subsampling_factor=8`, `upsample_factor=8`, `rope_base=10000.0`, `num_speakers=8`, `chunk_len=264`, `spkcache_len=264`, `pred_score_threshold=0.25`, `sil_threshold=0.20` (документированный no-op как в референсе, M2), `scores_boost_latest=0.05`, `sil_frames_per_spk=1`.
- **Инвентарь тензоров и bias (H1):**
  - `preprocessor.fb` `(128, 257)` f32/f16; `learnable_sil_emb` `(512,)` f32/f16.
  - `pre_encode.proj.weight` `(512, 1024)` + optional `pre_encode.proj.bias`; `embed_norm.weight`, `embed_norm.bias`.
  - Для каждого слоя `i ∈ 0..n_layers`:
    - `norm1.weight`, `norm1.bias` (LayerNorm, `eps=1e-5`)
    - `attn.w_qkv.weight` `(3*D, D)` (**без bias!**)
    - `attn.out_proj.weight` `(D, D)` + `attn.out_proj.bias` `(D,)`
    - `norm2.weight`, `norm2.bias`
    - `ffn.net.0.weight` `(d_ff, D)` + `ffn.net.0.bias` `(d_ff,)`
    - `ffn.net.3.weight` `(D, d_ff)` + `ffn.net.3.bias` `(D,)`
  - `encoder.final_norm.weight`, `encoder.final_norm.bias`
  - `encoder_proj.weight` `(192, 512)` + `encoder_proj.bias` `(192,)`
  - `subpixel_upsample.weight` `(1536, 192, 3)` + `subpixel_upsample.bias` `(1536,)`
  - `head.first_hidden_to_hidden.weight` `(192, 192)` + `.bias` `(192,)`
  - `head.single_hidden_to_spks.weight` `(8, 192)` + `.bias` `(8,)`
- **Точные контракты:**
  - `stackMelFrames(allocator, log_mel, 8)`: tail-padding **нулями в log-space** (как `diarize_max_engine.py:207-211`, L4).
  - **RoPE (M1):** позиции начинаются с `0` на каждый чанк `[spkcache; chunk]`, предвычисленная таблица `cos`/`sin` на `spkcache_len + chunk_len` (≤ 528), 0 runtime `@sin`/`@cos`.
  - **AOSC (`compressSpkcacheAosc`, M3):** точная формула `logp_s + sum_{j!=s} log(1 - p_j)` с clip `[1e-6, 1-1e-6]`, recency `linspace(0, scores_boost_latest)`, маска `p <= pred_score_threshold -> -1e9`, argsort-desc → хронологический re-sort, добавление `sil_frames_per_spk` строк `learnable_sil_emb` с нулевыми preds после каждого спикера, финальная обрезка до `spkcache_len`, fallback `[-spkcache_len:]`.
  - **Сегментация (`probsToSegments`, H4, L1):** `DiarOptions { onset = 0.5, offset = 0.5, pad_onset = 0.219, pad_offset = 0.079, min_duration_on = 0.1, min_duration_off = 0.20, max_duration_s = 0.0 }` (без медианного фильтра!), сортировка `(start_s, end_s, speaker)`, формат `speaker_{idx+1}` в `formatRttm` и JSONL.
  - **Parity-first GEMM (L6):** для Q8_0 линейных слоёв используется `kernels.matMulQ8_0F32Range` (через `ThreadPool`, без потери точности от квантизации активаций), с опциональным переключением на `PackedAct4` после замера паритета.
  - **Working-set (M4):** один переиспользуемый `ScratchBuf` на чанк (~20 MB при `T=528`, 0 аллокаций внутри 31 слоя).
- **CLI `z-infer diarize` (H4, L2):**
  - `z-infer diarize --model <gguf> --audio <wav> [--format rttm|jsonl] [--onset 0.5] [--offset 0.5] [--min-duration-on 0.1] [--min-duration-off 0.2] [--threads <n>]`
  - JSONL schema: `{"speaker":"speaker_1","start_s":0.320,"end_s":2.270}`.
- **DST (`src/dst/aosc_sim.zig`, H6):**
  - Multi-seed (50 seeds × 200 шагов) проверка инвариантов AOSC: `len <= spkcache_len`, per-speaker budget `max(1, (spkcache_len - num_spks*sil_frames) / num_spks)`, хронологический порядок внутри каждого спикера, число silence-строк, отсутствие дубликатов индексов, 0 утечек.

## 4. Критерии приёмки и Quality Gates

1. `zig build test --summary all` — 0 fail (включая `GenericGguf`, новые `kernels` тесты, `stackMelFrames`, `compressSpkcacheAosc`, `probsToSegments` с референсными кейсами + streaming edge cases `n_sub ∈ {0, 1, <chunk, ==chunk, chunk+1}`, synthetic tiny-model end-to-end, 0 утечек).
2. `zig build dst` — `model_manager_sim` (50×1000) + `aosc_sim` (50×200), 0 violations.
3. `zig build release` — exit 0, 0 утечек путей `/Users/`, `/tmp/`, `/home/`.
4. `zig build -Doptimize=ReleaseFast` — exit 0, 0 предупреждений.
5. **0 C/C++, 0 Python, 0 inline `asm`** в `src/`.
6. **Perf Audit (`vedmalex / gemini-4-neon`, `thought_level: high`):** аудит `nemotron_diarization.zig` и новых ядер `kernels.zig` (цель: 0 runtime trig, 0 per-layer allocs, `@Vector` GEMM/LN/GELU).
7. **DA_VERIFY (`pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking: high`):** независимый аудит против `HEAD`.
8. **Реальные веса:** если указан `NEMOTRON_GGUF`, parity-gate: `per-frame probs MAE < 0.01`, `speaker-frame agreement >= 99%`; до появления локального файла фиксируется в `RISK_REGISTER.md`.
