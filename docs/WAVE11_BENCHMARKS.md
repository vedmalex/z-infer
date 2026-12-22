# Wave 11 Benchmarks & Telemetry — Higgs Audio v3 TTS on Apple M1

- **План:** [WAVE11_PLAN.md](WAVE11_PLAN.md)
- **Платформа:** Apple M1 (16 GiB Unified Memory, 8-core GPU, LPDDR4X пик `68.25 GB/s`), macOS, Zig `0.17.1`
- **Базовые ревизии:**
  - `cd6fdae6104b5010f4a806c2100698bf8a7e4cf1` (до `daf19d6`)
  - `daf19d6cb76b4dcb3cf548c5a6562db5b86acb44` (`perf(metal,tts): zero-spill float4 batch shaders, GPU lockstep suffix prefill, parallel DAC decode`)

## 1. Зафиксированные артефакты и SHA-256

| Артефакт | Путь | SHA-256 |
|---|---|---|
| `awq-4bit` weights | `/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-awq-4bit/model.safetensors` | `7eb782c1f2ac49117852d273b7edb87c95335a34b4e76e02956fdbb3b480438e` |
| `awq-4bit` config | `/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-awq-4bit/config.json` | `2ead4442c079ee35c2123a5b197e126e18eccfc0bdb65d31c94767e75d7864d4` |
| `draft-awq-2bit` weights | `/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-draft-awq-2bit/model.safetensors` | `77f8d9415393ee67a6ec9b698027a68a83944f97158d991403c204442b5476d5` |
| `draft-awq-2bit` config | `/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-draft-awq-2bit/config.json` | `2ead4442c079ee35c2123a5b197e126e18eccfc0bdb65d31c94767e75d7864d4` |
| Voice ref codes | `/Users/vedmalex/work/audiobook-studio/packages/audiobook/voices/vedmalex_short.npy` | `7778c2fc10fb351071dd79bd42ea30cde2c4bd7e41045af4b6ac149357dec405` |
| Voice ref text | `/Users/vedmalex/work/audiobook-studio/packages/audiobook/voices/vedmalex_short.txt` | `08d964ac49708540568d3b011b75625db134540c0a2489ff5ff7ba3ddce0d4e2` |
| Isolated harness | `src/w11_tts.zig` | `bc93a97acbec731a65d89ea075d789073d3f5a3cd1d968880771324c477bd684` |
| Binary `cd6fdae` | `$TMPDIR/z_infer_target/w11-a/w11_tts_cd6fdae` | `589c745c5e3c37ba6f9d5b998e6e0a63d062e1456a7c52f6eecdd54f683ac40f` |
| Binary `daf19d6` | `$TMPDIR/z_infer_target/w11-a/w11_tts_daf19d6` | `40bddf10785efaef2a2ba258473e243dcb773b654d122e4128509dbbb172018a` |

## 2. W11-A — Воспроизводимый Warm Baseline (`cd6fdae` vs `daf19d6` и `float4` A/B)

### 2.1. `B=4` (`synthesizeBatch`, 4 фразы набора A, `--max-frames 150`, `T=0.0`, `seed=42`, `threads=8`, `--gpu`, 1 прогрев + 5 повторов)

- `awq4.vcache` SHA-256: `84994a79750beb85d28f144effe9fc06e96be74a044a7df4c3c370a26028ba85`
- `awq2.vcache` SHA-256: `1e42003e5b1c3bbde3fef3f43b5cbada50cf3ac2f317cfc8926002b0afd4678b`
- Все 4 слота на всех повторах достигли `cap_hit = true` (`150` фреймов на слот, `total_frames = 600`, `total_pcm_dur_s = 24.0000 s`). Диагностическая серия (не вердикт realtime).

| Ревизия | Модель | Median `wall_ms` | Min `wall_ms` | `p95` (max) `wall_ms` | `IQR / median` | `RTF_agg` (median) | Peak RSS (MiB) | Page faults | Статус стабильности |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cd6fdae` | `draft-awq-2bit` | `337641.28` | `280226.07` | `384840.95` | `14.24%` | `14.068` | `2083.4` | `165787` | `unconfirmed` (`>5%`, thermal/spill) |
| `cd6fdae` | `awq-4bit` | `240036.79` | `237210.65` | `243249.41` | `2.24%` | `10.002` | `2587.1` | `196958` | `OK (<=5%)` |
| `daf19d6` | `draft-awq-2bit` | `113347.01` | `96235.39` | `119221.67` | `1.23%` | `4.723` | `754.5` | `162973` | `OK (<=5%)` |
| `daf19d6` | `awq-4bit` | `82758.04` | `79452.77` | `84540.58` | `0.50%` | `3.448` | `750.8` | `197507` | `OK (<=5%)` |

**Ключевые наблюдения `B=4`:**
- `daf19d6` ускорил `B=4` в **2.90×** на `awq-4bit` (`240.04 s → 82.76 s`) и в **2.98×** на `draft-awq-2bit` (`337.64 s → 113.35 s`), одновременно снизив Peak RSS в **~3.4×** (`2.59 GiB → 0.75 GiB`).
- На `B=4` `awq-4bit` (`82.76 s`, `RTF_agg = 3.45`) оказался на **37% быстрее**, чем `draft-awq-2bit` (`113.35 s`, `RTF_agg = 4.72`). Причину проверим в `W11-B` (профилирование GEMV/dequant).

### 2.2. `B=1` (`synthesize`, 4 фразы набора A, `--max-frames 150`, `T=0.0`, `seed=42`, `threads=8`, `--gpu`, 1 прогрев + 5 повторов)

- Все 4 фразы достигли `cap_hit = true` (`150` фреймов = `6.0000 s` PCM на фразу, суммарно `24.0000 s` PCM за 4 фразы). Диагностическая серия (не вердикт realtime).
- Эффект `float4` batch-ядер для `B=1` фиксируется как **`N/A`** (`synthesizeBatch` при `B=1` уходит в `self.synthesize`, Metal batch-ядра не вызываются).

| Ревизия | Модель | Median sum-4 `wall_ms` | Per-phrase median `ms` | Min sum-4 `wall_ms` | `p95` (max) sum-4 `wall_ms` | `IQR / median` | `RTF` (median) | Peak RSS (MiB) | Статус стабильности |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cd6fdae` | `draft-awq-2bit` | `111178.26` | `27794.56` | `93310.62` | `140092.65` | `12.99%` | `4.632` | `1768.5` | `unconfirmed` (`>5%`) |
| `cd6fdae` | `awq-4bit` | `123477.80` | `30869.45` | `117147.88` | `130496.17` | `3.28%` | `5.145` | `2268.1` | `OK (<=5%)` |
| `daf19d6` | `draft-awq-2bit` | `101759.74` | `25439.93` | `93260.10` | `119956.01` | `5.83%` | `4.240` | `1763.6` | `unconfirmed` (`>5%`) |
| `daf19d6` | `awq-4bit` | `91193.95` | `22798.49` | `90461.36` | `93111.11` | `0.85%` | `3.800` | `2268.3` | `OK (<=5%)` |

### 2.3. Изолированный A/B эффекта `float4` batch-ядер (`B=4` на единой базе `daf19d6`)

- Варианты `float4_old` (тела `mlx_affine2_matvec_batch`, `mlx_affine4_matvec_batch`, `bf16_matvec_batch` из `cd6fdae` на базе `daf19d6`) и `float4_new` (`daf19d6`), ABI/dispatch без изменений, те же `.vcache`, входы и параметры (`1` прогрев + `5` повторов).
- Статус `zero-spill`: **`unknown`** (прямой отчёт компилятора/счётчик spill не снимался).

| Вариант | Модель | Median `wall_ms` | Min `wall_ms` | `p95` (max) `wall_ms` | `IQR / median` | `RTF_agg` | Ускорение (`old / new`) | Статус |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `float4_old` | `draft-awq-2bit` | `314609.39` | `313057.63` | `326573.70` | `2.02%` | `13.109` | `1.00×` | `OK (<=5%)` |
| `float4_new` (`daf19d6`) | `draft-awq-2bit` | `113347.01` | `96235.39` | `119221.67` | `1.23%` | `4.723` | **`2.78×`** | `OK (<=5%)` |
| `float4_old` | `awq-4bit` | `265056.40` | `264069.29` | `265809.80` | `0.15%` | `11.044` | `1.00×` | `OK (<=5%)` |
| `float4_new` (`daf19d6`) | `awq-4bit` | `82758.04` | `79452.77` | `84540.58` | `0.50%` | `3.448` | **`3.20×`** | `OK (<=5%)` |

**Вывод W11-A:**
- Изолированный выигрыш `float4` batch-ядер на `B=4` составляет **3.20×** для `awq-4bit` и **2.78×** для `draft-awq-2bit`.
- На `daf19d6` `awq-4bit` быстрее `draft-awq-2bit` и на `B=1` (`22.80 s` vs `25.44 s`), и на `B=4` (`82.76 s` vs `113.35 s`). Причина (2-bit dequant / ALU / register pressure) будет измерена в `W11-B`.

## 3. W11-B — GPU Profiling и `bf16_matvec_batch` GPU Parity (`B=1..8`)

- Реализован `src/core/metal_profile.zig` (`StageTimings`, `SingleCbTimings`, `GpuKernelBreakdown`, `MicroBenchResult`, R type 7 квантили), `GPUStartTime`/`GPUEndTime` и парные микропробы GEMV/dequant/read в `src/core/metal.zig`.
- Синтетический GPU parity-тест `bf16_matvec_batch` (`B=1..8`, `base_seed=11001`, `weight_seed=22002`, `abs(cos(x[b], x[b'])) <= 0.5`):
  - `geom=1024x2560 B=1..8`: **PASS** (`worst_abs=9.918e-5`, `worst_rel=1.876e-6`, `min_cos=1.00000000`, `strict_1e-5=true`)
  - `geom=1023x2559 B=1..8`: **PASS** (`worst_abs=1.144e-4`, `worst_rel=1.839e-6`, `min_cos=1.00000000`, `strict_1e-5=true`)

## 4. STT-verified (`Coord`, до `W11-G`)

| Артефакт | Путь | SHA-256 |
|---|---|---|
| `cohere-transcribe-2.0-Q8_0` (полная, НЕ `nano`) | `/Users/vedmalex/.cache/z-infer/models/cohere-transcribe-2.0-Q8_0.gguf` | `5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca` |
| `qwen3-asr-0.6b-Q8_0` | `/Users/vedmalex/.cache/z-infer/models/Qwen3-ASR-0.6B-Q8_0.gguf` | `f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8` |

## 5. Контрольный замер Wave 11 Multi-Row Metal (`4 rows/simdgroup + float4 x`, `batch4`/`batch8` split)

4 фразы набора A, `--max-frames 150`, `T=0.0`, `seed=42`, `threads=8`, `--gpu`, `v2 .vcache`, `ReleaseFast` (`24.0 s` PCM):

| Режим | Модель | `cd6fdae` | `daf19d6` | **Wave 11 Multi-Row** (median / min) | `RTF` / `RTF_agg` | Ускорение vs `daf19d6` | Ускорение vs `cd6fdae` |
|---|---|---:|---:|---:|---:|---:|---:|
| `B=4` | `draft-awq-2bit` | `337.64 s` | `113.35 s` | **`38.82 s`** (`37.06 s`) | **`1.62`** (`1.54`) | **`2.92×`** | **`8.70×`** |
| `B=4` | `awq-4bit` | `240.04 s` | `82.76 s` | **`39.61 s`** (`37.65 s`) | **`1.65`** (`1.57`) | **`2.09×`** | **`6.06×`** |
| `B=1` | `draft-awq-2bit` | `111.18 s` | `101.76 s` | **`87.21 s`** (`21.80 s/фразу`) | **`3.63`** | **`1.17×`** | **`1.27×`** |

## 6. Wave 11 Sub-Realtime Pass (`16 rows/TG` + Zero-Barrier GQA `d128`)

4 фразы набора A (`24.0 s` PCM, `--max-frames 150`, `T=0.0`, `seed=42`, `B=4`, `ReleaseFast`):
- **GQA `d128` (`seq_len=524`, `B=4`):** `1.89 ms → 0.32 ms` (**5.9× быстрее**, `cos = 1.00000000`, `max_abs = 8.57e-8`).
- **E2E `B=4 awq-4bit`:** **`30.69 s`** (min, **`RTF_agg = 1.28`**) / **`32.90 s`** (median, **`RTF_agg = 1.37`**) — **2.52×–2.70× быстрее `daf19d6`** (`82.76 s`) и **7.30×–7.82× быстрее `cd6fdae`** (`240.04 s`).
