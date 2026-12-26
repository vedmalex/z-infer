# Performance Benchmarks & Theoretical Hardware Ceilings — `z-infer`

> Постоянный реестр теоретических потолков железа и контролируемых A/B-замеров (`ReleaseFast`).
> Все последующие волны оптимизации сверяются с этими числами и дополняют таблицы.

## 1. Железо и теоретический потолок (Apple M1)

- **Платформа:** Apple M1 (16 GB Unified Memory, 4P+4E CPU, **8-core GPU**, Metal 4)
- **Память (LPDDR4X-4266):** пик **68.25 GB/s**
- **Вычисления GPU (`simdgroup_half8x8 -> float8x8` MMA):** пик **2.6 TFLOPS**, ridge point = **38 FLOP/byte**
- **Модель `cohere-transcribe-2.0-Q8_0.gguf` (2.2 GB, 48× Conformer + 8× Decoder):**
  - Веса энкодера: `48 × 40.96M = 1.966B` параметров = **2.09 GB (Q8_0)**
  - Вычисления энкодера на 20s аудио (`T' = 251`): **986.9 GFLOPs** (`472 FLOP/byte` ≫ 38 → **100% compute-bound**)
  - Теоретический потолок энкодера (M1 GPU): `0.380 s` (пик 2.6 TFLOPS) / практический потолок 40–50%: **`0.76–0.95 s`**
  - **Достигнуто:** `0.878 s` (**1.12 TFLOPS sustained = 43.2% пика M1**)

## 2. A/B таблица замеров (`ReleaseFast`, 20s клип `MADHYAHNA LILA`)

| Модель | Конфигурация | Threads | Время (med / min) | RTF | Ускорение vs CPU (1t / 8t) | Паритет |
|---|---|---:|---:|---:|---:|---|
| **Cohere 2.0 (2.2 GB)** | CPU baseline (`Z_INFER_CPU=1`) | 1 | `21.27 s` / `15.91 s` | `1.064` / `0.796` | `1.0×` | 100% ref |
| Cohere 2.0 | CPU NEON `sdot.4s` (`Z_INFER_CPU=1`) | 8 | `8.42 s` / `5.30 s` | `0.421` / `0.265` | `1.9×` / `1.0×` | 100% ref |
| Cohere 2.0 | Metal GPU v1 / v2 (скалярный `simd_sum`, per-op) | — | `24.1 s` / `69.7 s` | `1.205` / `3.485` | `0.88×` / `0.31×` | 100% exact |
| **Cohere 2.0** | **Metal GPU (`simdgroup_half8x8→f32` + 1-pass Conformer)** | **8** | **`2.90 s` / `2.37 s`** | **`0.145` / `0.118`** | **`5.5–9.0×` / `2.2–2.9×`** | **100% exact** |
| **Qwen3-ASR 0.6B (811 MB)** | CPU baseline (`Z_INFER_CPU=1`) | 1 | `14.96 s` (cold `23.45 s`) | `0.748` | `1.0×` | 100% ref |
| Qwen3-ASR 0.6B | CPU NEON `sdot.4s` (`Z_INFER_CPU=1`) | 8 | `6.95 s` / `6.76 s` | `0.348` / `0.338` | `2.15×` / `1.0×` | 100% ref |
| **Qwen3-ASR 0.6B** | **Metal GPU (+ GPU Conv2d subsampler + 1-pass Transformer)** | **8** | **`2.59 s` / `2.56 s`** | **`0.129` / `0.128`** | **`5.8×` / `2.68×`** | **100% exact** |

## 2.1. Batched Autoregressive Decode — `cohere-transcribe-2.0-Q8_0.gguf` (`ReleaseFast`, реальные 12s чанки речи)

- **Анализ профиля (до батчинга):** 8-слойный декодер (`d=1024, ff=3072, vocab=16384`, ~142.6 MB Q8_0 весов на шаг) при `B=1` выполнял ~73 барьера `ThreadPool` и перечитывал веса декодера на каждый токен каждого чанка. На 8×12s чанках (96s аудио, 383 токена) при `threads=8` декодер занимал **39–68%** общего времени (и ~36% при `threads=4`), а `runPreEncode` работал в 1 поток (`conv2dF32` / `depthwiseConv2d`).
- **Оптимизация:** `CohereTranscribeModel.transcribeBatch` (`B <= 8`, ранняя отсечка по EOS + активная компактизация, 0 аллокаций в `decodeStepBatch`, один batched `WeightMatrix.matMulCpu(n_tokens = active_B)` с `PackedAct4` на каждый линейный слой + `conv2dF32Parallel`/`depthwiseConv2dParallel` в `runPreEncode`), подключено в `ModelScheduler.transcribeChunksBatch` и `HttpServer` (`runJobWorker` и `handleTranscribe`).

| Набор чанков | Конфигурация | Threads | Время (med / min) | Est. Decoder | RTF (med / min) | Ускорение (total / dec) | Паритет (tok & text) |
|---|---|---:|---:|---:|---:|---:|---|
| 4×12s (48s, 196 tok) | Sequential `transcribe()` (`B=1`) | 8 | `8.72 s` / `7.88 s` | `1.62 s` | `0.182` / `0.164` | `1.00×` | 100% ref (`4/4`) |
| **4×12s (48s, 196 tok)** | **`transcribeBatch()` (`B=4` active)** | **8** | **`7.25 s` / `6.91 s`** | **`~0.15–0.60 s`** | **`0.151` / `0.144`** | **`1.20×`** | **100% exact (`4/4`)** |
| 8×12s (96s, 383 tok) | Sequential `transcribe()` (`B=1`) | 4 | `20.98 s` / `15.83 s` | `7.48 s` | `0.219` / `0.165` | `1.00×` / `1.00×` | 100% ref (`8/8`) |
| 8×12s (96s, 383 tok) | `transcribeBatch()` (`B=4`) | 4 | `15.58 s` / `15.20 s` | `2.07 s` | `0.162` / `0.158` | `1.35×` / `3.61×` | 100% exact (`8/8`) |
| **8×12s (96s, 383 tok)** | **`transcribeBatch()` (`B=8`)** | **4** | **`15.03 s` / `14.36 s`** | **`1.52 s`** | **`0.156` / `0.150`** | **`1.40×` / `4.92×`** | **100% exact (`8/8`)** |
| 8×12s (96s, 383 tok) | Sequential `transcribe()` (`B=1`) | 8 | `32.61 s` / `22.45 s` | `12.74 s` | `0.340` / `0.234` | `1.00×` | 100% ref (`8/8`) |
| 8×12s (96s, 383 tok) | `transcribeBatch()` (`B=4`) | 8 | `25.97 s` / `16.81 s` | `6.10 s` | `0.271` / `0.175` | `1.26×` / `2.09×` | 100% exact (`8/8`) |
| **8×12s (96s, 383 tok)** | **`transcribeBatch()` (`B=8`)** | **8** | **`19.20 s` / `16.83 s`** | **`~1.5 s`** | **`0.200` / `0.175`** | **`1.70×`** *(до `3.07×` при высоком contention)* | **100% exact (`8/8`)** |

## 3. Ключевые инженерные уроки (для будущих волн)
1. **Не делать per-op `commit + waitUntilCompleted`:** на 48 слоях 576 синхронизаций + CPU attention/SwiGLU съедают всё ускорение GPU. Нужен **1-pass `CommandBuffer`** на весь энкодер/декодер.
2. **Не регистрировать тензоры по одному (`newBufferWithBytesNoCopy`):** 576 вызовов создают ~5 s оверхеда в `IOKit` MMU traps. Регистрировать **весь `mmap` GGUF за 1 вызов** (`GenericGguf.open` → `registerMmapRegion`).
3. **Использовать `simdgroup_half8x8 -> float8x8` (BM=64, BN=64, BK=32, 256t, 10 KB SRAM)** вместо скалярного `simd_sum` — даёт >1 TFLOPS sustained на M1.
4. **Профилировать догадки через `/usr/bin/sample`:** в `Qwen3-ASR-0.6B` 63% времени после переноса Transformer оставалось в CPU `Conv2d` subsampler (`83.5 GFLOPs`) — его перенос на GPU implicit-GEMM срезал время с `8.83 s` до `2.59 s`.
5. **Batched CPU `PackedAct4` decode (`matMulCpu`) вместо per-op GPU для `B=4..8`:** `quantizeMatrixPacked4` + `dot4x4Packed4` обрабатывают 4 токена за 1 проход весов (и 8 токенов из L1-кэша 4 строк весов) без GPU CommandBuffer roundtrip и с **бит-в-бит идентичным** выходом относительно `B=1` (`0 ULP`), ускоряя 8-слойный декодер Cohere 2.0 в **4.9×** и смещая 90% оставшегося времени в GPU-энкодер (`runCohereEncoder`).
