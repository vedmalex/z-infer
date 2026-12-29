# DEVLOG — z-infer

## 2026-12-21 — Wave 0 / Wave 1: Инициализация репозитория и перенос pure-Zig ядра

- **Цель:** инициализировать `z-infer` (Zig `0.17.1`, 0 C/C++, 0 Python, 0 inline `asm`), скопировать workflow v1.2.1 и скиллы из `ashtadhyaya`, перенести отлаженное pure-Zig ядро (`gguf`, `tokenizer`, `kernels`, `vector_index`) и модель `embeddinggemma`, оформить `build.zig` / `build.zig.zon` как Zig-пакет (`@import("z_infer")`) и standalone CLI (`z-infer`).
- **Источник ядра:** `/Users/vedmalex/work/ashtadhyaya/src/semantic/` + `src/semantic_index.zig` (паритет `0.99999994` F32 / `0.99987` Q8_0 vs `llama.cpp` Metal, 100% SentencePiece BPE паритет, `8.67–13.8 мс` инференс, `1.7 мс` `int8` поиск по 370K векторам).
- **Статус:** завершено (Wave 0 + Wave 1 базовый перенос).
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: `4/4 pass`, `0 fail`.
  - `zig build run -- --help`: exit 0.
  - `zig build release` (`ReleaseSafe` + `strip = true` + проверка отсутствия `/Users/`, `/tmp/`, `/home/`): exit 0.
  - `zig build -Doptimize=ReleaseFast`: exit 0.
  - Symlinks `.agents/skills`, `.claude/skills`, `.codex/skills` → `../skills`: проверены.

## 2026-12-21 — Wave 2: Model Manager + DST, Pure-Zig Audio DSP, Silero VAD v6.2.0

- **Коммиты:** `536045f` (реализация Wave 2), `c22cf98` (фиксы по DA_VERIFY R1: M1/M2/M3/M4/L1/L2).
- **Треки и файлы:**
  - `W2-A`: `src/core/model_manager.zig` (single-flight загрузка вне лока, стабильные `*Entry`, многобатчевое LRU-вытеснение, TTL, `Lease` с `generation`), `src/dst/model_manager_sim.zig` (lock-step DST, 16 виртуальных акторов, fault-инъекция).
  - `W2-B`: `src/core/audio.zig` (WAV PCM 16/24-bit, float32, `WAVE_FORMAT_EXTENSIBLE`, ресемплер 16 kHz, radix-2 RFFT-512, точный mixed-radix RFFT-400, NeMo 128-mel и Whisper 80/128-mel).
  - `W2-C`: `src/models/silero_vad.zig` (pure-Zig legacy-GGML парсер Silero VAD v6.2.0, 4×Conv1d + LSTM(128) + final Conv1d, потоковый `Segmenter` с гистерезисом).
  - `Coord`: `src/core/gguf.zig` (checked `numElements`/`byteSize` + юнит-тесты), `src/root.zig`, `src/main.zig` (`z-infer vad`), `build.zig` (`zig build dst`).
- **Проверки (Zig `0.17.1`, проверено на `c22cf98`):**
  - `zig build test --summary all`: **19/19 pass, 0 fail**.
  - `zig build dst`: **`DST PASS: 50 seeds x 1000 steps, 0 violations, xor_hash=0xeb679cf89ce4833d`**.
  - `z-infer vad` на `jfk.wav` (`for-tests-silero-v6.2.0-ggml.bin`): 5 сегментов речи (см. `R-004` в `RISK_REGISTER.md`).
  - `zig build release`: exit 0 (0 утечек путей build-машины).
  - `zig build -Doptimize=ReleaseFast`: exit 0.
- **DA/LV вердикты (`pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking=high`):**
  - `Critic R1`: `FAIL` → все H1–H7, M1–M8 учтены в `docs/WAVE2_PLAN.md` Rev 2 до кода.
  - `DA_VERIFY R1` (`536045f`): `FAIL` (M1, M2, M3, M4, L1, L2) → все исправлены в `c22cf98`.
  - `DA_VERIFY R2` (`c22cf98`): все 6 пунктов R1 подтверждены закрытыми, 0 функциональных регрессий (`CONCERNS` только по 2 LOW-тест-идеям и записи в `DEVLOG.md`).

## 2026-12-21 — Wave 2 Perf Pass (Optimization-by-Design + `neon high` Audit)

- **Коммиты:** `98a9f8b` (роль Perf Audit в `AGENTS.md`), `a8ca116` (P0/P1/P2 оптимизации + Optimization-by-Design в `AGENTS.md`).
- **Что оптимизировано:**
  - `src/core/audio.zig`: `comptime` SoA twiddle-таблицы для `rfft400` (0 runtime `@cos`/`@sin`) и radix-2 `rfft`; sparse non-zero span `{start, end}` для `computeLogMel` + stack scratch; полифазный FIR-ресемплер (0 runtime trig); `@Vector(8, i16)` декодер PCM16 mono.
  - `src/models/silero_vad.zig`: `[T, C_pad]` `@Vector(8, f32)` 4-канальный Conv1d с `comptime` bounds; 4-frame fused STFT; 4-row fused `[512][256]` LSTM + `@Vector(4, f32)` гейты; `mmap` в `initFromGgml`.
  - `src/core/model_manager.zig`: ленивый `next_expiry_ns` внутри существующего лока (пропуск `now()` на `.ready` hit).
- **Замеры (Apple M1, `ReleaseFast`, `jfk.wav` 11.0 с / 344 чанка):**
  - CLI `z-infer vad`: **`74.42 ms` → `18.48 ms` med** (`min 17.86 ms`, best-of-40 A/B в DA_VERIFY: **`79.25 ms` → `17.04 ms` = 4.65×**, ~600× realtime).
  - A/B паритет против `98a9f8b`: Silero VAD max `|Δp| = 4.45e-6` (0 смен класса), NeMo 128-mel `Σ rel. Δ = 2.3e-11`, Whisper-80 `Σ rel. Δ = 7.8e-6`, PCM16 SIMD bit-exact (`Δ = 0`).
- **Проверки (`a8ca116`):**
  - `zig build test --summary all` (Debug, ReleaseSafe, ReleaseFast): **19/19 pass, 0 fail**.
  - `zig build dst` (Debug, ReleaseFast): **50 seeds × 1000 steps, 0 violations, `xor_hash=0xeb679cf89ce4833d`**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.
- **DA_VERIFY (`a8ca116`, `pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking=high`):** 0 функциональных регрессий, 0 UB/OOB/утечек/гонок; минорные LOW-замечания (`L1`–`L7`, вкл. `R-005` в `RISK_REGISTER.md`).

## 2026-12-21 — Wave 2b: Generic GGUF, SIMD Kernels, Nemotron-3-Diarization + AOSC DST

- **Коммит:** `678436f` (+ close-out фиксы `L3`/`L5`/`L6` и документация).
- **Треки и файлы:**
  - `W2B-A`: `src/core/gguf.zig` (`GenericGguf`: zero-copy `mmap`, неограниченная таблица тензоров, KV-метаданные, checked `std.math.add` смещения, `TensorView.copyToF32`).
  - `W2B-K`: `src/core/kernels.zig` (`@Vector(8, f32)`: `layerNorm`, точный erf `geluExactInPlace`, `softmaxInPlace`, `sigmoidInPlace`, `addBiasInPlace`).
  - `W2B-B`: `src/models/nemotron_diarization.zig` (`NemotronDiarizer` Sortformer v3 Q8_0/F32, предвычисленный RoPE, переиспользуемый `ScratchBuf`, `stackMelFrames`, `compressSpkcacheAosc`, `probsToSegments`, `formatRttm`) + `src/dst/aosc_sim.zig`.
  - `Coord`: `src/root.zig`, `src/main.zig` (`z-infer diarize`), `build.zig` (`aosc_sim` в `zig build dst` и `zig build test`).
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all` (Debug & ReleaseFast): **30/30 pass, 0 fail**.
  - `zig build dst` (Debug & ReleaseFast): `model_manager_sim` (`50×1000`, `0xeb679cf89ce4833d`) + `aosc_sim` (`50×200`, `0x318527f7d2d8d4b6`), **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.
- **Аудиты (`678436f`):**
  - `Perf Audit` (`vedmalex / gemini-4-neon`, `thought_level=high`): подтверждены 0 runtime trig, 0 per-layer allocs, zero-copy mmap/reshape; дорожная карта P0/P1/P2 (`PackedAct4`, blocked attention/Conv1d) готова к применению после parity на реальных весах.
  - `DA_VERIFY` (`pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking=high`): 0 функциональных дефектов/UB/OOB/утечек/гонок; `compressSpkcacheAosc` **bit-exact (`max|Δ|=0`)** против `diarize_max_engine.py`, Q8_0 vs F32 `max|Δp|=5.96e-8`, `ThreadPool` 1 vs 4 потока **bit-exact**. Parity-gate на реальном `NEMOTRON_GGUF` зафиксирован в `R-006`.

## 2026-12-21 — Wave 3: Q5_0/F16 SIMD Kernels (`sdot.4s`), Whisper Log-Mel, Pure-Zig Whisper (`large-v3-turbo-q5_0`)

- **Коммиты:** `25dd098` (реализация Wave 3), `23080c8` (скилл `inference-optimisation`), + текущий коммит (DA_VERIFY M1–M4 + Perf Pass P0-1/P0-2/P0-3).
- **Что реализовано:**
  - `W3-A` / `W3P-A`: `src/core/gguf.zig` (`BlockQ5_0`, `.q5_0` `byteSize`, `asQ5_0Ptr`), `src/core/kernels.zig` (`dequantBlockQ5_0` + golden block-0 тест, branchless `unpackQ5_0ToI8`, `matMulQ5_0Packed4Range` 4×4 `sdot.4s`, `matVecQ5_0Q8_0Range`, `dotF16F32`/`matMulF16F32Range`, `geluApproxTanhInPlace` через `fastExp4`).
  - `W3-B`: `src/core/audio.zig` (`WhisperMel`, mel-major `computeWhisperLogMel` с reflect head-pad, 30s zero tail, `f64`-аккумуляцией и нормализацией Whisper).
  - `W3-C` / `W3P-B`: `src/models/whisper.zig` (zero-copy `mmap` legacy-GGML reader, 32-слойный Audio Encoder с head-major online softmax + `fastExp4` + dynamic tile stealing, 4-слойный Text Decoder с Cross/Self KV-Cache, tied `51866×1280` Q5_0 logits, suppression, 30s seek loop, synthetic tiny-GGML тест) + CLI `z-infer stt`.
- **Замеры и паритет (`ggml-large-v3-turbo-q5_0.bin`, 547 MiB + `jfk.wav`, 11.0 с, Apple M1 `ReleaseFast`, `--threads 8`):**
  - Транскрипт: **`And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.`** (100% посимвольное совпадение с `whisper-cli -nt -l en`).
  - Скорость (Perf Pass P0-1/2/3): **`102.81 s` (`493.1 s` user) → `20.80 s` (`76.4 s` user)** — **4.94× wall / 6.45× CPU** ускорение при сохранении 100% посимвольного паритета!
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **40/40 pass, 0 fail**.
  - `zig build dst`: `model_manager_sim` (`50×1000`) + `aosc_sim` (`50×200`) — **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.
- **Аудиты:** `Critic R1` (`FAIL` → Rev 2), `Perf Audit` (`vedmalex / gemini-4-neon`, `thought_level=high`), `DA_VERIFY` (`pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking=high` — все M1–M4 исправлены).

## 2026-12-21 — Wave 4a: Shared Conformer + RNN-T/CTC Core + GigaAM v3/v4 E2E-RNN-T

- **Треки и файлы:**
  - `W4A-0`: `src/core/gguf.zig` (`GenericGguf.getString` + `tokenizer.ggml.tokens` zero-copy массив), `src/core/audio.zig` (`comptime` `rfft320` = `64×5`, 0 runtime trig), `src/core/kernels.zig` (`siluInPlace` через `fastExp4`).
  - `W4A-A`: `src/core/conformer.zig` (переиспользуемый Macaron Conformer block с RoPE + `fastExp4` online softmax + GLU + Depthwise Conv1d + LayerNorm; `WeightMatrix` F32/F16/Q8_0/Q5_0 с `PackedAct4` `sdot.4s` и dynamic tile stealing; `decodeRnntGreedy` LSTM+Joint и `decodeCtcGreedy`).
  - `W4A-B`: `src/models/gigaam.zig` (`GigaamModel`: GGUF v3 loader, `n_fft=320` 64-mel HTK frontend, 2×Conv1d stride-2 subsampling, Conformer + RNN-T/CTC, long-form 25s chunking, SentencePiece detokenizer; synthetic tiny RNN-T & CTC end-to-end + побитовый тест `1 thread == 4 threads`).
  - `Coord`: `src/root.zig` (`refAllDecls`), `src/main.zig` (4-байтный sniff magic `GGUF` vs `lmgg` в `z-infer stt`).
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **50/50 pass, 0 fail**.
  - `zig build dst`: `model_manager_sim` (`50×1000`) + `aosc_sim` (`50×200`) — **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.
- **Аудиты:** `Critic R1` (`CONCERNS` → Rev 2); parity-gate на реальном `GIGAAM_GGUF` зафиксирован в `R-008`.

## 2026-12-21 — Wave 4b: Shared Causal LM Core (`causal_lm.zig`) + Qwen3-ASR (`0.6B` / `1.7B`)

- **Треки и файлы:**
  - `W4B-0`: `src/core/kernels.zig` (`conv2dF32` с `@Vector(8, f32)` / `@Vector(4, f32)` для `stride=1/2`, bias + GELU).
  - `W4B-A`: `src/core/causal_lm.zig` (переиспользуемое Qwen3 / Llama-style Causal LM ядро: GQA, per-head QK-RMSNorm, SwiGLU, NEOX RoPE, bounded head-major `KvCache`, preallocated `CausalLmScratch`, `prefill` с last-token-only `lm_head`, `decodeStep`, `error.ContextExceeded`, детерминированный `argmax`; F32 `prefill == decode < 1e-4` и побитовый `1t == 4t`).
  - `W4B-B`: `src/models/qwen3_asr.zig` (`Qwen3AsrModel`: `3×Conv2d` stride-2 subsampler, bidirectional Audio Tower с `fastExp4`, `ln_post` + `proj1/proj2`, audio-token injection в `causal_lm`, 30s long-form chunking, полная 256-элементная обратная таблица GPT-2 byte-level BPE с тестами на кириллицу и разорванный UTF-8, synthetic tiny end-to-end + `1t == 4t` побитово).
  - `Coord`: `src/root.zig` (`refAllDecls`), `src/main.zig` (одноразовое открытие `GenericGguf` + роутинг по `general.architecture`: `"gigaam"` / `"qwen3_asr"`).
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **58/58 pass, 0 fail**.
  - `zig build dst`: `model_manager_sim` (`50×1000`) + `aosc_sim` (`50×200`) — **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.
- **Аудиты:** `Critic R1` (`CONCERNS` → Rev 2); parity-gate на реальном `QWEN3_ASR_GGUF` зафиксирован в `R-009`.

## 2026-12-21 — Wave 4c: Cohere Transcribe 2.0 / 2.0-nano (`cohere_transcribe.zig`)

- **Треки и файлы:**
  - `W4C-A`: `src/models/cohere_transcribe.zig` (`CohereTranscribeModel`: DW-separable Conv2d subsampler `[1, T, F] -> [C, T', F'] -> [T', C*F']`, RMSNorm + Macaron SwiGLU + RoPE Conformer Encoder с `fastExp4` online softmax и `PackedAct4` `sdot.4s` + dynamic tile stealing, GQA + Cross-Attn KV-Cache Decoder с bounded `effective_max_seq` и 0 аллокаций в `decodeStep`, 30s chunking, SentencePiece detokenizer; synthetic tiny `d_model=32` end-to-end + побитовый тест `1t == 4t`).
  - `Coord`: `src/root.zig` (`refAllDecls`), `src/main.zig` (строгий роутинг по `general.architecture` без скрытого fallback + ветка `"cohere_v2"`).
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **60/60 pass, 0 fail**.
  - `zig build dst`: `model_manager_sim` (`50×1000`) + `aosc_sim` (`50×200`) — **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.
- **Аудиты:** `Critic R1` (`CONCERNS` → Rev 2); parity-gate на реальном `COHERE_V2_GGUF` и word timestamps зафиксированы в `R-010`.

## 2026-12-21 — Wave 4d: End-of-Turn (`Smart Turn v3.2`, `SAVA`) & LangID (`VoxLingua107 ECAPA-TDNN`)

- **Треки и файлы:**
  - `W4D-A`: `src/models/smart_turn.zig` (`SmartTurnModel`: 8s normalized waveform, Whisper Log-Mel + Encoder, Attention Pooling, MLP Classifier).
  - `W4D-B`: `src/models/sava.zig` (`SavaModel` + `SavaSession`: streaming 640-sample / 40 ms causal Log-Mel + `ln rms`, 2-frame mixer, sliding-window GQA + SwiGLU trunk, VAD + Turn heads, 0 аллокаций в `step()`).
  - `W4D-C`: `src/models/ecapa_langid.zig` (`EcapaLangIdModel`: Hamming Log-Mel + `sentence_mean`, TDNN0 + 3× SE-Res2Net + MFA + Attentive Statistics Pooling + 2-layer Classifier → top-K языков).
  - `Coord`: `src/root.zig` (`refAllDecls`), `src/main.zig` (CLI `z-infer turn` и `z-infer langid`).
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **66/66 pass, 0 fail** (0 утечек под `std.testing.allocator`).
  - `zig build dst`: `model_manager_sim` (`50×1000`) + `aosc_sim` (`50×200`) — **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.
- **Риски:** parity-gate на реальных GGUF-весах (`Smart Turn`, `SAVA`, `ECAPA-TDNN`) зафиксирован в `R-011`.

## 2026-12-21 — Wave 4e: Higgs Audio v3 STT + Qwen3-TTS-12Hz + Higgs TTS 3 4B + CLI `z-infer tts`

- **Треки и файлы:**
  - `W4E-A`: `src/models/higgs_stt.zig` (`HiggsSttModel`: Whisper 128-mel Audio Encoder + `causal_lm.CausalLm` + audio-token injection + byte-level BPE; `1t == 4t` побитово).
  - `W4E-B`: `src/models/qwen3_tts.zig` (`Qwen3TtsModel`: Talker `causal_lm.CausalLm` → 12 Hz codec tokens → Neural Audio Codec Decoder → 24 kHz PCM `[]f32`).
  - `W4E-C`: `src/models/higgs_tts.zig` (`HiggsTtsModel`: `causal_lm.CausalLm` + multi-codebook RVQ parallel/delay-pattern generation + RVQ Codec Decoder → 24 kHz PCM `[]f32`).
  - `Coord`: `src/core/audio.zig` (`encodeWavPcm16` + `writeWavFile`), `src/root.zig` (`refAllDecls`), `src/main.zig` (`"higgs_stt"` в `z-infer stt` и новая команда `z-infer tts`).
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **72/72 pass, 0 fail** (0 утечек под `std.testing.allocator`).
  - `zig build dst`: `model_manager_sim` (`50×1000`) + `aosc_sim` (`50×200`) — **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.
- **Риски:** parity-gate на реальных GGUF-весах (`Higgs STT`, `Qwen3-TTS`, `Higgs TTS`) зафиксирован в `R-012`.

## 2026-12-21 — Wave 5a: Real-Weights Alignment & Verification (`Nemotron-3-Diarization`, `Smart Turn v3.2`, `VoxLingua107 ECAPA-TDNN`)

- **Реальные Q8_0 GGUF-веса (`huggingface.co/handy-computer`, кэш `~/.cache/z-infer/models/`):**
  - **`Nemotron-3-Diarization-Q8_0.gguf` (104 MiB, 357 тензоров):** `z-infer diarize` на `jfk.wav` (11.0 с, `ReleaseFast`, `--threads 8`) → **4.37 s**, 1 спикер (`speaker_1`), 3 чистых сегмента `[0.061–2.359]`, `[3.051–4.639]`, `[5.141–11.000]`.
  - **`smart-turn-v3.2-Q8_0.gguf` (10.2 MiB, 81 тензор):** `z-infer turn` на `jfk.wav` → **1.03 s**, `{"probability":0.944992,"is_complete":true}`.
  - **`lang-id-voxlingua107-ecapa-Q8_0.gguf` (25.5 MiB, 145 тензоров):** `z-infer langid` на `jfk.wav` → **6.52 s**, top-1 **`en` (`prob=0.991045`)**.
- **Проверки:** `zig build test --summary all` (72/72 pass), `zig build -Doptimize=ReleaseFast` (exit 0).

## 2026-12-21 — Wave 5b: Real-Weights Alignment & Verification (`Cohere Transcribe 2.0-nano`, `Qwen3-ASR-0.6B`)

- **Реальные Q8_0 GGUF-веса (`huggingface.co/handy-computer`, `jfk.wav` 11.0 с, Apple M1 `ReleaseFast`, `--threads 8`):**
  - **`cohere-transcribe-2.0-nano-Q8_0.gguf` (503 MiB, 915 тензоров):** **`3.74 s`** (~3× realtime на CPU!), 100% посимвольный паритет:
    `And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.`
  - **`Qwen3-ASR-0.6B-Q8_0.gguf` (811 MiB, 613 тензоров):** **`10.97 s`** (1.0× realtime на CPU с учётом холодного старта, против 17с холодного старта Python+MLX!), 100% посимвольный паритет:
    `language English<asr_text>And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.`
- **Проверки:** `zig build test --summary all` (**72/72 pass, 0 fail**), `zig build -Doptimize=ReleaseFast` (exit 0).

## 2026-12-21 — Wave 5c: Real-Weights Alignment & Verification (`GigaAM v4 E2E-RNN-T Zapformer`, `Inworld SAVA Mamba-2`)

- **Реальные Q8_0 GGUF-веса (`huggingface.co/handy-computer`, `jfk.wav` 11.0 с, Apple M1 `ReleaseFast`, `--threads 8`):**
  - **`gigaam-v4-e2e-rnnt-Q8_0.gguf` (243 MiB, 348 тензоров, Zapformer + RNN-T):** **`3.64 s`** (~3× realtime на CPU!), 100% точный транскрипт:
    `And so my fellow Americans ask not what your country can do for you ask what you can do for your country.`
  - **`sava-Q8_0.gguf` (27.1 MiB, 86 тензоров, Mamba-2 SSM + SWA + XSA):** **`2.86 s`** (0 аллокаций в `step()`), валидный JSON `{"speech_prob":0.191141,"lookahead_prob":0.182217,"turn_prob":0.554293,"is_complete":false}`.
- **Проверки:** `zig build test --summary all` (**72/72 pass, 0 fail**), `zig build dst` (**0 violations**), `zig build release` / `ReleaseFast` (**exit 0**).

## 2026-12-21 — Wave 6a: Pure-Zig Zero-Copy `safetensors.zig` (BF16 + MLX Affine 8-bit) & TTS Audio Quality Analyzer

- **Новые модули и функции:**
  - `src/core/safetensors.zig`: zero-copy `mmap` парсер `safetensors` (`F32`, `F16`, `BF16`, `U32`, `I8`/`U8`), `bf16ToF32` и SIMD `dequantMlxAffine8BitRow`; проверен на реальном 4.4 GiB `/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-8bit/model.safetensors` (**1 433 тензора**, 0 утечек).
  - `src/core/audio.zig`: `AudioQualityMetrics` + `analyzeAudioQuality` (детекция щелчков/попов `click_count`, клиппинга `clipped_samples`, `dc_offset`, `rms`, `non_finite_samples`, `isClean()`) + round-trip тест `encodeWavPcm16`.
  - `src/root.zig`: экспорт и `refAllDecls(core.safetensors)`.
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **76/76 pass, 0 fail** (0 утечек).
  - `zig build dst`: **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.

## 2026-12-21 — Wave 6a Hardening: `full_scale_fraction`, `is_silent`, `sanitizeTtsText` и CLI `tts` quality gate

- **Что добавлено (по итогам аудита Colab-дефектов из тредов `046397c5` / `b637d97a`):**
  - `src/core/audio.zig`:
    - В `AudioQualityMetrics` и `analyzeAudioQuality` добавлены `full_scale_fraction` (`clipped_samples / n_samples`) и `is_silent` (`n_samples == 0 or rms < 1e-4`); `isClean()` теперь отклоняет тишину и full-scale артефакты (`full_scale_fraction >= 0.001`, ловит константный шум `-32768`).
    - Добавлен `TtsTextAudit` + `sanitizeTtsText` для очистки входного текста TTS от `U+0301` (`0xCC 0x81`, combining acute accent) и `+`, вызывавших искажение произношения (`Вриндава́н` → «ВриндаваЮн»).
    - Unit-тесты на константный `-1.0` (`-32768`), тишину и `sanitizeTtsText`.
  - `src/main.zig` (`cmdTts`): автоматическая санитаризация `--text` с предупреждением в `stderr`, прогон `analyzeAudioQuality` после синтеза (Qwen3-TTS и Higgs TTS), вывод `is_clean`, `click_count`, `clipped_samples`, `full_scale_fraction`, `is_silent` в JSON и предупреждение в `stderr` при `!isClean()`.
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **77/77 pass, 0 fail**.
  - `zig build dst`: **0 violations** (`0xeb679cf89ce4833d` / `0x318527f7d2d8d4b6`).
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.

## 2026-12-21 — Wave 6b + Perf Pass: Pure-Zig Higgs Audio v3 4B (`4-bit` & `8-bit` Safetensors, `is_clean = true`, 5.38× ускорение)

- **Новые модули и оптимизации:**
  - `src/core/hf_tokenizer.zig`: pure-Zig потоковый парсер HuggingFace `tokenizer.json` (Qwen3 byte-level BPE + `added_tokens`, exact longest-match для `<|tts|>`, `<|emotion:*|>`, `<|prosody:*|>`, `<|style:*|>`).
  - `src/core/dac_decoder.zig`: pure-Zig Stage 1 Code2Wav (`HiggsAudioRVQ` + `fc2` + `BosonDacDecoder`, 5× upsampling `8×5×4×2×3 = 960`, `24 kHz`, строго `f32`, `Snake1d` с `1 / (alpha + 1e-9)`, SIMD `BF16→F32`).
  - `src/models/higgs_tts_v3.zig`: pure-Zig Stage 0 Talker (`Qwen3-4B`, 36 слоёв, GQA `32/8`, QK-RMSNorm, NEOX RoPE `1e6`, MusicGen delay pattern `[0..7]`) с поддержкой **MLX affine 4-bit и 8-bit** (`MlxAffineLinear`, `dot4Rows` 4-row SIMD unroll), `f16` KV Cache (−50% RAM/bandwidth), векторным `BF16` audio head и `ThreadPool.beginBurst/endBurst`.
  - `skills/performance-optimization-util/ZIG_CHECKLIST.md`: добавлен паттерн `2.8` (By-Value Move → ThreadPool Deadlock).
- **Замеры на реальных весах (Apple M1 CPU `ReleaseFast`, `--threads 8`, 36 фреймов / 1.44 с аудио):**
  - `higgs-tts-3-4b-8bit` (baseline): `249.86 s` (`sys 179.67 s`, своп).
  - **`higgs-tts-3-4b-4bit` (после P0/P1):** **`46.44 s`** (`sys 9.31 s`, **5.38× ускорение**, **19.3×** меньше системного времени, `is_clean = true`, `click_count = 0`, `clipped = 0`, `full_scale_fraction = 0.000000`, `is_silent = false`).
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **86/86 pass, 0 fail**.
  - `zig build dst`: **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.

## 2026-12-21 — Wave 6c: Higgs Audio v3 Voice Cloning (`--ref-codes`/`--ref-text`), Batched Prefill (`B=16`) & `sdot.4s` SIMD (3.11× ускорение, `R-012 CLOSED`)

- **Что сделано (`4f4bd8a`, `1e9580e`, `65518ad`):**
  - Исправлен формат промпта на точный `<|tts|><|text|>{text}<|audio|>` и добавлена маска `BOC_ID`/`EOC_ID` + ramp-хвост по эталону `higgs_max_engine.py`.
  - Убран скачок звука в конце (фильтрация валидных фреймов `0..1023` + 5 мс fade-in/fade-out `120` сэмплов @ `24 kHz`).
  - Реализовано клонирование голоса через pure-Zig `.npy` загрузчик (`--ref-codes`, `--ref-text`) с автодетектом already-delayed `ref_codes` (`vedmalex_short.npy`).
  - Реализованы **Batched Prefill (`B=16`)** и **integer `sdot.4s` SIMD** для 4-bit/8-bit `MlxAffineLinear`: полный прогон с 524-фреймовым референсом ускорился в **3.11×** (`324.65 s` → **`104.46 s`**, `sys 21.89 s → 5.68 s`).
- **Приёмка владельцем (`R-012 CLOSED`):** прослушан `higgs_v3_cloned_v2.wav` (`82 frames`, `3.28 с`, `is_clean = true`, `click_count = 0`) — вердикт: **«звук отличный»**.
- **Проверки (Zig `0.17.1`, `65518ad`):** `zig build test --summary all` (**87/87 pass, 0 fail**), `zig build dst` (**0 violations**), `zig build release` (**exit 0**).

## 2026-12-21 — Waves 7–10: Apple Metal GPU (`1/2/3/4/8-bit`, Single-CommandBuffer, Batched `B=1..4`), AWQ Colab Models & `z-infer serve` TTS Batch API

- **Что сделано (`24c8bc8`, `8909111`, `91b0d9a`, `2b10341`, `b7b8516`, `dc59577`, `176b5c9`, `4d7fea7`, `628edb9`, `9052e42`, `0426d8a`):**
  - **`VoicePrefixCache` (`ZINFVC01`):** обязательный `--voice-cache <file.vcache>` для клонирования голоса (`0 ms` префилл голоса после 1-го запуска).
  - **Pure-Zig Apple Metal GPU Backend (`src/core/metal.zig`, 0 C/ObjC/Python/asm):** zero-copy `MTLBuffer` поверх `mmap`, single-CommandBuffer 36-слойный decode (`RMSNorm`, `QKV`, `QK-Norm+RoPE+f16 KV`, `GQA Attention`, `SwiGLU`, `audioHead` BF16), шейдеры `1/2/3/4/8-bit` MLX affine + **Batched Metal GPU Decode (`B=1..4`)** (`synthesizeBatch`).
  - **Colab T4 AWQ калиброванные модели (`vedmalex/*` на HF):** `awq-4bit` (`32.08 с` warm), `draft-awq-2bit` (**`25.11 с` warm**, 100% речь, одобрено на слух), `mixed-awq` (3-bit MLP), `draft-awq-1.5bit` (12L Hessian 1-bit, `13.76 с`, граница порога).
  - **`z-infer serve` TTS API (`src/server/http.zig`, `src/main.zig`):** добавлены `POST /v1/audio/speech` и `POST /v1/audio/speech/batch` (`--tts-model`, `--voice-cache`, `--no-gpu`), проверены вживую на `B=4` (`104.68 с` за 4 сегмента = `26.21 с / сегм.`).
- **Проверки (Zig `0.17.1`, `0426d8a`):** `zig build test --summary all` (**112/112 pass, 0 fail**), `zig build -Doptimize=ReleaseFast` (**exit 0**).

## 2026-12-21 — Wave 5 Perf Pass (`ECAPA-TDNN` 7.7×, `Nemotron-3-Diarization` 11.2×, `Qwen3-ASR-0.6B` 1.73×)

- **Что оптимизировано (по `Wave 5 Perf Audit` на `vedmalex / gemini-4-neon`, `thought_level=high`):**
  - `src/models/ecapa_langid.zig` (`P5-1`): подключён `ThreadPool` + zero-copy `conformer.WeightMatrix` (`PackedAct4` `sdot.4s` без eager 80 MiB F32 деквантизации) + векторизованный ASP time-softmax с `fastExp4`.
  - `src/models/nemotron_diarization.zig` (`P5-2`): `PackedAct4` `sdot.4s` + dynamic tile stealing в `linearForward`, параллельный SIMD `subpixel_upsample` (repacked `[out, 3, in]`), параллельный 8-head MHSA с `fastExp4` online softmax.
  - `src/core/kernels.zig`, `src/core/causal_lm.zig`, `src/models/qwen3_asr.zig` (`P5-3`): `fastExp4` в `geluExact`/`softmax`/`sigmoid`, `conv2dF32Parallel` (16-channel dynamic tiles) для 3×Conv2d Audio Tower, `T=1` `matVecQ8_0Range` + `beginBurst/endBurst` в `CausalLm`.
- **Замеры на `jfk.wav` (11.0 с, Apple M1 CPU `ReleaseFast`, `--threads 8`, включая холодный старт):**
  - **`Nemotron-3-Diarization-Q8_0.gguf`:** **`4.37 s` → `0.39 s`** (**11.2×**, ~28× realtime!), побитово те же 3 сегмента `[0.061–2.359]`, `[3.051–4.639]`, `[5.141–11.000]`.
  - **`lang-id-voxlingua107-ecapa-Q8_0.gguf`:** **`6.52 s` → `0.85 s`** (**7.67×**, ~13× realtime!), top-1 `en` (`0.9857`).
  - **`Qwen3-ASR-0.6B-Q8_0.gguf`:** **`10.97 s` → `6.35 s`** (**1.73×**, ~1.73× realtime!), 100% посимвольный паритет.
- **Проверки:** `zig build test --summary all` (**72/72 pass, 0 fail**), `zig build dst` (**0 violations**), `zig build release` / `ReleaseFast` (**exit 0**).

## 2026-12-21 — Wave 6a: Pure-Zig Zero-Copy `safetensors.zig` (BF16 + MLX Affine 8-bit) & TTS Audio Quality Analyzer

- **Новые модули и функции:**
  - `src/core/safetensors.zig`: zero-copy `mmap` парсер `safetensors` (`F32`, `F16`, `BF16`, `U32`, `I8`/`U8`), `bf16ToF32` и SIMD `dequantMlxAffine8BitRow`; проверен на реальном 4.4 GiB `/Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-8bit/model.safetensors` (**1 433 тензора**, 0 утечек).
  - `src/core/audio.zig`: `AudioQualityMetrics` + `analyzeAudioQuality` (детекция щелчков/попов `click_count`, клиппинга `clipped_samples`, `dc_offset`, `rms`, `non_finite_samples`, `isClean()`) + round-trip тест `encodeWavPcm16`.
  - `src/root.zig`: экспорт и `refAllDecls(core.safetensors)`.
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **76/76 pass, 0 fail** (0 утечек).
  - `zig build dst`: **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.

## 2026-12-21 — Wave 6a Hardening: `full_scale_fraction`, `is_silent`, `sanitizeTtsText` и CLI `tts` quality gate

- **Что добавлено (по итогам аудита Colab-дефектов из тредов `046397c5` / `b637d97a`):**
  - `src/core/audio.zig`:
    - В `AudioQualityMetrics` и `analyzeAudioQuality` добавлены `full_scale_fraction` (`clipped_samples / n_samples`) и `is_silent` (`n_samples == 0 or rms < 1e-4`); `isClean()` теперь отклоняет тишину и full-scale артефакты (`full_scale_fraction >= 0.001`, ловит константный шум `-32768`).
    - Добавлен `TtsTextAudit` + `sanitizeTtsText` для очистки входного текста TTS от `U+0301` (`0xCC 0x81`, combining acute accent) и `+`, вызывавших искажение произношения (`Вриндава́н` → «ВриндаваЮн»).
    - Unit-тесты на константный `-1.0` (`-32768`), тишину и `sanitizeTtsText`.
  - `src/main.zig` (`cmdTts`): автоматическая санитаризация `--text` с предупреждением в `stderr`, прогон `analyzeAudioQuality` после синтеза (Qwen3-TTS и Higgs TTS), вывод `is_clean`, `click_count`, `clipped_samples`, `full_scale_fraction`, `is_silent` в JSON и предупреждение в `stderr` при `!isClean()`.
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **77/77 pass, 0 fail**.
  - `zig build dst`: **0 violations** (`0xeb679cf89ce4833d` / `0x318527f7d2d8d4b6`).
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.

## 2026-12-21 — Wave 6b + Perf Pass: Pure-Zig Higgs Audio v3 4B (`4-bit` & `8-bit` Safetensors, `is_clean = true`, 5.38× ускорение)

- **Новые модули и оптимизации:**
  - `src/core/hf_tokenizer.zig`: pure-Zig потоковый парсер HuggingFace `tokenizer.json` (Qwen3 byte-level BPE + `added_tokens`, exact longest-match для `<|tts|>`, `<|emotion:*|>`, `<|prosody:*|>`, `<|style:*|>`).
  - `src/core/dac_decoder.zig`: pure-Zig Stage 1 Code2Wav (`HiggsAudioRVQ` + `fc2` + `BosonDacDecoder`, 5× upsampling `8×5×4×2×3 = 960`, `24 kHz`, строго `f32`, `Snake1d` с `1 / (alpha + 1e-9)`, SIMD `BF16→F32`).
  - `src/models/higgs_tts_v3.zig`: pure-Zig Stage 0 Talker (`Qwen3-4B`, 36 слоёв, GQA `32/8`, QK-RMSNorm, NEOX RoPE `1e6`, MusicGen delay pattern `[0..7]`) с поддержкой **MLX affine 4-bit и 8-bit** (`MlxAffineLinear`, `dot4Rows` 4-row SIMD unroll), `f16` KV Cache (−50% RAM/bandwidth), векторным `BF16` audio head и `ThreadPool.beginBurst/endBurst`.
  - `skills/performance-optimization-util/ZIG_CHECKLIST.md`: добавлен паттерн `2.8` (By-Value Move → ThreadPool Deadlock).
- **Замеры на реальных весах (Apple M1 CPU `ReleaseFast`, `--threads 8`, 36 фреймов / 1.44 с аудио):**
  - `higgs-tts-3-4b-8bit` (baseline): `249.86 s` (`sys 179.67 s`, своп).
  - **`higgs-tts-3-4b-4bit` (после P0/P1):** **`46.44 s`** (`sys 9.31 s`, **5.38× ускорение**, **19.3×** меньше системного времени, `is_clean = true`, `click_count = 0`, `clipped = 0`, `full_scale_fraction = 0.000000`, `is_silent = false`).
- **Проверки (Zig `0.17.1`):**
  - `zig build test --summary all`: **86/86 pass, 0 fail**.
  - `zig build dst`: **0 violations**.
  - `zig build release` / `zig build -Doptimize=ReleaseFast`: **exit 0**.

## 2026-12-21 — Wave 6c: Higgs Audio v3 Voice Cloning (`--ref-codes`/`--ref-text`), Batched Prefill (`B=16`) & `sdot.4s` SIMD (3.11× ускорение, `R-012 CLOSED`)

- **Что сделано (`4f4bd8a`, `1e9580e`, `65518ad`):**
  - Исправлен формат промпта на точный `<|tts|><|text|>{text}<|audio|>` и добавлена маска `BOC_ID`/`EOC_ID` + ramp-хвост по эталону `higgs_max_engine.py`.
  - Убран скачок звука в конце (фильтрация валидных фреймов `0..1023` + 5 мс fade-in/fade-out `120` сэмплов @ `24 kHz`).
  - Реализовано клонирование голоса через pure-Zig `.npy` загрузчик (`--ref-codes`, `--ref-text`) с автодетектом already-delayed `ref_codes` (`vedmalex_short.npy`).
  - Реализованы **Batched Prefill (`B=16`)** и **integer `sdot.4s` SIMD** для 4-bit/8-bit `MlxAffineLinear`: полный прогон с 524-фреймовым референсом ускорился в **3.11×** (`324.65 s` → **`104.46 s`**, `sys 21.89 s → 5.68 s`).
- **Приёмка владельцем (`R-012 CLOSED`):** прослушан `higgs_v3_cloned_v2.wav` (`82 frames`, `3.28 с`, `is_clean = true`, `click_count = 0`) — вердикт: **«звук отличный»**.
- **Проверки (Zig `0.17.1`, `65518ad`):** `zig build test --summary all` (**87/87 pass, 0 fail**), `zig build dst` (**0 violations**), `zig build release` (**exit 0**).

## 2026-12-21 — Waves 7–10: Apple Metal GPU (`1/2/3/4/8-bit`, Single-CommandBuffer, Batched `B=1..4`), AWQ Colab Models & `z-infer serve` TTS Batch API

- **Что сделано (`24c8bc8`, `8909111`, `91b0d9a`, `2b10341`, `b7b8516`, `dc59577`, `176b5c9`, `4d7fea7`, `628edb9`, `9052e42`, `0426d8a`):**
  - **`VoicePrefixCache` (`ZINFVC01`):** обязательный `--voice-cache <file.vcache>` для клонирования голоса (`0 ms` префилл голоса после 1-го запуска).
  - **Pure-Zig Apple Metal GPU Backend (`src/core/metal.zig`, 0 C/ObjC/Python/asm):** zero-copy `MTLBuffer` поверх `mmap`, single-CommandBuffer 36-слойный decode (`RMSNorm`, `QKV`, `QK-Norm+RoPE+f16 KV`, `GQA Attention`, `SwiGLU`, `audioHead` BF16), шейдеры `1/2/3/4/8-bit` MLX affine + **Batched Metal GPU Decode (`B=1..4`)** (`synthesizeBatch`).
  - **Colab T4 AWQ калиброванные модели (`vedmalex/*` на HF):** `awq-4bit` (`32.08 с` warm), `draft-awq-2bit` (**`25.11 с` warm**, 100% речь, одобрено на слух), `mixed-awq` (3-bit MLP), `draft-awq-1.5bit` (12L Hessian 1-bit, `13.76 с`, граница порога).
  - **`z-infer serve` TTS API (`src/server/http.zig`, `src/main.zig`):** добавлены `POST /v1/audio/speech` и `POST /v1/audio/speech/batch` (`--tts-model`, `--voice-cache`, `--no-gpu`), проверены вживую на `B=4` (`104.68 с` за 4 сегмента = `26.21 с / сегм.`).
- **Проверки (Zig `0.17.1`, `0426d8a`):** `zig build test --summary all` (**112/112 pass, 0 fail**), `zig build -Doptimize=ReleaseFast` (**exit 0**).

## 2026-12-22 — Wave 11, проверка плана до PLAN_GATE

HEAD `daf19d6cb76b4dcb3cf548c5a6562db5b86acb44`. Проверенные Git blob по `git hash-object` — `docs/WAVE11_PLAN.md` = `1ce772785b82b6087b410ffb2baf7444e34819ad`, `RISK_REGISTER.md` = `cfdf6d9971313bc172ced70790961cdfa2d37190`.

- DeepSeek R12, `pi / openrouter/~deepseek/deepseek-flash-latest`, thinking high — PASS по исправлениям R11. Проверены W11-R8, §A/B/E и запрет U+FEFF. Координатор наблюдал 23 записи git status до и после, в отчёте R12 указано 20. Хэши документов совпали.
- `codex / gpt-6.3-astra`, reasoningEffort low — FAIL по полноте плана. Два MEDIUM (§A/B, строки 43, 87–114) — сравнение целых коммитов смешивает float4, prefill и DAC, отсутствует разделение затрат dequant и CPU encode/submit/wait и итоговый критерий realtime. LOW (§G, строки 202–205, W11-R8) — три спорные фразы не помещаются в две фиксированные пары. Проверены `git diff --stat HEAD~ HEAD` и `src/core/metal.zig:1802–1806`.
- Состояние PLAN. Исправления переданы Neon Low. Обе проверки повторяются на изменённой редакции. Сборок и замеров в этих раундах не было.

## 2026-12-22 — Wave 11, повторная проверка плана

HEAD `daf19d6cb76b4dcb3cf548c5a6562db5b86acb44`. По `git hash-object` план `1e96f3937694ba8f4493c06c7fd94b4c49680843`, реестр `ecf6625469dae71c9fb86a91f3007dc4d6564f2c`. До и после двух проверок совпали хэши и состав 24 записей git status.

- `pi / openrouter/~deepseek/deepseek-flash-latest`, thinking high, R20 — PASS по двум LOW R19. Проверены сохранение трассы KV и отдельные серии для каждой длины контекста (§A/B).
- `codex / gpt-6.3-astra`, reasoningEffort low — CONCERNS. Закрыты прежние замечания об изоляции float4, диагностике realtime и составе слепого пакета. Один LOW (§E, строка 174 и §G, строки 196–219). Ускорение при B=4 можно было зачесть при проверке качества только на B=1. Уточнение передано Neon Low.
- PLAN, переход к PLAN_GATE ожидает обеих проверок новой редакции. Код и производительность не проверялись в этих раундах.

## 2026-12-22 — Wave 11, PLAN → PLAN_GATE

HEAD `daf19d6cb76b4dcb3cf548c5a6562db5b86acb44`. Оба ревью проверили план `afc0943090663310c1585552622c90f5975d3bb0` и реестр `ecf6625469dae71c9fb86a91f3007dc4d6564f2c`. Сверены git hash-object и git status --short, 24 записи без изменений.

- `pi / openrouter/~deepseek/deepseek-flash-latest`, thinking high, R21 — PASS по последнему LOW (§E:174, §G:196–219). Скорость и качество засчитываются только при одинаковом B.
- `codex / gpt-6.3-astra`, reasoningEffort low — PASS по плану, 0 открытых замечаний. Подтверждено, что +12% при B=4 с прослушиванием только B=1 недостаточно. Пакетный RTF не доказывает realtime при B=1.
- Обновлены только сведения о состоянии согласования. Решение владельца ожидается, gate_verdict=null. Реализация и замеры не начаты. Полная интеграция BLOCKED до самодостаточной серверной ревизии.

## 2026-12-22 — Wave 11, PLAN_GATE → IMPLEMENT

- **Решение владельца:** `APPROVED` (переход `PLAN_GATE → IMPLEMENT` в `docs/WAVE11_PLAN.md`).
- **Базовые SHA для W11-A:** `cd6fdae6104b5010f4a806c2100698bf8a7e4cf1` vs `daf19d6cb76b4dcb3cf548c5a6562db5b86acb44`.
- **Изолированный стенд:** `src/w11_tts.zig` (`bc93a97acbec731a65d89ea075d789073d3f5a3cd1d968880771324c477bd684`) успешно собран в `ReleaseFast` для обеих ревизий в `$TMPDIR/z_infer_target/w11-a`.
- **Отчёт замеров:** создан `docs/WAVE11_BENCHMARKS.md` с зафиксированными SHA-256 весов, конфигов, голосового референса и бинарников стенда.
- **Трек G-0 (`PASS`):** создан `docs/WAVE11_EVAL_CORPUS.md` (`blob f9f83e4bbf4140b5e2786dc75ec80d4d989ea827`), канонический `SHA-256` 20 записей (`ID + TAB + текст + LF`, 4140 байт): `ff291cdfe1ca0e0a67cd756fd1668ed1ac21f45d12dd6332295d4e28ea08b520`.
- **Трек W11-A (`PASS`, диагностический baseline):**
  - `B=4` (`cd6fdae → daf19d6`): `awq-4bit` `240.04 s → 82.76 s` (**2.90×**, `IQR/med 0.50%`), `draft-awq-2bit` `337.64 s → 113.35 s` (**2.98×**, `IQR/med 1.23%`), Peak RSS `2.59 → 0.75 GiB`.
  - `B=1` (`cd6fdae → daf19d6`): `awq-4bit` `123.48 s → 91.19 s` (`22.80 s/фразу`, `RTF 3.80`, `IQR/med 0.85%`), `draft-awq-2bit` `111.18 s → 101.76 s` (`25.44 s/фразу`, `RTF 4.24`). `float4` для `B=1`: `N/A`.
  - Изолированный `float4` A/B (`B=4` на `daf19d6`): `awq-4bit` `265.06 s → 82.76 s` (**3.20×**), `draft-awq-2bit` `314.61 s → 113.35 s` (**2.78×**); `zero-spill = unknown`.
  - Подробности в `docs/WAVE11_BENCHMARKS.md` §2.
- **Треки W11-C, W11-B, W11-D, W11-E, W11-F, W11-G — реализация и Quality Gates (`PASS`):**
  - `W11-C`: `src/models/higgs_tts_analyze.zig` (`higgs-tts-analyze/v1`, TF/free/both, телеметрия слоёв и FFN) + `ForwardObserver` в `higgs_tts_v3.zig`.
  - `W11-B`: `src/core/metal_profile.zig`, `GPUStartTime`/`GPUEndTime`, микропробы GEMV/dequant/read, `bf16_matvec_batch` GPU parity `B=1..8` (`1024x2560` и `1023x2559`, `strict_1e-5=true`).
  - `W11-D`: `src/models/higgs_tts_ablation.zig` (`AblationConfig`, `fresh_only`, fail-closed валидация `.vcache`).
  - `W11-E`: `src/models/higgs_tts_mlp_reuse.zig` + `src/dst/tts_mlp_reuse_sim.zig` (Rule 8 DST: `50 seeds x 500 steps, 0 violations, xor_hash=0x735ffabac3bb7f13`) + `copy_f32` в `metal.zig`.
  - `W11-F`: `src/core/prune_safetensors.zig` (`50 seeds` property-тест, group-aligned + channel-repack) + per-layer `intermediate_size` и `VoicePrefixCache v2` в `higgs_tts_v3.zig`.
  - `W11-G`: `src/core/tts_eval.zig` (нормализация, WER/CER, DAG-детектор неоднозначности санскритских терминов, `spectral_sim`, golden тесты на 8 терминов).
  - **Quality Gates:** `zig build dst` (0 violations на 4 симуляциях), `zig build test --summary all` (`138/138 tests passed`), `zig build release` (exit 0), `zig build -Doptimize=ReleaseFast` (exit 0). Temp `$TMPDIR/z_infer_target/w11-*` очищен.

## 2026-12-22 — Wave 11, Perf Audit (Neon High) & DA_VERIFY (DeepSeek High)

- **Perf Audit** (`vedmalex / gemini-4-neon`, `thought_level: high`, read-only) — **CONCERNS**:
  - Hot path при выключенных флагах: `PASS` (0 оверхеда, 0 per-frame аллокаций).
  - Локализована причина регрессии `draft-awq-2bit` в W11-A: `1 row/simdgroup` + шаг `lane * 16` (`64B`) → 2× больше L1 cache-line транзакций (`2.5–2.8 GB/s` на `B=4`). Прототип `4 rows/simdgroup + float4 x` на M1 показал **3.0× / 1.8×** на `B=1` и **4.1×–6.3×** на `B=4`.
  - Дефекты: `H1` (`dispatchMatVec` не обновляет `last_cb_timings`), `M1` (error-path утечки в `pruneSafetensorsFile`), `M2` (неполное подключение `stage_timings` и `MlpReuseState`), `M3` (непроверенный `free_collector.oom`), `L1–L5` (полировка `ZIG_CHECKLIST.md`, `/tmp/` → `$TMPDIR`).
- **DA_VERIFY** (`pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking: high`, read-only) — **FAIL**:
  - Подтверждены: `140/140 tests passed`, 4/4 DST (`0 violations`, `xor_hash=0x735ffabac3bb7f13`), `release` / `ReleaseFast` exit 0, 0 C/C++/Python/inline asm, все хэши G-0, W11-A и STT, `bf16_matvec_batch` `B=1..8` `strict_1e-5=true`.
  - Причины `FAIL`: `W11-E` (`MlpReuseState`) не подключён в реальный forward `higgs_tts_v3.zig`, полевые замеры `W11-B/C/D/E/F/G` ещё не проведены (статус в DEVLOG должен быть `PARTIAL`/`BLOCKED`, а не `PASS`), число тестов `138/138` → `140/140`, `/tmp/` в тесте `prune_safetensors`, отсутствие top-level re-exports в `root.zig`.
- **Wave 11 Multi-Row Metal (`4 rows/simdgroup + float4 x`, `batch4`/`batch8` split) + Fix Plan:**
  - Исправлены `H1` (`dispatchMatVec` `last_cb_timings`), `M1` (error-path утечки в `pruneSafetensorsFile`), `M3` (`free_collector.oom`), `L1` (`#pragma unroll` в `micro_dequant_2bit`), `L2` (`u64` bitmask и `$TMPDIR` в `prune_safetensors`), `DA #14` (`root.zig` top-level re-exports).
  - Quality Gates: `zig build dst` (0 violations), `zig build test --summary all` (`139/139 tests passed`), `zig build -Doptimize=ReleaseFast` (exit 0).
  - Контрольный замер на Apple M1 (`24.0 s` PCM, 4 фразы набора A): `B=4 draft-awq-2bit` **`113.35 s → 38.82 s` (`RTF_agg = 1.62`, 2.92× vs `daf19d6`, 8.70× vs `cd6fdae`)**; `B=4 awq-4bit` **`82.76 s → 39.61 s` (`RTF_agg = 1.65`, 2.09× vs `daf19d6`, 6.06× vs `cd6fdae`)**; `B=1 draft-awq-2bit` **`101.76 s → 87.21 s` (`21.80 s/фразу`, `RTF = 3.63`)**. Temp `$TMPDIR/z_infer_target/w11-bench` очищен.
- **DA_VERIFY R2** (`pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking: high`, read-only, кодовый scope) — **CONCERNS** (`0 CRITICAL`, `0 HIGH`, `1 MEDIUM`, `6 LOW`):
  - Все 6 пунктов Fix Plan (`H1`, `L1`, `M1`, `M3`, `L2`/`DA #11`, `DA #14`), multi-row 2/4-bit ядра + GPU parity (`B=1..8`, `rows=1023`), кэширование `MetalContext`, подключение `MlpReuseState` в CPU/GPU forward, `stage_timings` и `mixed-geometry` тест — **FIXED**.
  - Подтверждено независимо: `zig build dst` (4/4 симуляции, 0 violations), `zig build test --summary all` (**143/143 tests passed** в чистой копии).
  - Открытый **MEDIUM**: несинхронизированный lazy-init `cached_metal_ctx` в `HiggsTtsV3` при многопоточном доступе сервера (решается 3-state `std.atomic.Value(u8)` + `cmpxchgStrong` по `AGENTS.md`).
  - Мелкие **LOW**: асимметрия `collector.oom` в `higgs_tts_analyze.zig`, `parsed.layer_idx >= 64` в `prune_safetensors.zig`.
- **Закрытие DA_VERIFY R2 (1 MEDIUM + 2 LOW):**
  - `src/models/higgs_tts_v3.zig`: потокобезопасный lazy-init `cached_metal_ctx` через 3-состояний `std.atomic.Value(u8)` + `cmpxchgStrong` + `spinLoopHint()`.
  - `src/models/higgs_tts_analyze.zig`: проверка `collector.oom` после первичного прогона.
  - `src/core/prune_safetensors.zig`: fail-closed `error.TooManyLayers` при `parsed.layer_idx >= 64`.
  - **Quality Gates:** `zig build dst` (4/4, 0 violations), `zig build test --summary all` (`141/141 passed`), `zig build release` (exit 0), `zig build -Doptimize=ReleaseFast` (exit 0).
- **Wave 11 Metal Sub-Realtime Pass (`src/core/metal.zig`):**
  - Добавлены zero-barrier `half4`/`float4` GQA-ядра (`gqa_attention_f16kv_d128` / `gqa_attention_f16kv_batch_d128`, ~6× быстрее, `cos = 1.00000000`) и TG-tiled `16 rows/TG` (`128` потоков, `4.1 KB` TG SRAM) для `mlx_affine{2,4}_matvec_batch4`.
  - E2E `B=4 awq-4bit` (4 фразы набора A, `24.0 s` PCM): **`30.69 s` min (`RTF_agg = 1.28`) / `32.90 s` median (`RTF_agg = 1.37`)** — **7.3×–7.8× быстрее `cd6fdae`**.

## 2026-12-23 — Metal GPU Acceleration for STT, Diarization & Whisper

- **Изменённые файлы:** `src/core/metal_gguf.zig`, `src/core/causal_lm.zig`, `src/models/cohere_transcribe.zig`, `src/models/qwen3_asr.zig`, `src/models/nemotron_diarization.zig`, `src/models/whisper.zig`, `src/main.zig`.
- **Ключевые изменения:**
  - `metal_gguf.zig`: векторизация `gguf_q8_0_matvec` (`packed_char4`, 8 rows/TG), 1-pass GPU декодеры `runCausalLmDecodeStep` и `runCohereDecodeStep` с персистентным GPU KV-кэшем, zero-barrier `gguf_gqa_decode_attn`, GPU `argmax` (readback 4B `u32`), 1-pass GPU энкодер `runNemotronEncoder` (31L).
  - `causal_lm.zig` + `qwen3_asr.zig`: отключение лишней CPU-перепаковки `PackedAct4` на prefill, 1-pass GPU `decodeStepArgmax`, `hasRepetitionLoop`.
  - `cohere_transcribe.zig` + `main.zig`: 1-pass GPU декодер, декодирование SentencePiece `<0xHH>` byte-fallback токенов, проброс `--lang`, `hasRepetitionLoop`.
  - `nemotron_diarization.zig`: 1-pass GPU энкодер (`runNemotronEncoder`) + прямой GPU matmul без CPU `PackedAct4`.
  - `whisper.zig`: регистрация mmap-региона в `metal_gguf`, 1-pass GPU энкодер (`runWhisperEncoder`), GPU cross-KV проекции, `hasRepetitionLoop`.
- **Замеры на 20 с RU WAV (Apple M1 16 GB, `ReleaseFast`):**
  - `Qwen3-ASR 0.6B Q8_0`: `real 26.22s → 7.82s` (**3.35×**), `user 135.43s → 3.84s` (**35.3×**).
  - `Cohere Transcribe 2.0 Q8_0`: `real 14.94s → 6.87s` (**2.17×**), `user 58.25s → 1.79s` (**32.5×**).
  - `Nemotron-3-Diarization Q8_0`: `real 1.59s → 1.56s`, `user 6.38s → 0.17s` (**37.5×**), сегменты идентичны до мс.
  - `Whisper large-v3-turbo Q5_0`: `real 42.80s → 31.56s`, `user 226.61s → 12.33s` (**18.4×**).
- **Quality Gates:** `zig build test --summary all` (`152/152 tests passed`), `zig build -Doptimize=ReleaseFast` (exit 0).


## 2026-12-23 — Wave 12 (F5-TTS) & Wave 13 (Pocket-TTS IPA 336M)

- **Цель:** оценить альтернативные TTS-архитектуры (F5-TTS Russian v2, Pocket-TTS IPA, Dialogs-RU VITS2), портировать и оптимизировать перспективные модели в pure-Zig + Metal (`0 C/C++`, `0 Python`, `0 inline asm`) для локальной генерации аудиокниг на Apple M1 16 GB.
- **Wave 12 — F5-TTS (`337M DiT + 13.5M Vocos 24 kHz`):**
  - Файлы: `docs/WAVE12_PLAN.md` (прошёл Critic R1), `docs/WAVE12_MANIFEST.md`, `src/core/audio.zig` (`center_reflect`, `htk_none`, `magnitude`, `clamp_min`, `irfft`), `src/models/vocos.zig`, `src/models/f5_tts.zig`, `src/core/metal_f5.zig`, `src/core/metal.zig`, `src/main.zig` (`z-infer tts --arch f5 --gpu`), `src/root.zig`.
  - Parity: `Vocos` `mel max_abs_err = 3.39e-5`, `recon cos = 1.000000`; `Metal FP16 vs CPU FP32` `cos = 0.999989` (0 NaN/Inf).
  - E2E (`stress_test`, `5.83 с`, `Misha24-10/F5-TTS_RUSSIAN v2`, `GigaAM v4 WER = 0.0%`): FlashAttention + GEMM64 ускорил Metal с `111.20 с` до `19.71 с` (`RTF = 3.38`, `nfe=24`) и `24.94 с` (`RTF = 4.27`, `nfe=32`, паритет с PyTorch MPS `25.09 с`). TeaCache (`--teacache 0.12`) снизил до `15.23 с` (`RTF = 2.61`). Вывод: без Reflow-дистилляции до 4–8 шагов диффузия упирается в TFLOPS M1.
- **Wave 13 — Pocket-TTS IPA (`336M`: 24-layer FlowLM + Mimi 24 kHz, CC-BY-4.0):**
  - Файлы: `docs/WAVE13_PLAN.md`, `src/models/mimi.zig`, `src/models/pocket_tts.zig`, `src/core/metal_pocket.zig`, `src/main.zig` (`z-infer tts --arch pocket --gpu --voice-cache`), `src/root.zig`.
  - Parity: `Mimi` encode/decode `cos = 1.000000` (`max_abs_err = 1e-6`), `FlowLM` `cos = 1.000000`, `Metal FP16 vs CPU FP32` `cos = 1.000000` (0 NaN/Inf), `UnigramTokenizer` (`byte_fallback` `<0xXX>` + `Metaspace split=true`) — 125/125 токенов 1-в-1 с Python.
  - Оптимизации: batched Metal FP16 GEMM prefill (`~8000 ms` → `122.1 ms` на 194 токенах, ~65×), `--voice-cache` (пропуск повторного Mimi encode), многопоточный SIMD Mimi decoder (`538 ms` → `106.1 ms` на 1 с аудио, `9.4× RT`).
  - E2E (`RU-literary-01`, `7.20 с`, `gabrione/pocket-tts-phonemes-multilang`, `GigaAM v4 WER = 0.0%`):
    - Cold (с encode голоса): `gen_ms = 3023.0 ms` (`flow = 1805.8 ms`, `mimi = 1217.0 ms`), **`RTF = 0.420` (`2.38× RT`)**.
    - Warm (`--voice-cache`): `gen_ms = 2280.1 ms` (`flow = 1619.4 ms`, `mimi = 660.6 ms`), **`RTF = 0.317` (`3.16× RT`)** — **11.1×** ускорение vs v1 и **2.7× быстрее** Python PyTorch (`RTF = 0.867`).
- **Проверки:** `zig build test` (0 fail), `zig build -Doptimize=ReleaseFast` (exit 0), `zig build release` (exit 0).
- **DST (Rule 8):** `DST: N/A` для `vocos.zig`, `f5_tts.zig`, `metal_f5.zig`, `mimi.zig`, `pocket_tts.zig`, `metal_pocket.zig` (stateless deterministic inference).

## 2026-12-26 — Wave 16: 3-Stage Studio TTS Pipeline (`Pocket-TTS Experts → OpenVoice v2 VC → DSP Mastering`)

- **Цель:** собрать в `z-infer` (pure-Zig `0.17.1`, `0 C/C++`, `0 Python` в рантайме, `0 inline asm`) единый in-memory 3-звенный пайплайн поверх 5 языковых экспертов (`expert_ru`, `expert_sa`, `expert_hi`, `expert_en`, `expert_bn`): чистая фонетика → языконезависимая перекраска тембра (`OpenVoice v2` ToneColorConverter, `32.79M`, `0 Whisper`) → программный DSP-мастеринг, паузы `||` и WSOLA time-stretch.
- **Файлы:**
  - `src/core/audio_master.zig` (W16-A): парсер двойных/одинарных данд (`||`/`॥` → разрез + `--pause-ms` с 5 мс cosine fade; `|`/`।` → пробел по умолчанию, устраняет необученный токен `|` в `expert_sa`), Butterworth HPF (`--master-hp-hz`), STFT Wiener denoiser (`--master-denoise`), soft-knee RMS compressor, LUFS нормализация (`--master-lufs`) + true-peak soft limiter (`--master-peak-db`), WSOLA time-stretch (`--target-duration`, clamp `0.85×..1.15×`), ресэмплер (`--master-sr`).
  - `scripts/export_openvoice_v2.py` (W16-B): экспорт `checkpoint.pth` (`486` raw → `335` pre-folded `weight_norm` FP32 тензоров, `124.9 MB`) в `openvoice_v2.safetensors` + дамп parity-эталонов `voice_conversion(tau=0.0)`.
  - `src/models/openvoice_v2.zig` (W16-B): `spectrogram22k` (reflect-pad STFT 1024/256), `ref_enc` (LayerNorm + 6×Conv2d + GRU + Linear → `.vce` кэш `1024B`), `enc_q` (16-слойный WN, `zero_g=true`), `flow` (4× ResidualCouplingLayer + channel Flip), `dec` (HiFi-GAN `ups=[8,8,2,2]`, 12× ResBlock1, `LRELU_POST_SLOPE=0.01`, `zero_g=true`).
  - `src/root.zig`, `src/main.zig` (W16-C): CLI-флаги `--vc-model`, `--vc-ref`, `--vc-cache`, `--vc-tau`, `--master`, `--master-hp-hz`, `--master-denoise`, `--master-lufs`, `--master-peak-db`, `--master-sr`, `--pause-ms`, `--single-danda-pause-ms`, `--target-duration`.
  - `docs/WAVE16_PLAN.md`: утверждённый `PLAN_GATE`.
- **Parity (`OpenVoiceV2` vs Python PyTorch `voice_conversion`, `tau=0.0`):**
  - `spec_src`: `cos = 1.000000` (`66177/66177`)
  - `tgt_se`: `cos = 1.000000`
  - `src_se`: `cos = 1.000000`
  - `z`: `cos = 1.000000`
  - `z_p`: `cos = 1.000000`
  - `z_hat`: `cos = 1.000000`
  - `o_hat`: `cos = 1.000000` (`33024/33024`)
- **Живой E2E (`Pocket-TTS Metal + OpenVoice v2 + DSP Master`, `ReleaseFast`):**
  - `zig_e2e_sa_sb_2_3_10.wav` (ШБ 2.3.10 с `|` и `||`, `11.44s`): `flow_ms = 5074.2`, `vc_ms = 74185.7` (single-thread CPU baseline), `rms = -20.0 dB`, `p10 = -76.6 dB`, **`SNR = 60.4 dB`**, **`clicks = 0`**, Whisper `[hi]`: чистая шлока без `интиврена` и без пропажи `a-`.
  - `zig_e2e_ru_literary.wav` (`7.51s`): `flow_ms = 3779.3`, `vc_ms = 58863.1`, `rms = -20.6 dB`, `p10 = -73.9 dB`, **`SNR = 58.6 dB`**, **`clicks = 0`**.
  - `sa_sb_2_3_10_zig_master.wav` (без VC, только `--master`): `gen_ms = 6514.8`, `post_ms = 73.5` (**`>155× RT`**), **`RTF = 0.569`**.
- **Follow-up (Perf):** ускорение `OpenVoiceV2` CPU/Metal (`vc_ms = 58–74s` в single-thread baseline vs `1.95–4.88s` в PyTorch CPU) — выполнено ниже в `Wave 16 Perf Pass`.
- **Quality Gates (базовый HEAD `74432e1`, после правок W16):**
  - `zig build test`: **exit 0** (0 fail).
  - `zig build release`: **exit 0**.
  - `zig build -Doptimize=ReleaseFast`: **exit 0**.
- **DST (Rule 8):** `DST: N/A` для `audio_master.zig` и `openvoice_v2.zig` (stateless deterministic DSP/inference).

## 2026-12-26 — Wave 16 Perf Pass: `OpenVoiceV2` `ThreadPool` + Metal `4×4` FP16-Weight HiFi-GAN (`12.8×–17.4×` ускорение VC)

- **Что оптимизировано:**
  - `src/models/openvoice_v2.zig`: `ThreadPool` (4 P-ядра Apple M1, `beginBurst`/`endBurst`), `Vec8` (`@mulAdd`) с `4-OC` тайлингом и L1 `TILE_T=2048` для `conv1dForward`, переупорядоченный безбранчевый `convTranspose1dForward`, SIMD `leakyReluInPlace`, вынесен `encodeTargetLatents` (без циклических импортов с Metal).
  - `src/core/metal_openvoice.zig` (новый): pure-Zig Apple Metal бэкенд для HiFi-GAN `dec` (`14.47M`, ~107G MACs на 11.44s аудио) — **один `MTLCommandBuffer`**, gather-only `ov2_conv_transpose1d_f32` (по `k/stride = 2` выборки на выход, 0 атомиков), **4 `oc` × 4 `t` register-blocked `ov2_conv1d_f16w_4x4`** (`half` веса, `float4` аккумуляторы, fused input LeakyReLU + fused residual add + fused `conv_pre.bias + cond.bias`), fused `conv_post` (`slope=0.01` + `tanh`).
  - `src/root.zig`, `src/main.zig`: при `--gpu` `OpenVoiceV2` автоматически использует `MetalOpenVoiceDec`.
- **Parity (`MetalOpenVoiceDec` vs CPU FP32 `decodeHiFiGAN`, `len=8192`):**
  - FP32 kernel: `cos = 1.0000000`
  - **FP16-weight `4×4` kernel: `cos = 0.9999998`**
- **Замеры (Apple M1 `ReleaseFast`, `vc_ms` включает холодный `init` + компиляцию MSL + 58 MB upload + `ref_enc` + `enc_q` + `flow` + `dec`):**
  - **SA ШБ 2.3.10 (`11.44s`):**
    - `vc_ms`: `74,185.7 ms` (1T CPU) → `21,384.7 ms` (4T `Vec8` CPU) → `12,401.5 ms` (Metal FP32) → **`5,794.0 ms`** (Metal `4×4` FP16W) — **`12.8×` ускорение (`VC RTF = 0.506`, `2.0× RT`!)**.
    - Full 3-stage E2E `RTF`: `6.937` → **`1.139`** (`6.1×` быстрее); `rms = -20.0 dB`, `p10 = -76.6 dB`, `SNR = 60.4 dB`, `clicks = 0`, Whisper `[hi]` без искажений.
  - **RU Литературный (`7.51s`):**
    - `vc_ms`: `58,863.1 ms` (1T CPU) → `15,260.0 ms` (4T `Vec8` CPU) → `7,316.4 ms` (Metal FP32) → **`3,380.8 ms`** (Metal `4×4` FP16W) — **`17.4×` ускорение (`VC RTF = 0.450`, `2.2× RT`!)**.
    - Full 3-stage E2E `RTF`: `8.345` → **`1.047`** (`8.0×` быстрее); `rms = -20.6 dB`, `p10 = -73.9 dB`, `SNR = 58.6 dB`, `clicks = 0`, Whisper `[ru]` чистый.
- **DST (Rule 8):** `DST: N/A` для `metal_openvoice.zig` (stateless deterministic GPU inference).


## 2026-12-26 — Wave 17: Panini Sanskrit ML Suite (`panini-morph-v1`, `panini-phon-v1`, `panini-ctx-v1`) + `128d` Vector Index + Metal GPU Ragged-Batch Encoder

- **План:** `docs/WAVE17_PLAN.md` (прошёл `Critic R1 → R2 → R3 → R4` на `vedmalex / gemini-helium (thought_level: high)` с чистым `PASS`, `PLAN_GATE APPROVED`).
- **Треки и файлы (0 C/C++, 0 Python, 0 inline `asm`, 0 циклических зависимостей от `ashtadhyaya`):**
  - `W17-A`: `src/core/gguf.zig` (`asF16Ptr`, `get*Opt`, `copyToF32(.q8_0)`, строгий `numElements`/`byteSize`, `openWithOptions(.register_metal = false)` + `ensureMetalRegistered`), `src/core/vector_index.zig` (`128d`/`256d` `MappedVectorIndex`, `parseNpyHeaderAnyDim`, `validateI8Scale` `[1e-6, 16.0]`, `safeThreshI32`, `loadPhonIndexMeta` + `phonetic_{dims}d_fp16.npy`).
  - `W17-B`: `src/core/metal_gguf.zig` (MSL-ядра `gguf_rope_ragged` и `gguf_bidir_attn_ragged`, `ParamPacker.pushU32`, 1-pass `runPaniniEncoderRagged` с checked `std.math.add`/`mul` и `align256` workspace, фикс `isCoveredByRegions` в `acquireWeightBuffer`, устраняющий stale `weight_cache` на незарегистрированных heap-буферах).
  - `W17-C`: `src/models/panini_common.zig` (схема `panini-morph-schema/v1` + `panini-ctx-v1`, `EXPECTED_SCHEMA_SHA256`, безопасное Q8_0 квантование, CPU/GPU ragged-энкодер), `src/models/panini_morph.zig` (`PaniniMorphModel`: `inferSlp1`/`inferIpa`/`inferBatch`, KV-cached beam decoder с `a.order < b.order` + `NaN`-last tie-break, bounded `dec_arena`).
  - `W17-D`: `src/models/panini_phon.zig` (`PaniniPhonModel`: `embedSlp1`/`embedIpa`/`embedBatch`, `128d`/`256d`, `l2NormalizeSafe`), `src/models/panini_ctx.zig` (`PaniniCtxModel`: `rankPosition`/`rankVerse`, `linearExactVec` для `ctx_proj`).
  - `W17-E`: `src/root.zig` (экспорт и `refAllDecls`), `src/main.zig` (CLI `z-infer panini morph|phon|ctx` с `--aligned-ipa-json`, `--allow-cross-modal`, `--max-len 1..63`, `--candidates-json`, 6 CLI unit-тестов).
- **Real-Weights Parity (против 3 чекпоинтов `sanskrit-ml-pipeline` и `ashtadhyaya`):**
  - `panini-morph-v1` (`f16`/`q8_0`, `<mode_ipa>` и `<mode_slp1>` + `--aligned-ipa-json`): `4/4` top-леммы, `16/16` слотов `op_argmax`, CPU vs `ashtadhyaya` **`0.00e+00`**, Metal GPU vs CPU `ref_f32` `op_logits <= 6.18e-3`.
  - `panini-phon-v1` + `phon_index/` (`432 071 × 128` `i8`): CPU vs `ashtadhyaya` **`0.00e+00`** (`5/5` top-хитов), Metal GPU vs CPU `ref_f32` **`cos = 1.000000`** (`max_abs_diff = 2.88e-5..7.49e-5`), fail-closed exit `2` (кросс-модальный) и exit `1` (`--dtype f16` на `i8`-индексе).
  - `panini-ctx-v1` (БГ 2.47 и БГ 1.1): CPU vs `ashtadhyaya` **`0.00e+00`** (`karmaRi → karma` `0.9775`, `te → yusmad` `0.5252`), `Z_INFER_CPU=1 --gpu` vs CPU default **`0.00e+00`**, Metal GPU vs CPU `ref_f32` `max_logit_diff = 1.10e-3`, `max_prob_diff = 1.53e-5`, `best_idx` 100%.
- **Perf Audit (`vedmalex / gemini-4-neon (high)`, Apple M1 `ReleaseFast`, 1 warmup + 5 runs):**
  - `panini-phon-v1` (`Q8_0`): Metal GPU `B=64` **`8.86 ms` (`7,221 слов/с`, 9.67× vs CPU)**, `B=128` **`17.31 ms` (`7,394 слов/с`, 9.88×)**, точка безубыточности **`B* = 2`** (`1.39×`).
  - `panini-morph-v1` (`Q8_0`): CPU `B=1` full (`beam=4`) **`2.24–2.83 ms/слово`** (цель `<= 4.2 ms`), Metal GPU `B=64` encoder **`8.23 ms` (`7,772 слов/с`, 10.67×)**.
  - `panini-ctx-v1` (`Q8_0`): CPU `rankVerse` (11 слов) **`2.25 ms/шлоку`** (`4.48 MiB` RSS).
  - `phon_index/` (`432 071 × 128` `i8`): `searchTopK128` 4T **`1.20 ms/запрос`** (цель `< 2.0 ms`).
  - CPU-only CLI (`z-infer panini phon` без `--gpu`): после фикса `openWithOptions(.register_metal = false)` — `< 10 ms` wall, **`7.53 MiB` Peak RSS / `1.28 MiB` Peak Footprint** (`0 page faults`, 0 eager Metal init).
- **Quality Gates & DA/LV:**
  - `zig build dst`: **4/4 симуляций PASS, 0 violations** (`DST: N/A` для новых stateless-модулей, Rule 8).
  - `zig build test --summary all` (чистый кэш): **`206/207 tests passed (1 skipped), 0 fail`**.
  - `zig build -Doptimize=ReleaseFast` & `zig build release`: **exit 0** (0 предупреждений, 0 утечек путей build-машины).
  - `DA_VERIFY R1` (`vedmalex / gemini-helium (high)`): `0 CRITICAL / 0 HIGH`, `1 MEDIUM` + `3 LOW` → все исправлены → **`DA_VERIFY R2`: `PASS` (0 открытых замечаний)**. Риски `W17-R1..W17-R5` закрыты в `RISK_REGISTER.md`.

## 2026-12-27 — Wave 19: Native Pure-Zig `Qwen3-TTS-12Hz` (`0.6B` & `1.7B`) Inference Engine (Metal GPU + Portable `@Vector` CPU, `B=1` & `B=1..8` Continuous Batching)

- **План:** `docs/WAVE19_PLAN.md` (прошёл `Critic R1 → R2`, `0 CRITICAL / 0 HIGH / 0 MEDIUM`, `PLAN_GATE APPROVED`).
- **Треки и файлы (0 C/C++, 0 Python в рантайме, 0 inline `asm`):**
  - `W19-A1`: `src/core/gguf.zig` (`BlockQ4_0`, `copyToF32` для `q4_0`/`q5_0`, unaligned-safe `string_array`/`u32_array` метаданные), `src/core/kernels.zig` (`@Vector` `dotQ4_0`/`matvecQ4_0`/`matMulQ4_0`), `src/core/conformer.zig` & `src/core/causal_lm.zig` (`.q4_0`), `src/core/metal_gguf.zig` (`WeightKind.q4_0`, `gguf_q4_0_gemm_sg`/`matvec`, register-reuse `gguf_q{4,5,8}_0_matvec_b` для `B=1..8`, потокобезопасный `pub` Metal bridge + non-macOS `MetalGgufStub`).
  - `W19-A2`: `scripts/export_qwen3_tts_gguf.py` (GGUF v3 `schema_version=2` для `0.6B`/`1.7B`, `--quant q8_0|q5_0|q4_0`, гибридный `--cp-quant`, предвычисленные RVQ-кодбуки и `SnakeBeta`, `F16` 12 Hz декодер).
  - `W19-B`: `src/core/hf_tokenizer.zig` (`initFromGguf` + NFC-нормализация для `ӣ`/`х̣`), `src/models/qwen3_codec_12hz.zig` (`Qwen3Codec12Hz`, `1920` samples/frame, `chunked_decode`), `src/core/metal_qwen3_codec.zig` (1-command-buffer `simdgroup_matrix` + fused `SnakeBeta` на Metal GPU, `96%` пика M1 GEMM).
  - `W19-C`: `src/core/metal_qwen3_tts.zig` (единый `MTLCommandBuffer` на `28L Talker + 15× 5L CodePredictor + GPU sampling`, `F16` KV-кэш, fused `QKV`/`Gate+Up+SwiGLU`/`O+Down residual`, `BM=8×BN=64` `simdgroup_half8x8` MMA, `0.6B` & `1.7B`), `src/models/qwen3_tts.zig` (`BatchSlotScheduler` continuous batching, CPU fallback с `0` Metal-вызовов), `src/dst/qwen3_batch_sim.zig` (multi-seed DST, `120 seeds`, `0 violations`).
  - `W19-D`: `src/root.zig`, `build.zig`, `src/main.zig` (`z-infer tts --arch qwen3_tts` / авто-детект GGUF с обходом `sanitizeTtsText` для сохранения `+` ударений и `[emotion]`, флаги `--speaker`, `--lang`, `--batch`, `--batch-size`, `--gpu`, `--temp`, `--top-k`, `--top-p`, `--rep-penalty`, `--seed`, `--max-tokens`, `--max-seq`, `--stream`).
- **Real-Weights Parity (`qwen3_tts_06b_owner_2stage_v2` vs PyTorch `BF16`):**
  - BPE (`hf_tokenizer.initFromGguf`): **6/6** золотых RU+SA промптов — **100% совпадение token IDs (`0` расхождений)**.
  - `12 Hz Decoder`: CPU vs PyTorch **`cos = 1.000000`** (`max_diff = 4.10e-4`), Metal GPU vs PyTorch **`cos = 1.000000`** (`max_diff = 5.07e-4`).
  - `Talker + 15× CodePredictor` (`Q8_0`): `prefill cos = 0.999998`, Talker `logits_step0 cos = 0.999959` (`argmax = 1221`), все 15 подшагов CP `min_cos = 0.999928` (`15/15` greedy match); `Q5_0` vs `Q8_0`: `cos = 0.996325` (`argmax = 1221`); `B=8 == B=1` побитово.
- **Benchmarks (`docs/WAVE19_BENCH.md`, Apple M1 `ReleaseFast`, AC Power, `Peak RSS ~265 MB`):**
  - `Q8_0`: `B=1` **`1.25× RT`**, `B=8` **`4.59× RT`** (`110.2 с` за `24.0 с`).
  - `Q5_0`: `B=1` **`1.64× RT`**, `B=8` **`5.09× RT`** (`119.5 с` за `23.5 с`).
  - **Hybrid `Q5_0 + CP Q4_0`:** `B=1` **`1.68× RT`**, `B=8` **`5.12× RT`** (`114.2 с` за `22.3 с`, **12.2× быстрее Colab L4**, чистая дикция подтверждена прослушиванием).
  - Чистый `Q4_0` на 28L Talker `0.6B` отклонён по качеству (`cos = 0.944`, артефакты дикции).
- **Quality Gates:**
  - `zig build test --summary all`: **`220/221 tests passed (1 skipped), 0 fail`**.
  - `zig build dst`: **5/5 симуляций PASS, 0 violations** (включая `qwen3_batch_sim`: `120 seeds, 0 violations`).
  - `zig build -Dtarget=x86_64-linux`, `zig build -Doptimize=ReleaseFast`, `zig build release` (`PATH_CHECK: CLEAN`): **exit 0**.


## 2026-12-27 — Wave 20: Native `Phoneme CTC v2` (`25 Hz`) + `Qwen3-ASR` (`mahanidhi`) GGUF Export & Local Eval
- **Треки / файлы:**
  - `W20-A`: `scripts/export_qwen3_asr_gguf.py` — zero-torch GGUF v3 экспортёр для `Qwen3-ASR` (`0.6B`/`1.7B`, `Q5_0`/`Q8_0`/`F16`). Экспортированы изолированные чекпоинты `models/qwen3_asr_06b_mahanidhi_q5.gguf` (`555.2 MB`, val WER `47.34% → 24.66%`) и `models/qwen3_asr_17b_mahanidhi_q5.gguf` (`1419.0 MB`, val WER `43.09% → 23.01%`).
  - `W20-B`: `src/models/phoneme_ctc.zig` — pure-Zig `PhonemeCtcHead` (v1 `12.5 Hz` и v2 `25 Hz` с `2×` `ConvTranspose1d` + residual `Conv1d`), pre-transposed weight layout + `2× @Vector(8, f32)` FMA, `ctcGreedyDecode` (40 мс таймкоды) и `editAlignment` (PER + `sub`/`del`/`ins`).
  - `W20-C`: `src/root.zig`, `src/main.zig` — CLI `z-infer phoneme --model <gguf> --head <safetensors> --audio <wav> [--json]`. Локальный прогон на M1 по лекции Маханидхи Свами подтвердил `3.7× RT` (включая загрузку модели) и детекцию `svoːoːmɐnɪroːaːnɪ` (*Svamini Radharani*) там, где ASR пропустил слово.
- **Quality Gates:**
  - `zig build test --summary all` — **221/222 passed (1 skipped, 0 fail)**.
  - `zig build dst` — **5/5 PASS, 0 violations**.
  - `zig build -Doptimize=ReleaseFast` — **exit 0**.
- **Temp:** `$TMPDIR/z_infer_target/w20_eval` очищен.

## 2026-12-29 — Wave 24: `libz_infer.dylib` C-ABI + интеграция в `giga-pisar` (arm64)

- **План:** `docs/WAVE24_PLAN.md` (утверждён на `PLAN_GATE`).
- **Трек W24-A (`z-infer`):**
  - `include/z_infer.h`, `src/c_api.zig`, `build.zig` — стабильный C-ABI (`Z_INFER_ABI_VERSION = 1`: `z_infer_abi_version`, `z_infer_stt_open`, `z_infer_stt_model_arch`, `z_infer_stt_transcribe_f32`, `z_infer_stt_close`, `z_infer_string_free`) с автоопределением всех 4 STT-архитектур (`gigaam`, `qwen3_asr`, `cohere_v2`, `whisper`) и потокобезопасностью через `SpinFutexLock`.
  - Проверки: `zig build test -Dtest-filter=c_api` (exit 0), `zig build -Doptimize=ReleaseFast` → `zig-out/lib/libz_infer.dylib` (1.1 MB), `nm -gU` подтвердил экспорт всех 6 `z_infer_*` символов.
- **Трек W24-B (`/Users/vedmalex/work/giga-pisar`):**
  - `swift/ZInferBackend.swift`, `swift/bridge.h`, `main.swift`, `swift/SettingsPages.swift`, `build.sh` — добавлены бэкенды `z-infer (C-ABI)` (по умолчанию), `z-infer (HTTP)` (`POST /v1/audio/transcriptions`) и `ONNX (GigaAM)`, выбор папки и всех найденных STT-моделей, удержание модели в памяти по умолчанию (`unloadModel == false`).
  - Сборка: `./build.sh` (arm64) → `/Applications/Giga Pisar.app` (104M), `otool -L` подтвердил `@rpath/libz_infer.dylib`.
