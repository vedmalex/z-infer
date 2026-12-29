# BACKLOG — z-infer

## Потребители и карта экосистемы
- **`/Users/vedmalex/work/ashtadhyaya`** — санскритский движок на Zig (`EmbeddingGemma-300M` + `int8`/`f16` векторный индекс `/Users/vedmalex/work/unified-sans-dict/semantic_index/`).
- **`/Users/vedmalex/work/bs-search`** — семантический поиск (`EmbeddingGemma-300M`, модели в `/Users/vedmalex/work/bs-search/models/`).
- **`/Users/vedmalex/work/audiobook-studio`** — STT/TTS/Diarization студия (замена Python+MLX):
  - STT: `Qwen3-ASR-0.6B-8bit` (основная), `Qwen3-ASR-1.7B-8bit`, `whisper-large-v3-turbo-q5_0`, `whisper-large-v3-q5_0`, `cohere-transcribe-2.0` / `nano`.
  - VAD / Diarization: `Silero VAD`, `Nemotron-3-Diarization Q8_0 GGUF`.
  - TTS: `Higgs TTS 3 4B` (8/6/4 bit), `Qwen3-TTS-12Hz-0.6B` / `1.7B`.
- **`/Users/vedmalex/work/audio_transcript_check`** — проверка и обработка аудиотранскриптов (STT/диаризация/TTS).

## Архитектурные требования
- **Форматы весов:** открытые `GGUF` / `safetensors` с HuggingFace (MLX — не ограничение).
- **Model Manager (`src/core/model_manager.zig`):** реестр/каталог моделей с явным жизненным циклом (`load` / `unload` / `mmap` / LRU или TTL-выгрузка) — в RAM/VRAM загружаются только нужные прямо сейчас веса, память чисто освобождается при переключении.

## Wave 1 (P0) — Ядро + EmbeddingGemma
- [x] `src/core/gguf.zig` — zero-copy `mmap` GGUF v3
- [x] `src/core/tokenizer.zig` — SentencePiece BPE + `<0xXX>` byte fallback
- [x] `src/core/kernels.zig` — persistent spin-futex `ThreadPool`, `@Vector(32, i8)` `sdot.4s` (0 stack spills), `4×4 PackedAct4` GEMM, branchless `geluTanh4`, RMSNorm, NEOX RoPE
- [x] `src/core/vector_index.zig` — pure-Zig `mmap` `.npy` + SIMD `f16` (`3.3 мс`) и `int8` (`1.7 мс`, глобальный `scale = 0.25`) + `O(K log N)` `ids.jsonl` bsearch
- [x] `src/models/embeddinggemma.zig` — EmbeddingGemma-300M Q8_0 (24 слоя, GQA 3:1, 5:1 SWA/Global, mean pooling, `dense_2`/`dense_3`, `768d` + `256d` Matryoshka)
- [x] `build.zig` + `build.zig.zon` — экспорт модуля `@import("z_infer")` + standalone CLI (`z-infer embed`, `z-infer search`)
- [x] Тесты и сборка (`zig build test`, `zig build release`, `ReleaseFast`)

## Wave 2 (P1) — Model Manager + Audio + VAD + Diarization
- [x] `src/core/model_manager.zig` + `src/dst/model_manager_sim.zig` — реестр моделей, `load` / `unload` / `mmap`, LRU/TTL-выгрузка, single-flight и DST
- [x] `src/core/audio.zig` — WAV/PCM декодер + ресемплер 16 kHz + RFFT-512/400 + NeMo 128-mel / Whisper Mel filterbank
- [x] `src/models/silero_vad.zig` + CLI `z-infer vad` — Silero VAD v6.2.0 (pure-Zig legacy GGML, тест на реальных весах)
- [x] **Wave 2b:** `src/models/nemotron_diarization.zig` + `src/dst/aosc_sim.zig` + CLI `z-infer diarize` — Nemotron-3-Diarization Q8_0 GGUF (`GenericGguf`, SIMD LN/GELU/softmax/sigmoid, AOSC bit-exact; real-weights parity pending `R-006`)

## Wave 3 (P1) — Q5_0 + Whisper
- [x] `Q5_0` / `F16` SIMD-ядра (`unpackQ5_0ToI8`, `matMulQ5_0Packed4Range` `sdot.4s`, `matVecQ5_0Q8_0Range`) в `src/core/kernels.zig`
- [x] `src/models/whisper.zig` — `whisper-large-v3-turbo-q5_0` (100% посимвольный паритет на `jfk.wav`, `20.8 s` на M1 CPU)
- [x] CLI: `z-infer stt`

## Wave 4 (P2) — Shared Conformer+RNN-T (GigaAM v4 / Cohere 2 / Parakeet) + Qwen3-ASR + Higgs Audio v3
> **Источник готовых GGUF-весов и архитектурный ориентир:** [`handy-computer/transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) (`huggingface.co/handy-computer` — численно верифицированные GGUF для всех семейств ниже).
- [x] **Общий Conformer/FastConformer + RNN-T/TDT/CTC блок (`src/core/conformer.zig`):** переиспользуемая база для `GigaAM v4 E2E-RNN-T`, `Cohere Transcribe 2.0 / nano`, `Parakeet`, `Canary`, `Nemotron 3.5 ASR`
- [x] `src/models/gigaam.zig` — **`GigaAM v4 E2E-RNN-T`** (`gigaam-v4-e2e-rnnt`, `gigaam-v3-e2e-rnnt`, `gigaam-v3-ctc` + token timestamps + auto-detect в `z-infer stt`; real-weights parity pending `R-008`)
- [x] `src/models/cohere_transcribe.zig` — `Cohere Transcribe 2.0` / `2.0-nano` (DW-sep Conv2d + RMSNorm/SwiGLU Conformer + GQA Cross-Attn KV-Cache + auto-detect в `z-infer stt`; real-weights parity & word timestamps pending `R-010`)
- [x] `src/core/causal_lm.zig` + `src/models/qwen3_asr.zig` — `Qwen3-ASR-0.6B` / `1.7B` (переиспользуемое Qwen3 Causal LM ядро + 3×Conv2d Audio Tower + byte-level BPE для кириллицы + auto-detect в `z-infer stt`; real-weights parity pending `R-009`)
- [x] `src/models/qwen3_tts.zig` — `Qwen3-TTS-12Hz` (`0.6B` / `1.7B`, Talker `causal_lm.zig` + 12 Hz Codec Decoder → 24 kHz WAV; real-weights parity pending `R-012`)
- [x] `src/models/higgs_stt.zig` — `Higgs Audio v3 STT` (`bosonai/higgs-audio-v3-stt`, Whisper-энкодер + `causal_lm.zig` + auto-detect в `z-infer stt`; real-weights parity pending `R-012`)
- [x] `src/models/higgs_tts.zig` — `Higgs TTS 3 4B` (`bosonai/higgs-tts-3-4b`, `causal_lm.zig` + multi-codebook RVQ Decoder → 24 kHz WAV) + CLI `z-infer tts` (real-weights parity pending `R-012`)
- [x] **End-of-Turn / VAD & LangID (из `transcribe.cpp`):**
  - `src/models/smart_turn.zig` — `Smart Turn v3.2` (end-of-turn detection)
  - `src/models/sava.zig` — `SAVA` (streaming 40 ms end-of-turn / voice activation)
  - `src/models/ecapa_langid.zig` — `VoxLingua107 ECAPA-TDNN` (107 languages ID) + CLI `z-infer langid` / `z-infer turn` (real-weights parity pending `R-011`)

## Wave 7 (P1) — `z-infer serve` (OpenAI-совместимый STT/VAD/Diarization HTTP-сервер)
- [ ] `docs/WAVE7_PLAN.md` — Critic R1 учтён, ожидает `PLAN_GATE`
- [ ] W7-E: Whisper timestamp-декодирование (`segments[]` + token-span `words[]`)
- [ ] W7-A: `src/server/chunking.zig` + `src/server/diarize_align.zig` (энергетическая + Silero VAD нарезка, `rechunkSegmentsByWords`, выравнивание спикеров)
- [ ] W7-B: `src/core/sync.zig` + `src/server/multipart.zig` + `src/server/jobs.zig` + `src/dst/jobs_sim.zig` (streaming 2 GiB + SHA-256, crash-safe `stt-jobs/v1`, 50-seed DST)
- [ ] W7-C: `src/server/registry.zig` + `src/server/http.zig` + CLI `z-infer serve` + loopback & schema-diff тесты
- [ ] W7-D: интеграция в `audiobook-studio` (`make stt-server`), dual-run, прогон `audio_transcript_check`, затем очистка legacy Python STT-сервера


## Wave 17 (P1) — Panini Sanskrit ML Suite (`panini-morph-v1`, `panini-phon-v1`, `panini-ctx-v1`) + `128d` Vector Index + Metal GPU Ragged-Batch Encoder
- [x] `W17-A`: `src/core/gguf.zig` (`asF16Ptr`, `get*Opt`, `copyToF32(.q8_0)`, строгий `numElements`/`byteSize`, `openWithOptions(.register_metal = false)` + `ensureMetalRegistered()`) + `src/core/vector_index.zig` (`128d`/`256d` `MappedVectorIndex`, `validateI8Scale` `[1e-6, 16.0]`, `safeThreshI32`, `loadPhonIndexMeta` `fp16`/`embed_mode`)
- [x] `W17-B`: `src/core/metal_gguf.zig` (`gguf_rope_ragged`, `gguf_bidir_attn_ragged`, `ParamPacker.pushU32`, 1-pass `runPaniniEncoderRagged`, фикс `isCoveredByRegions` в `acquireWeightBuffer`)
- [x] `W17-C`: `src/models/panini_common.zig` + `src/models/panini_morph.zig` (`PaniniMorphModel` `inferSlp1`/`inferIpa`/`inferBatch`, KV-cached beam decoder, bounded `dec_arena`)
- [x] `W17-D`: `src/models/panini_phon.zig` (`PaniniPhonModel` `128d`/`256d`, `embedBatch`) + `src/models/panini_ctx.zig` (`PaniniCtxModel` `rankPosition`/`rankVerse`)
- [x] `W17-E`: `src/root.zig` + `src/main.zig` (CLI `z-infer panini morph|phon|ctx`, real-weights parity `0.00e+00` CPU vs `ashtadhyaya`, Perf Audit `9.67×–10.67×` Metal GPU batch speedup, `1.20 ms` 4T на `432k × 128` `i8`, `DA_VERIFY R2 PASS`)

## Wave 19 (P1) — Native `Qwen3-TTS-12Hz` (`0.6B` / `1.7B`) Metal GPU + Continuous Batching (`B=1..8`)
- [x] `src/core/gguf.zig` + `src/core/kernels.zig` + `src/core/metal_gguf.zig` (`Q4_0`/`Q5_0`, `simdgroup_half8x8` MMA)
- [x] `src/core/hf_tokenizer.zig` + `src/models/qwen3_codec_12hz.zig` + `src/core/metal_qwen3_codec.zig` (`cos = 1.000000` vs PyTorch)
- [x] `src/core/metal_qwen3_tts.zig` + `src/models/qwen3_tts.zig` + `src/dst/qwen3_batch_sim.zig` (`120 seeds, 0 violations`)
- [x] Продакшн GGUF: `models/qwen3_tts_17b_s2_q5_cp4.gguf` (`2.71×–3.60× RT` на M1 `B=8`) и `qwen3_tts_06b_s2_q5_cp4.gguf` (`5.12× RT`)
- [x] Прототип синхронного дубляжа: `scripts/dub_lecture.py` + `docs/DUBBING_GUIDE.md` (`--speaker`, `--mode mix|track-only|both`)

## Wave 20 (P1) — Phoneme CTC v2 (`25 Hz`) + Нативный `z-infer dub` + Чекпоинт `mahanidhi`
- [x] `src/models/phoneme_ctc.zig` — 68-классовая IPA CTC-голова (`z-infer-phoneme-ctc/v2`, `2× upsampling 25 Hz`, pre-transposed `@Vector(8, f32)` SIMD) поверх `qwen3_asr.zig` + CLI `z-infer phoneme` (`3.7× RT` на M1)
- [x] Персональный ASR-чекпоинт `mahanidhi` (`Qwen3-ASR-0.6B`: `47.34% → 24.66% WER`, `1.7B`: `43.09% → 23.01% WER`) + `scripts/export_qwen3_asr_gguf.py` → `models/qwen3_asr_{06,17}b_mahanidhi_q5.gguf`
- [x] **Wave 20c:** Эвристическое якорное DP-выравнивание слов к 40-мс `PhonemeSpan[]` (`alignWordsToSpans` в `phoneme_ctc.zig`, учёт внутренних пауз и чисел `100%`) + фикс дублирования `parent.ipa` в `diarize_align.zig`
- [ ] Нативный `z-infer dub` / `POST /v1/audio/dub` — синхронный дубляж внутри `z-infer` (`--speaker`, `--mode mix|track-only|both` для YouTube Multi-Language Audio) + голос `mahanidhi_swami` для `Qwen3-TTS-1.7B`

## Wave 21 (P2) — Потоковый синхронный перевод в реальном времени (`cakshu-shabda` ↔ `z-infer serve`)
- [ ] WebSocket-эндпоинт `/v1/stream/translate` в `z-infer serve` (вход: PCM 16 kHz чанки из `/Users/vedmalex/work/cakshu-shabda` → выход: PCM 24 kHz чанки переведённой речи + субтитры с задержкой ~2.5–4 с)
- [ ] Конвейер: `Silero VAD` (нарезка по микропаузам 2–4 с) → `Qwen3-ASR` (включая чекпоинт `mahanidhi`) → контекстный перевод фразы → `Qwen3-TTS --stream` (80–160 мс чанки)
- [ ] Выбор голоса для каждого лектора (`owner_vedmalex`, `mahanidhi_swami`, ...) и режим вывода: наложение на приглушённый оригинал (`mix`) или чистая отдельная дорожка (`track-only`, в т.ч. для YouTube Multi-Language Audio)

## Wave 22 (P1) — Google Gemma 4 (`E2B` / `E4B`) + `FunctionGemma 270M` + 1-Pass Metal GPU Decode
- [x] `scripts/export_gemma4_gguf.py` — конвертер HF safetensors → GGUF v3 (`q5_mix`: `embed_tokens=Q8_0`, 2D=`Q5_0`, `PLE=Q4_0`, 1D=`F32`, докачка `--http1.1 -C -`, модульные флаги `--text-only`/`--no-audio`/`--no-vision`)
- [x] `src/core/gemma_tokenizer.zig` — SentencePiece-BPE (`▁`, `<0xXX>`, спецтокены, streaming `decodeToken`, chat template)
- [x] `src/models/gemma4.zig` + `src/core/metal_gguf.zig` (`runGemma4DecodeStep`, `gguf_geglu_inplace`, `gguf_gemma4_qkv_rope_kv`, `gguf_gemma4_decode_attn`) + `src/core/gguf.zig` (0D-скаляры)
- [x] CLI `z-infer models`, `z-infer complete`, `z-infer chat`
- [x] Готовые GGUF (`models/` + Google Drive `Мой диск/z-infer-models/`): `gemma4_e4b_it_q5mix.gguf` (5.47 GB), `gemma4_e2b_it_q5mix.gguf` (3.45 GB), `functiongemma_270m_it_q5mix.gguf` (0.20 GB)

## Wave 23 (P1) — `EmbeddingGemma 2` + `Typed Decision` + OpenAI HTTP API (`z-infer serve`)
- [x] `src/models/embeddinggemma2.zig` — `EmbeddingGemma2Model` (bidirectional Gemma 4 encoder, Matryoshka `768/512/256/128d`) + `TypedDecisionModel` (`choice` / `bool` / `score`)
- [x] CLI `z-infer embed2`, `z-infer decide` + авто-детект в `z-infer models`
- [x] `src/server/http.zig` — OpenAI-совместимые эндпоинты `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/decide`
- [x] Готовые GGUF (`models/` + Google Drive): `embeddinggemma2_q5mix.gguf` (0.58 GB), `embeddinggemma2_typed_decision_q5mix.gguf` (0.20 GB)
- [x] Документация: `README.md` (для человека) и `docs/AGENT_GUIDE.md` (для ИИ-агентов)
