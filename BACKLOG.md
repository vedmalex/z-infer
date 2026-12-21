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
- [ ] `Q5_0` SIMD-ядро в `src/core/kernels.zig`
- [ ] `src/models/whisper.zig` — `whisper-large-v3-turbo-q5_0` (parity-тест)
- [ ] CLI: `z-infer stt`

## Wave 4 (P2) — Qwen3-ASR + Qwen3-TTS + Higgs Audio v3 (STT & TTS)
- [ ] `src/models/qwen3_asr.zig` — `Qwen3-ASR-0.6B-8bit` (основная STT-модель `audiobook-studio`, замена Python+MLX с 17с холодным стартом)
- [ ] `src/models/qwen3_tts.zig` — `Qwen3-TTS-0.6B`
- [ ] `src/models/higgs_stt.zig` — `Higgs Audio v3 STT` (`bosonai/higgs-audio-v3-stt`, переиспользует Whisper-энкодер из Wave 3)
- [ ] `src/models/higgs_tts.zig` — `Higgs TTS 3 4B` (`bosonai/higgs-tts-3-4b`, 8/6/4 bit) + CLI `z-infer tts`
