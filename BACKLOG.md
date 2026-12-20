# BACKLOG — z-infer

Потребители: `ashtadhyaya`, `bs-search`, `audiobook-studio`, `audio_transcript_check`.

## Wave 1 (P0) — Ядро + EmbeddingGemma
- [x] `src/core/gguf.zig` — zero-copy `mmap` GGUF v3
- [x] `src/core/tokenizer.zig` — SentencePiece BPE + `<0xXX>` byte fallback
- [x] `src/core/kernels.zig` — persistent spin-futex `ThreadPool`, `@Vector(32, i8)` `sdot.4s` (0 stack spills), `4×4 PackedAct4` GEMM, branchless `geluTanh4`, RMSNorm, NEOX RoPE
- [x] `src/core/vector_index.zig` — pure-Zig `mmap` `.npy` + SIMD `f16` (`3.3 мс`) и `int8` (`1.7 мс`, глобальный `scale = 0.25`) + `O(K log N)` `ids.jsonl` bsearch
- [x] `src/models/embeddinggemma.zig` — EmbeddingGemma-300M Q8_0 (24 слоя, GQA 3:1, 5:1 SWA/Global, mean pooling, `dense_2`/`dense_3`, `768d` + `256d` Matryoshka)
- [x] `build.zig` + `build.zig.zon` — экспорт модуля `@import("z_infer")` + standalone CLI (`z-infer embed`, `z-infer search`)
- [x] Тесты и сборка (`zig build test`, `zig build release`, `ReleaseFast`)

## Wave 2 (P1) — Audio + VAD + Diarization
- [ ] `src/core/audio.zig` — WAV/PCM декодер + STFT + Mel filterbank
- [ ] `src/models/silero_vad.zig` — Silero VAD (pure-Zig, parity-тест)
- [ ] `src/models/nemotron_diarization.zig` — Nemotron-3-Diarization Q8_0 GGUF (parity-тест)
- [ ] CLI: `z-infer vad`, `z-infer diarize`

## Wave 3 (P1) — Q5_0 + Whisper
- [ ] `Q5_0` SIMD-ядро в `src/core/kernels.zig`
- [ ] `src/models/whisper.zig` — `whisper-large-v3-turbo-q5_0` (parity-тест)
- [ ] CLI: `z-infer stt`

## Wave 4 (P2) — Qwen3-ASR + Qwen3-TTS
- [ ] `src/models/qwen3_asr.zig` — `Qwen3-ASR-0.6B-8bit` (основная STT-модель `audiobook-studio`, замена Python+MLX с 17с холодным стартом)
- [ ] `src/models/qwen3_tts.zig` — `Qwen3-TTS-0.6B`
