# Wave 8 Plan — Auto-Detect Metal GPU (`metal_gguf.zig`) для всех STT & Diarization моделей

> **Статус:** ACTIVE (одобрено владельцем: «сразу сделаем оптимизацию для gpu с автодетектом»)  
> **Принцип:** 100% pure-Zig (ObjC runtime Metal API на macOS `arm64`, 0 C/C++), автоматическое включение GPU на Apple Silicon с бесшовным fallback на CPU при `--cpu` или на не-macOS платформах.

## 1. Архитектура (без конфликтов с `src/core/metal.zig`)
- Новый модуль **`src/core/metal_gguf.zig`**:
  - `MetalGguf.tryInit(allocator) ?*MetalGguf` — автодетект Apple Silicon Metal GPU (на non-macOS возвращает `null`, при `Z_INFER_CPU=1` возвращает `null`).
  - Zero-copy Unified Memory (`newBufferWithBytesNoCopy` / shared buffers) для `mmap` GGUF/GGML весов.
  - 3 универсальных MSL-шейдера (поддерживают `n_tokens == 1` matvec и `n_tokens > 1` batched matmul + optional bias):
    1. `gguf_q8_0_matmul` (`BlockQ8_0`: 34 байта = `f16 scale + 32 × i8`)
    2. `gguf_q5_0_matmul` (`BlockQ5_0`: 22 байта = `f16 scale + 4 × u8 qh + 16 × u8 qs`)
    3. `gguf_f16_matmul` + `gguf_f32_matmul`
  - Parity unit-тесты против CPU `kernels.zig` (`max_abs_err < 1e-3`, `cos >= 0.99999`).

## 2. Подключение (по приоритету)
1. **`src/core/conformer.zig` (`WeightMatrix.matMul`):** автоматически использует `MetalGguf` при `rows * cols >= 65536` → **сразу ускоряет `cohere-transcribe-2.0`, `qwen3-asr` encoder и `gigaam`**!
2. **`src/core/causal_lm.zig`:** GPU matvec/matmul для **`qwen3-asr` decoder**.
3. **`src/models/whisper.zig` + `src/models/nemotron_diarization.zig`:** GPU matmul в `WeightMatrix` / `linearForward`.

## 3. Quality Gates
- `zig build test` (включая GPU-vs-CPU parity тесты в `metal_gguf.zig`) — 0 fail.
- `zig build -Doptimize=ReleaseFast` — замер ускорения на 20s фрагменте `cohere-transcribe-2.0-Q8_0.gguf` (было 21 s на CPU) + проверка идентичности текста.
