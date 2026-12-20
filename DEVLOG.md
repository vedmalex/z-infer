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
