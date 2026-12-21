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
