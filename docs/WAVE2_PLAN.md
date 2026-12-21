# Wave 2 Plan — Model Manager, Audio DSP, and Silero VAD (Rev 2 — Post-Critic R1)

```yaml
workflow_state:
  workflow: wave-coding
  wave: W2
  phase: CLOSED
  plan_gate: APPROVED
  critic_r1: ADDRESSED (FAIL -> Rev 2 fixes H1-H7, M1-M8, L1-L5)
  da_verify: CLOSED_R2 (c22cf98 — all R1 items M1-M4/L1-L2 verified resolved, 0 regressions)
  dev_model: vedmalex/gemini-4-neon
  critic_model: pi/openrouter/~deepseek/deepseek-flash-latest (thinking=high)
```

## 1. Цель и контекст

Подготовить фундамент для аудио-стека `z-infer` (потребители: `audiobook-studio`, `audio_transcript_check`, `ashtadhyaya`, `bs-search`):
1. **Model Manager (`src/core/model_manager.zig` + `src/dst/model_manager_sim.zig`)** — потокобезопасный менеджер жизненного цикла моделей (`register`, `acquire`, `release`, `unload`, LRU/TTL-выгрузка по бюджету памяти) с single-flight загрузкой **вне лока** (spin-then-futex) и детерминированным DST-харнессом.
2. **Audio DSP (`src/core/audio.zig`)** — pure-Zig WAV/PCM декодер (`PCM 16/24-bit`, `IEEE float 32-bit`, `WAVE_FORMAT_EXTENSIBLE`), ресемплер 16 kHz, radix-2 + mixed-radix (`400 = 2⁴·5²`) RFFT, STFT и Log-Mel filterbank с точным NeMo 128-mel пресетом (`fb_source = .computed | .from_tensor`) и Whisper `n_fft=400` пресетом.
3. **Silero VAD v6.2.0 (`src/models/silero_vad.zig`) + CLI `z-infer vad`** — pure-Zig инференс Silero VAD v6.2.0 с прямым чтением локального legacy-GGML формата (`/Users/vedmalex/work/AI/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin`, 885 KB), потоковой обработкой чанков и гистерезисной сегментацией речи.

> **Примечание по скоупу:** `Nemotron-3-Diarization` (Sortformer Conformer+Transformer) вынесен в **Wave 2b**; `src/core/audio.zig` в Wave 2 уже реализует точный NeMo 128-mel препроцессор из `diarize_max_engine.py`.

## 2. Треки, зависимости и Exclusive File Locks (H1)

Граф зависимостей:
- `W2-A` (`model_manager` + DST) — независим.
- `W2-B` (`audio.zig`) — независим.
- `W2-C` (`silero_vad.zig`) — зависит от `W2-B` (чтение WAV/PCM для CLI и общие примитивы; собственный STFT-базис из весов Silero).
- `Coord` — интеграция `src/root.zig`, `src/main.zig`, `build.zig`, фикс `TensorView.byteSize` (`!usize` + `error.UnsupportedDtype`) в `src/core/gguf.zig` (M8), `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md`.

| Трек | Зона ответственности | Exclusive File Locks | Temp Dir (Rule 7) |
|---|---|---|---|
| **W2-A** | Model Manager + DST-харнесс | `src/core/model_manager.zig`, `src/dst/model_manager_sim.zig` | `$TMPDIR/z_infer_target/w2-a` |
| **W2-B** | Audio DSP (WAV, RFFT, STFT, Mel) | `src/core/audio.zig` | `$TMPDIR/z_infer_target/w2-b` |
| **W2-C** | Silero VAD v6.2.0 (legacy GGML) + streaming | `src/models/silero_vad.zig` | `$TMPDIR/z_infer_target/w2-c` |
| **Coord** | GGUF `byteSize` fix, интеграция, CLI, `build.zig`, журналы | `src/core/gguf.zig`, `src/root.zig`, `src/main.zig`, `build.zig`, `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `$TMPDIR/z_infer_target/w2-int` |

## 3. Архитектурные контракты

### 3.1. `src/core/model_manager.zig` + `src/dst/model_manager_sim.zig` (W2-A — H6, H7, M1–M4)
- **Конфигурация и типы:**
  - `ModelKind = enum { embedding, vad, diarization, stt, tts }`
  - `ModelSpec = struct { id: []const u8, kind: ModelKind, path: []const u8, estimated_bytes: usize }` (ID и path интернируются/копируются внутри менеджера при `register`).
  - `EntryState = enum { absent, loading, ready, failed }`
  - `LoadedHandle = struct { ptr: *anyopaque, bytes: usize, deinit_fn: *const fn (*anyopaque, Allocator) void }`
  - `LoaderFn = *const fn (ctx: *anyopaque, allocator: Allocator, spec: ModelSpec) anyerror!LoadedHandle`
  - `ClockFn = *const fn (ctx: *anyopaque) u64` (монотонные наносекунды, `u64` исключает отрицательный возраст).
  - `ManagerConfig = struct { memory_budget_bytes: usize, ttl_ns: u64 = 0, clock: ClockFn, clock_ctx: *anyopaque, loader: LoaderFn, loader_ctx: *anyopaque }`.
  - `Lease = struct { slot: u32, generation: u32, ptr: *anyopaque, manager: *ModelManager, released: bool = false }`:
    - `release(self: *Lease) void` — идемпотентна (`if (self.released) return;`), обновляет `last_used_ns = clock()` и запускает оппортунистическую очистку TTL.
- **Синхронизация и Single-Flight (H7):**
  - Вместо чистого spinlock поверх `LoaderFn`: внутренняя блокировка — spin-then-futex (`std.atomic.Value(u32)` + `std.Io.futexWaitUncancelable` / `futexWake`, как в `src/core/kernels.zig`) для защиты метаданных, **пользовательский `LoaderFn` и `deinit_fn` всегда вызываются ВНЕ лока**.
  - При `acquire(id)`: если слот в `.absent`/`.failed` → переводит в `.loading`, отпускает лок, вызывает `loader`, снова берёт лок, переводит в `.ready` (или `.failed` при ошибке без остаточного `.loading` и без изменения `resident_bytes`), будит ожидающих. Если другой поток видит `.loading` → ждёт завершения (single-flight, нет двойной загрузки).
- **Ошибки и инварианты (M1–M4):**
  - `error.{ DuplicateModel, UnknownModel, MemoryBudgetExceeded, LeaseOutstanding, LeakedLeases }`.
  - `register` на существующий `id` → `error.DuplicateModel`.
  - `unload(id)` при `refcount > 0` → `error.LeaseOutstanding`.
  - `deinit()` возвращает `error.LeakedLeases` (работает в `ReleaseFast`, не исчезает как `debug.assert`), при 0 активных аренд чисто выгружает все резидентные модели.
  - Оппортунистический `evictExpired()` вызывается в `acquire` и `release`, плюс доступен явно.
- **Детерминированный DST (`src/dst/model_manager_sim.zig`, H6):**
  - Однопоточный lock-step детерминированный планировщик с N=16 виртуальными акторами, каждый со своим `std.Random.DefaultPrng` от `(seed, actor_id)`, виртуальными часами (`SimClock`), и fault-injecting `SimLoader` (`error.OutOfMemory`, `error.FileNotFound`).
  - Проверка всех инвариантов **на каждом шаге**: (1) `resident_bytes` idle-моделей не превышает бюджет после eviction, (2) активная аренда (`refcount > 0`) никогда не выгружается, (3) после fault нет `.loading` residue, (4) пошаговая детерминированность при повторе того же `seed`, (5) 0 утечек (`std.testing.allocator`).
  - В `zig build test` — smoke-прогон (5 seeds × 300 шагов); отдельный шаг `zig build dst` — расширенный прогон (50 seeds × 1000 шагов, поддержка `DST_SEED`).

### 3.2. `src/core/audio.zig` (W2-B — H4, H5, M5, L1)
- **WAV декодер:** RIFF/WAVE с произвольным порядком чанков (`fmt `, `data`, пропуск `LIST`/`JUNK`/`fact`), поддержка `PCM 16-bit`, `PCM 24-bit`, `IEEE float 32-bit`, `WAVE_FORMAT_EXTENSIBLE (0xFFFE)`, строгая валидация границ (`error.{ NotRiffWave, UnsupportedFormat, TruncatedData }`), сведение стерео→моно через среднее каналов `(L + R) * 0.5`.
- **Ресемплер:** линейная интерполяция с простым FIR low-pass антиалиасингом при даунсемплинге → 16 kHz (покрыт юнит-тестами на синусоидах 8/22.05/44.1/48 kHz).
- **RFFT:**
  - Radix-2 Cooley-Tukey для степеней двойки (`n_fft = 512`, `1024`).
  - Точный mixed-radix DFT (`400 = 16 × 25`) для `n_fft = 400` (Whisper/Qwen3-ASR — без искажающего zero-padding до 512, H5).
- **Log-Mel (`MelConfig`):**
  - Поля: `sample_rate`, `n_fft`, `win_len`, `hop_len`, `n_mels`, `preemph: f32`, `pad_mode: enum { center_zero, none }`, `spectrum: enum { power, magnitude }`, `log_guard: f32`, `fb_source: union(enum) { computed_slaney, computed_htk, external: []const f32 }`.
  - `MelConfig.nemo128(external_fb)`: точное соответствие `diarize_max_engine.py:143-195` — preemph `y[0]=x[0], y[t]=x[t]-0.97*x[t-1]`, center zero-pad `256` с обеих сторон, `n_frames = 1 + (len + 512 - 512) / 160`, periodic Hann(401)[0..400] центрированное в `512` (`left=56`), `|X|²`, умножение на `fb`, `ln(mel + 5.960464477539063e-8)`, без per-feature нормализации.
  - `MelConfig.whisper80()` / `MelConfig.whisper128()`: `n_fft=400`, `hop=160`, Slaney mel scale.

### 3.3. `src/models/silero_vad.zig` + CLI `z-infer vad` (W2-C — H2, H3, M6, L3, L4)
- **Формат весов (H2):** прямой pure-Zig парсер **legacy GGML Silero VAD v6.2.0** (magic `0x67676d6c` `"lmgg"`, заголовок v6.2.0: `window=512`, `context=64`, 4 encoder layers `in=[129,128,64,64]`, `out=[128,64,64,128]`, `k=3`, `LSTM(128)`, `final 128→1`, f16 conv / f32 LSTM).
- **Архитектура (H3):**
  1. Контекстный буфер 64 семпла + 512 семплов входа = 576 семплов.
  2. STFT через `forward_basis_buffer` (Conv1d stride 128, reflection pad 64) → magnitude `sqrt(re² + im²)` → `129 × T`.
  3. 4 слоя `reparam_conv` (Conv1d k=3, stride `[1, 2, 2, 1]`, pad 1 + ReLU).
  4. `LSTM(128)` (PyTorch gate order `i, f, g, o`, `bias_ih + bias_hh`, stateful `h[128], c[128]`).
  5. `final_conv` (`128→1`, ReLU + linear + `sigmoid`) → вероятность речи `p ∈ [0, 1]`.
- **Потоковое API и сегментация (M6):**
  - `SileroVad.initFromGgml(allocator, io, path)` + `resetState()` + `processChunk(pcm_512: *const [512]f32) f32`.
  - `Segmenter` (streaming state machine): `VadOptions { threshold: f32 = 0.5, neg_threshold: f32 = 0.35, min_speech_ms: u32 = 250, min_silence_ms: u32 = 100, speech_pad_ms: u32 = 30, max_speech_ms: u32 = 0 }` + `detectSegments(allocator, pcm_16k, opts)`.
- **CLI `z-infer vad` (L3):**
  - `z-infer vad --model <ggml.bin> --audio <wav> [--threshold 0.5] [--min-speech-ms 250] [--min-silence-ms 100]`
  - `stdout`: JSONL `{"start_ms":..., "end_ms":..., "start_sample":..., "end_sample":...}` (exit 0); `stderr`: ошибки (exit 2 — аргументы, exit 1 — runtime).

## 4. Критерии приёмки и Quality Gates

1. `zig build test --summary all` — 0 fail (включая `model_manager_sim` smoke DST, `audio` WAV/RFFT-512/RFFT-400/Mel тесты, `silero_vad` unit + real-weights тест на `/Users/vedmalex/work/AI/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin`).
2. `zig build dst` — 50 seeds × 1000 шагов, 0 violations.
3. `zig build release` — exit 0, 0 утечек путей `/Users/`, `/tmp/`, `/home/`.
4. `zig build -Doptimize=ReleaseFast` — exit 0, 0 предупреждений.
5. **0 C/C++, 0 Python, 0 inline `asm`** в `src/`.
6. **Безусловный Parity Gate (L4):**
   - `silero_vad.zig` проверяется на реальном локальном файле `for-tests-silero-v6.2.0-ggml.bin` (тишина → `p < 0.05`, речь → `p > 0.5`, совпадение сегментов с `whisper.cpp` / референсом).
   - `audio.zig` проверяется на точных аналитических и эталонных тестах (RFFT-512, RFFT-400, NeMo 128-mel).
7. **DA_VERIFY:** независимый аудит `pi / openrouter/~deepseek/deepseek-flash-latest (thinking=high)` против `HEAD` → чистый `PASS`.
