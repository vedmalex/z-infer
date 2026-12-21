# Wave 3 Plan — Q5_0/F16 SIMD Kernels + Whisper (`whisper-large-v3-turbo-q5_0`) + CLI `z-infer stt` (Rev 2 — Post-Critic R1)

```yaml
workflow_state:
  workflow: wave-coding
  wave: W3
  phase: CLOSED
  plan_gate: APPROVED
  critic_r1: ADDRESSED (FAIL -> Rev 2 fixes H1-H6, M1-M7, L1-L6)
  perf_audit: DONE (neon high -> 102.8s -> 20.8s, 4.94x wall / 6.45x CPU)
  da_verify: CLOSED (M1-M4 fixed, 40/40 pass, 100% jfk.wav parity)
  dev_model: vedmalex/gemini-4-neon
  perf_model: vedmalex/gemini-4-neon (thought_level=high)
  critic_model: pi/openrouter/~deepseek/deepseek-flash-latest (thinking=high)
```

## 1. Цель и контекст

Реализовать pure-Zig STT-движок **Whisper** (`ggml-large-v3-turbo-q5_0.bin`, 547 MiB / 574 041 195 B, 32 encoder + 4 decoder слоя, 128 mel, 587 тензоров) и поддержку квантизации **`Q5_0` + `F16`** в `z-infer` для `audiobook-studio` и `audio_transcript_check`.

Локальные артефакты для безусловного parity-теста:
- Модель: `/Users/vedmalex/work/AI/whisper.cpp/models/ggml-large-v3-turbo-q5_0.bin` (547 MiB)
- Тестовое аудио: `/Users/vedmalex/work/AI/whisper.cpp/samples/jfk.wav` (11.0 с, 16 kHz mono)
- Референсный вызов: `./build/bin/whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin -f samples/jfk.wav -t 4 -nt`
- Эталонный вывод: `" And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."`

## 2. Треки, зависимости и Exclusive File Locks

Граф зависимостей:
- `W3-A` (`BlockQ5_0` + `Q5_0`/`F16` SIMD GEMM + `geluApproxTanhInPlace` в `src/core/gguf.zig`, `src/core/kernels.zig`) и `W3-B` (Whisper-exact `computeWhisperLogMel` в `src/core/audio.zig`) — независимы, идут параллельно.
- `W3-C` (`src/models/whisper.zig`) — зависит от `W3-A` и `W3-B`.
- `Coord` — интеграция `src/root.zig`, `src/main.zig` (`z-infer stt`), `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md`.

| Трек | Зона ответственности | Exclusive File Locks | Temp Dir (Rule 7) |
|---|---|---|---|
| **W3-A** | `BlockQ5_0`, `dotQ5_0F32`, `matMulQ5_0F32Range`, `dotF16F32`, `matMulF16F32Range`, `geluApproxTanhInPlace` | `src/core/gguf.zig`, `src/core/kernels.zig` | `$TMPDIR/z_infer_target/w3-a` |
| **W3-B** | Whisper-exact mel-major `computeWhisperLogMel` (`log10`, `max-8`, `(x+4)/4`, reflect head + 30s zero tail) | `src/core/audio.zig` | `$TMPDIR/z_infer_target/w3-b` |
| **W3-C** | Whisper GGML reader, Audio Encoder, KV-cached Text Decoder, suppression, 30s seek loop, BPE detokenizer | `src/models/whisper.zig` | `$TMPDIR/z_infer_target/w3-c` |
| **Coord** | Экспорт, CLI `z-infer stt`, журналы | `src/root.zig`, `src/main.zig`, `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `$TMPDIR/z_infer_target/w3-int` |

## 3. Архитектурные контракты и Optimization-by-Design

### 3.1. `Q5_0`, `F16` и `geluApproxTanhInPlace` (W3-A — H4, M5, L2)
- **`src/core/gguf.zig`:**
  - `pub const BlockQ5_0 = extern struct { d: f16, qh: [4]u8, qs: [16]u8 };` (`comptime assert(@sizeOf(BlockQ5_0) == 22)`).
  - Расширить `TensorView.byteSize()` для `.q5_0`: `if (ne % 32 != 0) return error.InvalidTensorShape; return std.math.mul(usize, ne / 32, 22);`.
- **`src/core/kernels.zig`:**
  - Точная GGML-раскладка `Q5_0` с `qh_u32 = std.mem.readInt(u32, &blk.qh, .little)` (L2):
    - `j ∈ 0..16`: `x0 = (@as(i32, qs[j] & 0x0F) | (@as(i32, @intCast((qh_u32 >> @intCast(j)) & 1)) << 4)) - 16` → элемент `j`
    - `x1 = (@as(i32, qs[j] >> 4) | (@as(i32, @intCast((qh_u32 >> @intCast(j + 16)) & 1)) << 4)) - 16` → элемент `j + 16`
  - `pub fn dotQ5_0F32(blocks: [*]align(1) const BlockQ5_0, x: []const f32) f32` + `matMulQ5_0F32Range(...)` (поддержка `ThreadPool` + `y_stride`, `@Vector(8, f32)` с 2 аккумуляторами).
  - `pub fn dotF16F32(w: [*]align(1) const f16, x: []const f32) f32` + `matMulF16F32Range(...)` (`@Vector(8, f16)` → `@Vector(8, f32)` NEON `fcvtl`).
  - `pub fn geluApproxTanhInPlace(x: []f32) void` — tanh-аппроксимация `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` в `@Vector(8, f32)` (как `ggml_gelu`, H4).
  - **Golden тест (M5):** проверка `dequantQ5_0` на реальном блоке 0 из `encoder.blocks.0.attn.out.weight` (`d = 0.0008172988891601562`, `qh = 0x182cf1df`, первые 8 значений `[0.00490379, -0.0024519, 0.00980759, -0.00817299, 0.00490379, 0.01144218, 0.0, 0.0032692]`, `max_err < 1e-5`).

### 3.2. Whisper-exact Log-Mel (W3-B — H5, M3)
- `pub fn computeWhisperLogMel(allocator: Allocator, pcm_16k: []const f32, filters: []const f32, n_mels: usize) !WhisperMel`:
  - **Layout:** mel-major `[n_mels][n_len]` (как `whisper.cpp:3156`, НЕ использует `MelConfig.whisper80/128`).
  - **Длина и паддинг:** `n_len = (pcm_16k.len + 480_000) / 160` (для 11 с `jfk.wav` = 4100 кадров; ≥ 3000 для любого входа, H5). Head-pad: reflect 200 от `samples[1]`; tail-pad: нули (M3).
  - **STFT + Mel:** периодическое окно Ханна(400) + `comptime` `rfft400` + `|X|²` + sparse-прогон по `filters [n_mels, 201]` с аккумуляцией в `f64` (M3).
  - **Нормализация Whisper:** `v = @log10(@max(mel, 1e-10))`, затем `global_max = max(v)`, затем `v = (@max(v, global_max - 8.0) + 4.0) / 4.0`.

### 3.3. `src/models/whisper.zig` + CLI `z-infer stt` (W3-C — H1–H6, M1–M7, L3–L6)
- **GGML Whisper Reader (`WhisperModel.initFromGgml(allocator, io, path, n_threads)` — H1):**
  - Zero-copy `std.posix.mmap`.
  - Заголовок: `magic == 0x67676d6c`, 11 `i32` hparams, `filters [n_mels, 201] f32`.
  - `qntvr = ftype / 1000` (`assert qntvr == 2` или `0` для F16/F32); тип каждого тензора берётся из его собственного поля `ftype` (0=F32, 1=F16, 6=Q5_0, 8=Q8_0).
  - **Vocab:** читает ровно `n_vocab_in_file` (50257 для multilingual v3-turbo) записей из файла; остальные 1609 спец/языковых/таймстемп-токенов синтезируются арифметически (`eot=50257, sot=50258, translate=50359, transcribe=50360, solm=50361, prev=50362, nosp=50363, not=50364, beg=50365`, `lang = sot + 1 + lang_idx`).
  - **Без выравнивания** между именем тензора и его байтами данных (`whisper.cpp:1925`).
- **Audio Encoder (`n_audio_layer=32`, `d_audio=1280`, `n_head=20`, `head_dim=64`, `n_audio_ctx=1500`):**
  - `conv1` (F16, `128→1280`, k=3, pad=1, stride=1) + bias + `geluApproxTanhInPlace` → `conv2` (F16, `1280→1280`, k=3, pad=1, stride=2) + bias + `geluApproxTanhInPlace` → `+ encoder.positional_embedding`.
  - 32 блока: `ln_1 (eps=1e-5)` → Q/K/V (`query.bias`, `value.bias`, без `key.bias`) → per-head **streaming/online softmax** Attention (`scale = 1/8`, без 180 МБ матрицы `20×1500×1500`, M2) → `out` + bias + residual → `ln_2` → `mlp.0` + bias + `geluApproxTanhInPlace` → `mlp.2` + bias + residual → `encoder.ln_post`.
- **Text Decoder (`n_text_layer=4`, `d_text=1280`, `n_head=20`, `n_text_ctx=448` — H2, H3):**
  - **Cross-Attention KV-Cache:** вычисляется **1 раз** на 30-секундный чанк.
  - **Self-Attention KV-Cache:** авторегрессионная генерация по 1 токену (`decoder.token_embedding[tok] + decoder.positional_embedding[pos]`).
  - **Logits (H2):** `decoder.ln (eps=1e-5)` → **tied `decoder.token_embedding.weight` (Q5_0, `(1280, 51866)`)** × hidden → `[51866]f32` (распараллелено через `ThreadPool`).
  - **Suppression (H3):** на шаге 0 глушатся `eot` и `" "` (`suppress_blank`); на всех шагах глушатся `sot`, `nosp`, `solm`, `translate`, `transcribe`, `prev`, `not`, все языковые токены, и при `no_timestamps` весь диапазон `>= token_beg`.
  - **Detokenizer (L4):** конкатенация UTF-8 байтов только для `tok < token_eot (50257)`.
- **Long Audio (> 30 с, H5):** цикл по `mel_offset` с шагом 3000 кадров (30 с) до конца аудио (склейка транскриптов чанков).
- **CLI `z-infer stt` (L3, L5):**
  - `z-infer stt --model <ggml.bin> --audio <wav> [--lang en|ru] [--threads <n>]` → `stdout`: plain text транскрипт (exit 0).
- **DST (L6):** `DST: N/A` — детерминированный однозапросный инференс поверх существующего fork-join `ThreadPool` (существующие `model_manager_sim` + `aosc_sim` продолжают запускаться в `zig build dst`).

## 4. Критерии приёмки и Quality Gates

1. `zig build test --summary all` — 0 fail (включая golden `Q5_0` block 0 тест, `F16` + `geluApproxTanhInPlace` тесты, `computeWhisperLogMel` тест, synthetic tiny-Whisper GGML тест).
2. `zig build dst` — `model_manager_sim` + `aosc_sim`, 0 violations.
3. `zig build release` и `zig build -Doptimize=ReleaseFast` — exit 0.
4. **0 C/C++, 0 Python, 0 inline `asm`** в `src/`.
5. **Безусловный Parity Gate на реальной модели (`ggml-large-v3-turbo-q5_0.bin` + `jfk.wav`):**
   - `./zig-out/bin/z-infer stt --model /Users/vedmalex/work/AI/whisper.cpp/models/ggml-large-v3-turbo-q5_0.bin --audio /Users/vedmalex/work/AI/whisper.cpp/samples/jfk.wav --lang en --threads 8`
   - Совпадение транскрипта с `whisper-cli -nt -l en`: `"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."` (trim).
6. **Perf Audit (`vedmalex / gemini-4-neon`, `thought_level: high`)** + **DA_VERIFY (`pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking: high`)** против `HEAD`.
