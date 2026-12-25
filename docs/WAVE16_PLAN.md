# WAVE 16 Plan — 3-Stage Studio TTS Pipeline (`Expert → OpenVoice v2 VC → DSP Mastering`)

> **Статус:** `DRAFT` (ожидает `PLAN_GATE` от Веданта-крит прабху)  
> **Базовый HEAD:** `74432e1`  
> **Toolchain:** Zig `0.17.1` (pure-Zig, `0 C/C++`, `0 Python` в рантайме, `0 inline asm`)  
> **Цель:** собрать в `z-infer` единый in-memory конвейер студийной генерации речи поверх 5 языковых экспертов (`expert_ru`, `expert_sa`, `expert_hi`, `expert_en`, `expert_bn`) с перекраской тембра в любого персонажа и программным DSP-мастерингом.

---

## 1. Архитектура 3-звенного конвейера

```text
[Текст (IPA) + паузы || + язык + персонаж]
   │
   ▼  (Парсер сегментов: || → разрез + пауза; | → пробел для SA)
┌───────────────────────────────────────────────────────────┐
│ Звено 1: Языковой эксперт (Pocket-TTS IPA, 336M)          │
│ Чистая фонетика, ударения, ритм, интонация, 24 kHz        │
└───────────────────────────┬───────────────────────────────┘
                            ▼  (опционально: --vc-model)
┌───────────────────────────────────────────────────────────┐
│ Звено 2: OpenVoice v2 ToneColorConverter (32.79M, 0 Whisper)
│ ref_enc (0.81M) → enc_q (8.82M) → flow (8.69M) → dec (14.47M)
│ Перекраска тембра в любого персонажа; кэш тембра 1 КБ     │
└───────────────────────────┬───────────────────────────────┘
                            ▼  (опционально: --master)
┌───────────────────────────────────────────────────────────┐
│ Звено 3: Pure-Zig DSP Mastering (>100× RT, 0 артефактов)  │
│ High-pass 70Hz → spectral denoise → compressor → -19 LUFS │
│ + склейка пауз || (5ms fade) + опц. WSOLA time-stretch    │
└───────────────────────────┬───────────────────────────────┘
                            ▼
                 [Студийный WAV 24 kHz]
```

---

## 2. Декомпозиция по трекам

### Трек W16-A — Pure-Zig DSP Mastering, паузы `||` и WSOLA Time-Stretch
- **Файлы:** `src/core/audio_master.zig` (новый), интеграция в `src/main.zig` и `src/server/http.zig`.
- **Функционал:**
  1. **Парсер пауз и санитизация:**
     - `||` / `॥` разрезает вход на сегменты и вставляет чистую тишину `--pause-ms <N>` (по умолчанию `700 ms`) с `5 ms` cosine fade-out/fade-in на стыках (0 щелчков).
     - `|` / `।` заменяется на пробел (исключает необученный токен `|` в `expert_sa`, см. `LESSONS_LEARNED.md` §6).
  2. **DSP-цепочка (`--master`):**
     - 2nd-order Butterworth high-pass фильтр (`70 Hz`).
     - Лёгкий спектральный шумодав (STFT Wiener / spectral subtraction, аналог `afftdn`).
     - Мягкий RMS-компрессор (`threshold = -18 dB`, `ratio = 2:1`, `attack = 10 ms`, `release = 100 ms`) — выравнивает тихие концовки фраз и шлок.
     - Нормализация громкости (`-19 LUFS` + true-peak limiter `-1.5 dBFS`).
  3. **WSOLA Time-Stretch (`--target-duration <sec>`):**
     - Подгонка длительности фразы в пределах `0.85×..1.15×` без изменения высоты голоса и тембра (для дубляжа и синхронного перевода).
- **Критерии приёмки:**
  - Unit-тесты: отсутствие NaN/Inf, `clicks = 0`, точность `LUFS` в пределах `±0.5 dB`, точность длины паузы `||` и WSOLA `±20 ms`.
  - Скорость в `ReleaseFast`: `> 100× RT` на Apple M1.

### Трек W16-B — `OpenVoice v2` ToneColorConverter в pure-Zig (`32.79M`)
- **Файлы:** `src/models/openvoice_v2.zig` (новый), `scripts/export_openvoice_v2.py` (одноразовый экспорт `checkpoint.pth` с pre-folded `weight_norm` → `safetensors`), интеграция в `src/main.zig`.
- **Архитектура (из `converter/config.json`):**
  - `sr = 22050`, STFT `n_fft = 1024, hop = 256, win = 1024` (с ресэмплингом `24000 ↔ 22050` через линейный/FIR ресэмплер).
  - `ref_enc` (`0.81M`): извлекает speaker embedding `[256]f32` (кэшируется в `.vce` файл размером `1 КБ` на персонажа).
  - `enc_q` (`8.82M`): WaveNet dilated Conv1d posterior encoder (`192` ch).
  - `flow` (`8.69M`): Residual Coupling Flow (`forward(z, src_se)` → `inverse(z_p, tgt_se)`).
  - `dec` (`14.47M`): HiFi-GAN generator (`upsample [8,8,2,2]`, `k=[3,7,11]`, `d=[1,3,5]`).
- **Optimization-by-Design:**
  - Pre-folded `weight_norm` при экспорте в `safetensors` (0 лишних вычислений в рантайме).
  - `comptime` Hann window и FFT twiddle-таблицы; SIMD `@Vector(4/8, f32)` для Conv1d/ConvTranspose1d; переиспользуемые scratch-буферы без per-frame аллокаций.
- **Критерии приёмки:**
  - Parity против эталонного Python `OpenVoice v2`: `cos >= 0.999` на `ref_enc`, `enc_q`, `flow`, `dec` и финальном аудио.
  - Скорость в `ReleaseFast` на M1: быстрее Python CPU (`> 4× RT`).

### Трек W16-C — Сквозная интеграция, CLI/HTTP и Quality Gates
- Единый in-memory вызов:
  ```bash
  z-infer tts --arch pocket --gpu \
    --model expert_sa/model.safetensors --tokenizer expert_sa/tokenizer.json \
    --vc-model openvoice_v2.safetensors --vc-ref voice_short_clean.wav --vc-cache owner.vce \
    --master --pause-ms 700 \
    --text "<shloka> ... || <shloka> ..." --out out.wav
  ```
- HTTP API (`/v1/tts`): опциональные поля `master: bool`, `pause_ms: u32`, `vc_ref_id: ?[]const u8`, `target_duration_s: ?f32`.
- Quality Gates: `zig build test` (0 fail), `zig build release` (exit 0, без путей `/Users/`), `zig build -Doptimize=ReleaseFast`, Perf Audit и независимый DA/LV аудит против `HEAD`.

---

## 3. Порядок выполнения и оценки
1. **Сначала Трек W16-A (`--master` + паузы `||` + WSOLA)** — даёт мгновенную пользу для всех 5 уже готовых экспертов, ~0 рисков.
2. **Затем Трек W16-B (`OpenVoice v2` в pure-Zig)** — полная перекраска голоса внутри `z-infer` без Python.
3. **Затем Трек W16-C (интеграция + HTTP + DA/LV + DEVLOG)**.
