# Higgs Audio v3 TTS: Voice Cloning (`--voice-cache`) & Calibrated Quantization (Colab)

## 1. Voice Cloning & Mandatory `--voice-cache`

В `z-infer tts` для клонирования голоса (`--ref-codes` / `--ref-text`) опция **`--voice-cache <file.vcache>` является обязательной**.

**Почему это обязательно:**
- Референсный голос (`vedmalex_short.npy`) содержит `524` фрейма (~21 с). Без кэша каждый запуск заново прогоняет префилл всех 524 фреймов через 36 слоёв Qwen3-4B (~50–70 с на M1 CPU).
- С `--voice-cache` префилл выполняется **один раз**, сохраняется в бинарный файл формата `ZINFVC01` (~90 MB, `f16` KV-cache, привязан к `bits` модели), а все последующие предложения главы стартуют с **`0 ms` префилла голоса** (~16.7 с на 3.44 с речи в `4-bit`, `RTF ≈ 4.85×` на M1 CPU).

### Использование

1. **Первый запуск (создаёт `.vcache` и синтезирует первое предложение):**
```bash
./zig-out/bin/z-infer tts \
  --model /Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-4bit \
  --ref-codes /Users/vedmalex/work/audiobook-studio/packages/audiobook/voices/vedmalex_short.npy \
  --ref-text /Users/vedmalex/work/audiobook-studio/packages/audiobook/voices/vedmalex_short.txt \
  --voice-cache ~/.cache/z-infer/voices/vedmalex_short_4bit.vcache \
  --text 'Эта глава закладывает фундамент всего «Шримад-Бхагаватам».' \
  --out seg_001.wav --threads 8 --max-frames 120
```

2. **Все следующие предложения (только `--voice-cache`, без `--ref-codes`/`--ref-text`):**
```bash
./zig-out/bin/z-infer tts \
  --model /Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-4bit \
  --voice-cache ~/.cache/z-infer/voices/vedmalex_short_4bit.vcache \
  --text 'Их цель — найти спасение для всех живых существ.' \
  --out seg_002.wav --threads 8 --max-frames 120
```

> **Примечание:** `.vcache` привязан к битности модели (`4-bit`, `6-bit`, `8-bit`). При попытке загрузить кэш от `4-bit` в `8-bit` модель `z-infer` вернёт ошибку валидации заголовка `ZINFVC01`.

---

## 2. Матрица квантизаций `z-infer` (включая Mixed-Precision)

`MlxAffineLinear.initFromSafetensors` в `src/models/higgs_tts_v3.zig` определяет битность (`2`, `3`, `4`, `6`, `8` бит, `group_size = 64`) **индивидуально для каждой линейной матрицы** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).

Это позволяет запускать **калиброванные mixed-precision чекпойнты** без единой правки в коде `z-infer`:
- **Драфты / вычитка:** `4-bit` (`higgs-tts-3-4b-4bit`, 2.52 GiB) или калиброванный **mixed `3-bit MLP + 4-bit Attn`** (~2.1 GiB).
- **Чистовая озвучка:** `6-bit` (`higgs-tts-3-4b-6bit`, 3.4 GiB) или `8-bit` (`higgs-tts-3-4b-8bit`, 4.4 GiB).

---

## 3. Калиброванная квантизация на Google Colab (L4 / A100)

Наивная реквантизация `4-bit -> 2-bit/3-bit` без калибровки (RTN min-max) разрушает 8-кодбучный Talker. На Google Colab (L4 / A100, `bf16`) можно за ~10–15 минут сделать **activation-aware (AWQ-style) калиброванную mixed-precision квантизацию** исходного `bosonai/higgs-tts-3-4b` (`BF16`) в MLX-affine `safetensors`:

### Рецепт калибровки (Colab L4 / A100)
1. **Сбор статистик активаций (`calib_scales`):**
   - Прогнать 30–50 реальных русских предложений (из `chapter-1-01/manifest.json` + санскритские термины) через `bosonai/higgs-tts-3-4b` (`bf16`) с forward-hooks на `backbone.layers.{0..35}.{self_attn,mlp}.*`, сохранив per-channel RMS активаций `s_x = sqrt(mean(x^2))`.
2. **Mixed-precision раскладка (оптимум скорость/качество для `z-infer`):**
   - Слои `0..3` и `32..35` (вход/выход Talker): **4-bit** (`group_size=64`) — критичны для дикции и `EOC_ID`.
   - Все `self_attn.{q,k,v,o}_proj`: **4-bit** (`group_size=64`) — критичны для удержания тембра голоса (`vedmalex_short`).
   - Средние слои `4..31`, `mlp.{gate,up,down}_proj`: **3-bit** (или **2-bit** с AWQ-масштабированием `w_scaled = w * s_x^alpha`, `alpha = 0.5`, и поглощением `s_x^-alpha` в `post_attention_layernorm.weight` / `down_proj` перед квантизацией).
   - `backbone.embed_tokens`, `multimodal_embedding.weight`, все `RMSNorm` и весь Stage 1 `DacDecoder`: оставить без потерь (`4-bit`/`BF16`).
3. **Экспорт в MLX-affine `model.safetensors`:**
   - Упаковать каждую матрицу в little-endian `u32` (`4-bit`: 8 весов/`u32`, `3-bit`: 24 бита = 8 весов в 3 байтах, `2-bit`: 16 весов/`u32`) + `scales`/`biases` в `BF16` (`group_size=64`).
   - Скопировать `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`.
## 4. Итоговые замеры на Apple M1 (16 GiB, `ReleaseFast`, `--gpu --voice-cache`, ваш голос `vedmalex_short.npy`)

| Модель (`vedmalex/*`) | Режим | Размер | Cold cache (524 фрейма) | Warm (`0 ms` prefill) | Речь / STT (`Qwen3-ASR-0.6B`) | Назначение |
|---|---|---:|---:|---:|---|---|
| **`higgs-tts-3-4b-awq-4bit`** | Metal GPU (`B=1`) | 2.96 GiB | 151.19 с | **32.08 с** (3.56 с речи) | **100% чистая речь** | Чистовая озвучка |
| **`higgs-tts-3-4b-draft-awq-2bit`** | Metal GPU (`B=1`) | 2.47 GiB | 80.05 с | **25.11 с** (3.44 с речи) | **100% чистая речь (одобрено на слух)** | **Оптимальный драфт** |
| **`higgs-tts-3-4b-draft-awq-2bit`** | Metal GPU (`B=4` HTTP batch) | 2.47 GiB | — | **104.68 с / 4 сегм. = `26.21 с / сегм.`** | 4× WAV (24 kHz PCM16, base64) | Пакетная озвучка глав |
| `higgs-tts-3-4b-draft-awq-1.5bit` (12L Hessian 1-bit) | Metal GPU (`B=1`) | 2.36 GiB | 57.10 с | 13.76 с (2.84 с речи) | Граница порога (теряет слова/язык) | Исследовательский |
| `higgs-tts-3-4b-draft-awq-1bit` (28L 1-bit) | Metal GPU (`B=1`) | 2.23 GiB | 60.80 с | 17.53 с | `language None` (речь теряется) | Ниже порога PTQ |

---

## 5. Запуск единого HTTP-сервера `z-infer serve` для `audiobook-studio`

`z-infer serve` реализует OpenAI-совместимые эндпоинты **`POST /v1/audio/speech`** и **`POST /v1/audio/speech/batch`** (drop-in замена `higgs_max_server.py` для `audiobook.py --batch-size 4` и `http_speech_model.py`):

```bash
# 1. Создать кэш голоса (один раз на битность модели):
./zig-out/bin/z-infer tts \
  --model /Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-draft-awq-2bit \
  --ref-codes /Users/vedmalex/work/audiobook-studio/packages/audiobook/voices/vedmalex_short.npy \
  --ref-text /Users/vedmalex/work/audiobook-studio/packages/audiobook/voices/vedmalex_short.txt \
  --voice-cache ~/.cache/z-infer/voices/vedmalex_short_awq2.vcache \
  --text 'Тест.' --out /tmp/init.wav --gpu --threads 8 --max-frames 20

# 2. Запустить единый сервер (STT + VAD + Diarization + TTS Batch на Apple Metal GPU):
./zig-out/bin/z-infer serve \
  --port 8093 \
  --models-dir ~/.cache/z-infer/models \
  --tts-model /Users/vedmalex/work/audiobook-studio/models/higgs-tts-3-4b-draft-awq-2bit \
  --voice-cache ~/.cache/z-infer/voices/vedmalex_short_awq2.vcache \
  --threads 8
```
