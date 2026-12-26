---
workflow_state:
  workflow: wave-coding
  version: "1.0.0"
  wave: W15
  state: PLAN_GATE
  gate_verdict: null
  revise_count: 5
  updated_at: "2026-12-25"
---

# Wave 15 Plan — `GigaAM v4 CTC → IPA` (Zapformer) в `z-infer` (`z-infer stt --ipa`) и пайплайн дообучения

- **Статус:** `PASS_CRITIC_R6 → PLAN_GATE` (прошёл независимый Critic R6 на `vedmalex / gemini-helium (thought_level: high)` с чистым вердиктом **`PASS`**, 0 открытых замечаний; ожидает аппрува пользователя на `PLAN_GATE`)
- **Базовый коммит:** `74432e19` (`z-infer`, Zig `0.17.1`, ветка `main`; baseline `zig build test -Dtest-filter=GigaamModel` — PASS).
  - **PREFLIGHT note (dirty tree, M1):** рабочее дерево поверх `74432e19` содержит незакоммиченные изменения предыдущих волн W7–W14 (13 отслеживаемых файлов, включая `src/main.zig` `+449` строк, `src/core/conformer.zig` `+54` строки с Metal GPU auto-dispatch при `n_tokens >= 8 && n_tokens * out_dim * in_dim >= 2_000_000` без `Z_INFER_CPU=1`, и `src/core/gguf.zig` `+9` строк). Перед стартом `W15-B` необходимо зафиксировать текущие изменения `src/main.zig` (или работать строго локально в `cmdStt` и `usage` без конфликтов с W14), а реальный parity-прогон выполнять **раздельно** в режимах `Z_INFER_CPU=1` (CPU) и default (Metal GPU).
- **Сверка `RISK_REGISTER.md` (L4):** открытые записи `R-013` (нет `words[]` timestamps в `gigaam.zig`), `R-014` (материализация f32-весов `gigaam` в `registry.zig`) и `W11-R10` (трассируемость ревью) учтены и не затрагиваются Wave 15; `z-infer serve` (`src/server/registry.zig`) **вне скоупа Wave 15** (см. §2.3).
- **Область действия (Scope):**
  - Внутри `z-infer` (100% pure-Zig, `0 C/C++`, `0 Python`, `0 inline asm`): поддержка `output_mode = "ipa"` и `forwardCtcLogits` в `src/models/gigaam.zig`, флаги `--ipa` и `--dump-logits <path>` в `src/main.zig`.
  - Вне `z-infer` (`/Users/vedmalex/work/tts-ipa-pipeline/`): скрипты дообучения CTC-головы **`ai-sage/GigaAM-v4` (`revision="ctc"`, Zapformer)** на корпусе `tts_ipa_corpus_v1` и конвертер весов в GGUF v3 (`F16` / `Q8_0`).
- **Временные артефакты (Rule 7):** строго в `$TMPDIR/z_infer_target/w15-<track>` с очисткой по завершении и проверкой `df -h`.
- **Матрица моделей (Rule 9, wave-переопределение DA/LV задано пользователем):**
  - Координатор / Планировщик / Исследователь / Реализаторы (`W15-A/B/C`): `vedmalex / gemini-4-neon`
  - Perf Audit: `vedmalex / gemini-4-neon (thought_level: high)`
  - Critic / DA / LV (`wave` override): `vedmalex / gemini-helium (thought_level: high)`

---

## 1. Эмпирический бейзлайн (Шаг 1: `facebook/wav2vec2-lv-60-espeak-cv-ft`)

Проверена готовая мультиязычная ASR→IPA модель `facebook/wav2vec2-lv-60-espeak-cv-ft` (`Wav2Vec2ForCTC`, Apple M1 MPS, 16 kHz, ресемплинг `scipy.signal.resample_poly`, без `espeak-ng` на инференсе) на локальных WAV-файлах:
- Методика оценки PER (L1):
  - `Strict 62-ph PER`: расстояние Левенштейна по последовательности токенов `ipa_vocab.tokenize_ipa(normalize_ipa(s))` с исключением просодических маркеров `{" ", "|", "ˈ", "ˌ"}`.
  - `Relaxed PER`: то же после схлопывания долгот и аллофонов (`aː→a, eː→e, iː→i, oː→o, uː→u, ɐ→a, ʋ→v, ʊ→u, ɪ→i`).

| Сэмпл (точный путь) | Язык / Источник | Длит., с | RTF | Strict 62-ph PER | Relaxed PER | Ключевые дефекты |
|---|---|---:|---:|---:|---:|---|
| `/Users/vedmalex/work/tts-ipa-pipeline/baseline_samples/baseline_sa.wav` | SA (ШБ 2.3.10) | 6.96 | 0.042 | **71.4%** (`50/70`) | **32.9%** (`23/70`) | 0% recall на долготах `aː/iː/uː/eː/oː`, 0% на придыхательных `dʰ/bʰ`, 0% на ретрофлексных `ʂ/ɳ`, нет пробелов, разрушена середина шлоки |
| `/Users/vedmalex/work/tts-ipa-pipeline/checkpoints/ru/z_infer_test/ru_literary.wav` | RU (Pocket-TTS, GigaAM v4 WER=0.0%) | 12.00 | 0.042 | **33.7%** (`34/101`) | **25.7%** (`26/101`) | Сохраняет палатализацию `ʲ`, но нет пробелов и ударений `ˈ`, фонемные искажения на чистой речи |
| `/Users/vedmalex/work/tts-ipa-pipeline/baseline_samples/baseline_en.wav` | EN | 2.80 | 0.078 | — | — | Нет пробелов, `ʒ` вместо `dʒ` |
| `/Users/vedmalex/work/tts-ipa-pipeline/baseline_samples/baseline_hi.wav` | HI | 4.48 | 0.042 | — | — | Нет пробелов, `ʉ` вне словаря, потеря придыхательности |

**Вывод:** `facebook/wav2vec2-lv-60-espeak-cv-ft` **непригоден** для PER-гейта TTS в `audiobook-studio` и IPA-матчинга санскрита/ударений в `audio_transcript_check`, так как систематически стирает ключевые фонетические контрасты (`a/aː`, `t/tʰ/ʈ/ʈʰ`, `s/ʂ/ɕ`, `ˈ`, границы слов).

---

## 2. Цель и контракты Wave 15

### 2.1. Канонический CTC IPA-алфавит (`ctc_n_classes = 68`)

Синхронизирован 1-в-1 с `/Users/vedmalex/work/ashtadhyaya/src/ipa.zig` (`Phoneme.symbol()`) и `/Users/vedmalex/work/tts-ipa-pipeline/ipa_vocab.py`:
- **ID `0..61` (62 фонемы — `PHONEMES_62`):**
  - 18 гласных: `a, aː, ɐ, ə, e, eː, ɛ, i, iː, ɪ, o, oː, ɔ, u, uː, ʊ, æ, ɨ`
  - 16 смычных: `p, pʰ, b, bʰ, t, tʰ, d, dʰ, ʈ, ʈʰ, ɖ, ɖʰ, k, kʰ, ɡ, ɡʰ`
  - 6 аффрикат: `ts, tʃ, tʃʰ, dʒ, dʒʰ, tɕ`
  - 12 фрикативных: `f, v, s, z, ʃ, ɕ, ʂ, x, h, ɦ, θ, ð`
  - 5 носовых: `m, n, ɳ, ɲ, ŋ`
  - 5 аппроксимантов: `r, l, j, w, ʋ`
- **ID `62..66` (5 просодических/разделительных маркеров — `PROSODY_MARKERS`):** `ˈ`, `ˌ`, `ʲ`, `|`, `' '` (пробел между словами).
- **ID `67` (`<blank>`):** `tokenizer.ggml.blank_token_id = 67`.
- **Исключение:** 8 тегов эмоций (`<neutral>..<shloka>`) из `ipa_vocab.py` — входные conditioning-теги TTS и **не включаются** в акустическую CTC-голову.

### 2.2. Полный контракт GGUF v3 для `GigaAM v4 CTC → IPA` (Zapformer) и совместимость с `v3` (Conformer) (H2)

Использует уже реализованный в `src/models/gigaam.zig` **Zapformer-энкодер (`v4`, основной)** (`frontend_channels=[16,32,64], causal_frontend=true, stage_layers=[4,11,4], stage_dims=[768,1024,768], stage_heads=[12,16,12], stage_qdim=[32,32,32], stage_vdim=[32,32,32], stage_ff_mult=[4,4,4], stage_conv_kernel=[5,0,5], stage_downsampling=[1,2,1], n_mels=64, n_fft=320, win_length=320, hop_length=160`) и CTC-голову (`feat_in=768, num_classes=68`). Также `gigaam.zig` сохраняет полную совместимость с Conformer (`v3`, `encoder.type = "conformer"`) при `output_mode = "ipa"`.

1. **Обязательные метаданные GGUF (`v4` Zapformer CTC IPA):**
   - `general.architecture = "gigaam"`
   - `general.alignment = 32` (`src/core/gguf.zig:176`)
   - `stt.gigaam.encoder.type = "zapformer"` *(или `"conformer"` для v3)*
   - `stt.gigaam.encoder.d_model = 768`
   - `stt.gigaam.encoder.causal_frontend = true`, `stt.gigaam.encoder.frontend_channels = [16, 32, 64]` (`INT32[]`, `et=5`)
   - `stt.gigaam.encoder.stage_layers = [4, 11, 4]`, `stt.gigaam.encoder.stage_dims = [768, 1024, 768]`, `stt.gigaam.encoder.stage_heads = [12, 16, 12]`, `stt.gigaam.encoder.stage_qdim = [32, 32, 32]`, `stt.gigaam.encoder.stage_vdim = [32, 32, 32]`, `stt.gigaam.encoder.stage_ff_mult = [4, 4, 4]`, `stt.gigaam.encoder.stage_conv_kernel = [5, 0, 5]`, `stt.gigaam.encoder.stage_downsampling = [1, 2, 1]` (все строго `INT32[]`, `et=5`), `stt.gigaam.encoder.stage_input_scales` (`FLOAT32[]`, `et=6`), `stt.gigaam.encoder.stage_{0..2}.residual_scales` (`FLOAT32[]`, `et=6` — **через точку**, не подчёркивание!), `stt.gigaam.encoder.rope_base`, `stt.gigaam.encoder.out_norm.scale`, `stt.gigaam.encoder.out_norm.eps`, `stt.frontend.{num_mels,n_fft,win_length,hop_length}` (`64/320/320/160`, по `gigaam.zig:157-227`)
   - `stt.gigaam.head_kind = "ctc"`
   - `stt.gigaam.output_mode = "ipa"` *(новый строковый ключ; при отсутствии — `"text"`)*
   - `stt.gigaam.ipa_vocab_version = "ashtadhyaya-v1"` *(информационный)*
   - `stt.gigaam.ctc.num_classes = 68`
   - `tokenizer.ggml.blank_token_id = 67`
   - `tokenizer.ggml.tokens = [PHONEMES_62..., PROSODY_MARKERS..., "<blank>"]` (ровно 68 строк)

2. **Обязательный манифест тензоров (в порядке размерностей GGUF `ne0, ne1, ...`):**
   - **Frontend (`F32`, `gigaam.zig:660-661`):**
     - `frontend.mel_filterbank`: `[161, 64]` (`[n_fft/2+1, n_mels]`)
     - `frontend.window`: `[320]` (`[win_length]`)
   - **Zapformer (`v4`, основной, по `gigaam.zig:739-835`):**
     - `enc.frontend.conv.{0,1,2}.{weight,bias}`, `enc.frontend.convnext.conv.{dw,pw1,pw2}.{weight,bias}` (`F32`; `enc.frontend.convnext.conv.pw1.weight` обязан сохранять 4D-форму `[1, 1, c2, cn_mid_ch]` без squeeze по `gigaam.zig:747-748`), `enc.frontend.out.{weight,bias}` (`WeightMatrix` + `F32`)
     - По стадиям `s ∈ 0..2`: `enc.stages.{s}.{proj,proj_out}.weight` (`WeightMatrix`)
     - По слоям `l` стадии `s`: `enc.stages.{s}.layers.{l}.{ff1.in,ff1.out,attn.qk_in,attn.vg_in,attn.out}.{weight,bias}`, `attn.in_norm.weight` (`F32`), `out_norm.weight` (`F32`); для стадий с `conv_kernel > 0` (`s=0,2`): дополнительно `{conv_in,conv_out,ff2.in,ff2.out}.{weight,bias}` (`WeightMatrix` + `F32`), `conv.dw.{weight,bias}` (`F32`) и `conv.weighted_mean.weight` (`F32`)
   - **Conformer (`v3`, опционально совместим, по `gigaam.zig:671-729`):**
     - `pre_encode.conv0.{weight,bias}`, `pre_encode.conv2.{weight,bias}` (`F32`)
     - `enc.layers.0..15.{norm_ff1,norm_attn,norm_conv,norm_ff2,norm_out,conv.ln}.{weight,bias}` (`F32`), `enc.layers.0..15.{ff1.lin1,ff1.lin2,ff2.lin1,ff2.lin2,attn.q,attn.k,attn.v,attn.out,conv.pw1,conv.dw,conv.pw2}.weight` (+ опциональные `.bias`)
   - **CTC-голова (`gigaam.zig:923-932`):**
     - `ctc.weight`: `[768, 68]` (`F16` ≈ `104 КБ` или `F32` ≈ `209 КБ`, **не квантовать** в `Q8_0` ради нулевой потери точности логитов; `L3`)
     - `ctc.bias`: `[68]` (`F32`)
   - **Допустимые dtype для `WeightMatrix`:** строго `F32`, `F16`, `Q8_0`, `Q5_0` (с `in_dim % 32 == 0` для квантованных). `export_gigaam_ipa_gguf.py` обязан программно верифицировать раскладку весов/RoPE и препроцессинга (`center=false, mel_scale="htk", mel_norm=null, ln(clamp(x, 1e-9, 1e9))`) напрямую против `ai-sage/GigaAM-v4` (`revision="ctc"`).

### 2.3. Изменения в `z-infer` (Pure-Zig)

1. **`src/models/gigaam.zig` (Трек `W15-A`, H1/H5/L3):**
   - Добавить `pub const OutputMode = enum { text, ipa };` и `output_mode: OutputMode = .text` в `GigaamHParams`.
   - **Строгий fail-closed разбор в `GigaamHParams.fromGguf` (H1, L-NEW-2):**
     - `output_mode`: проверять сырой `g.metadata.get("stt.gigaam.output_mode") orelse g.metadata.get("gigaam.output_mode")`. Если ключ отсутствует → `.text`. Если ключ есть, но не `.string` или значение не `"text"`/`"ipa"` → `error.UnsupportedOutputMode`. *(Примечание `L-NEW-2`: `GenericGguf.initFromBytes` в `src/core/gguf.zig:179-254` сохраняет `u32/i32/f32/bool/string/u64` и массив `vtype == 9` для `tokenizer.ggml.tokens` (`207-244`), а экзотические типы вроде `u8`/`f64` пропускает, что допустимо для доверенных GGUF-экспортов Wave 15.)*
     - Если `output_mode == .ipa`: требовать `head_kind == .ctc` (иначе `error.UnsupportedHeadKind`); допускаются **оба** поддерживаемых энкодера (`encoder_kind == .zapformer` для `v4` и `encoder_kind == .conformer` для `v3`).
     - `tokenizer.ggml.blank_token_id`: при наличии ключа парсить строго без молчаливого фолбэка на `0` (отрицательный `i32`, переполнение `u64` или нецелый тип → `error.InvalidHParams`); проверять `blank_id < ctc_n_classes` (иначе `error.InvalidHParams`).
   - **Валидация словаря в `initFromGenericGguf` (H1):**
     - Если `hp.output_mode == .ipa`: требовать `g.tokens.len == hp.ctc_n_classes` (иначе `error.InvalidVocab`).
   - **Детокенизатор `pub fn detokenizeIpa(allocator, tokens: []const u32, vocab: []const []const u8) ![]u8` (H1/L3):**
     - Если `vocab.len == 0` → `error.InvalidVocab`; если `tid >= vocab.len` → `error.InvalidTokenId` (никакого молчаливого пропуска OOV!).
     - Прямая конкатенация UTF-8 токенов без SentencePiece-подстановки `▁`.
     - Схлопывание подряд идущих ASCII-пробелов `' '` в один, trim пробелов по краям.
     - Предаллокация `ArrayList(u8)` по суммарной длине токенов (1 аллокация + `toOwnedSlice`, без повторного `allocator.dupe`; L3).
   - **Экспорт логитов для parity-теста (H5):**
     - Добавить `pub fn forwardCtcLogits(self: *GigaamModel, allocator: std.mem.Allocator, pcm_16k: []const f32) !struct { data: []f32, t_enc: usize, n_classes: usize }` (только для `head_kind == .ctc` и одиночного чанка `<= 25.0 s`; вычисляет `ctc.w.matMul` + `ctc.b` и возвращает плоский буфер `[t_enc, n_classes]` в `f32`).
   - В `GigaamModel.transcribe`: при `self.hparams.output_mode == .ipa` вызывать `detokenizeIpa`, иначе `detokenizeSentencePiece`.
   - **Ограничение длинного аудио (M3):** дефолтный размер чанка в `gigaam.zig:476` — `25.0 s` без перекрытия (сброс `prev_id = null` на границе чанка). Режим `--ipa` рассчитан на одночанковые сегменты `<= 25.0 s` (или предварительную нарезку через `silero_vad`).
   - **Анти-вакуумные юнит-тесты (M2):**
     - Synthetic tiny CTC IPA GGUF: все `68` классов, явный `tokenizer.ggml.blank_token_id = 67`, многобайтные UTF-8 токены (`aː`, `tʃʰ`, `ɖʰ`, `ˈ`, `|`, `' '`), проверка схлопывания `' ' ' '` и `' ' <blank> ' '`, trim крайних пробелов, проверка что `▁` **не** заменяется на `' '` в `.ipa` режиме, побитовый детерминизм `1 thread == 4 threads`, `forwardCtcLogits` shape/значения, 0 утечек (`std.testing.allocator`).
     - Полный набор fail-closed тестов: неизвестный `output_mode`, нестроковый `output_mode` (`u32`), `output_mode = "ipa"` с `head_kind = "rnnt"`, `blank_token_id = -1` (`i32`), `blank_token_id = 68` (`>= ctc_n_classes`), `vocab.len != ctc_n_classes`, `detokenizeIpa` с `tid >= vocab.len` и пустым `vocab`. Также проверить, что `output_mode = "ipa"` с `encoder_kind = "zapformer"` и `head_kind = "ctc"` принимается `GigaamHParams.fromGguf`.

2. **`src/main.zig` (Трек `W15-B`, H5/M2/L2):**
   - Обновить `usage` (`src/main.zig:12`): добавить `[--ipa]` и `[--dump-logits <path>]`.
   - Вынести тестируемую функцию `validateSttIpaMode(arch: []const u8, g: *const z_infer.gguf.GenericGguf) !void`:
     - Вызывается **до** `initFromGenericGguf` (L2: `O(1)` проверка метаданных через `GigaamHParams.fromGguf(g)` без загрузки 250 МБ весов!).
     - При `--ipa` требует `arch == "gigaam"` и `hp.output_mode == .ipa`; для legacy GGML (Whisper) и всех остальных архитектур (`qwen3_asr`, `cohere_v2`, `higgs_stt`) или `gigaam` с `output_mode == .text` печатает ошибку в `stderr` и завершается с кодом `2`.
   - При `--dump-logits <path>` (только для `gigaam` + `ctc`): вызывает `model.forwardCtcLogits` и пишет сырой little-endian `f32` бинарник `[t_enc, n_classes]` (+ печатает `t_enc n_classes` в `stderr`) для точного parity-сравнения с PyTorch (H5).
   - Юнит-тесты в `src/main.zig` (M2): проверка `validateSttIpaMode` на валидном `gigaam` `.ipa` GGUF и на всех 5 отклонённых вариантах (`whisper` / non-GGUF, `gigaam` `.text`, `qwen3_asr`, `cohere_v2`, `higgs_stt`).
   - **Примечание по `z-infer serve` (M3):** интеграция IPA-модели в `src/server/registry.zig` **вне скоупа Wave 15**; не помещать `gigaam-*-ctc-ipa*.gguf` в `--models-dir` сервера до отдельной задачи (`registry.zig:289-290` сейчас маппит все `general.architecture == "gigaam"` на ID `"gigaam-v4-e2e-rnnt"`). *(Полный прогон `forwardCtcLogits` на Zapformer верифицируется на реальных весах `gigaam-v4-ctc-ipa-f16.gguf` в §2.4.3.)*

### 2.4. Пайплайн данных, дообучения и экспорта (Трек `W15-C`, в `/Users/vedmalex/work/tts-ipa-pipeline/`)

Размещается **строго вне `z-infer`** (0 Python в `z-infer`). Синхронизация на Google Drive — через `./sync_gdrive.sh` (`L4`, точный путь фиксируется в конфиге `sync_gdrive.sh`).

1. **Аудит и подготовка данных (`(WAV 16 kHz, IPA)`, H3/H4/M4 + `LESSONS_LEARNED.md` §2–3):**
   - Источник: актуальный корпус `MyDrive/z-infer/tts_ipa_corpus_v2/` (со студийной RMS-нормализацией `target_rms=0.08`, `max_peak=0.95` и `ai4bharat/Rasa` для `HI`/`BN`; fallback на `tts_ipa_corpus_v1/` при отсутствии v2). Перед обучением логируется точное число сэмплов, часов и дикторов по каждому языку из `manifest.jsonl`.
   - **Аудит бага `"ж" → "ʂ"` в RU (H4, L-NEW-3):** в `prepare_dataset.py:84` OOV-правило маппит русское `"ж"` в санскритский глухой ретрофлексный `"ʂ"`. Перед обучением `train_gigaam_ipa.py` логирует пары `(text, ipa)` с `ʂ` в `lang == "ru"`, различает OOV-выход `prepare_dataset.py:84` от валидных записей `lexicon/ru.tsv` (например, `"ш"`), и перегенерирует OOV-слова с буквой `"ж"` через исправленное правило (`"ж" → "z"`, чтобы не портить `"ш"` в словах вроде «держишь» / «скажешь», где встречаются обе буквы), фиксируя число исправленных строк.
   - Препроцессинг на лету: ресемплинг `24 kHz → 16 kHz`, удаление `EMOTION_TAGS`, маппинг в ID `0..66`, отсечение аудио `> 24.0 s` (консервативный порог ниже лимита `25.0 s` в `gigaam.zig:476`).
   - **Склейка `RU ↔ SA` на лету (`stitch_ru_sa_prob = 0.15`, из `LESSONS_LEARNED.md` §3):** с вероятностью `15%` на этапе батчинга склеиваются пара `RU + SA` (или `SA + RU`) через `0.15–0.30 s` тишины и ` | ` в целевом IPA **строго без обрезки** (`dur1 + gap + dur2 <= 24.0 s` и соблюдение `min_ctc_len <= T_enc`) — обучает модель бесшовному code-switching для лекций и аудиокниг без ручной разметки.
   - **Точный фильтр длины CTC (H3):** `min_ctc_len = len(target_ids) + sum(target_ids[i] == target_ids[i-1] for i in range(1, len(target_ids))) <= T_enc` (исключает тихое обнуление градиентов на геминатах `tt/kk/nn/mm` при `zero_infinity=True`), с логированием числа отброшенных сэмплов по языкам.
   - Стратифицированный сплит `train / val` по `speaker_id` (95% / 5%, минимум 500 сэмплов на язык в `val` при наличии; для меньших языков `HI`/`BN` — 10% сэмплов).
2. **Рецепт дообучения `ai-sage/GigaAM-v4` (`revision="ctc"`, Zapformer, Colab L4, M4 + `LESSONS_LEARNED.md` §3/§5):**
   - `train_gigaam_ipa.py` + `colab_gigaam_ipa_train.ipynb` (`seed=42`, поддержка `--init-checkpoint` для последующего дообучения на личном голосе).
   - **Инженерные гарды Colab (из `LESSONS_LEARNED.md` §3, §5):**
     - `drive.mount('/content/drive', timeout_ms=300000)` (5 мин на 2-шаговый OAuth).
     - Обязательный `safe_shutdown()` (`traceback` → `os.sync()` → `drive.flush_and_unmount()` → `runtime.unassign()`) во всех ячейках `[1]`–`[4]` при `AUTO_SHUTDOWN = True`.
     - Изолированный версионированный `WORK_DIR = "gigaam_v4_ipa_train_v1"`, атомарная запись чекпоинтов через локальный SSD (`<dst>.tmp` → `os.replace`) и `train_state.pt` для мониторинга напрямую с Google Диска.
     - Планировать запуск последовательно с прогонами `Pocket-TTS IPA` (лимит 1 GPU-сеанс Colab на аккаунт).
   - Загрузка через `AutoModel.from_pretrained("ai-sage/GigaAM-v4", revision="ctc", trust_remote_code=True)` с автодетекцией имён слоёв (`state_dict` / `safe_open.get_slice`); замена CTC-головы (`CTCHead(feat_in=768, num_classes=68)`, `blank_id = 67`) в full-context режиме (`chunk_size=-1`, `window_size=[-1,-1]`).
   - Эффективный батч: `batch_size=16 × grad_accum=2 = 32` (~3–4 мин аудио на шаг), сфокусированный баланс языков из `LESSONS_LEARNED.md` §2: **`RU 33% / SA 32% / EN 15% / HI 15% / BN 5%`** (не размазывать 240M-модель на лишние языки).
   - **Этап 1 (Warm-up головы, 2 000 шагов):** энкодер заморожен, `AdamW(lr=1e-3, weight_decay=1e-2)`, 200 шагов linear warmup + cosine decay.
   - **Этап 2 (Полный fine-tune, 12 000 шагов):** энкодер разморожен (`lr_enc=1e-4`, `lr_head=5e-4`), 500 шагов linear warmup + cosine decay, SpecAugment (`freq_mask=15`, `time_mask=40`), `torch.nn.CTCLoss(blank=67, zero_infinity=True)`, `bf16` AMP.
   - Критерий отбора лучшего чекпоинта: минимальный `val macro-PER` (среднее strict 62-ph PER по `RU` и `SA`).
   - **Целевые метрики на `val` (GO / NO-GO):** `RU` strict PER `< 8%`, `SA` strict PER `< 10%` (включая `ː`, `ʰ`, `ʈ/ɖ/ɳ/ʂ`), `EN / HI` strict PER `< 15%`.
3. **Экспорт в GGUF v3 и parity-проверка (`export_gigaam_ipa_gguf.py`, H2/H5/M1):**
   - Экспорт `gigaam-v4-ctc-ipa-f16.gguf` и `gigaam-v4-ctc-ipa-q8_0.gguf` (с `ctc.weight` в `F16`/`F32`).
   - Parity-проверка на `baseline_ru.wav` и `baseline_sa.wav` через `z-infer stt --ipa --dump-logits` в **обоих** режимах (`Z_INFER_CPU=1` и default Metal GPU): `cos(logits_pt, logits_zig) >= 0.999` на `F16`, `PER_diff == 0.0%` на `F16` и `< 0.5%` на `Q8_0`.

---

## 3. Треки реализации и Exclusive File Locks

| Трек | Зона ответственности | Exclusive File Locks | Temp-каталог (Rule 7) |
|---|---|---|---|
| **W15-A** | `OutputMode`, fail-closed `fromGguf`/`initFromGenericGguf`, `detokenizeIpa`, `forwardCtcLogits`, synthetic 68-class CTC IPA тесты | `src/models/gigaam.zig` | `$TMPDIR/z_infer_target/w15-a` |
| **W15-B** | `usage`, `validateSttIpaMode` (O(1) до загрузки весов), `--ipa`, `--dump-logits`, CLI unit-тесты | `src/main.zig` | `$TMPDIR/z_infer_target/w15-b` |
| **W15-C** | Аудит RU `"ж"→"ʂ"`, `train_gigaam_ipa.py`, `colab_gigaam_ipa_train.ipynb`, `export_gigaam_ipa_gguf.py` + добавление их в `FILES` в `sync_gdrive.sh` (`L-NEW-1`, вне `z-infer`) | `/Users/vedmalex/work/tts-ipa-pipeline/train_gigaam_ipa.py`, `colab_gigaam_ipa_train.ipynb`, `export_gigaam_ipa_gguf.py`, `sync_gdrive.sh` | `$TMPDIR/z_infer_target/w15-c` |
| **Coord** | Интеграция, quality gates, parity-прогон (`Z_INFER_CPU=1` + Metal GPU), `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `$TMPDIR/z_infer_target/w15-int` |

---

## 4. Верификация, DST (Rule 8) и риски

- **Quality Gates (`z-infer`):**
  - `zig build test` — 0 fail (включая все новые тесты `W15-A` и `W15-B`, `1 thread == 4 threads` детерминизм, 0 утечек).
  - `zig build release` — exit 0, 0 build-machine путей.
  - `zig build -Doptimize=ReleaseFast` — 0 ошибок/предупреждений.
- **DST (Rule 8):** `DST: N/A (чисто детерминированный stateless-декодер CTC, валидация метаданных и CLI-флаг; ThreadPool и конкурентные очереди не изменяются; побитовый детерминизм 1-thread == 4-thread покрыт юнит-тестом)`.
- **Perf Audit:** `detokenizeIpa` — одна предаллокация `ArrayList(u8)` + `toOwnedSlice` за `O(N_tokens)`; `validateSttIpaMode` — `O(1)` без загрузки весов.
- **Риски:**
  - `W15-R1`: Расхождение нормализации мел-спектрограммы, `out_norm.scale` / `residual_scales` или RoPE между `ai-sage/GigaAM-v4` (Zapformer) и `src/models/gigaam.zig`. **Митигация:** программная проверка в `export_gigaam_ipa_gguf.py` + обязательный logit parity-тест (`--dump-logits`, `cos >= 0.999`) на `Z_INFER_CPU=1` и Metal GPU до квантизации `Q8_0`.
  - `W15-R2`: Несбалансированность редких фонем (`ʈʰ, ɖʰ, dʒʰ, θ, ð`) и меньший объём `hi.tar` (`google/fleurs`). **Митигация:** аудит распределений в `manifest.jsonl` до старта L4, логирование per-phoneme confusion matrix на `val`, при необходимости oversampling редких фонем.
