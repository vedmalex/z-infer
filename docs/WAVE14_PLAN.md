---
workflow_state:
  workflow: wave-coding
  version: "1.0.0"
  wave: W14
  state: PLAN_GATE
  verdict: PASS_CRITIC_R3
  revise_count: 2
  updated_at: "2026-12-24"
---

# Wave 14 Plan — ASR Error-Detection Primitives в `z-infer` (`z-infer score` + Segment-Targeted STT)

- **Статус:** `PASS_CRITIC_R3 → PLAN_GATE` (прошёл независимый Critic R1 → R2 → R3 на `vedmalex / gemini-helium (thought_level: high)` с вердиктом **`PASS`**, 0 открытых замечаний; ожидает аппрува пользователя на `PLAN_GATE`)
- **Базовый коммит:** `74432e19` (`z-infer`, Zig `0.17.1`, ветка `main`; **PREFLIGHT note:** рабочее дерево содержит незакоммиченные артефакты предыдущих волн W7–W13 — Wave 14 не затрагивает их, кроме строго локальных расширений в файлах, перечисленных в §3).
- **Область действия (Scope):** **100% локально внутри `z-infer`** (pure-Zig, `0 C/C++`, `0 Python`, `0 inline asm`). Ноль зависимостей от `audio_transcript_check` (`.atc`, `FolderGlossary`, Web Player, `acaryas-lib` остаются вне `z-infer` и подключаются в отдельной волне поверх стабильных JSON-контрактов).
- **Переиспользование:** новые модули (`qwen3_lm`, `segment_stt`) экспортируются в `src/root.zig` (`@import("z_infer")`), доступны через standalone CLI (`z-infer score`, `z-infer stt --segments`) и HTTP-сервер (`z-infer serve`).
- **Временные артефакты (Rule 7):** строго в `$TMPDIR/z_infer_target/w14-<track>` с очисткой по завершении и проверкой `df -h`.
- **Матрица моделей (Rule 9, wave-переопределение DA/LV задано пользователем):**
  - Координатор / Планировщик / Исследователь / Реализаторы (`W14-A/B/C/D`): `vedmalex / gemini-4-neon`
  - Perf Audit: `vedmalex / gemini-4-neon (thought_level: high)`
  - Critic / DA / LV (`wave` override): `vedmalex / gemini-helium (thought_level: high)`

---

## 1. Цель и мотивация

Обеспечить локальный двухконтурный детектор ошибок ASR (и фундамент для цикла активного дообучения LoRA по трудным сегментам) двумя независимыми, переиспользуемыми примитивами в `z-infer`:

1. **Контур 1 — `z-infer score` (Per-Word Token Surprisal на `Qwen3` Causal LM):**
   - За **один проход `prefill`** (без авторегрессивной генерации) вычисляет информационную аномальность `-ln P(tok_t | tok_<t)` (в натах) для каждого токена и агрегирует её по словам входных сегментов.
   - Закрывает слепое пятно статической морфологии (`pymorphy3`/`pyspellchecker`) на real-word ASR-ошибках (омофоны, сломанные падежи/согласование, обрывы фраз) за секунды на часовой транскрипт без обращения к аудио.
2. **Контур 2 — Segment-Targeted STT (`z-infer stt --segments` и `z-infer serve` `segments_json`):**
   - Распознаёт **строго заданный список временных отрезков** `[{id, start, end}]` без повторного запуска `Silero VAD` и диаризации, с настраиваемым микропаддингом на краях (`--pad-ms`, по умолчанию `150 мс`).
   - Позволяет запускать вторую (контрастную) ASR-модель (`Cohere 2.0`, `GigaAM v4`, `Qwen3-ASR`, `Whisper`, `Higgs STT`) либо на 5–15% подозрительных сегментов (экономный Cross-ASR), либо на всех сегментах (полный Cross-ASR) с гарантированным соответствием `segment[i]` 1-в-1.

**Вне скоупа Wave 14:**
- Изменения в `/Users/vedmalex/work/audio_transcript_check` (`transcript_qa.py`, `_transcriber.qaHistory`, `export-lora`) — описаны справочно в Приложении A только для фиксации стыковочного контракта.
- Новые типы квантования GGUF (`Q4_0`, `Q4_K_M`, `Q6_K`) — `z-infer score` работает с уже поддерживаемыми `Q8_0` / `Q5_0` / `F16` / `F32` (`Qwen3-0.6B-Q8_0.gguf` ~640 МБ, `spokenly/cleanup-1-q8_0.gguf`, `Qwen3-1.7B-Q8_0.gguf`); неподдерживаемые кванты отвергаются fail-closed (`error.UnsupportedWeightQuant`).
- Гибридная архитектура `Qwen3.5` (GatedDeltaNet) и encoder-only `ELECTRA`/`T5`.
- Новый HTTP-эндпоинт `/v1/score` в `z-infer serve` (в Wave 14 `score` предоставляется как Zig-API + CLI).

---

## 2. Точная техническая спецификация и контракты

### 2.1. GGUF BPE-метаданные и byte-exact `encodeWithSpans` (Трек `W14-A`)

1. **`src/core/gguf.zig` (`GenericGguf` и `Cursor`):**
   - Добавить `Cursor.remaining(self: *const Cursor) usize`, перевести `Cursor.readBytes` на `n > self.remaining()` (без `self.pos + n` overflow), а `Cursor.readString` и `Cursor.skipValue` — на checked arithmetic (`std.math.cast` / `std.math.mul`) с проверкой `r.remaining()` до аллокации/сдвига (fail-closed против битых/вредоносных GGUF).
   - Добавить `GenericGguf.getU32Opt(self: *const GenericGguf, key: []const u8) ?u32` (для различения отсутствующего ключа и значения `0`, например `tokenizer.ggml.eos_token_id` / `bos_token_id`).
   - Расширить разбор KV-массивов (`vtype == 9`) без нарушения обратной совместимости:
     - `tokenizer.ggml.merges` (`et == 8`, массив строк `"left right"`): поле `merges: [][]const u8 = &.{}` (освобождается в `deinit`; при дубликате ключа старый буфер освобождается перед аллокацией нового).
     - `tokenizer.ggml.token_type` (`et == 5` `i32` или `et == 4` `u32`): поле `token_types: []i32 = &.{}` — декодируется **поэлементно** через `std.mem.readInt(i32/u32, ..., .little)` (без невыровненных указателей UB; старый буфер освобождается при дубликате ключа; освобождается в `deinit`).

2. **`src/core/hf_tokenizer.zig` (`HfTokenizer`):**
   - Добавить конструктор `initFromGgufBpe(allocator, tokens, merges, token_types) !HfTokenizer`:
     - Заполняет `vocab` (ключ — токен-строка из `tokens[id]`, значение — `u32` ID), `merges` (из `"a b"`, сплит по **первому** ASCII пробелу `' '` — так как в GPT-2 byte-level BPE пробел кодируется как `Ġ` `U+0120`, ASCII `' '` используется исключительно как разделитель пары в `merges`).
     - Точное правило классификации спец-токенов: токен регистрируется в `special_tokens`, `added_tokens_sorted` (сортировка по убыванию длины) **и** `special_first_byte[tok.content[0]] = true` (как в `hf_tokenizer.zig:135-138`) **тогда и только тогда**, когда `token_types.len == tokens.len` и `token_types[id] == 3` (`CONTROL`) или `token_types[id] == 4` (`USER_DEFINED`). Никаких нечётких эвристик по префиксу `<|`.
     - `initFromFile` (`tokenizer.json`) продолжает работать как `--tokenizer <path>` override.
   - Обновить `nextPreTokenEnd`:
     - Включить Unicode combining diacritical marks (`U+0300..U+036F`, например NFD-ударения и разложенную IAST-диакритику) в класс буквенных продолжений, чтобы они не разрывали слово.
     - Единая обработка `U+00A0` (NBSP) как пробельного символа (согласовано с word-splitter в §2.2).
   - Добавить `encodeWithSpans(allocator, text, parse_special: bool) ![]TokenSpan`, где:
     ```zig
     pub const TokenSpan = struct {
         id: u32,
         byte_start: usize,
         byte_end: usize,
         is_special: bool,
     };
     ```
     - При `parse_special == false` (по умолчанию для тела транскрипта в `z-infer score`) `matchAddedToken` **отключён** — литеральная строка `"<|endoftext|>"` в тексте транскрипта кодируется как обычный текст и не может выполнить control-token injection.
     - При `parse_special == true`: special/added-токен получает `[pos, pos + matched.content.len)`, `is_special = true`.
     - Внутри `encodeBpeChunk(chunk)`: каждый исходный байт `chunk[k]` отображается в ровно **1 Unicode codepoint** через `byte_to_unicode[b]`. Следовательно, каждый финальный символ `sym` длиной `M = std.unicode.utf8CountCodepoints(sym)` потребляет **ровно `M` исходных байт** из `chunk`.
     - **Fail-closed при отсутствии символа в словаре:** если `self.vocab.get(sym) == null`, `encodeWithSpans` возвращает `error.UnknownBpeSymbol` (никакого молчаливого пропуска!).
     - **Жёсткий инвариант смежности:** `token[0].byte_start == 0`, `token[k+1].byte_start == token[k].byte_end`, `token[last].byte_end == text.len` (для непустого `text`); несовпадение `cursor != chunk.len` возвращает `error.InvalidBpeSpan`.

---

### 2.2. `CausalLm` Scoring + Standalone `Qwen3LmModel` (Трек `W14-B`)

1. **`src/core/causal_lm.zig`:**
   - Вынести цикл по слоям (`0..self.layers.len`) из `prefill` в приватный helper `prefillLayers(embs, n_tokens) !void` (0 оверхеда на существующие `prefill` и `decodeStepArgmax`).
   - Добавить ленивый scratch-буфер под тайловый `lm_head` (`lm_tile_norm: []f32`, `lm_tile_logits: []f32`), выделяемый **только** при первом вызове `prefillSurprisal` и освобождаемый в `CausalLm.deinit()` (существующие `qwen3_asr` и `higgs_stt` платят **0 байт** доп. RAM).
   - Добавить `pub fn prefillSurprisal(self: *CausalLm, tokens: []const u32, score_from: usize, out_surprisals: []f32) !void`:
     - Валидация: `tokens.len <= self.cfg.max_seq_len`, `score_from >= 1`, `score_from <= tokens.len`, `out_surprisals.len >= tokens.len - score_from`.
     - **Явный early return:** если `tokens.len < 2` или `score_from == tokens.len`, немедленный `return` (без underflow и инвертированных границ цикла).
     - **Контракт KV-кэша (CPU + GPU):** fail-closed `if (self.kv.pos != 0 or self.gpu_kv_ahead) return error.InvalidKvState;`. Перед каждым окном вызывающий код обязан вызывать **`self.resetCache()`** (а не `self.kv.reset()`, чтобы сбрасывать и `gpu_kv_synced_pos`/`gpu_kv_ahead`).
     - Шаг 1: материализовать эмбеддинги `tokens[0..n]` в preallocated `scratch.x_buf` через `embedToken` (проверка `tok < cfg.vocab_size`, иначе `error.TokenOutOfRange`).
     - Шаг 2: вызвать `prefillLayers` → `scratch.x_buf[0 .. n * hidden_dim]` содержит скрытые состояния всех позиций `0..n-1`.
     - Шаг 3: **тайловый `lm_head` с `LM_CHUNK = 64`** (выровнено под тайл `BM = 64` в `metal_gguf.zig`, пиковый буфер для `vocab = 151936`: `64 * 151936 * 4 ≈ 37.09 MiB` / `38.9 MB`):
       - Позиции предсказания `p ∈ [score_from - 1, tokens.len - 2]` (позиция `p` предсказывает `target = tokens[p + 1]`).
       - Пакетами по `b = @min(LM_CHUNK, remaining)`:
         - `rmsNorm(x[p + r], lm_tile_norm[r], final_norm)`
         - `matMulProj(pool, lm_head, lm_tile_logits[0 .. b * vocab_size], lm_tile_norm, ...)` (Metal GPU GEMM для `b >= 8`, CPU fallback для хвоста `b < 8`).
         - Численно стабильный `log_softmax` с **`f64` аккумулятором**:
           ```
           max_l = max_v logits[v]
           lse   = f64(max_l) + ln(sum_v exp(f64(logits[v]) - f64(max_l)))
           surprisal[p + 1 - score_from] = f32(lse - f64(logits[target]))
           ```
           (в **натах**, `>= 0.0`, с проверкой `std.math.isFinite`).

2. **`src/models/qwen3_lm.zig` (новый переиспользуемый модуль):**
   - Загружает стандартный llama.cpp GGUF v3 с `general.architecture == "qwen3"`:
     - Метаданные (через `GenericGguf.getU32` / `getF32`): `qwen3.block_count`, `qwen3.embedding_length`, `qwen3.feed_forward_length`, `qwen3.attention.head_count`, `qwen3.attention.head_count_kv`, `qwen3.attention.key_length` (fallback `embedding_length / head_count`), `qwen3.attention.layer_norm_rms_epsilon` (default `1e-6`), `qwen3.rope.freq_base` (default `1_000_000.0`), `qwen3.context_length`.
     - **Обязательное ограничение `max_seq_len` (защита от OOM):** `CausalLmConfig.max_seq_len = @min(ctx_len, opts.window_tokens)` (как `effective_max_seq` в `qwen3_asr.zig:784-797`). При `window_tokens = 512` и `Qwen3-0.6B-Q8_0`: KV cache `~112 MiB`, scratch `~30 MiB`, `LM_CHUNK=64` буфер `~37.1 MiB`, веса `~640 MiB` → суммарный RSS `< 1.1 GiB` (вместо `~11.8 GiB` при `ctx_len = 40960`).
     - Тензоры загружаются строго через **`g.requireTensor(...)`** (не `getTensor`) с проверкой `tv.data.len > 0` и поддерживаемого `GgmlType` (`Q8_0`, `Q5_0`, `F16`, `F32`; нормы — `F32`/`F16`). На `Q4_0`/`Q4_K`/неизвестных типах — немедленный fail-closed `error.UnsupportedWeightQuant`.
     - `output.weight` опционален (`g.getTensor("output.weight")`): если отсутствует (`tie_word_embeddings = true`) → используется `token_embd.weight`; если присутствует, проверяется `tv.data.len > 0` и поддерживаемый тип.
     - Mmap-регистрацией в Metal целиком управляет `GenericGguf.open`/`deinit` (`qwen3_lm.zig` не вызывает `registerRegion`/`unregisterRegion` повторно).
     - Токенизатор: `HfTokenizer.initFromGgufBpe` по умолчанию; при передаче `tokenizer_json_path` — `HfTokenizer.initFromFile`.
   - **Скользящее окно (`ScoreOptions`) и `prefix_mode`:**
     - Параметры: `window_tokens: usize = 512`, `overlap_tokens: usize = 128`, `threshold: f32 = 4.5`, `prefix_mode: enum { eot, bos, none } = .eot`.
     - Валидация: `window_tokens >= 16`, `overlap_tokens >= 1 and overlap_tokens < window_tokens` (`--overlap 0` отклоняется fail-closed `error.InvalidOptions` / exit 2, гарантируя `score_from >= 1` без underflow и инвариант «каждый токен скорится 1 раз»), `window_tokens <= ctx_len`, `threshold >= 0.0` и `std.math.isFinite(threshold)`.
     - **Префикс документа (симметричный fail-closed через `getU32Opt`):**
       - `.eot` (default): требует `g.getU32Opt("tokenizer.ggml.eos_token_id")` (если `null` — fail-closed `error.MissingPrefixToken`), вставляет 1 служебный токен в позицию `0`.
       - `.bos`: требует `g.getU32Opt("tokenizer.ggml.bos_token_id")` (если `null` — fail-closed `error.MissingPrefixToken`), вставляет 1 служебный токен в позицию `0`.
       - `.none`: без префикса; самый первый токен документа (`idx == 0`) получает `scored = false`.
     - **Окна:**
       - Сегменты документа склеиваются через одиночный `' '` в единый поток (сохраняя межсегментный контекст) и токенизируются с `parse_special = false`.
       - Окно `0`: `tokens[0 .. @min(N, W)]`, `self.lm.resetCache()`, `score_from = 1`.
       - Окно `m >= 1`: `stride = W - overlap`, `self.lm.resetCache()`, `score_from = overlap`.
       - Инвариант: каждый реальный токен документа (кроме `idx == 0` при `.none`) скорится **ровно 1 раз**.
   - **Однозначное правило маппинга токен → слово:**
     - Единый предикат пробельных символов: ASCII `' '`, `'\t'`, `'\n'`, `'\r'` + UTF-8 `U+00A0` (NBSP).
     - Если передан `words[]`: слова склеиваются через `' '` с записью `[word_start, word_end)`. Пустой или чисто-пробельный элемент `words[]` не вызывает падения, получает `n_tokens = 0, scored = false, flagged = false`.
     - Если передан только `text`: разбивается на слова по единому предикату пробельных символов.
     - Для каждого токена `[byte_start, byte_end)`: сдвигаем `content_start` мимо ведущих пробельных символов (единый предикат) в пределах `[byte_start, byte_end)`. Если `content_start == byte_end` (чисто пробельный токен) — пропускаем. Иначе приписываем токен **ровно одному слову** — первому слову `w`, для которого `word_start <= content_start < word_end` (гарантирует отсутствие двойного учёта `n_tokens` и `surprisal_sum`).
     - Метрики на слово: `surprisal_sum`, `surprisal_mean` (`sum / n_scored_tokens`), `surprisal_max`, `n_tokens`, `scored: bool`, `flagged: bool` (`scored and surprisal_mean >= threshold`).
     - Метрики на сегмент: `mean_surprisal`, `max_word_surprisal`, `flagged_words`.

3. **JSON-контракты `z-infer score`:**
   - **Вход (`z-infer-score-in/v1`, лимит `32 MiB`, `--input <path>` или `-` stdin):**
     `{ "segments": [ { "id": 0, "text": "...", "words": ["...", {"w": "...", "s": 1.2, "e": 1.5}] } ] }` (`words` опционально; поля `s`/`e` пробрасываются в выход при наличии).
   - **Выход (`z-infer-score-out/v1`, stdout или `--out <path>`):**
     `{ "schema": "z-infer-score-out/v1", "model": "...", "unit": "nats", "window_tokens": 512, "overlap_tokens": 128, "threshold": 4.5, "prefix_mode": "eot", "segments": [ { "id": 0, "mean_surprisal": ..., "max_word_surprisal": ..., "flagged_words": ..., "words": [ { "index": 0, "w": "...", "surprisal_sum": ..., "surprisal_mean": ..., "surprisal_max": ..., "n_tokens": 1, "scored": true, "flagged": false } ] } ] }`.

---

### 2.3. Segment-Targeted STT (`src/server/segment_stt.zig`, CLI & `z-infer serve`) (Треки `W14-C` + `W14-D`)

1. **Входной контракт (`z-infer-segments/v1`):**
   `{ "segments": [ { "id": 0, "start": 12.40, "end": 19.85 } ] }`
   - **Валидация (fail-closed):**
     - Лимит размера JSON: `32 MiB` для CLI (`segments.len <= 100_000`), **`1 MiB`** для HTTP (`segments.len <= 10_000`, согласовано с `multipart.DEFAULT_MAX_TEXT_BYTES`).
     - Уникальные `id: u64` (`error.DuplicateSegmentId`), конечные `start`/`end` (`std.math.isFinite`), `start >= 0.0`, `end > start` (`error.InvalidSegmentRange`).
     - `pad_ms: u32` (default `150`, диапазон `0..=1000`, иначе `error.InvalidPadding`).

2. **Слайсинг, per-arch лимиты sub-chunking и статусы (`src/server/segment_stt.zig`):**
   - `sample_rate = 16000`, `pad_s = f64(pad_ms) / 1000.0`:
     - `start >= audio_duration_s` → `status = .out_of_range`, `text = ""`.
     - `eff_start_s = @max(0.0, start - pad_s)`, `eff_end_s = @min(audio_duration_s, end + pad_s)`, сэмплы `[floor(eff_start_s * 16000), ceil(eff_end_s * 16000)]` с клампом к `pcm_16k.len`.
     - `s1 <= s0` или `chunking.isDeadSilence(slice)` → `status = .skipped_silence`, `text = ""`.
   - **Per-architecture безопасные пределы окна (без overshoot `splitAudioByEnergy`):**
     - `gigaam`: `24.0 s` (ниже `25.0 s` в `gigaam.zig:476`),
     - `whisper` / `qwen3_asr` / `higgs_stt`: `28.0 s` (ниже `30.0 s` окна Whisper),
     - `cohere_v2`: `33.0 s` (ниже `35.0 s` в `cohere_transcribe.zig:62`).
     - После `chunking.splitAudioByEnergy` выполняется обязательный пост-кламп: любой подчанк длиннее `model_max_sec` дорезается равномерно до строго `<= model_max_sec` (закрывает `max_chunk_sec + search_sec` / `+ 1.0 s` в `chunking.zig:279,308`). Тексты подчанков объединяются через `" "` под **исходным `id`**.
     - **Жёсткий инвариант:** `output.segments.len == input.segments.len` и `output.segments[k].id == input.segments[k].id` в исходном порядке.

3. **Проброс `lang` (`src/server/registry.zig` + `src/main.zig`):**
   - В `ModelScheduler` (`registry.zig:406,483-487`) пробрасывать `lang` в `cohere.transcribe` / `cohere.transcribeBatch` (и в `whisper`, как сейчас).
   - В документации CLI/HTTP явно фиксировать, что `gigaam`, `qwen3_asr` и `higgs_stt` автоопределяют язык и игнорируют `--lang` / `language`.

4. **Выходной контракт (`z-infer-stt-segments/v1`):**
   `{ "schema": "z-infer-stt-segments/v1", "model": "...", "arch": "...", "lang": "ru", "pad_ms": 150, "audio_duration_s": ..., "segments": [ { "id": 0, "start": 12.4, "end": 19.85, "effective_start": 12.25, "effective_end": 20.0, "status": "ok", "text": "...", "elapsed_ms": 412.3 } ] }` (`status ∈ {"ok", "skipped_silence", "out_of_range"}`).

5. **CLI (`src/main.zig`) и HTTP-сервер (`src/server/http.zig`, `src/server/jobs.zig`):**
   - **CLI:**
     - `z-infer stt --model <path> --audio <wav> [--lang <iso>] [--segments <segments.json>] [--pad-ms <0..1000>] [--out <path>] [--threads <N>]`
     - `z-infer score --model <qwen3.gguf> [--tokenizer <tokenizer.json>] --input <json|-> [--out <json>] [--window 512] [--overlap 128] [--threshold 4.5] [--prefix eot|bos|none] [--threads <N>]`
   - **HTTP `POST /v1/audio/transcriptions` (sync):**
     - Опциональные поля `segments_json` и `pad_ms`. При `error.FieldTooLarge` возвращать `413 PAYLOAD_TOO_LARGE` (вместо `400 INVALID_MULTIPART`); при невалидных сегментах — `400 INVALID_SEGMENTS`.
     - При наличии `segments_json`: пропуск `splitChunksSmart`, выделенный сериализатор `formatSegmentTranscriptionJson`, отдающий `id: u64`, `start`, `end`, `effective_start`, `effective_end`, `status`, `text` (не ломая `formatTranscriptionJson` для обычных запросов).
   - **HTTP `POST /v1/audio/jobs` и `POST /v1/audio/jobs/{id}/resume` (resumable jobs):**
     - Используется существующий маршрут **`POST /v1/audio/jobs/{id}/resume`** (никакого нового `/start`).
     - При `error.FieldTooLarge` в `handleCreateJob` (`POST /v1/audio/jobs`) возвращать `413 PAYLOAD_TOO_LARGE` (симметрично `handleTranscribe`).
     - **Атомарная персистентность в `JobsStore.createOrReuseJob` (`src/server/jobs.zig`):**
       - В `createOrReuseJob` передаётся `source_temp_path: ?[]const u8`. **До** `writeMetaAtomicUnlocked` и `self.jobs.put` выполняются: `rename(source_temp_path → {jobs_dir}/{job_id}/source_upload)` (вместо `catch {}` в `http.zig:641`) и атомарная запись (`tmp → fsync → rename`) `{jobs_dir}/{job_id}/job_params.json` (`model`, `language`, `chunk_sec`, `diarize`, `split_on_speaker_change`, `min_speakers`, `max_speakers`, `pad_ms`) и (при наличии `segments_json`) `{jobs_dir}/{job_id}/segments.json`. При ошибке `rename` или записи удаляется временный каталог `{jobs_dir}/{job_id}`, запись не попадает в `self.jobs`, клиент получает `500`.
       - Обратная совместимость `params_hash`: при `segments_json == null` формат прежний; при `segments_json != null` добавляется `:seg=<sha256_hex_canonical>:pad=<pad_ms>`.
       - В `JobsStore` реализован fail-closed `loadJobSegments` (`error.MissingJobSegments`, если `params_hash` содержит `:seg=`, а `segments.json` отсутствует).
       - `POST /v1/audio/jobs/{id}/resume` и post-restart recovery загружают `job_params.json` + `segments.json` (сохраняя оригинальные `model`, `language`, `diarize`, `segments`).
       - `JobsStore.ack` удаляет `"segments.json"` и `"job_params.json"` вместе с `heavy_files`.
     - **Сохранение 1-в-1 `segment.id` при resume (`jobs.zig` + `http.zig`):**
       - Расширить `AsrChunkRecord` / `ChunkJsonWire` обратно-совместимыми опциональными полями: `segment_id: ?u64 = null`, `effective_start: ?f64 = null`, `effective_end: ?f64 = null`, `status: ?[]const u8 = null`.
       - В `runJobWorker` для segment-targeted джобов сохраняются и восстанавливаются **все** строки (включая `skipped_silence` и `out_of_range` с `text == ""`), строго сохраняя `segment_id` и порядок без перенумерации; при записи `result.json` для segment-targeted джобов используется `formatSegmentTranscriptionJson`.

---

## 3. Треки, зависимости и Exclusive File Locks

```
W14-A (gguf.zig + hf_tokenizer.zig) ──► W14-B (causal_lm.zig + qwen3_lm.zig) ──┐
                                                                               ├──► W14-D (Integration: root/main/http/jobs/registry/jobs_sim + E2E + Perf Audit)
W14-C (segment_stt.zig) ───────────────────────────────────────────────────────┘
```

| Трек | Зависимости | Exclusive File Locks | Temp dir (Rule 7) | Содержание |
|---|---|---|---|---|
| **W14-A** | — | `src/core/gguf.zig`, `src/core/hf_tokenizer.zig` | `$TMPDIR/z_infer_target/w14-a` | `Cursor.remaining()` + checked `readString`/`skipValue`; парсинг `tokenizer.ggml.merges` и поэлементного `token_types` в `GenericGguf`; `HfTokenizer.initFromGgufBpe` (`token_type == 3|4`); `nextPreTokenEnd` (combining diacritics + NBSP); `encodeWithSpans(parse_special)` с fail-closed `UnknownBpeSymbol` + unit-тесты. |
| **W14-B** | `W14-A` | `src/core/causal_lm.zig`, `src/models/qwen3_lm.zig` (новый) | `$TMPDIR/z_infer_target/w14-b` | `CausalLm.prefillLayers` + `prefillSurprisal` (ленивый `LM_CHUNK=64`, `f64` LSE, early return `score_from==tokens.len`, проверка `kv.pos==0 && !gpu_kv_ahead`); `Qwen3LmModel` (`max_seq_len = @min(ctx_len, window_tokens)`, `requireTensor`, `resetCache()`, fail-closed `.eot`/`.bos`, однозначный word-mapping, JSON `z-infer-score-{in,out}/v1`) + parity тесты. |
| **W14-C** | — | `src/server/segment_stt.zig` (новый) | `$TMPDIR/z_infer_target/w14-c` | Парсер/валидатор `z-infer-segments/v1` (лимиты CLI `32 MiB`/`100k` и HTTP `1 MiB`/`10k`, `NaN/Inf`, дубликаты `id`, `pad_ms`), слайсинг `pcm_16k`, per-arch лимиты + пост-кламп после `splitAudioByEnergy`, канонический SHA-256 хеш, сериализатор `z-infer-stt-segments/v1` + unit-тесты. |
| **W14-D** | `W14-A`, `W14-B`, `W14-C` | `src/root.zig`, `src/main.zig`, `src/server/http.zig`, `src/server/jobs.zig`, `src/server/registry.zig`, `src/dst/jobs_sim.zig` | `$TMPDIR/z_infer_target/w14-d` | Экспорт `qwen3_lm`/`segment_stt` в `root.zig`; CLI `z-infer score` и `z-infer stt --segments`; проброс `lang` в `registry.zig`; HTTP `segments_json`+`pad_ms` (`413` при `FieldTooLarge`, `formatSegmentTranscriptionJson`, атомарные `job_params.json`/`segments.json` в `JobsStore`, `AsrChunkRecord` resume с сохранением `segment_id`/`status`, `ack` cleanup); `$TMPDIR` и расширение 50-seed `jobs_sim.zig`; E2E + Perf Audit. |

> **Проверка локов:** ни один файл не принадлежит более чем одному треку. `W14-A` и `W14-C` полностью независимы и выполняются параллельно.

---

## 4. Критерии приёмки, Верификация, DST и Perf Audit

### 4.1. Parity и функциональные тесты (Rule 1)
1. **Токенизатор (`W14-A`):**
   - `HfTokenizer.initFromGgufBpe` даёт 100% по-токенный паритет с `tokenizer.json` / Python `AutoTokenizer("Qwen/Qwen3-0.6B")` на EN + RU + IAST (NFC и NFD с `U+0301`) + NBSP + цифры + пунктуация + литеральный `"<|endoftext|>"` (`parse_special=false` vs `true`).
   - Инвариант `encodeWithSpans`: строго смежные `[byte_start, byte_end)` покрывают `[0, text.len)`, `error.UnknownBpeSymbol` на отсутствующем символе, `Cursor` fail-closed на обрезанном/переполненном GGUF.
2. **Surprisal Parity (`W14-B`):**
   - **Синтетический тест (всегда в `zig build test`):** 2-слойная Qwen3-модель — `prefillSurprisal` совпадает с пошаговым CPU `decodeStep` + `log_softmax` (`max_abs_err < 1e-5` nats), проверены `score_from == tokens.len` (early return), `window/overlap`, `.eot`/`.bos` fail-closed при отсутствии ID, `kv.pos != 0` / `gpu_kv_ahead` fail-closed, пустые элементы `words[]`, NBSP, 0 регрессий `prefill`/`decodeStepArgmax`.
   - **Реальный parity-тест (при наличии локального `Qwen3-0.6B-Q8_0.gguf` или `spokenly/cleanup-1-q8_0.gguf`, фикстуры в `$TMPDIR/z_infer_target/w14-fixtures`):**
     - `CPU` vs `Metal GPU` (28 слоёв FP16 GEMM): `mean_abs_err < 1e-2` nats, `p99_abs_err < 5e-2` nats, `0 NaN/Inf` (фактический `max_abs_err` фиксируется в `DEVLOG.md`).
     - `z-infer CPU` vs независимый эталон (`llama.cpp` / Python): `max_abs_err < 5e-3` nats.
     - Sanity-тест на русском предложении с real-word ASR-ошибкой (*«главное не лишиться ухо»* vs *«главное не лишиться уха»*): ошибочное слово получает заметно более высокий `surprisal_mean` и флагается.
3. **Segment-Targeted STT (`W14-C` + `W14-D`):**
   - Unit-тесты `segment_stt.zig`: пустой список, `start < 0`, `end <= start`, `NaN`/`Inf`, дубликат `id`, `pad_ms > 1000`, `start >= audio_dur` (`out_of_range`), тишина (`skipped_silence`), длинный сегмент `> model_max_sec` (проверка пост-клампа `chunk_dur <= model_max_sec` и сохранения одного `id`), лимиты `10_000` (HTTP) / `100_000` (CLI).
   - E2E `z-infer stt --segments` на реальном WAV (`jfk.wav` / RU WAV): выход соответствует `z-infer-stt-segments/v1`, `Silero VAD` не вызывался.
   - Loopback HTTP-тесты `z-infer serve`:
     - `POST /v1/audio/transcriptions` с `segments_json` (`200` с `id/effective_start/effective_end/status`, невалидный → `400 INVALID_SEGMENTS`, превышение `1 MiB` → `413 PAYLOAD_TOO_LARGE`, `cohere` + `language=ru` пробрасывает `ru`).
     - `POST /v1/audio/jobs` с `segments_json` + `auto_start=false` → `POST /v1/audio/jobs/{id}/resume` сохраняет исходные `model`, `language`, `segments`, `segment_id` (включая `skipped_silence` строки!), а другой `segments_json` даёт `409 JOB_PARAMS_MISMATCH`.

### 4.2. DST (Rule 8)
- **`src/core/gguf.zig`, `src/core/hf_tokenizer.zig`, `src/core/causal_lm.zig`, `src/models/qwen3_lm.zig`, `src/server/segment_stt.zig`:** `DST: N/A` — чистый детерминированный stateless/single-pass инференс и парсинг без конкурентного мутабельного состояния.
- **`src/server/jobs.zig` + `src/server/http.zig` + `src/dst/jobs_sim.zig` (ОБЯЗАТЕЛЬНО):**
  - Исправить `jobs_sim.zig:45` с `/tmp/z_infer_target/jobs_sim` на `$TMPDIR/z_infer_target/jobs_sim` (Rule 7).
  - Расширить 50-seed `jobs_sim.zig` напрямую поверх `JobsStore`:
    1. конкурентный `createOrReuseJob` с одинаковым/разным `segments_json` (`params_hash` инвариант),
    2. crash-injection между записью `segments.json`/`job_params.json` и `meta.json` (проверка атомарности + fail-closed `error.MissingJobSegments`),
    3. crash/resume на середине segment-targeted джоба с `skipped_silence` и произвольными `segment_id` (проверка 1-в-1 сохранения всех `segment_id` и статусов после восстановления),
    4. `ack` удаляет `segments.json` и `job_params.json`.
  - `zig build dst` → **0 violations**.

### 4.3. Perf Audit и Quality Gates (Rules 1, 6, 7)
- **Обязательный Perf Audit** на `vedmalex / gemini-4-neon (thought_level: high)` в `ReleaseFast` (Apple M1 16 GB, строго 1 процесс):
  - **Воспроизводимый протокол:** `zig-out/bin/z-infer score --model <Qwen3-0.6B-Q8_0.gguf> --input $TMPDIR/z_infer_target/w14-bench/lecture_8k.json --window 512 --overlap 128` — **1 warmup + 5 runs**, контроль разброса `IQR/med <= 5%`, замер `peak RSS` и `pageins` через `/usr/bin/time -l`.
  - **Разбивка времени:** `layers` vs `lm_head` (`LM_CHUNK = 16 / 32 / 64`) vs `log_softmax`.
  - **Целевые ориентиры:** `<= 10 s` на ~8 000 слов (~15 000 токенов) на Metal GPU, `peak RSS < 1.5 GiB`, `pageins == 0`, 0 регрессий на `CausalLm.prefill` / `decodeStepArgmax`, 0 per-window аллокаций.
- **Quality Gates (строго последовательно, не запускать одновременно на macOS):**
  1. `zig build dst` — 0 violations.
  2. `zig build test --summary all` — 0 fail.
  3. `zig build -Doptimize=ReleaseFast` — 0 warnings/errors.
  4. `zig build release` — exit 0, 0 утечек build-machine путей (`/Users/`, `/tmp/`, `/home/`).
- **DA/LV Gate:** независимая проверка `vedmalex / gemini-helium (thought_level: high)` против `HEAD` до чистого `PASS` (0 открытых замечаний, включая `LOW`).

---

## 5. Риски Wave 14 (к переносу в `RISK_REGISTER.md` при старте)

| ID | Трек | Риск | Вероятность / Влияние | Митигация |
|---|---|---|---|---|
| `W14-R1` | `W14-A` | Несовпадение `HfTokenizer.nextPreTokenEnd` с оригинальным Qwen3 regex на кириллице/цифрах/NFD-диакритике может смещать BPE-границы. | Средняя / Высокое | Обязательный parity-тест `HfTokenizer` против Python `AutoTokenizer("Qwen/Qwen3-0.6B")` на RU+EN+IAST(NFC/NFD)+NBSP+цифры; правка `nextPreTokenEnd` в `W14-A` до старта `W14-B`. |
| `W14-R2` | `W14-B` | `max_seq_len` из `qwen3.context_length` (`40960`) без клампа вызовет ~11.8 GiB RSS; `LM_CHUNK < 64` недогружает `BM=64` тайлы Metal. | Низкая / Критическое | Жёсткий кламп `max_seq_len = @min(ctx_len, opts.window_tokens)` + ленивый `LM_CHUNK = 64` (~37.1 MiB) + замер `peak RSS`/`pageins` на Perf Audit. |
| `W14-R3` | `W14-B` | Разные сборки GGUF `Qwen3` могут опускать `tokenizer.ggml.merges` / `output.weight` или быть квантованы в `Q4_K_M`. | Высокая / Среднее | Поддержка tied `output.weight → token_embd.weight`; fallback `--tokenizer <tokenizer.json>`; строго `requireTensor` + fail-closed `error.UnsupportedWeightQuant`. |
| `W14-R4` | `W14-C` | Микропаддинг `±150 ms` может захватить край соседнего слова; `splitAudioByEnergy` может превысить `model_max_sec`. | Средняя / Среднее | Настраиваемый `--pad-ms` (`0..1000`), возврат `effective_start`/`effective_end` в JSON, per-arch лимиты + обязательный пост-кламп подчанков `<= model_max_sec`. |
| `W14-R5` | `W14-D` | Потеря `segments.json`/`job_params.json` или сбой нумерации `segment_id` при crash/resume в `/v1/audio/jobs`. | Низкая / Высокое | Атомарная запись `job_params.json` и `segments.json` внутри `JobsStore.createOrReuseJob` до `meta.json`; опциональные поля `segment_id`/`status` в `AsrChunkRecord`; fail-closed `error.MissingJobSegments`; 50-seed DST в `jobs_sim.zig`. |
| `W14-R6` | `W14-B/D` | На машине может отсутствовать локальный `Qwen3-0.6B-Q8_0.gguf` к моменту реального parity-теста. | Средняя / Среднее | Синтетические тесты полностью автономны (`zig build test` зелёный без весов); реальный parity/Perf Audit требует локальный `Qwen3-0.6B-Q8_0.gguf` или `spokenly/cleanup-1-q8_0.gguf` (Apache-2.0). |

---

## Приложение A (Справочно, вне скоупа Wave 14): Стыковка с `audio_transcript_check` (Wave 15)

Контракты Wave 14 спроектированы так, чтобы `audio_transcript_check/skills/transcriber-word-sync-qa/scripts/transcript_qa.py` без адаптеров подключал оба контура и писал историю в `_transcriber.qaHistory` внутри `.json`/`.atc`:

- **Контур 1:** `transcript_qa.py` передаёт `segments[{id, text, words}]` в `z-infer score` → получает `surprisal_mean`/`flagged` по каждому `word_idx` → объединяет со статикой (`OOV`/`IPA`) → получает список подозрительных `segment_ids`.
- **Контур 2:** `transcript_qa.py` формирует `z-infer-segments/v1` из подозрительных `segment_ids` (или всех сегментов) → вызывает `z-infer stt --segments` (или `POST /v1/audio/transcriptions` с `segments_json`) контрастной моделью (`Cohere 2.0` ↔ `Qwen3-ASR` ↔ `GigaAM`) → делает посегментный word-diff (`replace`/`delete`/`insert`, нормализация `ё/е`, фильтр `FolderGlossary`).
- **История для будущего `export-lora` (`_transcriber.qaHistory`):** хранит `source_model`, `audio_sha256`, `signals[]`, `surprisal_score`, `hypotheses{model_id: text}`, `status ∈ {suspected, verified_fixed, verified_keep, rejected_bad_audio}` и append-only ревизии правок, что позволит отбирать `verified_fixed` + 25% `clean_replay` для LoRA-дообучения `Qwen3-ASR` и `Cohere Transcribe 2.0`.
