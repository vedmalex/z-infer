# Wave 7 Plan — `z-infer serve` (Pure-Zig OpenAI-совместимый STT/VAD/Diarization HTTP-сервер)

> **Статус:** REVISED после Critic R1 (`REVISE` → учтены все замечания C1–C3, H1–H6, M1–M6, L1–L3) — готов к `PLAN_GATE`  
> **Базовый коммит:** `dc595775` (`z-infer`, Zig `0.17.1`)  
> **Связанные проекты:** `/Users/vedmalex/work/audiobook-studio` (`make stt-server`), `/Users/vedmalex/work/audio_transcript_check` (`http://127.0.0.1:8093/v1`)  
> **Риски:** `R-013`, `R-014`, `R-015`, `R-016` в [RISK_REGISTER.md](../RISK_REGISTER.md)

---

## 1. Цель, архитектурное решение и стратегия миграции

Заменить Python/MLX/whisper.cpp сервер `audiobook-studio/packages/speech/src/stt_max_server.py` (+ `stt_jobs_store.py`) на единый pure-Zig HTTP-сервер **`z-infer serve`** прямо внутри `z-infer`:
- **In-process `ModelScheduler` поверх `ModelManager`:** веса загружаются один раз и переиспользуются между запросами с бюджетным управлением RAM и дренажом активных лизов.
- **Контрактная совместимость по URL и JSON** с `audio_transcript_check` (`http://127.0.0.1:8093/v1`) и `audiobook-studio`.
- **Один бинарник, 0 Python / 0 C++ / 0 MLX:** `make stt-server` в `audiobook-studio` запускает `z-infer serve`.
- **Безопасная миграция (dual-run + rollback):**
  1. Фаза **dual-run**: `z-infer serve` на `127.0.0.1:8093` и (при необходимости) старый Python-сервер через `STT_LEGACY_PYTHON=1` на отдельном порту; schema-diff + сравнение `verbose_json` на 3–5 реальных аудиофрагментах.
  2. Совместимость со старыми `stt-jobs/*/meta.json`: если на диске обнаружен `meta.json` без поддерживаемой версии схемы — явный ответ `410 JOB_SCHEMA_UNSUPPORTED` (никакого молчаливого падения).
  3. **Удаление** `stt_max_server.py`, `stt_jobs_store.py` и дублирующих STT-скриптов из `audiobook-studio` — **только отдельным финальным шагом** после зелёного прогона `audio_transcript_check` и live e2e.
  4. **Rollback:** `git revert` коммита в `audiobook-studio` или `STT_LEGACY_PYTHON=1 make stt-server` (флаг живёт до закрытия фазы dual-run).

---

## 2. Инженерная архитектура (с учётом решений старого сервера и реалий Zig 0.17.1)

### 2.0. Контракт таймстампов и слов (закрывает C1, `R-013`)
На `HEAD` ни одна модель не возвращает `words[]`:

| Модель | Текущий выход на `HEAD` | Выход после Wave 7 | Источник слов (`words_source`) |
|---|---|---|---|
| `whisper-large-v3*` | `![]u8` (`no_timestamps = true`) | **Трек W7-E:** пары timestamp-токенов `t1/t2` (`dt = 0.02s`) → `segments[]` + token-span слова | `"native"` |
| `gigaam-v4-e2e-rnnt` | `{text, tokens, frames}` | Кадры энкодера → интервалы токенов/слов | `"frames"` |
| `qwen3-asr-*`, `cohere-transcribe-*`, `higgs-stt` | `{text, tokens}` | 1 сегмент на чанк (`[offset, end]`); при `word_timestamps=true` — пропорциональная оценка по длине токенов с явной пометкой | `"estimated"` |

**Политика деградации:**
- В JSON-ответе добавляется поле `words_source: "native" | "frames" | "estimated" | "none"`.
- Если запрошен `segment_granularity=word` на модели без нативных/кадровых таймстампов (`words_source == "estimated"` или `"none"`), сервер возвращает **`422 UNSUPPORTED_GRANULARITY`** (не фабрикует фиктивные word-сегменты молча).

### 2.1. Streaming Multipart Upload (до 2 GiB без загрузки в RAM)
- Потоковое чтение HTTP-тела блоками **64 KiB** (поддержка `Content-Length` и `Transfer-Encoding: chunked` через `std.http.Server`).
- `src/server/multipart.zig` держит в памяти 1 блок + перекрытие длины boundary, корректно обрабатывая boundary-подобные байты в бинарном аудио.
- Для `/v1/audio/jobs`: потоковая запись в `<jobs_dir>/.incoming/upload_<hex><ext>` с **вычислением SHA-256 на лету**, ранней отсечкой `Content-Length > max_upload_bytes + 2 MiB` и жёстким лимитом `max_upload_bytes` (default `2 GiB` → `413 PAYLOAD_TOO_LARGE` + удаление файла). Лимит текстовых полей формы — `1 MiB`.

### 2.2. Аудио-нормализация (WAV 16 kHz mono s16, закрывает H2, `R-015`)
- Если загруженный `.wav` уже `16000 Hz, mono, 16-bit PCM`, декодируется напрямую средствами `src/core/audio.zig` **без вызова `ffmpeg`**.
- Для остальных форматов — subprocess `ffmpeg -y -v error -i <src> -ac 1 -ar 16000 -sample_fmt s16 <tmp.wav>` через **pure-Zig API 0.17.1** (`std.process.spawn(io, ...)` без `linkLibC`, без `setpgid`/`killpg`, т.к. `ffmpeg` не форкается) + watchdog-поток с таймаутом `STT_FFMPEG_TIMEOUT_SEC` (default `600s`) и `std.posix.kill(child.id, .TERM)` → 3s → `std.posix.kill(child.id, .KILL)`. Атомарный `fsync → rename` в `source_16k.wav`.

### 2.3. Разделение длинных файлов (Chunking, VAD, Rechunking — закрывает C2)
Модуль `src/server/chunking.zig` — **единый источник нарезки** (один вызов `transcribe()` модели = ровно один чанк, без двойной нарезки):
1. **Энергетическая нарезка (`splitAudioByEnergy`):**
   - RMS по фреймам 20 ms / hop 10 ms.
   - Адаптивный порог тишины: `-36 dB` от P85 ненулевого RMS; если цифровой тишины нет — по P5 с потолком `-24 dB`.
   - **3-уровневый поиск разреза:** Tier 1 (пауза `>= 0.35s`, для Whisper `0.5s` в окне `[target ± search_sec]`, иначе назад до `pos + 0.45 * max_chunk_sec`), Tier 2 (`>= 0.15s`), Tier 3 (минимум скользящей энергии 100 ms).
   - **Без overlap** (`pos = cut`), хвост `< 1.0s` добивается нулями. Целочисленный план в сэмплах (`asr_plan.json`).
2. **Жёсткие инварианты `chunk_sec` (без дублирования внутри моделей):**
   - Для Whisper: `chunk_sec > 30.0` → либо нарезка через встроенный `Silero VAD v6.2.0` на сегменты `<= 30.0s`, либо явный `400 INVALID_CHUNK_SEC` при отключённом VAD.
   - Для Qwen3-ASR / Cohere / GigaAM: в опции `transcribe()` передаётся `max_chunk_secs = chunk_dur` (отключает внутреннюю перенарезку модели); серверный предел `chunk_sec <= 60.0` (`400` при превышении для синхронного запроса или разбиение на чанки `<= 60.0s` в `asr_plan.json`).
   - Таймаут на чанк Whisper: `DEFAULT_WHISPER_CHUNK_TIMEOUT_SEC = 300`.
3. **Пропуск мёртвой тишины:** `max(abs(chunk)) < 1e-6` → пропуск + запись в `skipped_silence_chunks: [{start_s, end_s}]`.
4. **Сдвиг и клиппинг таймстампов:** для каждого сегмента и слова прибавляется `offset` чанка и клиппится в `[offset, end]`.
5. **Перенарезка сегментов по словам (`rechunkSegmentsByWords`):** `segment_granularity` (`auto` | `sentence` cap 140 | `short` cap 80 | `word`), `max_segment_chars` `[1..500]`, разрыв по cap, `.!?` или паузе `>= 0.45s`.

### 2.4. Память и `ModelScheduler` поверх `ModelManager` (закрывает C3, M2, `R-014`)
- `ModelManager` (`src/core/model_manager.zig`) остаётся бюджетным LRU; поверх него в `src/server/registry.zig` вводится **`ModelScheduler`**:
  - `memory_budget_bytes` из `--mem-budget` (default `0.55 × RAM`, ~8.8 GiB на 16 GB машине).
  - Явный учёт `Lease` на каждый in-flight запрос; `unloadAll(kind)` ждёт дренажа активных лизов с таймаутом → при занятости возвращает `503 MODEL_BUSY` + `Retry-After: 5` (обрабатывает `error.LeaseOutstanding`).
  - Перед запуском `Nemotron-3-Diarization` выполняется `unloadAll(.stt)` + дренаж лизов, если суммарный RSS превышает бюджет. `Silero VAD` (~2 MB) может оставаться резидентным.
  - `POST /v1/models/select` возвращает `503 MODEL_SWITCH_BLOCKED_BY_ACTIVE_JOB` + `Retry-After: 5` при активном фоновом джобе.
  - **Обязательный замер RSS (`/usr/bin/time -l`):** для пар `{whisper|qwen3|cohere|gigaam} × nemotron` замерить peak RSS в `ReleaseFast` и зафиксировать числа в `DEVLOG.md`.

### 2.5. Диаризация, Crash-Safe Jobs (`stt-jobs/v1`) и гигиена диска (Rule 7, L1, M5)
- **Диаризация (`src/server/diarize_align.zig`):** `Nemotron-3-Diarization`, сглаживание коротких (`<= 0.30s`) выбросов, `split_on_speaker_change` (default `true`), `speakers`, `diarization_segments`, `diarization_warnings` по `[min_speakers, max_speakers]`.
- **Jobs Store (`src/server/jobs.zig`):**
  - Статусы: `queued`, `running`, `paused`, `interrupted`, `completed`, `failed`, `canceled`.
  - Стадии: `preparing` (0%) → `asr` (0–80% с diarize / 0–95% без) → `diarization` (85%) → `finalizing` (95%) → `done` (100%).
  - Идемпотентность: `client_job_id` + `file_sha256` + `params_hash` (`202` новый / `200 reused: true` / `409 JOB_PARAMS_MISMATCH`).
  - Атомарный `meta.json` (`tmp → fsync → rename`) с `revision`, `ETag: "{job_id}:{revision}"`, `If-None-Match` (`304`), long-poll (`wait_revision`, `timeout_s` clamp `[0.05, 25.0]`).
  - Append-only `asr_chunks.ndjson` с восстановлением битого хвоста (`ftruncate` + `fsync`).
  - `pause` / `resume` / `cancel` / `ack`, boot recovery (`running → interrupted`, очистка `.incoming/`), TTL sweeper (`DEFAULT_SWEEP_INTERVAL_SEC = 1800`, `72h` терминальные / `168h` незавершённые), квоты (`20 GiB` диска, `64` нетерминальных джоба, `16` long-poll waiter'ов).
- **Resource rules (Rule 7):**
  - Default `jobs_dir` в тестах/временных прогонах — `$TMPDIR/z_infer_target/serve`.
  - Disk preflight через `statvfs` перед приёмом upload (отказ `507 JOBS_DISK_QUOTA_EXCEEDED`, если свободного места меньше `max(Content-Length * 2, 1 GiB)`).
  - Graceful shutdown по `SIGINT`/`SIGTERM` с очисткой `.incoming/`.

### 2.6. Модель конкурентности и синхронизации (закрывает H1, H4)
- **Примитив синхронизации:** вынести `SpinFutexLock` из `src/core/model_manager.zig` в публичный **`src/core/sync.zig`** (в Zig 0.17.1 нет `std.Thread.Mutex`).
- **Иерархия локов:** единственный разрешённый вложенный порядок — `engine_lock → jobs_lock`; все остальные пути используют `tryLock` → `503` + `Retry-After: 5`. Добавить `debugCheckInvariants` по образцу `model_manager.zig`.
- **Acceptor и потоки:** `std.Io.net` (`listen`/`accept`, `io` прокидывается из `main(init: std.process.Init).io` в `Server` и через `loader_ctx` в `ModelManager.LoaderFn`), thread-per-connection с cap `N = 8` активных соединений (при превышении `503 SERVICE_UNAVAILABLE`).
- **Сериализация инференса:** все модели стейтфул (KV-cache, `ThreadPool.beginBurst/endBurst`) — инференс сериализуется через `engine_lock` (одна очередь глубиной 1 на активную модель; при занятости `503 MODEL_BUSY` + `Retry-After: 5`).

---

## 3. HTTP-маршруты, поля и JSON-схемы (закрывает H3, M6)

| Метод | Путь | Поведение |
|---|---|---|
| `OPTIONS` | `*` | `204 No Content` + CORS headers |
| `GET` | `/health` | Без токена при `STT_API_KEY`: `{"status":"ok"}`. Иначе: `{status, backend:"z-infer", model, active_model, models, diarization, capabilities}` |
| `GET` | `/v1/models`, `/models` | `{"object":"list","data":[{"id","object":"model","backend","target"}, ...]}` |
| `POST` | `/v1/models/select`, `/models/select` | `{model, preload?}` (`503` при активном джобе) |
| `POST` | `/v1/audio/transcriptions` | `multipart/form-data` или JSON (`audio_base64`/`audio_path`). Поля: `file`, `language`, `model`, `prompt`, `temperature`, `chunk_sec`, `vad`, `vad_threshold`, `diarize`, `min_speakers`, `max_speakers`, `diarize_model`, `diarize_backend`, `response_format` (`json`\|`verbose_json`), `timestamp_granularities[]`, `word_timestamps`, `segment_granularity`, `max_segment_chars`, `split_on_speaker_change` |
| `POST` | `/v1/audio/transcriptions/batch` | JSON `{"items": [...]}` → `{"count": N, "results": [...]}` |
| `POST` | `/v1/audio/diarization` | `multipart/form-data` или JSON (`file`/`audio_base64`/`audio_path`, `segments`, `min_speakers`, `max_speakers`, `diarize_model`, `diarize_backend`, `split_on_speaker_change`) |
| `GET` | `/v1/audio/jobs` | Query: `status`, `client_job_id`, `file_sha256` |
| `POST` | `/v1/audio/jobs` | `multipart/form-data` (`file`, `client_job_id`, `file_sha256`, `auto_start` + поля транскрибации) → `202` / `200 reused: true` |
| `GET` | `/v1/audio/jobs/{job_id}` | `wait_revision`, `timeout_s`, `If-None-Match` → `200` / `304` + `ETag` |
| `GET` | `/v1/audio/jobs/{job_id}/result` | Итоговый JSON (`409` / `410`) |
| `POST` | `/v1/audio/jobs/{job_id}/{resume\|pause\|cancel\|ack}` | Управление джобом |

### 3.1. Golden JSON-схемы ответов
- **Ошибка:** `{"code": "<UPPER_SNAKE>", "error": "<human message>"}`.
- **`verbose_json`:** `{text, segments: [{id, start, end, text, words?: [{word, start, end}], speakerId?, speaker?}], elapsed_s, backend, model, vad_enabled, vad_threshold, chunks_total, skipped_silence_chunks, words_source, diarization_enabled, speakers?, diarization_segments?, diarize_backend?, diarize_model?, diarization_warnings?, task: "transcribe"}`.
- **Job summary:** `{protocol: "stt-jobs/v1", job_id, client_job_id, status, stage, progress, revision, file_sha256, chunks_done, chunks_total, created_at, updated_at, error?}`.
- **Безопасность `audio_path` (M6, осознанное усиление):** разрешается только внутри `--allow-audio-root <dir>` (иначе `403 FORBIDDEN_AUDIO_PATH`); задокументировано в `RISK_REGISTER.md` (`R-016`).
- **Реестр моделей (M1):** auto-discovery по `(magic, general.architecture)` — поддерживает как GGUF v3 (`qwen3-asr-*`, `cohere-transcribe-*`, `gigaam-v4-e2e-rnnt`, `nemotron-diarization`, `higgs-stt`), так и legacy GGML (`whisper-large-v3*`, `silero-vad`).

---

## 4. Декомпозиция на треки (файловые локи, закрывает H5)

| Трек | Файлы | Содержание |
|---|---|---|
| **W7-E** | `src/models/whisper.zig` | Timestamp-декодирование (`no_timestamps = false`, пары `t1/t2`, `dt = 0.02s`) → `segments[]` + token-span слова + паритет-тест на `jfk.wav`. |
| **W7-A** | `src/server/chunking.zig`, `src/server/diarize_align.zig` | Энергетическая нарезка, Silero VAD нарезка, пропуск тишины, сдвиг таймстампов, `rechunkSegmentsByWords`, выравнивание спикеров (`split_on_speaker_change`, warnings). |
| **W7-B** | `src/core/sync.zig`, `src/core/model_manager.zig`, `src/server/multipart.zig`, `src/server/jobs.zig`, `src/dst/jobs_sim.zig` | Экспорт `SpinFutexLock`, streaming multipart (64 KiB, SHA-256, 2 GiB), `JobsStore` + **DST-харнесс `jobs_sim.zig`** (`DST_SEED`, 50 сидов, xor-hash, 6 инвариантов: без двойных терминальных переходов, без дыр в `asr_chunks.ndjson` после `ftruncate`, `active_waiters == 0`, без torn `meta.json`, TTL не трогает acked, детектор deadlock `engine_lock`/`jobs_lock`). |
| **W7-C** | `src/server/registry.zig`, `src/server/http.zig`, `src/main.zig`, `src/root.zig`, `build.zig` | `ModelScheduler`, `(magic, arch)` auto-discovery, HTTP-сервер (`std.Io.net` + `std.http.Server`), все маршруты, CORS, Bearer auth, CLI `z-infer serve`, регистрация `jobs_sim` в `build.zig` + loopback HTTP-тесты + golden schema-diff тесты. |
| **W7-D** | `/Users/vedmalex/work/audiobook-studio/Makefile` | Переключение `make stt-server` на `z-infer serve` + `STT_LEGACY_PYTHON=1` для dual-run. Удаление `stt_max_server.py` / `stt_jobs_store.py` — только после зелёного прогона `audio_transcript_check` и live e2e. |

---

## 5. Критерии приёмки и Quality Gates (закрывает H6, M2, M3, M5, L3)

1. `zig build test` — 0 fail (включая W7-E whisper timestamps, `chunking`, `diarize_align`, `multipart`, `jobs`, `jobs_sim` 50-seed DST с `DST_SEED`, loopback HTTP-тесты и golden `schema-diff`).
2. `zig build release` (`ReleaseSafe`, `strip=true`, 0 build-machine путей) и `zig build -Doptimize=ReleaseFast` — exit 0.
3. **Live e2e гейт (против `127.0.0.1:<port>`):** `202 → 200 reused:true → 409 JOB_PARAMS_MISMATCH → ETag/304 → kill -9 → resume → 410 JOB_ALREADY_ACKED`, проверка `words_source`, проверка `df -h` / `statvfs` preflight.
4. **RSS-бюджет:** `/usr/bin/time -l` для пар `{whisper|qwen3|cohere|gigaam} × nemotron` зафиксирован в `DEVLOG.md`.
5. **Независимый `DA_VERIFY`** (`pi / openrouter/~deepseek/deepseek-flash-latest`), включая `schema-diff` гейт — чистый `PASS` (0 открытых замечаний).
6. `make -C /Users/vedmalex/work/audiobook-studio stt-server` поднимает `z-infer serve` на `127.0.0.1:8093` и проходит прогон тестов `/Users/vedmalex/work/audio_transcript_check`.
