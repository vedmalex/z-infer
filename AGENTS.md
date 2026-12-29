# Agent Instructions — z-infer

> **Канонический шаблон рабочего потока:** [WORKFLOW_TEMPLATE.md](WORKFLOW_TEMPLATE.md)  
> Workflow: https://github.com/vedmalex/workflow | version: 1.2.1  
> **Единственный активный процесс:** [`workflows/wave-coding.md`](workflows/wave-coding.md) через [`skills/workflow-run/SKILL.md`](skills/workflow-run/SKILL.md).  
> **Локальные скиллы и процессы имеют приоритет** над глобальными: `skills/` (подключены относительными symlink `.agents/skills`, `.claude/skills`, `.codex/skills` → `../skills`) и `workflows/`.  
> **Обновление workflow:** по команде «обнови workflow» / «проверь обновления workflow» выполнять **Раздел 6** [WORKFLOW_TEMPLATE.md](WORKFLOW_TEMPLATE.md) (self-update: загрузка релиза в `$TMPDIR`, сверка, fail-closed при коллизиях, синк symlinks, запись в `DEVLOG.md`/`RISK_REGISTER.md`, очистка temp).

## 1. Миссия и ключевые документы

**z-infer** — единый pure-Zig inference-движок (Zig `0.17.1`, **0 C/C++**, **0 Python**, **0 inline `asm`**) для экосистемы `ashtadhyaya`, `bs-search`, `audiobook-studio` и `audio_transcript_check`.

Подключается двумя способами:
1. Как Zig-пакет (`@import("z_infer")`) в downstream-проектах (`ashtadhyaya`, `bs-search` и др.).
2. Как standalone CLI (`z-infer embed`, `z-infer search`, далее `z-infer stt`, `z-infer vad`, `z-infer diarize`).

| Документ | Роль |
|---|---|
| [WORKFLOW_TEMPLATE.md](WORKFLOW_TEMPLATE.md) | Канонический процесс (Rules 1–9, роли, Self-Update) |
| [workflows/wave-coding.md](workflows/wave-coding.md) | Обязательный волновой цикл и Plan Gate |
| [workflows/GUARDS.md](workflows/GUARDS.md), [workflows/ENTITIES.md](workflows/ENTITIES.md) | Гарды и переиспользуемые SM-сущности |
| [DEVLOG.md](DEVLOG.md) | Журнал волн: baseline, коммиты, тесты, вердикты |
| [BACKLOG.md](BACKLOG.md) | Единый бэклог и дорожная карта моделей (Wave 1–23) |
| [README.md](README.md) | Пользовательская документация (CLI, HTTP API, модели, экспорт) |
| [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) | Руководство для ИИ-агентов и downstream-приложений (JSON-контракты, Zig API, выбор моделей) |
| [RISK_REGISTER.md](RISK_REGISTER.md) | Единый реестр рисков, замечаний вне пути и перенесённого бэклога |

## 2. Multi-Agent Wave Workflow, Rules 1–9 и Plan Gate

Все агенты (координатор и субагенты) работают **исключительно** по декларативному волновому workflow (`WORKFLOW_TEMPLATE.md` v1.2.1 + `workflows/`):

- **Разделение ролей:** `исполнитель ≠ проверяющий DA/LV ≠ документатор`. Массовый сбор контекста и чтение нескольких файлов делегируются **Исследователю** ([`research`](skills/research/SKILL.md)), готовящему **Context Pack** с якорями `file:line-range`.
- **Rules 1–9:**
  1. **Rule 1 (Эмпирическая верификация):** все метрики и фиксы подтверждаются запуском команд/тестов и `git rev-parse HEAD`; субагент возвращает ID/цель, изменённые файлы, доказательства, статус (`PASS`/`CONCERNS`/`FAIL`).
  2. **Rule 2 (Нулевая терпимость к потерянным замечаниям):** все замечания DA/LV (включая `LOW`) исправляются до чистого `PASS` (0 открытых); вынос в follow-up — только при объективной необходимости с фиксацией в [RISK_REGISTER.md](RISK_REGISTER.md) и [DEVLOG.md](DEVLOG.md).
  3. **Rule 3 (Контроль прогресса):** реактивные уведомления/таймеры вместо поллинга в цикле.
  4. **Rule 4 (Трассируемость):** по итогам каждой волны — запись в [DEVLOG.md](DEVLOG.md) (дата, SHA, треки/файлы, команды и результаты, вердикт DA/LV, ссылки на риски).
  5. **Rule 5 (Изоляция опасных проверок):** fuzzing/DoS/OOM и недоверенный код — только в изолированных процессах с таймаутом ([`worker-safety`](skills/worker-safety/SKILL.md)).
  6. **Rule 6 (Замкнутый цикл DA/LV):** значимый план/RFC проходит [`adversarial-critic-util`](skills/adversarial-critic-util/SKILL.md) до кода, а код — независимую проверку [`adversarial-verify-util`](skills/adversarial-verify-util/SKILL.md) / [`logic-verification`](skills/logic-verification/SKILL.md) против `HEAD` с циклом `Fix Plan → Fix → повторный DA/LV` до чистого `PASS`.
  7. **Rule 7 (Системный temp и гигиена диска):** сборочные и временные каталоги треков — только в `$TMPDIR/z_infer_target/<track>`, с обязательной очисткой по завершении и проверкой `df -h`.
  8. **Rule 8 (Обязательное DST-покрытие):** конкурентная/стейтфул/поисковая логика (включая `ThreadPool`) покрывается DST с multi-seed прогонами ([`dst-audit`](skills/dst-audit/SKILL.md), [`dst-sim`](skills/dst-sim/SKILL.md), [`dst-log`](skills/dst-log/SKILL.md)); при неприменимости DA/LV фиксирует `DST: N/A (<причина>)`.
  9. **Rule 9 (Явный выбор модели пользователем):** иерархия `task → wave → repo → инспекция моделей среды + grilling`; при отсутствии модели или сомнении в тире — не выбирать самовольно, спросить пользователя.
- **Plan Gate (обязателен):** любая нетривиальная кодовая задача (новая модель/ядро, изменение `>1` файла, рефакторинг, стейтфул/конкурентный баг) ведётся по [`workflows/wave-coding.md`](workflows/wave-coding.md) с `docs/WAVE<N>_PLAN.md` и аппрувом `PLAN_GATE` **до** правок рабочего кода.

## 3. Матрица моделей уровня репозитория (`repo`)

| Роль | Скилл(ы) | Тир | Модель (провайдер / опции) | Зона ответственности |
|---|---|---|---|---|
| **Координатор** | `commit`, `worker-safety`, `workflow-run` | Разработка | `vedmalex` / `gemini-4-neon` | Оркестрация волн, файловые локи, интеграция, атомарные коммиты, `DEVLOG.md` / `RISK_REGISTER.md`, очистка temp. **Делегирование: ON.** |
| **Планировщик / Архитектор** | `workflow-author`, `adversarial-critic-util` | Разработка | `vedmalex` / `gemini-4-neon` | `docs/WAVE<N>_PLAN.md`, декомпозиция, зависимости, критерии приёмки. |
| **Исследователь** | `research` | Разработка | `vedmalex` / `gemini-4-neon` | Read-only контекст и **Context Pack** с якорями `file:line-range`. |
| **Реализатор (Tracks)** | по области | Разработка | `vedmalex` / `gemini-4-neon` | Треки `W<N>-A/B` по RED → GREEN + parity/DST в рамках локов. |
| **Оптимизатор (Perf & Training Audit)** | `performance-optimization-util` (`ZIG_CHECKLIST.md`), `inference-optimisation`, `training-optimisation` | Оптимизация | `vedmalex` / `gemini-4-neon` (`thought_level: high`) | Профилирование и аудит горячих путей инференса (SIMD `@Vector`, Metal, кэш-локальность) + обязательная оптимизация любых Colab-ноутбуков и training-скриптов по `training-optimisation` (скорость L4 + сохранность CU). |
| **DA/LV (Critic & Verifier)** | `adversarial-critic-util`, `adversarial-verify-util`, `logic-verification` | Независимый инстанс | `pi` / `openrouter/~deepseek/deepseek-flash-latest` (`thinking: high`) | Независимый аудит планов (`Critic R1`) и кода против `HEAD` (`DA_VERIFY`), контрпримеры, инварианты, «зубастость» тестов (`PASS`/`CONCERNS`/`FAIL`). |

## 4. Инженерные принципы, Zig 0.17.1 и Quality Gates

- **Toolchain:** Zig `0.17.1` (никакого `-Dincremental` — удалён в 0.17.1).
- **0 C/C++, 0 Python, 0 inline `asm`:** только переносимый Zig `@Vector` (LLVM сам генерит ARM64 NEON `sdot`/`fcvtl`/`fmla`, x86 AVX2/AVX-512, WASM SIMD128).
- **Идиомы Zig 0.17.1** (см. `skills/performance-optimization-util/ZIG_CHECKLIST.md` и `skills/version-lens/`):
  - `std.Thread.Mutex` и `std.once` отсутствуют — для one-shot lazy init использовать 3-состояний `std.atomic.Value(u8)` + `cmpxchgStrong` + `std.atomic.spinLoopHint()`.
  - Для опций сборки всегда `const build_options = @import("build_options");` (никогда `@hasDecl(root, "build_options")`).
  - Не использовать анонимный `const S = struct { var cache ... }` внутри `comptime`-функций, если `S` не ссылается на `comptime`-параметр.
  - `allocator.allocSentinel(u8, len, 0)` вместо `dupeZ`; `@splat(...)` для инициализации массивов; `std.Io.Dir.cwd().openFile` + `std.posix.mmap` для zero-copy чтения весов и индексов.
- **Parity-first и оптимизации (Optimization-by-Design):** строго по `skills/performance-optimization-util/SKILL.md` + `ZIG_CHECKLIST.md`:
  - Условия оптимизации закладываются **сразу в разработку** каждой волны: 0 runtime `@sin`/`@cos` в горячих циклах (`comptime` twiddle/FIR таблицы), SIMD-дружественный layout (`[T, C_pad]` + `@Vector(4/8, f32)` с несколькими независимыми аккумуляторами), sparse-прогон для разреженных фильтров (Mel), stack scratch-буферы без per-frame аллокаций, `O(1)` lock-path в `ModelManager`.
  - Сначала parity-тест против референсной модели (`cos >= 0.999`), затем обязательный Perf Audit на `vedmalex / gemini-4-neon (thought_level: high)` с замером в `ReleaseFast`.
  - **Обязательная оптимизация обучения (`training-optimisation`):** при создании или изменении любых Colab-ноутбуков и скриптов обучения (включая связанный `tts-ipa-pipeline`) обязательно применять [`skills/training-optimisation/SKILL.md`](skills/training-optimisation/SKILL.md) (TF32/BF16, прекэш на SSD, 0 Drive внутри шага, по-эпохное атомарное сохранение + `resume` с `weights_only=False`, живые превью, Matcha-style прогресс с `s/step`/`ETA` + неблокирующий `WORK_DIR/train.log` на Drive каждые 60 с и в `finally:`, `max-wall-minutes` + `AUTO_SHUTDOWN = True`).
- **Ресурсы (Rule 7):** все временные каталоги сборок/бенчмарков — только в `$TMPDIR/z_infer_target/<track>` с очисткой; **не запускать** `zig build test` и `zig build release` одновременно (беречь swap на macOS).
- **Quality Gates:**
  - `zig build test` (поддерживает `-Dtest-filter=<substr>`) — 0 fail.
  - `zig build release` (`ReleaseSafe` + `strip = true` + проверка отсутствия build-machine путей `/Users/`, `/tmp/`, `/home/` в бинарнике) — exit 0.
  - `zig build -Doptimize=ReleaseFast` — сборка без ошибок и предупреждений.
  - Symlinks `.agents/skills`, `.claude/skills`, `.codex/skills` → `../skills` целы.
