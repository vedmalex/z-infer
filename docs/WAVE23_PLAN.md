# Wave 23 Plan — `EmbeddingGemma 2`, `Typed Decision`, каталог моделей и OpenAI-совместимые HTTP-эндпоинты в `z-infer serve`

> **Статус:** DRAFT (ожидает `PLAN_GATE`)
> **Базовые модели в `models/`:**
> - `gemma4_e4b_it_q5mix.gguf` (5.47 GB, `text+audio+vision/video`) — уже работает на 1-pass Metal GPU
> - `gemma4_e2b_it_q5mix.gguf` (3.45 GB, `text+audio+vision/video`) — уже работает на 1-pass Metal GPU
> - `functiongemma_270m_it_q5mix.gguf` (0.20 GB, `text`) — уже работает на CPU/Metal GPU
> - `embeddinggemma2_q5mix.gguf` (0.58 GB, `text+audio+vision/video`) — bidirectional encoder (`512d -> 768d` Matryoshka)
> - `embeddinggemma2_typed_decision_q5mix.gguf` (0.20 GB) — `EmbeddingGemma 2` + 8-тензорная `TypedDecisionHead`

---

## 1. Декомпозиция треков

- **W23-A (`src/models/embeddinggemma2.zig`):**
  - `EmbeddingGemma2Model`: загрузка `embeddinggemma2_q5mix.gguf` / `embeddinggemma2_typed_decision_q5mix.gguf`, bidirectional Gemma 4 encoder (`hidden=512`, `ple_block`, `layer_scalar`, Hybrid SWA/Full без causal-маски), mean pooling, `embedding_projection` (`512 -> 768`), L2-нормализация, Matryoshka truncation (`768 / 512 / 256 / 128`).
  - `TypedDecisionModel`: поверх `EmbeddingGemma2Model` + `head.state_proj` (`768->256`), `head.question_proj` (`768->256`), `head.type_emb` (`[3, 256]`), `head.residual.0` (`1024->256`), `head.residual.3` (`256->1`), `temperatures[3]`. Поддержка 3 типов вопросов: `choice`, `bool` (`noul`), `score` → откалиброванные вероятности за 1 forward pass.
- **W23-B (CLI в `src/main.zig`):**
  - Авто-детект `EmbeddingGemma 2` в `z-infer embed` (`--model`, `--text`, `--dims 768|512|256|128`).
  - Новая команда `z-infer decide --model models/embeddinggemma2_typed_decision_q5mix.gguf --state "..." --question "..." --type choice|bool|score [--options "a,b,c"]`.
  - Улучшение `z-infer models` (точное определение `embeddinggemma2` / `typed_decision` / `gemma4` / `functiongemma`).
- **W23-C (Каталог и HTTP API в `src/server/registry.zig` + `src/server/http.zig`):**
  - `GET /v1/models` — единый OpenAI-совместимый каталог всех `.gguf` моделей из `models/` с полями `id`, `object: "model"`, `architecture`, `quant`, `modalities`, `size_bytes`.
  - `POST /v1/chat/completions` — OpenAI-совместимый chat inference на `Gemma4Model` (1-pass Metal GPU, ленивая загрузка + LRU через `ModelManager`).
  - `POST /v1/completions` — OpenAI-совместимый text completion на `Gemma4Model`.
  - `POST /v1/embeddings` — OpenAI-совместимые эмбеддинги на `EmbeddingGemma2Model`.
  - `POST /v1/decide` — Typed Decision API (`state`, `questions[]` → `probabilities[]`).
- **W23-D (Верификация и Quality Gates):**
  - Unit-тесты для `EmbeddingGemma2Model` и `TypedDecisionModel`.
  - Реальный smoke/parity прогон `embed` + `decide` + `GET /v1/models` + `POST /v1/chat/completions` + `POST /v1/embeddings` + `POST /v1/decide`.
  - `zig build test`, `zig build release`, `zig build -Doptimize=ReleaseFast`, коммит и запись в `DEVLOG.md`.
