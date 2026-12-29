# Agent Guide — Использование `z-infer` ИИ-агентами и downstream-проектами

Этот документ предназначен для ИИ-агентов и разработчиков, интегрирующих **`z-infer`** в другие приложения (`ashtadhyaya`, `bs-search`, `audiobook-studio`, `audio_transcript_check` и агентные пайплайны).

---

## 1. Три способа подключения `z-infer`

1. **HTTP API (`z-infer serve`)** — лучший вариант для агентов, Python/JS/Rust-сервисов и OpenAI-совместимых SDK (`http://127.0.0.1:8093/v1`).
2. **CLI (`./zig-out/bin/z-infer ...`)** — для разовых вызовов, скриптов и пайплайнов (все структурированные команды возвращают чистый JSON в `stdout`).
3. **Zig-пакет (`@import("z_infer")`)** — zero-overhead нативная интеграция в Zig-проекты (`0 C/C++`, `0 Python`).

---

## 2. Выбор модели под задачу агента

| Задача агента | Рекомендуемая модель (`models/`) | Интерфейс | Особенности |
|---|---|---|---|
| Сложный диалог, рассуждения, код, tool calling | `gemma4_e4b_it_q5mix.gguf` (5.47 GB) | `chat` / `/v1/chat/completions` | 1-pass Metal GPU, `thinking: true/false`, 128K контекст |
| Быстрый диалог / суммаризация / агентные шаги | `gemma4_e2b_it_q5mix.gguf` (3.45 GB) | `chat` / `/v1/chat/completions` | 1-pass Metal GPU, ~2× быстрее E4B |
| Ультрабыстрый вызов функций / роутинг | `functiongemma_270m_it_q5mix.gguf` (0.20 GB) | `complete` / `chat` (`--no-metal`) | ~33 tok/s на CPU, 0 ms cold-start |
| Семантический поиск, RAG, кластеризация | `embeddinggemma2_q5mix.gguf` (0.58 GB) | `embed2` / `/v1/embeddings` | Matryoshka `768/512/256/128d`, < 150 ms CPU |
| Классификация, роутинг, скоринг за 1 проход | `embeddinggemma2_typed_decision_q5mix.gguf` (0.20 GB) | `decide` / `/v1/decide` | 0 генерации токенов, откалиброванные вероятности |

---

## 3. HTTP API контракты (`http://127.0.0.1:8093/v1`)

Запуск сервера:
```bash
./zig-out/bin/z-infer serve --host 127.0.0.1 --port 8093 --models-dir models
```

### `POST /v1/chat/completions`
```json
{
  "model": "gemma4_e2b_it_q5mix.gguf",
  "messages": [
    {"role": "system", "content": "Отвечай кратко."},
    {"role": "user", "content": "Назови столицу Франции."}
  ],
  "max_tokens": 128,
  "temperature": 0.2,
  "thinking": false
}
```
Ответ:
```json
{
  "object": "chat.completion",
  "model": "gemma4_e2b_it_q5mix.gguf",
  "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "Париж."}, "finish_reason": "stop"}
  ]
}
```

### `POST /v1/completions`
```json
{
  "model": "functiongemma_270m_it_q5mix.gguf",
  "prompt": "The capital of France is",
  "max_tokens": 32,
  "temperature": 0.0
}
```

### `POST /v1/embeddings`
```json
{
  "model": "embeddinggemma2_q5mix.gguf",
  "input": "Paris is the capital of France.",
  "dimensions": 256
}
```
Ответ:
```json
{
  "object": "list",
  "model": "embeddinggemma2_q5mix.gguf",
  "data": [{"object": "embedding", "index": 0, "embedding": [-0.0117, ...]}]
}
```

### `POST /v1/decide` (System-1 Typed Decision)
```json
{
  "model": "embeddinggemma2_typed_decision_q5mix.gguf",
  "state": "Payment failed twice with HTTP 502 on checkout.",
  "question": "Which team should handle this ticket?",
  "type": "choice",
  "options": ["billing", "shipping", "marketing", "engineering"]
}
```
Поддерживаемые `type`: `"choice"`, `"bool"` (или `"noul"` — опции по умолчанию `["no", "yes"]`), `"score"`.
Ответ:
```json
{
  "best": "billing",
  "confidence": 0.42,
  "options": [{"label": "billing", "prob": 0.42}, ...]
}
```

---

## 4. Zig API (`@import("z_infer")`)

```zig
const z_infer = @import("z_infer");

// 1. Gemma 4 LLM (1-pass Metal GPU)
var llm = try z_infer.models.gemma4.Gemma4Model.load(allocator, io, "models/gemma4_e2b_it_q5mix.gguf", 4096, true);
defer llm.deinit();
const ids = try llm.tokenizer.encode(allocator, prompt, true);
defer allocator.free(ids);
var logits: []const f32 = &.{};
for (ids, 0..) |tid, pos| logits = try llm.forwardToken(tid, pos);

// 2. EmbeddingGemma 2 (Matryoshka 768/512/256/128d)
var emb_model = try z_infer.models.embeddinggemma2.EmbeddingGemma2Model.load(allocator, io, "models/embeddinggemma2_q5mix.gguf");
defer emb_model.deinit();
const vec = try emb_model.embedText(allocator, "hello world", 256);
defer allocator.free(vec);

// 3. Typed Decision
var dec = try z_infer.models.embeddinggemma2.TypedDecisionModel.load(allocator, io, "models/embeddinggemma2_typed_decision_q5mix.gguf");
defer dec.deinit();
const probs = try dec.decide(allocator, state, question, .choice, &.{ "yes", "no" });
defer allocator.free(probs);
```

---

## 5. Правила для агентов при работе с `z-infer`
- **Диск и память:** модели загружаются через `mmap` (zero-copy). Не загружайте одновременно `E4B` (5.5 GB) и `E2B` (3.5 GB) в одном процессе на машинах с 16 GB RAM.
- **Cold start Metal GPU:** первый вызов в процессе компилирует MSL-шейдеры (~3.5 с). Для серии запросов используйте `z-infer serve` или держите `Gemma4Model` в памяти.
- **Малые модели (`270M`, `EmbeddingGemma 2`, `Typed Decision`):** для разовых CLI-вызовов быстрее запускать на CPU (`--no-metal`), без ожидания компиляции Metal-шейдеров.
