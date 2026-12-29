# z-infer

**z-infer** — локальный pure-Zig inference-движок (Zig `0.17.1`, **0 C/C++**, **0 Python в рантайме**, **0 inline `asm`**) с ускорением CPU SIMD (`@Vector` / NEON `sdot.4s`) и **Apple Metal GPU** (1-pass unified memory).

Поддерживает:
- **LLM (Chat & Completion, 1-pass Metal GPU):** `Gemma 4 E4B` / `Gemma 4 E2B` (полные `text+audio+vision/video` GGUF, PLE, Hybrid SWA/Full, KV-sharing), `FunctionGemma 270M` (tool calling).
- **Embeddings & Typed Decision:** `EmbeddingGemma 2` (Matryoshka `768/512/256/128d`), `Typed Decision` (`choice` / `bool` / `score` за 1 forward pass), `EmbeddingGemma-300M` v1.
- **Audio (STT / TTS / VAD / Diarization / Phoneme CTC):** `Qwen3-ASR`, `Qwen3-TTS-12Hz`, `Whisper`, `GigaAM v4`, `Cohere Transcribe 2.0`, `Silero VAD`, `Nemotron Diarization`, `Phoneme CTC v2`.
- **Sanskrit ML (Panini Suite):** `panini-morph-v1`, `panini-phon-v1`, `panini-ctx-v1`.

---

## Быстрый старт

### Сборка (Zig 0.17.1)
```bash
zig build -Doptimize=ReleaseFast
```
Бинарник появится в `./zig-out/bin/z-infer`.

### Каталог локальных моделей
```bash
./zig-out/bin/z-infer models
```
Рекомендуемый набор GGUF-моделей в `models/` (квантизация `q5_mix` — минимальная потеря качества):
| Файл | Архитектура | Размер | Назначение |
|---|---|---|---|
| `gemma4_e4b_it_q5mix.gguf` | `gemma4` | 5.47 GB | Основной локальный LLM (chat, completion, reasoning, tool calling, multimodal) |
| `gemma4_e2b_it_q5mix.gguf` | `gemma4` | 3.45 GB | Быстрый локальный LLM (chat, completion, multimodal) |
| `functiongemma_270m_it_q5mix.gguf` | `gemma4` (Gemma 3) | 0.20 GB | Сверхбыстрый роутер и вызов инструментов (~33 tok/s CPU) |
| `embeddinggemma2_q5mix.gguf` | `embeddinggemma2` | 0.58 GB | Мультимодальные эмбеддинги (`768/512/256/128d`) |
| `embeddinggemma2_typed_decision_q5mix.gguf` | `typed_decision` | 0.20 GB | System-1 принятие решений (`choice`, `bool`, `score`) без генерации токенов |

---

## CLI-команды

### Chat (Gemma 4 E2B / E4B, 1-pass Metal GPU)
```bash
./zig-out/bin/z-infer chat \
  --model models/gemma4_e4b_it_q5mix.gguf \
  --prompt "Привет! Назови столицу Франции одним предложением." \
  --max-tokens 128 --temp 0.7
```
Опции: `--system "..."`, `--thinking` (включить reasoning), `--ctx 4096`, `--no-metal`.

### Text Completion
```bash
./zig-out/bin/z-infer complete \
  --model models/gemma4_e2b_it_q5mix.gguf \
  --prompt "The capital of France is" \
  --max-tokens 64 --temp 0
```

### Embeddings (`EmbeddingGemma 2`)
```bash
./zig-out/bin/z-infer embed2 \
  --model models/embeddinggemma2_q5mix.gguf \
  --text "Paris is the capital of France." \
  --dims 256
```

### Typed Decision (`choice` / `bool` / `score`)
```bash
./zig-out/bin/z-infer decide \
  --model models/embeddinggemma2_typed_decision_q5mix.gguf \
  --state "Customer reports payment failed with error 502." \
  --question "Which team should handle this ticket?" \
  --options "billing,shipping,marketing,engineering" \
  --type choice
```

---

## HTTP-сервер (`z-infer serve`)

Запуск OpenAI-совместимого локального сервера на `http://127.0.0.1:8093`:
```bash
./zig-out/bin/z-infer serve --host 127.0.0.1 --port 8093 --models-dir models
```

Доступные эндпоинты:
- `GET /v1/models` — список моделей
- `POST /v1/chat/completions` — чат (`Gemma 4 E2B/E4B`, `FunctionGemma 270M`)
- `POST /v1/completions` — text completion
- `POST /v1/embeddings` — эмбеддинги (`EmbeddingGemma 2`)
- `POST /v1/decide` — Typed Decision (`choice` / `bool` / `score`)
- `POST /v1/audio/transcriptions`, `/v1/audio/diarization`, `/v1/audio/phonemes`, `/v1/audio/speech` — аудио-конвейер

---

## Конвертация моделей HuggingFace → GGUF (`q5_mix`)

```bash
python3 scripts/export_gemma4_gguf.py \
  --hf-repo google/gemma-4-E2B-it \
  --download-clean --quant q5_mix \
  --out models/gemma4_e2b_it_q5mix.gguf
```
Поддерживает докачку при обрыве связи (`--http1.1 -C -`), выбор квантизации (`q5_mix`, `q5_0`, `q4_0`, `q8_0`, `f16`) и модульные флаги (`--text-only`, `--no-audio`, `--no-vision`).

---

## Документация
- **[docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md)** — руководство для ИИ-агентов и downstream-приложений (Zig API, CLI, HTTP JSON-контракты).
- **[AGENTS.md](AGENTS.md)** — внутренний волновой workflow разработки `z-infer`.
- **[BACKLOG.md](BACKLOG.md)** — дорожная карта и журнал завершённых волн.
