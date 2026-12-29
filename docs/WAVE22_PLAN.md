# Wave 22 Plan — Gemma 4 E2B & E4B (`gemma-4-E2B-it` / `gemma-4-E4B-it`) в `z-infer`

> **Статус:** DRAFT (ожидает `PLAN_GATE` от пользователя)
> **Модели:** `google/gemma-4-E2B-it` и `google/gemma-4-E4B-it` (открытые, `gated: false`)
> **Цель:** скачать и конвертировать обе модели в нативный квантованный GGUF (`z-infer`), реализовать быстрый CPU SIMD + Metal GPU inference (completion + chat) и реестр/список локальных LLM-моделей.

---

## 1. Архитектура Gemma 4 E2B / E4B (из `config.json` и `model.safetensors`)

| Параметр | `gemma-4-E2B-it` | `gemma-4-E4B-it` |
|---|---|---|
| `hidden_size` | 1536 | 2560 |
| `num_hidden_layers` | 35 (4:1 SWA/Full) | 42 (5:1 SWA/Full) |
| `num_attention_heads` / `num_kv_heads` | 8 / 1 (MQA) | 8 / 2 (GQA) |
| `head_dim` (SWA) / `global_head_dim` (Full) | 256 / 512 | 256 / 512 |
| `num_kv_shared_layers` | 20 (слои 15..34) | 18 (слои 24..41) |
| `intermediate_size` / `use_double_wide_mlp` | 6144 / `true` (12288 в shared) | 10240 / `false` |
| `hidden_size_per_layer_input` (PLE) | 256 | 256 |
| `vocab_size` (`tie_word_embeddings: true`) | 262 144 | 262 144 |
| `sliding_window` | 512 | 512 |
| `rope_theta` (SWA / Full) | 10 000 / 1 000 000 (`proportional 0.25`) | 10 000 / 1 000 000 (`proportional 0.25`) |
| `hidden_activation` | `gelu_pytorch_tanh` (GeGLU) | `gelu_pytorch_tanh` (GeGLU) |
| `final_logit_softcapping` | 30.0 | 30.0 |
| `layer_scalar` | per-layer scalar | per-layer scalar |

### Особенности архитектуры (отличия от базового `CausalLm`):
1. **Per-Layer Embeddings (PLE):** `embed_tokens_per_layer` (`[V, L*256]`) + `per_layer_model_projection` (`[L*256, H]`) + `per_layer_projection_norm`, внутри каждого слоя `per_layer_input_gate` → GeGLU → `per_layer_projection` → `post_per_layer_input_norm` → residual.
2. **KV-Sharing (`num_kv_shared_layers`):** последние 20 (E2B) / 18 (E4B) слоёв переиспользуют KV-кэш последнего не-shared слоя того же типа (`sliding_attention` или `full_attention`), сокращая память KV-кэша более чем вдвое.
3. **Hybrid Attention:** разные `head_dim` (256 vs 512) и разные `rope_parameters` (default vs proportional 0.25) для sliding vs full слоёв.
4. **4-Norm Transformer Block + `layer_scalar`:** `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm` + умножение выхода слоя на `layer_scalar`.

---

## 2. Стратегия квантизации (минимальная потеря качества под ядра `z-infer`)

`z-infer` уже имеет SIMD (`sdot.4s`) и Metal GPU (`simdgroup_half8x8`) ядра для `Q8_0`, `Q5_0`, `Q4_0`, `F16`.

Рекомендуемая смешанная схема (**`q5_mix`** — минимум потери качества при компактном размере):
- **`embed_tokens` (tied LM head):** `Q8_0` (критично для точности логитов на 262k словаре)
- **Веса слоёв трансформера (`q/k/v/o_proj`, `gate/up/down_proj`, `per_layer_input_gate`, `per_layer_projection`, `per_layer_model_projection`):** `Q5_0` (практически без потери качества относительно FP16)
- **`embed_tokens_per_layer` (PLE lookup table):** `Q4_0` (статическая таблица lookup, отлично переносит 4-bit и экономит ~0.5–1 GB RAM/диска)
- **1D нормы и `layer_scalar`:** `F32`
- **Audio / Vision башни:** **включаются полностью** в GGUF (`audio_tower` ~305M + `vision_tower` ~167M → `Q5_0`, +~325 MB на модель), вместе с `audio_config` и `vision_config` в метаданных GGUF (`gemma4.audio.*`, `gemma4.vision.*`).

### Оценка размеров и гигиена диска (Rule 7 — свободно 22 GiB)
- `models/gemma4_e2b_it_q5mix.gguf`: **~3.38 GB** (полная: text + audio + vision; исходный `model.safetensors` 10.25 GB скачивается в `$TMPDIR/z_infer_target/gemma4_dl/` и удаляется сразу после конвертации).
- `models/gemma4_e4b_it_q5mix.gguf`: **~5.25 GB** (полная: text + audio + vision; исходный `model.safetensors` 15.99 GB скачивается отдельно после очистки E2B и удаляется сразу после конвертации).
- Суммарно на диске останется **~8.6 GB**, пиковое потребление не превысит ~21 GB.

---

## 3. Декомпозиция треков (Wave 22)

- **W22-A (Полный экспортер & Загрузка весов):**
  - `scripts/export_gemma4_gguf.py` — конвертер `google/gemma-4-E{2,4}B-it` (`model.safetensors` + `config.json` + `tokenizer.json`) → **полный мультимодальный** GGUF v3 (`general.architecture = "gemma4"`, включая `language_model`, `audio_tower`, `embed_audio`, `vision_tower`, `embed_vision`) с `--quant q5_mix | q5_0 | q4_0 | q8_0`.
  - Скачивание и конвертация `gemma4_e2b_it_q5mix.gguf` и `gemma4_e4b_it_q5mix.gguf` в `models/` с очисткой `$TMPDIR`.
- **W22-B (Токенизатор & Chat Template):**
  - Расширение `src/core/hf_tokenizer.zig` (или `src/core/gemma_tokenizer.zig`): поддержка SentencePiece-BPE (`▁`) из `tokenizer.json` / GGUF, `encode()` + **`decode()`** (streaming по токенам), мультимодальные спецтокены (`<|image|>`, `<|audio|>`, `<|video|>` / `boi`/`eoi`/`boa`/`eoa`) и форматирование chat-сообщений.
- **W22-C (Ядро Gemma 4 Inference — Text + Multimodal Encoders, CPU SIMD + Metal GPU):**
  - `src/models/gemma4.zig` — `Gemma4Model`: загрузка полного GGUF (`mmap` + Metal), PLE lookup + projection, Hybrid SWA/Full Attention (256/512 `head_dim`, `proportional` RoPE), KV-sharing, GeGLU, 4-Norm + `layer_scalar`, `final_logit_softcapping`.
  - `src/models/gemma4_audio.zig` — `audio_tower` (Conformer + subsampling conv + `embed_audio` проекция, вход: WAV/PCM через наш `src/core/audio.zig`).
  - `src/models/gemma4_vision.zig` — `vision_tower` (patch embedder + ViT encoder + `embed_vision` проекция; вход: изображения PNG/JPEG и нарезанные кадры видео).
  - Sampling: `temperature`, `top_k`, `top_p`, `repeat_penalty`, greedy (`temp=0`).
  - Metal GPU ускорение на базе существующих `metal_gguf.zig` ядер (`matMulQ5_0`, `matMulQ8_0`, `matMulQ4_0`, `matVecBatch`).
- **W22-D (CLI, API и реестр моделей):**
  - `src/main.zig`:
    - `z-infer models` — список доступных локальных моделей в `models/` (архитектура, размер, квантизация, модальности `text/audio/vision`).
    - `z-infer complete --model <path|name> --prompt "..." [--image ...] [--audio ...] [--video ...] [--max-tokens N --temp T --top-p P]` — completion со стримингом токенов.
    - `z-infer chat --model <path|name> [--system "..."] [--image ...] [--audio ...] [--video ...]` — интерактивный и single-turn мультимодальный chat inference.
  - `src/root.zig` + `src/core/model_manager.zig` (`ModelKind.llm`).
- **W22-E (Верификация и Quality Gates):**
  - Unit-тесты (токенизатор encode/decode round-trip, PLE, KV-sharing, proportional RoPE, softcap, sampling).
  - Реальный smoke/parity тест на `models/gemma4_e2b_it_q5mix.gguf` и `models/gemma4_e4b_it_q5mix.gguf` (осмысленный completion + chat на русском и английском + замер `tok/s` в `ReleaseFast`).
  - `zig build test`, `zig build release`, `zig build -Doptimize=ReleaseFast`, `DA_VERIFY` и запись в `DEVLOG.md`.
