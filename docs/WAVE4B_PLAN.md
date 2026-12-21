# Wave 4b Plan — Shared Causal LM Core (`causal_lm.zig`) + Qwen3-ASR (`0.6B` / `1.7B`) (Rev 2 — Post-Critic R1)

```yaml
workflow_state:
  workflow: wave-coding
  wave: W4B
  phase: CLOSED
  plan_gate: APPROVED
  critic_r1: ADDRESSED (CONCERNS -> Rev 2 fixes H1-H7, M1-M7, L1-L5)
  perf_audit: DESIGN_BUILT_IN (PackedAct4 sdot.4s, SIMD conv2dF32, bounded KV, last-token lm_head)
  da_verify: CLOSED (58/58 pass, 0 leaks, prefill==decode, bitwise 1t==4t, R-009 logged)
  dev_model: vedmalex/gemini-4-neon
  perf_model: vedmalex/gemini-4-neon (thought_level=high)
  critic_model: pi/openrouter/~deepseek/deepseek-flash-latest (thinking=high)
```

## 1. Цель и контекст

Реализовать переиспользуемое ядро **Causal LM (Qwen3 / Llama-style)** (`src/core/causal_lm.zig`) и первую Audio-LLM модель на его базе — **`Qwen3-ASR` (`0.6B` / `1.7B`)** (`src/models/qwen3_asr.zig`), совместимую с GGUF v3 чекпоинтами [`handy-computer/transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) (источник спецификации: `transcribe.cpp/src/arch/qwen3_asr/weights.h:15-160` и `qwen3_asr.h:1-117`).

> **Архитектурный выигрыш:** `src/core/causal_lm.zig` (GQA, per-head Q/K-RMSNorm, SwiGLU, NEOX RoPE, Prefill + KV-Cache, tied/untied `lm_head`, `PackedAct4` `sdot.4s` + dynamic tile stealing) сразу закрывает фундамент для **Qwen3-ASR**, **Qwen3-TTS**, **Higgs Audio v3 STT** и **Higgs TTS 3 4B**.

## 2. Треки, зависимости и Exclusive File Locks (H3)

Граф зависимостей:
- `W4B-0` (`conv2dF32` в `src/core/kernels.zig`) и `W4B-A` (`src/core/causal_lm.zig`) — независимы, идут параллельно.
- `W4B-B` (`src/models/qwen3_asr.zig`) — зависит от `W4B-0` и `W4B-A`.
- `Coord` — интеграция `src/root.zig` (`refAllDecls`), `src/main.zig` (одноразовое открытие `GenericGguf` + роутинг по `general.architecture`: `"gigaam"` → `GigaamModel`, `"qwen3_asr"` → `Qwen3AsrModel`, L3), `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md`.

| Трек | Зона ответственности | Exclusive File Locks | Temp Dir (Rule 7) |
|---|---|---|---|
| **W4B-0** | `conv2dF32` (`k=3, stride=2, pad=1`, bias + optional GELU, `@Vector(8, f32)`) | `src/core/kernels.zig` | `$TMPDIR/z_infer_target/w4b-0` |
| **W4B-A** | `src/core/causal_lm.zig` (GQA, QK-RMSNorm, SwiGLU, NEOX RoPE, bounded KV-Cache, prefill + decode) | `src/core/causal_lm.zig` | `$TMPDIR/z_infer_target/w4b-a` |
| **W4B-B** | `src/models/qwen3_asr.zig` (3×Conv2d subsampler, Audio Tower, audio-token injection, byte-level BPE decode) | `src/models/qwen3_asr.zig` | `$TMPDIR/z_infer_target/w4b-b` |
| **Coord** | `refAllDecls`, CLI `z-infer stt` single-open GGUF arch dispatch, журналы | `src/root.zig`, `src/main.zig`, `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `$TMPDIR/z_infer_target/w4b-int` |

## 3. Архитектурные контракты и Optimization-by-Design

### 3.1. `conv2dF32` в `src/core/kernels.zig` (W4B-0 — H3)
- `pub fn conv2dF32(out: []f32, in: []const f32, weight: []const f32, bias: ?[]const f32, in_c: usize, in_h: usize, in_w: usize, out_c: usize, k_h: usize, k_w: usize, stride_h: usize, stride_w: usize, pad_h: usize, pad_w: usize, apply_gelu: bool) void`
- Вход/выход: `[C, H, W]`, веса OIHW `[out_c, in_c, k_h, k_w]`, `@Vector(8, f32)` по `in_w`/`out_w` + юнит-тест против наивной формулы (`< 1e-5`).

### 3.2. `src/core/causal_lm.zig` (W4B-A — H1, H7, M1, M2, M5, L1, L2, L5)
- **`CausalLmConfig`:** `n_layers`, `hidden_dim`, `intermediate_dim`, `n_heads`, `n_kv_heads`, `head_dim` (assert `head_dim % 2 == 0`, L1), `vocab_size`, `max_seq_len` (ограничен `effective_max_seq`, H1), `rms_norm_eps`, `rope_theta`, `use_qk_norm: bool = true`, `tie_word_embeddings: bool = true`.
- **Bounded `KvCache` (H1) + `CausalLmScratch` (M2):**
  - `effective_max_seq = @min(max_position_embeddings, n_audio_tokens + prompt_len + max_new_tokens)` (дефолт `max_new_tokens = 512`, пиковый KV для 0.6B при ~500 токенах ≈ **~112 MiB**, не 9 GiB).
  - `CausalLmScratch` предвыделяется один раз (0 аллокаций в `decodeStep`!).
- **Forward (`prefill` и `decodeStep` — M1, L2, L5):**
  - `prefill(embs, n_tokens) ![]const f32`: проверяет `pos + n_tokens <= max_seq_len` (иначе `error.ContextExceeded`), добавляет к текущему `pos`, материализует `lm_head` **только для последнего токена** (`1 × vocab_size`, экономия ~375×).
  - `decodeStep(emb) ![]const f32`: проверяет `pos + 1 <= max_seq_len`, использует `conformer.WeightMatrix` (`F32`/`F16`/`Q8_0`/`Q5_0`, без лишнего транспонирования для tied `token_embd`, L2), per-head Q/K-RMSNorm, переиспользует `conformer.RopeTable` + `kernels.ropeNeoxInPlace`, Causal GQA online softmax с `kernels.fastExp4`, SwiGLU (`kernels.siluInPlace`), `argmax` с детерминированным tie-breaking (наименьший индекс, L5).
- **Split Numerical Gate (H7):**
  - F32 веса: `prefill` vs token-by-token `decodeStep` → `max_abs_diff < 1e-4` на логитах последнего токена.
  - Потоковая инвариантность: `1 thread == 4 threads` → **побитовое совпадение** (`std.testing.expectEqualSlices`).
- **DST (M5):** `DST: N/A` — детерминированный однозапросный инференс поверх fork-join `ThreadPool` с непересекающимися тайлами (подтверждено `1t == 4t` побитовым тестом).

### 3.3. `src/models/qwen3_asr.zig` (W4B-B — H2, H4, H5, H6, M3, M4, M6)
- **Гиперпараметры (`transcribe.cpp/src/arch/qwen3_asr/weights.h:42-117`):** все размерности (`enc_n_layers`, `enc_d_model`, `enc_n_heads`, `enc_ffn_dim`, `enc_downsample_hidden`, `enc_output_dim`, `dec_n_layers`, `dec_hidden`, `dec_intermediate`, `dec_n_heads`, `dec_n_kv_heads`, `dec_head_dim`, `dec_rms_norm_eps`, `dec_rope_theta`, `audio_token_id`, `eos_token_id`) читаются из GGUF KV (`stt.qwen3_asr.*`), `general.architecture` проверяется строго (`"qwen3_asr"`).
- **Frontend (H4):** переиспользует `audio.computeWhisperLogMel` (`128` mel, `n_fft=400`, `hop=160`, `log10`, `max-8`, `(v+4)/4`, mel-major `[128, n_len]`).
- **Audio Tower (`enc.*`):** `3× kernels.conv2dF32(k=3, stride=2, pad=1, gelu=true)` → flatten `(ds_hidden * mel_ds)` → `conv_out` → `enc_n_layers` bidirectional Transformer (pre-LN `1e-5`, Q/K/V/out с bias, online softmax `fastExp4`, `fc1` + GELU + `fc2`) → `ln_post` → `proj1` + GELU → `proj2` (`→ dec_hidden`).
- **Long-form (H6):** чанкование аудио по `max_chunk_secs = 30.0` + `max_new_tokens = 512`.
- **Byte-level BPE Detokenizer (H5):** полная 256-элементная обратная таблица GPT-2 byte-level BPE (корректно декодирует кириллицу и многобайтовые UTF-8 последовательности, разорванные между токенами) + фильтрация спецтокенов (`im_start`, `im_end`, `eos`, `audio_*`). Юнит-тесты на ASCII, кириллице и разорванном UTF-8.
- **CLI `z-infer stt` (L3):** при `magic == GGUF` открывает `GenericGguf` **один раз**, читает `general.architecture` и передаёт открытый `GenericGguf` в `GigaamModel.initFromGenericGguf` или `Qwen3AsrModel.initFromGenericGguf`.

## 4. Критерии приёмки и Quality Gates

1. `zig build test --summary all` — 0 fail (включая `refAllDecls` для `causal_lm` и `qwen3_asr`, `conv2dF32` vs naive, F32 `prefill == decode < 1e-4`, byte-level BPE Cyrillic/UTF-8 test, synthetic tiny Qwen3-ASR end-to-end + `1t == 4t` bitwise determinism, 0 утечек под `std.testing.allocator`).
2. `zig build dst` — `model_manager_sim` + `aosc_sim`, 0 violations.
3. `zig build release` и `zig build -Doptimize=ReleaseFast` — exit 0.
4. **0 C/C++, 0 Python, 0 inline `asm`** в `src/`.
5. **Perf Audit (`vedmalex / gemini-4-neon`, `thought_level: high`)** + **DA_VERIFY (`pi / openrouter/~deepseek/deepseek-flash-latest`, `thinking: high`)** против `HEAD`.
6. **Реальные веса:** при наличии локального `QWEN3_ASR_GGUF` — parity-тест (`cos >= 0.999` / совпадение транскрипта); до загрузки файла фиксируется в `RISK_REGISTER.md`.
