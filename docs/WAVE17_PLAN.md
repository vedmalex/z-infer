---
workflow_state:
  workflow: wave-coding
  version: "1.0.0"
  wave: W17
  state: ARCHIVED
  verdict: PASS_DA_R2
  gate_verdict: APPROVED
  revise_count: 3
  updated_at: "2026-12-26"
---

# Wave 17 Plan — Panini Sanskrit ML Suite (`panini-morph-v1`, `panini-phon-v1`, `panini-ctx-v1`) + `128d` Vector Index + Metal GPU Ragged-Batch Encoder в `z-infer`

- **Статус:** `ARCHIVED (PASS)` — `DA_VERIFY R2` на `vedmalex / gemini-helium (thought_level: high)` вынес чистый **`PASS`** (`0 CRITICAL / 0 HIGH / 0 MEDIUM / 0 LOW`, `DST: N/A`), все 4 Quality Gates пройдены (`206/207 tests passed, 1 skipped`, `4/4 DST 0 violations`, `ReleaseFast` & `release` exit 0).
- **Базовый коммит (`z-infer`):** `072a854ceed850193524a2a1e662bd433b589f59` (`main`, Zig `0.17.1`, чистое дерево; baseline `zig build test --summary all` → `171/172 passed, 1 skipped, 0 fail`).
- **Эталонный репозиторий (`ashtadhyaya`, read-only):** `main` @ `eaafd94` (Wave 9–12, модули `src/ml/{gguf,op_schema,morph_infer,phon_embed,ctx_rank}.zig`, `src/semantic_index.zig`).
- **Обученные чекпоинты (локально, read-only для parity и Perf Audit):**
  - `/Users/vedmalex/work/sanskrit-ml-pipeline/checkpoints/full/latest_gguf/panini_morph_v1_{q8_0,f16}.gguf` (`7.6 МБ` / `14 МБ`, `121` тензор)
  - `/Users/vedmalex/work/sanskrit-ml-pipeline/checkpoints/phon/full/latest_gguf/panini_phon_v1_{q8_0,f16}.gguf` (`5.3 МБ` / `10 МБ`, `60` тензоров) + `/Users/vedmalex/work/sanskrit-ml-pipeline/checkpoints/phon/full/phon_index/` (`432 071 × 128` `i8`, `53 МБ`, `i8_scale = 0.482421875`, `ids.jsonl` `40 МБ`, `meta.json`)
  - `/Users/vedmalex/work/sanskrit-ml-pipeline/checkpoints/ctx/full/panini-ctx-v1.{q8_0,f16}.gguf` (`1.9 МБ` / `3.6 МБ`, `43` тензора)
- **Сверка `RISK_REGISTER.md`:** открытые риски `R-001` (`ThreadPool` DST), `R-013..R-015` (Wave 7 server), `W11-R1..R10` (Higgs TTS) не затрагиваются Wave 17 (`ThreadPool` в `src/core/kernels.zig` и `src/server/` не изменяются).
- **Область действия (Scope):** 100% локально внутри `z-infer` (pure-Zig `0.17.1`, `0 C/C++`, `0 Python`, `0 inline asm`). Ноль циклических зависимостей от `ashtadhyaya` (`z-infer` остаётся автономным базовым пакетом `@import("z_infer")`).
- **Временные артефакты (Rule 7):** строго в `$TMPDIR/z_infer_target/w17-<track>` с очисткой по завершении и проверкой `df -h`.
- **Матрица моделей (Rule 9, wave-переопределение DA/LV утверждено Веданта-крит прабху 2026-12-26):**
  - Координатор / Планировщик / Исследователь / Реализаторы (`W17-A..E`): `vedmalex / gemini-4-neon`
  - Perf Audit: `vedmalex / gemini-4-neon (thought_level: high)`
  - Critic / DA / LV (`wave` override): `vedmalex / gemini-helium (thought_level: high)`

---

## 1. Цель и архитектурные границы

Портировать в `z-infer` все три обученные нейросимвольные модели санскрита (`panini-morph-v1`, `panini-phon-v1`, `panini-ctx-v1`) и `128d`/`256d` `i8`/`f16` векторный индекс с поддержкой **обоих бэкендов (CPU `@Vector` + Apple Metal GPU)**:

1. **Единый самодостаточный контракт без циклической зависимости (`z-infer ↛ ashtadhyaya`):**
   - `z-infer` не импортирует `ashtadhyaya` и не дублирует правила грамматики Панини (`morph_search.zig`, `ipa.zig` G2P, `transliteration.zig`).
   - Общие константы схемы `panini-morph-schema/v1` и `panini-ctx-v1` (256-токенный словарь, `NUM_SLOTS = 16`, `SLOT_VOCAB_SIZES`, `SLOT_VOCAB_TOTAL = 192`, `MASK_ID = 7`, `EXPECTED_SCHEMA_SHA256 = "454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676"`) живут в `src/models/panini_common.zig`.
   - Движки принимают сырые SLP1-байты + **опциональные** позиционно-выровненные IPA-признаки (`?[]const [2]?AlignedIpa`, где `AlignedIpa = struct { phoneme_id: u8, coarse_id: u8 }`) либо массив ID 62 фонем IPA (`[]const u8`, `< 62`). Downstream `ashtadhyaya` передаёт точный `aligned_ipa` напрямую из `ipa.renderSlp1PhonemesPositioned` без дублирования G2P, а CLI `z-infer panini` поддерживает `--ipa-ids`, `--slp1` + опциональный `--aligned-ipa-json <path>`, и `--candidates-json <path>`.
   - **Явная оговорка по `<mode_slp1>` и контракту `aligned_ipa` (Critic R1 `HIGH-1`, Critic R2 `MEDIUM-1`):**
     - Вызов `inferSlp1(..., null, opts)` / `embedSlp1(..., null, opts)` (или CLI `--slp1` без `--aligned-ipa-json`) оставляет вспомогательные IPA-эмбеддинги нулевыми и **не эквивалентен** `ashtadhyaya.inferSlp1`/`embedSlp1`, который всегда вычисляет `ipa.renderSlp1PhonemesPositioned`. Полный parity `<mode_slp1>` против `ashtadhyaya` выполняется строго с переданным `aligned_ipa`.
     - При `aligned_ipa != null` его длина **строго** равна `slp1_word.len` (иначе fail-closed `error.InvalidInput` / CLI exit `2`); внутри `inferSlp1`/`embedSlp1` для `i ∈ 0..body_len` (`body_len = @min(slp1_word.len, max_seq_len - 2)`) элемент `aligned_ipa[i]` записывается со сдвигом **`+1`** в позицию `t = i + 1` (т.к. `enc_ids = [MODE_SLP1_ID, body..., EOS_ID]`), а служебные позиции `t = 0` и `t = t_enc - 1` всегда остаются `.{ null, null }`.
2. **CPU vs Metal GPU (осознанное разделение нагрузок):**
   - **CPU (`@Vector` + `sdot.4s`):** минимальная латентность для одиночных запросов `B=1` (`~1–4 мс`, 0 оверхеда на сабмит Metal command buffer и 0 eager-инициализации Metal), полная поддержка `F32`/`F16`/`Q8_0` и `ref_f32`.
   - **Metal GPU (1-pass ragged-batch encoder в `src/core/metal_gguf.zig`):** упаковывает `B` разнодлинных последовательностей `[T_total, d_model]` **без паддинга** в один Metal command buffer и один `waitUntilCompleted`, насыщая тайловые `BM=64` GEMM-ядра для батчевой обработки корпуса (`embedBatch` 432K слов, `inferBatch` морфологии, `rankVerse` по всем словам шлоки за 1 проход `word_enc` + 1 проход `verse_enc`).
3. **Универсальный `128d`/`256d` `MappedVectorIndex`:**
   - Обобщает `src/core/vector_index.zig` на `128d` и `256d` (`i8` + `f16`) с настраиваемым `i8_scale ∈ [1e-6, 16.0]`, безопасным `safeThreshI32` и fail-closed проверкой `meta.json` (`panini-phon-index/v1`), сохраняя 100% обратную совместимость `MappedSemanticIndex` (`256d`, `EmbeddingGemma`).

**Вне скоупа Wave 17:**
- Модификация репозитория `/Users/vedmalex/work/ashtadhyaya` (перевод `ashtadhyaya` на `@import("z_infer")` — отдельный follow-up после релиза Wave 17).
- HTTP-эндпоинты `z-infer serve` для Panini-моделей (`src/server/` не затрагивается).
- Квантование `Q4_0`/`Q4_K`/`Q5_0` для Panini-моделей (контракт Panini GGUF v3 строго `F32`/`F16`/`Q8_0`).
- WASM-таргет внутри `z-infer` (`z-infer` — нативный macOS/Linux движок с `std.posix.mmap` + Metal).

---

## 2. Точная техническая спецификация и контракты

### 2.1. Расширения `src/core/gguf.zig` и `src/core/vector_index.zig` (Трек `W17-A`)

1. **`src/core/gguf.zig`:**
   - Добавить `TensorView.asF16Ptr(self: TensorView) [*]align(1) const f16` (с `std.debug.assert(self.dtype == .f16)`).
   - Усилить `TensorView.numElements` и `TensorView.byteSize`:
     - В `numElements` (сигнатура `error{ Overflow, InvalidTensorShape }!usize`): проверять `self.n_dims >= 1 and self.n_dims <= 4` и `self.dims[i] > 0` (иначе `error.InvalidTensorShape`), с `std.math.mul`.
     - В `byteSize`: для `.q8_0` и `.q5_0` требовать `self.dims[0] % 32 == 0 and ne % 32 == 0` (закрывает `dims = [16, 2]`).
   - Добавить в `TensorView.copyToF32` ветку `.q8_0` (поблочная деквантизация `BlockQ8_0`, с проверкой `self.data.len >= nbytes`).
   - Добавить optional-геттеры в `GenericGguf` (не ломая существующие `getU32(key, default)` / `getF32(key, default)`):
     - `getU32Opt(key) ?u32` (строго `.u32`, без молчаливого усечения `.u64`),
     - `getI32Opt(key) ?i32`, `getF32Opt(key) ?f32`, `getBoolOpt(key) ?bool`, `getU64Opt(key) ?u64`.
   - **Ленивая регистрация малых GGUF в Metal (Critic R1 `MEDIUM-2`):**
     - **Оставить порог `4 * 1024 * 1024` (`4 MiB`) в `GenericGguf.open` без изменений**, чтобы CPU-only CLI, unit-тесты и сканирование каталога в `src/server/registry.zig:278` **не** запускали eager-компиляцию MSL-шейдеров и не занимали слоты `regions[64]`.
     - Добавить метод `pub fn ensureMetalRegistered(self: *const GenericGguf) void`: если `self.owns_mmap` и `self.mapped` задан (и `m.len >= 16 * 1024`), вызывает `metal_gguf.registerMmapRegion(m.ptr, m.len)` (идемпотентно — дубликаты отсекаются внутри `registerRegion`). Panini-модели вызывают `self.file.ensureMetalRegistered()` **только** на пути `opts.use_gpu == true` непосредственно перед GPU-вызовом. `GenericGguf.deinit` уже вызывает `unregisterMmapRegionIfReady` безусловно при `owns_mmap == true`.

2. **`src/core/vector_index.zig`:**
   - Сохранить 100% обратную совместимость `kDims = 256`, `parseNpyHeader`, `searchTopKSlice`, `searchTopKSliceTyped`, `MappedSemanticIndex`, `resolveHitsFromIdsJsonl`.
   - Поле `"kind"` в `phon_index/ids.jsonl` намеренно пропускается через `.ignore_unknown_fields = true` в `IdRecord` (1-в-1 с `ashtadhyaya/src/semantic_index.zig` и существующим `ResolvedHit`, Critic R1 `LOW-2`).
   - Добавить:
     - `pub const kDefaultI8Scale256: f32 = 0.25;`
     - `pub const kDefaultI8Scale128: f32 = 0.35;`
     - Ошибки `Overflow`, `InvalidScale`, `SchemaMismatch`, `InvalidMetaJson`, `UnsupportedIndexDtype`, `CrossModalSearchRejected` (в `SemanticIndexError` / error set загрузчика `meta.json`).
     - `pub fn parseNpyHeaderAnyDim(bytes: []const u8) SemanticIndexError!NpyHeader`: принимает `cols == 128 or cols == 256`, `dtype ∈ {.f16, .i8}`, вся арифметика через `std.math.add`/`std.math.mul` (fail-closed `error.Overflow`, `error.BufferTooSmall`, `error.InvalidNpyShape`).
     - **Безопасная валидация `i8_scale` и `safeThreshI32` (Critic R1 `HIGH-3`, Critic R2 `LOW-1`):**
       - `pub fn validateI8Scale(dtype: NpyDtype, i8_scale: f32) SemanticIndexError!void`: для `.i8` требует `std.math.isFinite(i8_scale) and i8_scale >= 1e-6 and i8_scale <= 16.0` (1-в-1 с `ashtadhyaya/src/semantic_index.zig:216-220`), иначе `error.InvalidScale`.
       - Перенести `safeThreshI32(min_score: f32, i8_score_scale: f32) i32` из `ashtadhyaya/src/semantic_index.zig:224-234` с точными `f32`-границами до `@intFromFloat` (`if (!std.math.isFinite(scaled)) ...; if (scaled >= 2147483648.0) return std.math.maxInt(i32); if (scaled <= -2147483648.0) return std.math.minInt(i32);`, учитывая округление `maxInt(i32)` до `2147483648.0` в `f32`, что исключает панику в `ReleaseSafe` и UB в `ReleaseFast`) и заменить им небезопасные `@intFromFloat(@floor(...))` в `vector_index.zig:222,231`.
     - `pub fn searchTopKSliceDim(comptime D: usize, allocator, data, rows, dtype, i8_scale, query: *const [D]f32, top_k, threads) ![]Hit`:
       - `D == 128 or D == 256` (comptime check).
       - 4-аккумуляторные SIMD-ядра `dotF32F16Dim(D, ...)` (`@Vector(8, f16)` → `@Vector(8, f32)` `@mulAdd`) и `dotI8I8Dim(D, ...)` (`@Vector(32, i8)` `sdot.4s` через `kernels.dot32i8`).
       - Динамическое квантование запроса `query` в `[D]i8` с `max_abs / 127.0`, масштабирование результата на `(max_abs / 127.0) * (i8_scale / 127.0)` (1-в-1 с `ashtadhyaya/src/semantic_index.zig:329-344`).
       - Многопоточный скан по чанкам `4096` строк с детерминированным tie-breaking (`score` по убыванию, при равенстве `row` по возрастанию).
     - `pub const MappedVectorIndex`: `open(io, path, i8_scale)`, `deinit(io)`, `searchTopK128(allocator, query, top_k, threads)`, `searchTopK256(allocator, query, top_k, threads)`.
     - **`PhonIndexMeta` и fail-closed валидация `meta.json` (Critic R1 `HIGH-2`):**
       - `pub const PhonEmbedMode = enum { ipa, slp1 };`
       - `pub const PhonIndexMeta = struct { dims: usize, dtype: NpyDtype, has_i8: bool, has_f16: bool, i8_scale: f32, rows: usize, embed_mode: PhonEmbedMode };`
       - `pub fn loadPhonIndexMeta(allocator, io, dir_path, expected_schema_sha256) !PhonIndexMeta`: парсит `<dir>/meta.json` (лимит `64 KiB`), fail-closed проверяет:
         - `schema_version == "panini-phon-index/v1"`,
         - `dims ∈ {128, 256}`,
         - `dtype ∈ {"i8", "fp16", "f16"}` и `available_dtypes` (непустой массив, элементы только из `{"i8", "fp16", "f16"}`, выставляет `has_i8` / `has_f16`),
         - `embed_mode ∈ {"ipa", "slp1"}` (иначе `error.InvalidMetaJson`),
         - `i8_scale` проходит `validateI8Scale(.i8, i8_scale)` (если `has_i8`),
         - `model_schema_sha256 == expected_schema_sha256`,
         - `rows > 0`.
       - Хелпер имени файла индекса (1-в-1 с `ashtadhyaya/src/ml/phonetic_search_cli.zig:274-277`): `phonetic_{dims}d_i8.npy` для `.i8` и **`phonetic_{dims}d_fp16.npy`** для `.f16`.

---

### 2.2. Metal GPU Ragged-Batch Encoder в `src/core/metal_gguf.zig` (Трек `W17-B`)

Переиспользует существующие верифицированные MSL-ядра (`gguf_rmsnorm_rows`, `gguf_q8_0_{gemm_sg,matvec}`, `gguf_f16_{gemm_sg,matvec}`, `gguf_swiglu_inplace`, `gguf_axpy_inplace`) и добавляет **два** компактных MSL-ядра + `ParamPacker.pushU32` + один публичный 1-pass метод:

1. **Новые структуры параметров и дескрипторов (`src/core/metal_gguf.zig`):**
   ```zig
   pub const PaniniEncGpuConfig = struct {
       d_model: usize,
       d_ff: usize,
       n_heads: usize,
       head_dim: usize,
       max_pos: usize,
       rms_eps: f32,
   };

   pub const PaniniLayerDesc = struct {
       attn_norm: []const f32,
       attn_q: WeightDesc,
       attn_k: WeightDesc,
       attn_v: WeightDesc,
       attn_o: WeightDesc,
       ffn_norm: []const f32,
       ffn_gate: WeightDesc,
       ffn_up: WeightDesc,
       ffn_down: WeightDesc,
   };
   ```
   - Все веса `WeightDesc` имеют `kind ∈ {.q8_0, .f16}` (при наличии `.f32` весов модель использует точный CPU-путь).
   - Добавить `ParamPacker.pushU32(self: *ParamPacker, slice: []const u32) usize` (выравнивание 256 байт, аналогично `push([]const f32)`).

2. **Новые MSL-ядра:**
   - **`gguf_rope_ragged`:**
     - Буферы: `q`, `k`, `cos_buf [max_pos, head_dim/2]`, `sin_buf [max_pos, head_dim/2]`, `token_pos [T_total]` (`uint`), `RaggedRopeParams { t_total: u32, n_heads: u32, head_dim: u32, max_pos: u32 }`.
     - Grid `(t_total, n_heads, 1)`, TG `(32, 1, 1)`. Для каждого `(t, h)` читает `pos = token_pos[t]` (guard `if (pos >= p.max_pos) return;`) и применяет NeoX RoPE (`q0*c - q1*s`, `q0*s + q1*c`) к `q` и `k` in-place.
   - **`gguf_bidir_attn_ragged`:**
     - Буферы: `q`, `k`, `v`, `out`, `token_seq_id [T_total]`, `seq_offsets [B]`, `seq_lens [B]`, `RaggedAttnParams { t_total: u32, n_seqs: u32, n_heads: u32, head_dim: u32, scale: f32 }`.
     - Grid `(t_total, n_heads, 1)`, TG `(32, 1, 1)`. Для `(tq, h)` читает `b = token_seq_id[tq]` (`if (b >= p.n_seqs) return;`), `start = seq_offsets[b]`, `len = seq_lens[b]`, и выполняет online-softmax scaled dot-product attention по `tk ∈ [start, start + len)` (идентично `gguf_bidir_attn`, поддержка `head_dim <= 256` через `q_reg[8]`/`o_reg[8]`, включая `head_dim = 32` для morph/phon и `head_dim = 48` для ctx).

3. **Публичный метод `runPaniniEncoderRagged` (`MetalGgufMacos` + stub `return false` в `MetalGgufStub`, Critic R1 `MEDIUM-1`):**
   ```zig
   pub fn runPaniniEncoderRagged(
       self: *MetalGgufMacos,
       x_in: []const f32,
       x_out: []f32,
       t_total: usize,
       seq_offsets: []const u32,
       seq_lens: []const u32,
       token_seq_id: []const u32,
       token_pos: []const u32,
       cfg: PaniniEncGpuConfig,
       layers: []const PaniniLayerDesc,
       final_norm: []const f32,
       rope_cos: []const f32,
       rope_sin: []const f32,
   ) bool
   ```
   - **Строгая fail-closed host-валидация ДО захвата `self.lock` / GPU dispatch (Critic R1 `MEDIUM-1`):**
     - `t_total > 0`, `layers.len > 0`, `seq_offsets.len > 0`, `seq_offsets.len == seq_lens.len`, `token_seq_id.len == t_total`, `token_pos.len == t_total`.
     - Проверка `u32`-границ и отсутствия переполнения (через `std.math.cast(u32, ...)` и `std.math.mul(usize, ...)`): `t_total <= maxInt(u32)`, `seq_offsets.len <= maxInt(u32)`, `cfg.d_model <= maxInt(u32)`, `cfg.d_ff <= maxInt(u32)`, `cfg.n_heads <= maxInt(u32)`, `cfg.max_pos <= maxInt(u32)`, `td = t_total * cfg.d_model <= maxInt(u32)`, `tff = t_total * cfg.d_ff <= maxInt(u32)`.
     - Геометрия и выравнивание `float4`: `cfg.head_dim > 0 and cfg.head_dim <= 256 and cfg.head_dim % 2 == 0`, `cfg.n_heads * cfg.head_dim == cfg.d_model`, `cfg.d_model % 4 == 0`, `cfg.d_ff % 4 == 0`; для каждого слоя проверка `attn_norm.len == cfg.d_model`, `ffn_norm.len == cfg.d_model`, соответствие `out_dim`/`in_dim` каждого из 7 `WeightDesc`, и для `.q8_0` дополнительно `in_dim % 32 == 0`.
     - Размеры буферов (Critic R2 `LOW-3`): `x_in.len >= td`, `x_out.len >= td`, `final_norm.len == cfg.d_model`, `rope_elems = std.math.mul(usize, cfg.max_pos, cfg.head_dim / 2) catch return false`, `rope_cos.len >= rope_elems`, `rope_sin.len >= rope_elems`.
     - **Инвариант плотной непересекающейся ragged-упаковки (checked `usize`/`u64` без `u32` overflow):**
       - `running: usize = 0`; для каждого `b ∈ 0..seq_offsets.len`: `seq_lens[b] >= 1`, `@as(usize, seq_offsets[b]) == running`, `running = std.math.add(usize, running, @as(usize, seq_lens[b])) catch return false;` — в конце строго `running == t_total`.
       - Для каждого `t ∈ 0..t_total`: `b = @as(usize, token_seq_id[t]) < seq_offsets.len`, `start = @as(usize, seq_offsets[b])`, `end = start + @as(usize, seq_lens[b])`, `t >= start and t < end`, `token_pos[t] < cfg.max_pos`.
   - **1 CommandBuffer, 0 промежуточных CPU-копий:**
     - Один `workspace_buf` со строго **256-байтным выравниванием (`align256`) каждого суббуфера** (`x`, `norm`, `q`, `k`, `v`, `attn_out`, `proj`, `ffn_gate`, `ffn_up`, гарантирует 16B-выравнивание для `float4*` в `gguf_q8_0_gemm_sg`/`gguf_q8_0_matvec`) + один `params_buf` с учётом всех 256B-выровненных `f32`-срезов (`final_norm`, `rope_cos`, `rope_sin`, `layers[*].{attn_norm,ffn_norm}`) и всех `u32`-срезов (`seq_offsets`, `seq_lens`, `token_seq_id`, `token_pos` через `ParamPacker.pushU32`).
     - Для каждого слоя `0..layers.len`: `RMSNorm` → `Q/K/V` (`encodeWeightMatMul`, `BM=64` GEMM при `t_total >= 8`) → `gguf_rope_ragged` → `gguf_bidir_attn_ragged` → `O` → `axpy(+1)` → `RMSNorm` → `gate/up` → `gguf_swiglu_inplace` → `down` → `axpy(+1)`.
     - Финальный `RMSNorm` → `commit` → 1× `waitUntilCompleted` → копирование `x_out`.
   - **Unit-тесты в `metal_gguf.zig` (Critic R1 `LOW-3`):**
     - Ragged-batch `B = 3` (`[5, 11, 7]`) для **четырёх** геометрий (`Q8_0` и `F16`):
       1. `d_model = 64, n_heads = 4, head_dim = 16, d_ff = 128`,
       2. `d_model = 256, n_heads = 8, head_dim = 32, d_ff = 768` (точная форма `panini-morph-v1` / `panini-phon-v1`),
       3. `d_model = 192, n_heads = 4, head_dim = 48, d_ff = 512` (точная форма `panini-ctx-v1`, не степень двойки),
       4. `d_model = 96, n_heads = 4, head_dim = 24, d_ff = 224` (`% 32 == 0`, но `in_dim % 64 != 0` и `out_dim % 64 != 0`).
     - Проверка `max_abs_diff < 1e-3` vs CPU, 0 кросс-утечки между последовательностями батча (пертурбация `b=1` не меняет `b=0, 2` побитово), fail-closed возврат `false` на `seq_offsets` overflow (`0xFFFF_FFFF + 1`), `seq_lens[b] == 0`, разрыве/перекрытии `seq_offsets`, OOB `token_pos`/`token_seq_id`.

---

### 2.3. Общее ядро Panini + `panini-morph-v1` (Трек `W17-C`)

1. **`src/models/panini_common.zig` (новый):**
   - **Константы схемы (`panini-morph-schema/v1` + `panini-ctx-v1`):**
     - `SCHEMA_VERSION_MORPH = "panini-morph-schema/v1"`
     - `SCHEMA_VERSION_CTX = "panini-ctx-v1"`
     - `EXPECTED_SCHEMA_SHA256 = "454fa4cb1fb5b3c767628ef435efc792c522d5b5a03ea0575898eb4d39fe5676"`
     - `VOCAB_SIZE = 256`, `LEMMA_VOCAB_SIZE = 128`, `IPA_VOCAB_SIZE = 63`, `COARSE_VOCAB_SIZE = 15`, `IPA_COUNT = 62`, `COARSE_COUNT = 14`.
     - `PAD_ID = 0`, `BOS_ID = 1`, `EOS_ID = 2`, `UNK_ID = 3`, `MODE_SLP1_ID = 4`, `MODE_IPA_ID = 5`, `SEP_ID = 6`, `MASK_ID = 7`, `SLP1_MIN = 32`, `SLP1_MAX = 126`, `IPA_OFFSET = 128`, `COARSE_OFFSET = 192`.
     - `NUM_SLOTS = 16`, `SLOT_VOCAB_SIZES = [16]usize{ 16, 13, 9, 4, 4, 12, 11, 4, 4, 25, 25, 46, 5, 4, 7, 3 }`, `SLOT_OFFSETS` (comptime), `SLOT_VOCAB_TOTAL == 192` (comptime assert), `OP_TAG_NAMES[16]`.
   - **Типы входов:**
     ```zig
     pub const MAX_ALIGNED_PHONEMES: usize = 2;
     pub const AlignedIpa = struct {
         phoneme_id: u8, // 0..61
         coarse_id: u8,  // 0..13
     };
     ```
   - **Математика, квантование и адаптеры к `src/core/kernels.zig` (Critic R1 `LOW-2`):**
     - `quantizeRowQ8_0Safe`, `quantizeMatrixPacked4Safe` (32-lane finiteness check `(v - v) == 0`, `f16` scale rounding до `1/d`, clamp `[-127, 127]`).
     - `linearExactVec`, `linearBatch` (поддержка `F32`, `F16`, `Q8_0`):
       - `.q8_0` → `kernels.matMulPacked4Range` / `kernels.matVecQ8_0Range` / `kernels.matMulQ8_0F32Range` / `kernels.dotQ8_0F32`,
       - `.f16` → адаптер к точной сигнатуре `kernels.matMulF16F32Range(y_out, y_stride, w_mat, x_mat, n_tokens, in_dim, row_start, row_end)` (`kernels.zig:1424`) и `kernels.dotF16F32(w, x[0..in_dim])` (`kernels.zig:1395`),
       - `.f32` → локальный unaligned `@Vector(8, f32)` `dotF32Unaligned` / `matMulF32Range`.
     - Локальный unaligned `addBiasInPlace(dst: []f32, bias: [*]align(1) const f32)` (т.к. `kernels.addBiasInPlace` принимает `[]const f32`, а GGUF `TensorView.asF32Ptr()` имеет `align(1)`).
     - `embeddingLookup`, `embeddingLookupAdd` (поддержка `F32`, `F16`, `Q8_0` через `kernels.dequantizeRowQ8_0`).
     - `siluMulInPlace`, `softmaxInPlace`, `logSoftmaxInPlace`, `addResidualInPlace`, `l2NormalizeSafe` (`eps = 1e-12`, NaN/Inf → нули), `topKSlotIds` / `argmaxU8` (детерминированный tie-break по возрастающему ID, NaN ниже всех конечных).
   - **Fail-closed валидаторы GGUF-тензоров:**
     - `require1DF32(g, name, ne0)`: требует `n_dims == 1`, `dims[0] == ne0`, `dtype == .f32`, `data.len >= ne0 * 4`.
     - `require2DWeight(g, name, ne0, ne1)`: требует `n_dims == 2`, `dims[0] == ne0`, `dims[1] == ne1`, `dtype ∈ {.f32, .f16, .q8_0}`, для `.q8_0` дополнительно `ne0 % 32 == 0`, `data.len >= byteSize`.
     - `tensorToMetalDesc(tv, out_dim, in_dim) ?metal_gguf.WeightDesc`: возвращает `null` для `.f32`.
   - **Общий двунаправленный энкодер:**
     - `EncLayerWeights` (`attn_norm`, `attn_q/k/v/o`, `ffn_norm`, `ffn_gate/up/down`).
     - `precomputeRopeTables(allocator, max_pos, head_dim, rope_theta)` (`f64` `pow` → `f32` `@cos`/`@sin`).
     - `runEncoderCpu(aa, x_in, x_out, t_len, cfg, layers, final_norm, rope_cos, rope_sin, ref_f32)`
     - `runEncoderRagged(aa, file: *const gguf.GenericGguf, x_in, x_out, t_total, seq_offsets, seq_lens, token_seq_id, token_pos, cfg, layers, final_norm, rope_cos, rope_sin, use_gpu, ref_f32)`:
       - Если `use_gpu and !ref_f32` и все слои `.q8_0`/`.f16` и `metal_gguf.global()` доступен → вызывает `file.ensureMetalRegistered()` и `gpu.runPaniniEncoderRagged(...)`; при возврате `false` (или `!use_gpu` / `ref_f32` / `.f32` веса / non-macOS) детерминированно выполняет по-последовательностный `runEncoderCpu` по `[seq_offsets[b] .. +seq_lens[b]]`.

2. **`src/models/panini_morph.zig` (новый):**
   - `PaniniMorphModel`: `init(allocator, io, path)`, `initFromBytes(allocator, bytes)`, `deinit()`.
   - Fail-closed загрузка метаданных (`general.architecture == "panini_morph"`, `panini_morph.schema_version == "panini-morph-schema/v1"`, `panini_morph.schema_sha256 == EXPECTED_SCHEMA_SHA256`, вся геометрия, `enc_layers ∈ 1..32`, `dec_layers ∈ 1..16`, `max_seq_len ∈ 4..256`, `num_op_slots == 16`, `vocab_size == 256`, `lemma_vocab_size == 128`, `ipa_vocab_size == 63`, `coarse_vocab_size == 15`) и всех `7 + 32 + 9*enc_layers + 14*dec_layers` тензоров (`121` для v1).
   - Опции: `InferOptions = struct { beam_size: usize = 4, max_len: usize = 48, ref_f32: bool = false, use_gpu: bool = false }` (валидация `beam_size ∈ 1..8`, `max_len >= 1`; в декодере инвариант `max_steps = @min(opts.max_len, c.max_seq_len - 1) <= 255` под фиксированный `[256]u8` буфер луча, Critic R1 `LOW-2`).
   - Публичные методы (потокобезопасные на `*const PaniniMorphModel`):
     - `inferSlp1(allocator, slp1_word, aligned_ipa: ?[]const [2]?AlignedIpa, opts) !InferResult` (`<mode_slp1>`; при `aligned_ipa != null` fail-closed проверяет `aligned_ipa.?.len == slp1_word.len`, `phoneme_id < 62`, `coarse_id < 14`, и раскладывает `aligned_ipa.?[i]` для `i < body_len` со сдвигом **`+1`** в `t = i + 1`, оставляя `t = 0` и `t = t_enc - 1` равными `.{ null, null }`).
     - `inferIpa(allocator, phoneme_ids: []const u8, opts) !InferResult` (`<mode_ipa>`, валидирует `id < 62`, вспомогательные IPA-эмбеддинги строго обнулены).
     - `inferBatch(allocator, items: []const MorphInputItem, opts) ![]InferResult`: упаковывает все `items` в один ragged-тензор `[T_total, d_model]`, прогоняет весь `enc_layers` за **1 вызов `runEncoderRagged`** (Metal GPU при `opts.use_gpu`), затем для каждого элемента выполняет attention-pooling → 16 `op_head` → KV-cached beam search char-decoder (`cross_attn` без RoPE, `self_attn` с RoPE и ping-pong KV-кэшем).
   - **Точное правило tie-break и `NaN`-порядка в beam search (Critic R1 `MEDIUM-3`, Critic R2 `LOW-1`):** сортировка кандидатов строго 1-в-1 с `ashtadhyaya/src/ml/morph_infer.zig:1468-1476` (присвоения `.order` на `1380, 1440, 1458`): `NaN`-оценки всегда помещаются в конец (`a_nan and b_nan => a.order < b.order`, `a_nan => false`, `b_nan => true`), среди конечных — по убыванию `score`, при равенстве — по возрастанию `order` (сначала завершённые лучи, затем активные × возрастающий ID токена из `topKSlotIds`).

---

### 2.4. `panini-phon-v1` и `panini-ctx-v1` (Трек `W17-D`)

1. **`src/models/panini_phon.zig` (новый):**
   - `PaniniPhonModel`: `init(allocator, io, path)`, `initFromBytes(allocator, bytes)`, `deinit()`.
   - Fail-closed загрузка (`general.architecture == "panini_phon"`, `panini_phon.schema_version == "panini-morph-schema/v1"`, `panini_phon.schema_sha256 == EXPECTED_SCHEMA_SHA256`, `embed_dim ∈ {128, 256}`, геометрия, все `6 + 9*enc_layers` тензоров — `60` для v1).
   - Опции: `EmbedOptions = struct { ref_f32: bool = false, use_gpu: bool = false }`.
   - Публичные методы (потокобезопасные на `*const PaniniPhonModel`):
     - `embedSlp1(allocator, slp1_word, aligned_ipa: ?[]const [2]?AlignedIpa, opts) !EmbedResult` (тот же контракт `aligned_ipa.?.len == slp1_word.len` и сдвиг `+1` в `t = i + 1` для `i < body_len`, что и в `panini_morph.inferSlp1`)
     - `embedIpa(allocator, phoneme_ids: []const u8, opts) !EmbedResult` (валидация `id < 62`)
     - `embedBatch(allocator, items: []const PhonInputItem, opts) ![]EmbedResult`: ragged-batch прогон `enc_layers` за 1 вызов `runEncoderRagged` (Metal GPU при `opts.use_gpu`, без паддинга) → attention-pooling → `phon_proj` → `l2NormalizeSafe`.

2. **`src/models/panini_ctx.zig` (новый):**
   - `PaniniCtxModel`: `init(allocator, io, path)`, `initFromBytes(allocator, bytes)`, `deinit()`.
   - Fail-closed загрузка (`general.architecture == "panini_ctx"`, `panini_ctx.schema_version == "panini-ctx-v1"`, `panini_ctx.schema_sha256 == EXPECTED_SCHEMA_SHA256`, `word_layers ∈ 1..16`, `verse_layers ∈ 1..16`, `max_words ∈ 1..256`, `max_word_len ∈ 1..256`, `vocab_size == 256`, `num_slots == 16`, `slot_vocab_total == 192`, все `7 + 9*(word_layers + verse_layers)` тензоров — `43` для v1, с точными именами `word_enc.blk.{l}.attn_output.weight` / `verse_enc.blk.{l}.attn_output.weight`).
   - Опции: `RankOptions = struct { ref_f32: bool = false, use_gpu: bool = false, mask_pos: ?usize = null }`.
   - **Явные граничные правила (Critic R1 `LOW-1`, 1-в-1 с `ashtadhyaya/src/ml/ctx_rank.zig:126-138,486-487,521`):**
     - `tokenizeWord`: пустое слово `""` кодируется как `[UNK_ID]` (`seq_len == 1 >= 1`, что исключает пустые последовательности в `word_enc` и деление на 0 в mean-pool); не-ASCII / управляющие байты вне `32..126` → `UNK_ID`, усечение до `max_word_len`.
     - `t_words = @min(verse_words.len, config.max_words)`: если `t_words == 0`, возвращается `error.InvalidInput`. В `rankPosition`: если `target_pos >= t_words` → `error.InvalidInput`. В `rankVerse`: если **любой** `q` в `queries` имеет `q.pos >= t_words` → fail-closed `error.InvalidInput` (и каждый `cand.op_slots[s] < SLOT_VOCAB_SIZES[s]`, иначе `error.InvalidSlotValue`).
     - `opts.mask_pos`: если `mask_pos >= t_words` — молча игнорируется (1-в-1 с `ashtadhyaya`); если `mask_pos < t_words` — слово `mask_pos` заменяется на `[MASK_ID = 7]` в общем `h_words` (в `rankVerse` маска действует на общий контекст всех позиций данного вызова).
   - Публичные методы (потокобезопасные на `*const PaniniCtxModel`):
     - `rankPosition(allocator, verse_words, target_pos, candidates, opts) !RankResult`
     - `rankVerse(allocator, verse_words, queries: []const PositionQuery, opts) ![]RankResult`: упаковывает все `T = t_words` слов шлоки в **один ragged-батч** и прогоняет `word_enc` **один раз** (`runEncoderRagged` на Metal GPU или CPU) → mean-pool по каждому слову → `h_words[0..T]` → прогоняет `verse_enc` **один раз** → скорит все `queries`.

---

### 2.5. Экспорт, CLI `z-infer panini` и интеграция (Трек `W17-E`)

1. **`src/root.zig`:**
   - Добавить `models.{panini_common, panini_morph, panini_phon, panini_ctx}`, top-level реэкспорты и `std.testing.refAllDecls(...)`.
2. **`src/main.zig`:**
   - Обновить `usage` и добавить подкоманду `panini`:
     - `z-infer panini morph --model <gguf> (--slp1 <word> [--aligned-ipa-json <path>] | --ipa-ids <csv>) [--beam-size <1..8>] [--max-len <1..63>] [--gpu] [--ref-f32]`
     - `z-infer panini phon --model <gguf> (--slp1 <word> [--aligned-ipa-json <path>] | --ipa-ids <csv>) [--index-dir <dir>] [--dtype i8|f16] [--allow-cross-modal] [--top-k <n>] [--threads <n>] [--gpu] [--ref-f32]` (по умолчанию `--dtype i8`, как в `ashtadhyaya/src/ml/phonetic_search_cli.zig:30`)
     - `z-infer panini ctx --model <gguf> --candidates-json <path> [--mask-pos <n>] [--gpu] [--ref-f32]`
   - **Контракты CLI (с учётом Critic R1 `HIGH-1`, `HIGH-2`, `LOW-2` и Critic R2 `MEDIUM-1`, `LOW-2`):**
     - `--ipa-ids <csv>`: запятая-разделённые `u8` ID из `0..61` (пустой/вне диапазона → exit 2).
     - `--aligned-ipa-json <path>` (лимит `1 MiB`, допустим только вместе с `--slp1`): JSON-массив длины **строго `slp1_word.len`** по позициям SLP1-байт `[[[phoneme_id, coarse_id], ...], ...]`; на каждую позицию допускается **`0..2` пары** (`[]` — отсутствие выровненной фонемы на данном байте; `> 2` пар, элемент длины `!= 2`, нецелое значение, `phoneme_id >= 62`, `coarse_id >= 14` или длина внешнего массива `!= slp1_word.len` → fail-closed exit `2`). Внутри `inferSlp1`/`embedSlp1` для `i < body_len` раскладывается в `t = i + 1` (позиции `0` и `t_enc - 1` всегда `.{ null, null }`).
     - `--max-len`: строгий диапазон `1..63` (как в `ashtadhyaya/src/ml/morph_infer_cli.zig:178-181`, иначе exit 2).
     - `--candidates-json <path>` (лимит `16 MiB`): точный JSON-формат `ashtadhyaya/src/ml/ctx_rank_cli.zig` (`{ "verse_words": [...], "positions": [ { "pos": 0, "candidates": [ { "lemma": "...", "op_slots": [16 u8] } ] } ] }`), использует `rankVerse`.
     - `--index-dir <dir>` для `panini phon`:
       1. Вызывает `loadPhonIndexMeta` (fail-closed по `schema_version`, `dims`, `available_dtypes`, `embed_mode`, `i8_scale`, `model_schema_sha256`, `rows`).
       2. Проверяет, что запрошенный `--dtype` (по умолчанию `i8`) присутствует в `available_dtypes` (иначе fail-closed exit 1).
       3. Проверяет совпадение режима запроса (`--ipa-ids` → `.ipa`, `--slp1` → `.slp1`) с `meta.embed_mode`; при несовпадении **fail-closed exit 2**, если не передан явный `--allow-cross-modal`.
       4. Открывает `phonetic_{dims}d_i8.npy` или **`phonetic_{dims}d_fp16.npy`** через `MappedVectorIndex`, проверяет `idx.dims == meta.dims`, `idx.rows == meta.rows` **и `idx.dtype == requested_dtype`** (1-в-1 с `ashtadhyaya/src/ml/phonetic_search_cli.zig:287`, иначе fail-closed exit `1`), ищет top-K и резолвит `ids.jsonl` через `resolveHitsFromIdsJsonl`, выводя JSON `panini-phon-search/v1`.
     - Все ошибки CLI-аргументов → сообщение в `stderr` + exit `2`; ошибки модели/индекса → чистый JSON-конверт `status: "error"` + exit `1`.

---

## 3. Треки, зависимости и Exclusive File Locks

```text
W17-A (gguf.zig + vector_index.zig) ──┐
                                      ├──► W17-C (panini_common.zig + panini_morph.zig) ──► W17-D (panini_phon.zig + panini_ctx.zig) ──► W17-E (root.zig + main.zig + Parity + Perf)
W17-B (metal_gguf.zig ragged GPU) ────┘
```

| Трек | Зависимости | Exclusive File Locks | Temp dir (Rule 7) | Содержание |
|---|---|---|---|---|
| **W17-A** | — | `src/core/gguf.zig`, `src/core/vector_index.zig` | `$TMPDIR/z_infer_target/w17-a` | `asF16Ptr`, `get*Opt`, `copyToF32(.q8_0)`, строгий `numElements`/`byteSize` (`ne0 % 32 == 0`), `ensureMetalRegistered` (порог `4 MiB` в `open` сохранён); `128d`/`256d` `MappedVectorIndex`, `parseNpyHeaderAnyDim`, `validateI8Scale` (`[1e-6, 16.0]`), `safeThreshI32`, `searchTopKSliceDim`, `loadPhonIndexMeta` (`fp16`, `available_dtypes`, `embed_mode`) + unit-тесты. |
| **W17-B** | — | `src/core/metal_gguf.zig` | `$TMPDIR/z_infer_target/w17-b` | `ParamPacker.pushU32`, MSL-ядра `gguf_rope_ragged` и `gguf_bidir_attn_ragged`, 1-pass `runPaniniEncoderRagged` (+ stub) с полной checked `u32`/ragged/alignment валидацией + unit-тесты (`head_dim=16,32,48,24`, `% 64 != 0`, 0 кросс-утечки, fail-closed OOB/overflow). |
| **W17-C** | `W17-A`, `W17-B` | `src/models/panini_common.zig` (новый), `src/models/panini_morph.zig` (новый) | `$TMPDIR/z_infer_target/w17-c` | Схема `panini-morph-schema/v1`, безопасное квантование, адаптеры `kernels.zig`, общие CPU/GPU ragged-энкодеры с ленивым `ensureMetalRegistered()`, `PaniniMorphModel` (single + batch + KV-cached beam decoder с `a.order < b.order` tie-break) + synthetic `F32`/`F16`/`Q8_0` & KV-equivalence & GPU parity unit-тесты. |
| **W17-D** | `W17-C` | `src/models/panini_phon.zig` (новый), `src/models/panini_ctx.zig` (новый) | `$TMPDIR/z_infer_target/w17-d` | `PaniniPhonModel` (single + batch, `128d`/`256d`, `l2NormalizeSafe`) + `PaniniCtxModel` (`rankPosition` + single-pass `rankVerse` с тестами `""`, `verse_words > max_words`, `mask_pos`) + synthetic `F32`/`F16`/`Q8_0` & GPU parity unit-тесты. |
| **W17-E** | `W17-A..D` | `src/root.zig`, `src/main.zig` | `$TMPDIR/z_infer_target/w17-e` | Экспорт и `refAllDecls` в `root.zig`; CLI `z-infer panini morph|phon|ctx` (`--aligned-ipa-json`, `--allow-cross-modal`, `--max-len 1..63`, `fp16`) + unit-тесты парсера; реальный parity-прогон (вкл. отдельный процесс `Z_INFER_CPU=1`) против 3 чекпоинтов `sanskrit-ml-pipeline` и `ashtadhyaya`; Perf Audit. |
| **Coord** | `W17-E` | `DEVLOG.md`, `BACKLOG.md`, `RISK_REGISTER.md` | `$TMPDIR/z_infer_target/w17-int` | Quality Gates (`test`, `dst`, `ReleaseFast`, `release`), DA/LV Gate (`gemini-helium`), финальный коммит, очистка `$TMPDIR/z_infer_target/w17-*` и `df -h`. |

> **Проверка локов:** ни один файл не принадлежит более чем одному треку. `W17-A` и `W17-B` полностью независимы и выполняются параллельно.

---

## 4. Критерии приёмки, Верификация, DST и Perf Audit

### 4.1. Синтетические unit-тесты (всегда в `zig build test`, 0 внешних файлов)
1. **`W17-A`:**
   - `gguf.zig`: `asF16Ptr`, `getU32Opt`/`getF32Opt`, `copyToF32` `.q8_0`, fail-closed `dims = [16, 2]` `.q8_0`, `n_dims == 0`, `dims[i] == 0`.
   - `vector_index.zig`: `128d` & `256d` (`i8` & `f16`), `validateI8Scale` fail-closed на `0`, `-0.1`, `1e-30`, `16.5`, `NaN`, `Inf`; `safeThreshI32` на экстремальных `min_score`/`i8_score_scale` без паники; `Overflow`; точный top-K vs brute-force; `MappedVectorIndex` + `loadPhonIndexMeta` fail-closed на неверный `schema_sha256`, `embed_mode`, `available_dtypes`.
2. **`W17-B`:**
   - `metal_gguf.zig`: `runPaniniEncoderRagged` на `B=3` (`[5, 11, 7]`) для `head_dim = 16`, `head_dim = 32` (`d=256, d_ff=768`), `head_dim = 48` (`d=192, d_ff=512`), `head_dim = 24` (`d=96, d_ff=224`, `% 64 != 0`), для `Q8_0` и `F16`: `max_abs_diff < 1e-3` vs CPU; тест на 0 кросс-утечки между последовательностями батча; fail-closed возврат `false` на `seq_offsets` `u32` overflow, `seq_lens[b] == 0`, разрывы/перекрытия, OOB `token_pos`/`token_seq_id`.
3. **`W17-C` / `W17-D`:** synthetic GGUF v3 builders для `panini_morph`, `panini_phon`, `panini_ctx` (`F32`, `F16`, `Q8_0`):
   - Fail-closed на неверные `architecture`, `schema_version`, `schema_sha256`, `embed_dim`, обрезанные тензоры, OOB `phoneme_id >= 62`, OOB `coarse_id >= 14`, `aligned_ipa.?.len != slp1_word.len` (`error.InvalidInput`), OOB `op_slots[s]`, `beam_size == 0 || > 8`.
   - `aligned_ipa` / `--aligned-ipa-json` (Critic R3 `LOW-2`): проверка сдвига `+1` (`aligned_ipa[i]` попадает в `t = i + 1`, а `t = 0` и `t = t_enc - 1` строго `.{ null, null }`), валидного пустого элемента `[]` (0 фонем на позицию), а в unit-тестах парсера `W17-E` — fail-closed отклонение длины `!= slp1_word.len`, `> 2` пар на позицию, пары длины `!= 2`, нецелых значений и `--aligned-ipa-json` без `--slp1`.
   - `panini_morph`: эквивалентность KV-cached decoder vs uncached full forward (`max_abs_diff < 1e-4`), `a.order < b.order` tie-break при равных `log_prob`, `inferBatch` == `infer*` (`max_abs_diff < 1e-4`), GPU vs CPU `ref_f32` (`max_abs_diff < 1e-3`).
   - `panini_phon`: `||v||_2 == 1.0 ± 1e-5`, `embedBatch` == `embed*`, GPU vs CPU `ref_f32` (`cos >= 0.9999`, `max_abs_diff < 1e-3`).
   - `panini_ctx`: `rankVerse` == `rankPosition` (`max_abs_diff < 1e-5`), пустое слово `""`, усечение `verse_words.len > max_words` + fail-closed `q.pos >= t_words`, `mask_pos` (`< t_words` и `>= t_words`), GPU vs CPU `ref_f32` (`max_abs_diff < 1e-3`).
   - 0 утечек памяти под `std.testing.allocator`.

### 4.2. Real-Weights Parity (Rule 1, против обученных чекпоинтов и `ashtadhyaya`)
Прогоняется на всех 3 реальных моделях (`F16` и `Q8_0`, CPU `ref_f32`, CPU `PackedAct4`, Metal GPU; прогон с `Z_INFER_CPU=1` — **строго отдельным процессом**, Critic R1 `LOW-3`):
1. **`panini-morph-v1` (Critic R1 `HIGH-1`, DA_VERIFY R1 `MEDIUM`):**
   - **(a) `<mode_ipa>` (`--ipa-ids`):** на IPA-последовательностях слов `rAmeRa`, `gacCati`, `Darmakzetre`, `karmaRi` — 100% совпадение top-1/top-4 лемм и 16 слотов `op_argmax`, `max_abs_diff < 1e-4` (CPU vs `ashtadhyaya`), на Metal GPU (`half8x8` MMA на 6 слоях) `op_logits max_abs_diff <= 1e-2` (при `use_gpu && !ref_f32` на `Q8_0` авторегрессионный декодер работает на CPU с `PackedAct4`-активациями, что даёт ожидаемый разброс `beam log_prob <= 0.06` при 100% совпадении top-4 лемм и 16/16 `op_argmax`).
   - **(b) `<mode_slp1>` с предвычисленным `aligned_ipa` (`--slp1` + `--aligned-ipa-json`, фикстура из `ashtadhyaya`):** 100% совпадение top-1/top-4 лемм и 16 слотов `op_argmax`, `max_abs_diff < 1e-4` (CPU vs `ashtadhyaya`), `op_logits max_abs_diff <= 1e-2` (Metal GPU vs CPU `ref_f32`).
2. **`panini-phon-v1` + `phon_index/` (`432 071 × 128` `i8`):**
   - На контрольных `<mode_ipa>`-запросах (`--ipa-ids`, совпадает с `meta.embed_mode == "ipa"`): `cos >= 0.9999` (CPU vs `ashtadhyaya`), `cos >= 0.9995` (Metal GPU vs CPU `ref_f32`), совпадение top-5 хитов (`entry_id`, `key_slp1`, `score ± 1e-4`) с `ashtadhyaya phonetic-search`, 100% совпадение `embedBatch(B=64)` vs одиночных вызовов.
   - На `<mode_slp1>` с `--aligned-ipa-json`: `cos >= 0.9999` (CPU vs `ashtadhyaya`).
   - Проверка fail-closed CLI: `--slp1` + `--index-dir` без `--allow-cross-modal` завершается с exit `2`; `--dtype f16` на индексе только с `["i8"]` завершается с exit `1`.
3. **`panini-ctx-v1` (DA_VERIFY R1 `MEDIUM`):** на БГ 2.47 (`karmaRi eva aDikAraH te`) и БГ 1.1 (через `--candidates-json`, сгенерированный из `ashtadhyaya`) — точное совпадение `best_idx`, логитов `max_abs_diff < 1e-4` (CPU vs `ashtadhyaya`), на Metal GPU (`half8x8` MMA) `max_abs_diff <= 2e-3` по логитам и `<= 1e-4` по вероятностям `probs`, подтверждение `karma` loc.sg (`~0.978`) и `yuṣmad` gen.sg (`~0.526`).

### 4.3. DST (Rule 8)
- **`DST: N/A`** — все новые модули (`panini_common`, `panini_morph`, `panini_phon`, `panini_ctx`, `MappedVectorIndex`, `runPaniniEncoderRagged`) представляют собой детерминированный stateless read-only инференс и поиск без разделяемого мутабельного состояния и конкурентных конечных автоматов (`ThreadPool` в `kernels.zig` и `src/server/` не изменяются; `metal_gguf.zig` использует существующую блокировку `self.lock` на время command buffer).
- Существующий `zig build dst` (4 симуляции) обязан оставаться `0 violations`.

### 4.4. Perf Audit и Quality Gates (Rules 1, 6, 7)
- **Обязательный Perf Audit** (`vedmalex / gemini-4-neon`, `thought_level: high`, `ReleaseFast`, Apple M1 16 GB, строго 1 процесс, 1 warmup + 5 runs, `IQR/med <= 5%`, `/usr/bin/time -l` peak RSS и `pageins == 0`):
  - `panini-phon-v1` (`Q8_0`): CPU `B=1` vs CPU `B=64` vs Metal GPU `B=64`/`B=128` (слов/сек и мс/слово).
  - `panini-morph-v1` (`Q8_0`): CPU `B=1` (цель `<= 4.2 мс/слово`) vs Metal GPU `B=64` encoder.
  - `panini-ctx-v1` (`Q8_0`): `rankVerse` CPU vs Metal GPU (мс/шлоку).
  - `phon_index/` (`432 071 × 128` `i8`): `MappedVectorIndex.searchTopK128` (4 потока, цель `< 2.0 мс/запрос`).
  - Проверка отсутствия eager Metal init на CPU-only вызове (`--gpu` не задан).
- **Quality Gates (строго последовательно на macOS):**
  1. `zig build dst` — 0 violations.
  2. `zig build test --summary all` — 0 fail.
  3. `zig build -Doptimize=ReleaseFast` — 0 warnings/errors.
  4. `zig build release` — exit 0, 0 build-machine путей (`/Users/`, `/tmp/`, `/home/`).
- **DA/LV Gate:** независимая проверка `vedmalex / gemini-helium (thought_level: high)` против `HEAD` до чистого `PASS` (0 открытых замечаний, включая `LOW`).

---

## 5. Риски Wave 17 (к переносу в `RISK_REGISTER.md` при старте)

| ID | Трек | Риск | Вероятность / Влияние | Митигация |
|---|---|---|---|---|
| `W17-R1` | `W17-A` | Усиление `TensorView.numElements`/`byteSize` (`dims[0] % 32 == 0`) может затронуть существующий синтетический тест `z-infer` с нестандартной 2D-формой. | Низкая / Среднее | Проверка полным `zig build test --summary all` сразу в `W17-A` (в Critic R1 подтверждено, что все текущие callers используют выводимый error set и не имеют `dims == 0`). |
| `W17-R2` | `W17-A/B` | Ленивая регистрация малых GGUF (`ensureMetalRegistered`) при массовом открытии >64 моделей с `--gpu` может заполнить `regions[64]`. | Низкая / Низкое | Порог `4 MiB` в `GenericGguf.open` не снижается (CPU-only и `registry.zig` не затрагиваются); `deinit` вызывает `unregisterMmapRegionIfReady`; при заполнении `regions[64]` `metal_gguf.zig` штатно освобождает буфер и падает на per-tensor cache без утечек. |
| `W17-R3` | `W17-B` | `head_dim = 48` в `panini-ctx-v1` (не степень двойки) или `in_dim/out_dim % 64 != 0` могут выявить скрытый баг маскирования в `gguf_rope_ragged` / `gguf_bidir_attn_ragged`. | Средняя / Высокое | Обязательные unit-тесты в `W17-B` для `head_dim = 16, 32, 48, 24` (`d=96, d_ff=224`) + реальный parity-тест `panini-ctx-v1` (GPU vs CPU `ref_f32`). |
| `W17-R4` | `W17-C/D` | На `B=1` сабмит Metal command buffer может быть медленнее CPU SIMD для 2–7 МБ моделей. | Высокая / Низкое | По умолчанию `use_gpu = false` для одиночных вызовов; Metal GPU включается явно (`--gpu` / `opts.use_gpu = true`) и ориентирован на батчевые `embedBatch`/`inferBatch`/`rankVerse`; точная точка безубыточности `B*` фиксируется на Perf Audit. |
| `W17-R5` | `W17-C/D` | Дрейф `schema_sha256` или имён тензоров (`attn_o.weight` в morph/phon vs `attn_output.weight` в ctx), либо ошибочный вызов `<mode_slp1>` без `aligned_ipa` против `ashtadhyaya`. | Низкая / Критическое | Имена тензоров и `EXPECTED_SCHEMA_SHA256` сверены по реальным GGUF-заголовкам (подтверждено Critic R1); fail-closed проверка при `init`; `--aligned-ipa-json` и раздельный parity `<mode_ipa>` vs `<mode_slp1>+aligned_ipa` в §4.2. |
