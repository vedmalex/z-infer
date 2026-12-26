# Wave 12 Plan — F5-TTS (`337M DiT + 13.5M Vocos 24 kHz`) в `z-infer` (pure Zig + Metal)

- **Статус:** `REVISED_AFTER_CRITIC_R1 → PLAN_GATE`
- **Базовый коммит:** `74432e1` (ветка `main`; **PREFLIGHT note:** рабочее дерево содержит незакоммиченные изменения предыдущих волн в `BACKLOG.md`, `RISK_REGISTER.md`, `build.zig`, `src/core/*`, `src/models/higgs_tts_v3.zig`, `src/server/*` — Wave 12 не трогает эти изменения, за исключением минимальных добавлений в `src/core/audio.zig`, `src/root.zig`, `src/main.zig`, `build.zig`).
- **Целевая модель:** `F5TTS_v1_Base` (`Misha24-10/F5-TTS_RUSSIAN v2`, совместимо с `Andreevai/f5-tts-russian-emotional` и будущим расширенным `F5-TTS IPA` на базе 62-фонемного алфавита `ashtadhyaya`).
- **Вокодер:** `charactr/vocos-mel-24khz` (ConvNeXt × 8 + iSTFT 24 kHz).
- **Временные артефакты (Rule 7):** строго в `$TMPDIR/z_infer_target/w12-<track>` с очисткой по завершении.
- **Роли и модели (Rule 9):** Координатор/Реализаторы — `vedmalex / gemini-4-neon`, Perf Audit — `vedmalex / gemini-4-neon (thought_level: high)`, Critic/DA/LV — `pi / openrouter/~deepseek/deepseek-flash-latest (thinking: high)`.

---

## 1. Reference-Pinned Specification (закреплено по апстриму F5-TTS + Vocos)

### 1.1. Mel Frontend (`vocos/feature_extractors.py` + `src/core/audio.zig`)
Все 7 параметров фиксированы для 100% совпадения с `torchaudio.transforms.MelSpectrogram`:
- `sample_rate = 24000` (если входной WAV не 24 kHz — явная ошибка или ресемплинг `resampleTo24k` перед Mel).
- `n_fft = 1024`, `hop_length = 256`, `n_mels = 100`, `f_min = 0.0`, `f_max = 12000.0`.
- `window = hann(1024)` (periodic).
- `pad_mode = center_reflect` (**новое в `audio.zig`**: reflect padding по `n_fft / 2 = 512` сэмплов с каждой стороны).
- `preemph = 0.0` (отключён!).
- `mel_scale = htk`, `norm = none` (**новое в `audio.zig`**: без Slaney-нормировки `2/(f_r - f_l)`).
- `spectrum_mode = magnitude` (`power = 1`, т.е. `sqrt(re^2 + im^2)`), `log_scale = natural(clamp_min = 1e-7)` (`ln(max(x, 1e-7))`).

### 1.2. Duration, Conditioning & Sampler (`model/cfm.py`, `infer/utils_infer.py`)
- **Длительность последовательности:** DiT работает на полной длительности `T_total = T_ref + T_gen`, где `T_ref` — число мел-кадров референса, `T_gen` вычисляется из отношения длин текста `gen_text / ref_text` с учётом `speed` (`speed > 0`, иначе ошибка), с `duration = max(max(text_len, T_ref) + 1, T_total)`, `clamp(max = 65536)`.
- **Маскирование и CFG:** `cond = pad(ref_mel, T_total - T_ref)`, `cond_mask[0..T_ref) = true`, `cond_mask[T_ref..T_total) = false`.
  - В CFG (`cfg_strength = 2.0`) unconditional-ветка **одновременно обнуляет и `cond`, и `text`** (`drop_audio_cond=true, drop_text=true`).
  - На выходе ODE: `out = where(cond_mask, cond, out)`, затем обрезка `generated_mel = out[T_ref..T_total)` **в мел-кадрах** до передачи в Vocos.
- **Расписание шагов:** `use_epss` / равномерная сетка `t ∈ [0, 1]` + `sway_sampling_coef = -1.0` (`t = t + sway * (cos(pi/2 * t) - 1 + t)`), интегрирование методом Эйлера (`nfe_step` по умолчанию `32`).

### 1.3. DiT & TextEmbedding (`F5TTS_v1_Base`, 366 тензоров)
- **Токенизатор:** динамический `vocab.txt` (`V` токенов + filler `0` → `text_embed.weight [V+1, 512]`), UTF-8 (со снятием BOM), посимвольный режим (`+` — валидный токен ударения) + longest-match внутри `<ipa>...</ipa>` (для базового чекпоинта без IPA-токенов теги `<ipa>`/`</ipa>` вырезаются с предупреждением).
- **TextEmbedding:** `ConvNeXtV2 × 4` (`dim=512`, `dwconv k=7`, `LayerNorm eps=1e-6`, `pwconv1 512→1024`, **точный GELU**, `GRN(1024)` с L2-нормой **по оси времени `T`**, `pwconv2 1024→512`). Кешируется **1 раз на фразу** (для `cond` и `uncond`).
- **InputEmbedding:** `[x_t(100), cond_mel(100), text(512)] → proj(712→1024)` + `conv_pos_embed` (2× grouped Conv1d `k=31, groups=16`, `Mish`).
- **TimeEmbedding:** Sinusoidal (`half_dim - 1` в знаменателе, `scale = 1000.0`) → `Linear(256→1024)` → `SiLU` → `Linear(1024→1024)`.
- **DiT Blocks (×22):** `AdaLayerNormZero(1024→6144, eps=1e-6)` + Full Bidirectional MHA (`16` heads, `head_dim=64`, interleaved RoPE `inv_freq [32]`) + `MLP(1024→2048→1024, GELU tanh approx)`.
- **Output Head:** `AdaLayerNormZero_Final(1024→2048, eps=1e-6)` → `proj_out(1024→100)`.

### 1.4. Vocos 24 kHz (`vocos/heads.py`, `vocos/spectral_ops.py`)
- `embed` Conv1d (`100→512, k=7`) → `LayerNorm` → `8 × ConvNeXt(dim=512, k=7, GELU)` → `final_layer_norm` → `head.out(512→1026)`.
- `mag = exp(clamp(x[0..513], max=1e2))` (clip `1e2`), `phase = x[513..1026]` (радианы) → `re = mag * cos(phase)`, `im = mag * sin(phase)` → `iSTFT(n_fft=1024, hop=256, hann, center=True)` → PCM 24 kHz.

---

## 2. Критерии приёмки (исполнимые гейты)

1. **W12-0 (Preflight Manifest):** дамп всех имён/форм/dtype/SHA-256 тензоров `F5TTS_v1_Base_v2` и `vocos.safetensors` в `docs/WAVE12_MANIFEST.md`.
2. **Parity (CPU FP32 против PyTorch-фикстур с SHA-256):**
   - Mel Frontend на `ref_5s.wav`: `max_abs_err < 1e-4`.
   - `TextEmbedding` + 1 шаг `DiT` (фиксированные `x_t`, `t`, `cond`): `cos >= 0.999`.
   - `Vocos 24 kHz` (mel → WAV): `cos >= 0.999`.
   - `Metal FP16` vs `CPU FP32` (f32-аккумуляция в GEMM/LN/SDPA, 0 NaN/Inf): `cos >= 0.999`.
3. **E2E и граничные случаи:**
   - Golden E2E на Set A + ШБ 2.3.10 + `stress_test` (`з+амок`/`зам+ок`): `GigaAM v4` WER на уровне PyTorch-эталона.
   - Граничные случаи покрыты unit-тестами: `T_gen <= T_ref`, пустой текст / 1 символ, `speed <= 0` (явная ошибка), UTF-8 BOM, `T=1` в iSTFT, длинный референс (`> 12s` / `> 65536` кадров), детерминизм PRNG по `seed`.
4. **Производительность (Ceiling-First, Apple M1 16 GB, `ReleaseFast`):**
   - Сначала замер аппаратного потолка Metal FP16 GEMM на M1 (1 шаг DiT `batch=2`).
   - Целевой ориентир: `nfe=32` → `RTF <= 1.2`, `nfe=24` → `RTF <= 0.9`.
   - *Правило валидного исхода (как в Wave 11):* отрицательный результат по RTF при доказанном аппаратном потолке является валидным инженерным исходом и фиксируется в `DEVLOG.md`.
5. **Quality Gates:** `zig build test` (0 fail), `zig build release` (exit 0, 0 утечек путей), `zig build -Doptimize=ReleaseFast` (0 warning/error).

---

## 3. Треки, зависимости и файловые локи

```
W12-0 (Manifest + Fixtures)
  ├── W12-A (Mel in audio.zig + Vocos 24kHz)
  └── W12-B (F5-TTS Tokenizer + DiT CPU FP32)
        └── W12-C (Metal FP16: GEMM → AdaLN/RoPE → SDPA → Conv)
              └── W12-D (CLI/API + E2E Eval + Perf Audit)
```

| Трек | Файловые локи | Описание |
|---|---|---|
| **W12-0** | `docs/WAVE12_MANIFEST.md` (новый) | Манифест тензоров F5-TTS + экспорт `vocos.safetensors` + генерация PyTorch parity-фикстур в `$TMPDIR/z_infer_target/w12-fixtures`. |
| **W12-A** | `src/core/audio.zig`, `src/models/vocos.zig` (новый) | Расширение `audio.zig` (`center_reflect`, `htk_none`, `magnitude`, `natural(1e-7)`, `preemph=0`, `f_max`), реализация `Vocos 24 kHz`, unit + parity тесты. |
| **W12-B** | `src/models/f5_tts.zig` (новый) | Динамический `vocab.txt` + `<ipa>` longest-match, `TextEmbedding`, `InputEmbedding`, `TimeEmbedding`, 22× `DiT`, `Euler + Sway + CFG`, parity тесты. |
| **W12-C** | `src/core/metal_f5.zig` (новый), `src/core/metal.zig` | Metal FP16 веса (~675 МБ), f32-аккумуляция, батчинг CFG `batch=2`, кеш `TextEmbedding`, пер-ядерный parity (GEMM → AdaLN/RoPE → SDPA → Conv), ceiling-first замер RTF. |
| **W12-D** | `src/main.zig`, `src/root.zig`, `build.zig` | CLI `z-infer tts --arch f5 --model <dir> --vocos <safetensors> --ref-audio <wav> --ref-text <txt> --text <txt> [--speed 0.85] [--nfe-steps 32] [--seed 42] [--gpu]`, E2E GigaAM eval + Perf Audit. |

> **DST (Rule 8):** `DST: N/A (scoped to src/models/f5_tts.zig, src/models/vocos.zig, src/core/metal_f5.zig)` — чистый stateless/deterministic инференс без конкурентного мутабельного состояния; детерминизм PRNG проверяется unit-тестом.
