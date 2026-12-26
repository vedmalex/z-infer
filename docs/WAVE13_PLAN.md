# Wave 13 Plan — Pocket-TTS IPA (`336M`: 24-layer FlowLM + Mimi 24 kHz) в `z-infer`

- **Статус:** `IN_PROGRESS` (одобрено пользователем)
- **Целевая модель:** `gabrione/pocket-tts-phonemes-multilang` (`eu14-s9-15000`, лицензия **CC-BY-4.0**, 358 тензоров: `flow_lm` 271 тензор / 316M + `mimi` 87 тензоров / 20M).
- **Цель:** pure-Zig + Metal FP16 инференс Pocket-TTS IPA с KV-кэшем (12.5 Hz) и zero-shot voice cloning, целевая скорость **`RTF <= 0.25` (`>= 4× RT`)** на Apple M1 16 GB.
- **Временные артефакты (Rule 7):** `$TMPDIR/z_infer_target/w13-*`.

## Треки и файловые локи

| Трек | Файловые локи | Содержание |
|---|---|---|
| **W13-0** | `$TMPDIR/z_infer_target/w13-fixtures/mimi_parity.safetensors` | Готово: инспекция 358 тензоров, фикстура `wav [1,1,24000] → latents [1,13,32] → recon [1,1,24960]`. |
| **W13-A** | `src/models/mimi.zig` (новый) | Mimi 24 kHz encoder (voice cloning) + decoder (SEANet + 2-layer Transformer + upsample/downsample), parity `cos >= 0.999` против `mimi_parity.safetensors`. |
| **W13-B** | `src/models/pocket_tts.zig` (новый) | Tokenizer (`tokenizer.json` через `hf_tokenizer.zig`), 24-layer Causal FlowLM (`d=1024, 16 heads, KV-cache`), 6-block LSD `flow_net` (`d=512`), `bos_before_voice`, `speaker_proj_weight`, EOS. |
| **W13-C** | `src/core/metal_pocket.zig` (новый) | Metal FP16 веса (~670 МБ) для 24-слойного FlowLM + KV-cache decode (1 токен/шаг) + `flow_net`, parity `cos(Metal FP16, CPU FP32) >= 0.999`, замер `RTF` на M1. |
| **W13-D** | `src/root.zig`, `src/main.zig` | CLI `z-infer tts --arch pocket --model <dir> --ref-audio <wav> --text <ipa> --out <wav> [--gpu]`, E2E проверка + замер `RTF` + `zig build test` / `zig build release`. |
