# Wave 12 Preflight Manifest (`W12-0`)

- **F5-TTS Checkpoint:** `Misha24-10/F5-TTS_RUSSIAN` (`F5TTS_v1_Base_v2/model_last_inference.safetensors`)
  - **SHA-256:** `f11e788c8d2d86b8d6e3e2e7a12c583932d2494b015b544793c1924360b474d3`
  - **Tensors:** `366` (all `float32`, prefix `ema_model.transformer.*`, plus `initted`, `step`)
  - **Vocab (`vocab.txt`):** `2545` lines (`text_embed.weight` shape `[2546, 512]`, index `0` = filler)
- **Vocos 24 kHz Checkpoint:** `charactr/vocos-mel-24khz` → exported to `$TMPDIR/z_infer_target/w12-fixtures/vocos_24khz.safetensors`
  - **SHA-256:** `07e5561491cce41f7f90cfdb94b2ff263ff5742c3d89339db99b17ad82cc3f44`
  - **Tensors:** `83` (all `float32`)
  - **Key tensors:**
    - `backbone.embed.weight [512, 100, 7]`, `backbone.embed.bias [512]`
    - `backbone.norm.{weight,bias} [512]`
    - `backbone.convnext.0..7.{dwconv.{weight [512,1,7], bias [512]}, norm.{weight,bias [512]}, pwconv1.{weight [1536,512], bias [1536]}, pwconv2.{weight [512,1536], bias [512]}, gamma [512]}`
    - `backbone.final_layer_norm.{weight,bias} [512]`
    - `head.out.weight [1026, 512]`, `head.out.bias [1026]`
    - `head.istft.window [1024]`, `feature_extractor.mel_spec.spectrogram.window [1024]`, `feature_extractor.mel_spec.mel_scale.fb [513, 100]`
- **Parity Fixture:** `$TMPDIR/z_infer_target/w12-fixtures/vocos_parity.safetensors`
  - `wav_1s [1, 24000]`, `mel [1, 100, 94]`, `recon [1, 23808]`
