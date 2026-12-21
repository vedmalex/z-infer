# RISK_REGISTER — z-infer

| ID | Дата | Область | Описание риска / замечания | Статус | Митигация / План |
|---|---|---|---|---|---|
| R-001 | 2026-12-21 | `core/kernels.zig` | `ThreadPool` (persistent spin-futex) требует DST-покрытия при изменении конкурентной логики (Rule 8). | OPEN (deferred) | Покрыть DST-харнессом до любых изменений в пуле потоков. |
| R-002 | 2026-12-21 | `core/gguf.zig` | `TensorView.byteSize` возвращает `0` для неизвестных dtype (Critic R1 M8). | CLOSED (Wave 2) | Переведено на `!usize` + `error.UnsupportedDtype` + checked `std.math.mul` + юнит-тесты. |
| R-003 | 2026-12-21 | `models/silero_vad.zig` | Локальный артефакт Silero VAD — legacy GGML v6.2.0 (`for-tests-silero-v6.2.0-ggml.bin`), а не GGUF v3 (Critic R1 H2). | CLOSED (Wave 2) | Реализован прямой legacy-GGML парсер v6.2.0 + тест на реальных весах. |
| R-004 | 2026-12-21 | `models/silero_vad.zig` | На `jfk.wav` z-infer выдаёт 5 сегментов против 4 у `whisper.cpp` (сегмент 3.27–4.41 делится на 3.266–3.870 + 3.938–4.446; остальные 3 границы совпадают в пределах 5 мс) из-за PyTorch/ONNX 64-sample context + right-reflect против double-reflect в `whisper.cpp` (DA_VERIFY M3). | ACCEPTED | Зафиксировано как ожидаемое поведение PyTorch/ONNX v6.2.0; при необходимости можно добавить флаг `whisper_compat_pad`. |
| R-005 | 2026-12-21 | `core/audio.zig` | Для некратных частот дискретизации (`22050`/`11025` Гц, `exact_phases > 256`) полифазный FIR квантует фазу до 64 шагов (`cos = 0.999991` @ 3.1 кГц, max err `6.3e-3` FS; DA_VERIFY L2). | ACCEPTED | Точность достаточна для VAD/ASR; при необходимости поднять до 256 фаз или линейной интерполяции между фазами. |
| R-006 | 2026-12-21 | `models/nemotron_diarization.zig` | Реальный файл весов `Nemotron-3-Diarization.q8_0.gguf` отсутствует локально на машине; parity-gate (`MAE < 0.01`, `agreement >= 99%`) и P0 `PackedAct4` бенчмарк отложены до появления файла. | OPEN (pending weights) | Запустить parity-тест и Perf Pass после загрузки `NEMOTRON_GGUF`. |
