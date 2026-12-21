# RISK_REGISTER — z-infer

| ID | Дата | Область | Описание риска / замечания | Статус | Митигация / План |
|---|---|---|---|---|---|
| R-001 | 2026-12-21 | `core/kernels.zig` | `ThreadPool` (persistent spin-futex) требует DST-покрытия при изменении конкурентной логики (Rule 8). | OPEN (deferred) | Покрыть DST-харнессом до любых изменений в пуле потоков. |
| R-002 | 2026-12-21 | `core/gguf.zig` | `TensorView.byteSize` возвращает `0` для неизвестных dtype (Critic R1 M8). | OPEN (Wave 2 Coord) | Перевести на `!usize` + `error.UnsupportedDtype` в Wave 2. |
| R-003 | 2026-12-21 | `models/silero_vad.zig` | Локальный артефакт Silero VAD — legacy GGML v6.2.0 (`for-tests-silero-v6.2.0-ggml.bin`), а не GGUF v3 (Critic R1 H2). | MITIGATED (in W2 plan) | Прямой legacy-GGML парсер v6.2.0 в `silero_vad.zig` + безусловный parity-тест на этом файле. |
