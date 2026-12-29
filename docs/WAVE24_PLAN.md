# Wave 24 Plan — `z-infer` C-ABI (`libz_infer.dylib`) + интеграция в `giga-pisar`

**Статус:** DRAFT (ожидает `PLAN_GATE`)  
**Дата:** 2026-12-29  
**Репозитории:**
- `/Users/vedmalex/work/z-infer` (Трек W24-A: C-ABI динамическая библиотека `libz_infer.dylib` + `include/z_infer.h`)
- `/Users/vedmalex/work/giga-pisar` (Трек W24-B: интеграция C-ABI + HTTP `z-infer serve`, выбор всех STT-моделей, удержание модели в памяти)

---

## 1. Цель и критерии приёмки

Подключить `z-infer` как движок распознавания речи в macOS-приложение **ГигаПисарь (`giga-pisar`)** так, чтобы:
1. **Стабильный C-ABI (`libz_infer.dylib`):** `giga-pisar` вызывает `z-infer` напрямую в том же процессе через чистый C-интерфейс (`include/z_infer.h`), что позволяет в будущем подменить `libz_infer.dylib` (например, на Blood-реализацию из `ztb-inferer`) без пересборки Swift-кода.
2. **Альтернативный HTTP-бэкенд (`z-infer serve`):** в настройках можно переключиться на `z-infer (HTTP)` (по умолчанию `http://127.0.0.1:8093`, `POST /v1/audio/transcriptions`), чтобы вынести инференс во внешний сервер и не нагружать процесс приложения.
3. **Все 4 STT-модели из `z-infer`:** `GigaAM v4`, `Qwen3-ASR`, `Cohere Transcribe 2.0`, `Whisper` — с выбором модели в настройках для удобного сравнения качества и скорости (плюс сохранение legacy ONNX как опции).
4. **Резидентность в памяти:** модель по умолчанию **не выгружается** из памяти (`unloadModel == false`), обеспечивая мгновенное распознавание без повторных подгрузок.

---

## 2. Трек W24-A: `z-infer` C-ABI (`libz_infer.dylib`)

### Файлы
- `include/z_infer.h` *(новый)* — публичный C-заголовок.
- `src/c_api.zig` *(новый)* — реализация C-ABI поверх `src/models/{gigaam,qwen3_asr,cohere_transcribe,whisper}.zig` и `src/core/sync.zig` (`SpinFutexLock`).
- `build.zig` *(изменение)* — добавление dynamic library таргета `libz_infer` (`b.addLibrary(.{ .name = "z_infer", .linkage = .dynamic, ... })`) и подключение `src/c_api.zig` к `zig build test`.

### Контракт C-ABI (`include/z_infer.h`)
```c
#define Z_INFER_ABI_VERSION 1

typedef struct ZInferStt ZInferStt;

uint32_t z_infer_abi_version(void);

// Автоопределяет архитектуру по magic + GGUF/GGML метаданным
// (gigaam, qwen3_asr, cohere_v2, whisper).
// При ошибке возвращает NULL и записывает сообщение в *err_out (освобождать через z_infer_string_free).
ZInferStt* z_infer_stt_open(const char* model_path, uint32_t n_threads, char** err_out);

// Возвращает "gigaam" | "qwen3_asr" | "cohere_v2" | "whisper" (статическая строка, освобождать не нужно).
const char* z_infer_stt_model_arch(const ZInferStt* handle);

// Потокобезопасное распознавание 16 kHz mono f32 PCM.
// lang может быть NULL или "" (для Whisper по умолчанию "ru", для остальных игнорируется или передаётся в opts).
// Возвращает 0 при успехе (текст в *text_out), != 0 при ошибке (сообщение в *err_out).
int32_t z_infer_stt_transcribe_f32(
    ZInferStt* handle,
    const float* pcm_16k,
    size_t n_samples,
    const char* lang,
    char** text_out,
    char** err_out
);

void z_infer_stt_close(ZInferStt* handle);
void z_infer_string_free(char* s);
```

### Ключевые детали реализации
- **Потокобезопасность:** каждый `ZInferStt` содержит `lock: SpinFutexLock`, сериализующий `transcribe_f32` (модели `GigaamModel`, `CohereTranscribeModel`, `WhisperModel` мутабельны).
- **Владение памятью:** `ZInferStt` владеет `std.Io.Threaded`, `GenericGguf`/моделью и аллокатором (`std.heap.c_allocator` или `GeneralPurposeAllocator`); `z_infer_stt_close` корректно освобождает модель (`deinit`) и структуру.
- **Тесты (Rule 1 + Rule 8):**
  - `zig build test -Dtest-filter=c_api`: проверка `z_infer_abi_version`, NULL-аргументов, несуществующего пути, освобождения строк, конкурентных вызовов под `SpinFutexLock`.
  - `zig build -Doptimize=ReleaseFast`: проверка сборки `zig-out/lib/libz_infer.dylib` и экспорта всех `z_infer_*` символов (`nm -gU`).

---

## 3. Трек W24-B: `giga-pisar` интеграция

### Файлы
- `swift/bridge.h` — добавить `#include "z_infer.h"`.
- `swift/ZInferBackend.swift` *(новый)*:
  - `enum SttBackend: String` (`.zInferCabi`, `.zInferHttp`, `.onnxLegacy`), хранится в `UserDefaults("sttBackend")`, по умолчанию `.zInferCabi`.
  - `ZInferCabiEngine`: обёртка над `ZInferStt*`, вызов `z_infer_stt_open` / `z_infer_stt_transcribe_f32` / `z_infer_stt_close` (в `deinit`), сканирование папки моделей (`.gguf` / `.bin`).
  - `ZInferHttpEngine`: упаковка `[Float]` 16 kHz в in-memory WAV (16-bit PCM) + `POST <url>/v1/audio/transcriptions` (`multipart/form-data`: `file`, `model`, `language`) + запрос списка моделей `GET <url>/v1/models`.
- `swift/Recognizer.swift` — единый фасад `Recognizer` делегирует в активный бэкенд (`ZInferCabiEngine` / `ZInferHttpEngine` / legacy ONNX), сохраняя публичный API `transcribe(samples:rate:)`.
- `main.swift` — поддержка выбора бэкенда, папки моделей `z-infer`, выбранной модели (`.gguf`/`.bin` или server model id), URL сервера; гарантия `unloadModel == false` по умолчанию.
- `swift/SettingsPages.swift` & `swift/SettingsView.swift` — UI в разделе настроек речи:
  - Выбор бэкенда: `z-infer (C-ABI)` / `z-infer (HTTP)` / `ONNX (legacy)`.
  - Для `z-infer (C-ABI)`: выбор папки моделей + выпадающий список всех найденных `.gguf`/`.bin` моделей (`GigaAM v4`, `Qwen3-ASR`, `Cohere Transcribe 2.0`, `Whisper`).
  - Для `z-infer (HTTP)`: поле URL (`http://127.0.0.1:8093`), кнопка обновления списка моделей (`/v1/models`), выбор модели.
  - Тумблер «Выгружать модель из памяти» (по умолчанию выключен; скрыт/неактивен для HTTP).
- `build.sh` — линковка `-I "$Z_INFER_DIR/include" -L "$Z_INFER_DIR/zig-out/lib" -lz_infer`, копирование `libz_infer.dylib` в `Contents/Frameworks/`, фикс `install_name_tool -id @rpath/libz_infer.dylib`, подпись `codesign`.

---

## 4. Порядок выполнения и верификация

1. **W24-A (`z-infer`):** реализовать `include/z_infer.h`, `src/c_api.zig`, обновить `build.zig` → `zig build test` + `zig build -Doptimize=ReleaseFast` + `zig build release`.
2. **W24-B (`giga-pisar`):** реализовать `swift/ZInferBackend.swift`, обновить `bridge.h`, `Recognizer.swift`, `main.swift`, `SettingsPages.swift`, `build.sh` → собрать `Giga Pisar.app` (arm64).
3. **Проверка (Rule 1):**
   - Smoke-тест C-ABI на реальной модели (`GigaAM v4` / `Qwen3-ASR` / `Whisper` / `Cohere`, если файлы лежат в `models/`).
   - Сборка `Giga Pisar.app` без ошибок и проверка `otool -L` на `@rpath/libz_infer.dylib`.
   - Запись в `DEVLOG.md`.
