# Zig Performance & Memory Optimization Checklist

Практический чеклист для профилирования и оптимизации кода на Zig (0.17+, macOS / Linux), собранный на реальных замерах и находках в `ashtadhyaya`.

---

## 1. Правильная методика замеров и профилирования

1. **Всегда профилируйте `ReleaseSafe` (с символами), а не `Debug`:**
   - В `Debug` на macOS `std.testing.allocator` (`SafeAllocator`) снимает полный Mach-O DWARF стектрейс на **каждый** `alloc`/`free`, что искажает профиль в 100–1000×.
   - Сборка для профилирования: `zig build -Doptimize=ReleaseSafe ...`.
2. **Снятие CPU-профиля на macOS без пересборки:**
   ```bash
   ./sutra-registry <hot-workload> >/dev/null 2>&1 &
   PID=$!
   sleep 0.3
   /usr/bin/sample "$PID" 5 1 -file /tmp/sample.txt
   wait "$PID"
   grep -A 30 "Sort by top of stack" /tmp/sample.txt
   ```
3. **Честный бенчмарк (анти-галлюцинация):**
   - Прогрев (`warmup >= 1`) + медиана минимум 3 прогонов (`med / min / max`).
   - В скрипте бенчмарка **обязательно** проверять `rc` и минимальное число строк вывода (`assert len(stdout.splitlines()) >= expected`), чтобы `FileNotFound` за `3 мс` не маскировался под «ускорение 300×».
   - Замерять пик памяти `MaxRSS` (`/usr/bin/time -l` на macOS).

---

## 2. Топ-7 типовых узких мест в Zig (как искать и как чинить)

### 2.1. Повторный `open`/`mmap`/`munmap` и парсинг манифеста на каждый lookup
- **Симптом в `sample`:** `__mmap`, `__munmap`, `__openat`, `fstat`, `json.Scanner.next` в топе (может съедать **50–85% CPU**).
- **Причина:** открытие C-API / mmap-сессии внутри функции `lookup()` с `defer session.deinit()`.
- **Решение:**
  - `threadlocal` кэш сессии, keyed by `(path, manifest_path, mode)`.
  - **Критично по памяти:** кэшированная сессия **обязана** открываться на `std.heap.page_allocator` (никогда на `allocator` вызывающего — иначе `MemoryLeakDetected` под `std.testing.allocator` и use-after-free при `word_arena.reset()`!).
  - **Критично по fd/mmap:** явная функция `pub fn deinitThreadCache() void` + `defer deinitThreadCache();` в теле каждого воркер-потока и в тестах.

### 2.2. Линейный скан `std.c.environ` в горячих циклах
- **Как искать:** `grep -rn "std.c.environ\|getenv" src/`.
- **Симптом в `sample`:** функции вроде `*Enabled()` / `envValue()` съедают **10–20% CPU**.
- **Решение:** однократный ленивый `std.atomic.Value(u8)` (`.acquire`/`.release`, `0=uninit, 1=unset, 2=false, 3=true`).
- **Ловушка:** кэшировать **только сырое значение env**, никогда не кэшировать результат, смерженный с `Options` вызывающего!

### 2.3. Heap `StringHashMap` и `ArrayList` в коротких горячих циклах
- **Как искать:** `sample` → `Wyhash`, `HashMap.getOrPut`, `ArrayList.ensureTotalCapacity`; `grep -rn "StringHashMap\|AutoHashMap" src/`.
- **Решение:**
  - Для множеств с малым `N <= 256` (правила, состояния) — стековый `std.StaticBitSet(256)` вместо `StringHashMap(void)` (0 аллокаций, 0 хеширования). При возможности дубликатов ключей — помечать все индексы с тем же ключом; при `N > 256` — прозрачный fallback на `HashMap`.
  - Для коротких буферов — стековый `std.ArrayList(T).initBuffer(&stack_buf)` (Zig 0.17.1) вместо heap `ArrayList.empty`.
  - Предвычислять числовые ключи сортировки/приоритета при регистрации структуры, а не парсить ASCII-строки в цикле.
  - Отключать запись отладочной трассы (`record_trace: bool = false` в `Bounds`) для внутренних спекулятивных проверок, где нужен только `bool`.

### 2.4. `ArenaAllocator.init/deinit` внутри цикла по элементам
- **Как искать:** `ArenaAllocator.init` внутри `while` / `for` воркера.
- **Решение:** вынести `var arena = std.heap.ArenaAllocator.init(allocator); defer arena.deinit();` **наружу** цикла, а в конце каждой итерации делать:
  ```zig
  _ = arena.reset(.{ .retain_with_limit = 256 * 1024 });
  ```
  (ограничение `retain_with_limit` не даёт одному огромному элементу навсегда удержать мегабайты RAM).

### 2.5. Аллокационный шторм в поисковых алгоритмах (убивает `zig build test` в Debug)
- **Симптом в `sample` на тест-бинаре:** `SafeAllocator.alloc → captureStackTrace → MachO.unwindFrame → Dwarf.Unwind`.
- **Решение:** внутренний `var scratch = std.heap.ArenaAllocator.init(allocator); defer scratch.deinit();` для всех промежуточных узлов/клонов поиска + явная функция `retainOutcome(allocator, scratch_result)` с `errdefer` для глубокого копирования только финального ответа в `allocator` вызывающего (0 утечек под `std.testing.allocator`, кратное снижение `MaxRSS`).

### 2.6. Избыточные данные: `allocator.dupe` на литералы, дубли полей, полная гидратация, `O(N)` батч-буфер
- **Что проверять:**
  - `allocator.dupe(u8, ...)` на статические литералы (`"noun"`, `"verb"`, `"m"`) → заменить на `enum` (1 байт) или статические срезы.
  - Поля-дубликаты в структурах и JSON (например, `slp1 == lemma`, двойные `candidates[]`) → оставить один канонический источник.
  - Полная гидратация записи (синонимы, связи, переводы) при простой проверке существования → отдельный быстрый `exists`-путь.
  - `results = try allocator.alloc(Slot, n_words)` в батч-утилитах → потоковая обработка чанками (напр. `4096` строк) для `O(1)` пиковой памяти.

### 2.7. Потокобезопасность ленивых индексов и таблиц
- **Как искать:** `var cache_built: bool = false` без `Mutex` / `atomic`.
- **Решение:** в Zig 0.17.1 (`std.Thread.Mutex` отсутствует) использовать 3-состояний `std.atomic.Value(u8)` + `cmpxchgStrong` + `std.atomic.spinLoopHint()`, чтобы многопоточный батч не ловил data race на первом обращении.

### 2.8. Самоссылочный переезд структуры с воркерами (By-Value Move → Futex/ThreadPool Deadlock)
- **Симптом в `sample` на зависшем процессе:** главный поток висит в `ThreadPool.deinit` (0% CPU), а рабочие потоки спят в `Io.Threaded.Thread.futexWaitInner`.
- **Причина:** структура (`ThreadPool`, синхронизационный примитив, кэш с потоками) передаёт указатель `self` фоновым потокам при `init()`, но хранится **по значению** (`pool: ThreadPool`) внутри родительской структуры, которая возвращается из `initFromDir()` / `init()` по значению (`return .{ .pool = pool }`). При возврате `pool` переезжает на другой адрес (NRVO в Zig не гарантирован), воркеры остаются с dangling-указателем на старый стек и никогда не просыпаются по `futexWake`.
- **Как искать:** `grep -rn "pool:.*ThreadPool" src/` — проверять, что поле имеет тип `*ThreadPool` (указатель на кучу), а не `ThreadPool` по значению; и что `ThreadPool.init` вызывается **после** `allocator.create(ThreadPool)` или сам возвращает `*ThreadPool`.
- **Решение:**
  ```zig
  const pool = try allocator.create(kernels.ThreadPool);
  errdefer allocator.destroy(pool);
  pool.* = try kernels.ThreadPool.init(allocator, io, threads);
  // в deinit:
  self.pool.deinit();
  self.allocator.destroy(self.pool);
  ```
  (или использовать `initInPlace` уже на стабильном heap-адресе до старта воркеров).

---

## 3. Скорость компиляции и прогона тестов в Zig

- **Таргетные тесты:** прокидывать `-Dtest-filter` в `b.addTest(.{ .filters = ... })` и разбивать монолитный `tests.zig` на 4–6 параллельных тестовых бинарей по доменам, чтобы `zig build test` компилировал и гонял их параллельно на всех ядрах.
- **Тёплый кэш:** не сбрасывать `.zig-cache` без нужды при `ReleaseSafe`/`release` сборках.
- **Тонкий entrypoint:** если потребителю нужна часть CLI, отдельный тонкий бинарь без лишних модулей сокращает LLVM-компиляцию в 3–5×.
