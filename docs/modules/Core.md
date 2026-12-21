# Общие типы и платформа

FramePacket хранит время получения и разделяемые Mat. VisionResult группирует данные по VisionTask. ParseVisionTask отклоняет неизвестную задачу. PathToUtf8 и Utf8ToPath обеспечивают переход к системным путям. PreciseWaitUntil использует таймер потока и резервный sleep_until. Ema оставлен как существующая утилита без текущих вызовов.

## Файлы

- [src/core/Ema.hpp](../../src/core/Ema.hpp) — Экспоненциальное сглаживание.
- [src/core/Timing.cpp](../../src/core/Timing.cpp) — Ожидание дедлайна.
- [src/core/Timing.hpp](../../src/core/Timing.hpp) — Ожидание дедлайна.
- [src/core/Types.hpp](../../src/core/Types.hpp) — Модель данных.
- [src/core/VisionTask.cpp](../../src/core/VisionTask.cpp) — Выбор задачи.
- [src/core/VisionTask.hpp](../../src/core/VisionTask.hpp) — Выбор задачи.
- [src/core/platform/Startup.hpp](../../src/core/platform/Startup.hpp) — Управление COM, разрешением таймера и путём запуска.
- [src/core/platform/Utf8.cpp](../../src/core/platform/Utf8.cpp) — Пути Unicode.
- [src/core/platform/Utf8.hpp](../../src/core/platform/Utf8.hpp) — Пути Unicode.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
const auto task = ParseVisionTask("detect");
const bool enabled = SupportsTracking(task);
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
