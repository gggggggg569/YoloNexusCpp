# Сопровождение объектов

Update извлекает наблюдения, сопоставляет по классу и IoU сначала уверенные, затем слабые, обновляет историю и публикует пути. Включать только при SupportsTracking. Дубли не продвигают историю. Ссылки на track_id действуют внутри Update. Отрицательные и несовместимые пороги проверяются конструктором. Один экземпляр на сеанс.

## Файлы

- [src/core/tracking/ByteTracker.cpp](../../src/core/tracking/ByteTracker.cpp) — Двухпроходное сопоставление.
- [src/core/tracking/ByteTracker.hpp](../../src/core/tracking/ByteTracker.hpp) — Двухпроходное сопоставление.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
ByteTracker tracker(ByteTrackerSettings{});
if (SupportsTracking(result.task))
{
    tracker.Update(result);
}
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
