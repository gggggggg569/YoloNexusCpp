# Потоки и статистика

CaptureWorker публикует пакет под frame_mutex, InferenceWorker получает последний ID и сравнивает SamePixels. После Run и трекинга публикуются кадр и результат под result_mutex. Счётчики FrameRateCounter защищены соответствующим mutex. Остановка возвращает nullopt. Не мутировать опубликованные Mat. Первая ошибка работника сохраняется под error_mutex.

## Файлы

- [src/core/pipeline/FpsStatistics.cpp](../../src/core/pipeline/FpsStatistics.cpp) — Оценка частот.
- [src/core/pipeline/FpsStatistics.hpp](../../src/core/pipeline/FpsStatistics.hpp) — Оценка частот.
- [src/core/pipeline/PipelineState.hpp](../../src/core/pipeline/PipelineState.hpp) — Почтовый ящик последнего кадра.
- [src/core/pipeline/Workers.cpp](../../src/core/pipeline/Workers.cpp) — Циклы обработки.
- [src/core/pipeline/Workers.hpp](../../src/core/pipeline/Workers.hpp) — Циклы обработки.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
const auto frame = state.WaitForFrameAfter(last_frame_id);
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
