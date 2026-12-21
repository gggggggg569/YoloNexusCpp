# Подготовка входа

BGR/BGRA 8 бит преобразуется в RGB8 NHWC или нормализованный FP32 NCHW. Detection заполняет поля значением 114 и возвращает content. Классификация использует центральную область. Остальные модели используют растяжение. Пустое изображение или неположительные размеры приводят к invalid_argument. Выходные Mat принадлежат вызывающему потоку.

## Файлы

- [src/core/inference/InputPreprocessing.cpp](../../src/core/inference/InputPreprocessing.cpp) — Подготовка входа.
- [src/core/inference/InputPreprocessing.hpp](../../src/core/inference/InputPreprocessing.hpp) — Подготовка входа.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
cv::Mat resized, blob;
const auto content = PrepareLetterboxInput(bgr, 640, 640, resized, blob, true);
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
