# Выходы модели

Process обнуляет VisionResult и выбирает декодер. Raw кандидаты проходят отбор по классам и NMS. End-to-end уже содержит результаты. MapDecoders восстанавливает маски или плотные карты, Classification нормализует оценки при необходимости. Проверяются ранги и типы. Владельцы TensorView::data должны пережить вызов. Экземпляр хранит изменяемое состояние раскладки.

## Файлы

- [src/core/inference/postprocessing/Classification.cpp](../../src/core/inference/postprocessing/Classification.cpp) — Нормализация оценок и выбор классов.
- [src/core/inference/postprocessing/MapDecoders.cpp](../../src/core/inference/postprocessing/MapDecoders.cpp) — Декодирование масок, семантических меток и глубины.
- [src/core/inference/postprocessing/YoloPostprocessor.cpp](../../src/core/inference/postprocessing/YoloPostprocessor.cpp) — Декодирование тензоров.
- [src/core/inference/postprocessing/YoloPostprocessor.hpp](../../src/core/inference/postprocessing/YoloPostprocessor.hpp) — Декодирование тензоров.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
YoloPostprocessor decoder(settings);
VisionResult result;
decoder.Process(outputs, capture_ts, result);
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
