# Сессия ONNX

LoadOnnxRuntime должен предшествовать конструктору YoloInference. Init пытается создать DirectML session с RGB8, при необходимости — обычную сессию, затем CPU. При невалидном task или тензоре Init выбрасывает исключение. Run изменяет внутренние буферы и заполняет результат. Один экземпляр обслуживает одного работника.

## Файлы

- [src/core/inference/ClassMetadata.cpp](../../src/core/inference/ClassMetadata.cpp) — Словарь классов.
- [src/core/inference/ClassMetadata.hpp](../../src/core/inference/ClassMetadata.hpp) — Словарь классов.
- [src/core/inference/DirectMlSession.cpp](../../src/core/inference/DirectMlSession.cpp) — Сессия DirectML.
- [src/core/inference/DirectMlSession.hpp](../../src/core/inference/DirectMlSession.hpp) — Сессия DirectML.
- [src/core/inference/ModelMetadata.cpp](../../src/core/inference/ModelMetadata.cpp) — Интерпретация метаданных ONNX.
- [src/core/inference/ModelMetadata.hpp](../../src/core/inference/ModelMetadata.hpp) — Интерпретация метаданных ONNX.
- [src/core/inference/OnnxRuntimeLoader.cpp](../../src/core/inference/OnnxRuntimeLoader.cpp) — Привязка ORT.
- [src/core/inference/OnnxRuntimeLoader.hpp](../../src/core/inference/OnnxRuntimeLoader.hpp) — Привязка ORT.
- [src/core/inference/YoloInference.cpp](../../src/core/inference/YoloInference.cpp) — Инференс ONNX.
- [src/core/inference/YoloInference.hpp](../../src/core/inference/YoloInference.hpp) — Инференс ONNX.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
LoadOnnxRuntime();
YoloInference inference;
inference.Init(settings);
VisionResult result;
inference.Run(frame.bgr, frame.capture_ts, result);
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
