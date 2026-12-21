# Источники кадров

Выберите descriptor из EnumerateCaptureSources, создайте реализацию, задайте Configure до Init. Поток захвата владеет COM, WGC или DXGI и вызывает Acquire. false означает отсутствие готового кадра на текущей итерации. Закрытое окно может вызвать исключение. Для монитора предусмотрено восстановление DXGI. TakeObservation забирает накопленные счётчики.

## Файлы

- [src/core/capture/CameraCapture.cpp](../../src/core/capture/CameraCapture.cpp) — Камера OpenCV.
- [src/core/capture/CameraCapture.hpp](../../src/core/capture/CameraCapture.hpp) — Камера OpenCV.
- [src/core/capture/CaptureReadback.hpp](../../src/core/capture/CaptureReadback.hpp) — Чтение GPU.
- [src/core/capture/CaptureSource.hpp](../../src/core/capture/CaptureSource.hpp) — Контракт источника.
- [src/core/capture/ScreenCapture.cpp](../../src/core/capture/ScreenCapture.cpp) — Монитор DXGI.
- [src/core/capture/ScreenCapture.hpp](../../src/core/capture/ScreenCapture.hpp) — Монитор DXGI.
- [src/core/capture/SourceCatalog.cpp](../../src/core/capture/SourceCatalog.cpp) — Перечень и фабрика.
- [src/core/capture/SourceCatalog.hpp](../../src/core/capture/SourceCatalog.hpp) — Перечень и фабрика.
- [src/core/capture/WindowCapture.cpp](../../src/core/capture/WindowCapture.cpp) — Клиентская область WGC.
- [src/core/capture/WindowCapture.hpp](../../src/core/capture/WindowCapture.hpp) — Клиентская область WGC.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
auto capture = CreateCaptureSource(source.kind);
capture->Configure({60, 1280, 720, true});
capture->Init(source);
FramePacket frame;
const bool ready = capture->Acquire(frame);
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
