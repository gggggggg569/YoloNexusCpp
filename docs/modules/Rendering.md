# Предпросмотр

RenderLatestFrame берёт согласованную пару под mutex, освобождает его и рисует в собственной копии. D3DDisplay обновляет текстуру и выполняет PresentFrame. При перекрытии Present может вернуть false. Окно и D3D обслуживаются runtime-потоком. PreviewWindow заимствует display до уничтожения окна. Ошибки resize передаются через GetLastError.

## Файлы

- [src/application/PreviewRenderer.cpp](../../src/application/PreviewRenderer.cpp) — Отображение результата на соответствующем кадре.
- [src/application/PreviewRenderer.hpp](../../src/application/PreviewRenderer.hpp) — Отображение результата на соответствующем кадре.
- [src/core/display/D3DDisplay.cpp](../../src/core/display/D3DDisplay.cpp) — Представление D3D11.
- [src/core/display/D3DDisplay.hpp](../../src/core/display/D3DDisplay.hpp) — Представление D3D11.
- [src/core/display/PreviewWindow.cpp](../../src/core/display/PreviewWindow.cpp) — Окно Win32.
- [src/core/display/PreviewWindow.hpp](../../src/core/display/PreviewWindow.hpp) — Окно Win32.
- [src/core/overlay/Overlay.cpp](../../src/core/overlay/Overlay.cpp) — Наложение результатов.
- [src/core/overlay/Overlay.hpp](../../src/core/overlay/Overlay.hpp) — Наложение результатов.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
cv::Mat overlay = frame.bgr.clone();
DrawOverlay(overlay, result, width, height, classes, 0.45f);
display.UpdateTexture(overlay);
const bool shown = display.PresentFrame();
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
