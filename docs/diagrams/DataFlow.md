# буферы и координаты

```mermaid
flowchart TD
    Capture --> FramePacket
    FramePacket --> SamePixels
    SamePixels -->|Совпадение| Skip[Пропуск без обновления трекера]
    SamePixels -->|Новый кадр| Input[RGB8 или FP32]
    Input --> ONNX --> Decode --> Filter --> Tracking
    Tracking --> Pair[Кадр и VisionResult]
    Pair --> Overlay --> Present
```

[Контекст и ограничения](../Architecture.md)
