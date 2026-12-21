# вызовы между модулями

```mermaid
flowchart LR
    Console -->|Start| Runtime
    Runtime -->|GetSnapshot| Console
    Runtime -->|Run| Workers
    Workers -->|worker_error| Runtime
    Runtime -->|PumpMessages| PreviewWindow
    PreviewWindow -->|OnResize| D3DDisplay
    Runtime -->|RenderLatestFrame| PreviewRenderer
    PreviewRenderer --> D3DDisplay
```

[Контекст и ограничения](../Architecture.md)
