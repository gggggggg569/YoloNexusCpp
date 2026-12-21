# слои и границы

```mermaid
flowchart TD
    main --> Config
    main --> Console
    main --> RuntimeController
    Console --> RuntimeController
    RuntimeController --> Pipeline
    RuntimeController --> PreviewRenderer
    RuntimeController --> Hardware
    Pipeline --> Capture
    Pipeline --> Inference
    Pipeline --> Tracking
```

[Контекст и ограничения](../Architecture.md)
