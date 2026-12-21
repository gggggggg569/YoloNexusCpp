# mutex, уведомления, завершение

```mermaid
sequenceDiagram
    participant C as Консоль
    participant R as Сеанс
    participant A as Захват
    participant I as Инференс
    R->>A: CaptureWorker
    R->>I: InferenceWorker
    A-->>I: frame_mutex и notify_one
    opt Изменились пиксели
        I-->>R: result_mutex и notify_one
        R->>R: Present
    end
    C->>R: Shutdown
    R->>A: RequestStop
    R->>I: notify_all
    A-->>R: join
    I-->>R: join
    R-->>C: join
```

[Контекст и ограничения](../Architecture.md)
