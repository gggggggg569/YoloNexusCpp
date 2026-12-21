# порядок запуска и fallback

```mermaid
sequenceDiagram
    participant C as wmain
    participant R as RuntimeController
    participant Y as YoloInference
    C->>C: Загрузка config и выбор источника
    C->>R: Start
    R->>R: LoadOnnxRuntime
    R->>Y: Init
    alt DirectML доступен
        Y-->>R: DirectML
    else Ошибка инициализации DirectML
        Y-->>R: CPU или исключение
    end
    opt Успешная сессия
        R->>R: Окно и рабочие потоки
    end
    R-->>C: GetSnapshot
```

[Контекст и ограничения](../Architecture.md)
