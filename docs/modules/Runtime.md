# Жизненный цикл сеанса

Start копирует настройки и создаёт runtime-поток. Run подключает ORT, окно, потоки и мониторинг. Полученные ошибки публикуются как RuntimeStatus::Error. Владелец управляет Start и Shutdown последовательно. GetSnapshot возвращает копию под mutex. Shutdown может ждать драйвер.

## Файлы

- [src/application/PreviewRenderer.cpp](../../src/application/PreviewRenderer.cpp) — Отображение результата на соответствующем кадре.
- [src/application/PreviewRenderer.hpp](../../src/application/PreviewRenderer.hpp) — Отображение результата на соответствующем кадре.
- [src/application/RuntimeController.cpp](../../src/application/RuntimeController.cpp) — Управление сеансом.
- [src/application/RuntimeController.hpp](../../src/application/RuntimeController.hpp) — Управление сеансом.
- [src/application/RuntimeSnapshot.hpp](../../src/application/RuntimeSnapshot.hpp) — Состояние для консоли.
- [src/application/RuntimeTelemetry.cpp](../../src/application/RuntimeTelemetry.cpp) — Сбор показателей сеанса и подсчёт результатов по классам.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
RuntimeController runtime;
runtime.Start(settings, source.name);
const auto state = runtime.GetSnapshot();
runtime.Shutdown();
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
