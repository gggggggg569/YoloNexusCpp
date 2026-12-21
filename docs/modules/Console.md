# Консоль и запуск

InitializeConsole → PromptForSource → PrintLaunchSummary → RunConsoleSession. Читает stdin либо YOLONEXUS_FIRST_MONITOR, выводит список и обновляет ConsoleDashboard по RuntimeSnapshot. При EOF завершается с ошибкой. Обработчик сигнала меняет atomic, UI читает его в цикле. Вызов RunConsoleSession блокирует вызывающий поток до завершения.

## Файлы

- [src/console/ConsoleApp.cpp](../../src/console/ConsoleApp.cpp) — Консоль и запуск.
- [src/console/ConsoleApp.hpp](../../src/console/ConsoleApp.hpp) — Консоль и запуск.
- [src/console/ConsoleDashboard.cpp](../../src/console/ConsoleDashboard.cpp) — Вывод панели.
- [src/console/ConsoleDashboard.hpp](../../src/console/ConsoleDashboard.hpp) — Вывод панели.
- [src/console/SourceSelection.cpp](../../src/console/SourceSelection.cpp) — Интерактивный выбор источника изображения.
- [src/console/SourceSelection.hpp](../../src/console/SourceSelection.hpp) — Интерактивный выбор источника изображения.
- [src/main.cpp](../../src/main.cpp) — Загрузка настроек, выбор источника и запуск сеанса.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
const auto source = PromptForSource(config_path);
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
