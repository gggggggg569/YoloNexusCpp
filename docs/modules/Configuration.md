# Параметры запуска

LoadConfigFile проверяет текст, затем консоль добавляет id выбранного источника. ValidateSettings проверяет ограничения и существование модели. Синтаксические ошибки дают runtime_error, неверные значения — invalid_argument. Не передавайте настройки в Start до выбора источника.

## Файлы

- [src/config/AppSettings.cpp](../../src/config/AppSettings.cpp) — Проверка настроек.
- [src/config/AppSettings.hpp](../../src/config/AppSettings.hpp) — Проверка настроек.
- [src/config/ConfigFile.cpp](../../src/config/ConfigFile.cpp) — Разбор файла.
- [src/config/ConfigFile.hpp](../../src/config/ConfigFile.hpp) — Разбор файла.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
auto settings = LoadConfigFile(config_path);
settings.source_kind = source.kind;
settings.source_id = source.id;
ValidateSettings(settings);
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
