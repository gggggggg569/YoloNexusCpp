# Руководство YoloNexusCpp

Приложение Windows для захвата изображения и выполнения моделей компьютерного зрения на ONNX Runtime. Начните с [быстрого старта](../README.md).

## Установка и работа

- [Обзор](Overview.md) · [Сборка и тестирование](Build.md) · [Зависимости](Dependencies.md)
- [Конфигурация](Configuration.md) · [Модели](Models.md) · [Устранение ошибок](Troubleshooting.md)

## Разработка

[Архитектура](Architecture.md) · [Структура](ProjectStructure.md) · [Оформление](CodeStyle.md)

### Модули

- [Консоль и запуск](modules/Console.md)
- [Параметры запуска](modules/Configuration.md)
- [Жизненный цикл сеанса](modules/Runtime.md)
- [Источники кадров](modules/Capture.md)
- [Потоки и статистика](modules/Pipeline.md)
- [Сессия ONNX](modules/Inference.md)
- [Подготовка входа](modules/Preprocessing.md)
- [Выходы модели](modules/Postprocessing.md)
- [Сопровождение объектов](modules/Tracking.md)
- [Предпросмотр](modules/Rendering.md)
- [Мониторинг процесса](modules/Hardware.md)
- [Общие типы и платформа](modules/Core.md)

### Интерфейсы

- [AppSettings, LoadConfigFile, ValidateSettings, RuntimeController и RuntimeSnapshot](api/Runtime.md)
- [ICaptureSource, FramePacket, PipelineState и workers](api/Frames.md)
- [YoloInference, TensorView, YoloPostprocessor, ByteTracker, DrawOverlay](api/Vision.md)
- [PreviewWindow, D3DDisplay, мониторы, ORT loader](api/Windows.md)
- [config.txt, env, ONNX metadata, DLL, аргументы утилит и коды выхода](api/External.md)

### Диаграммы

- [слои и границы](diagrams/Architecture.md)
- [вызовы между модулями](diagrams/Interaction.md)
- [порядок запуска и fallback](diagrams/Startup.md)
- [буферы и координаты](diagrams/DataFlow.md)
- [зависимости сборки и runtime](diagrams/Dependencies.md)
- [mutex, уведомления, завершение](diagrams/Threads.md)

## Изменения

[История](Changelog.md) · [Отчёт и производительность](RefactoringReport.md) · [Описание релиза](Release.md)
