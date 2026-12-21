# Зависимости

|Компонент|Подключение и назначение|
|---|---|
|MSVC и Windows SDK|Проверены MSVC 19.44, SDK 10.0.26100.0, C++20 и x64. Нужны заголовки C++/WinRT и SDK для D3D11, DXGI, WGC, DirectShow, PDH, PSAPI и WIC.|
|OpenCV 4|[Манифест](../vcpkg.json) включает dnn, dshow и msmf. Проверена 4.12.0, версия зависит от состояния vcpkg. Компоненты core, imgproc, imgcodecs, dnn, videoio. WIC читает изображения в тестах без зависимости от JPEG/PNG в OpenCV.|
|ONNX Runtime DirectML 1.24.4|[Порт](../ports/onnxruntime-directml/portfile.cmake) получает NuGet, проверяет SHA512, устанавливает x64 headers, lib и DLL. Ручная инициализация ORT_API_MANUAL_INIT требует LoadOnnxRuntime до создания Ort::Env.|
|DirectML 1.15.4|Тот же порт. Поместить DirectML.dll, onnxruntime.dll и onnxruntime_providers_shared.dll в runtimes/directml рядом с EXE. Использовать драйвер с поддержкой DirectML.|
|Runtime C++|Для готовой Release-сборки требуется совместимый Microsoft Visual C++ Redistributable x64. Debug использует отладочный CRT из инструментов разработчика.|

Не смешивайте каталоги Debug и Release, triplet и версии заголовков ORT. Генерируемые файлы vcpkg, модели и бинарные пакеты не входят в дерево исходников. При упаковке сохраняйте уведомления об авторских правах зависимостей.
