# Сборка, тесты и измерения

В Windows x64 установите Visual Studio с MSVC C++20 и Windows SDK, CMake ≥ 3.25 и vcpkg. Выполните команды из корня в Developer PowerShell. Если vcpkg отсутствует в PATH, используйте полный путь к vcpkg.exe и задайте VCPKG_ROOT. В профиле windows-x64 используется генератор Visual Studio. При наличии переменной CMAKE_GENERATOR проверьте поддержку x64 и нескольких конфигураций.

```powershell
vcpkg install --triplet x64-windows --x-wait-for-lock
cmake --preset windows-x64
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure --no-tests=error
cmake --build --preset release
ctest --preset release
```

Альтернативная сборка приложения из того же дерева vcpkg_installed

```powershell
msbuild YoloNexus.vcxproj /p:Platform=x64 /p:Configuration=Debug
msbuild YoloNexus.vcxproj /p:Platform=x64 /p:Configuration=Release
```

Проверьте config.txt в build/Release или out/x64/Release, заполните model_path и запустите YoloNexusCpp.exe в выбранном каталоге. Debug хранит отдельную копию. Автоматически копируется только отсутствующая конфигурация при сборке EXE. Для ручного сброса сохраните свой файл и скопируйте шаблон из корня.

## Проверки с моделью

CTest запускает десять проверок. source_catalog_tests требует интерактивного рабочего стола и монитора. Обычный capture_rate_tests проверяет доставку кадров без модели. Реальный захват, совместимость и benchmark выполняются отдельно. Замените путь и размеры в примере на свои.

```powershell
$model = (Resolve-Path .\model.onnx).Path
.\build\Release\onnxruntime_loader_tests.exe directml $model
.\build\Release\yolo_model_compatibility_tests.exe $model
.\build\Release\inference_benchmark.exe $model 640 640 500
.\build\Release\capture_rate_tests.exe $model 0 window 0 640 full
.\build\Release\capture_rate_tests.exe $model 0 monitor 0 640 full
.\build\Release\overlay_tests.exe --benchmark
```

Для сравнения используйте один и тот же кадр, backend, разрешение и лимиты. Дождитесь окончания сборки. Во время проверки окна оставьте тестовое окно доступным. Для проверки экрана убедитесь, что на нём нет конфиденциальных данных. Подробности измерений и их ограничения — в [отчёте](RefactoringReport.md). При ошибке смотрите [диагностику](Troubleshooting.md).
