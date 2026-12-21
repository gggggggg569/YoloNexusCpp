# AppSettings, LoadConfigFile, ValidateSettings, RuntimeController и RuntimeSnapshot

Сигнатуры из заголовков в пространстве yolo_nexus. Примеры предполагают созданные объекты и входные данные. Подробный порядок вызовов — в [архитектуре](../Architecture.md).

## [ConfigFile](../../src/config/ConfigFile.hpp)

```cpp
AppSettings LoadConfigFile(const std::filesystem::path& config_path);
```

Читает UTF-8 по пути, возвращает отдельные настройки без source_id. Ошибки открытия и структуры вызывают runtime_error. Допустимы независимые чтения неизменяемого файла.

```cpp
auto settings = LoadConfigFile("config.txt");
```

## [AppSettings](../../src/config/AppSettings.hpp)

```cpp
void ValidateSettings(const AppSettings& settings);
```

После выбора источника проверяет модель на диске, диапазоны и ID. Данные не меняются. Неверные параметры дают invalid_argument, операции пути могут вызвать filesystem_error.

```cpp
ValidateSettings(settings);
```

## [RuntimeController](../../src/application/RuntimeController.hpp)

```cpp
void Start(const AppSettings& settings, std::string source_name);
RuntimeSnapshot GetSnapshot() const;
void RequestStop();
void Shutdown();
```

Start принимает проверенные настройки и отображаемое имя, удерживает копии и создаёт поток. Повторный запуск активного сеанса приводит к logic_error. GetSnapshot возвращает копию под mutex. RequestStop сигнализирует работникам, Shutdown ждёт завершения. Управлять запуском и присоединением последовательно из потока владельца. Асинхронный отказ виден в status_text.

```cpp
runtime.Start(settings, source.name);
const auto status = runtime.GetSnapshot().status;
runtime.Shutdown();
```

## [RuntimeSnapshot](../../src/application/RuntimeSnapshot.hpp)

```cpp
bool IsRuntimeActive(RuntimeStatus status);
[[nodiscard]] constexpr bool IsRuntimeFinished(RuntimeStatus status);
```

Проверяют значение enum без доступа к объекту. Starting, Running и Stopping активны. Stopped и Error конечны, в том числе при первом опросе. Нет владения и побочных эффектов.

```cpp
const bool done = IsRuntimeFinished(snapshot.status);
```

## [ConsoleApp](../../src/console/ConsoleApp.hpp)

```cpp
void InitializeConsole();
int RunConsoleSession(const AppSettings& settings, const CaptureSourceDescriptor& source, RuntimeController& runtime);
```

Инициализация меняет состояние процесса и консоли. Вызывать один раз в главном потоке. Сеанс использует переданный контроллер и выбранное устройство до выхода, возвращает 0 или 1. Ошибки Start могут выйти к wmain.

```cpp
InitializeConsole();
```
