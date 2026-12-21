# PreviewWindow, D3DDisplay, мониторы, ORT loader

Сигнатуры из заголовков в пространстве yolo_nexus. Примеры предполагают созданные объекты и входные данные. Подробный порядок вызовов — в [архитектуре](../Architecture.md).

## [PreviewWindow](../../src/core/display/PreviewWindow.hpp)

```cpp
void Create(int client_width, int client_height, const std::wstring& title);
void AttachDisplay(D3DDisplay& display);
bool PumpMessages();
void RequestClose() const;
const std::string& GetLastError() const;
```

Вызывает Win32 в потоке окна. Create владеет HWND. AttachDisplay заимствует объект до конца жизни окна. PumpMessages возвращает false после выхода. RequestClose отправляет сообщение. Ошибка создания даёт runtime_error, ошибка resize доступна как ссылка до следующего изменения.

```cpp
window.Create(1280, 720, L"Preview");
```

## [D3DDisplay](../../src/core/display/D3DDisplay.hpp)

```cpp
void Init(HWND hwnd, int width, int height);
void UpdateTexture(const cv::Mat& bgr);
bool PresentFrame();
void OnResize();
FrameRates SampleFrameRates();
```

Действующий HWND и размеры в пикселях. Создаёт устройство и swap chain. Копирует пиксели кадра в текстуру, PresentFrame сообщает об успешном представлении. Операции D3D выполнять в одном потоке. Ошибки HRESULT преобразуются в runtime_error.

```cpp
display.Init(window.GetHandle(), 1280, 720);
window.AttachDisplay(display);
```

## [SystemInfo](../../src/core/hardware/SystemInfo.hpp)

```cpp
SystemInfoSnapshot CollectSystemInfo();
std::string FormatBytes(std::uint64_t bytes);
```

Читает сведения об оборудовании и возвращает собственные значения. Часть полей может остаться нулевой, возможны ошибки выделения памяти. FormatBytes формирует строку размера. Отдельные снимки не делят изменяемые буферы.

```cpp
const auto info = CollectSystemInfo();
```

## [CpuMonitor](../../src/core/hardware/CpuMonitor.hpp)

```cpp
CpuSample Sample();
```

На одном экземпляре вызывать последовательно. Обновляет время предыдущей выборки. Возвращает процент процесса, первый замер и ошибка GetProcessTimes дают ноль.

```cpp
const auto sample = cpu.Sample();
```

## [GpuMonitor](../../src/core/hardware/GpuMonitor.hpp)

```cpp
GpuSample Sample();
```

Один владелец PDH query. Обновляет рабочий буфер, возвращает максимальную загрузку движка процесса. При недоступном счётчике возвращает ноль, при росте буфера возможно bad_alloc.

```cpp
const auto sample = gpu.Sample();
```

## [MemoryMonitor](../../src/core/hardware/MemoryMonitor.hpp)

```cpp
MemorySample Sample() const;
```

Читает working set текущего процесса и физическую память. Нет заимствованных выходных данных. При отказе API соответствующие поля остаются нулевыми.

```cpp
const auto sample = memory.Sample();
```
