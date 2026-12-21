# ICaptureSource, FramePacket, PipelineState и workers

Сигнатуры из заголовков в пространстве yolo_nexus. Примеры предполагают созданные объекты и входные данные. Подробный порядок вызовов — в [архитектуре](../Architecture.md).

## [SourceCatalog](../../src/core/capture/SourceCatalog.hpp)

```cpp
std::vector<CaptureSourceDescriptor> EnumerateCaptureSources();
std::unique_ptr<ICaptureSource> CreateCaptureSource(CaptureSourceKind kind);
int ResolveCameraIndex(const CaptureSourceDescriptor& descriptor);
```

Перечисление может вернуть неполный список. Фабрика возвращает unique_ptr, Configure и Init вызываются позже. Разрешение номера камеры учитывает стабильное имя при наличии. Возможны invalid_argument и runtime_error при ошибке ID или исчезновении камеры.

```cpp
auto sources = EnumerateCaptureSources();
```

## [CaptureSource](../../src/core/capture/CaptureSource.hpp)

```cpp
virtual void Configure(const CaptureOptions& options);
virtual void Init(const CaptureSourceDescriptor& descriptor) = 0;
virtual bool Acquire(FramePacket& frame) = 0;
virtual float GetCaptureLatencyMs() const = 0;
CaptureObservation TakeObservation();
```

Один поток на экземпляр. После Configure и Init вызывайте Acquire с доступным для записи пакетом. При false пакет не потреблять. Ошибки устройства могут вызвать исключение. Задержка в мс. Чтение наблюдения сбрасывает накопители.

```cpp
auto capture = CreateCaptureSource(source.kind);
capture->Configure({});
capture->Init(source);
```

## [PipelineState](../../src/core/pipeline/PipelineState.hpp)

```cpp
inline bool SamePixels(const cv::Mat& a, const cv::Mat& b);
std::optional<FramePacket> WaitForFrameAfter(std::uint64_t frame_id);
void RequestStop();
```

Сравниваются непустые Mat одного формата с учётом шага. Ожидание блокируется до большего ID или stop, возвращает пакет с разделяемой памятью либо nullopt. Не удерживать mutex при входе. RequestStop будит ожидающих. Ошибки системной синхронизации не подавляются.

```cpp
auto next = state.WaitForFrameAfter(0);
```

## [Workers](../../src/core/pipeline/Workers.hpp)

```cpp
void CaptureWorker(PipelineState& state, CaptureSourceDescriptor descriptor, CaptureOptions options, cv::Size packed_size);
void InferenceWorker(PipelineState& state, YoloInference& inference, int target_fps, bool tracking_enabled, ByteTrackerSettings tracker_settings);
```

Два блокирующих цикла для разных потоков. state и inference должны жить до join. packed_size задаётся только для RGB8 Detection. Нулевой target_fps снимает таймер. Исключения std::exception сохраняются в worker_error и вызывают остановку.

```cpp
CaptureWorker(state, source, options, cv::Size{});
```
