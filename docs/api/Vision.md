# YoloInference, TensorView, YoloPostprocessor, ByteTracker, DrawOverlay

Сигнатуры из заголовков в пространстве yolo_nexus. Примеры предполагают созданные объекты и входные данные. Подробный порядок вызовов — в [архитектуре](../Architecture.md).

## [OnnxRuntimeLoader](../../src/core/inference/OnnxRuntimeLoader.hpp)

```cpp
void LoadOnnxRuntime();
```

Перед любым объектом Ort. Повторные вызовы сериализованы. Ищет DLL рядом с EXE, меняет каталог поиска процесса и удерживает модуль. Ошибка загрузки или версии API вызывает runtime_error.

```cpp
LoadOnnxRuntime();
```

## [DirectMlSession](../../src/core/inference/DirectMlSession.hpp)

```cpp
void AppendAmdDirectMlProvider(Ort::SessionOptions& options, int device_id = 0);
Ort::Session CreateDirectMlSession(const Ort::Env& env, const wchar_t* path, const Ort::SessionOptions& options, int width, int height, bool& packed_rgb);
```

Регистрация меняет параметры сессии. Аргумент device_id по умолчанию 0. Создание возвращает владельца Ort::Session и записывает packed_rgb. Путь UTF-16, размеры в пикселях. Env живёт дольше сессии. При отказе редактора графа пробуется обычный DirectML. Возможны Ort::Exception. Не менять options конкурентно.

```cpp
AppendAmdDirectMlProvider(options);
```

## [YoloInference](../../src/core/inference/YoloInference.hpp)

```cpp
void Init(const YoloInferenceSettings& settings);
void Run(const cv::Mat& bgr, const std::chrono::steady_clock::time_point& capture_ts, VisionResult& result, const FramePacket* prepared = nullptr);
const std::string& GetActiveBackend() const;
const YoloModelInfo& GetModelInfo() const;
const std::vector<DetectionClass>& GetDetectionClasses() const;
float GetModelLatencyMs() const;
```

Сначала LoadOnnxRuntime. Init получает настройки с путём UTF-8. Информация о модели и классы заимствуются до следующего Init или уничтожения объекта. Run записывает результат и время, принимает непустой BGR или BGRA, optional prepared только для упакованной детекции. Пакет живёт весь вызов. Run сериализован владельцем, возможны logic_error, invalid_argument, Ort::Exception и ошибки декодера.

```cpp
inference.Init(settings);
inference.Run(frame.bgr, frame.capture_ts, result);
```

## [InputPreprocessing](../../src/core/inference/InputPreprocessing.hpp)

```cpp
void PrepareYoloInput(const cv::Mat& bgr, int input_width, int input_height, cv::Mat& resized, cv::Mat& blob, bool packed_rgb = false);
cv::Rect PrepareLetterboxInput(const cv::Mat& bgr, int input_width, int input_height, cv::Mat& resized, cv::Mat& blob, bool packed_rgb = false);
void PrepareClassificationInput(const cv::Mat& bgr, int input_width, int input_height, cv::Mat& resized, cv::Mat& blob, bool packed_rgb = false);
void UndoDetectionLetterbox(const cv::Rect& content, cv::Size input_size, std::vector<Detection>& detections);
```

Вход 8-битный, три или четыре канала. Размеры положительны. resized и blob — отдельные рабочие буферы потока. Возвращаемый Rect определяет полезную область. Обратная операция изменяет detections, удаляет вырожденные рамки. Ошибки размера или типа — invalid_argument либо cv::Exception.

```cpp
auto content = PrepareLetterboxInput(bgr, 640, 640, resized, blob);
```

## [YoloPostprocessor](../../src/core/inference/postprocessing/YoloPostprocessor.hpp)

```cpp
void Process(const std::vector<TensorView>& outputs, const std::chrono::steady_clock::time_point& capture_ts, VisionResult& result);
```

Вектор представлений должен соответствовать PostprocessSettings и оставаться доступным до возврата. Метод сбрасывает result, заполняет ветвь выбранной задачи. Не вызывать параллельно на одном экземпляре. Недопустимые формы вызывают runtime_error.

```cpp
decoder.Process(outputs, timestamp, result);
```

## [ByteTracker](../../src/core/tracking/ByteTracker.hpp)

```cpp
void Update(VisionResult& result);
void Reset();
```

Один объект на последовательность. Update меняет ID и пути в результате, хранит историю. Reset очищает состояние. Не делить экземпляр между потоками. Конструктор проверяет пороги и может выбросить invalid_argument.

```cpp
tracker.Update(result);
tracker.Reset();
```

## [Overlay](../../src/core/overlay/Overlay.hpp)

```cpp
void DrawOverlay(cv::Mat& frame, const VisionResult& result, int input_width, int input_height, const std::vector<DetectionClass>& detection_classes, float mask_alpha);
```

Модифицирует собственный кадр BGR или BGRA. Размеры относятся к модели, mask_alpha в диапазоне 0…1. Передать неизменные result и классы. Исключить конкурирующую запись. Возможны ошибки OpenCV при несовместимых форматах.

```cpp
DrawOverlay(frame, result, 640, 640, classes, 0.45f);
```
