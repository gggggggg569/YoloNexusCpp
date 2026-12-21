// ============================================================================
//  RuntimeController.cpp
//  Управление сеансом.
// ============================================================================

#include "application/RuntimeController.hpp"

#include "application/PreviewRenderer.hpp"
#include "core/Timing.hpp"
#include "core/capture/SourceCatalog.hpp"
#include "core/display/D3DDisplay.hpp"
#include "core/display/PreviewWindow.hpp"
#include "core/hardware/CpuMonitor.hpp"
#include "core/hardware/GpuMonitor.hpp"
#include "core/hardware/MemoryMonitor.hpp"
#include "core/inference/OnnxRuntimeLoader.hpp"
#include "core/inference/YoloInference.hpp"
#include "core/pipeline/Workers.hpp"
#include "core/platform/Utf8.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace yolo_nexus
{
bool IsRuntimeActive(RuntimeStatus status)
{
    return status == RuntimeStatus::Starting || status == RuntimeStatus::Running ||
           status == RuntimeStatus::Stopping;
}


RuntimeController::~RuntimeController()
{
    Shutdown();
}


void RuntimeController::Start(const AppSettings& settings, std::string source_name)
{
    ValidateSettings(settings);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (IsRuntimeActive(snapshot_.status))
        {
            throw std::logic_error("The pipeline is already running.");
        }
    }

    if (runtime_thread_.joinable())
    {
        runtime_thread_.join();
    }

    stop_requested_.store(false);
    auto state = std::make_shared<PipelineState>();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pipeline_state_                       = state;
        snapshot_                             = RuntimeSnapshot{};
        snapshot_.status                      = RuntimeStatus::Starting;
        snapshot_.status_text                 = "Initializing the pipeline...";
        snapshot_.active_source               = source_name;
        snapshot_.target_fps                  = settings.inference_fps;
        snapshot_.source_timestamps_available = settings.source_kind != CaptureSourceKind::Camera;
    }

    try
    {
        runtime_thread_ = std::thread(
            &RuntimeController::Run,
            this,
            settings,
            std::move(source_name),
            std::move(state)
        );
    }
    catch (...)
    {
        std::lock_guard lock(mutex_);
        pipeline_state_.reset();
        snapshot_.status      = RuntimeStatus::Error;
        snapshot_.status_text = "Cannot start runtime thread.";
        throw;
    }
}


void RuntimeController::RequestStop()
{
    stop_requested_.store(true);

    std::shared_ptr<PipelineState> state;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        state = pipeline_state_;
        if (IsRuntimeActive(snapshot_.status))
        {
            snapshot_.status      = RuntimeStatus::Stopping;
            snapshot_.status_text = "Stopping...";
        }
    }
    if (state)
    {
        state->RequestStop();
    }

    const HWND hwnd = preview_hwnd_.load();
    if (hwnd != nullptr)
    {
        PostMessageW(hwnd, WM_CLOSE, 0, 0);
    }
}


void RuntimeController::Shutdown()
{
    RequestStop();
    if (runtime_thread_.joinable())
    {
        runtime_thread_.join();
    }
}


RuntimeSnapshot RuntimeController::GetSnapshot() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshot_;
}


void RuntimeController::Run(
    AppSettings                    settings,
    std::string                    source_name,
    std::shared_ptr<PipelineState> state
)
{
    std::thread                    capture_thread;
    std::thread                    inference_thread;
    std::unique_ptr<YoloInference> inference;
    std::string                    error_message;
    bool                           preview_closed_by_user = false;

    try
    {
        LoadOnnxRuntime();
        inference = std::make_unique<YoloInference>();
        inference->Init(
            {PathToUtf8(settings.model_path),
             settings.input_width,
             settings.input_height,
             settings.detection_classes,
             settings.use_model_classes,
             settings.classification_top_k,
             settings.confidence_threshold,
             settings.nms_threshold,
             settings.mask_threshold}
        );

        {
            std::lock_guard<std::mutex> lock(mutex_);
            const YoloModelInfo&        model_info = inference->GetModelInfo();
            snapshot_.active_backend               = inference->GetActiveBackend();
            snapshot_.active_device                = snapshot_.active_backend == "DirectML"
                                                         ? GpuMonitor::GetPrimaryGpuName()
                                                         : CpuMonitor::GetCpuName();
            snapshot_.model_version                = model_info.version;
            snapshot_.model_task                   = std::string(VisionTaskName(model_info.task));
            snapshot_.model_parameter_count        = model_info.parameter_count;
            snapshot_.tracking_active =
                settings.tracking_enabled && SupportsTracking(model_info.task);
            snapshot_.detection_class_counts.clear();
            for (const DetectionClass& detection_class : inference->GetDetectionClasses())
            {
                snapshot_.detection_class_counts.push_back(
                    {detection_class.id, detection_class.name, 0}
                );
            }
        }

        D3DDisplay    display;
        PreviewWindow preview_window;
        preview_window
            .Create(settings.preview_width, settings.preview_height, L"Yolo Nexus Preview");
        preview_hwnd_.store(preview_window.GetHandle());
        struct PreviewHandleGuard
        {
            std::atomic<HWND>& handle;
            ~PreviewHandleGuard()
            {
                handle.store(nullptr);
            }
        } preview_guard{preview_hwnd_};

        display.Init(preview_window.GetHandle(), settings.preview_width, settings.preview_height);
        preview_window.AttachDisplay(display);

        const auto& info               = inference->GetModelInfo();
        const bool  prepare_in_capture = settings.inference_fps == 0 &&
                                         settings.source_kind != CaptureSourceKind::Camera &&
                                         info.packed_rgb && info.task == VisionTask::Detection;
        capture_thread                 = std::thread(
            CaptureWorker,
            std::ref(*state),
            CaptureSourceDescriptor{settings.source_kind, settings.source_id, source_name},
            CaptureOptions{settings.inference_fps,
                           (std::max)(settings.input_width, settings.preview_width),
                           (std::max)(settings.input_height, settings.preview_height),
                           true},
            prepare_in_capture ? cv::Size(info.input_width, info.input_height) : cv::Size{}
        );
        ByteTrackerSettings tracker_settings;
        tracker_settings.maximum_lost_frames    = settings.tracking_buffer_frames;
        tracker_settings.maximum_history_points = settings.tracking_history_points;

        inference_thread = std::thread(
            InferenceWorker,
            std::ref(*state),
            std::ref(*inference),
            // Для GPU частоту уже ограничивает поток захвата.
            settings.source_kind == CaptureSourceKind::Camera ? settings.inference_fps : 0,
            settings.tracking_enabled,
            tracker_settings
        );

        SetStatus(RuntimeStatus::Running, "Neural network is running");

        GpuMonitor    gpu_monitor;
        CpuMonitor    cpu_monitor;
        MemoryMonitor memory_monitor;
        const auto    draw_interval =
            std::chrono::microseconds(settings.draw_fps ? 1'000'000LL / settings.draw_fps : 0);
        auto next_draw_time      = std::chrono::steady_clock::now();
        auto next_telemetry_time = next_draw_time;

        PreviewFrameCache preview_cache;

        bool redraw = true;
        while (!stop_requested_.load() && !state->stop_requested.load())
        {
            if (!preview_window.PumpMessages())
            {
                preview_closed_by_user = true;
                break;
            }
            if (!preview_window.GetLastError().empty())
            {
                throw std::runtime_error(preview_window.GetLastError());
            }

            if ((redraw || settings.draw_fps || display.NeedsRedraw()) &&
                !IsIconic(preview_window.GetHandle()))
            {
                RenderLatestFrame(
                    *state,
                    display,
                    inference->GetModelInfo().input_width,
                    inference->GetModelInfo().input_height,
                    inference->GetDetectionClasses(),
                    settings.mask_alpha,
                    preview_cache
                );
            }

            const auto now = std::chrono::steady_clock::now();
            if (now >= next_telemetry_time)
            {
                const GpuSample    gpu    = gpu_monitor.Sample();
                const CpuSample    cpu    = cpu_monitor.Sample();
                const MemorySample memory = memory_monitor.Sample();
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    snapshot_.gpu_load_percent     = gpu.process_load_percent;
                    snapshot_.cpu_load_percent     = cpu.process_load_percent;
                    snapshot_.memory_load_percent  = memory.process_load_percent;
                    snapshot_.process_memory_bytes = memory.process_working_set_bytes;
                }
                UpdateTelemetry(
                    *state,
                    inference->GetDetectionClasses(),
                    inference->GetModelInfo().task,
                    display.SampleFrameRates()
                );
                SetWindowTextW(
                    preview_window.GetHandle(),
                    BuildPreviewTitle(GetSnapshot()).c_str()
                );
                next_telemetry_time = now + std::chrono::seconds(1);
            }

            if (!settings.draw_fps)
            {
                // Новый результат будит окно сразу. Периодический опрос сообщений нужен
                // и для неподвижного источника или свёрнутого окна.
                std::unique_lock lock(state->result_mutex);
                const auto       revision = state->result_revision;
                redraw                    = revision != preview_cache.presented_revision;
                if (!redraw || IsIconic(preview_window.GetHandle()))
                {
                    redraw = state->result_condition.wait_for(
                        lock,
                        std::chrono::milliseconds(16),
                        [&]
                        {
                            return state->stop_requested.load() ||
                                   state->result_revision != revision;
                        }
                    );
                }
                continue;
            }
            next_draw_time += draw_interval;
            if (next_draw_time < std::chrono::steady_clock::now())
            {
                next_draw_time = std::chrono::steady_clock::now();
            }
            PreciseWaitUntil(next_draw_time);
        }
    }
    catch (const std::exception& error)
    {
        error_message = error.what();
    }

    state->RequestStop();
    if (capture_thread.joinable())
    {
        capture_thread.join();
    }
    if (inference_thread.joinable())
    {
        inference_thread.join();
    }
    if (error_message.empty())
    {
        std::lock_guard<std::mutex> lock(state->error_mutex);
        error_message = state->worker_error;
    }


    {
        std::lock_guard<std::mutex> lock(mutex_);
        pipeline_state_.reset();
        if (!error_message.empty())
        {
            snapshot_.status      = RuntimeStatus::Error;
            snapshot_.status_text = error_message;
        }
        else
        {
            snapshot_.status      = RuntimeStatus::Stopped;
            snapshot_.status_text = preview_closed_by_user ? "Preview closed" : "Pipeline stopped";
        }
    }
}


void RuntimeController::SetStatus(RuntimeStatus status, std::string text)
{
    std::lock_guard<std::mutex> lock(mutex_);
    snapshot_.status      = status;
    snapshot_.status_text = std::move(text);
}


}
