// ============================================================================
//  Workers.cpp
//  Циклы обработки.
// ============================================================================

#include "core/pipeline/Workers.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "core/Timing.hpp"
#include "core/capture/SourceCatalog.hpp"
#include "core/inference/InputPreprocessing.hpp"
#include "core/pipeline/FpsStatistics.hpp"

#include <windows.h>

namespace yolo_nexus
{
namespace
{

void StoreWorkerError(PipelineState& state, std::string message)
{
    {
        std::lock_guard<std::mutex> lock(state.error_mutex);
        if (state.worker_error.empty())
        {
            state.worker_error = std::move(message);
        }
    }
    state.RequestStop();
}

}


void CaptureWorker(
    PipelineState&          state,
    CaptureSourceDescriptor descriptor,
    CaptureOptions          options,
    cv::Size                packed_size
)
{
    try
    {
        if (state.stop_requested.load())
        {
            return;
        }
        auto capture = CreateCaptureSource(descriptor.kind);
        capture->Configure(options);
        capture->Init(descriptor);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
        using namespace std::chrono;

        cv::Mat       scratch;
        double        capture_latency_sum_ms = 0.0;
        std::uint64_t capture_count          = 0;
        std::uint64_t next_frame_id          = 1;
        const bool    gpu_capture            = descriptor.kind != CaptureSourceKind::Camera;
        const auto    interval               = options.target_fps > 0
                                                   ? microseconds(1'000'000LL / options.target_fps)
                                                   : microseconds::zero();
        auto          next_readback          = steady_clock::now();

        while (!state.stop_requested.load())
        {
            const auto  began = steady_clock::now();
            FramePacket packet;
            const bool  acquired = capture->Acquire(packet) && !packet.bgr.empty();
            const auto  observed = capture->TakeObservation();
            const auto  now      = steady_clock::now();
            if (observed.source_frames || observed.dropped_frames)
            {
                std::lock_guard lock(state.frame_mutex);
                state.source_rates.Record(now, observed.source_frames);
                state.source_drops += observed.dropped_frames;
            }
            if (acquired)
            {
                if (!packed_size.empty())
                {
                    packet.input_content = PrepareLetterboxInput(
                        packet.bgr,
                        packed_size.width,
                        packed_size.height,
                        scratch,
                        packet.packed_input,
                        true
                    );
                    packet.preparation_ms =
                        duration<float, std::milli>(steady_clock::now() - now).count();
                }
                packet.frame_id                = next_frame_id++;
                const float capture_latency_ms = capture->GetCaptureLatencyMs();
                state.capture_latency_ms.store(capture_latency_ms);
                capture_latency_sum_ms += capture_latency_ms;
                ++capture_count;
                state.average_capture_latency_ms.store(
                    static_cast<float>(capture_latency_sum_ms / static_cast<double>(capture_count))
                );

                {
                    std::lock_guard<std::mutex> lock(state.frame_mutex);
                    state.latest_frame = std::move(packet);
                    state.capture_rates.Record(steady_clock::now());
                }
                state.frame_condition.notify_one();
                if (gpu_capture && interval != microseconds::zero())
                {
                    next_readback = (std::max)(next_readback + interval, began);
                    PreciseWaitUntil(next_readback);
                }
            }
        }
    }
    catch (const std::exception& error)
    {
        StoreWorkerError(state, "Capture error: " + std::string(error.what()));
    }
}


void InferenceWorker(
    PipelineState&      state,
    YoloInference&      inference,
    int                 target_fps,
    bool                tracking_enabled,
    ByteTrackerSettings tracker_settings
)
{
    try
    {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        using namespace std::chrono;

        const auto interval =
            target_fps == 0 ? microseconds::zero() : microseconds(1'000'000LL / target_fps);
        auto          next_frame_time      = steady_clock::now();
        auto          last_completion_time = steady_clock::time_point{};
        FpsStatistics fps_statistics;
        auto          next_statistics_update   = steady_clock::now();
        double        result_sum_ms            = 0;
        double        inference_latency_sum_ms = 0.0;
        std::uint64_t inference_count          = 0;
        std::uint64_t last_frame_id            = 0;
        cv::Mat       previous_image;
        ByteTracker   tracker(tracker_settings);

        while (!state.stop_requested.load())
        {
            if (next_frame_time > steady_clock::now())
            {
                PreciseWaitUntil(next_frame_time);
            }

            const auto frame = state.WaitForFrameAfter(last_frame_id);
            if (!frame)
            {
                break;
            }
            const auto& packet  = *frame;
            const auto  skipped = packet.frame_id - last_frame_id - 1;
            last_frame_id       = packet.frame_id;
            if (SamePixels(previous_image, packet.bgr))
            {
                std::lock_guard lock(state.result_mutex);
                state.pipeline_drops += skipped;
                ++state.duplicate_frames;
                continue;
            }
            previous_image = packet.bgr;

            auto result = std::make_shared<VisionResult>();
            // После простоя не пытаемся наверстать пропущенные интервалы.
            const auto started = steady_clock::now();
            next_frame_time    = started - next_frame_time >= interval ? started + interval
                                                                       : next_frame_time + interval;
            inference.Run(
                packet.bgr,
                packet.capture_ts,
                *result,
                packet.packed_input.empty() ? nullptr : &packet
            );
            const float inference_latency_ms = inference.GetModelLatencyMs();
            state.preprocessing_latency_ms.store(inference.GetPreprocessingLatencyMs());
            state.frame_age_ms.store(inference.GetFrameAgeMs());
            if (tracking_enabled && SupportsTracking(result->task))
            {
                tracker.Update(*result);
            }

            const auto now = steady_clock::now();
            {
                std::lock_guard<std::mutex> lock(state.result_mutex);
                state.inference_rates.Record(now);
                state.latest_result       = std::move(result);
                state.latest_result_frame = packet;
                state.latest_result_frame.packed_input.release();
                ++state.result_revision;
                const float elapsed = duration<float, std::milli>(now - packet.capture_ts).count();
                state.detection_latency_ms.store(elapsed);
                result_sum_ms += elapsed;
                state.average_result_ms.store(
                    static_cast<float>(result_sum_ms / state.result_revision)
                );
                state.unique_inference_rates.Record(now);
                state.pipeline_drops += skipped;
            }

            state.result_condition.notify_one();
            state.inference_latency_ms.store(inference_latency_ms);
            inference_latency_sum_ms += inference_latency_ms;
            ++inference_count;
            state.average_inference_latency_ms.store(
                static_cast<float>(inference_latency_sum_ms / static_cast<double>(inference_count))
            );

            if (last_completion_time != steady_clock::time_point{})
            {
                const float elapsed_seconds = duration<float>(now - last_completion_time).count();
                if (elapsed_seconds > 0.0f)
                {
                    fps_statistics.AddSample(1.0f / elapsed_seconds);
                }
            }
            last_completion_time = now;

            if (now >= next_statistics_update)
            {
                const FpsSummary summary = fps_statistics.Calculate();
                state.maximum_inference_fps.store(summary.maximum);
                state.one_percent_low_inference_fps.store(summary.one_percent_low);
                state.point_one_percent_low_inference_fps.store(summary.point_one_percent_low);
                next_statistics_update = now + seconds(1);
            }
        }
    }
    catch (const std::exception& error)
    {
        StoreWorkerError(state, "Inference error: " + std::string(error.what()));
    }
}

}
