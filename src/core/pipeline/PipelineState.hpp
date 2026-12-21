// ============================================================================
//  PipelineState.hpp
//  Почтовый ящик последнего кадра.
// ============================================================================

#pragma once

#include "core/Types.hpp"
#include "core/pipeline/FpsStatistics.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace yolo_nexus
{

// Шаг строк может различаться. Сравниваем только пиксели.
inline bool SamePixels(const cv::Mat& a, const cv::Mat& b)
{
    if (a.empty() || a.size() != b.size() || a.type() != b.type())
    {
        return false;
    }
    const auto bytes = a.cols * a.elemSize();
    if (a.isContinuous() && b.isContinuous())
    {
        return std::memcmp(a.data, b.data, bytes * a.rows) == 0;
    }
    for (int row = 0; row < a.rows; ++row)
    {
        if (std::memcmp(a.ptr(row), b.ptr(row), bytes) != 0)
        {
            return false;
        }
    }
    return true;
}


struct PipelineState
{
    void RequestStop()
    {
        {
            std::lock_guard<std::mutex> lock(frame_mutex);
            stop_requested.store(true);
        }
        frame_condition.notify_all();
        result_condition.notify_all();
    }

    std::optional<FramePacket> WaitForFrameAfter(std::uint64_t frame_id)
    {
        std::unique_lock lock(frame_mutex);
        frame_condition.wait(
            lock,
            [&]
            {
                return stop_requested.load() || (latest_frame && latest_frame->frame_id > frame_id);
            }
        );
        if (stop_requested.load())
        {
            return std::nullopt;
        }
        return latest_frame;
    }

    std::mutex                          frame_mutex;
    std::condition_variable             frame_condition;
    std::condition_variable             result_condition;
    std::mutex                          result_mutex;
    std::mutex                          error_mutex;
    std::optional<FramePacket>          latest_frame;
    FrameRateCounter                    source_rates;           // Под защитой frame_mutex
    FrameRateCounter                    unique_inference_rates; // Под защитой result_mutex
    std::uint64_t                       source_drops     = 0;   // Под защитой frame_mutex
    std::uint64_t                       pipeline_drops   = 0;   // Под защитой result_mutex
    std::uint64_t                       duplicate_frames = 0;   // Под защитой result_mutex
    FrameRateCounter                    capture_rates;          // Под защитой frame_mutex
    FrameRateCounter                    inference_rates;        // Под защитой result_mutex
    std::shared_ptr<const VisionResult> latest_result;
    std::uint64_t                       result_revision = 0;
    FramePacket                         latest_result_frame;
    std::string                         worker_error;

    std::atomic_bool stop_requested{false};

    std::atomic<float> maximum_inference_fps{0.0f};
    std::atomic<float> one_percent_low_inference_fps{0.0f};
    std::atomic<float> point_one_percent_low_inference_fps{0.0f};

    std::atomic<float> inference_latency_ms{0.0f};
    std::atomic<float> average_inference_latency_ms{0.0f};
    std::atomic<float> capture_latency_ms{0.0f};
    std::atomic<float> average_capture_latency_ms{0.0f};
    std::atomic<float> preview_latency_ms{0.0f};
    std::atomic<float> average_preview_latency_ms{0.0f};
    std::atomic<float> preprocessing_latency_ms{0.0f};
    std::atomic<float> frame_age_ms{0.0f};
    std::atomic<float> detection_latency_ms{0.0f};
    std::atomic<float> average_result_ms{0};
    double             preview_latency_sum_ms       = 0.0;
    std::uint64_t      preview_latency_sample_count = 0;
};

}
