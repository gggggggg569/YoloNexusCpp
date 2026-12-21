// ============================================================================
//  RuntimeTelemetry.cpp
//  Сбор показателей сеанса и подсчёт результатов по классам.
// ============================================================================

#include "application/RuntimeController.hpp"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <utility>

namespace yolo_nexus
{
namespace
{

template <typename AddClass>
std::uint64_t CountResults(
    const std::shared_ptr<const VisionResult>& latest_result,
    VisionTask                                 task,
    const AddClass&                            add_class
)
{
    std::uint64_t total_result_count = 0;
    if (latest_result)
    {
        const VisionResult& result = *latest_result;
        if (task == VisionTask::Detection)
        {
            total_result_count = result.detections.size();
            for (const Detection& detection : result.detections)
            {
                add_class(detection.cls);
            }
        }
        else if (task == VisionTask::InstanceSegmentation)
        {
            total_result_count = result.segmentations.size();
            for (const InstanceSegmentation& segmentation : result.segmentations)
            {
                add_class(segmentation.detection.cls);
            }
        }
        else if (task == VisionTask::PoseEstimation)
        {
            total_result_count = result.poses.size();
            for (const PoseEstimation& pose : result.poses)
            {
                add_class(pose.detection.cls);
            }
        }
        else if (task == VisionTask::OrientedDetection)
        {
            total_result_count = result.oriented_detections.size();
            for (const OrientedDetection& detection : result.oriented_detections)
            {
                add_class(detection.cls);
            }
        }
        else if (task == VisionTask::Classification)
        {
            total_result_count = result.classifications.size();
            for (const ClassificationScore& score : result.classifications)
            {
                add_class(score.cls);
            }
        }
        else if (task == VisionTask::SemanticSegmentation && !result.semantic_map.empty())
        {
            total_result_count = result.semantic_map.total();
            if (result.semantic_map.depth() == CV_8U)
            {
                std::array<std::uint64_t, 256> histogram{};
                for (int row = 0; row < result.semantic_map.rows; ++row)
                {
                    const auto* labels = result.semantic_map.ptr<unsigned char>(row);
                    for (int col = 0; col < result.semantic_map.cols; ++col)
                    {
                        ++histogram[labels[col]];
                    }
                }
                for (std::size_t id = 0; id < histogram.size(); ++id)
                {
                    if (histogram[id] != 0)
                    {
                        add_class(static_cast<int>(id), histogram[id]);
                    }
                }
            }
            else
            {
                std::unordered_map<int, std::uint64_t> histogram;
                for (int row = 0; row < result.semantic_map.rows; ++row)
                {
                    const auto* labels = result.semantic_map.ptr<int>(row);
                    for (int col = 0; col < result.semantic_map.cols; ++col)
                    {
                        ++histogram[labels[col]];
                    }
                }
                for (const auto& [id, count] : histogram)
                {
                    add_class(id, count);
                }
            }
        }
        else if (task == VisionTask::DepthEstimation)
        {
            total_result_count = result.depth_map.empty() ? 0 : 1;
        }
    }


    return total_result_count;
}

}


void RuntimeController::UpdateTelemetry(
    PipelineState&                     state,
    const std::vector<DetectionClass>& detection_classes,
    VisionTask                         task,
    FrameRates                         draw_rates
)
{
    const bool include_every_class =
        task != VisionTask::Classification && task != VisionTask::DepthEstimation;
    std::vector<DetectionClassCount> detection_class_counts;
    if (include_every_class)
    {
        detection_class_counts.reserve(detection_classes.size());
        for (const DetectionClass& detection_class : detection_classes)
        {
            detection_class_counts.push_back({detection_class.id, detection_class.name, 0});
        }
    }

    const auto add_class = [&](int class_id, std::uint64_t amount = 1)
    {
        auto count = std::find_if(
            detection_class_counts.begin(),
            detection_class_counts.end(),
            [class_id](const DetectionClassCount& item)
            {
                return item.id == class_id;
            }
        );
        if (count == detection_class_counts.end())
        {
            const auto name = std::find_if(
                detection_classes.begin(),
                detection_classes.end(),
                [class_id](const DetectionClass& item)
                {
                    return item.id == class_id;
                }
            );
            detection_class_counts.push_back(
                {class_id,
                 name != detection_classes.end() ? name->name : "class " + std::to_string(class_id),
                 amount}
            );
        }
        else
        {
            count->count += amount;
        }
    };

    const auto    sample_time = FrameRateCounter::Clock::now();
    FrameRates    source_rates;
    FrameRates    capture_rates;
    FrameRates    unique_inference_rates;
    std::uint64_t dropped_frames   = 0;
    std::uint64_t duplicate_frames = 0;
    {
        std::lock_guard<std::mutex> frame_lock(state.frame_mutex);
        capture_rates  = state.capture_rates.Sample(sample_time);
        source_rates   = state.source_rates.Sample(sample_time);
        dropped_frames = state.source_drops;
    }
    FrameRates                          inference_rates;
    std::shared_ptr<const VisionResult> latest_result;
    {
        std::lock_guard<std::mutex> result_lock(state.result_mutex);
        latest_result          = state.latest_result;
        inference_rates        = state.inference_rates.Sample(sample_time);
        unique_inference_rates = state.unique_inference_rates.Sample(sample_time);
        dropped_frames += state.pipeline_drops;
        duplicate_frames = state.duplicate_frames;
    }
    const auto total_result_count = CountResults(latest_result, task, add_class);

    std::lock_guard<std::mutex> lock(mutex_);
    snapshot_.total_result_count       = total_result_count;
    snapshot_.detection_class_counts   = std::move(detection_class_counts);
    snapshot_.draw_fps                 = draw_rates.current;
    snapshot_.average_draw_fps         = draw_rates.average;
    snapshot_.source_fps               = source_rates.current;
    snapshot_.capture_fps              = capture_rates.current;
    snapshot_.unique_inference_fps     = unique_inference_rates.current;
    snapshot_.dropped_frames           = dropped_frames;
    snapshot_.duplicate_frames         = duplicate_frames;
    snapshot_.preprocessing_latency_ms = state.preprocessing_latency_ms.load();
    snapshot_.frame_age_ms =
        latest_result && inference_rates.current == 0
            ? std::chrono::duration<float, std::milli>(sample_time - latest_result->capture_ts)
                  .count()
            : state.frame_age_ms.load();
    snapshot_.average_capture_fps           = capture_rates.average;
    snapshot_.inference_fps                 = inference_rates.current;
    snapshot_.average_inference_fps         = inference_rates.average;
    snapshot_.maximum_inference_fps         = state.maximum_inference_fps.load();
    snapshot_.one_percent_low_inference_fps = state.one_percent_low_inference_fps.load();
    snapshot_.point_one_percent_low_inference_fps =
        state.point_one_percent_low_inference_fps.load();
    snapshot_.capture_latency_ms           = state.capture_latency_ms.load();
    snapshot_.average_capture_latency_ms   = state.average_capture_latency_ms.load();
    snapshot_.inference_latency_ms         = state.inference_latency_ms.load();
    snapshot_.average_inference_latency_ms = state.average_inference_latency_ms.load();
    snapshot_.preview_latency_ms           = state.preview_latency_ms.load();
    snapshot_.average_preview_latency_ms   = state.average_preview_latency_ms.load();
    snapshot_.average_result_ms            = state.average_result_ms.load();
    snapshot_.detection_latency_ms         = state.detection_latency_ms.load();
}
}
