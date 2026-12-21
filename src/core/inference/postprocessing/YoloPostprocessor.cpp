// ============================================================================
//  YoloPostprocessor.cpp
//  Декодирование тензоров.
// ============================================================================

#include "core/inference/postprocessing/YoloPostprocessor.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>

namespace yolo_nexus
{
namespace
{

cv::Rect2f ClampBox(cv::Rect2f box, int width, int height)
{
    const float left   = std::clamp(box.x, 0.0f, static_cast<float>(width));
    const float top    = std::clamp(box.y, 0.0f, static_cast<float>(height));
    const float right  = std::clamp(box.x + box.width, 0.0f, static_cast<float>(width));
    const float bottom = std::clamp(box.y + box.height, 0.0f, static_cast<float>(height));
    return {left, top, (std::max)(0.0f, right - left), (std::max)(0.0f, bottom - top)};
}


int ReadClassId(float value, int class_count)
{
    if (!(value >= 0 && value < static_cast<double>(class_count)) || std::trunc(value) != value)
    {
        return -1;
    }
    return static_cast<int>(value);
}

}


YoloPostprocessor::YoloPostprocessor(PostprocessSettings settings) : settings_(settings)
{
    if (settings_.input_width <= 0 || settings_.input_height <= 0)
    {
        throw std::invalid_argument("Postprocessor input dimensions must be positive.");
    }
    if (settings_.class_count <= 0 && settings_.task != VisionTask::DepthEstimation)
    {
        throw std::invalid_argument("Postprocessor class count must be positive.");
    }
}


void YoloPostprocessor::Process(
    const std::vector<TensorView>&               outputs,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult&                                result
)
{
    if (outputs.empty())
    {
        throw std::runtime_error("The model returned no output tensors.");
    }

    result            = VisionResult{};
    result.task       = settings_.task;
    result.capture_ts = capture_ts;

    switch (settings_.task)
    {
        case VisionTask::Detection:
            ProcessDetection(outputs[0], capture_ts, result);
            break;
        case VisionTask::InstanceSegmentation:
            ProcessSegmentation(outputs, capture_ts, result);
            break;
        case VisionTask::SemanticSegmentation:
            ProcessSemantic(outputs[0], result);
            break;
        case VisionTask::DepthEstimation:
            ProcessDepth(outputs[0], result);
            break;
        case VisionTask::Classification:
            ProcessClassification(outputs[0], result);
            break;
        case VisionTask::PoseEstimation:
            ProcessPose(outputs[0], capture_ts, result);
            break;
        case VisionTask::OrientedDetection:
            ProcessObb(outputs[0], capture_ts, result);
            break;
    }
}


void YoloPostprocessor::SetSpatialLayout(const TensorView& output, std::int64_t extra_features)
{
    if (output.shape.size() != 3 || output.shape[0] != 1 ||
        output.element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    {
        throw std::runtime_error("Spatial output must be a batch-one float tensor.");
    }
    const bool end_to_end   = settings_.output_format == YoloOutputFormat::EndToEnd;
    const int  box_features = settings_.output_format == YoloOutputFormat::RawClassScores ? 4 : 5;
    const std::int64_t expected =
        extra_features +
        (end_to_end ? 6LL : static_cast<std::int64_t>(box_features) + settings_.class_count);
    const auto first  = output.shape[1];
    const auto second = output.shape[2];
    if (first == expected || second == expected)
    {
        // Для квадратного тензора используем соглашение экспортёра. End-to-end хранит строки.
        channels_first_ =
            first == expected &&
            (second != expected || settings_.output_format == YoloOutputFormat::RawClassScores);
    }
    else
    {
        // При дополнительных признаках экспортёра важно сохранить исходный шаг.
        channels_first_ = first <= second;
    }
    const auto count    = channels_first_ ? second : first;
    const auto features = channels_first_ ? first : second;
    if (features < expected || features > (std::numeric_limits<int>::max)() || count < 0 ||
        count > (std::numeric_limits<int>::max)() || (count > 0 && output.data == nullptr))
    {
        throw std::runtime_error("Spatial output has invalid dimensions or missing data.");
    }
    candidate_count_ = static_cast<int>(count);
    feature_count_   = static_cast<int>(features);
}


std::vector<YoloPostprocessor::Candidate>
YoloPostprocessor::DecodeSpatialCandidates(const TensorView& output, std::int64_t extra_features)
{
    SetSpatialLayout(output, extra_features);

    if (settings_.output_format == YoloOutputFormat::EndToEnd)
    {
        return DecodeEndToEndCandidates(output);
    }
    return ApplyNms(DecodeRawCandidates(output));
}


std::vector<YoloPostprocessor::Candidate>
YoloPostprocessor::DecodeRawCandidates(const TensorView& output)
{
    const bool has_objectness = settings_.output_format == YoloOutputFormat::RawObjectness ||
                                settings_.output_format == YoloOutputFormat::SplitMaskCoefficients;
    const int  first_class_feature = has_objectness ? 5 : 4;
    const int  required_features   = first_class_feature + settings_.class_count;
    if (feature_count_ < required_features)
    {
        throw std::runtime_error("The raw YOLO output has fewer class scores than model metadata.");
    }

    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<std::size_t>(candidate_count_));
    for (int candidate = 0; candidate < candidate_count_; ++candidate)
    {
        int   class_id    = 0;
        float class_score = SpatialValue(output, candidate, first_class_feature);
        for (int class_index = 1; class_index < settings_.class_count; ++class_index)
        {
            const float score = SpatialValue(output, candidate, first_class_feature + class_index);
            if (score > class_score)
            {
                class_score = score;
                class_id    = class_index;
            }
        }

        const float score =
            has_objectness ? SpatialValue(output, candidate, 4) * class_score : class_score;
        if (!std::isfinite(score) || score <= settings_.confidence_threshold)
        {
            continue;
        }

        const float center_x = SpatialValue(output, candidate, 0);
        const float center_y = SpatialValue(output, candidate, 1);
        const float width    = SpatialValue(output, candidate, 2);
        const float height   = SpatialValue(output, candidate, 3);
        cv::Rect2f  box{center_x - width * 0.5f, center_y - height * 0.5f, width, height};
        box = ClampBox(box, settings_.input_width, settings_.input_height);
        if (box.width > 0.0f && box.height > 0.0f)
        {
            candidates.push_back({box, score, class_id, candidate});
        }
    }
    return candidates;
}


std::vector<YoloPostprocessor::Candidate>
YoloPostprocessor::DecodeEndToEndCandidates(const TensorView& output)
{
    if (feature_count_ < 6)
    {
        throw std::runtime_error("The end-to-end YOLO output must contain at least six features.");
    }

    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<std::size_t>(candidate_count_));
    for (int candidate = 0; candidate < candidate_count_; ++candidate)
    {
        const float score = SpatialValue(output, candidate, 4);
        if (!std::isfinite(score) || score <= settings_.confidence_threshold)
        {
            continue;
        }

        const int class_id = ReadClassId(SpatialValue(output, candidate, 5), settings_.class_count);
        if (class_id < 0)
        {
            continue;
        }

        cv::Rect2f box{SpatialValue(output, candidate, 0),
                       SpatialValue(output, candidate, 1),
                       SpatialValue(output, candidate, 2) - SpatialValue(output, candidate, 0),
                       SpatialValue(output, candidate, 3) - SpatialValue(output, candidate, 1)};
        box = ClampBox(box, settings_.input_width, settings_.input_height);
        if (box.width > 0.0f && box.height > 0.0f)
        {
            candidates.push_back({box, score, class_id, candidate});
        }
    }
    return candidates;
}


std::vector<YoloPostprocessor::Candidate>
YoloPostprocessor::ApplyNms(std::vector<Candidate> candidates)
{
    if (candidates.empty())
    {
        return {};
    }

    std::vector<cv::Rect2d> boxes;
    std::vector<float>      scores;
    std::vector<int>        classes;
    boxes.reserve(candidates.size());
    scores.reserve(candidates.size());
    classes.reserve(candidates.size());
    for (const Candidate& candidate : candidates)
    {
        boxes.emplace_back(candidate.box);
        scores.push_back(candidate.score);
        classes.push_back(candidate.cls);
    }

    std::vector<int> selected_indices;
    cv::dnn::NMSBoxesBatched(
        boxes,
        scores,
        classes,
        settings_.confidence_threshold,
        settings_.nms_threshold,
        selected_indices
    );

    std::vector<Candidate> selected;
    selected.reserve(selected_indices.size());
    for (int index : selected_indices)
    {
        selected.push_back(candidates[static_cast<std::size_t>(index)]);
    }
    return selected;
}


void YoloPostprocessor::ProcessDetection(
    const TensorView&                            output,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult&                                result
)
{
    const auto candidates = DecodeSpatialCandidates(output);
    result.detections.reserve(candidates.size());
    for (const Candidate& candidate : candidates)
    {
        result.detections.push_back(MakeDetection(candidate, capture_ts));
    }
}


void YoloPostprocessor::ProcessPose(
    const TensorView&                            output,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult&                                result
)
{
    if (settings_.keypoint_count <= 0 ||
        (settings_.keypoint_dimensions != 2 && settings_.keypoint_dimensions != 3))
    {
        throw std::runtime_error("Invalid pose keypoint metadata.");
    }
    const auto candidates = DecodeSpatialCandidates(
        output,
        static_cast<std::int64_t>(settings_.keypoint_count) * settings_.keypoint_dimensions
    );
    const int first_keypoint_feature =
        settings_.output_format == YoloOutputFormat::EndToEnd
            ? 6
            : (settings_.output_format == YoloOutputFormat::RawObjectness ? 5 : 4) +
                  settings_.class_count;

    result.poses.reserve(candidates.size());
    for (const Candidate& candidate : candidates)
    {
        PoseEstimation pose;
        pose.detection = MakeDetection(candidate, capture_ts);
        pose.keypoints.reserve(static_cast<std::size_t>(settings_.keypoint_count));
        for (int index = 0; index < settings_.keypoint_count; ++index)
        {
            const int   feature = first_keypoint_feature + index * settings_.keypoint_dimensions;
            const float score   = settings_.keypoint_dimensions == 3
                                      ? SpatialValue(output, candidate.source_index, feature + 2)
                                      : 1.0f;
            pose.keypoints.push_back(
                {SpatialValue(output, candidate.source_index, feature),
                 SpatialValue(output, candidate.source_index, feature + 1),
                 score}
            );
        }
        result.poses.push_back(std::move(pose));
    }
}


void YoloPostprocessor::ProcessObb(
    const TensorView&                            output,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult&                                result
)
{
    SetSpatialLayout(output, 1);

    const bool end_to_end          = settings_.output_format == YoloOutputFormat::EndToEnd;
    const bool has_objectness      = settings_.output_format == YoloOutputFormat::RawObjectness;
    const int  first_class_feature = has_objectness ? 5 : 4;
    const int  angle_feature       = end_to_end ? 6 : first_class_feature + settings_.class_count;
    if (feature_count_ <= angle_feature)
    {
        throw std::runtime_error("OBB output does not contain an angle.");
    }

    std::vector<OrientedDetection> candidates;
    candidates.reserve(static_cast<std::size_t>(candidate_count_));
    for (int candidate = 0; candidate < candidate_count_; ++candidate)
    {
        int class_id =
            end_to_end ? ReadClassId(SpatialValue(output, candidate, 5), settings_.class_count) : 0;
        float class_score = end_to_end ? SpatialValue(output, candidate, 4)
                                       : SpatialValue(output, candidate, first_class_feature);
        if (!end_to_end)
        {
            for (int index = 1; index < settings_.class_count; ++index)
            {
                const float score = SpatialValue(output, candidate, first_class_feature + index);
                if (score > class_score)
                {
                    class_score = score;
                    class_id    = index;
                }
            }
            if (has_objectness)
            {
                class_score *= SpatialValue(output, candidate, 4);
            }
        }
        if (!std::isfinite(class_score) || class_score <= settings_.confidence_threshold ||
            class_id < 0 || class_id >= settings_.class_count)
        {
            continue;
        }
        OrientedDetection detection{SpatialValue(output, candidate, 0),
                                    SpatialValue(output, candidate, 1),
                                    SpatialValue(output, candidate, 2),
                                    SpatialValue(output, candidate, 3),
                                    SpatialValue(output, candidate, angle_feature),
                                    class_score,
                                    class_id,
                                    capture_ts,
                                    -1};
        if (std::isfinite(detection.center_x) && std::isfinite(detection.center_y) &&
            std::isfinite(detection.width) && std::isfinite(detection.height) &&
            std::isfinite(detection.angle_radians) && detection.width > 0 && detection.height > 0)
        {
            candidates.push_back(detection);
        }
    }

    if (!end_to_end && !candidates.empty())
    {
        std::map<int, std::vector<std::size_t>> groups;
        for (std::size_t index = 0; index < candidates.size(); ++index)
        {
            groups[candidates[index].cls].push_back(index);
        }
        for (const auto& [class_id, indices] : groups)
        {
            std::vector<cv::RotatedRect> boxes;
            std::vector<float>           scores;
            boxes.reserve(indices.size());
            scores.reserve(indices.size());
            for (const auto index : indices)
            {
                const auto& candidate = candidates[index];
                boxes.emplace_back(
                    cv::Point2f(candidate.center_x, candidate.center_y),
                    cv::Size2f(candidate.width, candidate.height),
                    candidate.angle_radians * 180.0f / static_cast<float>(CV_PI)
                );
                scores.push_back(candidate.score);
            }
            std::vector<int> selected;
            cv::dnn::NMSBoxes(
                boxes,
                scores,
                settings_.confidence_threshold,
                settings_.nms_threshold,
                selected
            );
            for (int index : selected)
            {
                result.oriented_detections.push_back(candidates[indices[index]]);
            }
        }
        std::stable_sort(
            result.oriented_detections.begin(),
            result.oriented_detections.end(),
            [](const OrientedDetection& left, const OrientedDetection& right)
            {
                return left.score > right.score;
            }
        );
    }
    else
    {
        result.oriented_detections = std::move(candidates);
    }
}


float YoloPostprocessor::SpatialValue(const TensorView& output, int candidate, int feature) const
{
    const auto* values = static_cast<const float*>(output.data);
    return channels_first_
               ? values[static_cast<std::size_t>(feature) * candidate_count_ + candidate]
               : values[static_cast<std::size_t>(candidate) * feature_count_ + feature];
}


Detection YoloPostprocessor::MakeDetection(
    const Candidate&                             candidate,
    const std::chrono::steady_clock::time_point& capture_ts
) const
{
    return {candidate.box.x,
            candidate.box.y,
            candidate.box.x + candidate.box.width,
            candidate.box.y + candidate.box.height,
            candidate.score,
            candidate.cls,
            capture_ts,
            -1};
}

}
