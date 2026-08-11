#include "yolo_postprocessor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace yolo_nexus {
namespace {

void RequireShape(
    const TensorView& tensor,
    std::size_t dimensions,
    const char* description) {
    if (tensor.data == nullptr || tensor.shape.size() != dimensions) {
        throw std::runtime_error(
            std::string("Unexpected ") + description + " tensor shape.");
    }
}

cv::Rect2f ClampBox(cv::Rect2f box, int width, int height) {
    const float left = std::clamp(box.x, 0.0f, static_cast<float>(width));
    const float top = std::clamp(box.y, 0.0f, static_cast<float>(height));
    const float right = std::clamp(
        box.x + box.width,
        0.0f,
        static_cast<float>(width));
    const float bottom = std::clamp(
        box.y + box.height,
        0.0f,
        static_cast<float>(height));
    return {left, top, (std::max)(0.0f, right - left),
            (std::max)(0.0f, bottom - top)};
}

}

YoloPostprocessor::YoloPostprocessor(PostprocessSettings settings)
    : settings_(settings) {
    if (settings_.input_width <= 0 || settings_.input_height <= 0) {
        throw std::invalid_argument(
            "Postprocessor input dimensions must be positive.");
    }
    if (settings_.class_count <= 0 &&
        settings_.task != VisionTask::DepthEstimation) {
        throw std::invalid_argument(
            "Postprocessor class count must be positive.");
    }
}

void YoloPostprocessor::Process(
    const std::vector<TensorView>& outputs,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult& result) {
    if (outputs.empty()) {
        throw std::runtime_error("The model returned no output tensors.");
    }

    result = VisionResult{};
    result.task = settings_.task;
    result.capture_ts = capture_ts;

    switch (settings_.task) {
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

std::vector<YoloPostprocessor::Candidate>
YoloPostprocessor::DecodeSpatialCandidates(const TensorView& output) {
    RequireShape(output, 3, "spatial output");
    if (output.element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("Spatial output must contain float values.");
    }

    int expected_feature_count = 0;
    if (settings_.output_format == YoloOutputFormat::EndToEnd) {
        if (settings_.task == VisionTask::Detection) {
            expected_feature_count = 6;
        } else if (settings_.task == VisionTask::PoseEstimation) {
            expected_feature_count = 6 +
                settings_.keypoint_count * settings_.keypoint_dimensions;
        } else if (settings_.task == VisionTask::OrientedDetection) {
            expected_feature_count = 7;
        }
    }
    if (expected_feature_count > 0 &&
        output.shape[1] == expected_feature_count) {
        channels_first_ = true;
    } else if (expected_feature_count > 0 &&
               output.shape[2] == expected_feature_count) {
        channels_first_ = false;
    } else {
        channels_first_ = output.shape[1] <= output.shape[2];
    }
    candidate_count_ = static_cast<int>(
        channels_first_ ? output.shape[2] : output.shape[1]);
    feature_count_ = static_cast<int>(
        channels_first_ ? output.shape[1] : output.shape[2]);
    if (candidate_count_ <= 0 || feature_count_ < 5) {
        throw std::runtime_error("Spatial output has invalid dimensions.");
    }

    if (settings_.output_format == YoloOutputFormat::EndToEnd) {
        return DecodeEndToEndCandidates(output);
    }
    return ApplyNms(DecodeRawCandidates(output));
}

std::vector<YoloPostprocessor::Candidate>
YoloPostprocessor::DecodeRawCandidates(const TensorView& output) {
    const bool has_objectness =
        settings_.output_format == YoloOutputFormat::RawObjectness ||
        settings_.output_format == YoloOutputFormat::SplitMaskCoefficients;
    const int first_class_feature = has_objectness ? 5 : 4;
    const int required_features = first_class_feature + settings_.class_count;
    if (feature_count_ < required_features) {
        throw std::runtime_error(
            "The raw YOLO output has fewer class scores than model metadata.");
    }

    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<std::size_t>(candidate_count_));
    for (int candidate = 0; candidate < candidate_count_; ++candidate) {
        int class_id = 0;
        float class_score = SpatialValue(
            output,
            candidate,
            first_class_feature);
        for (int class_index = 1;
             class_index < settings_.class_count;
             ++class_index) {
            const float score = SpatialValue(
                output,
                candidate,
                first_class_feature + class_index);
            if (score > class_score) {
                class_score = score;
                class_id = class_index;
            }
        }

        const float score = has_objectness
            ? SpatialValue(output, candidate, 4) * class_score
            : class_score;
        if (!std::isfinite(score) || score <= settings_.confidence_threshold) {
            continue;
        }

        const float center_x = SpatialValue(output, candidate, 0);
        const float center_y = SpatialValue(output, candidate, 1);
        const float width = SpatialValue(output, candidate, 2);
        const float height = SpatialValue(output, candidate, 3);
        cv::Rect2f box{
            center_x - width * 0.5f,
            center_y - height * 0.5f,
            width,
            height};
        box = ClampBox(box, settings_.input_width, settings_.input_height);
        if (box.width > 0.0f && box.height > 0.0f) {
            candidates.push_back({box, score, class_id, candidate});
        }
    }
    return candidates;
}

std::vector<YoloPostprocessor::Candidate>
YoloPostprocessor::DecodeEndToEndCandidates(const TensorView& output) {
    if (feature_count_ < 6) {
        throw std::runtime_error(
            "The end-to-end YOLO output must contain at least six features.");
    }

    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<std::size_t>(candidate_count_));
    for (int candidate = 0; candidate < candidate_count_; ++candidate) {
        const float score = SpatialValue(output, candidate, 4);
        if (!std::isfinite(score) || score <= settings_.confidence_threshold) {
            continue;
        }

        const int class_id = static_cast<int>(
            SpatialValue(output, candidate, 5));
        if (class_id < 0 || class_id >= settings_.class_count) {
            continue;
        }

        cv::Rect2f box{
            SpatialValue(output, candidate, 0),
            SpatialValue(output, candidate, 1),
            SpatialValue(output, candidate, 2) -
                SpatialValue(output, candidate, 0),
            SpatialValue(output, candidate, 3) -
                SpatialValue(output, candidate, 1)};
        box = ClampBox(box, settings_.input_width, settings_.input_height);
        if (box.width > 0.0f && box.height > 0.0f) {
            candidates.push_back({box, score, class_id, candidate});
        }
    }
    return candidates;
}

std::vector<YoloPostprocessor::Candidate> YoloPostprocessor::ApplyNms(
    std::vector<Candidate> candidates) {
    if (candidates.empty()) {
        return {};
    }

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classes;
    boxes.reserve(candidates.size());
    scores.reserve(candidates.size());
    classes.reserve(candidates.size());
    for (const Candidate& candidate : candidates) {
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
        selected_indices);

    std::vector<Candidate> selected;
    selected.reserve(selected_indices.size());
    for (int index : selected_indices) {
        selected.push_back(candidates[static_cast<std::size_t>(index)]);
    }
    return selected;
}

void YoloPostprocessor::ProcessDetection(
    const TensorView& output,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult& result) {
    const auto candidates = DecodeSpatialCandidates(output);
    result.detections.reserve(candidates.size());
    for (const Candidate& candidate : candidates) {
        result.detections.push_back(MakeDetection(candidate, capture_ts));
    }
}

void YoloPostprocessor::ProcessSegmentation(
    const std::vector<TensorView>& outputs,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult& result) {
    const bool has_split_coefficients = settings_.output_format ==
        YoloOutputFormat::SplitMaskCoefficients;
    const std::size_t expected_output_count =
        has_split_coefficients ? 3U : 2U;
    if (outputs.size() != expected_output_count) {
        throw std::runtime_error(
            "Instance segmentation requires detections and mask prototypes.");
    }
    const auto candidates = DecodeSpatialCandidates(outputs[0]);
    const TensorView& prototypes = outputs[1];
    RequireShape(prototypes, 4, "mask prototype");
    if (prototypes.element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        prototypes.shape[0] != 1) {
        throw std::runtime_error("Mask prototypes must be float NCHW data.");
    }

    const int mask_channels = static_cast<int>(prototypes.shape[1]);
    const int mask_height = static_cast<int>(prototypes.shape[2]);
    const int mask_width = static_cast<int>(prototypes.shape[3]);
    if (mask_channels <= 0 || mask_height <= 0 || mask_width <= 0) {
        throw std::runtime_error(
            "Mask prototypes have invalid dimensions.");
    }

    int first_mask_feature = 0;
    bool coefficient_channels_first = false;
    const TensorView* coefficient_output = nullptr;
    if (has_split_coefficients) {
        coefficient_output = &outputs[2];
        RequireShape(*coefficient_output, 3, "mask coefficient");
        if (coefficient_output->element_type !=
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            coefficient_output->shape[0] != 1) {
            throw std::runtime_error(
                "Mask coefficients must be float data with batch size one.");
        }

        const auto first_dimension = coefficient_output->shape[1];
        const auto second_dimension = coefficient_output->shape[2];
        coefficient_channels_first =
            first_dimension == mask_channels ||
            first_dimension == mask_channels + 1;
        const int coefficient_count = static_cast<int>(
            coefficient_channels_first ? second_dimension : first_dimension);
        const int coefficient_features = static_cast<int>(
            coefficient_channels_first ? first_dimension : second_dimension);
        if (coefficient_count != candidate_count_ ||
            (coefficient_features != mask_channels &&
             coefficient_features != mask_channels + 1)) {
            throw std::runtime_error(
                "Split mask coefficients do not match detections or prototypes.");
        }
        first_mask_feature = coefficient_features - mask_channels;
    } else {
        first_mask_feature = settings_.output_format ==
            YoloOutputFormat::EndToEnd
            ? 6
            : (settings_.output_format == YoloOutputFormat::RawObjectness
                   ? 5
                   : 4) +
                settings_.class_count;
        if (feature_count_ < first_mask_feature + mask_channels) {
            throw std::runtime_error(
                "Segmentation coefficients do not match mask prototypes.");
        }
    }

    const auto* prototype_data = static_cast<const float*>(prototypes.data);
    cv::Mat prototype_matrix(
        mask_channels,
        mask_height * mask_width,
        CV_32F,
        const_cast<float*>(prototype_data));

    result.segmentations.reserve(candidates.size());
    for (const Candidate& candidate : candidates) {
        cv::Mat coefficients(1, mask_channels, CV_32F);
        for (int channel = 0; channel < mask_channels; ++channel) {
            if (coefficient_output == nullptr) {
                coefficients.at<float>(0, channel) = SpatialValue(
                    outputs[0],
                    candidate.source_index,
                    first_mask_feature + channel);
                continue;
            }

            const auto* coefficient_data =
                static_cast<const float*>(coefficient_output->data);
            const int feature = first_mask_feature + channel;
            const std::size_t offset = coefficient_channels_first
                ? static_cast<std::size_t>(feature) * candidate_count_ +
                    candidate.source_index
                : static_cast<std::size_t>(candidate.source_index) *
                        (mask_channels + first_mask_feature) +
                    feature;
            coefficients.at<float>(0, channel) = coefficient_data[offset];
        }

        cv::Mat logits = coefficients * prototype_matrix;
        cv::Mat negative_logits;
        cv::exp(-logits, negative_logits);
        cv::Mat probabilities;
        cv::divide(1.0, 1.0 + negative_logits, probabilities);
        probabilities = probabilities.reshape(1, mask_height);

        const float scale_x = static_cast<float>(mask_width) /
            static_cast<float>(settings_.input_width);
        const float scale_y = static_cast<float>(mask_height) /
            static_cast<float>(settings_.input_height);
        const int left = std::clamp(
            static_cast<int>(std::floor(candidate.box.x * scale_x)),
            0,
            mask_width);
        const int top = std::clamp(
            static_cast<int>(std::floor(candidate.box.y * scale_y)),
            0,
            mask_height);
        const int right = std::clamp(
            static_cast<int>(std::ceil(
                (candidate.box.x + candidate.box.width) * scale_x)),
            0,
            mask_width);
        const int bottom = std::clamp(
            static_cast<int>(std::ceil(
                (candidate.box.y + candidate.box.height) * scale_y)),
            0,
            mask_height);

        cv::Mat cropped = cv::Mat::zeros(mask_height, mask_width, CV_32F);
        if (right > left && bottom > top) {
            probabilities({left, top, right - left, bottom - top})
                .copyTo(cropped({left, top, right - left, bottom - top}));
        }

        cv::Mat resized_mask;
        cv::resize(
            cropped,
            resized_mask,
            {settings_.input_width, settings_.input_height},
            0.0,
            0.0,
            cv::INTER_LINEAR);
        cv::Mat binary_mask;
        cv::compare(
            resized_mask,
            settings_.mask_threshold,
            binary_mask,
            cv::CMP_GT);
        result.segmentations.push_back({
            MakeDetection(candidate, capture_ts),
            std::move(binary_mask)});
    }
}

void YoloPostprocessor::ProcessPose(
    const TensorView& output,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult& result) {
    const auto candidates = DecodeSpatialCandidates(output);
    const int keypoint_values =
        settings_.keypoint_count * settings_.keypoint_dimensions;
    const int first_keypoint_feature = settings_.output_format ==
        YoloOutputFormat::EndToEnd
        ? 6
        : (settings_.output_format == YoloOutputFormat::RawObjectness ? 5 : 4) +
            settings_.class_count;
    if (settings_.keypoint_count <= 0 ||
        (settings_.keypoint_dimensions != 2 &&
         settings_.keypoint_dimensions != 3) ||
        feature_count_ < first_keypoint_feature + keypoint_values) {
        throw std::runtime_error(
            "Pose output does not match the keypoint metadata.");
    }

    result.poses.reserve(candidates.size());
    for (const Candidate& candidate : candidates) {
        PoseEstimation pose;
        pose.detection = MakeDetection(candidate, capture_ts);
        pose.keypoints.reserve(
            static_cast<std::size_t>(settings_.keypoint_count));
        for (int index = 0; index < settings_.keypoint_count; ++index) {
            const int feature = first_keypoint_feature +
                index * settings_.keypoint_dimensions;
            const float score = settings_.keypoint_dimensions == 3
                ? SpatialValue(output, candidate.source_index, feature + 2)
                : 1.0f;
            pose.keypoints.push_back({
                SpatialValue(output, candidate.source_index, feature),
                SpatialValue(output, candidate.source_index, feature + 1),
                score});
        }
        result.poses.push_back(std::move(pose));
    }
}

void YoloPostprocessor::ProcessObb(
    const TensorView& output,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult& result) {
    RequireShape(output, 3, "OBB output");
    if (output.element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("OBB output must contain float values.");
    }
    channels_first_ = output.shape[1] <= output.shape[2];
    candidate_count_ = static_cast<int>(
        channels_first_ ? output.shape[2] : output.shape[1]);
    feature_count_ = static_cast<int>(
        channels_first_ ? output.shape[1] : output.shape[2]);

    const bool end_to_end =
        settings_.output_format == YoloOutputFormat::EndToEnd;
    const bool has_objectness =
        settings_.output_format == YoloOutputFormat::RawObjectness;
    const int first_class_feature = has_objectness ? 5 : 4;
    const int angle_feature = end_to_end
        ? 6
        : first_class_feature + settings_.class_count;
    if (feature_count_ <= angle_feature) {
        throw std::runtime_error("OBB output does not contain an angle.");
    }

    std::vector<OrientedDetection> candidates;
    candidates.reserve(static_cast<std::size_t>(candidate_count_));
    for (int candidate = 0; candidate < candidate_count_; ++candidate) {
        int class_id = end_to_end
            ? static_cast<int>(SpatialValue(output, candidate, 5))
            : 0;
        float class_score = end_to_end
            ? SpatialValue(output, candidate, 4)
            : SpatialValue(output, candidate, first_class_feature);
        if (!end_to_end) {
            for (int index = 1; index < settings_.class_count; ++index) {
                const float score = SpatialValue(
                    output,
                    candidate,
                    first_class_feature + index);
                if (score > class_score) {
                    class_score = score;
                    class_id = index;
                }
            }
            if (has_objectness) {
                class_score *= SpatialValue(output, candidate, 4);
            }
        }
        if (!std::isfinite(class_score) ||
            class_score <= settings_.confidence_threshold ||
            class_id < 0 || class_id >= settings_.class_count) {
            continue;
        }
        candidates.push_back({
            SpatialValue(output, candidate, 0),
            SpatialValue(output, candidate, 1),
            SpatialValue(output, candidate, 2),
            SpatialValue(output, candidate, 3),
            SpatialValue(output, candidate, angle_feature),
            class_score,
            class_id,
            capture_ts,
            -1});
    }

    if (!end_to_end && !candidates.empty()) {
        std::vector<cv::RotatedRect> boxes;
        std::vector<float> scores;
        boxes.reserve(candidates.size());
        scores.reserve(candidates.size());
        for (const OrientedDetection& candidate : candidates) {
            boxes.emplace_back(
                cv::Point2f(candidate.center_x, candidate.center_y),
                cv::Size2f(candidate.width, candidate.height),
                candidate.angle_radians * 180.0f /
                    static_cast<float>(CV_PI));
            scores.push_back(candidate.score);
        }
        std::vector<int> selected;
        cv::dnn::NMSBoxes(
            boxes,
            scores,
            settings_.confidence_threshold,
            settings_.nms_threshold,
            selected);
        result.oriented_detections.reserve(selected.size());
        for (int index : selected) {
            result.oriented_detections.push_back(
                candidates[static_cast<std::size_t>(index)]);
        }
    } else {
        result.oriented_detections = std::move(candidates);
    }
}

void YoloPostprocessor::ProcessSemantic(
    const TensorView& output,
    VisionResult& result) const {
    if (output.shape.size() == 3 && output.shape[0] == 1) {
        const int height = static_cast<int>(output.shape[1]);
        const int width = static_cast<int>(output.shape[2]);
        if (height <= 0 || width <= 0) {
            throw std::runtime_error("Semantic class map is empty.");
        }
        if (output.element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
            cv::Mat source(
                height,
                width,
                CV_8U,
                const_cast<void*>(output.data));
            result.semantic_map = source.clone();
        } else if (output.element_type ==
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            const auto* source = static_cast<const std::int64_t*>(output.data);
            result.semantic_map.create(height, width, CV_32S);
            for (int row = 0; row < height; ++row) {
                int* destination = result.semantic_map.ptr<int>(row);
                for (int column = 0; column < width; ++column) {
                    destination[column] = static_cast<int>(
                        source[row * width + column]);
                }
            }
        } else {
            throw std::runtime_error(
                "Semantic class map must contain uint8 or int64 values.");
        }
    } else if (output.shape.size() == 4 && output.shape[0] == 1 &&
               output.element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        const int class_count = static_cast<int>(output.shape[1]);
        const int height = static_cast<int>(output.shape[2]);
        const int width = static_cast<int>(output.shape[3]);
        if (class_count <= 0 || height <= 0 || width <= 0) {
            throw std::runtime_error("Semantic logits tensor is empty.");
        }
        const auto* logits = static_cast<const float*>(output.data);
        result.semantic_map.create(height, width, CV_32S);
        const int plane_size = height * width;
        for (int pixel = 0; pixel < plane_size; ++pixel) {
            int best_class = 0;
            float best_score = logits[pixel];
            for (int cls = 1; cls < class_count; ++cls) {
                const float score = logits[cls * plane_size + pixel];
                if (score > best_score) {
                    best_score = score;
                    best_class = cls;
                }
            }
            result.semantic_map.ptr<int>()[pixel] = best_class;
        }
    } else {
        throw std::runtime_error("Unsupported semantic segmentation output.");
    }

    if (result.semantic_map.cols != settings_.input_width ||
        result.semantic_map.rows != settings_.input_height) {
        cv::resize(
            result.semantic_map,
            result.semantic_map,
            {settings_.input_width, settings_.input_height},
            0.0,
            0.0,
            cv::INTER_NEAREST);
    }
}

void YoloPostprocessor::ProcessDepth(
    const TensorView& output,
    VisionResult& result) const {
    if (output.element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        (output.shape.size() != 3 && output.shape.size() != 4)) {
        throw std::runtime_error("Depth output must be a float map.");
    }
    const int height = static_cast<int>(output.shape[output.shape.size() - 2]);
    const int width = static_cast<int>(output.shape[output.shape.size() - 1]);
    if (height <= 0 || width <= 0) {
        throw std::runtime_error("Depth map is empty.");
    }
    cv::Mat source(
        height,
        width,
        CV_32F,
        const_cast<void*>(output.data));
    if (width == settings_.input_width && height == settings_.input_height) {
        result.depth_map = source.clone();
    } else {
        cv::resize(
            source,
            result.depth_map,
            {settings_.input_width, settings_.input_height},
            0.0,
            0.0,
            cv::INTER_LINEAR);
    }
    cv::patchNaNs(result.depth_map, 0.0);
}

void YoloPostprocessor::ProcessClassification(
    const TensorView& output,
    VisionResult& result) const {
    if (output.element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output.shape.size() != 2 || output.shape[0] != 1 ||
        output.shape[1] <= 0) {
        throw std::runtime_error(
            "Classification output must have float shape [1, classes].");
    }

    const int class_count = static_cast<int>(output.shape[1]);
    const int top_k = std::clamp(
        settings_.classification_top_k,
        1,
        class_count);
    const auto* raw_scores = static_cast<const float*>(output.data);
    const float score_sum = std::accumulate(
        raw_scores,
        raw_scores + class_count,
        0.0f);
    const auto [minimum_score, maximum_score] = std::minmax_element(
        raw_scores,
        raw_scores + class_count);
    const bool requires_softmax =
        *minimum_score < 0.0f || *maximum_score > 1.0f ||
        score_sum < 0.99f || score_sum > 1.01f;
    std::vector<float> normalized_scores;
    if (requires_softmax) {
        normalized_scores.resize(static_cast<std::size_t>(class_count));
        const float maximum_logit = *maximum_score;
        float exponential_sum = 0.0f;
        for (int index = 0; index < class_count; ++index) {
            const float exponential = std::exp(
                raw_scores[index] - maximum_logit);
            normalized_scores[static_cast<std::size_t>(index)] = exponential;
            exponential_sum += exponential;
        }
        if (!std::isfinite(exponential_sum) || exponential_sum <= 0.0f) {
            throw std::runtime_error(
                "Classification output cannot be normalized.");
        }
        for (float& score : normalized_scores) {
            score /= exponential_sum;
        }
    }
    const float* scores = requires_softmax
        ? normalized_scores.data()
        : raw_scores;
    std::vector<int> indices(static_cast<std::size_t>(class_count));
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(
        indices.begin(),
        indices.begin() + top_k,
        indices.end(),
        [scores](int left, int right) {
            return scores[left] > scores[right];
        });

    result.classifications.reserve(static_cast<std::size_t>(top_k));
    for (int index = 0; index < top_k; ++index) {
        const int class_id = indices[static_cast<std::size_t>(index)];
        result.classifications.push_back({class_id, scores[class_id]});
    }
}

float YoloPostprocessor::SpatialValue(
    const TensorView& output,
    int candidate,
    int feature) const {
    const auto* values = static_cast<const float*>(output.data);
    return channels_first_
        ? values[feature * candidate_count_ + candidate]
        : values[candidate * feature_count_ + feature];
}

Detection YoloPostprocessor::MakeDetection(
    const Candidate& candidate,
    const std::chrono::steady_clock::time_point& capture_ts) const {
    return {
        candidate.box.x,
        candidate.box.y,
        candidate.box.x + candidate.box.width,
        candidate.box.y + candidate.box.height,
        candidate.score,
        candidate.cls,
        capture_ts,
        -1};
}

}
