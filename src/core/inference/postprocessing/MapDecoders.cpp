// ============================================================================
//  MapDecoders.cpp
//  Декодирование масок, семантических меток и глубины.
// ============================================================================

#include "core/inference/postprocessing/YoloPostprocessor.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace yolo_nexus
{
namespace
{

int CheckedDimension(std::int64_t value)
{
    if (value <= 0 || value > (std::numeric_limits<int>::max)())
    {
        throw std::runtime_error("Invalid map dimension.");
    }
    return static_cast<int>(value);
}


void RequireShape(const TensorView& tensor, std::size_t dimensions, const char* description)
{
    if (tensor.data == nullptr || tensor.shape.size() != dimensions)
    {
        throw std::runtime_error(std::string("Unexpected ") + description + " tensor shape.");
    }
}


}


void YoloPostprocessor::ProcessSegmentation(
    const std::vector<TensorView>&               outputs,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult&                                result
)
{
    const bool has_split_coefficients =
        settings_.output_format == YoloOutputFormat::SplitMaskCoefficients;
    const std::size_t expected_output_count = has_split_coefficients ? 3U : 2U;
    if (outputs.size() != expected_output_count)
    {
        throw std::runtime_error("Instance segmentation requires detections and mask prototypes.");
    }
    const TensorView& prototypes = outputs[1];
    RequireShape(prototypes, 4, "mask prototype");
    if (prototypes.element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || prototypes.shape[0] != 1)
    {
        throw std::runtime_error("Mask prototypes must be float NCHW data.");
    }

    const int mask_channels = CheckedDimension(prototypes.shape[1]);
    const int mask_height   = CheckedDimension(prototypes.shape[2]);
    const int mask_width    = CheckedDimension(prototypes.shape[3]);
    if (mask_height > (std::numeric_limits<int>::max)() / mask_width ||
        mask_channels == (std::numeric_limits<int>::max)())
    {
        throw std::runtime_error("Mask prototypes have invalid dimensions.");
    }
    const auto candidates =
        DecodeSpatialCandidates(outputs[0], has_split_coefficients ? 0 : mask_channels);

    int               first_mask_feature         = 0;
    bool              coefficient_channels_first = false;
    const TensorView* coefficient_output         = nullptr;
    if (has_split_coefficients)
    {
        coefficient_output = &outputs[2];
        RequireShape(*coefficient_output, 3, "mask coefficient");
        if (coefficient_output->element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            coefficient_output->shape[0] != 1)
        {
            throw std::runtime_error("Mask coefficients must be float data with batch size one.");
        }

        const auto first_dimension  = coefficient_output->shape[1];
        const auto second_dimension = coefficient_output->shape[2];
        coefficient_channels_first =
            second_dimension == candidate_count_ &&
            (first_dimension == mask_channels || first_dimension == mask_channels + 1);
        const int coefficient_count =
            static_cast<int>(coefficient_channels_first ? second_dimension : first_dimension);
        const int coefficient_features =
            static_cast<int>(coefficient_channels_first ? first_dimension : second_dimension);
        if (coefficient_count != candidate_count_ ||
            (coefficient_features != mask_channels && coefficient_features != mask_channels + 1))
        {
            throw std::runtime_error(
                "Split mask coefficients do not match detections or prototypes."
            );
        }
        first_mask_feature = coefficient_features - mask_channels;
    }
    else
    {
        first_mask_feature =
            settings_.output_format == YoloOutputFormat::EndToEnd
                ? 6
                : (settings_.output_format == YoloOutputFormat::RawObjectness ? 5 : 4) +
                      settings_.class_count;
        if (feature_count_ < first_mask_feature + mask_channels)
        {
            throw std::runtime_error("Segmentation coefficients do not match mask prototypes.");
        }
    }

    const auto* prototype_data = static_cast<const float*>(prototypes.data);
    cv::Mat     prototype_matrix(
        mask_channels,
        mask_height * mask_width,
        CV_32F,
        const_cast<float*>(prototype_data)
    );

    result.segmentations.reserve(candidates.size());
    for (const Candidate& candidate : candidates)
    {
        cv::Mat coefficients(1, mask_channels, CV_32F);
        for (int channel = 0; channel < mask_channels; ++channel)
        {
            if (coefficient_output == nullptr)
            {
                coefficients.at<float>(0, channel) =
                    SpatialValue(outputs[0], candidate.source_index, first_mask_feature + channel);
                continue;
            }

            const auto* coefficient_data = static_cast<const float*>(coefficient_output->data);
            const int   feature          = first_mask_feature + channel;
            const std::size_t offset =
                coefficient_channels_first
                    ? static_cast<std::size_t>(feature) * candidate_count_ + candidate.source_index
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

        const float scale_x =
            static_cast<float>(mask_width) / static_cast<float>(settings_.input_width);
        const float scale_y =
            static_cast<float>(mask_height) / static_cast<float>(settings_.input_height);
        const int left =
            std::clamp(static_cast<int>(std::floor(candidate.box.x * scale_x)), 0, mask_width);
        const int top =
            std::clamp(static_cast<int>(std::floor(candidate.box.y * scale_y)), 0, mask_height);
        const int right = std::clamp(
            static_cast<int>(std::ceil((candidate.box.x + candidate.box.width) * scale_x)),
            0,
            mask_width
        );
        const int bottom = std::clamp(
            static_cast<int>(std::ceil((candidate.box.y + candidate.box.height) * scale_y)),
            0,
            mask_height
        );

        cv::Mat cropped = cv::Mat::zeros(mask_height, mask_width, CV_32F);
        if (right > left && bottom > top)
        {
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
            cv::INTER_LINEAR
        );
        cv::Mat binary_mask;
        cv::compare(resized_mask, settings_.mask_threshold, binary_mask, cv::CMP_GT);
        result.segmentations.push_back(
            {MakeDetection(candidate, capture_ts), std::move(binary_mask)}
        );
    }
}


void YoloPostprocessor::ProcessSemantic(const TensorView& output, VisionResult& result) const
{
    if (output.data == nullptr)
    {
        throw std::runtime_error("Semantic output data is missing.");
    }
    if (output.shape.size() == 3 && output.shape[0] == 1)
    {
        const int height = CheckedDimension(output.shape[1]);
        const int width  = CheckedDimension(output.shape[2]);
        if (height <= 0 || width <= 0)
        {
            throw std::runtime_error("Semantic class map is empty.");
        }
        if (output.element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8)
        {
            cv::Mat source(height, width, CV_8U, const_cast<void*>(output.data));
            result.semantic_map = source.clone();
        }
        else if (output.element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
        {
            const auto* source = static_cast<const std::int64_t*>(output.data);
            result.semantic_map.create(height, width, CV_32S);
            for (int row = 0; row < height; ++row)
            {
                int* destination = result.semantic_map.ptr<int>(row);
                for (int column = 0; column < width; ++column)
                {
                    destination[column] =
                        static_cast<int>(source[static_cast<std::size_t>(row) * width + column]);
                }
            }
        }
        else
        {
            throw std::runtime_error("Semantic class map must contain uint8 or int64 values.");
        }
    }
    else if (output.shape.size() == 4 && output.shape[0] == 1 &&
             output.element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    {
        const int class_count = CheckedDimension(output.shape[1]);
        const int height      = CheckedDimension(output.shape[2]);
        const int width       = CheckedDimension(output.shape[3]);
        if (class_count <= 0 || height <= 0 || width <= 0)
        {
            throw std::runtime_error("Semantic logits tensor is empty.");
        }
        const auto* logits = static_cast<const float*>(output.data);
        result.semantic_map.create(height, width, CV_32S);
        const std::size_t plane_size = result.semantic_map.total();
        for (std::size_t pixel = 0; pixel < plane_size; ++pixel)
        {
            int   best_class = 0;
            float best_score = logits[pixel];
            for (int cls = 1; cls < class_count; ++cls)
            {
                const float score = logits[cls * plane_size + pixel];
                if (score > best_score)
                {
                    best_score = score;
                    best_class = cls;
                }
            }
            result.semantic_map.ptr<int>()[pixel] = best_class;
        }
    }
    else
    {
        throw std::runtime_error("Unsupported semantic segmentation output.");
    }

    if (result.semantic_map.cols != settings_.input_width ||
        result.semantic_map.rows != settings_.input_height)
    {
        cv::resize(
            result.semantic_map,
            result.semantic_map,
            {settings_.input_width, settings_.input_height},
            0.0,
            0.0,
            cv::INTER_NEAREST
        );
    }
}


void YoloPostprocessor::ProcessDepth(const TensorView& output, VisionResult& result) const
{
    if (output.data == nullptr || output.element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        (output.shape.size() != 3 && output.shape.size() != 4) || output.shape[0] != 1 ||
        (output.shape.size() == 4 && output.shape[1] != 1))
    {
        throw std::runtime_error("Depth output must be a float map.");
    }
    const int height = CheckedDimension(output.shape[output.shape.size() - 2]);
    const int width  = CheckedDimension(output.shape[output.shape.size() - 1]);
    if (height <= 0 || width <= 0)
    {
        throw std::runtime_error("Depth map is empty.");
    }
    cv::Mat source(height, width, CV_32F, const_cast<void*>(output.data));
    if (width == settings_.input_width && height == settings_.input_height)
    {
        result.depth_map = source.clone();
    }
    else
    {
        cv::resize(
            source,
            result.depth_map,
            {settings_.input_width, settings_.input_height},
            0.0,
            0.0,
            cv::INTER_LINEAR
        );
    }
    cv::patchNaNs(result.depth_map, 0.0);
}

}
