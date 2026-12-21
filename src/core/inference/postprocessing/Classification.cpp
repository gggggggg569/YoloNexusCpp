// ============================================================================
//  Classification.cpp
//  Нормализация оценок и выбор классов.
// ============================================================================

#include "core/inference/postprocessing/YoloPostprocessor.hpp"


#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace yolo_nexus
{
void YoloPostprocessor::ProcessClassification(const TensorView& output, VisionResult& result) const
{
    if (output.data == nullptr || output.element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output.shape.size() != 2 || output.shape[0] != 1 ||
        output.shape[1] > (std::numeric_limits<int>::max)() || output.shape[1] <= 0)
    {
        throw std::runtime_error("Classification output must have float shape [1, classes].");
    }

    const int    class_count = static_cast<int>(output.shape[1]);
    const int    top_k       = std::clamp(settings_.classification_top_k, 1, class_count);
    const auto*  raw_scores  = static_cast<const float*>(output.data);
    const double score_sum   = std::accumulate(raw_scores, raw_scores + class_count, 0.0);
    const auto [minimum_score, maximum_score] =
        std::minmax_element(raw_scores, raw_scores + class_count);
    const bool requires_softmax =
        *minimum_score < 0.0f || *maximum_score > 1.0f || score_sum < 0.99f || score_sum > 1.01f;
    if (!std::isfinite(score_sum))
    {
        throw std::runtime_error("Classification output contains non-finite scores or sum.");
    }
    std::vector<float> normalized_scores;
    if (requires_softmax)
    {
        normalized_scores.resize(static_cast<std::size_t>(class_count));
        const float maximum_logit   = *maximum_score;
        float       exponential_sum = 0.0f;
        for (int index = 0; index < class_count; ++index)
        {
            const float exponential = std::exp(raw_scores[index] - maximum_logit);
            normalized_scores[static_cast<std::size_t>(index)] = exponential;
            exponential_sum += exponential;
        }
        if (!std::isfinite(exponential_sum) || exponential_sum <= 0.0f)
        {
            throw std::runtime_error("Classification output cannot be normalized.");
        }
        for (float& score : normalized_scores)
        {
            score /= exponential_sum;
        }
    }
    const float*     scores = requires_softmax ? normalized_scores.data() : raw_scores;
    std::vector<int> indices(static_cast<std::size_t>(class_count));
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(
        indices.begin(),
        indices.begin() + top_k,
        indices.end(),
        [scores](int left, int right)
        {
            return scores[left] > scores[right];
        }
    );

    result.classifications.reserve(static_cast<std::size_t>(top_k));
    for (int index = 0; index < top_k; ++index)
    {
        const int class_id = indices[static_cast<std::size_t>(index)];
        result.classifications.push_back({class_id, scores[class_id]});
    }
}

}
