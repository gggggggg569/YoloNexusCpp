// ============================================================================
//  YoloPostprocessor.hpp
//  Декодирование тензоров.
// ============================================================================

#pragma once

#include "core/Types.hpp"

#include <onnxruntime_c_api.h>

#include <chrono>
#include <cstdint>
#include <vector>

namespace yolo_nexus
{

enum class YoloOutputFormat
{
    RawClassScores,
    RawObjectness,
    SplitMaskCoefficients,
    EndToEnd
};

struct TensorView
{
    const void*               data = nullptr;
    std::vector<std::int64_t> shape;
    ONNXTensorElementDataType element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
};

struct PostprocessSettings
{
    VisionTask       task                 = VisionTask::Detection;
    YoloOutputFormat output_format        = YoloOutputFormat::RawClassScores;
    int              class_count          = 0;
    int              keypoint_count       = 0;
    int              keypoint_dimensions  = 0;
    int              input_width          = 0;
    int              input_height         = 0;
    int              classification_top_k = 5;
    float            confidence_threshold = 0.35f;
    float            nms_threshold        = 0.50f;
    float            mask_threshold       = 0.50f;
};

class YoloPostprocessor
{
public:
    explicit YoloPostprocessor(PostprocessSettings settings);

    void Process(
        const std::vector<TensorView>&               outputs,
        const std::chrono::steady_clock::time_point& capture_ts,
        VisionResult&                                result
    );

private:
    struct Candidate
    {
        cv::Rect2f box;
        float      score        = 0.0f;
        int        cls          = 0;
        int        source_index = 0;
    };

    void SetSpatialLayout(const TensorView& output, std::int64_t extra_features);
    std::vector<Candidate>
    DecodeSpatialCandidates(const TensorView& output, std::int64_t extra_features = 0);
    std::vector<Candidate> DecodeRawCandidates(const TensorView& output);
    std::vector<Candidate> DecodeEndToEndCandidates(const TensorView& output);
    std::vector<Candidate> ApplyNms(std::vector<Candidate> candidates);

    void ProcessDetection(
        const TensorView&                            output,
        const std::chrono::steady_clock::time_point& capture_ts,
        VisionResult&                                result
    );
    void ProcessSegmentation(
        const std::vector<TensorView>&               outputs,
        const std::chrono::steady_clock::time_point& capture_ts,
        VisionResult&                                result
    );
    void ProcessPose(
        const TensorView&                            output,
        const std::chrono::steady_clock::time_point& capture_ts,
        VisionResult&                                result
    );
    void ProcessObb(
        const TensorView&                            output,
        const std::chrono::steady_clock::time_point& capture_ts,
        VisionResult&                                result
    );
    void ProcessSemantic(const TensorView& output, VisionResult& result) const;
    void ProcessDepth(const TensorView& output, VisionResult& result) const;
    void ProcessClassification(const TensorView& output, VisionResult& result) const;

    float SpatialValue(const TensorView& output, int candidate, int feature) const;
    Detection MakeDetection(
        const Candidate&                             candidate,
        const std::chrono::steady_clock::time_point& capture_ts
    ) const;

    PostprocessSettings settings_;
    int                 candidate_count_ = 0;
    int                 feature_count_   = 0;
    bool                channels_first_  = false;
};

}
