// ============================================================================
//  YoloInference.hpp
//  Инференс ONNX.
// ============================================================================

#pragma once

#include "core/Types.hpp"
#include "core/inference/postprocessing/YoloPostprocessor.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/core/mat.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yolo_nexus
{

struct YoloModelInfo
{
    bool          packed_rgb = false;
    std::string   version;
    VisionTask    task            = VisionTask::Detection;
    std::uint64_t parameter_count = 0;
    int           input_width     = 0;
    int           input_height    = 0;
};

struct YoloInferenceSettings
{
    std::string                 model_path;
    int                         input_width  = 0;
    int                         input_height = 0;
    std::vector<DetectionClass> detection_classes;
    bool                        use_model_classes    = true;
    int                         classification_top_k = 5;
    float                       confidence_threshold = 0.35f;
    float                       nms_threshold        = 0.50f;
    float                       mask_threshold       = 0.50f;
    bool                        letterbox_detection  = true;
};

class YoloInference
{
public:
    void Init(const YoloInferenceSettings& settings);
    void
    Run(const cv::Mat&                               bgr,
        const std::chrono::steady_clock::time_point& capture_ts,
        VisionResult&                                result,
        const FramePacket*                           prepared = nullptr);

    float GetInferenceLatencyMs() const;
    float GetModelLatencyMs() const
    {
        return model_latency_ms_;
    }
    float GetPreprocessingLatencyMs() const
    {
        return preprocessing_latency_ms_;
    }
    float GetFrameAgeMs() const
    {
        return frame_age_ms_;
    }
    const std::vector<DetectionClass>& GetDetectionClasses() const;
    const YoloModelInfo& GetModelInfo() const;
    const std::string& GetActiveBackend() const;

private:
    void FilterConfiguredClasses(VisionResult& result) const;

    Ort::Env        env_{ORT_LOGGING_LEVEL_ERROR, "YoloNexus"};
    Ort::Session    session_{nullptr};
    Ort::MemoryInfo cpu_memory_info_{
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    Ort::Value                         input_tensor_{nullptr};
    std::string                        input_name_;
    std::vector<std::string>           output_names_;
    std::vector<const char*>           output_name_pointers_;
    std::vector<Ort::Value>            output_tensors_;
    std::vector<TensorView>            output_views_;
    std::vector<std::size_t>           dynamic_outputs_;
    std::array<std::int64_t, 4>        input_shape_{};
    cv::Rect                           input_content_;
    cv::Mat                            resized_input_;
    cv::Mat                            input_blob_;
    YoloModelInfo                      model_info_;
    std::string                        active_backend_;
    bool                               letterbox_detection_      = false;
    float                              model_latency_ms_         = 0.0f;
    float                              preprocessing_latency_ms_ = 0.0f;
    float                              frame_age_ms_             = 0.0f;
    float                              last_latency_ms_          = 0.0f;
    std::vector<DetectionClass>        filter_classes_;
    std::vector<DetectionClass>        display_classes_;
    std::unique_ptr<YoloPostprocessor> postprocessor_;
};

}
