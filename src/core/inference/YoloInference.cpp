// ============================================================================
//  YoloInference.cpp
//  Инференс ONNX.
// ============================================================================

#include "core/inference/YoloInference.hpp"

#include "core/inference/ClassMetadata.hpp"
#include "core/inference/DirectMlSession.hpp"
#include "core/inference/InputPreprocessing.hpp"
#include "core/inference/ModelMetadata.hpp"
#include "core/platform/Utf8.hpp"

#include <onnxruntime_session_options_config_keys.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace yolo_nexus
{
namespace
{
Ort::SessionOptions CreateSessionOptions(bool use_direct_ml)
{
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    if (use_direct_ml)
    {
        options.DisableMemPattern();
        options.AddConfigEntry(kOrtSessionOptionsConfigAllowIntraOpSpinning, "0");
        AppendAmdDirectMlProvider(options);
    }
    return options;
}


bool ContainsClass(const std::vector<DetectionClass>& classes, int class_id)
{
    return std::any_of(
        classes.begin(),
        classes.end(),
        [class_id](const DetectionClass& item)
        {
            return item.id == class_id;
        }
    );
}

}


void YoloInference::Init(const YoloInferenceSettings& settings)
{
    if (settings.input_width <= 0 || settings.input_height <= 0)
    {
        throw std::invalid_argument("Model input dimensions must be positive.");
    }
    postprocessor_.reset();
    last_latency_ms_ = 0.0f;
    input_shape_     = {1, 3, settings.input_height, settings.input_width};
    filter_classes_ =
        settings.use_model_classes ? std::vector<DetectionClass>{} : settings.detection_classes;

    const std::wstring model_path = Utf8ToPath(settings.model_path).wstring();
    model_info_.packed_rgb        = false;
    try
    {
        Ort::SessionOptions direct_ml_options = CreateSessionOptions(true);
        session_                              = CreateDirectMlSession(
            env_,
            model_path.c_str(),
            direct_ml_options,
            settings.input_width,
            settings.input_height,
            model_info_.packed_rgb
        );
        active_backend_ = "DirectML";
    }
    catch (const std::exception& error)
    {
        std::clog << "DirectML initialization failed, retrying on CPU: " << error.what() << '\n';
        Ort::SessionOptions cpu_options = CreateSessionOptions(false);
        session_                        = Ort::Session(env_, model_path.c_str(), cpu_options);
        active_backend_                 = "CPU (DirectML fallback)";
    }

    Ort::AllocatorWithDefaultOptions allocator;
    const Ort::ModelMetadata         metadata    = session_.GetModelMetadata();
    const auto                       description = ReadMetadata(metadata, "description", allocator);
    const auto configured_version = ReadMetadata(metadata, "yolo_version", allocator);
    model_info_.version =
        configured_version.value_or(DetectYoloVersion(settings.model_path, description));
    model_info_.parameter_count =
        ParseParameterCount(ReadMetadata(metadata, "parameter_count", allocator));

    const auto task = ReadMetadata(metadata, "task", allocator);
    if (!task)
    {
        throw std::runtime_error("The ONNX model has no required 'task' metadata.");
    }
    model_info_.task = ParseVisionTask(*task);
    letterbox_detection_ =
        settings.letterbox_detection && model_info_.task == VisionTask::Detection;

    const auto names = ReadMetadata(metadata, "names", allocator);
    if (!names)
    {
        throw std::runtime_error("The ONNX model has no required 'names' metadata.");
    }
    const std::vector<DetectionClass> model_classes = ParseClassNamesMetadata(*names);
    display_classes_ = settings.use_model_classes ? model_classes : settings.detection_classes;

    if (session_.GetInputCount() != 1)
    {
        throw std::runtime_error("The model must accept one image input.");
    }
    auto input_name       = session_.GetInputNameAllocated(0, allocator);
    input_name_           = input_name.get();
    const auto input_info = session_.GetInputTypeInfo(0);
    if (input_info.GetONNXType() != ONNX_TYPE_TENSOR ||
        input_info.GetTensorTypeAndShapeInfo().GetElementType() !=
            (model_info_.packed_rgb ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                                    : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT))
    {
        throw std::runtime_error(
            model_info_.packed_rgb ? "Expected a uint8 RGB tensor."
                                   : "The model input must be a float32 tensor."
        );
    }
    auto model_input_shape = input_info.GetTensorTypeAndShapeInfo().GetShape();
    if (model_input_shape.size() != 4)
    {
        throw std::runtime_error(
            model_info_.packed_rgb ? "Expected NHWC dimensions."
                                   : "The model input tensor must have NCHW dimensions."
        );
    }
    if (model_info_.packed_rgb)
    {
        std::rotate(
            model_input_shape.begin() + 1,
            model_input_shape.end() - 1,
            model_input_shape.end()
        );
    }
    if (model_input_shape[0] > 0 && model_input_shape[0] != 1)
    {
        throw std::runtime_error("Only batch size 1 is supported.");
    }
    if (model_input_shape[1] > 0 && model_input_shape[1] != 3)
    {
        throw std::runtime_error("The model input must have three channels.");
    }
    if (model_input_shape[2] > 0 && model_input_shape[2] != settings.input_height)
    {
        throw std::runtime_error(
            "The model expects input height " + std::to_string(model_input_shape[2]) +
            ", but input_h is " + std::to_string(settings.input_height) + "."
        );
    }
    if (model_input_shape[3] > 0 && model_input_shape[3] != settings.input_width)
    {
        throw std::runtime_error(
            "The model expects input width " + std::to_string(model_input_shape[3]) +
            ", but input_w is " + std::to_string(settings.input_width) + "."
        );
    }
    model_info_.input_width  = settings.input_width;
    model_info_.input_height = settings.input_height;

    output_names_.clear();
    output_name_pointers_.clear();
    const std::size_t output_count = session_.GetOutputCount();
    if (output_count == 0)
    {
        throw std::runtime_error("The model has no output tensors.");
    }
    output_names_.reserve(output_count);
    output_tensors_.clear();
    output_tensors_.reserve(output_count);
    output_views_.clear();
    output_views_.resize(output_count);
    dynamic_outputs_.clear();
    for (std::size_t index = 0; index < output_count; ++index)
    {
        auto name = session_.GetOutputNameAllocated(index, allocator);
        output_names_.emplace_back(name.get());
        const auto info = session_.GetOutputTypeInfo(index);
        if (info.GetONNXType() != ONNX_TYPE_TENSOR)
        {
            throw std::runtime_error("The model output must be a tensor.");
        }
        const auto tensor = info.GetTensorTypeAndShapeInfo();
        auto&      view   = output_views_[index];
        view.element_type = tensor.GetElementType();
        view.shape        = tensor.GetShape();
        if (view.shape.empty() || std::any_of(
                                      view.shape.begin(),
                                      view.shape.end(),
                                      [](auto dim)
                                      {
                                          return dim < 0;
                                      }
                                  ))
        {
            dynamic_outputs_.push_back(index);
            output_tensors_.emplace_back(nullptr);
        }
        else
        {
            output_tensors_.push_back(
                Ort::Value::CreateTensor(
                    allocator,
                    view.shape.data(),
                    view.shape.size(),
                    view.element_type
                )
            );
            view.data = output_tensors_.back().GetTensorRawData();
        }
    }
    output_name_pointers_.reserve(output_names_.size());
    for (const std::string& name : output_names_)
    {
        output_name_pointers_.push_back(name.c_str());
    }

    const auto [keypoint_count, keypoint_dimensions] =
        ParseKeypointShape(ReadMetadata(metadata, "kpt_shape", allocator));
    PostprocessSettings postprocess_settings;
    postprocess_settings.task          = model_info_.task;
    postprocess_settings.output_format = DetectOutputFormat(
        ReadMetadata(metadata, "output_format", allocator),
        ReadMetadata(metadata, "end2end", allocator),
        model_info_.version
    );
    postprocess_settings.class_count          = static_cast<int>(model_classes.size());
    postprocess_settings.keypoint_count       = keypoint_count;
    postprocess_settings.keypoint_dimensions  = keypoint_dimensions;
    postprocess_settings.input_width          = settings.input_width;
    postprocess_settings.input_height         = settings.input_height;
    postprocess_settings.classification_top_k = settings.classification_top_k;
    postprocess_settings.confidence_threshold = settings.confidence_threshold;
    postprocess_settings.nms_threshold        = settings.nms_threshold;
    postprocess_settings.mask_threshold       = settings.mask_threshold;
    postprocessor_ = std::make_unique<YoloPostprocessor>(postprocess_settings);

    if (model_info_.packed_rgb)
    {
        input_shape_ = {1, settings.input_height, settings.input_width, 3};
        input_blob_.create(settings.input_height, settings.input_width, CV_8UC3);
        input_tensor_ = Ort::Value::CreateTensor<uint8_t>(
            cpu_memory_info_,
            input_blob_.data,
            input_blob_.total() * 3,
            input_shape_.data(),
            input_shape_.size()
        );
        return;
    }
    const int blob_sizes[] = {1, 3, settings.input_height, settings.input_width};
    input_blob_.create(4, blob_sizes, CV_32F);
    input_tensor_ = Ort::Value::CreateTensor<float>(
        cpu_memory_info_,
        reinterpret_cast<float*>(input_blob_.data),
        input_blob_.total(),
        input_shape_.data(),
        input_shape_.size()
    );
}


void YoloInference::Run(
    const cv::Mat&                               bgr,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult&                                result,
    const FramePacket*                           prepared
)
{
    if (!postprocessor_)
    {
        throw std::logic_error("Inference has not been initialized.");
    }
    const auto start = std::chrono::steady_clock::now();

    Ort::Value prepared_tensor{nullptr};
    if (prepared)
    {
        const auto& rgb = prepared->packed_input;
        if (!model_info_.packed_rgb || !letterbox_detection_ || !rgb.isContinuous() ||
            rgb.type() != CV_8UC3 || rgb.cols != model_info_.input_width ||
            rgb.rows != model_info_.input_height)
        {
            throw std::invalid_argument("Invalid preprocessed detection input.");
        }
        input_content_  = prepared->input_content;
        prepared_tensor = Ort::Value::CreateTensor<uint8_t>(
            cpu_memory_info_,
            rgb.data,
            rgb.total() * 3,
            input_shape_.data(),
            input_shape_.size()
        );
    }
    else if (letterbox_detection_)
    {
        input_content_ = PrepareLetterboxInput(
            bgr,
            model_info_.input_width,
            model_info_.input_height,
            resized_input_,
            input_blob_,
            model_info_.packed_rgb
        );
    }
    else if (model_info_.task == VisionTask::Classification)
    {
        PrepareClassificationInput(
            bgr,
            model_info_.input_width,
            model_info_.input_height,
            resized_input_,
            input_blob_,
            model_info_.packed_rgb
        );
    }
    else
    {
        PrepareYoloInput(
            bgr,
            model_info_.input_width,
            model_info_.input_height,
            resized_input_,
            input_blob_,
            model_info_.packed_rgb
        );
    }

    preprocessing_latency_ms_ =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (prepared)
    {
        preprocessing_latency_ms_ += prepared->preparation_ms;
    }
    const char* input_names[] = {input_name_.c_str()};
    for (const auto index : dynamic_outputs_)
    {
        output_tensors_[index] = Ort::Value(nullptr);
    }
    const auto model_start = std::chrono::steady_clock::now();
    frame_age_ms_ = std::chrono::duration<float, std::milli>(model_start - capture_ts).count();
    session_.Run(
        Ort::RunOptions{nullptr},
        input_names,
        prepared ? &prepared_tensor : &input_tensor_,
        1,
        output_name_pointers_.data(),
        output_tensors_.data(),
        output_tensors_.size()
    );
    model_latency_ms_ =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - model_start)
            .count();
    for (const auto index : dynamic_outputs_)
    {
        const auto& output         = output_tensors_[index];
        output_views_[index].data  = output.GetTensorRawData();
        output_views_[index].shape = output.GetTensorTypeAndShapeInfo().GetShape();
    }
    postprocessor_->Process(output_views_, capture_ts, result);
    if (letterbox_detection_)
    {
        UndoDetectionLetterbox(
            input_content_,
            {model_info_.input_width, model_info_.input_height},
            result.detections
        );
    }
    FilterConfiguredClasses(result);

    last_latency_ms_ =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
}


float YoloInference::GetInferenceLatencyMs() const
{
    return last_latency_ms_;
}


const std::vector<DetectionClass>& YoloInference::GetDetectionClasses() const
{
    return display_classes_;
}


const YoloModelInfo& YoloInference::GetModelInfo() const
{
    return model_info_;
}


const std::string& YoloInference::GetActiveBackend() const
{
    return active_backend_;
}


void YoloInference::FilterConfiguredClasses(VisionResult& result) const
{
    if (filter_classes_.empty())
    {
        return;
    }
    std::erase_if(
        result.detections,
        [this](const Detection& detection)
        {
            return !ContainsClass(filter_classes_, detection.cls);
        }
    );
    std::erase_if(
        result.segmentations,
        [this](const InstanceSegmentation& segmentation)
        {
            return !ContainsClass(filter_classes_, segmentation.detection.cls);
        }
    );
    std::erase_if(
        result.poses,
        [this](const PoseEstimation& pose)
        {
            return !ContainsClass(filter_classes_, pose.detection.cls);
        }
    );
    std::erase_if(
        result.oriented_detections,
        [this](const OrientedDetection& detection)
        {
            return !ContainsClass(filter_classes_, detection.cls);
        }
    );
    std::erase_if(
        result.classifications,
        [this](const ClassificationScore& classification)
        {
            return !ContainsClass(filter_classes_, classification.cls);
        }
    );
}

}
