#include "yolo_inference.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "amd_neural_runner.h"
#include "class_metadata.h"
#include "core/platform/utf8.h"
#include "input_preprocessing.h"

namespace yolo_nexus {
namespace {

std::optional<std::string> ReadMetadata(
    const Ort::ModelMetadata& metadata,
    const char* key,
    Ort::AllocatorWithDefaultOptions& allocator) {
    auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
    if (!value) {
        return std::nullopt;
    }
    return std::string(value.get());
}

std::string ToLower(std::string value) {
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char character) {
            return static_cast<char>(std::tolower(character));
        });
    return value;
}

std::string DetectYoloVersion(
    const std::string& model_path,
    const std::optional<std::string>& description) {
    std::string searchable = model_path;
    if (description) {
        searchable += ' ' + *description;
    }
    searchable = ToLower(std::move(searchable));

    constexpr std::array versions{
        std::pair{"yolo26", "YOLO26"},
        std::pair{"yolov13", "YOLOv13"},
        std::pair{"yolo13", "YOLOv13"},
        std::pair{"yolov12", "YOLOv12"},
        std::pair{"yolo12", "YOLOv12"},
        std::pair{"yolo11", "YOLO11"},
        std::pair{"yolov10", "YOLOv10"},
        std::pair{"yolo10", "YOLOv10"},
        std::pair{"yolov9", "YOLOv9"},
        std::pair{"yolo9", "YOLOv9"},
        std::pair{"yolov8", "YOLOv8"},
        std::pair{"yolo8", "YOLOv8"},
        std::pair{"yolov7", "YOLOv7"},
        std::pair{"yolo7", "YOLOv7"},
        std::pair{"yolov6", "YOLOv6"},
        std::pair{"yolo6", "YOLOv6"},
        std::pair{"yolov5", "YOLOv5"},
        std::pair{"yolo5", "YOLOv5"},
    };
    for (const auto& [marker, version] : versions) {
        if (searchable.find(marker) != std::string::npos) {
            return version;
        }
    }
    return "YOLO (version not specified)";
}

std::uint64_t ParseParameterCount(const std::optional<std::string>& value) {
    if (!value || value->empty()) {
        return 0;
    }

    std::uint64_t parameter_count = 0;
    const auto conversion = std::from_chars(
        value->data(),
        value->data() + value->size(),
        parameter_count);
    if (conversion.ec != std::errc{} ||
        conversion.ptr != value->data() + value->size()) {
        throw std::runtime_error(
            "ONNX metadata 'parameter_count' must be an unsigned integer.");
    }
    return parameter_count;
}

std::pair<int, int> ParseKeypointShape(
    const std::optional<std::string>& value) {
    if (!value) {
        return {0, 0};
    }
    std::string_view remaining(*value);
    const std::size_t opening = remaining.find('[');
    const std::size_t comma = remaining.find(',');
    const std::size_t closing = remaining.find(']');
    if (opening == std::string_view::npos ||
        comma == std::string_view::npos ||
        closing == std::string_view::npos ||
        opening >= comma || comma >= closing) {
        throw std::runtime_error("Invalid ONNX 'kpt_shape' metadata.");
    }

    int count = 0;
    int dimensions = 0;
    auto trim = [](std::string_view text) {
        while (!text.empty() &&
               std::isspace(
                   static_cast<unsigned char>(text.front())) != 0) {
            text.remove_prefix(1);
        }
        while (!text.empty() &&
               std::isspace(
                   static_cast<unsigned char>(text.back())) != 0) {
            text.remove_suffix(1);
        }
        return text;
    };
    const std::string_view count_text = trim(remaining.substr(
        opening + 1,
        comma - opening - 1));
    const std::string_view dimensions_text = trim(remaining.substr(
        comma + 1,
        closing - comma - 1));
    const auto count_result = std::from_chars(
        count_text.data(),
        count_text.data() + count_text.size(),
        count);
    const auto dimensions_result = std::from_chars(
        dimensions_text.data(),
        dimensions_text.data() + dimensions_text.size(),
        dimensions);
    if (count_result.ec != std::errc{} ||
        dimensions_result.ec != std::errc{}) {
        throw std::runtime_error("Invalid ONNX 'kpt_shape' metadata.");
    }
    return {count, dimensions};
}

YoloOutputFormat DetectOutputFormat(
    const std::optional<std::string>& configured_format,
    const std::optional<std::string>& end_to_end,
    const std::string& version) {
    if (configured_format) {
        if (configured_format->starts_with("end_to_end")) {
            return YoloOutputFormat::EndToEnd;
        }
        if (*configured_format == "raw_objectness") {
            return YoloOutputFormat::RawObjectness;
        }
        if (*configured_format == "split_mask_coefficients") {
            return YoloOutputFormat::SplitMaskCoefficients;
        }
        if (*configured_format == "raw_class_scores" ||
            *configured_format == "semantic_map" ||
            *configured_format == "depth_map" ||
            *configured_format == "classification_scores") {
            return YoloOutputFormat::RawClassScores;
        }
        throw std::runtime_error(
            "Unsupported ONNX 'output_format' metadata: " +
            *configured_format + ".");
    }
    if (end_to_end && ToLower(*end_to_end) == "true") {
        return YoloOutputFormat::EndToEnd;
    }
    if (version == "YOLOv5" || version == "YOLOv6" ||
        version == "YOLOv7") {
        return YoloOutputFormat::RawObjectness;
    }
    if (version == "YOLOv10" || version == "YOLO26") {
        return YoloOutputFormat::EndToEnd;
    }
    return YoloOutputFormat::RawClassScores;
}

Ort::SessionOptions CreateSessionOptions(bool use_direct_ml) {
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    options.DisableMemPattern();
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    if (use_direct_ml) {
        AppendAmdDirectMlProvider(options);
    }
    return options;
}

bool ContainsClass(
    const std::vector<DetectionClass>& classes,
    int class_id) {
    return std::any_of(
        classes.begin(),
        classes.end(),
        [class_id](const DetectionClass& item) {
            return item.id == class_id;
        });
}

}

void YoloInference::Init(const YoloInferenceSettings& settings) {
    if (settings.input_width <= 0 || settings.input_height <= 0) {
        throw std::invalid_argument("Model input dimensions must be positive.");
    }
    input_shape_ = {1, 3, settings.input_height, settings.input_width};
    filter_classes_ = settings.use_model_classes
        ? std::vector<DetectionClass>{}
        : settings.detection_classes;

    const std::wstring model_path =
        Utf8ToPath(settings.model_path).wstring();
    try {
        Ort::SessionOptions direct_ml_options = CreateSessionOptions(true);
        session_ = Ort::Session(
            env_,
            model_path.c_str(),
            direct_ml_options);
        active_backend_ = "DirectML";
    } catch (const std::exception&) {
        Ort::SessionOptions cpu_options = CreateSessionOptions(false);
        session_ = Ort::Session(
            env_,
            model_path.c_str(),
            cpu_options);
        active_backend_ = "CPU (DirectML fallback)";
    }

    Ort::AllocatorWithDefaultOptions allocator;
    const Ort::ModelMetadata metadata = session_.GetModelMetadata();
    const auto description = ReadMetadata(metadata, "description", allocator);
    const auto configured_version =
        ReadMetadata(metadata, "yolo_version", allocator);
    model_info_.version = configured_version.value_or(
        DetectYoloVersion(settings.model_path, description));
    model_info_.parameter_count = ParseParameterCount(
        ReadMetadata(metadata, "parameter_count", allocator));

    const auto task = ReadMetadata(metadata, "task", allocator);
    if (!task) {
        throw std::runtime_error(
            "The ONNX model has no required 'task' metadata.");
    }
    model_info_.task = ParseVisionTask(*task);

    const auto names = ReadMetadata(metadata, "names", allocator);
    if (!names) {
        throw std::runtime_error(
            "The ONNX model has no required 'names' metadata.");
    }
    const std::vector<DetectionClass> model_classes =
        ParseClassNamesMetadata(*names);
    display_classes_ = settings.use_model_classes
        ? model_classes
        : settings.detection_classes;

    auto input_name = session_.GetInputNameAllocated(0, allocator);
    input_name_ = input_name.get();
    const auto model_input_shape = session_.GetInputTypeInfo(0)
        .GetTensorTypeAndShapeInfo()
        .GetShape();
    if (model_input_shape.size() != 4) {
        throw std::runtime_error(
            "The model input tensor must have NCHW dimensions.");
    }
    if (model_input_shape[0] > 0 && model_input_shape[0] != 1) {
        throw std::runtime_error("Only batch size 1 is supported.");
    }
    if (model_input_shape[1] > 0 && model_input_shape[1] != 3) {
        throw std::runtime_error("The model input must have three channels.");
    }
    if (model_input_shape[2] > 0 &&
        model_input_shape[2] != settings.input_height) {
        throw std::runtime_error(
            "The model expects input height " +
            std::to_string(model_input_shape[2]) +
            ", but input_h is " +
            std::to_string(settings.input_height) + ".");
    }
    if (model_input_shape[3] > 0 &&
        model_input_shape[3] != settings.input_width) {
        throw std::runtime_error(
            "The model expects input width " +
            std::to_string(model_input_shape[3]) +
            ", but input_w is " +
            std::to_string(settings.input_width) + ".");
    }
    model_info_.input_width = settings.input_width;
    model_info_.input_height = settings.input_height;

    output_names_.clear();
    output_name_pointers_.clear();
    const std::size_t output_count = session_.GetOutputCount();
    if (output_count == 0) {
        throw std::runtime_error("The model has no output tensors.");
    }
    output_names_.reserve(output_count);
    for (std::size_t index = 0; index < output_count; ++index) {
        auto name = session_.GetOutputNameAllocated(index, allocator);
        output_names_.emplace_back(name.get());
    }
    output_name_pointers_.reserve(output_names_.size());
    for (const std::string& name : output_names_) {
        output_name_pointers_.push_back(name.c_str());
    }

    const auto [keypoint_count, keypoint_dimensions] = ParseKeypointShape(
        ReadMetadata(metadata, "kpt_shape", allocator));
    PostprocessSettings postprocess_settings;
    postprocess_settings.task = model_info_.task;
    postprocess_settings.output_format = DetectOutputFormat(
        ReadMetadata(metadata, "output_format", allocator),
        ReadMetadata(metadata, "end2end", allocator),
        model_info_.version);
    postprocess_settings.class_count =
        static_cast<int>(model_classes.size());
    postprocess_settings.keypoint_count = keypoint_count;
    postprocess_settings.keypoint_dimensions = keypoint_dimensions;
    postprocess_settings.input_width = settings.input_width;
    postprocess_settings.input_height = settings.input_height;
    postprocess_settings.classification_top_k =
        settings.classification_top_k;
    postprocess_settings.confidence_threshold =
        settings.confidence_threshold;
    postprocess_settings.nms_threshold = settings.nms_threshold;
    postprocess_settings.mask_threshold = settings.mask_threshold;
    postprocessor_ = std::make_unique<YoloPostprocessor>(
        postprocess_settings);

    const int blob_sizes[] = {
        1,
        3,
        settings.input_height,
        settings.input_width};
    input_blob_.create(4, blob_sizes, CV_32F);
    input_tensor_ = Ort::Value::CreateTensor<float>(
        cpu_memory_info_,
        reinterpret_cast<float*>(input_blob_.data),
        input_blob_.total(),
        input_shape_.data(),
        input_shape_.size());
}

void YoloInference::Run(
    const cv::Mat& bgr,
    const std::chrono::steady_clock::time_point& capture_ts,
    VisionResult& result) {
    if (!postprocessor_) {
        throw std::logic_error("Inference has not been initialized.");
    }
    const auto start = std::chrono::steady_clock::now();

    if (model_info_.task == VisionTask::Classification) {
        PrepareClassificationInput(
            bgr,
            model_info_.input_width,
            model_info_.input_height,
            resized_input_,
            input_blob_);
    } else {
        PrepareYoloInput(
            bgr,
            model_info_.input_width,
            model_info_.input_height,
            resized_input_,
            input_blob_);
    }

    const char* input_names[] = {input_name_.c_str()};
    std::vector<Ort::Value> outputs = session_.Run(
        Ort::RunOptions{},
        input_names,
        &input_tensor_,
        1,
        output_name_pointers_.data(),
        output_name_pointers_.size());

    std::vector<TensorView> output_views;
    output_views.reserve(outputs.size());
    for (const Ort::Value& output : outputs) {
        if (!output.IsTensor()) {
            throw std::runtime_error("The model output is not a tensor.");
        }
        const auto tensor_info = output.GetTensorTypeAndShapeInfo();
        output_views.push_back({
            output.GetTensorRawData(),
            tensor_info.GetShape(),
            tensor_info.GetElementType()});
    }
    postprocessor_->Process(output_views, capture_ts, result);
    FilterConfiguredClasses(result);

    ai_ema_.Update(std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - start).count());
}

float YoloInference::GetInferenceLatencyMs() const {
    return ai_ema_.Get();
}

const std::vector<DetectionClass>&
YoloInference::GetDetectionClasses() const {
    return display_classes_;
}

const YoloModelInfo& YoloInference::GetModelInfo() const {
    return model_info_;
}

const std::string& YoloInference::GetActiveBackend() const {
    return active_backend_;
}

void YoloInference::FilterConfiguredClasses(VisionResult& result) const {
    if (filter_classes_.empty()) {
        return;
    }
    std::erase_if(result.detections, [this](const Detection& detection) {
        return !ContainsClass(filter_classes_, detection.cls);
    });
    std::erase_if(
        result.segmentations,
        [this](const InstanceSegmentation& segmentation) {
            return !ContainsClass(
                filter_classes_,
                segmentation.detection.cls);
        });
    std::erase_if(result.poses, [this](const PoseEstimation& pose) {
        return !ContainsClass(filter_classes_, pose.detection.cls);
    });
    std::erase_if(
        result.oriented_detections,
        [this](const OrientedDetection& detection) {
            return !ContainsClass(filter_classes_, detection.cls);
        });
    std::erase_if(
        result.classifications,
        [this](const ClassificationScore& classification) {
            return !ContainsClass(filter_classes_, classification.cls);
        });
}

}
