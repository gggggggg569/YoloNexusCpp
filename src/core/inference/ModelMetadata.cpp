// ============================================================================
//  ModelMetadata.cpp
//  Интерпретация метаданных ONNX.
// ============================================================================

#include "core/inference/ModelMetadata.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <stdexcept>
#include <string_view>

namespace yolo_nexus
{
std::optional<std::string> ReadMetadata(
    const Ort::ModelMetadata&         metadata,
    const char*                       key,
    Ort::AllocatorWithDefaultOptions& allocator
)
{
    auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
    if (!value)
    {
        return std::nullopt;
    }
    return std::string(value.get());
}


static std::string ToLower(std::string value)
{
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char character)
        {
            return static_cast<char>(std::tolower(character));
        }
    );
    return value;
}


std::string
DetectYoloVersion(const std::string& model_path, const std::optional<std::string>& description)
{
    std::string searchable = model_path;
    if (description)
    {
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
    for (const auto& [marker, version] : versions)
    {
        if (searchable.find(marker) != std::string::npos)
        {
            return version;
        }
    }
    return "YOLO (version not specified)";
}


std::uint64_t ParseParameterCount(const std::optional<std::string>& value)
{
    if (!value || value->empty())
    {
        return 0;
    }

    std::uint64_t parameter_count = 0;
    const auto    conversion =
        std::from_chars(value->data(), value->data() + value->size(), parameter_count);
    if (conversion.ec != std::errc{} || conversion.ptr != value->data() + value->size())
    {
        throw std::runtime_error("ONNX metadata 'parameter_count' must be an unsigned integer.");
    }
    return parameter_count;
}


std::pair<int, int> ParseKeypointShape(const std::optional<std::string>& value)
{
    if (!value)
    {
        return {0, 0};
    }
    std::string_view  remaining(*value);
    const std::size_t opening = remaining.find('[');
    const std::size_t comma   = remaining.find(',');
    const std::size_t closing = remaining.find(']');
    if (opening == std::string_view::npos || comma == std::string_view::npos ||
        closing == std::string_view::npos || opening >= comma || comma >= closing)
    {
        throw std::runtime_error("Invalid ONNX 'kpt_shape' metadata.");
    }

    int  count      = 0;
    int  dimensions = 0;
    auto trim       = [](std::string_view text)
    {
        while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0)
        {
            text.remove_prefix(1);
        }
        while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0)
        {
            text.remove_suffix(1);
        }
        return text;
    };
    const std::string_view count_text = trim(remaining.substr(opening + 1, comma - opening - 1));
    const std::string_view dimensions_text = trim(remaining.substr(comma + 1, closing - comma - 1));
    const auto             count_result =
        std::from_chars(count_text.data(), count_text.data() + count_text.size(), count);
    const auto dimensions_result = std::from_chars(
        dimensions_text.data(),
        dimensions_text.data() + dimensions_text.size(),
        dimensions
    );
    if (count_result.ec != std::errc{} ||
        count_result.ptr != count_text.data() + count_text.size() ||
        dimensions_result.ec != std::errc{} ||
        dimensions_result.ptr != dimensions_text.data() + dimensions_text.size() || count <= 0 ||
        (dimensions != 2 && dimensions != 3))
    {
        throw std::runtime_error("Invalid ONNX 'kpt_shape' metadata.");
    }
    return {count, dimensions};
}


YoloOutputFormat DetectOutputFormat(
    const std::optional<std::string>& configured_format,
    const std::optional<std::string>& end_to_end,
    const std::string&                version
)
{
    if (configured_format)
    {
        if (configured_format->starts_with("end_to_end"))
        {
            return YoloOutputFormat::EndToEnd;
        }
        if (*configured_format == "raw_objectness")
        {
            return YoloOutputFormat::RawObjectness;
        }
        if (*configured_format == "split_mask_coefficients")
        {
            return YoloOutputFormat::SplitMaskCoefficients;
        }
        if (*configured_format == "raw_class_scores" || *configured_format == "semantic_map" ||
            *configured_format == "depth_map" || *configured_format == "classification_scores")
        {
            return YoloOutputFormat::RawClassScores;
        }
        throw std::runtime_error(
            "Unsupported ONNX 'output_format' metadata: " + *configured_format + "."
        );
    }
    if (end_to_end && ToLower(*end_to_end) == "true")
    {
        return YoloOutputFormat::EndToEnd;
    }
    if (version == "YOLOv5" || version == "YOLOv6" || version == "YOLOv7")
    {
        return YoloOutputFormat::RawObjectness;
    }
    if (!end_to_end && (version == "YOLOv10" || version == "YOLO26"))
    {
        return YoloOutputFormat::EndToEnd;
    }
    return YoloOutputFormat::RawClassScores;
}

}
