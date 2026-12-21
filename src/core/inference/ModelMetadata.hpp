// ============================================================================
//  ModelMetadata.hpp
//  Интерпретация метаданных ONNX.
// ============================================================================

#pragma once
#include "core/inference/postprocessing/YoloPostprocessor.hpp"

#include <onnxruntime_cxx_api.h>

#include <optional>
#include <string>
#include <utility>

namespace yolo_nexus
{
std::optional<std::string> ReadMetadata(
    const Ort::ModelMetadata&         metadata,
    const char*                       key,
    Ort::AllocatorWithDefaultOptions& allocator
);
std::string
DetectYoloVersion(const std::string& model_path, const std::optional<std::string>& description);
std::uint64_t ParseParameterCount(const std::optional<std::string>& value);
std::pair<int, int> ParseKeypointShape(const std::optional<std::string>& value);
YoloOutputFormat DetectOutputFormat(
    const std::optional<std::string>& configured_format,
    const std::optional<std::string>& end_to_end,
    const std::string&                version
);
}
