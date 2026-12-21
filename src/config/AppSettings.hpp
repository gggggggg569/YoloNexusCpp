// ============================================================================
//  AppSettings.hpp
//  Проверка настроек.
// ============================================================================

#pragma once

#include "core/Types.hpp"
#include "core/capture/CaptureSource.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace yolo_nexus
{

struct AppSettings
{
    std::filesystem::path       model_path;
    CaptureSourceKind           source_kind = CaptureSourceKind::Monitor;
    std::string                 source_id;
    int                         input_width  = 640;
    int                         input_height = 640;
    std::vector<DetectionClass> detection_classes;
    bool                        use_model_classes       = false;
    int                         inference_fps           = 0;
    int                         draw_fps                = 120;
    int                         preview_width           = 1280;
    int                         preview_height          = 720;
    bool                        tracking_enabled        = false;
    int                         tracking_buffer_frames  = 30;
    int                         tracking_history_points = 30;
    int                         classification_top_k    = 5;
    float                       confidence_threshold    = 0.35f;
    float                       nms_threshold           = 0.50f;
    float                       mask_threshold          = 0.50f;
    float                       mask_alpha              = 0.45f;
};

void ValidateSettings(const AppSettings& settings);
}
