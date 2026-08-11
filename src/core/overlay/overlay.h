#pragma once

#include <vector>

#include <opencv2/core/mat.hpp>

#include "core/types.h"

namespace yolo_nexus {

void DrawOverlay(
    cv::Mat& frame,
    const VisionResult& result,
    int input_width,
    int input_height,
    const std::vector<DetectionClass>& detection_classes,
    float mask_alpha);

}
