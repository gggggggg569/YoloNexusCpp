// ============================================================================
//  VisionTask.hpp
//  Выбор задачи.
// ============================================================================

#pragma once

#include <string_view>

namespace yolo_nexus
{

enum class VisionTask
{
    Detection,
    InstanceSegmentation,
    SemanticSegmentation,
    DepthEstimation,
    Classification,
    PoseEstimation,
    OrientedDetection
};

VisionTask ParseVisionTask(std::string_view value);
std::string_view VisionTaskName(VisionTask task);
bool SupportsTracking(VisionTask task);

}
