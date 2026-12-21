// ============================================================================
//  VisionTask.cpp
//  Выбор задачи.
// ============================================================================

#include "core/VisionTask.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

namespace yolo_nexus
{

VisionTask ParseVisionTask(std::string_view value)
{
    std::string normalized(value);
    std::transform(
        normalized.begin(),
        normalized.end(),
        normalized.begin(),
        [](unsigned char character)
        {
            return static_cast<char>(std::tolower(character));
        }
    );

    if (normalized == "detect" || normalized == "detection")
    {
        return VisionTask::Detection;
    }
    if (normalized == "segment" || normalized == "segmentation")
    {
        return VisionTask::InstanceSegmentation;
    }
    if (normalized == "semantic")
    {
        return VisionTask::SemanticSegmentation;
    }
    if (normalized == "depth")
    {
        return VisionTask::DepthEstimation;
    }
    if (normalized == "classify" || normalized == "classification")
    {
        return VisionTask::Classification;
    }
    if (normalized == "pose")
    {
        return VisionTask::PoseEstimation;
    }
    if (normalized == "obb")
    {
        return VisionTask::OrientedDetection;
    }
    throw std::runtime_error("Unsupported model task in ONNX metadata: '" + normalized + "'.");
}


std::string_view VisionTaskName(VisionTask task)
{
    switch (task)
    {
        case VisionTask::Detection:
            return "Detection";
        case VisionTask::InstanceSegmentation:
            return "Instance segmentation";
        case VisionTask::SemanticSegmentation:
            return "Semantic segmentation";
        case VisionTask::DepthEstimation:
            return "Depth estimation";
        case VisionTask::Classification:
            return "Classification";
        case VisionTask::PoseEstimation:
            return "Pose estimation";
        case VisionTask::OrientedDetection:
            return "Oriented detection (OBB)";
    }
    throw std::logic_error("Unknown vision task.");
}


bool SupportsTracking(VisionTask task)
{
    return task == VisionTask::Detection || task == VisionTask::InstanceSegmentation ||
           task == VisionTask::PoseEstimation || task == VisionTask::OrientedDetection;
}

}
