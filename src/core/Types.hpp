// ============================================================================
//  Types.hpp
//  Модель данных.
// ============================================================================

#pragma once

#include "core/VisionTask.hpp"

#include <opencv2/core/mat.hpp>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace yolo_nexus
{

struct Detection
{
    float                                 x1    = 0.0f;
    float                                 y1    = 0.0f;
    float                                 x2    = 0.0f;
    float                                 y2    = 0.0f;
    float                                 score = 0.0f;
    int                                   cls   = 0;
    std::chrono::steady_clock::time_point capture_ts;
    int                                   track_id = -1;
};

struct InstanceSegmentation
{
    Detection detection;
    cv::Mat   mask;
};

struct Keypoint
{
    float x     = 0.0f;
    float y     = 0.0f;
    float score = 0.0f;
};

struct PoseEstimation
{
    Detection             detection;
    std::vector<Keypoint> keypoints;
};

struct OrientedDetection
{
    float                                 center_x      = 0.0f;
    float                                 center_y      = 0.0f;
    float                                 width         = 0.0f;
    float                                 height        = 0.0f;
    float                                 angle_radians = 0.0f;
    float                                 score         = 0.0f;
    int                                   cls           = 0;
    std::chrono::steady_clock::time_point capture_ts;
    int                                   track_id = -1;
};

struct ClassificationScore
{
    int   cls   = 0;
    float score = 0.0f;
};

struct TrackPath
{
    int                      track_id = -1;
    std::vector<cv::Point2f> points;
};

struct VisionResult
{
    VisionTask                            task = VisionTask::Detection;
    std::chrono::steady_clock::time_point capture_ts;
    std::vector<Detection>                detections;
    std::vector<InstanceSegmentation>     segmentations;
    std::vector<PoseEstimation>           poses;
    std::vector<OrientedDetection>        oriented_detections;
    std::vector<ClassificationScore>      classifications;
    std::vector<TrackPath>                track_paths;
    cv::Mat                               semantic_map;
    cv::Mat                               depth_map;
};

struct DetectionClass
{
    int         id = 0;
    std::string name;
};

struct FramePacket
{
    cv::Mat                               bgr;
    std::chrono::steady_clock::time_point capture_ts;
    std::uint64_t                         frame_id = 0;
    // Буфер детекции RGB8 можно готовить параллельно с DirectML.
    cv::Mat  packed_input;
    cv::Rect input_content;
    float    preparation_ms = 0;
};

}
