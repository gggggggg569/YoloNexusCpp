// ============================================================================
//  Overlay.cpp
//  Наложение результатов.
// ============================================================================

#include "core/overlay/Overlay.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace yolo_nexus
{
namespace
{

struct RenderScale
{
    float x = 1.0f;
    float y = 1.0f;
};

cv::Scalar ClassColor(int class_id)
{
    static const std::array<cv::Scalar, 12> colors{cv::Scalar{56, 56, 255},
                                                   cv::Scalar{151, 157, 255},
                                                   cv::Scalar{31, 112, 255},
                                                   cv::Scalar{29, 178, 255},
                                                   cv::Scalar{49, 210, 207},
                                                   cv::Scalar{10, 249, 72},
                                                   cv::Scalar{23, 204, 146},
                                                   cv::Scalar{134, 219, 61},
                                                   cv::Scalar{52, 147, 26},
                                                   cv::Scalar{187, 212, 0},
                                                   cv::Scalar{168, 153, 44},
                                                   cv::Scalar{255, 194, 0}};
    const std::size_t                       index =
        static_cast<std::size_t>(class_id >= 0 ? class_id : -static_cast<std::int64_t>(class_id)) %
        colors.size();
    return colors[index];
}


cv::Mat MatchFrameFormat(const cv::Mat& bgr_image, const cv::Mat& frame)
{
    if (frame.type() == CV_8UC3)
    {
        return bgr_image;
    }
    if (frame.type() == CV_8UC4)
    {
        cv::Mat bgra_image;
        cv::cvtColor(bgr_image, bgra_image, cv::COLOR_BGR2BGRA);
        return bgra_image;
    }
    throw std::runtime_error("Overlay frame must be an 8-bit BGR or BGRA image.");
}


std::string ClassName(int class_id, const std::vector<DetectionClass>& classes)
{
    const auto matching_class = std::find_if(
        classes.begin(),
        classes.end(),
        [class_id](const DetectionClass& item)
        {
            return item.id == class_id;
        }
    );
    return matching_class != classes.end() ? matching_class->name
                                           : "class " + std::to_string(class_id);
}


cv::Point ScalePoint(float x, float y, const RenderScale& scale)
{
    return {static_cast<int>(std::round(x * scale.x)), static_cast<int>(std::round(y * scale.y))};
}


void DrawLabel(
    cv::Mat&           frame,
    const cv::Point&   anchor,
    const cv::Scalar&  color,
    const std::string& text
)
{
    int            baseline  = 0;
    const cv::Size text_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.55, 2, &baseline);
    const int      left = std::clamp(anchor.x, 0, (std::max)(0, frame.cols - text_size.width - 9));
    const int      top  = std::clamp(
        anchor.y - text_size.height - 9,
        0,
        (std::max)(0, frame.rows - text_size.height - 9)
    );
    const int right  = (std::min)(frame.cols - 1, left + text_size.width + 8);
    const int bottom = (std::min)(frame.rows - 1, top + text_size.height + 8);
    cv::rectangle(frame, {left, top}, {right, bottom}, color, -1);
    cv::putText(
        frame,
        text,
        {left + 4, bottom - 4},
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        {0, 0, 0},
        2,
        cv::LINE_AA
    );
}


void DrawDetection(
    cv::Mat&                           frame,
    const Detection&                   detection,
    const RenderScale&                 scale,
    const std::vector<DetectionClass>& classes
)
{
    const cv::Point  top_left     = ScalePoint(detection.x1, detection.y1, scale);
    const cv::Point  bottom_right = ScalePoint(detection.x2, detection.y2, scale);
    const cv::Scalar color        = ClassColor(detection.cls);
    cv::rectangle(frame, top_left, bottom_right, color, 2, cv::LINE_AA);

    char score[24]{};
    std::snprintf(score, sizeof(score), "%.2f", detection.score);
    std::string label = ClassName(detection.cls, classes) + ' ' + score;
    if (detection.track_id >= 0)
    {
        label += "  ID " + std::to_string(detection.track_id);
    }
    DrawLabel(frame, top_left, color, label);
}


void BlendMask(cv::Mat& frame, const cv::Mat& model_mask, const cv::Scalar& color, float alpha)
{
    if (model_mask.empty())
    {
        return;
    }
    if (alpha == 0.0f)
    {
        return;
    }
    cv::Mat mask;
    if (model_mask.size() == frame.size())
    {
        mask = model_mask;
    }
    else
    {
        cv::resize(model_mask, mask, frame.size(), 0, 0, cv::INTER_NEAREST);
    }
    // Границы после масштабирования сохраняют выборку ближайшего соседа по краям.
    const cv::Rect bounds = cv::boundingRect(mask);
    if (bounds.empty())
    {
        return;
    }
    cv::Mat region = frame(bounds);
    cv::Mat colored(bounds.size(), frame.type(), color);
    cv::addWeighted(region, 1.0 - alpha, colored, alpha, 0.0, colored);
    colored.copyTo(region, mask(bounds));
}


void DrawSegmentation(
    cv::Mat&                           frame,
    const VisionResult&                result,
    const RenderScale&                 scale,
    const std::vector<DetectionClass>& classes,
    float                              mask_alpha
)
{
    for (const InstanceSegmentation& segmentation : result.segmentations)
    {
        BlendMask(frame, segmentation.mask, ClassColor(segmentation.detection.cls), mask_alpha);
    }
    for (const InstanceSegmentation& segmentation : result.segmentations)
    {
        DrawDetection(frame, segmentation.detection, scale, classes);
    }
}


void DrawSemantic(cv::Mat& frame, const cv::Mat& semantic_map, float alpha)
{
    if (semantic_map.empty())
    {
        return;
    }
    if (alpha == 0.0f)
    {
        return;
    }
    // Ближайший сосед сохраняет метку. Раскрашиваем меньшую сетку.
    cv::Mat labels;
    if (semantic_map.total() > frame.total())
    {
        cv::resize(semantic_map, labels, frame.size(), 0, 0, cv::INTER_NEAREST);
    }
    else
    {
        labels = semantic_map;
    }
    cv::Mat   colored(labels.size(), frame.type());
    const int channels = frame.channels();
    cv::parallel_for_(
        cv::Range(0, labels.rows),
        [&](const cv::Range& rows)
        {
            for (int y = rows.start; y < rows.end; ++y)
            {
                auto* dst = colored.ptr(y);
                for (int x = 0; x < labels.cols; ++x, dst += channels)
                {
                    const int  id    = labels.depth() == CV_8U ? labels.ptr<unsigned char>(y)[x]
                                                               : labels.ptr<int>(y)[x];
                    const auto color = ClassColor(id);
                    for (int c = 0; c < 3; ++c)
                    {
                        dst[c] = static_cast<unsigned char>(color[c]);
                    }
                    if (channels == 4)
                    {
                        dst[3] = 255;
                    }
                }
            }
        }
    );
    cv::Mat overlay;
    if (colored.size() == frame.size())
    {
        overlay = colored;
    }
    else
    {
        cv::resize(colored, overlay, frame.size(), 0, 0, cv::INTER_NEAREST);
    }
    cv::addWeighted(frame, 1.0 - alpha, overlay, alpha, 0.0, frame);
}


void DrawDepth(cv::Mat& frame, const cv::Mat& depth_map, float alpha)
{
    if (depth_map.empty())
    {
        return;
    }
    cv::Mat resized_depth;
    cv::resize(depth_map, resized_depth, frame.size(), 0.0, 0.0, cv::INTER_LINEAR);

    cv::Mat valid_mask = resized_depth > 0.0f;
    double  minimum    = 0.0;
    double  maximum    = 0.0;
    cv::minMaxLoc(resized_depth, &minimum, &maximum, nullptr, nullptr, valid_mask);
    if (maximum <= minimum)
    {
        return;
    }

    cv::Mat normalized;
    resized_depth.convertTo(
        normalized,
        CV_8U,
        -255.0 / (maximum - minimum),
        maximum * 255.0 / (maximum - minimum)
    );
    cv::Mat colored;
    cv::applyColorMap(normalized, colored, cv::COLORMAP_TURBO);
    colored.setTo(cv::Scalar::all(0), ~valid_mask);
    const cv::Mat formatted_colors = MatchFrameFormat(colored, frame);
    cv::addWeighted(frame, 1.0 - alpha, formatted_colors, alpha, 0.0, frame);

    char range_text[96]{};
    std::snprintf(range_text, sizeof(range_text), "Depth %.2f - %.2f", minimum, maximum);
    DrawLabel(frame, {8, 28}, {255, 255, 255}, range_text);
}


void DrawPose(
    cv::Mat&                           frame,
    const PoseEstimation&              pose,
    const RenderScale&                 scale,
    const std::vector<DetectionClass>& classes
)
{
    constexpr std::array<std::pair<int, int>, 16> kCocoSkeleton{std::pair{5, 7},
                                                                std::pair{7, 9},
                                                                std::pair{6, 8},
                                                                std::pair{8, 10},
                                                                std::pair{5, 6},
                                                                std::pair{5, 11},
                                                                std::pair{6, 12},
                                                                std::pair{11, 12},
                                                                std::pair{11, 13},
                                                                std::pair{13, 15},
                                                                std::pair{12, 14},
                                                                std::pair{14, 16},
                                                                std::pair{0, 1},
                                                                std::pair{0, 2},
                                                                std::pair{1, 3},
                                                                std::pair{2, 4}};
    constexpr float                               kMinimumKeypointScore = 0.50f;
    const cv::Scalar                              color = ClassColor(pose.detection.cls);

    if (pose.keypoints.size() == 17)
    {
        for (const auto& [from, to] : kCocoSkeleton)
        {
            if (pose.keypoints[from].score < kMinimumKeypointScore ||
                pose.keypoints[to].score < kMinimumKeypointScore)
            {
                continue;
            }
            cv::line(
                frame,
                ScalePoint(pose.keypoints[from].x, pose.keypoints[from].y, scale),
                ScalePoint(pose.keypoints[to].x, pose.keypoints[to].y, scale),
                color,
                2,
                cv::LINE_AA
            );
        }
    }
    for (const Keypoint& keypoint : pose.keypoints)
    {
        if (keypoint.score >= kMinimumKeypointScore)
        {
            cv::circle(frame, ScalePoint(keypoint.x, keypoint.y, scale), 3, color, -1, cv::LINE_AA);
        }
    }
    DrawDetection(frame, pose.detection, scale, classes);
}


void DrawObb(
    cv::Mat&                           frame,
    const OrientedDetection&           detection,
    const RenderScale&                 scale,
    const std::vector<DetectionClass>& classes
)
{
    cv::RotatedRect            box{{detection.center_x, detection.center_y},
                                   {detection.width, detection.height},
                                   detection.angle_radians * 180.0f / static_cast<float>(CV_PI)};
    std::array<cv::Point2f, 4> corners{};
    box.points(corners.data());
    std::array<cv::Point, 4> scaled{};
    for (std::size_t index = 0; index < corners.size(); ++index)
    {
        scaled[index] = ScalePoint(corners[index].x, corners[index].y, scale);
    }
    const cv::Scalar color = ClassColor(detection.cls);
    for (std::size_t index = 0; index < corners.size(); ++index)
    {
        cv::line(frame, scaled[index], scaled[(index + 1) % scaled.size()], color, 2, cv::LINE_AA);
    }

    char score[24]{};
    std::snprintf(score, sizeof(score), "%.2f", detection.score);
    std::string label = ClassName(detection.cls, classes) + ' ' + score;
    if (detection.track_id >= 0)
    {
        label += "  ID " + std::to_string(detection.track_id);
    }
    DrawLabel(frame, scaled[0], color, label);
}


void DrawClassification(
    cv::Mat&                           frame,
    const VisionResult&                result,
    const std::vector<DetectionClass>& classes
)
{
    int y = 32;
    for (const ClassificationScore& classification : result.classifications)
    {
        char score[24]{};
        std::snprintf(score, sizeof(score), "%.2f", classification.score);
        const std::string label = ClassName(classification.cls, classes) + ' ' + score;
        DrawLabel(frame, {10, y}, ClassColor(classification.cls), label);
        y += 32;
    }
}


void DrawTrackPaths(cv::Mat& frame, const std::vector<TrackPath>& paths, const RenderScale& scale)
{
    for (const TrackPath& path : paths)
    {
        for (std::size_t index = 1; index < path.points.size(); ++index)
        {
            cv::line(
                frame,
                ScalePoint(path.points[index - 1].x, path.points[index - 1].y, scale),
                ScalePoint(path.points[index].x, path.points[index].y, scale),
                ClassColor(path.track_id),
                2,
                cv::LINE_AA
            );
        }
    }
}

}


void DrawOverlay(
    cv::Mat&                           frame,
    const VisionResult&                result,
    int                                input_width,
    int                                input_height,
    const std::vector<DetectionClass>& detection_classes,
    float                              mask_alpha
)
{
    if (frame.empty() || input_width <= 0 || input_height <= 0)
    {
        return;
    }
    const RenderScale scale{static_cast<float>(frame.cols) / static_cast<float>(input_width),
                            static_cast<float>(frame.rows) / static_cast<float>(input_height)};

    switch (result.task)
    {
        case VisionTask::Detection:
            for (const Detection& detection : result.detections)
            {
                DrawDetection(frame, detection, scale, detection_classes);
            }
            break;
        case VisionTask::InstanceSegmentation:
            DrawSegmentation(frame, result, scale, detection_classes, mask_alpha);
            break;
        case VisionTask::SemanticSegmentation:
            DrawSemantic(frame, result.semantic_map, mask_alpha);
            break;
        case VisionTask::DepthEstimation:
            DrawDepth(frame, result.depth_map, mask_alpha);
            break;
        case VisionTask::Classification:
            DrawClassification(frame, result, detection_classes);
            break;
        case VisionTask::PoseEstimation:
            for (const PoseEstimation& pose : result.poses)
            {
                DrawPose(frame, pose, scale, detection_classes);
            }
            break;
        case VisionTask::OrientedDetection:
            for (const OrientedDetection& detection : result.oriented_detections)
            {
                DrawObb(frame, detection, scale, detection_classes);
            }
            break;
    }
    DrawTrackPaths(frame, result.track_paths, scale);
}

}
