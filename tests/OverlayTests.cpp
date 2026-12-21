// ============================================================================
//  OverlayTests.cpp
//  Пиксельные проверки.
// ============================================================================

#include "core/overlay/Overlay.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace yolo_nexus;

int main(int argc, char**)
{
    VisionResult instances, semantic;
    instances.task = VisionTask::InstanceSegmentation;
    semantic.task  = VisionTask::SemanticSegmentation;
    semantic.semantic_map.create(160, 160, CV_32S);
    cv::randu(semantic.semantic_map, 0, 12);
    for (int i = 0; i < 8; ++i)
    {
        cv::Mat mask = cv::Mat::zeros(640, 640, CV_8U);
        cv::circle(mask, {40 + i * 80, 320}, 45, 255, -1);
        instances.segmentations.push_back({{0, 0, 10, 10, .9f, 0}, mask});
    }
    for (int type : {CV_8UC3, CV_8UC4})
    {
        cv::Mat frame(363, 641, type, cv::Scalar::all(100));
        cv::Mat expected = frame.clone();
        for (const auto& item : instances.segmentations)
        {
            cv::Mat mask, blended;
            cv::resize(item.mask, mask, frame.size(), 0, 0, cv::INTER_NEAREST);
            cv::addWeighted(
                expected,
                .6,
                cv::Mat(frame.size(), type, cv::Scalar(56, 56, 255)),
                .4,
                0,
                blended
            );
            blended.copyTo(expected, mask);
        }
        DrawOverlay(frame, instances, 640, 640, {}, .4f);
        if (cv::norm(
                frame.rowRange(50, frame.rows),
                expected.rowRange(50, frame.rows),
                cv::NORM_INF
            ) > 1)
        {
            throw std::runtime_error("Mask alignment or blending changed");
        }
        semantic.semantic_map.setTo(0);
        semantic.semantic_map.colRange(80, 160).setTo(1);
        DrawOverlay(frame, semantic, 640, 640, {}, 1.f);
        if (frame.ptr(200)[320 * frame.channels()] != 56 ||
            frame.ptr(200)[321 * frame.channels()] != 151)
        {
            throw std::runtime_error("Semantic boundary shifted");
        }
    }
    if (argc > 1)
    {
        cv::randu(semantic.semantic_map, 0, 12);
        cv::Mat frame(720, 1280, CV_8UC4, cv::Scalar::all(100));
        for (auto* result : {&instances, &semantic})
        {
            std::vector<double> times;
            for (int i = -10; i < 100; ++i)
            {
                cv::TickMeter timer;
                timer.start();
                DrawOverlay(frame, *result, 640, 640, {}, .4f);
                timer.stop();
                if (i >= 0)
                {
                    times.push_back(timer.getTimeMilli());
                }
            }
            std::sort(times.begin(), times.end());
            std::cout << (result == &instances ? "instance" : "semantic")
                      << " median_ms=" << times[50] << " p95_ms=" << times[94] << '\n';
        }
    }
}
