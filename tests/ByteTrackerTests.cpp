// ============================================================================
//  ByteTrackerTests.cpp
//  Проверка трекера.
// ============================================================================

#include "core/tracking/ByteTracker.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace
{

yolo_nexus::Detection MakeDetection(float x, float score, int class_id = 0)
{
    return {x, 10.0f, x + 20.0f, 30.0f, score, class_id, std::chrono::steady_clock::now(), -1};
}


void Require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

}


int main()
{
    try
    {
        yolo_nexus::ByteTracker tracker({0.5f, 0.1f, 0.3f, 1, 3});

        yolo_nexus::VisionResult first;
        first.task = yolo_nexus::VisionTask::Detection;
        first.detections.push_back(MakeDetection(10.0f, 0.9f));
        tracker.Update(first);
        const int first_id = first.detections[0].track_id;
        Require(first_id > 0, "A new high-confidence detection needs an ID.");

        yolo_nexus::VisionResult second;
        second.task = yolo_nexus::VisionTask::Detection;
        second.detections.push_back(MakeDetection(12.0f, 0.2f));
        tracker.Update(second);
        Require(
            second.detections[0].track_id == first_id,
            "A low-confidence continuation must keep the track ID."
        );

        yolo_nexus::VisionResult third;
        third.task = yolo_nexus::VisionTask::Detection;
        third.detections.push_back(MakeDetection(14.0f, 0.9f, 1));
        tracker.Update(third);
        Require(
            third.detections[0].track_id != first_id,
            "Different classes must not share a track ID."
        );

        yolo_nexus::VisionResult empty;
        empty.task = yolo_nexus::VisionTask::Detection;
        tracker.Update(empty);
        tracker.Update(empty);

        yolo_nexus::VisionResult after_loss;
        after_loss.task = yolo_nexus::VisionTask::Detection;
        after_loss.detections.push_back(MakeDetection(12.0f, 0.9f));
        tracker.Update(after_loss);
        Require(
            after_loss.detections[0].track_id != first_id,
            "An expired track must not be resurrected."
        );
        Require(
            !after_loss.track_paths.empty() && after_loss.track_paths[0].points.size() <= 3,
            "Track history must remain bounded."
        );

        yolo_nexus::ByteTracker moving_tracker({0.5f, 0.1f, 0.3f, 10, 1});
        int                     moving_id = -1;
        for (int frame = 0; frame < 25; ++frame)
        {
            yolo_nexus::VisionResult moving;
            moving.detections.push_back(MakeDetection(3.0f * frame, 0.9f));
            moving_tracker.Update(moving);
            if (frame == 0)
            {
                moving_id = moving.detections[0].track_id;
            }
            Require(
                moving.detections[0].track_id == moving_id,
                "Constant motion should maintain the track."
            );
        }
        for (int missed = 0; missed < 7; ++missed)
        {
            moving_tracker.Update(empty);
        }
        yolo_nexus::VisionResult reappeared;
        reappeared.detections.push_back(MakeDetection(3.0f * 32, 0.9f));
        moving_tracker.Update(reappeared);
        Require(
            reappeared.detections[0].track_id == moving_id,
            "Prediction must use observed per-frame motion across a gap."
        );

        std::cout << "byte tracker tests passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
