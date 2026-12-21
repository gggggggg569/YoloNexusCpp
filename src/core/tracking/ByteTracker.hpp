// ============================================================================
//  ByteTracker.hpp
//  Двухпроходное сопоставление.
// ============================================================================

#pragma once

#include "core/Types.hpp"

#include <opencv2/core/types.hpp>

#include <deque>
#include <vector>

namespace yolo_nexus
{

struct ByteTrackerSettings
{
    float high_confidence_threshold = 0.50f;
    float low_confidence_threshold  = 0.10f;
    float match_iou_threshold       = 0.30f;
    int   maximum_lost_frames       = 30;
    int   maximum_history_points    = 30;
};

class ByteTracker
{
public:
    explicit ByteTracker(ByteTrackerSettings settings = {});

    void Update(VisionResult& result);
    void Reset();

private:
    struct Observation
    {
        cv::Rect2f box;
        float      score    = 0.0f;
        int        cls      = 0;
        int*       track_id = nullptr;
    };

    struct Track
    {
        int                     id  = -1;
        int                     cls = 0;
        cv::Rect2f              box;
        cv::Point2f             velocity;
        int                     lost_frames = 0;
        std::deque<cv::Point2f> history;
    };

    struct Match
    {
        std::size_t track       = 0;
        std::size_t observation = 0;
        float       iou         = 0.0f;
    };

    std::vector<Observation> CollectObservations(VisionResult& result) const;
    std::vector<Match> Associate(
        const std::vector<Observation>& observations,
        const std::vector<std::size_t>& track_indices,
        const std::vector<std::size_t>& observation_indices,
        float                           minimum_iou
    ) const;
    void UpdateTrack(Track& track, Observation& observation);
    void PublishPaths(VisionResult& result) const;

    ByteTrackerSettings settings_;
    std::vector<Track>  tracks_;
    int                 next_track_id_ = 1;
};

}
