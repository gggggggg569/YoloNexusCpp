#include "byte_tracker.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace yolo_nexus {
namespace {

cv::Point2f Center(const cv::Rect2f& box) {
    return {
        box.x + box.width * 0.5f,
        box.y + box.height * 0.5f};
}

float IntersectionOverUnion(
    const cv::Rect2f& left,
    const cv::Rect2f& right) {
    const cv::Rect2f intersection = left & right;
    const float intersection_area = intersection.area();
    const float union_area = left.area() + right.area() - intersection_area;
    return union_area > 0.0f ? intersection_area / union_area : 0.0f;
}

cv::Rect2f Bounds(const OrientedDetection& detection) {
    const cv::RotatedRect box{
        {detection.center_x, detection.center_y},
        {detection.width, detection.height},
        detection.angle_radians * 180.0f / static_cast<float>(CV_PI)};
    return box.boundingRect2f();
}

}

ByteTracker::ByteTracker(ByteTrackerSettings settings)
    : settings_(settings) {
    if (settings_.low_confidence_threshold < 0.0f ||
        settings_.high_confidence_threshold > 1.0f ||
        settings_.low_confidence_threshold >=
            settings_.high_confidence_threshold ||
        settings_.match_iou_threshold <= 0.0f ||
        settings_.match_iou_threshold > 1.0f ||
        settings_.maximum_lost_frames < 0 ||
        settings_.maximum_history_points < 1) {
        throw std::invalid_argument("Invalid ByteTrack settings.");
    }
}

void ByteTracker::Update(VisionResult& result) {
    std::vector<Observation> observations = CollectObservations(result);
    std::vector<std::size_t> high_confidence;
    std::vector<std::size_t> low_confidence;
    for (std::size_t index = 0; index < observations.size(); ++index) {
        if (observations[index].score >=
            settings_.high_confidence_threshold) {
            high_confidence.push_back(index);
        } else if (observations[index].score >=
                   settings_.low_confidence_threshold) {
            low_confidence.push_back(index);
        }
    }

    std::vector<std::size_t> active_tracks(tracks_.size());
    for (std::size_t index = 0; index < tracks_.size(); ++index) {
        active_tracks[index] = index;
        tracks_[index].box.x += tracks_[index].velocity.x;
        tracks_[index].box.y += tracks_[index].velocity.y;
    }

    std::vector<bool> matched_tracks(tracks_.size(), false);
    std::vector<bool> matched_observations(observations.size(), false);
    const auto apply_matches = [&] (const std::vector<Match>& matches) {
        for (const Match& match : matches) {
            matched_tracks[match.track] = true;
            matched_observations[match.observation] = true;
            UpdateTrack(
                tracks_[match.track],
                observations[match.observation]);
        }
    };

    apply_matches(Associate(
        observations,
        active_tracks,
        high_confidence,
        settings_.match_iou_threshold));

    std::vector<std::size_t> unmatched_tracks;
    unmatched_tracks.reserve(tracks_.size());
    for (std::size_t index = 0; index < tracks_.size(); ++index) {
        if (!matched_tracks[index]) {
            unmatched_tracks.push_back(index);
        }
    }
    apply_matches(Associate(
        observations,
        unmatched_tracks,
        low_confidence,
        settings_.match_iou_threshold * 0.5f));

    for (std::size_t index = 0; index < tracks_.size(); ++index) {
        if (!matched_tracks[index]) {
            ++tracks_[index].lost_frames;
        }
    }

    for (std::size_t observation_index : high_confidence) {
        if (matched_observations[observation_index]) {
            continue;
        }
        Observation& observation = observations[observation_index];
        Track track;
        track.id = next_track_id_++;
        track.cls = observation.cls;
        track.box = observation.box;
        track.history.push_back(Center(observation.box));
        *observation.track_id = track.id;
        tracks_.push_back(std::move(track));
    }

    std::erase_if(tracks_, [this](const Track& track) {
        return track.lost_frames > settings_.maximum_lost_frames;
    });
    PublishPaths(result);
}

void ByteTracker::Reset() {
    tracks_.clear();
    next_track_id_ = 1;
}

std::vector<ByteTracker::Observation> ByteTracker::CollectObservations(
    VisionResult& result) const {
    std::vector<Observation> observations;
    switch (result.task) {
        case VisionTask::Detection:
            observations.reserve(result.detections.size());
            for (Detection& detection : result.detections) {
                observations.push_back({
                    {detection.x1,
                     detection.y1,
                     detection.x2 - detection.x1,
                     detection.y2 - detection.y1},
                    detection.score,
                    detection.cls,
                    &detection.track_id});
            }
            break;
        case VisionTask::InstanceSegmentation:
            observations.reserve(result.segmentations.size());
            for (InstanceSegmentation& segmentation :
                 result.segmentations) {
                Detection& detection = segmentation.detection;
                observations.push_back({
                    {detection.x1,
                     detection.y1,
                     detection.x2 - detection.x1,
                     detection.y2 - detection.y1},
                    detection.score,
                    detection.cls,
                    &detection.track_id});
            }
            break;
        case VisionTask::PoseEstimation:
            observations.reserve(result.poses.size());
            for (PoseEstimation& pose : result.poses) {
                Detection& detection = pose.detection;
                observations.push_back({
                    {detection.x1,
                     detection.y1,
                     detection.x2 - detection.x1,
                     detection.y2 - detection.y1},
                    detection.score,
                    detection.cls,
                    &detection.track_id});
            }
            break;
        case VisionTask::OrientedDetection:
            observations.reserve(result.oriented_detections.size());
            for (OrientedDetection& detection :
                 result.oriented_detections) {
                observations.push_back({
                    Bounds(detection),
                    detection.score,
                    detection.cls,
                    &detection.track_id});
            }
            break;
        default:
            break;
    }
    return observations;
}

std::vector<ByteTracker::Match> ByteTracker::Associate(
    const std::vector<Observation>& observations,
    const std::vector<std::size_t>& track_indices,
    const std::vector<std::size_t>& observation_indices,
    float minimum_iou) const {
    std::vector<Match> candidates;
    for (std::size_t track_index : track_indices) {
        for (std::size_t observation_index : observation_indices) {
            const Observation& observation = observations[observation_index];
            if (tracks_[track_index].cls != observation.cls) {
                continue;
            }
            const float iou = IntersectionOverUnion(
                tracks_[track_index].box,
                observation.box);
            if (iou >= minimum_iou) {
                candidates.push_back({track_index, observation_index, iou});
            }
        }
    }
    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const Match& left, const Match& right) {
            return left.iou > right.iou;
        });

    std::vector<bool> used_tracks(tracks_.size(), false);
    std::vector<bool> used_observations(observations.size(), false);
    std::vector<Match> matches;
    for (const Match& candidate : candidates) {
        if (used_tracks[candidate.track] ||
            used_observations[candidate.observation]) {
            continue;
        }
        used_tracks[candidate.track] = true;
        used_observations[candidate.observation] = true;
        matches.push_back(candidate);
    }
    return matches;
}

void ByteTracker::UpdateTrack(Track& track, Observation& observation) {
    const cv::Point2f previous_center = Center(track.box);
    const cv::Point2f current_center = Center(observation.box);
    constexpr float kVelocitySmoothing = 0.70f;
    const cv::Point2f measured_velocity = current_center - previous_center;
    track.velocity = track.velocity * kVelocitySmoothing +
        measured_velocity * (1.0f - kVelocitySmoothing);
    track.box = observation.box;
    track.lost_frames = 0;
    track.history.push_back(current_center);
    while (static_cast<int>(track.history.size()) >
           settings_.maximum_history_points) {
        track.history.pop_front();
    }
    *observation.track_id = track.id;
}

void ByteTracker::PublishPaths(VisionResult& result) const {
    result.track_paths.clear();
    result.track_paths.reserve(tracks_.size());
    for (const Track& track : tracks_) {
        if (track.lost_frames != 0) {
            continue;
        }
        result.track_paths.push_back({
            track.id,
            std::vector<cv::Point2f>(
                track.history.begin(),
                track.history.end())});
    }
}

}
