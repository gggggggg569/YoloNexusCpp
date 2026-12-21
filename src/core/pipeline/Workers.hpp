// ============================================================================
//  Workers.hpp
//  Циклы обработки.
// ============================================================================

#pragma once

#include "core/capture/CaptureSource.hpp"
#include "core/inference/YoloInference.hpp"
#include "core/pipeline/PipelineState.hpp"
#include "core/tracking/ByteTracker.hpp"

namespace yolo_nexus
{

void CaptureWorker(
    PipelineState&          state,
    CaptureSourceDescriptor descriptor,
    CaptureOptions          options,
    cv::Size                packed_size
);
void InferenceWorker(
    PipelineState&      state,
    YoloInference&      inference,
    int                 target_fps,
    bool                tracking_enabled,
    ByteTrackerSettings tracker_settings
);

}
