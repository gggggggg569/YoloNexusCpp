// ============================================================================
//  PreviewRenderer.hpp
//  Отображение результата на соответствующем кадре.
// ============================================================================

#pragma once
#include "application/RuntimeSnapshot.hpp"
#include "core/display/D3DDisplay.hpp"
#include "core/pipeline/PipelineState.hpp"

namespace yolo_nexus
{
struct PreviewFrameCache
{
    cv::Mat       overlay;
    std::uint64_t uploaded_frame     = 0;
    std::uint64_t presented_revision = 0;
};

std::wstring BuildPreviewTitle(const RuntimeSnapshot& snapshot);
bool RenderLatestFrame(
    PipelineState&                     state,
    D3DDisplay&                        display,
    int                                input_width,
    int                                input_height,
    const std::vector<DetectionClass>& detection_classes,
    float                              mask_alpha,
    PreviewFrameCache&                 cache
);
}
