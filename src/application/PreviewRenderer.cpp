// ============================================================================
//  PreviewRenderer.cpp
//  Отображение результата на соответствующем кадре.
// ============================================================================

#include "application/PreviewRenderer.hpp"

#include "core/overlay/Overlay.hpp"

#include <iomanip>
#include <sstream>

namespace yolo_nexus
{
std::wstring BuildPreviewTitle(const RuntimeSnapshot& snapshot)
{
    std::wostringstream title;
    title << std::fixed << std::setprecision(1) << L"Yolo Nexus | Draw " << snapshot.draw_fps
          << L" FPS" << L" | AI " << snapshot.inference_fps << L" FPS" << L" | Unique "
          << snapshot.unique_inference_fps << L" FPS" << L" | Capture " << snapshot.capture_fps
          << L" FPS" << L" | Cap Lat " << snapshot.capture_latency_ms << L" ms" << L" | Model "
          << snapshot.inference_latency_ms << L" ms" << L" | Last preview "
          << snapshot.preview_latency_ms << L" ms";
    return title.str();
}


bool RenderLatestFrame(
    PipelineState&                     state,
    D3DDisplay&                        display,
    int                                input_width,
    int                                input_height,
    const std::vector<DetectionClass>& detection_classes,
    float                              mask_alpha,
    PreviewFrameCache&                 cache
)
{
    std::optional<FramePacket>          frame;
    std::shared_ptr<const VisionResult> result;
    std::uint64_t                       result_revision = 0;

    {
        std::lock_guard lock(state.result_mutex);
        result          = state.latest_result;
        result_revision = state.result_revision;
        if (result)
        {
            frame = state.latest_result_frame;
        }
    }
    if (!frame)
    {
        std::lock_guard lock(state.frame_mutex);
        frame = state.latest_frame;
    }

    if (!frame || frame->bgr.empty())
    {
        return false;
    }

    const int window_width  = display.GetWinW();
    const int window_height = display.GetWinH();
    if (window_width <= 0 || window_height <= 0)
    {
        return false;
    }

    const bool presents_new_result =
        result_revision != 0 && result_revision != cache.presented_revision;
    if (frame->frame_id != cache.uploaded_frame || presents_new_result)
    {
        const bool has_overlay =
            result && (!result->detections.empty() || !result->segmentations.empty() ||
                       !result->poses.empty() || !result->oriented_detections.empty() ||
                       !result->classifications.empty() || !result->track_paths.empty() ||
                       !result->semantic_map.empty() || !result->depth_map.empty());
        if (has_overlay)
        {
            frame->bgr.copyTo(cache.overlay);
            DrawOverlay(
                cache.overlay,
                *result,
                input_width,
                input_height,
                detection_classes,
                mask_alpha
            );
            display.UpdateTexture(cache.overlay);
        }
        else
        {
            display.UpdateTexture(frame->bgr);
        }
        cache.uploaded_frame = frame->frame_id;
    }

    if (!display.PresentFrame())
    {
        return false;
    }
    cache.presented_revision = result_revision;
    if (presents_new_result && result)
    {
        const auto  present_time = std::chrono::steady_clock::now();
        const float e2e_latency_ms =
            std::chrono::duration<float, std::milli>(present_time - result->capture_ts).count();
        state.preview_latency_ms.store(e2e_latency_ms);
        state.preview_latency_sum_ms += e2e_latency_ms;
        ++state.preview_latency_sample_count;
        state.average_preview_latency_ms.store(
            static_cast<float>(
                state.preview_latency_sum_ms /
                static_cast<double>(state.preview_latency_sample_count)
            )
        );
    }
    return true;
}

}
