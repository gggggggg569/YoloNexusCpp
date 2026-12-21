// ============================================================================
//  CameraCapture.hpp
//  Камера OpenCV.
// ============================================================================

#pragma once

#include "core/capture/CaptureSource.hpp"

#include <opencv2/videoio.hpp>

namespace yolo_nexus
{

class CameraCapture final : public ICaptureSource
{
public:
    ~CameraCapture() override;

    void Init(const CaptureSourceDescriptor& descriptor) override;
    bool Acquire(FramePacket& frame) override;
    float GetCaptureLatencyMs() const override;

private:
    bool             com_initialized_ = false;
    cv::VideoCapture capture_;
    float            latency_ms_ = 0.0f;
};

}
