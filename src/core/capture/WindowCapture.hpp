// ============================================================================
//  WindowCapture.hpp
//  Клиентская область WGC.
// ============================================================================

#pragma once

#include "core/capture/CaptureSource.hpp"

#include <memory>

namespace yolo_nexus
{

class WindowCapture final : public ICaptureSource
{
public:
    WindowCapture();
    ~WindowCapture() override;
    void Init(const CaptureSourceDescriptor& descriptor) override;
    bool Acquire(FramePacket& frame) override;
    float GetCaptureLatencyMs() const override;

private:
    struct Session;
    std::unique_ptr<Session> session_;
    float                    latency_ms_ = 0.0f;
};

}
