// ============================================================================
//  CaptureSource.hpp
//  Контракт источника.
// ============================================================================

#pragma once

#include "core/Types.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <utility>

namespace yolo_nexus
{

enum class CaptureSourceKind
{
    Monitor,
    Window,
    Camera
};

struct CaptureSourceDescriptor
{
    CaptureSourceKind kind = CaptureSourceKind::Monitor;
    std::string       id;
    std::string       name;
};

struct CaptureOptions
{
    int  target_fps            = 0;
    int  output_width          = 0;
    int  output_height         = 0;
    bool preserve_aspect_ratio = false;
};

struct CaptureObservation
{
    std::uint64_t source_frames  = 0;
    std::uint64_t dropped_frames = 0;
};

class ICaptureSource
{
public:
    virtual ~ICaptureSource() = default;

    virtual void Configure(const CaptureOptions& options)
    {
        interval_ = options.target_fps > 0
                        ? std::chrono::microseconds(1'000'000 / options.target_fps)
                        : std::chrono::microseconds{};
    }
    virtual void Init(const CaptureSourceDescriptor& descriptor) = 0;
    virtual bool Acquire(FramePacket& frame)                     = 0;
    virtual float GetCaptureLatencyMs() const                    = 0;
    CaptureObservation TakeObservation()
    {
        return std::exchange(observation_, {});
    }

protected:
    bool ShouldCapture(std::chrono::steady_clock::time_point timestamp)
    {
        if (interval_.count() != 0 && timestamp + interval_ / 8 < next_capture_)
        {
            ++observation_.dropped_frames;
            return false;
        }
        // Допуск по фазе не даёт потерять каждый второй кадр,
        // когда частоты источника и ограничения почти совпадают.
        if (interval_.count() != 0)
        {
            next_capture_ = (std::max)(next_capture_, timestamp - interval_ / 8) + interval_;
        }
        return true;
    }

    CaptureObservation observation_;

private:
    std::chrono::microseconds             interval_{};
    std::chrono::steady_clock::time_point next_capture_{};
};

}
