// ============================================================================
//  CameraCapture.cpp
//  Камера OpenCV.
// ============================================================================

#include "core/capture/CameraCapture.hpp"

#define WIN32_LEAN_AND_MEAN
#include "core/capture/SourceCatalog.hpp"

#include <chrono>
#include <stdexcept>
#include <thread>

#include <objbase.h>
#include <windows.h>

namespace yolo_nexus
{

CameraCapture::~CameraCapture()
{
    capture_.release();
    if (com_initialized_)
    {
        CoUninitialize();
    }
}


void CameraCapture::Init(const CaptureSourceDescriptor& descriptor)
{
    constexpr char prefix[] = "camera:";
    if (descriptor.id.rfind(prefix, 0) != 0)
    {
        throw std::invalid_argument("Invalid camera source identifier: " + descriptor.id);
    }
    if (!com_initialized_)
    {
        const HRESULT result =
            CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        if (FAILED(result) && result != RPC_E_CHANGED_MODE)
        {
            throw std::runtime_error("Cannot initialize COM for camera capture.");
        }
        com_initialized_ = SUCCEEDED(result);
    }

    const int index = ResolveCameraIndex(descriptor);
    capture_.release();
    if (!capture_.open(index, cv::CAP_DSHOW))
    {
        capture_.release();
    }
    if (!capture_.isOpened() && !capture_.open(index, cv::CAP_MSMF))
    {
        throw std::runtime_error("Cannot open camera: " + descriptor.name);
    }
    capture_.set(cv::CAP_PROP_BUFFERSIZE, 1.0);
}


bool CameraCapture::Acquire(FramePacket& frame)
{
    const auto start = std::chrono::steady_clock::now();
    cv::Mat    image;
    if (!capture_.read(image) || image.empty())
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
        return false;
    }

    // Успешное чтение OpenCV потребляет один сэмпл камеры.
    // Общей метки QPC для разных backend нет, используем время получения.
    const auto received = std::chrono::steady_clock::now();
    ++observation_.source_frames;
    if (!ShouldCapture(received))
    {
        return false;
    }
    frame.bgr        = std::move(image);
    frame.capture_ts = received;
    latency_ms_ =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
    return true;
}


float CameraCapture::GetCaptureLatencyMs() const
{
    return latency_ms_;
}

}
