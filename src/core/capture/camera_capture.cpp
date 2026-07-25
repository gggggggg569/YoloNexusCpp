#include "camera_capture.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <objbase.h>

#include <chrono>
#include <stdexcept>

#include "source_catalog.h"

namespace yolo_nexus {

CameraCapture::~CameraCapture() {
    capture_.release();
    if (com_initialized_) {
        CoUninitialize();
    }
}

void CameraCapture::Init(const CaptureSourceDescriptor& descriptor) {
    constexpr char prefix[] = "camera:";
    if (descriptor.id.rfind(prefix, 0) != 0) {
        throw std::invalid_argument("Invalid camera source identifier: " + descriptor.id);
    }
    if (!com_initialized_) {
        const HRESULT result = CoInitializeEx(
            nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        if (FAILED(result) && result != RPC_E_CHANGED_MODE) {
            throw std::runtime_error("Cannot initialize COM for camera capture.");
        }
        com_initialized_ = SUCCEEDED(result);
    }

    const int index = ResolveCameraIndex(descriptor);
    capture_.release();
    if (!capture_.open(index, cv::CAP_DSHOW)) {
        capture_.release();
    }
    if (!capture_.isOpened() && !capture_.open(index, cv::CAP_MSMF)) {
        throw std::runtime_error("Cannot open camera: " + descriptor.name);
    }
    capture_.set(cv::CAP_PROP_BUFFERSIZE, 1.0);
}

bool CameraCapture::Acquire(FramePacket& frame) {
    const auto start = std::chrono::steady_clock::now();
    cv::Mat image;
    if (!capture_.read(image) || image.empty()) {
        return false;
    }

    frame.bgr = std::move(image);
    frame.capture_ts = std::chrono::steady_clock::now();
    latency_.Update(std::chrono::duration<float, std::milli>(frame.capture_ts - start).count());
    return true;
}

float CameraCapture::GetCaptureLatencyMs() const {
    return latency_.Get();
}

}
