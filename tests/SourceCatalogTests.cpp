// ============================================================================
//  SourceCatalogTests.cpp
//  Проверка захвата.
// ============================================================================

#include "core/capture/ScreenCapture.hpp"
#include "core/capture/SourceCatalog.hpp"
#include "core/capture/WindowCapture.hpp"
#include "core/display/PreviewWindow.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace
{

void CheckCaptureGeometry()
{
    using yolo_nexus::DesktopCaptureSize;
    if (DesktopCaptureSize({1920, 1080}, {120, 640, 640, true}) != cv::Size(640, 360) ||
        DesktopCaptureSize({1080, 1920}, {120, 640, 640, true}) != cv::Size(360, 640) ||
        DesktopCaptureSize({320, 180}, {120, 640, 640, true}) != cv::Size(320, 180) ||
        DesktopCaptureSize({1920, 1080}, {120, 320, 240}) != cv::Size(320, 240))
    {
        throw std::runtime_error("Incorrect desktop capture dimensions.");
    }
    struct Case
    {
        DXGI_MODE_ROTATION rotation;
        cv::Point2f        top_left;
        cv::Point2f        top_right;
        cv::Point2f        bottom_left;
    };
    for (const auto& item : {Case{DXGI_MODE_ROTATION_IDENTITY, {0, 0}, {1, 0}, {0, 1}},
                             Case{DXGI_MODE_ROTATION_ROTATE90, {0, 1}, {0, 0}, {1, 1}},
                             Case{DXGI_MODE_ROTATION_ROTATE180, {1, 1}, {0, 1}, {1, 0}},
                             Case{DXGI_MODE_ROTATION_ROTATE270, {1, 0}, {1, 1}, {0, 0}}})
    {
        const auto [u, v] = yolo_nexus::DesktopTextureTransform(item.rotation);
        const auto sample = [&](float x, float y)
        {
            return cv::Point2f{u[0] * x + u[1] * y + u[2], v[0] * x + v[1] * y + v[2]};
        };
        if (sample(0, 0) != item.top_left || sample(1, 0) != item.top_right ||
            sample(0, 1) != item.bottom_left)
        {
            throw std::runtime_error("Incorrect desktop rotation.");
        }
    }
}

}


int main()
{
    try
    {
        CheckCaptureGeometry();
        const auto                                 sources = yolo_nexus::EnumerateCaptureSources();
        bool                                       has_monitor = false;
        const yolo_nexus::CaptureSourceDescriptor* monitor     = nullptr;
        for (const auto& source : sources)
        {
            if (source.id.empty() || source.name.empty())
            {
                throw std::runtime_error("Capture catalog returned an incomplete descriptor");
            }
            has_monitor = has_monitor || source.kind == yolo_nexus::CaptureSourceKind::Monitor;
            if (monitor == nullptr && source.kind == yolo_nexus::CaptureSourceKind::Monitor)
            {
                monitor = &source;
            }
        }
        if (!has_monitor)
        {
            throw std::runtime_error("Capture catalog did not find an attached monitor");
        }

        yolo_nexus::ScreenCapture monitor_capture;
        monitor_capture.Configure({120, 320, 180});
        monitor_capture.Init(*monitor);
        yolo_nexus::FramePacket monitor_frame;
        bool                    monitor_captured = false;
        for (int attempt = 0; attempt < 10 && !monitor_captured; ++attempt)
        {
            monitor_captured = monitor_capture.Acquire(monitor_frame);
        }
        if (!monitor_captured || monitor_frame.bgr.cols != 320 || monitor_frame.bgr.rows != 180 ||
            monitor_frame.bgr.channels() != 4)
        {
            throw std::runtime_error("Scaled monitor capture did not return a valid frame");
        }

        HWND test_window = CreateWindowExW(
            0,
            L"STATIC",
            L"YoloNexusCaptureTest",
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            320,
            240,
            nullptr,
            nullptr,
            GetModuleHandleW(nullptr),
            nullptr
        );
        if (test_window == nullptr)
        {
            throw std::runtime_error("Could not create the window capture test fixture");
        }
        UpdateWindow(test_window);

        yolo_nexus::WindowCapture capture;
        const std::string         source_id =
            "window:" + std::to_string(reinterpret_cast<std::uintptr_t>(test_window));
        capture.Init({yolo_nexus::CaptureSourceKind::Window, source_id, "Capture test"});
        yolo_nexus::FramePacket frame;
        bool                    captured = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!captured && std::chrono::steady_clock::now() < deadline)
        {
            captured = capture.Acquire(frame);
        }
        DestroyWindow(test_window);
        if (!captured || frame.bgr.empty() || frame.bgr.cols <= 0 || frame.bgr.rows <= 0)
        {
            throw std::runtime_error("Window capture did not return a valid client frame");
        }

        yolo_nexus::PreviewWindow preview;
        preview.Create(160, 100, L"Preview close test");
        preview.RequestClose();
        if (preview.PumpMessages())
        {
            throw std::runtime_error("WM_CLOSE did not close the preview.");
        }

        std::cout << "Capture catalog tests passed: " << sources.size() << " sources\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Capture catalog tests failed: " << error.what() << '\n';
        return 1;
    }
}
