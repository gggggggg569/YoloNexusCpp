// ============================================================================
//  CaptureRateTests.cpp
//  Доставка и частота.
// ============================================================================

#include "application/RuntimeController.hpp"
#include "core/capture/SourceCatalog.hpp"
#include "core/display/D3DDisplay.hpp"

#include <algorithm>
#include <atomic>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

using namespace yolo_nexus;
using namespace std::chrono_literals;

namespace
{

void Require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}


class Producer
{
public:
    Producer()
    {
        std::promise<HWND> ready;
        auto               window = ready.get_future();
        worker_                   = std::jthread(
            [this, ready = std::move(ready)](std::stop_token stop) mutable
            {
                const auto hwnd = CreateWindowExW(
                    WS_EX_TOPMOST | WS_EX_NOACTIVATE,
                    L"STATIC",
                    L"Capture rate fixture",
                    WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                    24,
                    24,
                    520,
                    380,
                    nullptr,
                    nullptr,
                    GetModuleHandleW(nullptr),
                    nullptr
                );
                if (!hwnd)
                {
                    ready.set_exception(
                        std::make_exception_ptr(std::runtime_error("No test window"))
                    );
                    return;
                }
                try
                {
                    D3DDisplay display;
                    RECT       bounds{};
                    GetClientRect(hwnd, &bounds);
                    display.Init(hwnd, bounds.right, bounds.bottom);
                    cv::Mat pixels(bounds.bottom, bounds.right, CV_8UC4);
                    ready.set_value(hwnd);
                    const std::unique_ptr<void, decltype(&CloseHandle)> timer(
                        CreateWaitableTimerExW(
                            nullptr,
                            nullptr,
                            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                            TIMER_MODIFY_STATE | SYNCHRONIZE
                        ),
                        CloseHandle
                    );
                    unsigned sequence = 0;
                    while (!stop.stop_requested())
                    {
                        MSG message{};
                        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE))
                        {
                            DispatchMessageW(&message);
                        }
                        const auto tick = std::chrono::steady_clock::now();
                        if (moving_.load() || sequence == 0)
                        {
                            ++sequence;
                            pixels.setTo(
                                cv::Scalar(sequence & 255, (sequence >> 2) & 255, 128, 255)
                            );
                            display.UpdateTexture(pixels);
                            display.PresentFrame();
                        }
                        const auto remaining = tick + 4ms - std::chrono::steady_clock::now();
                        if (remaining > 0ms)
                        {
                            LARGE_INTEGER due{};
                            due.QuadPart =
                                -std::chrono::ceil<
                                     std::chrono::duration<long long, std::ratio<1, 10'000'000>>>(
                                     remaining
                                )
                                     .count();
                            if (timer &&
                                SetWaitableTimer(timer.get(), &due, 0, nullptr, nullptr, FALSE))
                            {
                                WaitForSingleObject(timer.get(), INFINITE);
                            }
                            else
                            {
                                std::this_thread::sleep_until(tick + 4ms);
                            }
                        }
                    }
                }
                catch (...)
                {
                    try
                    {
                        ready.set_exception(std::current_exception());
                    }
                    catch (const std::future_error&)
                    {
                    }
                }
                DestroyWindow(hwnd);
            }
        );
        window_ = window.get();
    }

    HWND Window() const
    {
        return window_;
    }
    void Freeze()
    {
        moving_.store(false);
    }
    void Resume()
    {
        moving_.store(true);
    }

private:
    std::atomic_bool moving_{true};
    HWND             window_ = nullptr;
    std::jthread     worker_;
};

void CheckFrameDelivery()
{
    PipelineState state;
    auto          publish = [&](std::uint64_t id)
    {
        {
            std::lock_guard lock(state.frame_mutex);
            state.latest_frame           = FramePacket{};
            state.latest_frame->frame_id = id;
        }
        state.frame_condition.notify_one();
    };

    publish(1);
    Require(state.WaitForFrameAfter(0)->frame_id == 1, "First frame was not delivered");
    auto next = std::async(
        std::launch::async,
        [&]
        {
            return state.WaitForFrameAfter(1);
        }
    );
    const auto duplicate = next.wait_for(25ms);
    publish(2);
    Require(duplicate == std::future_status::timeout, "A consumed frame was delivered twice");
    Require(next.get()->frame_id == 2, "New frame was not delivered");
    publish(3);
    publish(4);
    Require(state.WaitForFrameAfter(2)->frame_id == 4, "Latest frame replaced by a queued frame");
    for (const int type : {CV_8UC3, CV_8UC4})
    {
        cv::Mat    backing(17, 25, type, cv::Scalar::all(7));
        const auto roi  = backing(cv::Rect(2, 1, 21, 15));
        auto       copy = roi.clone();
        Require(SamePixels(roi, copy), "Row padding was compared");
        copy.ptr(14)[20 * copy.channels()]++;
        Require(!SamePixels(roi, copy), "Single pixel update ignored");
        Require(!SamePixels(roi, backing), "Resize ignored");
    }
    auto stopped = std::async(
        std::launch::async,
        [&]
        {
            return state.WaitForFrameAfter(4);
        }
    );
    state.RequestStop();
    Require(!stopped.get(), "Stopping did not wake the waiting inference worker");
}


RuntimeSnapshot Read(RuntimeController& runtime)
{
    auto snapshot = runtime.GetSnapshot();
    if (snapshot.status == RuntimeStatus::Error)
    {
        throw std::runtime_error(snapshot.status_text);
    }
    return snapshot;
}


void CheckRuntime(
    const wchar_t* model,
    int            draw_fps,
    bool           monitor,
    int            target,
    int            input_size,
    bool           measure,
    bool           full_preview
)
{
    Producer    source;
    AppSettings settings;
    settings.model_path  = model;
    settings.input_width = settings.input_height = input_size;
    settings.draw_fps                            = draw_fps;
    settings.inference_fps                       = target;
    settings.preview_width                       = full_preview ? 1280 : 420;
    settings.preview_height                      = full_preview ? 720 : 240;
    settings.use_model_classes                   = true;
    settings.source_kind                         = CaptureSourceKind::Window;
    settings.source_id =
        "window:" + std::to_string(reinterpret_cast<std::uintptr_t>(source.Window()));
    if (monitor)
    {
        const auto sources = EnumerateCaptureSources();
        const auto display = std::find_if(
            sources.begin(),
            sources.end(),
            [](const auto& item)
            {
                return item.kind == CaptureSourceKind::Monitor;
            }
        );
        Require(display != sources.end(), "No monitor");
        settings.source_kind = display->kind;
        settings.source_id   = display->id;
    }

    RuntimeController runtime;
    runtime.Start(settings, "Capture rate test");
    if (measure)
    {
        std::this_thread::sleep_for(4s);
        for (int sample = 0; sample < 5; ++sample)
        {
            std::this_thread::sleep_for(1050ms);
            const auto m = Read(runtime);
            std::cout << target << ',' << m.draw_fps << ',' << m.capture_fps << ','
                      << m.inference_fps << ',' << m.capture_latency_ms << ','
                      << m.inference_latency_ms << ',' << m.detection_latency_ms << ','
                      << m.source_fps << ',' << m.unique_inference_fps << ',' << m.duplicate_frames
                      << ',' << m.dropped_frames << ',' << m.preprocessing_latency_ms << ','
                      << m.frame_age_ms << ',' << m.average_preview_latency_ms << ','
                      << m.average_inference_latency_ms << ',' << m.average_capture_latency_ms
                      << ',' << m.average_result_ms << ',' << m.gpu_load_percent << std::endl;
            Require(
                m.capture_latency_ms >= 0 && m.frame_age_ms >= 0 && m.detection_latency_ms >= 0,
                "Frame timestamps led to a negative latency"
            );
            Require(
                m.inference_fps > 0 && m.source_fps > 0,
                "The moving source did not produce inference results"
            );
            Require(
                (target == 0 || (m.inference_fps <= target + 3 && m.capture_fps <= target + 3)) &&
                    m.unique_inference_fps == m.inference_fps,
                "An FPS limit or frame identity check failed"
            );
        }
        const auto repeats_before = Read(runtime).duplicate_frames;
        source.Freeze();
        std::this_thread::sleep_for(2500ms);
        const auto idle = Read(runtime);
        if (!monitor)
        {
            std::this_thread::sleep_for(1200ms);
            const auto still = Read(runtime);
            Require(
                still.inference_fps == 0 && still.unique_inference_fps == 0 &&
                    still.detection_latency_ms == idle.detection_latency_ms &&
                    still.preview_latency_ms == idle.preview_latency_ms &&
                    still.frame_age_ms > idle.frame_age_ms,
                "Static source triggered inference or changed latency"
            );
        }
        std::cout << "idle," << idle.source_fps << ',' << idle.capture_fps << ','
                  << idle.inference_fps << ',' << idle.unique_inference_fps << ','
                  << idle.duplicate_frames - repeats_before << ',' << idle.gpu_load_percent
                  << std::endl;
        if (!monitor)
        {
            Require(
                idle.source_fps < 3 && idle.capture_fps < 3 && idle.inference_fps == 0,
                "Static source triggered inference"
            );
            source.Resume();
            std::this_thread::sleep_for(2200ms);
            const auto resumed = Read(runtime);
            Require(
                resumed.inference_fps > 0 && resumed.inference_fps == resumed.unique_inference_fps,
                "Inference did not resume on new frames"
            );
        }
        return;
    }
    const auto      deadline = std::chrono::steady_clock::now() + 15s;
    RuntimeSnapshot moving;
    do
    {
        std::this_thread::sleep_for(100ms);
        moving = Read(runtime);
    } while ((moving.draw_fps < draw_fps * 0.8f || moving.inference_fps <= draw_fps * 1.05f ||
              moving.capture_fps <= draw_fps * 1.05f) &&
             std::chrono::steady_clock::now() < deadline);
    std::cout << (monitor ? "DXGI" : "WGC") << ": display " << moving.draw_fps << ", capture "
              << moving.capture_fps << ", inference " << moving.inference_fps << " FPS"
              << std::endl;
    Require(
        moving.draw_fps <= draw_fps + 2 && moving.draw_fps >= draw_fps * 0.8f,
        "Preview did not maintain the configured limit"
    );
    Require(
        moving.capture_fps > draw_fps * 1.05f && moving.inference_fps > draw_fps * 1.05f,
        "The source or inference did not exceed the preview FPS"
    );
    Require(moving.unique_inference_fps <= moving.inference_fps, "Invalid unique frame rate");
    Require(
        moving.inference_fps <= moving.capture_fps + 3,
        "Inference counted more frames than were delivered"
    );

    if (!monitor)
    {
        source.Freeze();
        std::this_thread::sleep_for(2500ms);
        const auto idle = Read(runtime);
        std::cout << "Static window: capture " << idle.capture_fps << ", inference "
                  << idle.inference_fps << " FPS" << std::endl;
        Require(
            idle.source_fps < 3 && idle.unique_inference_fps < 3 && idle.capture_fps < 3 &&
                idle.inference_fps == 0,
            "Static window triggered inference"
        );
    }
}

}


int wmain(int argc, wchar_t** argv)
{
    try
    {
        CheckFrameDelivery();
        if (argc > 1 && std::wstring_view(argv[1]) == L"--producer")
        {
            Producer producer;
            std::this_thread::sleep_for(30s);
        }
        else if (argc > 1)
        {
            CheckRuntime(
                argv[1],
                argc > 2 ? std::stoi(argv[2]) : 20,
                argc > 3 && std::wstring_view(argv[3]) == L"monitor",
                argc > 4 ? std::stoi(argv[4]) : 120,
                argc > 5 ? std::stoi(argv[5]) : 32,
                argc > 4,
                argc > 6 && std::wstring_view(argv[6]) == L"full"
            );
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
