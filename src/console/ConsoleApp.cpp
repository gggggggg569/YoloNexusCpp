// ============================================================================
//  ConsoleApp.cpp
//  Консоль и запуск.
// ============================================================================

#include "console/ConsoleApp.hpp"

#include "console/ConsoleDashboard.hpp"
#include "core/hardware/SystemInfo.hpp"
#include "core/platform/Utf8.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <iterator>
#include <thread>

#include <conio.h>

namespace yolo_nexus
{
namespace
{
std::atomic_bool stop_requested = false;

BOOL WINAPI HandleConsoleSignal(DWORD signal)
{
    if (signal == CTRL_C_EVENT || signal == CTRL_BREAK_EVENT)
    {
        stop_requested.store(true);
        return TRUE;
    }
    return FALSE;
}

}


void WaitForEnterBeforeExit(std::string_view message)
{
    const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    DWORD        mode  = 0;
    if (input == nullptr || input == INVALID_HANDLE_VALUE || GetConsoleMode(input, &mode) == FALSE)
    {
        return;
    }

    std::cout << message << '\n';
    std::cout.flush();
    while (_getch() != '\r')
    {
    }
}


namespace
{
class ConsoleCtrlCInput final
{
public:
    ConsoleCtrlCInput()
    {
        input_ = GetStdHandle(STD_INPUT_HANDLE);
        if (input_ == nullptr || input_ == INVALID_HANDLE_VALUE ||
            GetConsoleMode(input_, &original_mode_) == FALSE)
        {
            return;
        }

        active_ = SetConsoleMode(input_, original_mode_ & ~ENABLE_PROCESSED_INPUT) != FALSE;
    }

    ~ConsoleCtrlCInput()
    {
        Restore();
    }

    bool WasPressed() const
    {
        if (!active_)
        {
            return false;
        }

        DWORD pending = 0;
        while (GetNumberOfConsoleInputEvents(input_, &pending) != FALSE && pending > 0)
        {
            INPUT_RECORD records[32]{};
            const DWORD  requested = (std::min)(pending, static_cast<DWORD>(std::size(records)));
            DWORD        read      = 0;
            if (ReadConsoleInputW(input_, records, requested, &read) == FALSE)
            {
                return false;
            }

            for (DWORD index = 0; index < read; ++index)
            {
                const INPUT_RECORD& record = records[index];
                if (record.EventType != KEY_EVENT || record.Event.KeyEvent.bKeyDown == FALSE ||
                    record.Event.KeyEvent.wVirtualKeyCode != 'C')
                {
                    continue;
                }

                const DWORD control_state = record.Event.KeyEvent.dwControlKeyState;
                if ((control_state & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0)
                {
                    return true;
                }
            }
        }
        return false;
    }

    void Restore()
    {
        if (active_)
        {
            SetConsoleMode(input_, original_mode_);
            active_ = false;
        }
    }

private:
    HANDLE input_         = INVALID_HANDLE_VALUE;
    DWORD  original_mode_ = 0;
    bool   active_        = false;
};

std::string FormatCount(std::uint64_t value)
{
    std::string result = std::to_string(value);
    for (std::ptrdiff_t position = static_cast<std::ptrdiff_t>(result.size()) - 3; position > 0;
         position -= 3)
    {
        result.insert(static_cast<std::size_t>(position), 1, ' ');
    }
    return result;
}


void PrintSystemInfo(const SystemInfoSnapshot& info)
{
    std::cout << "\nSystem:\n"
              << "  CPU:  " << info.cpu_name << '\n'
              << "  GPU:  " << info.gpu_name << '\n'
              << "  RAM:  " << FormatBytes(info.total_memory_bytes) << '\n'
              << "  VRAM: " << FormatBytes(info.dedicated_video_memory_bytes) << '\n'
              << "  CPU cores: " << info.physical_core_count << " physical / "
              << info.logical_core_count << " logical\n";
}


void PrintConfiguration(const AppSettings& settings, const CaptureSourceDescriptor& source)
{
    std::cout << "\nLaunch configuration:\n"
              << "  Model: " << PathToUtf8(settings.model_path) << '\n'
              << "  Preferred backend: DirectML\n"
              << "  Input resolution: " << settings.input_width << 'x' << settings.input_height
              << '\n'
              << "  Output resolution: " << settings.preview_width << 'x' << settings.preview_height
              << '\n'
              << "  FPS: capture="
              << (settings.inference_fps == 0 ? "source updates"
                                              : std::to_string(settings.inference_fps))
              << ", draw=" << (settings.draw_fps ? std::to_string(settings.draw_fps) : "unlimited")
              << ", inference="
              << (settings.inference_fps == 0 ? "unlimited"
                                              : std::to_string(settings.inference_fps))
              << '\n'
              << "  Tracking: " << (settings.tracking_enabled ? "ByteTrack" : "disabled") << '\n'
              << "  Confidence / NMS: " << settings.confidence_threshold << " / "
              << settings.nms_threshold << '\n'
              << "  Classes: ";
    if (settings.use_model_classes)
    {
        std::cout << "full (names from model)";
    }
    for (std::size_t index = 0; index < settings.detection_classes.size(); ++index)
    {
        if (index != 0)
        {
            std::cout << ", ";
        }
        const auto& detection_class = settings.detection_classes[index];
        std::cout << detection_class.id << ':' << detection_class.name;
    }
    std::cout << "\n  Source: " << FormatSourceName(source) << '\n';
}


}


bool ConsoleStopRequested()
{
    return stop_requested.load();
}


void InitializeConsole()
{
    stop_requested.store(false);
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    SetConsoleCtrlHandler(HandleConsoleSignal, TRUE);
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
}


void PrintLaunchSummary(
    const std::filesystem::path&   config_path,
    const AppSettings&             settings,
    const CaptureSourceDescriptor& source
)
{
    ClearConsoleScreen();
    std::cout << "Yolo Nexus Console\n"
              << "Config: " << PathToUtf8(config_path) << '\n';
    PrintSystemInfo(CollectSystemInfo());
    PrintConfiguration(settings, source);
    std::cout << "\nLoading the model and starting inference...\n"
              << "Press Ctrl+C to stop, or Right Alt to stop and keep "
                 "the console open.\n";
}


int RunConsoleSession(
    const AppSettings&             settings,
    const CaptureSourceDescriptor& source,
    RuntimeController&             runtime
)
{
    ConsoleCtrlCInput ctrl_c_input;
    runtime.Start(settings, source.name);

    ConsoleDashboard dashboard;
    std::string      previous_backend;
    bool             stopped_by_right_alt  = false;
    auto             next_dashboard_update = std::chrono::steady_clock::now();
    while (!stop_requested.load())
    {
        const RuntimeSnapshot snapshot = runtime.GetSnapshot();
        if (snapshot.status == RuntimeStatus::Running &&
            snapshot.active_backend != previous_backend)
        {
            previous_backend = snapshot.active_backend;
            std::cout << "YOLO model: " << snapshot.model_version << '\n'
                      << "Model task: " << snapshot.model_task << '\n'
                      << "Model parameters: ";
            if (snapshot.model_parameter_count == 0)
            {
                std::cout << "not specified in ONNX metadata\n";
            }
            else
            {
                std::cout << FormatCount(snapshot.model_parameter_count) << '\n';
            }
            std::cout << "Neural network is running on device: " << snapshot.active_device << " ("
                      << previous_backend << ")\n"
                      << "Tracking: "
                      << (snapshot.tracking_active ? "ByteTrack enabled" : "disabled for this task")
                      << '\n';
        }
        if (snapshot.status == RuntimeStatus::Error)
        {
            dashboard.Finish();
            runtime.Shutdown();
            ctrl_c_input.Restore();
            std::cerr << "\nRuntime error: " << snapshot.status_text << '\n';
            WaitForEnterBeforeExit("Press Enter to close the console.");
            return 1;
        }
        if (IsRuntimeFinished(snapshot.status))
        {
            break;
        }

        const auto now = std::chrono::steady_clock::now();
        if (snapshot.status == RuntimeStatus::Running && now >= next_dashboard_update)
        {
            dashboard.Render(snapshot);
            next_dashboard_update = now + std::chrono::seconds(1);
        }

        if ((GetAsyncKeyState(VK_RMENU) & 0x8000) != 0)
        {
            stopped_by_right_alt = true;
            stop_requested.store(true);
        }
        if (ctrl_c_input.WasPressed())
        {
            stop_requested.store(true);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    runtime.Shutdown();
    ctrl_c_input.Restore();
    dashboard.Finish();
    std::cout << "Stopped.\n";
    if (stopped_by_right_alt)
    {
        WaitForEnterBeforeExit("The console will remain open. Press Enter to close it.");
    }
    return 0;
}


}
