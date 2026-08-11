#include "console_app.h"

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmsystem.h>
#include <objbase.h>

#include <conio.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "console_dashboard.h"
#include "application/config_file.h"
#include "application/runtime_controller.h"
#include "core/capture/source_catalog.h"
#include "core/hardware/system_info.h"
#include "core/platform/utf8.h"

namespace yolo_nexus {
namespace {

std::atomic_bool stop_requested = false;

BOOL WINAPI HandleConsoleSignal(DWORD signal) {
    if (signal == CTRL_C_EVENT || signal == CTRL_BREAK_EVENT) {
        stop_requested.store(true);
        return TRUE;
    }
    return FALSE;
}

void WaitForEnterBeforeExit(std::string_view message) {
    const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (input == nullptr || input == INVALID_HANDLE_VALUE ||
        GetConsoleMode(input, &mode) == FALSE) {
        return;
    }

    std::cout << message << '\n';
    std::cout.flush();
    while (_getch() != '\r') {
    }
}

class ConsoleCtrlCInput final {
public:
    ConsoleCtrlCInput() {
        input_ = GetStdHandle(STD_INPUT_HANDLE);
        if (input_ == nullptr || input_ == INVALID_HANDLE_VALUE ||
            GetConsoleMode(input_, &original_mode_) == FALSE) {
            return;
        }

        active_ = SetConsoleMode(
            input_, original_mode_ & ~ENABLE_PROCESSED_INPUT) != FALSE;
    }

    ~ConsoleCtrlCInput() {
        Restore();
    }

    bool WasPressed() const {
        if (!active_) {
            return false;
        }

        DWORD pending = 0;
        while (GetNumberOfConsoleInputEvents(input_, &pending) != FALSE &&
               pending > 0) {
            INPUT_RECORD records[32]{};
            const DWORD requested = (std::min)(
                pending, static_cast<DWORD>(std::size(records)));
            DWORD read = 0;
            if (ReadConsoleInputW(input_, records, requested, &read) == FALSE) {
                return false;
            }

            for (DWORD index = 0; index < read; ++index) {
                const INPUT_RECORD& record = records[index];
                if (record.EventType != KEY_EVENT ||
                    record.Event.KeyEvent.bKeyDown == FALSE ||
                    record.Event.KeyEvent.wVirtualKeyCode != 'C') {
                    continue;
                }

                const DWORD control_state = record.Event.KeyEvent.dwControlKeyState;
                if ((control_state &
                     (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0) {
                    return true;
                }
            }
        }
        return false;
    }

    void Restore() {
        if (active_) {
            SetConsoleMode(input_, original_mode_);
            active_ = false;
        }
    }

private:
    HANDLE input_ = INVALID_HANDLE_VALUE;
    DWORD original_mode_ = 0;
    bool active_ = false;
};

class TimerResolution final {
public:
    TimerResolution() {
        active_ = timeBeginPeriod(1) == TIMERR_NOERROR;
    }

    ~TimerResolution() {
        if (active_) {
            timeEndPeriod(1);
        }
    }

private:
    bool active_ = false;
};

class ComApartment final {
public:
    ComApartment() {
        const HRESULT result = CoInitializeEx(
            nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        if (FAILED(result) && result != RPC_E_CHANGED_MODE) {
            throw std::runtime_error("CoInitializeEx failed.");
        }
        initialized_ = SUCCEEDED(result);
    }

    ~ComApartment() {
        if (initialized_) {
            CoUninitialize();
        }
    }

private:
    bool initialized_ = false;
};

std::filesystem::path GetExecutableDirectory() {
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(
        nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) {
        throw std::runtime_error("Cannot determine the executable directory.");
    }
    buffer.resize(length);
    return std::filesystem::path(buffer).parent_path();
}

std::string_view Trim(std::string_view value) {
    while (!value.empty() &&
           std::isspace(static_cast<unsigned char>(value.front())) != 0) {
        value.remove_prefix(1);
    }
    while (!value.empty() &&
           std::isspace(static_cast<unsigned char>(value.back())) != 0) {
        value.remove_suffix(1);
    }
    return value;
}

std::string_view SourceTypeName(CaptureSourceKind kind) {
    switch (kind) {
        case CaptureSourceKind::Monitor:
            return "Monitor";
        case CaptureSourceKind::Window:
            return "Window";
        case CaptureSourceKind::Camera:
            return "Camera";
    }
    return "Unknown";
}

std::string FormatSourceName(const CaptureSourceDescriptor& source) {
    return '[' + std::string(SourceTypeName(source.kind)) + "] " + source.name;
}

std::string FormatCount(std::uint64_t value) {
    std::string result = std::to_string(value);
    for (std::ptrdiff_t position = static_cast<std::ptrdiff_t>(result.size()) - 3;
         position > 0;
         position -= 3) {
        result.insert(static_cast<std::size_t>(position), 1, ' ');
    }
    return result;
}

void ClearConsoleScreen();

void PrintSources(const std::vector<CaptureSourceDescriptor>& sources) {
    std::cout << "\nDetected capture sources (updated every second):\n";
    for (std::size_t index = 0; index < sources.size(); ++index) {
        std::cout << "  " << (index + 1) << ". "
                  << FormatSourceName(sources[index]) << '\n';
    }
}

bool SameSources(
    const std::vector<CaptureSourceDescriptor>& left,
    const std::vector<CaptureSourceDescriptor>& right) {
    if (left.size() != right.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (left[index].kind != right[index].kind ||
            left[index].id != right[index].id ||
            left[index].name != right[index].name) {
            return false;
        }
    }
    return true;
}

void PrintSourcePrompt(
    const std::vector<CaptureSourceDescriptor>& sources,
    std::string_view input = {}) {
    std::cout << "\nEnter the capture source number [1-"
              << sources.size() << "]: " << input << std::flush;
}

bool ParseSourceSelection(
    std::string_view input,
    std::size_t source_count,
    std::size_t& selection) {
    const std::string_view value = Trim(input);
    selection = 0;
    const auto conversion = std::from_chars(
        value.data(), value.data() + value.size(), selection);
    return conversion.ec == std::errc{} &&
        conversion.ptr == value.data() + value.size() &&
        selection > 0 && selection <= source_count;
}

void RenderSourceSelection(
    const std::filesystem::path& config_path,
    const std::vector<CaptureSourceDescriptor>& sources,
    std::string_view input = {}) {
    ClearConsoleScreen();
    std::cout << "Yolo Nexus Console\n"
              << "Config: " << PathToUtf8(config_path) << '\n';
    PrintSources(sources);
    PrintSourcePrompt(sources, input);
}

CaptureSourceDescriptor PromptForSource(
    const std::filesystem::path& config_path) {
    std::vector<CaptureSourceDescriptor> sources = EnumerateCaptureSources();

    const HANDLE input_handle = GetStdHandle(STD_INPUT_HANDLE);
    DWORD input_mode = 0;
    const bool interactive_console =
        input_handle != nullptr &&
        input_handle != INVALID_HANDLE_VALUE &&
        GetConsoleMode(input_handle, &input_mode) != FALSE;

    if (!interactive_console) {
        std::cout << "Yolo Nexus Console\n"
                  << "Config: " << PathToUtf8(config_path) << '\n';
        PrintSources(sources);
        while (true) {
            PrintSourcePrompt(sources);
            std::string input;
            if (!std::getline(std::cin, input)) {
                throw std::runtime_error("Console input was closed.");
            }
            std::size_t selection = 0;
            if (ParseSourceSelection(input, sources.size(), selection)) {
                return sources[selection - 1];
            }
            std::cout << "Enter an integer from the displayed range.\n";
        }
    }

    std::string input;
    RenderSourceSelection(config_path, sources);
    auto next_refresh =
        std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (true) {
        const DWORD wait_result = WaitForSingleObject(input_handle, 100);
        if (wait_result == WAIT_OBJECT_0) {
            INPUT_RECORD records[32]{};
            DWORD read = 0;
            if (ReadConsoleInputW(
                    input_handle,
                    records,
                    static_cast<DWORD>(std::size(records)),
                    &read) == FALSE) {
                throw std::runtime_error("Cannot read console input.");
            }
            for (DWORD index = 0; index < read; ++index) {
                if (records[index].EventType != KEY_EVENT) {
                    continue;
                }
                const KEY_EVENT_RECORD& key = records[index].Event.KeyEvent;
                if (key.bKeyDown == FALSE) {
                    continue;
                }
                if (key.wVirtualKeyCode == VK_RETURN) {
                    std::cout << '\n';
                    std::size_t selection = 0;
                    if (ParseSourceSelection(
                            input, sources.size(), selection)) {
                        return sources[selection - 1];
                    }
                    std::cout << "Enter an integer from the displayed range.\n";
                    input.clear();
                    PrintSourcePrompt(sources);
                } else if (key.wVirtualKeyCode == VK_BACK) {
                    if (!input.empty()) {
                        input.pop_back();
                        std::cout << "\b \b" << std::flush;
                    }
                } else if (key.uChar.UnicodeChar >= L'0' &&
                           key.uChar.UnicodeChar <= L'9') {
                    const char character =
                        static_cast<char>(key.uChar.UnicodeChar);
                    for (WORD repeat = 0; repeat < key.wRepeatCount; ++repeat) {
                        input.push_back(character);
                        std::cout << character;
                    }
                    std::cout.flush();
                }
            }
        } else if (wait_result == WAIT_FAILED) {
            throw std::runtime_error("Cannot wait for console input.");
        }

        const auto now = std::chrono::steady_clock::now();
        if (now >= next_refresh) {
            auto refreshed_sources = EnumerateCaptureSources();
            if (!SameSources(sources, refreshed_sources)) {
                sources = std::move(refreshed_sources);
                RenderSourceSelection(config_path, sources, input);
            }
            next_refresh = now + std::chrono::seconds(1);
        }
    }
}

void ClearConsoleScreen() {
    const HANDLE output = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (output == nullptr || output == INVALID_HANDLE_VALUE ||
        GetConsoleMode(output, &mode) == FALSE ||
        GetConsoleScreenBufferInfo(output, &info) == FALSE) {
        return;
    }

    const DWORD cell_count = static_cast<DWORD>(info.dwSize.X) *
        static_cast<DWORD>(info.dwSize.Y);
    const COORD origin{0, 0};
    DWORD written = 0;
    FillConsoleOutputCharacterA(output, ' ', cell_count, origin, &written);
    FillConsoleOutputAttribute(
        output, info.wAttributes, cell_count, origin, &written);
    SetConsoleCursorPosition(output, origin);
}

void PrintSystemInfo(const SystemInfoSnapshot& info) {
    std::cout
        << "\nSystem:\n"
        << "  CPU:  " << info.cpu_name << '\n'
        << "  GPU:  " << info.gpu_name << '\n'
        << "  RAM:  " << FormatBytes(info.total_memory_bytes) << '\n'
        << "  VRAM: " << FormatBytes(info.dedicated_video_memory_bytes) << '\n'
        << "  CPU cores: " << info.physical_core_count << " physical / "
        << info.logical_core_count << " logical\n";
}

void PrintConfiguration(
    const AppSettings& settings,
    const CaptureSourceDescriptor& source) {
    std::cout
        << "\nLaunch configuration:\n"
        << "  Model: " << PathToUtf8(settings.model_path) << '\n'
        << "  Backend: directml\n"
        << "  Input resolution: "
        << settings.input_width << 'x' << settings.input_height << '\n'
        << "  Output resolution: "
        << settings.preview_width << 'x' << settings.preview_height << '\n'
        << "  FPS: draw=" << settings.draw_fps
        << ", inference=" << settings.inference_fps << '\n'
        << "  Tracking: "
        << (settings.tracking_enabled ? "ByteTrack" : "disabled") << '\n'
        << "  Confidence / NMS: " << settings.confidence_threshold
        << " / " << settings.nms_threshold << '\n'
        << "  Classes: ";
    if (settings.use_model_classes) {
        std::cout << "full (names from model)";
    }
    for (std::size_t index = 0; index < settings.detection_classes.size(); ++index) {
        if (index != 0) {
            std::cout << ", ";
        }
        const auto& detection_class = settings.detection_classes[index];
        std::cout << detection_class.id << ':' << detection_class.name;
    }
    std::cout << "\n  Source: " << FormatSourceName(source) << '\n';
}

int RunApplication() {
    const std::filesystem::path executable_directory = GetExecutableDirectory();
    const std::filesystem::path config_path = executable_directory / "config.txt";
    if (!std::filesystem::is_regular_file(config_path)) {
        std::cerr
            << "Cannot find config.txt next to the executable.\n"
            << "Path: " << PathToUtf8(config_path) << '\n';
        WaitForEnterBeforeExit("Press Enter to close the console.");
        return 1;
    }

    const AppSettings config = LoadConfigFile(config_path);
    TimerResolution timer_resolution;
    ComApartment com_apartment;

    const CaptureSourceDescriptor source = PromptForSource(config_path);

    AppSettings settings = config;
    settings.source_kind = source.kind;
    settings.source_id = source.id;
    settings.inference_fps = GetEffectiveInferenceFps(settings);
    ValidateSettings(settings);

    ClearConsoleScreen();
    std::cout << "Yolo Nexus Console\n"
              << "Config: " << PathToUtf8(config_path) << '\n';
    PrintSystemInfo(CollectSystemInfo());
    PrintConfiguration(settings, source);
    std::cout << "\nLoading the model and starting inference...\n"
              << "Press Ctrl+C to stop, or Right Alt to stop and keep "
                 "the console open.\n";

    ConsoleCtrlCInput ctrl_c_input;
    RuntimeController runtime;
    runtime.Start(settings, source.name);

    ConsoleDashboard dashboard;
    RuntimeStatus previous_status = RuntimeStatus::Stopped;
    std::string previous_backend;
    bool stopped_by_right_alt = false;
    auto next_dashboard_update = std::chrono::steady_clock::now();
    while (!stop_requested.load()) {
        const RuntimeSnapshot snapshot = runtime.GetSnapshot();
        if (snapshot.status == RuntimeStatus::Running &&
            snapshot.active_backend != previous_backend) {
            previous_backend = snapshot.active_backend;
            std::cout << "YOLO model: " << snapshot.model_version << '\n'
                      << "Model task: " << snapshot.model_task << '\n'
                      << "Model parameters: ";
            if (snapshot.model_parameter_count == 0) {
                std::cout << "not specified in ONNX metadata\n";
            } else {
                std::cout << FormatCount(snapshot.model_parameter_count) << '\n';
            }
            std::cout << "Neural network is running on device: "
                      << snapshot.active_device << " ("
                      << previous_backend << ")\n"
                      << "Tracking: "
                      << (snapshot.tracking_active
                              ? "ByteTrack enabled"
                              : "disabled for this task")
                      << '\n';
        }
        if (snapshot.status == RuntimeStatus::Error) {
            dashboard.Finish();
            runtime.Shutdown();
            ctrl_c_input.Restore();
            std::cerr << "\nRuntime error: " << snapshot.status_text << '\n';
            WaitForEnterBeforeExit("Press Enter to close the console.");
            return 1;
        }
        if (snapshot.status == RuntimeStatus::Stopped &&
            previous_status != RuntimeStatus::Stopped) {
            break;
        }
        previous_status = snapshot.status;

        const auto now = std::chrono::steady_clock::now();
        if (snapshot.status == RuntimeStatus::Running &&
            now >= next_dashboard_update) {
            dashboard.Render(snapshot);
            next_dashboard_update = now + std::chrono::seconds(1);
        }

        if ((GetAsyncKeyState(VK_RMENU) & 0x8000) != 0) {
            stopped_by_right_alt = true;
            stop_requested.store(true);
        }
        if (ctrl_c_input.WasPressed()) {
            stop_requested.store(true);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    runtime.Shutdown();
    ctrl_c_input.Restore();
    dashboard.Finish();
    std::cout << "Stopped.\n";
    if (stopped_by_right_alt) {
        WaitForEnterBeforeExit(
            "The console will remain open. Press Enter to close it.");
    }
    return 0;
}

}

int RunConsoleApplication() {
    stop_requested.store(false);
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    SetConsoleCtrlHandler(HandleConsoleSignal, TRUE);
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    try {
        return RunApplication();
    } catch (const std::exception& error) {
        std::cerr << "Fatal error: " << error.what() << '\n';
        WaitForEnterBeforeExit("Press Enter to close the console.");
        return 1;
    }
}

}
