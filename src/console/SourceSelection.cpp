// ============================================================================
//  SourceSelection.cpp
//  Интерактивный выбор источника изображения.
// ============================================================================

#include "console/SourceSelection.hpp"

#include "core/capture/SourceCatalog.hpp"
#include "core/platform/Utf8.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace yolo_nexus
{
namespace
{
std::string_view Trim(std::string_view value)
{
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front())) != 0)
    {
        value.remove_prefix(1);
    }
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())) != 0)
    {
        value.remove_suffix(1);
    }
    return value;
}


std::string_view SourceTypeName(CaptureSourceKind kind)
{
    switch (kind)
    {
        case CaptureSourceKind::Monitor:
            return "Monitor";
        case CaptureSourceKind::Window:
            return "Window";
        case CaptureSourceKind::Camera:
            return "Camera";
    }
    return "Unknown";
}


}


std::string FormatSourceName(const CaptureSourceDescriptor& source)
{
    return '[' + std::string(SourceTypeName(source.kind)) + "] " + source.name;
}


namespace
{
void PrintSources(const std::vector<CaptureSourceDescriptor>& sources)
{
    std::cout << "\nDetected capture sources (updated every second):\n";
    for (std::size_t index = 0; index < sources.size(); ++index)
    {
        std::cout << "  " << (index + 1) << ". " << FormatSourceName(sources[index]) << '\n';
    }
}


bool SameSources(
    const std::vector<CaptureSourceDescriptor>& left,
    const std::vector<CaptureSourceDescriptor>& right
)
{
    if (left.size() != right.size())
    {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index)
    {
        if (left[index].kind != right[index].kind || left[index].id != right[index].id ||
            left[index].name != right[index].name)
        {
            return false;
        }
    }
    return true;
}


void PrintSourcePrompt(
    const std::vector<CaptureSourceDescriptor>& sources,
    std::string_view                            input = {}
)
{
    std::cout << "\nEnter the capture source number [1-" << sources.size() << "]: " << input
              << std::flush;
}


bool ParseSourceSelection(std::string_view input, std::size_t source_count, std::size_t& selection)
{
    const std::string_view value = Trim(input);
    selection                    = 0;
    const auto conversion = std::from_chars(value.data(), value.data() + value.size(), selection);
    return conversion.ec == std::errc{} && conversion.ptr == value.data() + value.size() &&
           selection > 0 && selection <= source_count;
}


void RenderSourceSelection(
    const std::filesystem::path&                config_path,
    const std::vector<CaptureSourceDescriptor>& sources,
    std::string_view                            input = {}
)
{
    ClearConsoleScreen();
    std::cout << "Yolo Nexus Console\n"
              << "Config: " << PathToUtf8(config_path) << '\n';
    PrintSources(sources);
    PrintSourcePrompt(sources, input);
}

}


CaptureSourceDescriptor PromptForSource(const std::filesystem::path& config_path)
{
    std::vector<CaptureSourceDescriptor> sources = EnumerateCaptureSources();

    if (GetEnvironmentVariableW(L"YOLONEXUS_FIRST_MONITOR", nullptr, 0))
    {
        for (const auto& source : sources)
        {
            if (source.kind == CaptureSourceKind::Monitor)
            {
                return source;
            }
        }
        throw std::runtime_error("No monitor available.");
    }
    const HANDLE input_handle        = GetStdHandle(STD_INPUT_HANDLE);
    DWORD        input_mode          = 0;
    const bool   interactive_console = input_handle != nullptr &&
                                       input_handle != INVALID_HANDLE_VALUE &&
                                       GetConsoleMode(input_handle, &input_mode) != FALSE;

    if (!interactive_console)
    {
        std::cout << "Yolo Nexus Console\n"
                  << "Config: " << PathToUtf8(config_path) << '\n';
        PrintSources(sources);
        while (true)
        {
            PrintSourcePrompt(sources);
            std::string input;
            if (!std::getline(std::cin, input))
            {
                throw std::runtime_error("Console input was closed.");
            }
            std::size_t selection = 0;
            if (ParseSourceSelection(input, sources.size(), selection))
            {
                return sources[selection - 1];
            }
            std::cout << "Enter an integer from the displayed range.\n";
        }
    }

    std::string input;
    RenderSourceSelection(config_path, sources);
    auto next_refresh = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!ConsoleStopRequested())
    {
        const DWORD wait_result = WaitForSingleObject(input_handle, 100);
        if (wait_result == WAIT_OBJECT_0)
        {
            INPUT_RECORD records[32]{};
            DWORD        read = 0;
            if (ReadConsoleInputW(
                    input_handle,
                    records,
                    static_cast<DWORD>(std::size(records)),
                    &read
                ) == FALSE)
            {
                throw std::runtime_error("Cannot read console input.");
            }
            for (DWORD index = 0; index < read; ++index)
            {
                if (records[index].EventType != KEY_EVENT)
                {
                    continue;
                }
                const KEY_EVENT_RECORD& key = records[index].Event.KeyEvent;
                if (key.bKeyDown == FALSE)
                {
                    continue;
                }
                if (key.wVirtualKeyCode == VK_RETURN)
                {
                    std::cout << '\n';
                    std::size_t selection = 0;
                    if (ParseSourceSelection(input, sources.size(), selection))
                    {
                        return sources[selection - 1];
                    }
                    std::cout << "Enter an integer from the displayed range.\n";
                    input.clear();
                    PrintSourcePrompt(sources);
                }
                else if (key.wVirtualKeyCode == VK_BACK)
                {
                    if (!input.empty())
                    {
                        input.pop_back();
                        std::cout << "\b \b" << std::flush;
                    }
                }
                else if (key.uChar.UnicodeChar >= L'0' && key.uChar.UnicodeChar <= L'9')
                {
                    const char character = static_cast<char>(key.uChar.UnicodeChar);
                    for (WORD repeat = 0; repeat < key.wRepeatCount; ++repeat)
                    {
                        input.push_back(character);
                        std::cout << character;
                    }
                    std::cout.flush();
                }
            }
        }
        else if (wait_result == WAIT_FAILED)
        {
            throw std::runtime_error("Cannot wait for console input.");
        }

        const auto now = std::chrono::steady_clock::now();
        if (now >= next_refresh)
        {
            auto refreshed_sources = EnumerateCaptureSources();
            if (!SameSources(sources, refreshed_sources))
            {
                sources = std::move(refreshed_sources);
                input.clear();
                RenderSourceSelection(config_path, sources, input);
            }
            next_refresh = now + std::chrono::seconds(1);
        }
    }
    return {};
}


void ClearConsoleScreen()
{
    const HANDLE               output = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD                      mode   = 0;
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (output == nullptr || output == INVALID_HANDLE_VALUE ||
        GetConsoleMode(output, &mode) == FALSE ||
        GetConsoleScreenBufferInfo(output, &info) == FALSE)
    {
        return;
    }

    const DWORD cell_count = static_cast<DWORD>(info.dwSize.X) * static_cast<DWORD>(info.dwSize.Y);
    const COORD origin{0, 0};
    DWORD       written = 0;
    FillConsoleOutputCharacterA(output, ' ', cell_count, origin, &written);
    FillConsoleOutputAttribute(output, info.wAttributes, cell_count, origin, &written);
    SetConsoleCursorPosition(output, origin);
}


}
