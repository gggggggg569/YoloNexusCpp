#include "console_dashboard.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>

namespace yolo_nexus {

ConsoleDashboard::ConsoleDashboard()
    : output_(GetStdHandle(STD_OUTPUT_HANDLE)) {
    DWORD mode = 0;
    interactive_ = output_ != nullptr && output_ != INVALID_HANDLE_VALUE &&
        GetConsoleMode(output_, &mode) != FALSE;
}

void ConsoleDashboard::Render(const RuntimeSnapshot& snapshot) {
    if (!interactive_) {
        const std::vector<std::string> lines = BuildLines(snapshot, 120, 100);
        for (const auto& line : lines) {
            std::cout << line << '\n';
        }
        std::cout << std::flush;
        return;
    }

    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (!GetConsoleScreenBufferInfo(output_, &info)) {
        return;
    }
    const std::size_t console_width = static_cast<std::size_t>(
        info.srWindow.Right - info.srWindow.Left + 1);
    const std::size_t console_height = static_cast<std::size_t>(
        info.srWindow.Bottom - info.srWindow.Top + 1);
    const std::vector<std::string> lines =
        BuildLines(snapshot, console_width, console_height);
    EnsureRegion(lines.size());

    const std::size_t rows_to_clear = (std::min)(
        console_height,
        (std::max)(region_line_count_, lines.size()));
    const DWORD line_width = static_cast<DWORD>(console_width);
    for (std::size_t index = 0; index < rows_to_clear; ++index) {
        const COORD position{
            origin_.X,
            static_cast<SHORT>(origin_.Y + static_cast<SHORT>(index))};
        DWORD written = 0;
        FillConsoleOutputCharacterA(output_, ' ', line_width, position, &written);
        FillConsoleOutputAttribute(
            output_, info.wAttributes, line_width, position, &written);
        if (index >= lines.size()) {
            continue;
        }
        SetConsoleCursorPosition(output_, position);

        const std::string_view visible(
            lines[index].data(),
            (std::min)(
                lines[index].size(),
                line_width > 0 ? static_cast<std::size_t>(line_width - 1) : std::size_t{0}));
        WriteConsoleA(
            output_, visible.data(), static_cast<DWORD>(visible.size()), &written, nullptr);
    }
    region_line_count_ = lines.size();
    SetCursorAfterRegion(lines.size());
}

void ConsoleDashboard::Finish() {
    if (interactive_ && initialized_) {
        SetCursorAfterRegion(region_line_count_);
        std::cout << '\n';
    }
}

std::vector<std::string> ConsoleDashboard::BuildLines(
    const RuntimeSnapshot& snapshot,
    std::size_t console_width,
    std::size_t console_height) const {
    std::ostringstream output;
    output << std::fixed << std::setprecision(1);

    std::vector<std::string> lines;
    lines.reserve(console_height);
    const auto add_metric = [&](
                                std::string_view name,
                                float value,
                                std::string_view unit) {
        output.str(std::string{});
        output.clear();
        output << std::left << std::setw(12) << name
               << ": " << value << unit;
        lines.push_back(output.str());
    };

    lines.emplace_back("Current AI result:");
    output.str(std::string{});
    output.clear();
    output << "  Task   : " << snapshot.model_task;
    lines.push_back(output.str());
    output.str(std::string{});
    output.clear();
    output << "  Results: " << snapshot.total_result_count;
    lines.push_back(output.str());
    lines.emplace_back();

    output.str(std::string{});
    output.clear();
    output << "Classes (" << snapshot.detection_class_counts.size() << "):";
    lines.push_back(output.str());

    std::vector<std::string> class_entries;
    class_entries.reserve(snapshot.detection_class_counts.size());
    for (const DetectionClassCount& class_count :
         snapshot.detection_class_counts) {
        output.str(std::string{});
        output.clear();
        output << class_count.id << ' ' << class_count.name
               << " : " << class_count.count;
        class_entries.push_back(output.str());
    }

    if (!class_entries.empty()) {
        constexpr std::size_t minimum_column_width = 24;
        constexpr std::size_t non_class_line_count = 24;
        const std::size_t columns_by_width = (std::max)(
            std::size_t{1}, console_width / minimum_column_width);
        const std::size_t available_class_rows = (std::max)(
            std::size_t{1},
            console_height > non_class_line_count
                ? console_height - non_class_line_count
                : std::size_t{1});
        const std::size_t columns_by_height =
            (class_entries.size() + available_class_rows - 1) /
            available_class_rows;
        const std::size_t column_count = (std::min)(
            class_entries.size(),
            (std::max)(columns_by_width, columns_by_height));
        const std::size_t row_count =
            (class_entries.size() + column_count - 1) / column_count;
        const std::size_t column_width = (std::max)(
            std::size_t{1}, console_width / column_count);

        for (std::size_t row = 0; row < row_count; ++row) {
            std::string line;
            line.reserve(console_width);
            for (std::size_t column = 0; column < column_count; ++column) {
                const std::size_t entry_index = column * row_count + row;
                if (entry_index >= class_entries.size()) {
                    continue;
                }

                std::string entry = class_entries[entry_index];
                if (entry.size() > column_width - 1) {
                    entry.resize(column_width - 1);
                }
                line += entry;
                if (column + 1 < column_count && line.size() < console_width) {
                    const std::size_t next_column =
                        (std::min)(console_width, (column + 1) * column_width);
                    line.append(next_column - line.size(), ' ');
                }
            }
            lines.push_back(std::move(line));
        }
    }

    lines.emplace_back();
    lines.emplace_back("Current metrics (updated once per second):");
    add_metric("Draw FPS", snapshot.draw_fps, "");
    add_metric("AI FPS", snapshot.inference_fps, "");
    add_metric("Capture FPS", snapshot.capture_fps, "");
    add_metric("Cap Lat", snapshot.capture_latency_ms, " ms");
    add_metric("AI Lat", snapshot.inference_latency_ms, " ms");
    add_metric("E2E Lat", snapshot.preview_latency_ms, " ms");
    output.str(std::string{});
    output.clear();
    output << std::left << std::setw(12) << "Load"
           << ": CPU " << snapshot.cpu_load_percent
           << "% | GPU " << snapshot.gpu_load_percent
           << "% | RAM " << snapshot.memory_load_percent << '%';
    lines.push_back(output.str());

    lines.emplace_back();
    lines.emplace_back("Session averages:");
    add_metric("Draw FPS", snapshot.average_draw_fps, "");
    add_metric("AI FPS", snapshot.average_inference_fps, "");
    add_metric("Capture FPS", snapshot.average_capture_fps, "");
    add_metric("Cap Lat", snapshot.average_capture_latency_ms, " ms");
    add_metric("AI Lat", snapshot.average_inference_latency_ms, " ms");
    add_metric("E2E Lat", snapshot.average_preview_latency_ms, " ms");
    add_metric("AI FPS Max", snapshot.maximum_inference_fps, "");
    add_metric("AI 1% Low", snapshot.one_percent_low_inference_fps, "");
    add_metric("AI 0.1% Low", snapshot.point_one_percent_low_inference_fps, "");

    if (lines.size() > console_height) {
        lines.resize(console_height);
    }
    return lines;
}

void ConsoleDashboard::EnsureRegion(std::size_t line_count) {
    if (initialized_ && line_count <= region_line_count_) {
        return;
    }

    const std::size_t additional_lines =
        initialized_ ? line_count - region_line_count_ : line_count;
    if (initialized_) {
        SetCursorAfterRegion(region_line_count_);
    }
    for (std::size_t index = 0; index < additional_lines; ++index) {
        std::cout << '\n';
    }
    std::cout << std::flush;

    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (!GetConsoleScreenBufferInfo(output_, &info)) {
        interactive_ = false;
        return;
    }
    origin_.X = info.srWindow.Left;
    origin_.Y = static_cast<SHORT>((std::max)(
        0,
        static_cast<int>(info.dwCursorPosition.Y) -
            static_cast<int>(line_count)));
    region_line_count_ = line_count;
    initialized_ = true;
}

void ConsoleDashboard::SetCursorAfterRegion(std::size_t line_count) const {
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (!GetConsoleScreenBufferInfo(output_, &info)) {
        return;
    }
    const SHORT last_row = info.srWindow.Bottom;
    const COORD position{
        origin_.X,
        (std::min)(
            last_row,
            static_cast<SHORT>(origin_.Y + static_cast<SHORT>(line_count)))};
    SetConsoleCursorPosition(output_, position);
}

}
