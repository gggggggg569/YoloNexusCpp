// ============================================================================
//  ConsoleDashboard.cpp
//  Вывод панели.
// ============================================================================

#include "console/ConsoleDashboard.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>

namespace yolo_nexus
{

ConsoleDashboard::ConsoleDashboard() : output_(GetStdHandle(STD_OUTPUT_HANDLE))
{
    DWORD mode   = 0;
    interactive_ = output_ != nullptr && output_ != INVALID_HANDLE_VALUE &&
                   GetConsoleMode(output_, &mode) != FALSE;
}


void ConsoleDashboard::Render(const RuntimeSnapshot& snapshot)
{
    if (!interactive_)
    {
        const std::vector<std::string> lines = BuildLines(snapshot, 120, 100);
        for (const auto& line : lines)
        {
            std::cout << line << '\n';
        }
        std::cout << std::flush;
        return;
    }

    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (!GetConsoleScreenBufferInfo(output_, &info))
    {
        return;
    }
    const std::size_t console_width =
        static_cast<std::size_t>(info.srWindow.Right - info.srWindow.Left + 1);
    const std::size_t console_height =
        static_cast<std::size_t>(info.srWindow.Bottom - info.srWindow.Top + 1);
    const std::vector<std::string> lines = BuildLines(snapshot, console_width, console_height);
    EnsureRegion(lines.size());

    const std::size_t rows_to_clear =
        (std::min)(console_height, (std::max)(region_line_count_, lines.size()));
    const DWORD line_width = static_cast<DWORD>(console_width);
    for (std::size_t index = 0; index < rows_to_clear; ++index)
    {
        const COORD position{origin_.X, static_cast<SHORT>(origin_.Y + static_cast<SHORT>(index))};
        DWORD       written = 0;
        FillConsoleOutputCharacterA(output_, ' ', line_width, position, &written);
        FillConsoleOutputAttribute(output_, info.wAttributes, line_width, position, &written);
        if (index >= lines.size())
        {
            continue;
        }
        SetConsoleCursorPosition(output_, position);

        const std::string_view visible(
            lines[index].data(),
            (std::min)(lines[index].size(),
                       line_width > 0 ? static_cast<std::size_t>(line_width - 1) : std::size_t{0})
        );
        const bool heading = visible.starts_with("[ ");
        if (heading)
        {
            constexpr WORD cyan = FOREGROUND_GREEN | FOREGROUND_BLUE | FOREGROUND_INTENSITY;
            SetConsoleTextAttribute(output_, static_cast<WORD>((info.wAttributes & 0xFFF0) | cyan));
        }
        WriteConsoleA(
            output_,
            visible.data(),
            static_cast<DWORD>(visible.size()),
            &written,
            nullptr
        );
        if (heading)
        {
            SetConsoleTextAttribute(output_, info.wAttributes);
        }
    }
    region_line_count_ = lines.size();
    SetCursorAfterRegion(lines.size());
}


void ConsoleDashboard::Finish()
{
    if (interactive_ && initialized_)
    {
        SetCursorAfterRegion(region_line_count_);
        std::cout << '\n';
    }
}


std::vector<std::string> ConsoleDashboard::BuildLines(
    const RuntimeSnapshot& snapshot,
    std::size_t            console_width,
    std::size_t            console_height
) const
{
    std::ostringstream output;
    output << std::fixed << std::setprecision(1);

    std::vector<std::string> lines;
    lines.reserve(console_height);
    const auto metric = [](std::string_view label, float value, std::string_view unit = {})
    {
        std::ostringstream cell;
        cell << std::left << std::setw(17) << label << std::right << std::fixed
             << std::setprecision(1) << std::setw(7) << value << unit;
        return cell.str();
    };
    const auto add_row = [&](std::string left, std::string right)
    {
        constexpr std::size_t right_column = 33;
        if (left.size() < right_column && right_column + right.size() < console_width)
        {
            left.resize(right_column, ' ');
            lines.push_back(std::move(left) + right);
        }
        else
        {
            lines.push_back(std::move(left));
            lines.push_back(std::move(right));
        }
    };

    lines.push_back(
        snapshot.model_task + "  |  " + std::to_string(snapshot.total_result_count) + " results"
    );
    lines.emplace_back();
    lines.push_back(
        snapshot.target_fps ? "[ FPS / target " + std::to_string(snapshot.target_fps) + " ]"
                            : "[ FPS / unlimited ]"
    );
    add_row(
        metric(
            snapshot.source_timestamps_available ? "GPU readbacks" : "Capture",
            snapshot.capture_fps
        ),
        metric("Inference", snapshot.inference_fps)
    );
    add_row(
        metric(
            snapshot.source_timestamps_available ? "Source updates" : "Camera samples",
            snapshot.source_fps
        ),
        metric("Unique inferred", snapshot.unique_inference_fps)
    );
    add_row(
        metric("Inference peak", snapshot.maximum_inference_fps),
        metric("Preview", snapshot.draw_fps)
    );
    lines.push_back(
        "Identical skipped " + std::to_string(snapshot.duplicate_frames) + "    Dropped " +
        std::to_string(snapshot.dropped_frames)
    );

    lines.emplace_back();
    lines.emplace_back("[ LATENCY ]");
    add_row(
        metric(
            snapshot.source_timestamps_available ? "Readback" : "Camera read",
            snapshot.capture_latency_ms,
            " ms"
        ),
        metric("Preprocessing", snapshot.preprocessing_latency_ms, " ms")
    );
    add_row(
        metric("Model", snapshot.inference_latency_ms, " ms"),
        metric("Frame age", snapshot.frame_age_ms, " ms")
    );
    add_row(
        metric(
            snapshot.source_timestamps_available ? "Last result" : "Sample to result",
            snapshot.detection_latency_ms,
            " ms"
        ),
        metric("Last preview", snapshot.preview_latency_ms, " ms")
    );

    lines.emplace_back();
    output << "CPU " << snapshot.cpu_load_percent << "%    GPU " << snapshot.gpu_load_percent
           << "%    RAM " << snapshot.memory_load_percent << '%';
    lines.push_back(output.str());
    lines.emplace_back();
    lines.push_back("[ CLASSES / " + std::to_string(snapshot.detection_class_counts.size()) + " ]");

    std::vector<std::string> class_entries;
    class_entries.reserve(snapshot.detection_class_counts.size());
    for (const DetectionClassCount& class_count : snapshot.detection_class_counts)
    {
        output.str(std::string{});
        output.clear();
        output << class_count.id << " : " << class_count.count << "  " << class_count.name;
        class_entries.push_back(output.str());
    }

    if (!class_entries.empty())
    {
        constexpr std::size_t minimum_column_width  = 24;
        const std::size_t     session_summary_lines = console_width >= 62 ? 7 : 11;
        const std::size_t     columns_by_width =
            (std::max)(std::size_t{1}, console_width / minimum_column_width);
        const std::size_t available_class_rows =
            (std::max)(std::size_t{1},
                       console_height > lines.size() + session_summary_lines
                           ? console_height - lines.size() - session_summary_lines
                           : std::size_t{1});
        const std::size_t columns_by_height =
            (class_entries.size() + available_class_rows - 1) / available_class_rows;
        const std::size_t column_count =
            (std::min)(class_entries.size(), (std::min)(columns_by_width, columns_by_height));
        const std::size_t row_count    = (class_entries.size() + column_count - 1) / column_count;
        const std::size_t column_width = (std::max)(std::size_t{1}, console_width / column_count);

        const auto visible_rows = (std::min)(row_count, available_class_rows);
        if (visible_rows < row_count)
        {
            lines.back() = "[ CLASSES / showing " + std::to_string(visible_rows * column_count) +
                           " of " + std::to_string(class_entries.size()) + " ]";
        }
        for (std::size_t row = 0; row < visible_rows; ++row)
        {
            std::string line;
            line.reserve(console_width);
            for (std::size_t column = 0; column < column_count; ++column)
            {
                const std::size_t entry_index = column * visible_rows + row;
                if (entry_index >= class_entries.size())
                {
                    continue;
                }

                std::string entry = class_entries[entry_index];
                if (entry.size() > column_width - 1)
                {
                    entry.resize(column_width - 1);
                }
                line += entry;
                if (column + 1 < column_count && line.size() < console_width)
                {
                    const std::size_t next_column =
                        (std::min)(console_width, (column + 1) * column_width);
                    line.append(next_column - line.size(), ' ');
                }
            }
            lines.push_back(std::move(line));
        }
    }

    lines.emplace_back();
    lines.emplace_back("[ SESSION ]");
    add_row(
        metric(
            snapshot.source_timestamps_available ? "Readback FPS" : "Capture FPS",
            snapshot.average_capture_fps
        ),
        metric("Inference FPS", snapshot.average_inference_fps)
    );
    add_row(
        metric("Inference 1% low", snapshot.one_percent_low_inference_fps),
        metric("0.1% low", snapshot.point_one_percent_low_inference_fps)
    );
    add_row(
        metric(
            snapshot.source_timestamps_available ? "Avg readback" : "Avg camera read",
            snapshot.average_capture_latency_ms,
            " ms"
        ),
        metric("Avg model", snapshot.average_inference_latency_ms, " ms")
    );
    add_row(
        metric("Avg preview", snapshot.average_preview_latency_ms, " ms"),
        metric("Avg result", snapshot.average_result_ms, " ms")
    );
    lines.push_back(metric("Avg preview FPS", snapshot.average_draw_fps));

    if (lines.size() > console_height)
    {
        lines.resize(console_height);
    }
    return lines;
}


void ConsoleDashboard::EnsureRegion(std::size_t line_count)
{
    if (initialized_ && line_count <= region_line_count_)
    {
        return;
    }

    const std::size_t additional_lines =
        initialized_ ? line_count - region_line_count_ : line_count;
    if (initialized_)
    {
        SetCursorAfterRegion(region_line_count_);
    }
    for (std::size_t index = 0; index < additional_lines; ++index)
    {
        std::cout << '\n';
    }
    std::cout << std::flush;

    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (!GetConsoleScreenBufferInfo(output_, &info))
    {
        interactive_ = false;
        return;
    }
    origin_.X = info.srWindow.Left;
    origin_.Y = static_cast<SHORT>(
        (std::max)(0, static_cast<int>(info.dwCursorPosition.Y) - static_cast<int>(line_count))
    );
    region_line_count_ = line_count;
    initialized_       = true;
}


void ConsoleDashboard::SetCursorAfterRegion(std::size_t line_count) const
{
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (!GetConsoleScreenBufferInfo(output_, &info))
    {
        return;
    }
    const SHORT last_row = info.srWindow.Bottom;
    const COORD position{
        origin_.X,
        (std::min)(last_row, static_cast<SHORT>(origin_.Y + static_cast<SHORT>(line_count)))};
    SetConsoleCursorPosition(output_, position);
}

}
