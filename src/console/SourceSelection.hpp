// ============================================================================
//  SourceSelection.hpp
//  Интерактивный выбор источника изображения.
// ============================================================================

#pragma once
#include "core/capture/CaptureSource.hpp"

#include <filesystem>
#include <string>

namespace yolo_nexus
{

CaptureSourceDescriptor PromptForSource(const std::filesystem::path& config_path);
std::string FormatSourceName(const CaptureSourceDescriptor& source);
void ClearConsoleScreen();
bool ConsoleStopRequested();

}
