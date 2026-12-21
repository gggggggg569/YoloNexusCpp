// ============================================================================
//  ConsoleApp.hpp
//  Консоль и запуск.
// ============================================================================

#pragma once
#include "application/RuntimeController.hpp"
#include "console/SourceSelection.hpp"

#include <filesystem>
#include <string_view>

namespace yolo_nexus
{

void InitializeConsole();
void WaitForEnterBeforeExit(std::string_view message);
void PrintLaunchSummary(
    const std::filesystem::path&   config_path,
    const AppSettings&             settings,
    const CaptureSourceDescriptor& source
);
int RunConsoleSession(
    const AppSettings&             settings,
    const CaptureSourceDescriptor& source,
    RuntimeController&             runtime
);

}
