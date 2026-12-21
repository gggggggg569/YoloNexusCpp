// ============================================================================
//  main.cpp
//  Загрузка настроек, выбор источника и запуск сеанса.
// ============================================================================

#include "config/ConfigFile.hpp"
#include "console/ConsoleApp.hpp"
#include "core/platform/Startup.hpp"
#include "core/platform/Utf8.hpp"

#include <exception>
#include <filesystem>
#include <iostream>

int wmain()
{
    using namespace yolo_nexus;
    InitializeConsole();
    try
    {
        const std::filesystem::path executable_directory = GetExecutableDirectory();
        const std::filesystem::path config_path          = executable_directory / "config.txt";
        if (!std::filesystem::is_regular_file(config_path))
        {
            std::cerr << "Cannot find config.txt next to the executable.\n"
                      << "Path: " << PathToUtf8(config_path) << '\n';
            WaitForEnterBeforeExit("Press Enter to close the console.");
            return 1;
        }

        const AppSettings config = LoadConfigFile(config_path);

        if (config.model_path.empty())
        {
            std::cerr << "Set model_path in " << PathToUtf8(config_path) << " to your ONNX file.\n";
            WaitForEnterBeforeExit("Press Enter to close the console.");
            return 1;
        }
        TimerResolution timer_resolution;
        ComApartment    com_apartment;

        const CaptureSourceDescriptor source = PromptForSource(config_path);

        if (ConsoleStopRequested())
        {
            return 0;
        }
        AppSettings settings = config;
        settings.source_kind = source.kind;
        settings.source_id   = source.id;
        ValidateSettings(settings);

        PrintLaunchSummary(config_path, settings, source);
        RuntimeController runtime;
        return RunConsoleSession(settings, source, runtime);
    }
    catch (const std::exception& error)
    {
        std::cerr << "Fatal error: " << error.what() << '\n';
        WaitForEnterBeforeExit("Press Enter to close the console.");
        return 1;
    }
}
