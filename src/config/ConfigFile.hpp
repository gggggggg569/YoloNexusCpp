// ============================================================================
//  ConfigFile.hpp
//  Разбор файла.
// ============================================================================

#pragma once

#include "config/AppSettings.hpp"

#include <filesystem>

namespace yolo_nexus
{

AppSettings LoadConfigFile(const std::filesystem::path& config_path);

}
