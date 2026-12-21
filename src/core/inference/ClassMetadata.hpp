// ============================================================================
//  ClassMetadata.hpp
//  Словарь классов.
// ============================================================================

#pragma once

#include "core/Types.hpp"

#include <string_view>
#include <vector>

namespace yolo_nexus
{

std::vector<DetectionClass> ParseClassNamesMetadata(std::string_view metadata);

}
