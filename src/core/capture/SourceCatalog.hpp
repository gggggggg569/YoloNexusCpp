// ============================================================================
//  SourceCatalog.hpp
//  Перечень и фабрика.
// ============================================================================

#pragma once

#include "core/capture/CaptureSource.hpp"

#include <memory>
#include <vector>

namespace yolo_nexus
{

std::vector<CaptureSourceDescriptor> EnumerateCaptureSources();
int ResolveCameraIndex(const CaptureSourceDescriptor& descriptor);
std::unique_ptr<ICaptureSource> CreateCaptureSource(CaptureSourceKind kind);

}
