// ============================================================================
//  DirectMlSession.hpp
//  Сессия DirectML.
// ============================================================================

#pragma once

#include <onnxruntime_cxx_api.h>

namespace yolo_nexus
{

Ort::Session CreateDirectMlSession(
    const Ort::Env&            env,
    const wchar_t*             path,
    const Ort::SessionOptions& options,
    int                        width,
    int                        height,
    bool&                      packed_rgb
);

void AppendAmdDirectMlProvider(Ort::SessionOptions& options, int device_id = 0);

}
