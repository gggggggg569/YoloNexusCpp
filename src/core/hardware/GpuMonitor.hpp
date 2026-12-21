// ============================================================================
//  GpuMonitor.hpp
//  Загрузка GPU.
// ============================================================================

#pragma once

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN

#include <cstddef>
#include <string>
#include <vector>

#include <pdh.h>
#include <pdhmsg.h>
#include <windows.h>

namespace yolo_nexus
{

struct GpuSample
{
    float process_load_percent = 0.0f;
};

class GpuMonitor
{
public:
    GpuMonitor();
    ~GpuMonitor();

    GpuMonitor(const GpuMonitor&)            = delete;
    GpuMonitor& operator=(const GpuMonitor&) = delete;

    GpuSample Sample();

    static std::string GetPrimaryGpuName();

private:
    std::wstring           instance_prefix_;
    PDH_HQUERY             query_   = nullptr;
    PDH_HCOUNTER           counter_ = nullptr;
    std::vector<std::byte> sample_buffer_;
};

}
