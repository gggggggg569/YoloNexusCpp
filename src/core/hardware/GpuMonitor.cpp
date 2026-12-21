// ============================================================================
//  GpuMonitor.cpp
//  Загрузка GPU.
// ============================================================================

#include "core/hardware/GpuMonitor.hpp"

#include <algorithm>
#include <optional>
#include <string_view>
#include <vector>

#include <dxgi1_2.h>
#include <wrl/client.h>

namespace yolo_nexus
{
namespace
{

std::string WideToUtf8(const wchar_t* value)
{
    if (value == nullptr || value[0] == L'\0')
    {
        return {};
    }

    const int size = WideCharToMultiByte(CP_UTF8, 0, value, -1, nullptr, 0, nullptr, nullptr);
    if (size <= 0)
    {
        return {};
    }

    std::string result(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, value, -1, result.data(), size, nullptr, nullptr);
    result.pop_back();
    return result;
}


std::string GetHardwareGpuName(std::optional<UINT> vendor_id)
{
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(
            __uuidof(IDXGIFactory1),
            reinterpret_cast<void**>(factory.GetAddressOf())
        )))
    {
        return {};
    }

    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT index = 0; SUCCEEDED(factory->EnumAdapters1(index, &adapter)); ++index)
    {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 &&
            (!vendor_id || desc.VendorId == *vendor_id))
        {
            return WideToUtf8(desc.Description);
        }
        adapter.Reset();
    }

    return {};
}

}


GpuMonitor::GpuMonitor() : instance_prefix_(L"pid_" + std::to_wstring(GetCurrentProcessId()) + L"_")
{
    if (PdhOpenQueryW(nullptr, 0, &query_) == ERROR_SUCCESS &&
        PdhAddEnglishCounterW(query_, L"\\GPU Engine(*)\\Utilization Percentage", 0, &counter_) ==
            ERROR_SUCCESS)
    {
        PdhCollectQueryData(query_);
    }
}


GpuMonitor::~GpuMonitor()
{
    if (query_ != nullptr)
    {
        PdhCloseQuery(query_);
    }
}


GpuSample GpuMonitor::Sample()
{
    GpuSample sample;
    if (!counter_ || PdhCollectQueryData(query_) != ERROR_SUCCESS)
    {
        return sample;
    }

    DWORD      bytes = static_cast<DWORD>(sample_buffer_.size());
    DWORD      count = 0;
    auto*      items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(sample_buffer_.data());
    PDH_STATUS status =
        PdhGetFormattedCounterArrayW(counter_, PDH_FMT_DOUBLE, &bytes, &count, items);
    if (status == PDH_MORE_DATA)
    {
        // Набор движков GPU может измениться между опросами.
        sample_buffer_.resize(bytes);
        items  = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(sample_buffer_.data());
        status = PdhGetFormattedCounterArrayW(counter_, PDH_FMT_DOUBLE, &bytes, &count, items);
    }
    if (status != ERROR_SUCCESS)
    {
        return sample;
    }

    double busiest_engine = 0.0;
    for (DWORD index = 0; index < count; ++index)
    {
        const auto& item = items[index];
        if (std::wstring_view(item.szName).starts_with(instance_prefix_) &&
            (item.FmtValue.CStatus == PDH_CSTATUS_VALID_DATA ||
             item.FmtValue.CStatus == PDH_CSTATUS_NEW_DATA))
        {
            busiest_engine = (std::max)(busiest_engine, item.FmtValue.doubleValue);
        }
    }
    sample.process_load_percent = static_cast<float>((std::min)(busiest_engine, 100.0));
    return sample;
}


std::string GpuMonitor::GetPrimaryGpuName()
{
    const std::string name = GetHardwareGpuName(std::nullopt);
    return name.empty() ? "Unknown GPU" : name;
}

}
