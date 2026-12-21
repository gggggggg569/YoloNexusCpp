// ============================================================================
//  Startup.hpp
//  Управление COM, разрешением таймера и путём запуска.
// ============================================================================

#pragma once
#include <filesystem>
#include <stdexcept>
#include <string>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <mmsystem.h>
#include <objbase.h>
#include <windows.h>

namespace yolo_nexus
{
class TimerResolution final
{
public:
    TimerResolution()
    {
        active_ = timeBeginPeriod(1) == TIMERR_NOERROR;
    }

    ~TimerResolution()
    {
        if (active_)
        {
            timeEndPeriod(1);
        }
    }

private:
    bool active_ = false;
};

class ComApartment final
{
public:
    ComApartment()
    {
        const HRESULT result =
            CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        if (FAILED(result) && result != RPC_E_CHANGED_MODE)
        {
            throw std::runtime_error("CoInitializeEx failed.");
        }
        initialized_ = SUCCEEDED(result);
    }

    ~ComApartment()
    {
        if (initialized_)
        {
            CoUninitialize();
        }
    }

private:
    bool initialized_ = false;
};

inline std::filesystem::path GetExecutableDirectory()
{
    std::wstring buffer(32768, L'\0');
    const DWORD  length =
        GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size())
    {
        throw std::runtime_error("Cannot determine the executable directory.");
    }
    buffer.resize(length);
    return std::filesystem::path(buffer).parent_path();
}

}
