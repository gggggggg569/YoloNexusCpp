// ============================================================================
//  Timing.cpp
//  Ожидание дедлайна.
// ============================================================================

#include "core/Timing.hpp"

#include <thread>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace yolo_nexus
{
namespace
{

class WaitTimer
{
public:
    WaitTimer()
        : handle_(CreateWaitableTimerExW(
              nullptr,
              nullptr,
              CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
              TIMER_MODIFY_STATE | SYNCHRONIZE
          ))
    {
    }
    ~WaitTimer()
    {
        if (handle_)
        {
            CloseHandle(handle_);
        }
    }

    bool Wait(std::chrono::steady_clock::duration remaining) const
    {
        LARGE_INTEGER due{};
        due.QuadPart =
            -std::chrono::ceil<std::chrono::duration<long long, std::ratio<1, 10'000'000>>>(
                 remaining
            )
                 .count();
        return handle_ && SetWaitableTimer(handle_, &due, 0, nullptr, nullptr, FALSE) &&
               WaitForSingleObject(handle_, INFINITE) == WAIT_OBJECT_0;
    }

private:
    HANDLE handle_;
};

}


void PreciseWaitUntil(std::chrono::steady_clock::time_point target)
{
    using std::chrono::steady_clock;
    thread_local const WaitTimer timer;
    const auto                   remaining = target - steady_clock::now();
    if (remaining <= steady_clock::duration::zero())
    {
        return;
    }
    if (!timer.Wait(remaining))
    {
        std::this_thread::sleep_until(target);
    }
}

}
