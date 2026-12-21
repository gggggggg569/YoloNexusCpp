// ============================================================================
//  RuntimeTests.cpp
//  Проверка остановки и конечных состояний.
// ============================================================================

#include "application/RuntimeController.hpp"

#include <chrono>
#include <future>
#include <stdexcept>

int main()
{
    using namespace yolo_nexus;
    static_assert(IsRuntimeFinished(RuntimeStatus::Stopped));
    static_assert(IsRuntimeFinished(RuntimeStatus::Error));
    static_assert(!IsRuntimeFinished(RuntimeStatus::Starting));
    static_assert(!IsRuntimeFinished(RuntimeStatus::Running));
    static_assert(!IsRuntimeFinished(RuntimeStatus::Stopping));
    RuntimeController runtime;
    for (int i = 0; i < 20; ++i)
    {
        runtime.RequestStop();
        runtime.Shutdown();
        if (runtime.GetSnapshot().status != RuntimeStatus::Stopped)
        {
            return 1;
        }
    }
    PipelineState state;
    auto          waiting = std::async(
        std::launch::async,
        [&]
        {
            return state.WaitForFrameAfter(0);
        }
    );
    state.RequestStop();
    return waiting.get().has_value() ? 1 : 0;
}
