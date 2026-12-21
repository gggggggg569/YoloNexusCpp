// ============================================================================
//  FpsStatisticsTests.cpp
//  Проверка статистики.
// ============================================================================

#include "core/pipeline/FpsStatistics.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{

void RequireNear(float actual, float expected, const char* message)
{
    if (!std::isfinite(actual) || std::abs(actual - expected) > 0.001f)
    {
        throw std::runtime_error(message);
    }
}

}


int main()
{
    try
    {
        yolo_nexus::FpsStatistics statistics;
        for (int fps = 1; fps <= 1000; ++fps)
        {
            statistics.AddSample(static_cast<float>(fps));
        }
        statistics.AddSample(0.0f);

        const yolo_nexus::FpsSummary summary = statistics.Calculate();
        RequireNear(summary.maximum, 1000.0f, "Maximum FPS is incorrect.");
        RequireNear(summary.one_percent_low, 3.4141715f, "1% Low FPS is incorrect.");
        RequireNear(summary.point_one_percent_low, 1.0f, "0.1% Low FPS is incorrect.");
        for (int i = 0; i < 10000; ++i)
        {
            statistics.AddSample(60.f);
        }
        statistics.AddSample(30.f);
        const auto rolling = statistics.Calculate();
        RequireNear(rolling.maximum, 1000.f, "Session peak lost after wrap.");
        RequireNear(rolling.one_percent_low, 6000.f / 101, "Rolling 1% low incorrect.");
        RequireNear(rolling.point_one_percent_low, 600.f / 11, "Rolling 0.1% low incorrect.");
        using namespace std::chrono_literals;
        yolo_nexus::FrameRateCounter counter;
        const auto                   start = yolo_nexus::FrameRateCounter::Clock::time_point{};
        RequireNear(counter.Sample(start).current, 0.0f, "Empty counter has frames.");
        counter.Record(start);
        counter.Record(start + 10ms);
        counter.Record(start + 100ms);
        auto rates = counter.Sample(start + 100ms);
        RequireNear(rates.current, 20.0f, "Unequal frame intervals bias FPS.");
        rates = counter.Sample(start + 200ms);
        RequireNear(rates.current, 0.0f, "Idle source must report zero FPS.");
        RequireNear(rates.average, 10.0f, "Session average must include idle time.");
        std::cout << "FPS statistics tests passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FPS statistics tests failed: " << error.what() << '\n';
        return 1;
    }
}
