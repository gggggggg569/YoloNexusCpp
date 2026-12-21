// ============================================================================
//  FpsStatistics.hpp
//  Оценка частот.
// ============================================================================

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace yolo_nexus
{

struct FrameRates
{
    float current = 0.0f;
    float average = 0.0f;
};

// Вызывающий код сериализует регистрацию кадров и опрос.
class FrameRateCounter final
{
public:
    using Clock = std::chrono::steady_clock;
    void Record(Clock::time_point now, std::uint64_t count = 1);
    FrameRates Sample(Clock::time_point now);

private:
    Clock::time_point first_frame_{};
    Clock::time_point previous_sample_{};
    std::uint64_t     frame_count_    = 0;
    std::uint64_t     previous_count_ = 0;
};

struct FpsSummary
{
    float maximum               = 0.0f;
    float one_percent_low       = 0.0f;
    float point_one_percent_low = 0.0f;
};

class FpsStatistics final
{
public:
    void AddSample(float fps);
    FpsSummary Calculate() const;

private:
    static constexpr std::size_t kCapacity = 10'000;

    std::array<float, kCapacity> samples_{};
    std::size_t                  sample_count_ = 0;
    std::size_t                  next_sample_  = 0;
    float                        maximum_      = 0.0f;
};

}
