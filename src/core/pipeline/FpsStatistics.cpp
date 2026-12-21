// ============================================================================
//  FpsStatistics.cpp
//  Оценка частот.
// ============================================================================

#include "core/pipeline/FpsStatistics.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace yolo_nexus
{
namespace
{

float AverageLowest(const std::vector<float>& sorted_samples, double fraction)
{
    if (sorted_samples.empty())
    {
        return 0.0f;
    }

    const std::size_t count =
        (std::max)(std::size_t{1},
                   static_cast<std::size_t>(
                       std::ceil(static_cast<double>(sorted_samples.size()) * fraction)
                   ));
    double elapsed_seconds = 0.0;
    for (std::size_t index = 0; index < count; ++index)
    {
        elapsed_seconds += 1.0 / sorted_samples[index];
    }
    return static_cast<float>(count / elapsed_seconds);
}

}


void FrameRateCounter::Record(Clock::time_point now, std::uint64_t count)
{
    if (frame_count_ == 0 && count != 0)
    {
        first_frame_ = previous_sample_ = now;
        previous_count_                 = 1;
    }
    frame_count_ += count;
}


FrameRates FrameRateCounter::Sample(Clock::time_point now)
{
    if (frame_count_ == 0 || now <= previous_sample_)
    {
        return {};
    }
    const double interval = std::chrono::duration<double>(now - previous_sample_).count();
    const double elapsed  = std::chrono::duration<double>(now - first_frame_).count();
    FrameRates   rates{static_cast<float>((frame_count_ - previous_count_) / interval),
                       static_cast<float>((frame_count_ - 1) / elapsed)};
    previous_count_  = frame_count_;
    previous_sample_ = now;
    return rates;
}


void FpsStatistics::AddSample(float fps)
{
    if (!std::isfinite(fps) || fps <= 0.0f)
    {
        return;
    }

    samples_[next_sample_] = fps;
    next_sample_           = (next_sample_ + 1) % kCapacity;
    sample_count_          = (std::min)(sample_count_ + 1, kCapacity);
    maximum_               = (std::max)(maximum_, fps);
}


FpsSummary FpsStatistics::Calculate() const
{
    std::vector<float> sorted_samples(samples_.begin(), samples_.begin() + sample_count_);
    // Достаточно упорядочить самый медленный 1%, включая 0,1%.
    const auto count = (sample_count_ + 99) / 100;
    std::partial_sort(sorted_samples.begin(), sorted_samples.begin() + count, sorted_samples.end());
    return {maximum_, AverageLowest(sorted_samples, 0.01), AverageLowest(sorted_samples, 0.001)};
}

}
