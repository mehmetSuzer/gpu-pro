#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

// A shared time axis keeps the two GPU passes and their presentation aligned.
// Aggregate into fixed time buckets so a high frame rate cannot shorten the plot.
class FrameHistory
{
public:
    static constexpr int ticksPerSecond = 20;
    static constexpr int capacity = 10 * ticksPerSecond;
    enum Channel { Presented, Left, Right };

    struct Sample
    {
        double total = 0;
        double peak = 0;
        unsigned count = 0;

        double Milliseconds() const { return count ? total / count : 0; }
        double Fps() const { return count ? 1000.0 * count / total : 0; }
        void Merge(const Sample& other)
        {
            total += other.total;
            peak = std::max(peak, other.peak);
            count += other.count;
        }
    };

    void Clear() { latest = -1; }

    void Record(double seconds, double intervalMs, std::optional<double> left, std::optional<double> right)
    {
        const auto tick = static_cast<int64_t>(seconds * ticksPerSecond);
        if (latest < 0 || tick < latest || tick - latest >= capacity)
        {
            Clear();
            buckets.fill({});
        }
        else
            for (auto i = latest + 1; i <= tick; ++i) buckets[i % capacity] = {};
        latest = tick;
        auto& current = buckets[tick % capacity];
        const auto add = [&](Channel channel, double ms) {
            if (ms <= 0 || !std::isfinite(ms)) return;
            current[channel].Merge({ms, ms, 1});
        };
        add(Presented, intervalMs);
        if (left) add(Left, *left);
        if (right) add(Right, *right);
    }

    // Index zero is the oldest point. Empty buckets do not contribute to averages.
    Sample At(Channel channel, int index) const
    {
        if (latest < 0) return {};
        return buckets[(latest + 1 + index) % capacity][channel];
    }

private:
    std::array<std::array<Sample, 3>, capacity> buckets{};
    int64_t latest = -1;
};
