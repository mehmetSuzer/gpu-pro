#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <numeric>
#include <optional>
#include <vector>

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

    struct LowRates
    {
        double onePercent = 0;
        double pointOnePercent = 0;
        size_t count = 0;
    };

    LowRates Lows(Channel channel) const { return lows[channel]; }

    void Clear()
    {
        latest = -1;
        frames.clear();
        lows = {};
        nextUpdate = 0;
    }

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
        while (!frames.empty() && frames.front().tick <= tick - capacity)
            frames.pop_front();
        auto& frame = frames.emplace_back();
        frame.tick = tick;
        auto& current = buckets[tick % capacity];
        const auto add = [&](Channel channel, double ms) {
            if (ms <= 0 || !std::isfinite(ms)) return;
            current[channel].Merge({ms, ms, 1});
            frame.ms[channel] = ms;
        };
        add(Presented, intervalMs);
        if (left) add(Left, *left);
        if (right) add(Right, *right);

        // Update the tail statistics four times per second. Bucketing before
        // selecting the slowest frames would hide individual stalls.
        if (tick >= nextUpdate)
        {
            for (auto channel : {Presented, Left, Right})
                lows[channel] = CalculateLows(channel);
            nextUpdate = tick + ticksPerSecond / 4;
        }
    }

    // Index zero is the oldest point. Empty buckets do not contribute to averages.
    Sample At(Channel channel, int index) const
    {
        if (latest < 0) return {};
        return buckets[(latest + 1 + index) % capacity][channel];
    }

private:
    struct Frame
    {
        int64_t tick;
        std::array<double, 3> ms{};
    };

    LowRates CalculateLows(Channel channel)
    {
        scratch.clear();
        for (const auto& frame : frames)
            if (frame.ms[channel] > 0) scratch.push_back(frame.ms[channel]);

        const auto count = scratch.size();
        if (!count) return {};
        const auto one = (count + 99) / 100;
        const auto tenth = (count + 999) / 1000;
        std::partial_sort(scratch.begin(), scratch.begin() + one, scratch.end(), std::greater<>());
        const auto rate = [&](size_t n) {
            return 1000.0 * n / std::accumulate(scratch.begin(), scratch.begin() + n, 0.0);
        };
        return {rate(one), rate(tenth), count};
    }

    std::deque<Frame> frames;
    std::vector<double> scratch;
    std::array<LowRates, 3> lows{};
    int64_t nextUpdate = 0;
    std::array<std::array<Sample, 3>, capacity> buckets{};
    int64_t latest = -1;
};
