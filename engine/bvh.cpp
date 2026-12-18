#include "bvh.hpp"
#include "model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>

namespace
{
struct Bounds
{
    glm::vec3 lo{std::numeric_limits<float>::max()};
    glm::vec3 hi{std::numeric_limits<float>::lowest()};

    void Add(const Bounds& b)
    {
        lo = glm::min(lo, b.lo);
        hi = glm::max(hi, b.hi);
    }

    float Area() const
    {
        const auto d = hi - lo;
        return d.x * d.y + d.y * d.z + d.z * d.x;
    }
};

struct Bin
{
    Bounds bounds;
    uint32_t count = 0;
};

// Estimate traversal cost from the area of each child's bounds and the number
// of primitives it contains. Avoid grouping large walls with small props.
size_t Split(std::span<uint32_t> ids, const std::vector<glm::vec3>& centers,
    const std::vector<Bounds>& bounds, unsigned depth)
{
    Bounds range;
    for (auto id : ids) range.Add({centers[id], centers[id]});
    const auto size = range.hi - range.lo;
    constexpr int bins = 12;
    const auto bucket = [&](uint32_t id, int axis) {
        const float u = (centers[id][axis] - range.lo[axis]) / size[axis];
        return std::clamp(int(u * bins), 0, bins - 1);
    };
    float best = std::numeric_limits<float>::max();
    int bestAxis = -1, split = 0;
    if (ids.size() > 4 && depth < 40)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            if (!(size[axis] > 1e-8f) || !std::isfinite(size[axis])) continue;
            std::array<Bin, bins> groups{};
            for (auto id : ids)
            {
                auto& group = groups[bucket(id, axis)];
                group.bounds.Add(bounds[id]);
                ++group.count;
            }
            std::array<float, bins> suffix{};
            Bin right;
            for (int i = bins - 1; i > 0; --i)
            {
                right.bounds.Add(groups[i].bounds);
                right.count += groups[i].count;
                if (right.count) suffix[i] = right.bounds.Area() * right.count;
            }
            Bin left;
            for (int i = 0; i < bins - 1; ++i)
            {
                left.bounds.Add(groups[i].bounds);
                left.count += groups[i].count;
                if (!left.count || left.count == ids.size()) continue;
                const float cost = left.bounds.Area() * left.count + suffix[i + 1];
                if (cost < best)
                {
                    best = cost;
                    bestAxis = axis;
                    split = i;
                }
            }
        }
    }
    if (bestAxis >= 0)
    {
        const auto pivot = std::partition(ids.begin(), ids.end(),
            [&](uint32_t id) { return bucket(id, bestAxis) <= split; });
        return size_t(pivot - ids.begin());
    }
    // Bound recursion even for coincident centers or extremely uneven splits.
    int axis = size.y > size.x ? 1 : 0;
    if (size.z > size[axis]) axis = 2;
    const auto mid = ids.size() / 2;
    std::nth_element(ids.begin(), ids.begin() + mid, ids.end(),
        [&](auto a, auto b) { return centers[a][axis] < centers[b][axis]; });
    return mid;
}
}

std::vector<BvhNode> BuildBvh(const Scene& scene)
{
    const auto count = scene.indices.size() / 3;
    if (!count || count > UINT32_MAX / 2)
        return {};
    std::vector<uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<BvhNode> nodes;
    nodes.reserve(2 * count - 1);
    const auto vertex = [&](uint32_t t, size_t i) {
        return scene.vertices[scene.indices[3ull * t + i]].position;
    };
    std::vector<glm::vec3> centers(count);
    std::vector<Bounds> bounds(count);
    for (auto t : order)
    {
        const auto a = vertex(t, 0), b = vertex(t, 1), c = vertex(t, 2);
        centers[t] = a / 3.f + b / 3.f + c / 3.f;
        bounds[t] = {glm::min(a, glm::min(b, c)), glm::max(a, glm::max(b, c))};
    }

    const auto build = [&](auto&& self, std::span<uint32_t> ids, unsigned depth) -> void {
        const size_t index = nodes.size();
        nodes.emplace_back();
        glm::vec3 lo, hi;
        uint32_t triangle = UINT32_MAX;
        if (ids.size() == 1)
        {
            triangle = ids.front();
            lo = bounds[triangle].lo;
            hi = bounds[triangle].hi;
            // Expand flat and very thin boxes to tolerate floating-point roundoff.
            const auto pad = 1e-6f * (1.0f + glm::max(glm::abs(lo), glm::abs(hi)));
            lo -= pad;
            hi += pad;
        }
        else
        {
            const auto mid = Split(ids, centers, bounds, depth);
            self(self, ids.first(mid), depth + 1);
            const size_t right = nodes.size();
            self(self, ids.subspan(mid), depth + 1);
            lo = glm::min(nodes[index + 1].lower, nodes[right].lower);
            hi = glm::max(nodes[index + 1].upper, nodes[right].upper);
        }
        nodes[index] = {lo, static_cast<uint32_t>(nodes.size()), hi, triangle};
    };
    build(build, std::span<uint32_t>(order), 0);
    return nodes;
}
