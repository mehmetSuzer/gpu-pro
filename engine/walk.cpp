#include "walk.hpp"
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <glm/gtc/matrix_transform.hpp>

namespace
{
constexpr float bodyHeight = 1.81f;
constexpr float radius = 0.29f;

bool overlaps(const BvhNode& node, glm::vec3 origin, glm::vec3 direction, float farT)
{
    float nearT = 0;
    for (int i = 0; i < 3; ++i)
    {
        if (std::abs(direction[i]) < 1e-7f)
        {
            if (origin[i] < node.lower[i] || origin[i] > node.upper[i]) return false;
            continue;
        }
        const float a = (node.lower[i] - origin[i]) / direction[i];
        const float b = (node.upper[i] - origin[i]) / direction[i];
        nearT = std::max(nearT, std::min(a, b));
        farT = std::min(farT, std::max(a, b));
        if (nearT > farT) return false;
    }
    return true;
}
}

void WalkMap::Build(const Scene& scene, const WalkPreset& preset, std::vector<BvhNode> tree)
{
    level = &preset;
    nodes = std::move(tree);
    positions.clear();
    positions.reserve(scene.vertices.size());
    ceiling = preset.mirror.y + bodyHeight * preset.scale;
    for (const auto& vertex : scene.vertices)
    {
        positions.push_back(vertex.position);
        ceiling = std::max(ceiling, vertex.position.y);
    }
    indices = scene.indices;
}

// Nearest two-sided triangle along a finite ray. The analytic mirror is the
// only solid walking obstacle that isn't part of the static triangle tree.
float WalkMap::Cast(glm::vec3 origin, glm::vec3 direction, float limit, bool mirror) const
{
    if (mirror && std::abs(direction.x) > 1e-7f)
    {
        const float t = (level->mirror.x - origin.x) / direction.x;
        const auto local = (origin + t * direction - level->mirror) / Scale();
        if (t > 0 && t < limit && std::abs(local.z) < 1.23f && local.y >= 0 && local.y < 2.34f)
            limit = t;
    }
    for (size_t cursor = 0; cursor < nodes.size();)
    {
        const auto& node = nodes[cursor++];
        if (!overlaps(node, origin, direction, limit))
        {
            cursor = node.skip;
            continue;
        }
        if (node.triangle == UINT32_MAX) continue;
        const auto i = size_t(node.triangle) * 3;
        const auto a = positions[indices[i]];
        const auto ab = positions[indices[i + 1]] - a;
        const auto ac = positions[indices[i + 2]] - a;
        const auto p = glm::cross(direction, ac);
        const float det = glm::dot(ab, p);
        if (std::abs(det) < 1e-8f) continue;
        const auto s = origin - a;
        const float u = glm::dot(s, p) / det;
        if (u < 0 || u > 1) continue;
        const auto q = glm::cross(s, ab);
        const float v = glm::dot(direction, q) / det;
        if (v < 0 || u + v > 1) continue;
        const float t = glm::dot(ac, q) / det;
        if (t >= 0 && t < limit) limit = t;
    }
    return limit;
}

glm::vec3 WalkMap::Move(glm::vec3 feet, glm::vec3 delta, bool mirror) const
{
    const float scale = Scale();
    // Slide along walls by moving independently on each horizontal axis.
    for (int axis : {0, 2})
    {
        if (delta[axis] == 0) continue;
        glm::vec3 dir(0);
        dir[axis] = glm::sign(delta[axis]);
        float reach = std::abs(delta[axis]) + radius * scale;
        for (float height : {0.15f, 0.72f, 1.18f, 1.62f})
            reach = Cast(feet + glm::vec3(0, height * scale, 0), dir, reach, mirror);
        feet[axis] += dir[axis] * std::max(0.f, reach - radius * scale);
        feet[axis] = glm::clamp(feet[axis], level->bounds[axis / 2], level->bounds[axis / 2 + 2]);
    }
    if (delta.y != 0)
    {
        // Start slightly inside the body to detect a floor even at rest.
        const glm::vec3 dir(0, glm::sign(delta.y), 0);
        const float inset = 0.04f * scale;
        const auto start = feet + glm::vec3(0, delta.y > 0 ? bodyHeight * scale : 0.f, 0) - dir * inset;
        float reach = std::abs(delta.y) + inset;
        for (float side : {0.f, -0.15f, 0.15f})
        {
            reach = Cast(start + glm::vec3(side * scale, 0, 0), dir, reach, mirror);
            if (side != 0)
                reach = Cast(start + glm::vec3(0, 0, side * scale), dir, reach, mirror);
        }
        feet.y += dir.y * std::max(0.f, reach - inset);
        feet.y = glm::clamp(feet.y, level->mirror.y, ceiling - bodyHeight * scale);
    }
    return feet;
}

WalkView WalkMap::View(glm::vec3 feet, const glm::mat4& rotation, bool thirdPerson, bool mirror) const
{
    const float scale = Scale();
    if (thirdPerson)
    {
        // Orbit on the view axis. Shortening the boom never shifts the avatar sideways.
        const float pitch = std::asin(glm::clamp(-rotation[1][2], -1.f, 1.f));
        const float floorClearance = (feet.y - level->mirror.y) / scale + 0.72f;
        const float maxPitch = std::asin(glm::clamp(floorClearance / 3.35f, 0.f, 1.f));
        const float orbitPitch = glm::clamp(pitch - 0.21f, -1.40f, maxPitch);
        const auto orbit = glm::rotate(glm::mat4(1), pitch - orbitPitch, glm::vec3(1, 0, 0)) * rotation;
        const auto back = glm::vec3(glm::transpose(orbit)[2]);
        // Compensate for perspective when looking down toward the feet.
        const auto target = feet + glm::vec3(0, (0.90f + 0.25f * back.y) * scale, 0);
        const float margin = 0.18f * scale;
        const float distance = Cast(target, back, 3.1f * scale + margin, mirror) - margin;
        if (distance > 1.05f * scale)
            return {glm::translate(orbit, -(target + back * distance)), true};
    }
    const auto eye = feet + glm::vec3(0, 1.55f * scale, 0);
    return {glm::translate(rotation, -eye), false};
}

void WalkPlayer::Update(const WalkMap& map, glm::vec3 horizontal, float lift, bool jump, bool mirror, float dt)
{
    const float scale = map.Scale();
    const float epsilon = 1e-5f * scale;
    const auto supported = [&] {
        return map.Move(feet, {0, -0.005f * scale, 0}, mirror).y >= feet.y - epsilon;
    };

    // Lift is a manual height control. Landing restores gravity and jumping.
    if (lift != 0)
    {
        hovering = true;
        velocity = 0;
    }
    else if (jump && velocity <= 0 && supported())
    {
        hovering = false;
        velocity = 4.6f;
    }

    auto delta = horizontal * (2.35f * scale * dt);
    if (hovering)
        delta.y = lift * 2.35f * scale * dt;
    else
    {
        constexpr float gravity = 12.0f;
        delta.y = (velocity - 0.5f * gravity * dt) * scale * dt;
        velocity -= gravity * dt;
    }

    const float oldY = feet.y;
    feet = map.Move(feet, delta, mirror);
    if (std::abs(feet.y - (oldY + delta.y)) > epsilon || (delta.y < 0 && feet.y == oldY))
    {
        velocity = 0;
        if (delta.y < 0) hovering = false;
    }
}
