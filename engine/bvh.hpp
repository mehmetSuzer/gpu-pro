#pragma once

#include <cstdint>
#include <vector>
#include <glm/vec3.hpp>

struct Scene;

// Preorder layout. A missed box jumps directly past its entire subtree.
// Leaves retain the original triangle ID for index and material lookups.
struct BvhNode
{
    glm::vec3 lower;
    uint32_t skip;
    glm::vec3 upper;
    uint32_t triangle;
};

std::vector<BvhNode> BuildBvh(const Scene& scene);
