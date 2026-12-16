#pragma once

#include <glm/glm.hpp>
#include <cstddef>
#include "bvh.hpp"

struct Scene;

// Mirror base is on the floor, facing +X. Bounds limit horizontal movement.
struct WalkPreset
{
    const char* id;
    const char* title;
    const char* path;
    glm::vec3 mirror;
    float scale;
    glm::vec4 bounds; // world-space min XZ, max XZ
};

inline constexpr WalkPreset walkPresets[]{
    {"sponza", "Sponza", MODELS_DIR "/Sponza/Sponza.gltf", {-1.5f, -0.019f, -0.39f}, 0.94f, {-9.2f, -4.5f, 8.3f, 3.9f}},
    {"sibenik", "Sibenik", MODELS_DIR "/sibenik/sibenik.obj", {-4.0f, -15.3f, 0.0f}, 1.0f, {-18.f, -3.4f, 3.6f, 3.4f}},
    {"breakfast", "Breakfast Room", MODELS_DIR "/breakfast_room/breakfast_room.obj", {-3.6f, -1.42f, 5.2f}, 1.55f, {-5.7f, -3.9f, 4.5f, 9.3f}},
};

// Matches shaders/walk_data.slangh. Stored alongside the raster uniforms
// so one submission can render both kinds of pane.
struct WalkData
{
    glm::vec4 player; // foot position, scale
    glm::vec4 facing; // forward XZ, third-person flag, puddles enabled
    glm::vec4 mirror; // base position, mirror enabled
    uint32_t reflections;
};
static_assert(offsetof(WalkData, reflections) == 48);

struct WalkView
{
    glm::mat4 view;
    bool showBody;
};

// Keep the GPU tracer's BVH in CPU memory only for walkthroughs.
class WalkMap
{
public:
    void Build(const Scene& scene, const WalkPreset& preset, std::vector<BvhNode> nodes);
    glm::vec3 Move(glm::vec3 feet, glm::vec3 delta, bool mirror) const;
    WalkView View(glm::vec3 feet, const glm::mat4& rotation, bool thirdPerson, bool mirror) const;
    float Scale() const { return level->scale; }

private:
    float Cast(glm::vec3 origin, glm::vec3 direction, float limit, bool mirror) const;
    std::vector<BvhNode> nodes;
    std::vector<glm::vec3> positions;
    std::vector<uint32_t> indices;
    const WalkPreset* level = nullptr;
    float ceiling = 0;
};

struct WalkPlayer
{
    glm::vec3 feet{};
    float velocity = 0;
    bool hovering = false;

    void Update(const WalkMap& map, glm::vec3 horizontal, float lift, bool jump, bool mirror, float dt);
};
