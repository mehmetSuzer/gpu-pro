#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "vertex.hpp"

// A material describes how a surface looks. Only the fields needed so far are filled in;
// alpha testing (shadow transparency) and roughness/metallic (reflections) will be added
// together with the glTF loader.
struct Material
{
    glm::vec3 baseColour = glm::vec3(1.0f, 1.0f, 1.0f);
    std::string baseColourTexturePath{};
};

// A contiguous range of the scene's index buffer that is drawn with a single material.
struct Mesh
{
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    uint32_t materialIndex = 0;
};

// CPU-side scene data shared by every rendering backend (rasteriser, hardware RT, software RT).
// All meshes share one vertex buffer and one index buffer; indices are relative to the start
// of the vertex buffer.
struct Scene
{
    std::vector<Vertex> vertices{};
    std::vector<uint32_t> indices{};
    std::vector<Mesh> meshes{};
    std::vector<Material> materials{};
};

bool LoadOBJ(const std::string& path, Scene& sceneOut) noexcept;
