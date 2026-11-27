#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "vertex.hpp"

// How the alpha channel of a material is interpreted (same meaning as glTF's alphaMode).
enum class AlphaMode : uint32_t
{
    Opaque, // alpha is ignored
    Mask,   // alpha-tested: fragments/rays with alpha < alphaCutoff are discarded (leaves, fences, ...)
    Blend,  // semi-transparent
};

// A material describes how a surface looks. Fields follow the glTF metallic-roughness model;
// OBJ materials are converted to it. Texture paths are absolute or relative to the working
// directory, and empty when the material has no such texture.
struct Material
{
    glm::vec4 baseColour = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f); // rgb colour, a = opacity
    float metallic = 0.0f;
    float roughness = 1.0f;
    glm::vec3 emissive = glm::vec3(0.0f, 0.0f, 0.0f);

    AlphaMode alphaMode = AlphaMode::Opaque;
    float alphaCutoff = 0.5f;
    bool isDoubleSided = false;

    std::string baseColourTexturePath{};        // rgb = colour, a = opacity (used for alpha testing)
    std::string metallicRoughnessTexturePath{}; // glTF convention: g = roughness, b = metallic
    std::string normalTexturePath{};
    std::string emissiveTexturePath{};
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
// of the vertex buffer. Vertices are in world space (node transforms are already applied).
struct Scene
{
    std::vector<Vertex> vertices{};
    std::vector<uint32_t> indices{};
    std::vector<Mesh> meshes{};
    std::vector<Material> materials{};
};

bool LoadOBJ(const std::string& path, Scene& sceneOut) noexcept;
bool LoadGLTF(const std::string& path, Scene& sceneOut) noexcept;

// Picks the loader from the file extension (.obj, .gltf, .glb).
bool LoadScene(const std::string& path, Scene& sceneOut) noexcept;
