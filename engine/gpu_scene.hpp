#pragma once

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

#include "buffer.hpp"
#include "image.hpp"
#include "model.hpp"
#include "upload_context.hpp"

// Texture slots that always exist, so every material can reference a valid texture.
constexpr uint32_t whiteTextureIndex = 0;      // used when a material has no colour/metallic-roughness/emissive texture
constexpr uint32_t flatNormalTextureIndex = 1; // used when a material has no normal texture

// Material as seen by shaders (all backends). Must match `Material` in the shader code.
// Shaders read it through a buffer device address, which Slang lays out like C++ ("natural" layout).
struct GpuMaterial
{
    glm::vec4 baseColour;              // offset  0
    glm::vec3 emissive;                // offset 16
    float metallic;                    // offset 28
    float roughness;                   // offset 32
    float alphaCutoff;                 // offset 36
    uint32_t alphaMode;                // offset 40, see AlphaMode
    uint32_t isDoubleSided;            // offset 44
    uint32_t baseColourTexture;        // offset 48, index into the scene's texture array
    uint32_t metallicRoughnessTexture; // offset 52
    uint32_t normalTexture;            // offset 56
    uint32_t emissiveTexture;          // offset 60
};
static_assert(sizeof(GpuMaterial) == 64);

// GPU copy of a Scene. Vertex and index buffers are usable as vertex/index buffers (rasteriser),
// storage buffers through their device address (software ray tracing) and acceleration structure
// build input (hardware ray tracing). Move-only; call DestroyScene before the device is destroyed.
struct GpuScene
{
    Buffer vertexBuffer{};
    Buffer indexBuffer{};
    Buffer materialBuffer{};
    Buffer triangleMaterialBuffer{};
    Buffer sceneDataBuffer{};
    uint32_t opaqueTriangleCount = 0;
    glm::vec3 boundsMin{};
    glm::vec3 boundsMax{};
    std::vector<Image> textures{};
    VkSampler sampler = VK_NULL_HANDLE;

    std::vector<Mesh> meshes{};
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    uint32_t materialCount = 0;
};

// Packs opaque indices first, keeping the CPU and GPU triangle IDs in sync.
bool UploadScene(const UploadContext& context, Scene& scene, GpuScene& gpuSceneOut) noexcept;
void DestroyScene(const UploadContext& context, GpuScene& gpuScene) noexcept;
