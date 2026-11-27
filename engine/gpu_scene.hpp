#pragma once

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>
#include <vma/vk_mem_alloc.h>

#include "model.hpp"

// Vulkan objects needed to upload data to the GPU.
struct UploadContext
{
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
};

struct GpuBuffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceAddress deviceAddress = 0;
    VkDeviceSize size = 0;
};

struct GpuTexture
{
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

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
// build input (hardware ray tracing).
struct GpuScene
{
    GpuBuffer vertexBuffer{};
    GpuBuffer indexBuffer{};
    GpuBuffer materialBuffer{};
    std::vector<GpuTexture> textures{};
    VkSampler sampler = VK_NULL_HANDLE;

    std::vector<Mesh> meshes{};
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
};

bool UploadScene(const UploadContext& context, const Scene& scene, GpuScene& gpuSceneOut) noexcept;
void DestroyScene(const UploadContext& context, GpuScene& gpuScene) noexcept;
