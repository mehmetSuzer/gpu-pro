#pragma once

#include <cstdint>
#include <span>

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>

#include "buffer.hpp"
#include "bvh.hpp"
#include "gpu_scene.hpp"
#include "image.hpp"
#include "upload_context.hpp"

// Full-resolution brute force is impractical on large scenes. Bound the work
// per dispatch, and use the same ray grid on both sides of an RT comparison.
VkExtent2D BruteForceExtent(VkExtent2D extent, uint32_t triangles) noexcept;

struct SoftwareRT
{
    Image outputImage{}; // written by the compute shader, same size as the swapchain
    VkDescriptorSetLayout outputSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet outputSet = VK_NULL_HANDLE;
    VkDescriptorSet textureSet = VK_NULL_HANDLE; // the rasteriser's, not owned
    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    Buffer bvh;
    uint32_t nodeCount = 0;
    uint32_t opaqueTriangleCount = 0;
    VkDeviceAddress sceneAddress = 0;
    VkDescriptorSetLayout presentSetLayout = VK_NULL_HANDLE;
    VkDescriptorSet presentSet = VK_NULL_HANDLE;
};

// What changes from frame to frame. The matrices and the light are the rasteriser's, so both backends render the same view.
struct SoftwareRTFrame
{
    glm::mat4 modelMatrix{ 1.0f };
    glm::mat4 viewMatrix{ 1.0f };
    glm::mat4 projectionMatrix{ 1.0f };
    bool shadowsEnabled = true;
    bool useBvh = true;
    glm::vec3 lightPosition{ 0.0f }; // world space
    VkDeviceAddress walk = 0;
    VkExtent2D extent{};
};

bool CreateSoftwareRT(const UploadContext& context, VkExtent2D extent, std::span<const BvhNode> nodes, const GpuScene& scene,
    VkDescriptorSetLayout textureSetLayout, VkDescriptorSet textureSet, SoftwareRT& softwareRTOut) noexcept;

// Recreates the output image at the new size. The GPU must be idle, because the descriptor set is rewritten.
bool ResizeSoftwareRT(const UploadContext& context, VkExtent2D extent, SoftwareRT& softwareRT) noexcept;

// Produces a sampled image for the same fullscreen pass as hardware tracing.
void RecordSoftwareRT(VkCommandBuffer commandBuffer, const SoftwareRT& softwareRT,
    VkRect2D area, const SoftwareRTFrame& frame) noexcept;

void DestroySoftwareRT(const UploadContext& context, SoftwareRT& softwareRT) noexcept;
