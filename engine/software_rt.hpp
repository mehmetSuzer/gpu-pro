#pragma once

#include <cstdint>

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>

#include "buffer.hpp"
#include "gpu_scene.hpp"
#include "image.hpp"
#include "upload_context.hpp"

// Software ray tracing backend: a compute shader (shaders/raytrace.slang) writes every pixel into a storage image,
// which is then copied (blitted) to the swapchain image. Unlike the hardware backend, it uses no ray tracing
// hardware: ray generation, traversal and intersection are all written by hand in the shader.
// Call DestroySoftwareRT before the device is destroyed.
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

    // The scene as the shader sees it. The buffers point into the GpuScene, which must outlive this object.
    Buffer triangleMaterialBuffer{}; // material index of each triangle
    Buffer sceneDataBuffer{};        // addresses of the scene's buffers (SceneData in software_rt.cpp)
    uint32_t triangleCount = 0;      // 0 if the scene is too large to trace without an acceleration structure
};

// What changes from frame to frame. The matrices and the light are the rasteriser's, so both backends render the same view.
struct SoftwareRTFrame
{
    glm::mat4 modelMatrix{ 1.0f };
    glm::mat4 viewMatrix{ 1.0f };
    glm::mat4 projectionMatrix{ 1.0f };
    glm::vec3 lightPosition{ 0.0f }; // world space
};

// `swapchainFormat` is only used to check that the output image can be blitted to the swapchain.
// `textureSetLayout` / `textureSet` are the rasteriser's descriptor set of scene textures, which the shader samples too.
bool CreateSoftwareRT(const UploadContext& context, VkExtent2D extent, VkFormat swapchainFormat, const GpuScene& scene,
    VkDescriptorSetLayout textureSetLayout, VkDescriptorSet textureSet, SoftwareRT& softwareRTOut) noexcept;

// Recreates the output image at the new size. The GPU must be idle, because the descriptor set is rewritten.
bool ResizeSoftwareRT(const UploadContext& context, VkExtent2D extent, SoftwareRT& softwareRT) noexcept;

// Records the compute dispatch and the blit to `swapchainImage`, and leaves the swapchain image in
// VK_IMAGE_LAYOUT_PRESENT_SRC_KHR. The swapchain image's acquire semaphore must be waited on, and the render-complete
// semaphore signalled, at VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT: the barriers chain to that stage.
void RecordSoftwareRT(VkCommandBuffer commandBuffer, const SoftwareRT& softwareRT, VkImage swapchainImage, VkExtent2D swapchainExtent,
    const SoftwareRTFrame& frame) noexcept;

void DestroySoftwareRT(const UploadContext& context, SoftwareRT& softwareRT) noexcept;
