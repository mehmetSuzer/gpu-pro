#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <glm/glm.hpp>
#include <vk_mem_alloc.h>

struct GpuScene;

class RayTracing
{
public:
    struct AccelerationStructureStats
    {
        uint32_t blasCount = 0;
        uint32_t tlasCount = 0;
        uint32_t triangleCount = 0;
        uint32_t instanceCount = 0;
        uint32_t opaqueTriangleCount = 0;
        VkDeviceSize blasBytes = 0;
        VkDeviceSize tlasBytes = 0;
        VkDeviceSize peakScratchBytes = 0;
        std::optional<double> blasBuildMilliseconds;
        std::optional<double> tlasBuildMilliseconds;
    };

    RayTracing(VkDevice device, VmaAllocator allocator, std::size_t frameCount);
    ~RayTracing();
    RayTracing(const RayTracing&) = delete;
    RayTracing& operator=(const RayTracing&) = delete;

    bool Initialize(VkPhysicalDevice physicalDevice, uint32_t queueFamilyIndex, VkQueue queue, VkCommandBuffer commandBuffer,
        const GpuScene& scene, const glm::mat4& model,
        VkDescriptorSetLayout textureLayout, VkDescriptorSet textures, VkShaderModule shader);
    bool Resize(VkExtent2D extent);
    void Record(VkCommandBuffer commandBuffer, std::size_t frameIndex, VkExtent2D extent,
        VkRect2D area, const glm::mat4& viewProjection, const glm::vec3& light, bool shadowsEnabled, VkDeviceAddress walk);

    VkPipelineLayout PresentLayout() const { return presentLayout; }
    VkDescriptorSet PresentSet(std::size_t frameIndex) const { return frames[frameIndex].presentSet; }
    const AccelerationStructureStats& GetAccelerationStructureStats() const { return accelerationStats; }

private:
    struct Buffer
    {
        explicit Buffer(VmaAllocator allocator) : allocator(allocator) {}
        ~Buffer();
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;

        bool Create(VkDeviceSize size, VkBufferUsageFlags usage, VmaAllocationInfo* mapping = nullptr);
        VkDeviceAddress Address(VkDevice device) const;

        VmaAllocator allocator;
        VkBuffer handle = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
    };

    struct Frame
    {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkDescriptorSet traceSet = VK_NULL_HANDLE;
        VkDescriptorSet presentSet = VK_NULL_HANDLE;
        bool initialized = false;
    };

    bool BuildScene(VkQueue queue, VkCommandBuffer commandBuffer, const GpuScene& scene, const glm::mat4& model, VkDeviceSize scratchAlignment);
    bool CreateDescriptors(VkDescriptorSetLayout textureLayout);
    bool CreatePipeline(const VkPhysicalDeviceRayTracingPipelinePropertiesKHR& properties, VkShaderModule shader);
    std::optional<double> ReadDuration(uint32_t firstQuery) const;
    void DestroyTarget(Frame& frame);

    VkDevice device;
    VmaAllocator allocator;
    std::vector<Frame> frames;
    Buffer blasStorage;
    Buffer tlasStorage;
    Buffer shaderTable;
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    AccelerationStructureStats accelerationStats;
    VkQueryPool timestampPool = VK_NULL_HANDLE;
    uint32_t timestampValidBits = 0;
    float timestampPeriod = 0.0f;
    VkDeviceAddress sceneAddress = 0;
    VkDescriptorSet textureSet = VK_NULL_HANDLE;
    VkExtent2D maxTargetExtent{};
    VkExtent2D targetExtent{};
    VkExtent2D maxDispatchExtent{};
    uint32_t maxDispatchInvocations = 0;
    VkStridedDeviceAddressRegionKHR raygenRegion{};
    VkStridedDeviceAddressRegionKHR missRegion{};
    VkStridedDeviceAddressRegionKHR hitRegion{};
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout traceSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout presentSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout traceLayout = VK_NULL_HANDLE;
    VkPipelineLayout presentLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    PFN_vkCreateAccelerationStructureKHR createAccelerationStructure = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroyAccelerationStructure = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR getBuildSizes = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR getAccelerationStructureAddress = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmdBuild = nullptr;
    PFN_vkCreateRayTracingPipelinesKHR createRayTracingPipelines = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR getShaderGroupHandles = nullptr;
    PFN_vkCmdTraceRaysKHR cmdTrace = nullptr;
};
