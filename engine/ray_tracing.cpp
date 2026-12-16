#include "ray_tracing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#include "error.hpp"
#include "log.hpp"
#include "vertex.hpp"
#include "gpu_scene.hpp"

namespace
{
constexpr VkFormat targetFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkImageUsageFlags targetUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
constexpr VkShaderStageFlags frameStages = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
constexpr uint32_t timestampsPerPass = 2;
constexpr uint32_t blasTimestamp = 0;
constexpr uint32_t tlasTimestamp = blasTimestamp + timestampsPerPass;
constexpr uint32_t buildQueryCount = tlasTimestamp + timestampsPerPass;

struct FrameData
{
    glm::mat4 inverseViewProjection;
    glm::vec4 lightPosition;
    glm::uvec4 dispatch;
    VkDeviceAddress scene;
    uint32_t shadowsEnabled;
    uint32_t opaqueTriangleCount;
    VkDeviceAddress walk;
};
static_assert(offsetof(FrameData, lightPosition) == 64 && offsetof(FrameData, dispatch) == 80
    && offsetof(FrameData, scene) == 96 && offsetof(FrameData, shadowsEnabled) == 104
    && offsetof(FrameData, opaqueTriangleCount) == 108 && offsetof(FrameData, walk) == 112 && sizeof(FrameData) <= 128);
static_assert(offsetof(Vertex, position) == 0);

VkDeviceSize AlignUp(VkDeviceSize size, VkDeviceSize alignment)
{
    return ((size + alignment - 1) / alignment) * alignment;
}
}

RayTracing::RayTracing(VkDevice deviceHandle, VmaAllocator memoryAllocator, std::size_t frameCount)
    : device(deviceHandle), allocator(memoryAllocator), frames(frameCount),
      blasStorage(allocator), tlasStorage(allocator), shaderTable(allocator)
{
}

RayTracing::~RayTracing()
{
    vkDestroyQueryPool(device, timestampPool, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, traceLayout, nullptr);
    vkDestroyPipelineLayout(device, presentLayout, nullptr);
    vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(device, traceSetLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, presentSetLayout, nullptr);
    for (Frame& frame : frames)
        DestroyTarget(frame);
    if (tlas)
        destroyAccelerationStructure(device, tlas, nullptr);
    if (blas)
        destroyAccelerationStructure(device, blas, nullptr);
}

RayTracing::Buffer::~Buffer()
{
    if (handle)
        vmaDestroyBuffer(allocator, handle, allocation);
}

bool RayTracing::Buffer::Create(VkDeviceSize size, VkBufferUsageFlags usage, VmaAllocationInfo* mapping)
{
    const VkBufferCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
    };
    const VmaAllocationCreateInfo memory{
        .flags = mapping ? VmaAllocationCreateFlags{VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                    VMA_ALLOCATION_CREATE_MAPPED_BIT} : VmaAllocationCreateFlags{0},
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    return vkCheckErrors(vmaCreateBuffer(allocator, &info, &memory, &handle, &allocation, mapping))
        == VK_SUCCESS;
}

VkDeviceAddress RayTracing::Buffer::Address(VkDevice device) const
{
    const VkBufferDeviceAddressInfo info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = handle,
    };
    return vkGetBufferDeviceAddress(device, &info);
}

bool RayTracing::Initialize(VkPhysicalDevice physicalDevice, uint32_t queueFamilyIndex,
    VkQueue queue, VkCommandBuffer commandBuffer,
    const GpuScene& scene, const glm::mat4& model,
    VkDescriptorSetLayout textureLayout, VkDescriptorSet textures, VkShaderModule shader)
{
    createAccelerationStructure = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
        vkGetDeviceProcAddr(device, "vkCreateAccelerationStructureKHR"));
    destroyAccelerationStructure = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
        vkGetDeviceProcAddr(device, "vkDestroyAccelerationStructureKHR"));
    getBuildSizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
        vkGetDeviceProcAddr(device, "vkGetAccelerationStructureBuildSizesKHR"));
    getAccelerationStructureAddress = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
        vkGetDeviceProcAddr(device, "vkGetAccelerationStructureDeviceAddressKHR"));
    cmdBuild = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
        vkGetDeviceProcAddr(device, "vkCmdBuildAccelerationStructuresKHR"));
    createRayTracingPipelines = reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(
        vkGetDeviceProcAddr(device, "vkCreateRayTracingPipelinesKHR"));
    getShaderGroupHandles = reinterpret_cast<PFN_vkGetRayTracingShaderGroupHandlesKHR>(
        vkGetDeviceProcAddr(device, "vkGetRayTracingShaderGroupHandlesKHR"));
    cmdTrace = reinterpret_cast<PFN_vkCmdTraceRaysKHR>(vkGetDeviceProcAddr(device, "vkCmdTraceRaysKHR"));
    if (!createAccelerationStructure || !destroyAccelerationStructure || !getBuildSizes ||
        !getAccelerationStructureAddress || !cmdBuild || !createRayTracingPipelines || !getShaderGroupHandles || !cmdTrace)
        return false;

    VkPhysicalDeviceAccelerationStructurePropertiesKHR accelerationProperties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
    };
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rayProperties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR,
        .pNext = &accelerationProperties,
    };
    VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &rayProperties};
    vkGetPhysicalDeviceProperties2(physicalDevice, &properties);

    const auto dispatchLimit = [&](uint32_t axis) {
        const auto& limits = properties.properties.limits;
        const uint64_t axisLimit = uint64_t{limits.maxComputeWorkGroupCount[axis]} * limits.maxComputeWorkGroupSize[axis];
        return static_cast<uint32_t>(std::min<uint64_t>(axisLimit, rayProperties.maxRayDispatchInvocationCount));
    };
    maxDispatchInvocations = rayProperties.maxRayDispatchInvocationCount;
    maxDispatchExtent = {dispatchLimit(0), dispatchLimit(1)};

    const auto vertexCount = scene.vertexCount;
    const auto indexCount = scene.indexCount;
    VkFormatProperties formatProperties{};
    vkGetPhysicalDeviceFormatProperties(physicalDevice, VK_FORMAT_R32G32B32_SFLOAT, &formatProperties);
    VkImageFormatProperties imageProperties{};
    if (vkGetPhysicalDeviceImageFormatProperties(physicalDevice, targetFormat, VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL, targetUsage, 0, &imageProperties) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "ray tracing output requires an RGBA16F storage and sampled image");
        return false;
    }
    maxTargetExtent = {imageProperties.maxExtent.width, imageProperties.maxExtent.height};
    if (!(formatProperties.bufferFeatures & VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR))
    {
        Log::Error("VULKAN", "ray tracing acceleration structures do not support float3 mesh positions on this device");
        return false;
    }
    const bool mixed = scene.opaqueTriangleCount && scene.opaqueTriangleCount < indexCount / 3;
    if (!vertexCount || !indexCount || indexCount % 3 || indexCount / 3 > accelerationProperties.maxPrimitiveCount ||
        (mixed && accelerationProperties.maxGeometryCount < 2))
    {
        Log::Error("VULKAN", "mesh counts or size exceed the ray tracing geometry limits");
        return false;
    }

    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &familyCount, families.data());
    timestampValidBits = families[queueFamilyIndex].timestampValidBits;
    timestampPeriod = properties.properties.limits.timestampPeriod;
    if (timestampValidBits)
    {
        const VkQueryPoolCreateInfo queryPoolInfo{
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = buildQueryCount,
        };
        if (vkCheckErrors(vkCreateQueryPool(device, &queryPoolInfo, nullptr, &timestampPool)) != VK_SUCCESS)
            return false;
    }

    sceneAddress = scene.sceneDataBuffer.GetDeviceAddress();
    textureSet = textures;
    return BuildScene(queue, commandBuffer, scene, model,
               accelerationProperties.minAccelerationStructureScratchOffsetAlignment)
        && CreateDescriptors(textureLayout) && CreatePipeline(rayProperties, shader);
}

bool RayTracing::BuildScene(VkQueue queue, VkCommandBuffer commandBuffer, const GpuScene& scene, const glm::mat4& model, VkDeviceSize scratchAlignment)
{
    const auto vertexCount = scene.vertexCount;
    const auto indexCount = scene.indexCount;
    const auto meshAddress = scene.vertexBuffer.GetDeviceAddress();
    const auto indexAddress = scene.indexBuffer.GetDeviceAddress();
    if (!meshAddress || !indexAddress || meshAddress % sizeof(float) || indexAddress % sizeof(uint32_t))
    {
        Log::Error("VULKAN", "invalid acceleration structure mesh device address");
        return false;
    }
    const VkAccelerationStructureGeometryKHR triangles{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
        .geometry = {.triangles = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData = {.deviceAddress = meshAddress + offsetof(Vertex, position)},
            .vertexStride = sizeof(Vertex),
            .maxVertex = vertexCount - 1,
            .indexType = VK_INDEX_TYPE_UINT32,
            .indexData = {.deviceAddress = indexAddress},
        }},
    };
    const uint32_t triangleCount = indexCount / 3;
    const uint32_t opaque = scene.opaqueTriangleCount;
    const uint32_t masked = triangleCount - opaque;
    const uint32_t geometryCount = opaque && masked ? 2u : 1u;
    std::array geometries{triangles, triangles};
    if (opaque)
        geometries[0].flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    if (geometryCount == 2)
        geometries[1].geometry.triangles.indexData.deviceAddress += VkDeviceSize{opaque} * 3 * sizeof(uint32_t);
    const uint32_t primitiveCounts[]{opaque ? opaque : masked, masked};
    const VkAccelerationStructureBuildRangeInfoKHR blasRanges[]{
        {.primitiveCount = primitiveCounts[0]},
        {.primitiveCount = primitiveCounts[1]},
    };

    // Pad the buffers so the addresses passed to Vulkan can be aligned independently of their memory bindings.
    constexpr VkDeviceSize instanceAlignment = 16;
    Buffer instances(allocator);
    VmaAllocationInfo instanceMapping{};
    if (!instances.Create(sizeof(VkAccelerationStructureInstanceKHR) + instanceAlignment - 1,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            &instanceMapping))
        return false;
    const VkDeviceAddress instancesBase = instances.Address(device);
    if (!instancesBase || !instanceMapping.pMappedData)
    {
        Log::Error("VULKAN", "invalid acceleration structure instance buffer address or mapping");
        return false;
    }
    const VkDeviceAddress instancesAddress = AlignUp(instancesBase, instanceAlignment);
    const VkAccelerationStructureGeometryKHR instanceGeometry{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry = {.instances = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .data = {.deviceAddress = instancesAddress},
        }},
    };

    const auto prepare = [&](VkAccelerationStructureTypeKHR type, const VkAccelerationStructureGeometryKHR* geometry,
                             uint32_t count, const uint32_t* counts, Buffer& storage, VkAccelerationStructureKHR& handle,
                             VkAccelerationStructureBuildGeometryInfoKHR& build, VkDeviceSize& scratchSize) {
        build = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            .type = type,
            .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
            .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            .geometryCount = count,
            .pGeometries = geometry,
        };
        VkAccelerationStructureBuildSizesInfoKHR sizes{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
        };
        getBuildSizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, counts, &sizes);
        if (!storage.Create(sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT))
            return false;
        const VkAccelerationStructureCreateInfoKHR createInfo{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
            .buffer = storage.handle,
            .size = sizes.accelerationStructureSize,
            .type = type,
        };
        if (vkCheckErrors(createAccelerationStructure(device, &createInfo, nullptr, &handle)) != VK_SUCCESS)
            return false;
        build.dstAccelerationStructure = handle;
        scratchSize = sizes.buildScratchSize;
        return true;
    };

    VkAccelerationStructureBuildGeometryInfoKHR blasBuild{}, tlasBuild{};
    VkDeviceSize blasScratchSize = 0, tlasScratchSize = 0;
    constexpr uint32_t instanceCount = 1;
    if (!prepare(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, geometries.data(), geometryCount, primitiveCounts,
            blasStorage, blas, blasBuild, blasScratchSize) ||
        !prepare(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &instanceGeometry, 1, &instanceCount,
            tlasStorage, tlas, tlasBuild, tlasScratchSize))
        return false;

    const VkAccelerationStructureDeviceAddressInfoKHR addressInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = blas,
    };
    VkAccelerationStructureInstanceKHR instance{};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 4; ++column)
            instance.transform.matrix[row][column] = model[column][row];
    instance.mask = 0xff;
    instance.accelerationStructureReference = getAccelerationStructureAddress(device, &addressInfo);
    if (!instance.accelerationStructureReference)
    {
        Log::Error("VULKAN", "invalid bottom-level acceleration structure address");
        return false;
    }
    const VkDeviceSize instanceOffset = instancesAddress - instancesBase;
    std::memcpy(static_cast<std::byte*>(instanceMapping.pMappedData) + instanceOffset, &instance, sizeof(instance));
    if (vkCheckErrors(vmaFlushAllocation(allocator, instances.allocation, 0, VK_WHOLE_SIZE)) != VK_SUCCESS)
        return false;

    Buffer scratch(allocator);
    const VkDeviceSize scratchSize = std::max({blasScratchSize, tlasScratchSize, VkDeviceSize{1}});
    if (!scratch.Create(scratchSize + scratchAlignment - 1,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT))
        return false;
    const VkDeviceAddress scratchBase = scratch.Address(device);
    if (!scratchBase)
    {
        Log::Error("VULKAN", "invalid acceleration structure scratch buffer address");
        return false;
    }
    blasBuild.scratchData.deviceAddress = tlasBuild.scratchData.deviceAddress = AlignUp(scratchBase, scratchAlignment);

    const VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkCheckErrors(vkBeginCommandBuffer(commandBuffer, &begin)) != VK_SUCCESS)
        return false;
    if (timestampPool)
    {
        vkCmdResetQueryPool(commandBuffer, timestampPool, blasTimestamp, buildQueryCount);
        vkCmdWriteTimestamp2(commandBuffer, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, timestampPool, blasTimestamp);
    }
    const VkAccelerationStructureBuildRangeInfoKHR* range = blasRanges;
    cmdBuild(commandBuffer, 1, &blasBuild, &range);
    if (timestampPool)
        vkCmdWriteTimestamp2(commandBuffer, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            timestampPool, blasTimestamp + 1);

    // The TLAS reads the BLAS and reuses the scratch buffer.
    VkMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
    };
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &barrier,
    };
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
    if (timestampPool)
        vkCmdWriteTimestamp2(commandBuffer, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            timestampPool, tlasTimestamp);
    const VkAccelerationStructureBuildRangeInfoKHR tlasRange{.primitiveCount = instanceCount};
    range = &tlasRange;
    cmdBuild(commandBuffer, 1, &tlasBuild, &range);
    if (timestampPool)
        vkCmdWriteTimestamp2(commandBuffer, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            timestampPool, tlasTimestamp + 1);

    barrier.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
    if (vkCheckErrors(vkEndCommandBuffer(commandBuffer)) != VK_SUCCESS)
        return false;
    const VkCommandBufferSubmitInfo commandInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = commandBuffer,
    };
    const VkSubmitInfo2 submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &commandInfo,
    };
    if (vkCheckErrors(vkQueueSubmit2(queue, 1, &submit, VK_NULL_HANDLE)) != VK_SUCCESS ||
        vkCheckErrors(vkQueueWaitIdle(queue)) != VK_SUCCESS)
        return false;

    const auto allocatedBytes = [this](const Buffer& buffer) {
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(allocator, buffer.allocation, &info);
        return info.size;
    };
    accelerationStats = {
        .blasCount = 1,
        .tlasCount = 1,
        .triangleCount = triangleCount,
        .instanceCount = instanceCount,
        .opaqueTriangleCount = opaque,
        .blasBytes = allocatedBytes(blasStorage),
        .tlasBytes = allocatedBytes(tlasStorage),
        .peakScratchBytes = allocatedBytes(scratch),
        .blasBuildMilliseconds = ReadDuration(blasTimestamp),
        .tlasBuildMilliseconds = ReadDuration(tlasTimestamp),
    };
    return true;
}

bool RayTracing::CreateDescriptors(VkDescriptorSetLayout textureLayout)
{
    const std::array traceBindings{
        VkDescriptorSetLayoutBinding{0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR},
        VkDescriptorSetLayoutBinding{1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR},
    };
    const VkDescriptorSetLayoutBinding presentBinding{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT};
    VkDescriptorSetLayoutCreateInfo setInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(traceBindings.size()),
        .pBindings = traceBindings.data(),
    };
    if (vkCheckErrors(vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &traceSetLayout)) != VK_SUCCESS)
        return false;
    setInfo.bindingCount = 1;
    setInfo.pBindings = &presentBinding;
    if (vkCheckErrors(vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &presentSetLayout)) != VK_SUCCESS)
        return false;

    const uint32_t frameCount = static_cast<uint32_t>(frames.size());
    const std::array poolSizes{
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, frameCount},
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, frameCount},
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, frameCount},
    };
    const VkDescriptorPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2 * frameCount,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data(),
    };
    if (vkCheckErrors(vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool)) != VK_SUCCESS)
        return false;
    const std::array layouts{traceSetLayout, presentSetLayout};
    const VkDescriptorSetAllocateInfo allocate{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptorPool,
        .descriptorSetCount = static_cast<uint32_t>(layouts.size()),
        .pSetLayouts = layouts.data(),
    };
    const VkWriteDescriptorSetAccelerationStructureKHR accelerationDescriptor{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1,
        .pAccelerationStructures = &tlas,
    };
    for (Frame& frame : frames)
    {
        std::array<VkDescriptorSet, 2> sets{};
        if (vkCheckErrors(vkAllocateDescriptorSets(device, &allocate, sets.data())) != VK_SUCCESS)
            return false;
        frame.traceSet = sets[0];
        frame.presentSet = sets[1];
        const std::array writes{
            VkWriteDescriptorSet{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &accelerationDescriptor,
                .dstSet = frame.traceSet, .dstBinding = 0, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
        };
        vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
    const std::array traceLayouts{textureLayout, traceSetLayout};
    const VkPushConstantRange range{.stageFlags = frameStages, .size = sizeof(FrameData)};
    VkPipelineLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = traceLayouts.data(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    };
    if (vkCheckErrors(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &traceLayout)) != VK_SUCCESS)
        return false;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &presentSetLayout;
    const VkPushConstantRange presentRange{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(glm::vec4)};
    layoutInfo.pPushConstantRanges = &presentRange;
    return vkCheckErrors(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &presentLayout)) == VK_SUCCESS;
}

bool RayTracing::CreatePipeline(const VkPhysicalDeviceRayTracingPipelinePropertiesKHR& properties, VkShaderModule shader)
{
    const std::array stages{
        VkPipelineShaderStageCreateInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR, .module = shader, .pName = "rayGeneration"},
        VkPipelineShaderStageCreateInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_MISS_BIT_KHR, .module = shader, .pName = "miss"},
        VkPipelineShaderStageCreateInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, .module = shader, .pName = "closestHit"},
        VkPipelineShaderStageCreateInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR, .module = shader, .pName = "alphaTest"},
    };
    const std::array groups{
        VkRayTracingShaderGroupCreateInfoKHR{VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr,
            VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        VkRayTracingShaderGroupCreateInfoKHR{VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr,
            VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 1, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        VkRayTracingShaderGroupCreateInfoKHR{VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr,
            VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR, 2,
            3, VK_SHADER_UNUSED_KHR},
    };
    const VkRayTracingPipelineCreateInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
        .stageCount = static_cast<uint32_t>(stages.size()),
        .pStages = stages.data(),
        .groupCount = static_cast<uint32_t>(groups.size()),
        .pGroups = groups.data(),
        .maxPipelineRayRecursionDepth = 1,
        .layout = traceLayout,
    };
    if (vkCheckErrors(createRayTracingPipelines(device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline))
        != VK_SUCCESS)
        return false;

    const uint32_t handleSize = properties.shaderGroupHandleSize;
    const VkDeviceSize stride = AlignUp(handleSize, properties.shaderGroupHandleAlignment);
    const VkDeviceSize regionSpacing = AlignUp(stride, properties.shaderGroupBaseAlignment);
    std::vector<std::byte> handles(handleSize * groups.size());
    if (stride > properties.maxShaderGroupStride ||
        vkCheckErrors(getShaderGroupHandles(device, pipeline, 0, static_cast<uint32_t>(groups.size()),
            handles.size(), handles.data())) != VK_SUCCESS)
        return false;
    VmaAllocationInfo mapping{};
    const VkDeviceSize tableSize = regionSpacing * (groups.size() - 1) + stride;
    if (!shaderTable.Create(tableSize + properties.shaderGroupBaseAlignment - 1,
            VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, &mapping))
        return false;
    const VkDeviceAddress tableBase = shaderTable.Address(device);
    if (!tableBase || !mapping.pMappedData)
    {
        Log::Error("VULKAN", "invalid ray tracing shader binding table address or mapping");
        return false;
    }
    const VkDeviceAddress tableAddress = AlignUp(tableBase, properties.shaderGroupBaseAlignment);
    auto* table = static_cast<std::byte*>(mapping.pMappedData) + (tableAddress - tableBase);
    const std::array regions{&raygenRegion, &missRegion, &hitRegion};
    for (std::size_t i = 0; i < regions.size(); ++i)
    {
        const VkDeviceSize offset = regionSpacing * i;
        std::memcpy(table + offset, handles.data() + handleSize * i, handleSize);
        *regions[i] = {tableAddress + offset, stride, stride};
    }
    return vkCheckErrors(vmaFlushAllocation(allocator, shaderTable.allocation, 0, VK_WHOLE_SIZE)) == VK_SUCCESS;
}

void RayTracing::DestroyTarget(Frame& frame)
{
    vkDestroyImageView(device, frame.view, nullptr);
    if (frame.image)
        vmaDestroyImage(allocator, frame.image, frame.allocation);
    frame.view = VK_NULL_HANDLE;
    frame.image = VK_NULL_HANDLE;
    frame.allocation = VK_NULL_HANDLE;
    frame.initialized = false;
}

bool RayTracing::Resize(VkExtent2D extent)
{
    if (!extent.width || !extent.height || extent.width > maxTargetExtent.width || extent.height > maxTargetExtent.height)
    {
        Log::Error("VULKAN", "unsupported ray tracing output size {}x{} (maximum {}x{})",
            extent.width, extent.height, maxTargetExtent.width, maxTargetExtent.height);
        return false;
    }
    if (extent.width == targetExtent.width && extent.height == targetExtent.height)
        return true;

    // A partial allocation failure must not make a future Resize treat any size as ready.
    targetExtent = {};
    const VkImageCreateInfo imageInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = targetFormat,
        .extent = {extent.width, extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = targetUsage,
    };
    const VmaAllocationCreateInfo memory{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    for (Frame& frame : frames)
    {
        DestroyTarget(frame);
        if (vkCheckErrors(vmaCreateImage(allocator, &imageInfo, &memory, &frame.image, &frame.allocation, nullptr)) != VK_SUCCESS)
            return false;
        const VkImageViewCreateInfo viewInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = frame.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = targetFormat,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        if (vkCheckErrors(vkCreateImageView(device, &viewInfo, nullptr, &frame.view)) != VK_SUCCESS)
            return false;
        const VkDescriptorImageInfo storage{.imageView = frame.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo sampled{.imageView = frame.view, .imageLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL};
        const std::array writes{
            VkWriteDescriptorSet{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame.traceSet,
                .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .pImageInfo = &storage},
            VkWriteDescriptorSet{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = frame.presentSet,
                .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                .pImageInfo = &sampled},
        };
        vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
    targetExtent = extent;
    return true;
}

std::optional<double> RayTracing::ReadDuration(uint32_t firstQuery) const
{
    if (!timestampPool)
        return std::nullopt;
    std::array<uint64_t, timestampsPerPass> ticks{};
    if (vkGetQueryPoolResults(device, timestampPool, firstQuery, timestampsPerPass,
            sizeof(ticks), ticks.data(), sizeof(ticks.front()), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return std::nullopt;

    // Mask out non-timestamp bits and calculate the delta across a counter wrap.
    const uint64_t mask = UINT64_MAX >> (64 - timestampValidBits);
    return static_cast<double>((ticks[1] - ticks[0]) & mask) * timestampPeriod / 1'000'000.0;
}

void RayTracing::Record(VkCommandBuffer commandBuffer, std::size_t frameIndex, VkExtent2D extent,
    VkRect2D area, const glm::mat4& viewProjection, const glm::vec3& light, bool shadowsEnabled, VkDeviceAddress walk)
{
    Frame& frame = frames[frameIndex];
    const auto size = area.extent;
    if (!size.width || !size.height)
        return;

    VkImageMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = frame.initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
        .srcAccessMask = frame.initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .oldLayout = frame.initialized ? VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = frame.image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &barrier,
    };
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
    const std::array sets{textureSet, frame.traceSet};
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, traceLayout,
        0, 2, sets.data(), 0, nullptr);

    FrameData data{
        .inverseViewProjection = glm::inverse(viewProjection),
        .lightPosition = glm::vec4(light, walk ? 1.0f : 0.0f),
        .dispatch = glm::uvec4(0, 0, extent.width, extent.height),
        .scene = sceneAddress,
        .shadowsEnabled = shadowsEnabled ? 1u : 0u,
        .opaqueTriangleCount = accelerationStats.opaqueTriangleCount,
        .walk = walk,
    };
    const uint32_t tileWidth = std::min(size.width, maxDispatchExtent.width);
    const uint32_t tileHeight = std::min(maxDispatchExtent.height, maxDispatchInvocations / tileWidth);
    const VkStridedDeviceAddressRegionKHR callable{};
    // Synchronization validation tracks the storage image as a whole across tiled dispatches.
    const VkMemoryBarrier2 betweenTiles{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    const VkDependencyInfo tileDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &betweenTiles,
    };
    for (uint32_t y = 0; y < size.height; y += tileHeight)
    {
        for (uint32_t x = 0; x < size.width; x += tileWidth)
        {
            if (x || y)
                vkCmdPipelineBarrier2(commandBuffer, &tileDependency);
            data.dispatch.x = area.offset.x + x;
            data.dispatch.y = area.offset.y + y;
            vkCmdPushConstants(commandBuffer, traceLayout, frameStages, 0, sizeof(data), &data);
            cmdTrace(commandBuffer, &raygenRegion, &missRegion, &hitRegion, &callable,
                std::min(tileWidth, size.width - x), std::min(tileHeight, size.height - y), 1);
        }
    }
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
    frame.initialized = true;
}
