
#include "software_rt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "error.hpp"
#include "log.hpp"
#include "vertex.hpp"

namespace
{
    // Must match WORKGROUP_SIZE in shaders/raytrace.slang.
    constexpr uint32_t workgroupSize = 8;

    constexpr VkFormat outputFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

    // The shader reads Vertex as 14 floats (VERTEX_FLOAT_COUNT and the offsets in shaders/raytrace.slang).
    static_assert(sizeof(Vertex) == 14 * sizeof(float));
    static_assert(offsetof(Vertex, position) == 0 * sizeof(float));
    static_assert(offsetof(Vertex, normal) == 3 * sizeof(float));
    static_assert(offsetof(Vertex, texCoord) == 12 * sizeof(float));

    static_assert(sizeof(BvhNode) == 32 && offsetof(BvhNode, upper) == 16);

    // Must match PushConstants in shaders/raytrace.slang. Written every frame.
    struct PushConstants
    {
        glm::vec4 cameraPosition; // xyz = camera position (object space)
        glm::vec4 cameraRight;    // xyz = camera right axis, w = tan(horizontal fov / 2)
        glm::vec4 cameraUp;       // xyz = camera up axis,    w = tan(vertical fov / 2)
        glm::vec4 cameraForward;  // xyz = viewing direction
        glm::vec4 lightPosition;  // xyz = point light position (object space)
        VkDeviceAddress scene;    // SceneData
        uint32_t shadowsEnabled;
        uint32_t nodeCount;
        VkDeviceAddress nodes;
        uint32_t opaqueTriangleCount;
        uint32_t packedExtent;
        glm::uvec2 dispatchOffset;
        VkDeviceAddress walk;
    };
    static_assert(offsetof(PushConstants, scene) == 80);
    static_assert(offsetof(PushConstants, nodes) == 96 && offsetof(PushConstants, opaqueTriangleCount) == 104);
    static_assert(offsetof(PushConstants, dispatchOffset) == 112 && offsetof(PushConstants, walk) == 120 && sizeof(PushConstants) == 128);

    // Fills the per-frame push constants from the rasteriser's matrices and light.
    //
    // The camera is described as a position, three axes and the field of view, which is what generating rays needs.
    // The axes are the columns of the inverse view matrix (the camera's transform in world space); the field of view
    // comes from the projection matrix, so both backends see exactly the same part of the scene.
    //
    // Camera and light are then moved into the scene's object space with the inverse model matrix: transforming them
    // once is cheaper than transforming every triangle, and the vertex buffer (later, the BVH) stays as it is.
    // The axes are not re-normalised, since the shader only combines them linearly before normalising the direction.
    PushConstants MakePushConstants(const SoftwareRTFrame& frame, const SoftwareRT& rt, VkRect2D area) noexcept
    {
        const glm::mat4 cameraToWorld = glm::inverse(frame.viewMatrix);
        const glm::mat4 worldToObject = glm::inverse(frame.modelMatrix);
        const glm::mat3 worldToObjectAxes = glm::mat3(worldToObject);

        // glm::perspective puts 1 / tan(fov / 2) on the diagonal (divided by the aspect ratio for x);
        // the y entry is negated for Vulkan's downward y axis, hence abs.
        const float tanHalfFovX = 1.0f / std::abs(frame.projectionMatrix[0][0]);
        const float tanHalfFovY = 1.0f / std::abs(frame.projectionMatrix[1][1]);

        const glm::vec3 position = cameraToWorld[3];
        const glm::vec3 right = glm::normalize(glm::vec3(cameraToWorld[0]));
        const glm::vec3 up = glm::normalize(glm::vec3(cameraToWorld[1]));
        const glm::vec3 forward = -glm::normalize(glm::vec3(cameraToWorld[2])); // the camera looks down its -z axis

        return PushConstants{
            .cameraPosition = worldToObject * glm::vec4(position, 1.0f),
            .cameraRight = glm::vec4(worldToObjectAxes * right, tanHalfFovX),
            .cameraUp = glm::vec4(worldToObjectAxes * up, tanHalfFovY),
            .cameraForward = glm::vec4(worldToObjectAxes * forward, frame.walk ? 1.0f : 0.0f),
            .lightPosition = worldToObject * glm::vec4(frame.lightPosition, 1.0f),
            .scene = rt.sceneAddress,
            .shadowsEnabled = frame.shadowsEnabled ? 1u : 0u,
            .nodeCount = frame.useBvh ? rt.nodeCount : 0u,
            .nodes = rt.bvh.GetDeviceAddress(),
            .opaqueTriangleCount = frame.useBvh ? rt.opaqueTriangleCount : 0u,
            .packedExtent = frame.extent.width | (frame.extent.height << 16),
            .dispatchOffset = {area.offset.x, area.offset.y},
            .walk = frame.walk,
        };
    }

    std::vector<char> ReadSpirvFile(const std::string& path) noexcept
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open())
        {
            Log::Error("SOFTWARE_RT", "failed to open {}", path);
            return {};
        }

        std::vector<char> code(static_cast<size_t>(file.tellg()));
        file.seekg(0, std::ios::beg);
        if (!file.read(code.data(), static_cast<std::streamsize>(code.size())))
        {
            Log::Error("SOFTWARE_RT", "failed to read {}", path);
            return {};
        }
        return code;
    }

    bool CreateOutputImage(const UploadContext& context, VkExtent2D extent, SoftwareRT& softwareRT) noexcept
    {
        if (!Image::Create(context, outputFormat, extent, 1, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, softwareRT.outputImage))
        {
            return false;
        }

        VkDescriptorImageInfo outputImageInfo{
            .imageView = softwareRT.outputImage.GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        };
        VkWriteDescriptorSet writeDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = softwareRT.outputSet,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &outputImageInfo,
        };
        vkUpdateDescriptorSets(context.device, 1, &writeDescriptorSet, 0, nullptr);
        outputImageInfo.imageLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
        writeDescriptorSet.dstSet = softwareRT.presentSet;
        writeDescriptorSet.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        vkUpdateDescriptorSets(context.device, 1, &writeDescriptorSet, 0, nullptr);
        return true;
    }
}

VkExtent2D BruteForceExtent(VkExtent2D extent, uint32_t triangles) noexcept
{
    const double budget = triangles > 20000 ? 900'000'000.0 : 2'500'000'000.0;
    const double work = double(extent.width) * extent.height * triangles;
    if (work <= budget) return extent;
    const double scale = std::sqrt(budget / work);
    return {std::max(1u, uint32_t(extent.width * scale)), std::max(1u, uint32_t(extent.height * scale))};
}

bool CreateSoftwareRT(const UploadContext& context, VkExtent2D extent, std::span<const BvhNode> nodes, const GpuScene& scene,
    VkDescriptorSetLayout textureSetLayout, VkDescriptorSet textureSet, SoftwareRT& softwareRTOut) noexcept
{
    SoftwareRT softwareRT{};
    softwareRT.textureSet = textureSet;

    // ---------------------------------------- FORMAT SUPPORT ---------------------------------------- //

    VkFormatProperties outputFormatProperties{};
    vkGetPhysicalDeviceFormatProperties(context.physicalDevice, outputFormat, &outputFormatProperties);
    const VkFormatFeatureFlags outputFeatures = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((outputFormatProperties.optimalTilingFeatures & outputFeatures) != outputFeatures)
    {
        Log::Error("SOFTWARE_RT", "the output format cannot be used as a storage and sampled image on this device");
        return false;
    }

    softwareRT.nodeCount = static_cast<uint32_t>(nodes.size());
    if (nodes.empty() || !Buffer::CreateDeviceLocal(context, nodes.data(), nodes.size_bytes(),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, softwareRT.bvh))
        return false;
    softwareRT.sceneAddress = scene.sceneDataBuffer.GetDeviceAddress();
    softwareRT.opaqueTriangleCount = scene.opaqueTriangleCount;

    // ---------------------------------------- DESCRIPTORS ---------------------------------------- //

    // Set 0 is the rasteriser's texture set; set 1 (this one) holds the output image.
    VkDescriptorSetLayoutBinding outputImageBinding{
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    const VkDescriptorSetLayoutCreateInfo descriptorSetLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &outputImageBinding,
    };
    if (vkCheckErrors(vkCreateDescriptorSetLayout(context.device, &descriptorSetLayoutCreateInfo, nullptr, &softwareRT.outputSetLayout)) != VK_SUCCESS)
    {
        Log::Error("SOFTWARE_RT", "failed to create descriptor set layout");
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    outputImageBinding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    outputImageBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    if (vkCheckErrors(vkCreateDescriptorSetLayout(context.device, &descriptorSetLayoutCreateInfo, nullptr, &softwareRT.presentSetLayout)) != VK_SUCCESS)
    {
        DestroySoftwareRT(context, softwareRT);
        return false;
    }
    const std::array poolSizes{
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1},
    };
    const VkDescriptorPoolCreateInfo descriptorPoolCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2,
        .poolSizeCount = 2,
        .pPoolSizes = poolSizes.data(),
    };
    if (vkCheckErrors(vkCreateDescriptorPool(context.device, &descriptorPoolCreateInfo, nullptr, &softwareRT.descriptorPool)) != VK_SUCCESS)
    {
        Log::Error("SOFTWARE_RT", "failed to create descriptor pool");
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    const std::array layouts{softwareRT.outputSetLayout, softwareRT.presentSetLayout};
    std::array<VkDescriptorSet, 2> sets{};
    const VkDescriptorSetAllocateInfo descriptorSetAllocateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = softwareRT.descriptorPool,
        .descriptorSetCount = 2,
        .pSetLayouts = layouts.data(),
    };
    if (vkCheckErrors(vkAllocateDescriptorSets(context.device, &descriptorSetAllocateInfo, sets.data())) != VK_SUCCESS)
    {
        Log::Error("SOFTWARE_RT", "failed to allocate descriptor set");
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    softwareRT.outputSet = sets[0];
    softwareRT.presentSet = sets[1];

    // ---------------------------------------- OUTPUT IMAGE ---------------------------------------- //

    if (!CreateOutputImage(context, extent, softwareRT))
    {
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    // ---------------------------------------- PIPELINE ---------------------------------------- //

    const std::vector<char> shaderCode = ReadSpirvFile(SHADERS_DIR "/raytrace.spv");
    if (shaderCode.empty())
    {
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    const VkShaderModuleCreateInfo shaderModuleCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = shaderCode.size(),
        .pCode = reinterpret_cast<const uint32_t*>(shaderCode.data()),
    };
    if (vkCheckErrors(vkCreateShaderModule(context.device, &shaderModuleCreateInfo, nullptr, &softwareRT.shaderModule)) != VK_SUCCESS)
    {
        Log::Error("SOFTWARE_RT", "failed to create shader module");
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    const std::array<VkDescriptorSetLayout, 2> setLayouts{ textureSetLayout, softwareRT.outputSetLayout };
    const VkPushConstantRange pushConstantRange{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(PushConstants),
    };
    const VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = static_cast<uint32_t>(setLayouts.size()),
        .pSetLayouts = setLayouts.data(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushConstantRange,
    };
    if (vkCheckErrors(vkCreatePipelineLayout(context.device, &pipelineLayoutCreateInfo, nullptr, &softwareRT.pipelineLayout)) != VK_SUCCESS)
    {
        Log::Error("SOFTWARE_RT", "failed to create pipeline layout");
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    const VkComputePipelineCreateInfo computePipelineCreateInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = softwareRT.shaderModule,
            .pName = "main",
        },
        .layout = softwareRT.pipelineLayout,
    };
    if (vkCheckErrors(vkCreateComputePipelines(context.device, VK_NULL_HANDLE, 1, &computePipelineCreateInfo, nullptr, &softwareRT.pipeline)) != VK_SUCCESS)
    {
        Log::Error("SOFTWARE_RT", "failed to create compute pipeline");
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    softwareRTOut = std::move(softwareRT);
    Log::Info("SOFTWARE_RT", "created software ray tracing backend ({}x{} output, {} triangles, {} BVH nodes)",
        extent.width, extent.height, scene.indexCount / 3, softwareRTOut.nodeCount);
    return true;
}

bool ResizeSoftwareRT(const UploadContext& context, VkExtent2D extent, SoftwareRT& softwareRT) noexcept
{
    // A minimised window has a zero-sized framebuffer; keep the old image until it has a real size again.
    if (extent.width == 0 || extent.height == 0)
    {
        return true;
    }

    softwareRT.outputImage.Destroy();
    return CreateOutputImage(context, extent, softwareRT);
}

void RecordSoftwareRT(VkCommandBuffer commandBuffer, const SoftwareRT& softwareRT,
    VkRect2D area, const SoftwareRTFrame& frame) noexcept
{
    if (!area.extent.width || !area.extent.height)
        return;
    const VkImage outputImage = softwareRT.outputImage.GetHandle();

    // Output image: wait for the previous frame's fullscreen pass to finish reading it before the shader overwrites it.
    // Discard the old contents. Presentation is scissored to the region written below.
    CmdImageBarrier(commandBuffer, MakeImageBarrier(outputImage, 0, 1,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL));

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, softwareRT.pipeline);
    const std::array<VkDescriptorSet, 2> descriptorSets{ softwareRT.textureSet, softwareRT.outputSet };
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, softwareRT.pipelineLayout,
        0, static_cast<uint32_t>(descriptorSets.size()), descriptorSets.data(), 0, nullptr);

    const PushConstants pushConstants = MakePushConstants(frame, softwareRT, area);
    vkCmdPushConstants(commandBuffer, softwareRT.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pushConstants);

    // One thread per pixel, rounded up to whole workgroups.
    vkCmdDispatch(commandBuffer,
        (area.extent.width + workgroupSize - 1) / workgroupSize,
        (area.extent.height + workgroupSize - 1) / workgroupSize,
        1);

    CmdImageBarrier(commandBuffer, MakeImageBarrier(outputImage, 0, 1,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL));
}

void DestroySoftwareRT(const UploadContext& context, SoftwareRT& softwareRT) noexcept
{
    vkDestroyPipeline(context.device, softwareRT.pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, softwareRT.pipelineLayout, nullptr);
    vkDestroyShaderModule(context.device, softwareRT.shaderModule, nullptr);
    softwareRT.outputImage.Destroy();
    vkDestroyDescriptorSetLayout(context.device, softwareRT.presentSetLayout, nullptr);
    vkDestroyDescriptorPool(context.device, softwareRT.descriptorPool, nullptr); // also frees the output set
    vkDestroyDescriptorSetLayout(context.device, softwareRT.outputSetLayout, nullptr);
    softwareRT = SoftwareRT{};
}
