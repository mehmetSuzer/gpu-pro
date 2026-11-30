
#include "software_rt.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "error.hpp"
#include "log.hpp"
#include "model.hpp"
#include "vertex.hpp"

namespace
{
    // Must match WORKGROUP_SIZE in shaders/raytrace.slang.
    constexpr uint32_t workgroupSize = 8;

    // Must match the [format] of outputImage in shaders/raytrace.slang. sRGB formats usually cannot be storage
    // images, so the shader writes linear values and the blit converts them to the swapchain's sRGB format,
    // just as the rasteriser's colour attachment does. 16-bit floats keep dark linear values from banding,
    // which 8 bits per channel would before the sRGB conversion.
    constexpr VkFormat outputFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

    // Without an acceleration structure every ray tests every triangle, so the cost grows with pixels x triangles.
    // Larger scenes (Sponza has ~260k triangles) could stall the GPU for seconds per frame and freeze the desktop,
    // so they are not traced until the BVH exists.
    constexpr uint32_t maxBruteForceTriangleCount = 20000;

    // The shader reads Vertex as 14 floats (VERTEX_FLOAT_COUNT and the offsets in shaders/raytrace.slang).
    static_assert(sizeof(Vertex) == 14 * sizeof(float));
    static_assert(offsetof(Vertex, position) == 0 * sizeof(float));
    static_assert(offsetof(Vertex, normal) == 3 * sizeof(float));
    static_assert(offsetof(Vertex, texCoord) == 12 * sizeof(float));

    // Must match SceneData in shaders/raytrace.slang. Written once, read by the shader through its address.
    struct SceneData
    {
        VkDeviceAddress vertices;
        VkDeviceAddress indices;
        VkDeviceAddress materials;
        VkDeviceAddress triangleMaterials;
        uint32_t triangleCount;
        uint32_t padding[3];
    };
    static_assert(offsetof(SceneData, triangleCount) == 32);

    // Must match PushConstants in shaders/raytrace.slang. Written every frame.
    struct PushConstants
    {
        glm::vec4 cameraPosition; // xyz = camera position (object space)
        glm::vec4 cameraRight;    // xyz = camera right axis, w = tan(horizontal fov / 2)
        glm::vec4 cameraUp;       // xyz = camera up axis,    w = tan(vertical fov / 2)
        glm::vec4 cameraForward;  // xyz = viewing direction
        glm::vec4 lightPosition;  // xyz = point light position (object space)
        VkDeviceAddress scene;    // SceneData
        uint64_t padding;         // the shader's struct is rounded up to its 16-byte alignment
    };
    static_assert(offsetof(PushConstants, scene) == 80);
    static_assert(sizeof(PushConstants) == 96); // at most 128, the minimum every device supports

    // Fills the per-frame push constants from the rasteriser's matrices and light.
    //
    // The camera is described as a position, three axes and the field of view, which is what generating rays needs.
    // The axes are the columns of the inverse view matrix (the camera's transform in world space); the field of view
    // comes from the projection matrix, so both backends see exactly the same part of the scene.
    //
    // Camera and light are then moved into the scene's object space with the inverse model matrix: transforming them
    // once is cheaper than transforming every triangle, and the vertex buffer (later, the BVH) stays as it is.
    // The axes are not re-normalised, since the shader only combines them linearly before normalising the direction.
    PushConstants MakePushConstants(const SoftwareRTFrame& frame, VkDeviceAddress sceneData) noexcept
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
            .cameraForward = glm::vec4(worldToObjectAxes * forward, 0.0f),
            .lightPosition = worldToObject * glm::vec4(frame.lightPosition, 1.0f),
            .scene = sceneData,
            .padding = 0,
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

    // The rasteriser draws one mesh at a time with its material, but a ray can hit any triangle, so the shader needs
    // each triangle's material: meshes are contiguous index ranges, three indices per triangle.
    std::vector<uint32_t> BuildTriangleMaterials(const GpuScene& scene) noexcept
    {
        std::vector<uint32_t> triangleMaterials(scene.indexCount / 3, 0);
        for (const Mesh& mesh : scene.meshes)
        {
            const uint32_t firstTriangle = mesh.firstIndex / 3;
            const uint32_t triangleCount = mesh.indexCount / 3;
            for (uint32_t i = 0; i < triangleCount && firstTriangle + i < triangleMaterials.size(); ++i)
            {
                triangleMaterials[firstTriangle + i] = mesh.materialIndex;
            }
        }
        return triangleMaterials;
    }

    bool CreateSceneBuffers(const UploadContext& context, const GpuScene& scene, SoftwareRT& softwareRT) noexcept
    {
        const uint32_t sceneTriangleCount = scene.indexCount / 3;
        if (sceneTriangleCount == 0)
        {
            Log::Error("SOFTWARE_RT", "the scene has no triangles");
            return false;
        }

        if (sceneTriangleCount <= maxBruteForceTriangleCount)
        {
            softwareRT.triangleCount = sceneTriangleCount;
        }
        else
        {
            Log::Warning("SOFTWARE_RT", "the scene has {} triangles, more than the {} that can be traced without a BVH; "
                "pressing R will keep the rasteriser until the BVH exists", sceneTriangleCount, maxBruteForceTriangleCount);
        }

        const std::vector<uint32_t> triangleMaterials = BuildTriangleMaterials(scene);
        if (!Buffer::CreateDeviceLocal(context, triangleMaterials.data(), sizeof(uint32_t) * triangleMaterials.size(),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, softwareRT.triangleMaterialBuffer))
        {
            return false;
        }

        // The vertex, index and material buffers are created with the storage buffer usage for this (see UploadScene).
        const SceneData sceneData{
            .vertices = scene.vertexBuffer.GetDeviceAddress(),
            .indices = scene.indexBuffer.GetDeviceAddress(),
            .materials = scene.materialBuffer.GetDeviceAddress(),
            .triangleMaterials = softwareRT.triangleMaterialBuffer.GetDeviceAddress(),
            .triangleCount = softwareRT.triangleCount,
            .padding = {},
        };
        return Buffer::CreateDeviceLocal(context, &sceneData, sizeof(SceneData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, softwareRT.sceneDataBuffer);
    }

    bool CreateOutputImage(const UploadContext& context, VkExtent2D extent, SoftwareRT& softwareRT) noexcept
    {
        if (!Image::Create(context, outputFormat, extent, 1, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, softwareRT.outputImage))
        {
            return false;
        }

        const VkDescriptorImageInfo outputImageInfo{
            .imageView = softwareRT.outputImage.GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        };
        const VkWriteDescriptorSet writeDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = softwareRT.outputSet,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &outputImageInfo,
        };
        vkUpdateDescriptorSets(context.device, 1, &writeDescriptorSet, 0, nullptr);
        return true;
    }
}

bool CreateSoftwareRT(const UploadContext& context, VkExtent2D extent, VkFormat swapchainFormat, const GpuScene& scene,
    VkDescriptorSetLayout textureSetLayout, VkDescriptorSet textureSet, SoftwareRT& softwareRTOut) noexcept
{
    SoftwareRT softwareRT{};
    softwareRT.textureSet = textureSet;

    // ---------------------------------------- FORMAT SUPPORT ---------------------------------------- //

    VkFormatProperties outputFormatProperties{};
    vkGetPhysicalDeviceFormatProperties(context.physicalDevice, outputFormat, &outputFormatProperties);
    const VkFormatFeatureFlags outputFeatures = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    if ((outputFormatProperties.optimalTilingFeatures & outputFeatures) != outputFeatures)
    {
        Log::Error("SOFTWARE_RT", "the output format cannot be used as a storage image and blit source on this device");
        return false;
    }

    VkFormatProperties swapchainFormatProperties{};
    vkGetPhysicalDeviceFormatProperties(context.physicalDevice, swapchainFormat, &swapchainFormatProperties);
    if ((swapchainFormatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) == 0)
    {
        Log::Error("SOFTWARE_RT", "the swapchain format cannot be a blit destination on this device");
        return false;
    }

    // ---------------------------------------- SCENE ---------------------------------------- //

    if (!CreateSceneBuffers(context, scene, softwareRT))
    {
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    // ---------------------------------------- DESCRIPTORS ---------------------------------------- //

    // Set 0 is the rasteriser's texture set; set 1 (this one) holds the output image.
    const VkDescriptorSetLayoutBinding outputImageBinding{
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

    const VkDescriptorPoolSize descriptorPoolSize{
        .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .descriptorCount = 1,
    };
    const VkDescriptorPoolCreateInfo descriptorPoolCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &descriptorPoolSize,
    };
    if (vkCheckErrors(vkCreateDescriptorPool(context.device, &descriptorPoolCreateInfo, nullptr, &softwareRT.descriptorPool)) != VK_SUCCESS)
    {
        Log::Error("SOFTWARE_RT", "failed to create descriptor pool");
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

    const VkDescriptorSetAllocateInfo descriptorSetAllocateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = softwareRT.descriptorPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &softwareRT.outputSetLayout,
    };
    if (vkCheckErrors(vkAllocateDescriptorSets(context.device, &descriptorSetAllocateInfo, &softwareRT.outputSet)) != VK_SUCCESS)
    {
        Log::Error("SOFTWARE_RT", "failed to allocate descriptor set");
        DestroySoftwareRT(context, softwareRT);
        return false;
    }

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
    Log::Info("SOFTWARE_RT", "created software ray tracing backend ({}x{} output, {} triangles, brute force)",
        extent.width, extent.height, softwareRTOut.triangleCount);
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

void RecordSoftwareRT(VkCommandBuffer commandBuffer, const SoftwareRT& softwareRT, VkImage swapchainImage, VkExtent2D swapchainExtent,
    const SoftwareRTFrame& frame) noexcept
{
    const VkImage outputImage = softwareRT.outputImage.GetHandle();
    const VkExtent2D outputExtent = softwareRT.outputImage.GetExtent();

    // Output image: wait for the previous frame's blit to finish reading it before the shader overwrites it.
    // Its old content is discarded (UNDEFINED), since the shader writes every pixel.
    CmdImageBarrier(commandBuffer, MakeImageBarrier(outputImage, 0, 1,
        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_NONE, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL));

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, softwareRT.pipeline);
    const std::array<VkDescriptorSet, 2> descriptorSets{ softwareRT.textureSet, softwareRT.outputSet };
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, softwareRT.pipelineLayout,
        0, static_cast<uint32_t>(descriptorSets.size()), descriptorSets.data(), 0, nullptr);

    const PushConstants pushConstants = MakePushConstants(frame, softwareRT.sceneDataBuffer.GetDeviceAddress());
    vkCmdPushConstants(commandBuffer, softwareRT.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pushConstants);

    // One thread per pixel, rounded up to whole workgroups.
    vkCmdDispatch(commandBuffer,
        (outputExtent.width + workgroupSize - 1) / workgroupSize,
        (outputExtent.height + workgroupSize - 1) / workgroupSize,
        1);

    // Output image: the shader's writes must be visible to the blit.
    CmdImageBarrier(commandBuffer, MakeImageBarrier(outputImage, 0, 1,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL));

    // Swapchain image: the source stage matches the acquire semaphore's wait stage, so the blit waits for the
    // presentation engine to release the image.
    CmdImageBarrier(commandBuffer, MakeImageBarrier(swapchainImage, 0, 1,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));

    // A blit (not a copy) because it converts the linear output format to the swapchain's sRGB format.
    const VkImageBlit blitRegion{
        .srcSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1 },
        .srcOffsets = { {0, 0, 0}, {static_cast<int32_t>(outputExtent.width), static_cast<int32_t>(outputExtent.height), 1} },
        .dstSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1 },
        .dstOffsets = { {0, 0, 0}, {static_cast<int32_t>(swapchainExtent.width), static_cast<int32_t>(swapchainExtent.height), 1} },
    };
    vkCmdBlitImage(commandBuffer,
        outputImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        swapchainImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1, &blitRegion, VK_FILTER_NEAREST);

    // Swapchain image: ready to present. The destination stage matches the render-complete semaphore's signal stage.
    CmdImageBarrier(commandBuffer, MakeImageBarrier(swapchainImage, 0, 1,
        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR));
}

void DestroySoftwareRT(const UploadContext& context, SoftwareRT& softwareRT) noexcept
{
    vkDestroyPipeline(context.device, softwareRT.pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, softwareRT.pipelineLayout, nullptr);
    vkDestroyShaderModule(context.device, softwareRT.shaderModule, nullptr);
    softwareRT.outputImage.Destroy();
    softwareRT.sceneDataBuffer.Destroy();
    softwareRT.triangleMaterialBuffer.Destroy();
    vkDestroyDescriptorPool(context.device, softwareRT.descriptorPool, nullptr); // also frees the output set
    vkDestroyDescriptorSetLayout(context.device, softwareRT.outputSetLayout, nullptr);
    softwareRT = SoftwareRT{};
}
