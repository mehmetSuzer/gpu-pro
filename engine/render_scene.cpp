#include "render_scene.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <utility>

#include "error.hpp"
#include "log.hpp"

static VkShaderModule LoadShaderModule(VkDevice shaderDevice, const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamsize size = file ? file.tellg() : std::streampos{-1};
    if (size <= 0 || size % static_cast<std::streamsize>(sizeof(uint32_t)) != 0)
    {
        Log::Error("SHADER", "could not read SPIR-V module {}", path);
        return VK_NULL_HANDLE;
    }
    std::vector<uint32_t> words(static_cast<size_t>(size) / sizeof(uint32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(words.data()), size))
    {
        Log::Error("SHADER", "could not read SPIR-V module {}", path);
        return VK_NULL_HANDLE;
    }
    const VkShaderModuleCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = static_cast<size_t>(size),
        .pCode = words.data(),
    };
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCheckErrors(vkCreateShaderModule(shaderDevice, &info, nullptr, &module)) != VK_SUCCESS)
    {
        Log::Error("SHADER", "could not create Vulkan shader module {}", path);
        return VK_NULL_HANDLE;
    }
    return module;
}

RenderScene::~RenderScene()
{
    const auto device = context.device;
    vkDestroyQueryPool(device, timings, nullptr);
    vkDestroyPipeline(device, rasterPipeline, nullptr);
    vkDestroyPipeline(device, presentPipeline, nullptr);
    vkDestroyPipelineLayout(device, rasterLayout, nullptr);
    vkDestroyPipelineLayout(device, presentLayout, nullptr);
    hardware.reset();
    DestroySoftwareRT(context, software);
    vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
    DestroyScene(context, gpu);
}

bool RenderScene::CreateTextures()
{
    const auto device = context.device;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context.physicalDevice, &properties);
    const auto& limits = properties.limits;
    if (gpu.textures.size() > std::min({limits.maxPerStageDescriptorSamplers,
            limits.maxDescriptorSetSamplers, limits.maxPerStageDescriptorSampledImages,
            limits.maxDescriptorSetSampledImages, limits.maxPerStageResources - 1}))
    {
        Log::Error("SCENE", "too many textures for this device ({})", gpu.textures.size());
        return false;
    }

    std::vector<VkDescriptorImageInfo> textures;
    for (const Image& image : gpu.textures)
        textures.push_back({gpu.sampler, image.GetView(), VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL});
    const auto count = static_cast<uint32_t>(textures.size());
    VkShaderStageFlags stages = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
    if (context.hardwareTracing)
        stages |= VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
    const VkDescriptorSetLayoutBinding descriptorSetLayoutBinding{
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = count,
        .stageFlags = stages,
    };
    const VkDescriptorSetLayoutCreateInfo descriptorSetLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &descriptorSetLayoutBinding,
    };
    if (vkCheckErrors(vkCreateDescriptorSetLayout(device, &descriptorSetLayoutCreateInfo, nullptr, &descriptorSetLayout)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create texture descriptor layout");
        return false;
    }

    const VkDescriptorPoolSize descriptorPoolSize{
        .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = count,
    };
    const VkDescriptorPoolCreateInfo descriptorPoolCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &descriptorPoolSize,
    };

    if (vkCheckErrors(vkCreateDescriptorPool(device, &descriptorPoolCreateInfo, nullptr, &descriptorPool)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create texture descriptor pool");
        return false;
    }

    const VkDescriptorSetAllocateInfo descriptorSetAllocateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptorPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &descriptorSetLayout,
    };
    if (vkCheckErrors(vkAllocateDescriptorSets(device, &descriptorSetAllocateInfo, &descriptorSet)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to allocate raster texture descriptor");
        return false;
    }

    const VkWriteDescriptorSet writeDescriptorSet{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = descriptorSet,
        .dstBinding = 0,
        .descriptorCount = count,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = textures.data(),
    };
    vkUpdateDescriptorSets(device, 1, &writeDescriptorSet, 0, nullptr);

    return true;
}

bool RenderScene::Initialize(const std::string& path, VkExtent2D extent, VkFormat colorFormat, VkFormat depthFormat,
    uint32_t family, VkCommandBuffer commands, uint32_t frameCount, const glm::mat4& model, const WalkPreset* walk)
{
    const auto device = context.device;
    Scene scene;
    if (!LoadScene(path, scene) || !UploadScene(context, scene, gpu) || !CreateTextures())
        return false;

    for (unsigned int i = 0; i < 8; ++i)
    {
        const auto& lo = gpu.boundsMin;
        const auto& hi = gpu.boundsMax;
        worldCorners[i] = model * glm::vec4(i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z, 1.0f);
    }
    measured.resize(2 * frameCount); // independent query pairs per comparison pane
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(context.physicalDevice, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(context.physicalDevice, &count, families.data());
    if (const auto bits = families[family].timestampValidBits)
    {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context.physicalDevice, &properties);
        timestampPeriod = properties.limits.timestampPeriod;
        timestampMask = UINT64_MAX >> (64 - bits);
        const VkQueryPoolCreateInfo pool{
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 4 * frameCount,
        };
        if (vkCreateQueryPool(device, &pool, nullptr, &timings) != VK_SUCCESS)
            timings = VK_NULL_HANDLE;
    }

    const VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(RasterPush)};
    VkPipelineLayoutCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &descriptorSetLayout,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &range,
    };
    if (vkCheckErrors(vkCreatePipelineLayout(device, &info, nullptr, &rasterLayout)) != VK_SUCCESS ||
        !CreateGraphicsPipeline(false, colorFormat, depthFormat, rasterLayout, rasterPipeline))
        return false;

    auto nodes = BuildBvh(scene);
    if (!CreateSoftwareRT(context, extent, nodes, gpu, descriptorSetLayout, descriptorSet, software))
        Log::Warning("SCENE", "software tracing unavailable");

    if (walk) walkMap.Build(scene, *walk, std::move(nodes));

    if (context.hardwareTracing)
    {
        VkShaderModule module = LoadShaderModule(device, SHADERS_DIR "/ray_tracing.spv");
        hardware.emplace(device, context.allocator, frameCount);
        if (!module || !hardware->Initialize(context.physicalDevice, family, context.queue, commands,
                gpu, model, descriptorSetLayout, descriptorSet, module) || !hardware->Resize(extent))
        {
            Log::Warning("SCENE", "hardware tracing unavailable");
            hardware.reset();
        }
        vkDestroyShaderModule(device, module, nullptr);
    }

    // Both ray backends expose a single sampled image with identical descriptor layouts.
    if (hardware || software.pipeline)
    {
        if (!hardware)
        {
            info.pSetLayouts = &software.presentSetLayout;
            const VkPushConstantRange presentRange{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PresentPush)};
            info.pPushConstantRanges = &presentRange;
            if (vkCheckErrors(vkCreatePipelineLayout(device, &info, nullptr, &presentLayout)) != VK_SUCCESS)
                return false;
        }
        if (!CreateGraphicsPipeline(true, colorFormat, depthFormat,
                hardware ? hardware->PresentLayout() : presentLayout, presentPipeline))
            return false;
    }
    return true;
}

bool RenderScene::Resize(VkExtent2D extent)
{
    return (!software.pipeline || ResizeSoftwareRT(context, extent, software)) &&
        (!hardware || hardware->Resize(extent));
}

std::optional<double> RenderScene::ReadTime(uint32_t slot, Renderer renderer) const
{
    if (measured[slot] != renderer)
        return std::nullopt;
    uint64_t ticks[2]{};
    if (vkGetQueryPoolResults(context.device, timings, 2 * slot, 2, sizeof(ticks), ticks,
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return std::nullopt;
    return double((ticks[1] - ticks[0]) & timestampMask) * timestampPeriod / 1'000'000.0;
}

void RenderScene::BeginTiming(VkCommandBuffer commands, uint32_t slot, Renderer renderer, bool measure)
{
    measured[slot].reset();
    if (timings && measure)
    {
        measured[slot] = renderer;
        vkCmdResetQueryPool(commands, timings, 2 * slot, 2);
        vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timings, 2 * slot);
    }
}

void RenderScene::EndTiming(VkCommandBuffer commands, uint32_t slot) const
{
    if (measured[slot])
        vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timings, 2 * slot + 1);
}

// Primary rays outside the projected bounds always miss. If the box crosses the
// eye plane, corner projection is insufficient, so keep the full viewport.
VkRect2D RenderScene::ProjectBounds(const glm::mat4& viewProjection, VkExtent2D extent) const
{
    const glm::vec2 size(extent.width, extent.height);
    glm::vec2 lo = size, hi(0.0f);
    for (const auto& corner : worldCorners)
    {
        const auto clip = viewProjection * corner;
        if (clip.w <= 1e-5f)
            return {.extent = extent};
        const auto pixel = (glm::vec2(clip) / clip.w * 0.5f + 0.5f) * size;
        lo = glm::min(lo, pixel);
        hi = glm::max(hi, pixel);
    }
    if (lo.x >= size.x || lo.y >= size.y || hi.x <= 0 || hi.y <= 0)
        return {};
    // Allow a pixel for projection and inverse-projection roundoff.
    lo = glm::max(glm::floor(lo) - 1.0f, glm::vec2(0));
    hi = glm::min(glm::ceil(hi) + 1.0f, size);
    return {{int32_t(lo.x), int32_t(lo.y)}, {uint32_t(hi.x - lo.x), uint32_t(hi.y - lo.y)}};
}

void RenderScene::Draw(VkCommandBuffer commands, Renderer renderer, uint32_t slot, VkDeviceAddress shaderData, const PresentPush& mapping) const
{
    if (renderer != Renderer::Raster)
    {
        const auto image = renderer == Renderer::Hardware ? hardware->PresentSet(slot) : software.presentSet;
        const auto layout = hardware ? hardware->PresentLayout() : presentLayout;
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, presentPipeline);
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &image, 0, nullptr);
        vkCmdPushConstants(commands, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(mapping), &mapping);
        vkCmdDraw(commands, 3, 1, 0, 0);
        return;
    }
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, rasterPipeline);
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, rasterLayout, 0, 1, &descriptorSet, 0, nullptr);
    const VkBuffer vertices = gpu.vertexBuffer.GetHandle();
    constexpr VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(commands, 0, 1, &vertices, &offset);
    vkCmdBindIndexBuffer(commands, gpu.indexBuffer.GetHandle(), 0, VK_INDEX_TYPE_UINT32);
    for (const auto& mesh : gpu.meshes)
    {
        const RasterPush push{shaderData, gpu.materialBuffer.GetDeviceAddress(), mesh.materialIndex, 0};
        vkCmdPushConstants(commands, rasterLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(push), &push);
        vkCmdDrawIndexed(commands, mesh.indexCount, 1, mesh.firstIndex, 0, 0);
    }
}

bool RenderScene::CreateGraphicsPipeline(bool fullscreen, VkFormat colorFormat, VkFormat depthFormat,
    VkPipelineLayout layout, VkPipeline& pipeline)
{
    const auto device = context.device;
    const auto shaderModule = LoadShaderModule(device, fullscreen ? SHADERS_DIR "/ray_present.spv" : SHADERS_DIR "/shader.spv");
    if (!shaderModule)
        return false;

    const std::vector<VkPipelineShaderStageCreateInfo> pipelineShaderStageCreateInfos = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = shaderModule,
            .pName = fullscreen ? "fullscreenVertex" : "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = shaderModule,
            .pName = fullscreen ? "fullscreenFragment" : "main",
        },
    };

    const VkVertexInputBindingDescription vertexInputBindingDescription = Vertex::GetBindingDescription();
    const std::array vertexInputAttributeDescriptions = Vertex::GetAttributeDescriptions();

    const VkPipelineVertexInputStateCreateInfo pipelineVertexInputStateCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = fullscreen ? 0u : 1u,
        .pVertexBindingDescriptions = fullscreen ? nullptr : &vertexInputBindingDescription,
        .vertexAttributeDescriptionCount = fullscreen ? 0u : static_cast<uint32_t>(vertexInputAttributeDescriptions.size()),
        .pVertexAttributeDescriptions = fullscreen ? nullptr : vertexInputAttributeDescriptions.data(),
    };

    const VkPipelineInputAssemblyStateCreateInfo pipelineInputAssemblyStateCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };

    const std::vector<VkDynamicState> dynamicStates{
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };

    const VkPipelineDynamicStateCreateInfo pipelineDynamicStateCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
        .pDynamicStates = dynamicStates.data(),
    };

    const VkPipelineViewportStateCreateInfo pipelineViewportStateCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };

    const VkPipelineRasterizationStateCreateInfo pipelineRasterisationStateCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .lineWidth = 1.0f,
    };

    const VkPipelineMultisampleStateCreateInfo pipelineMultisampleStateCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    const VkPipelineDepthStencilStateCreateInfo pipelineDepthStencilStateCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };

    const VkPipelineColorBlendAttachmentState pipelineColourBlendAttachmentState{
        .colorWriteMask = 0xF,
    };

    const VkPipelineColorBlendStateCreateInfo pipelineColourBlendStateCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &pipelineColourBlendAttachmentState,
    };

    const VkPipelineRenderingCreateInfo pipelineRenderingCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &colorFormat,
        .depthAttachmentFormat = fullscreen ? VK_FORMAT_UNDEFINED : depthFormat,
    };

    const VkGraphicsPipelineCreateInfo graphicsPipelineCreateInfo{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &pipelineRenderingCreateInfo,
        .stageCount = static_cast<uint32_t>(pipelineShaderStageCreateInfos.size()),
        .pStages = pipelineShaderStageCreateInfos.data(),
        .pVertexInputState = &pipelineVertexInputStateCreateInfo,
        .pInputAssemblyState = &pipelineInputAssemblyStateCreateInfo,
        .pViewportState = &pipelineViewportStateCreateInfo,
        .pRasterizationState = &pipelineRasterisationStateCreateInfo,
        .pMultisampleState = &pipelineMultisampleStateCreateInfo,
        .pDepthStencilState = fullscreen ? nullptr : &pipelineDepthStencilStateCreateInfo,
        .pColorBlendState = &pipelineColourBlendStateCreateInfo,
        .pDynamicState = &pipelineDynamicStateCreateInfo,
        .layout = layout,
    };

    const VkResult result = vkCheckErrors(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1,
        &graphicsPipelineCreateInfo, nullptr, &pipeline));
    vkDestroyShaderModule(device, shaderModule, nullptr);
    return result == VK_SUCCESS;
}
