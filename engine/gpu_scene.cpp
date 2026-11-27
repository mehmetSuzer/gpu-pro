
#include "gpu_scene.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <utility>

#include <ktx.h>
#include <ktxvulkan.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "error.hpp"
#include "log.hpp"

namespace
{
    // ---------------------------------------- COMMAND SUBMISSION ---------------------------------------- //

    // Records commands with `record`, submits them and waits until the GPU has executed them.
    bool ImmediateSubmit(const UploadContext& context, const std::function<void(VkCommandBuffer)>& record) noexcept
    {
        const VkCommandBufferAllocateInfo commandBufferAllocateInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = context.commandPool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
        if (vkCheckErrors(vkAllocateCommandBuffers(context.device, &commandBufferAllocateInfo, &commandBuffer)) != VK_SUCCESS)
        {
            return false;
        }

        const VkCommandBufferBeginInfo commandBufferBeginInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkCheckErrors(vkBeginCommandBuffer(commandBuffer, &commandBufferBeginInfo));
        record(commandBuffer);
        vkCheckErrors(vkEndCommandBuffer(commandBuffer));

        const VkFenceCreateInfo fenceCreateInfo{
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        };
        VkFence fence = VK_NULL_HANDLE;
        vkCheckErrors(vkCreateFence(context.device, &fenceCreateInfo, nullptr, &fence));

        const VkCommandBufferSubmitInfo commandBufferSubmitInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = commandBuffer,
        };
        const VkSubmitInfo2 submitInfo{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .commandBufferInfoCount = 1,
            .pCommandBufferInfos = &commandBufferSubmitInfo,
        };

        bool isSuccessful = (vkCheckErrors(vkQueueSubmit2(context.queue, 1, &submitInfo, fence)) == VK_SUCCESS);
        isSuccessful = isSuccessful && (vkCheckErrors(vkWaitForFences(context.device, 1, &fence, VK_TRUE, UINT64_MAX)) == VK_SUCCESS);

        vkDestroyFence(context.device, fence, nullptr);
        vkFreeCommandBuffers(context.device, context.commandPool, 1, &commandBuffer);
        return isSuccessful;
    }

    // ---------------------------------------- BUFFERS ---------------------------------------- //

    bool CreateStagingBuffer(const UploadContext& context, const void* data, VkDeviceSize size, GpuBuffer& stagingOut) noexcept
    {
        const VkBufferCreateInfo bufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        };
        const VmaAllocationCreateInfo allocationCreateInfo{
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };
        VmaAllocationInfo allocationInfo{};
        if (vkCheckErrors(vmaCreateBuffer(context.allocator, &bufferCreateInfo, &allocationCreateInfo, &stagingOut.buffer, &stagingOut.allocation, &allocationInfo)) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to create staging buffer of {} bytes", size);
            return false;
        }
        std::memcpy(allocationInfo.pMappedData, data, static_cast<size_t>(size));
        stagingOut.size = size;
        return true;
    }

    // Creates a buffer in device-local memory and fills it with `data` through a staging buffer.
    bool CreateDeviceBuffer(const UploadContext& context, const void* data, VkDeviceSize size, VkBufferUsageFlags usage, GpuBuffer& bufferOut) noexcept
    {
        const VkBufferCreateInfo bufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        };
        const VmaAllocationCreateInfo allocationCreateInfo{
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        };
        if (vkCheckErrors(vmaCreateBuffer(context.allocator, &bufferCreateInfo, &allocationCreateInfo, &bufferOut.buffer, &bufferOut.allocation, nullptr)) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to create device buffer of {} bytes", size);
            return false;
        }
        bufferOut.size = size;

        const VkBufferDeviceAddressInfo bufferDeviceAddressInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = bufferOut.buffer,
        };
        bufferOut.deviceAddress = vkGetBufferDeviceAddress(context.device, &bufferDeviceAddressInfo);

        GpuBuffer staging{};
        if (!CreateStagingBuffer(context, data, size, staging))
        {
            return false;
        }

        const bool isSuccessful = ImmediateSubmit(context, [&](VkCommandBuffer commandBuffer) {
            const VkBufferCopy region{ .size = size };
            vkCmdCopyBuffer(commandBuffer, staging.buffer, bufferOut.buffer, 1, &region);
        });

        vmaDestroyBuffer(context.allocator, staging.buffer, staging.allocation);
        return isSuccessful;
    }

    // ---------------------------------------- TEXTURES ---------------------------------------- //

    VkImageMemoryBarrier2 MakeImageBarrier(VkImage image, uint32_t baseMipLevel, uint32_t levelCount,
        VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkImageLayout oldLayout,
        VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess, VkImageLayout newLayout) noexcept
    {
        return VkImageMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = srcStage,
            .srcAccessMask = srcAccess,
            .dstStageMask = dstStage,
            .dstAccessMask = dstAccess,
            .oldLayout = oldLayout,
            .newLayout = newLayout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = baseMipLevel,
                .levelCount = levelCount,
                .layerCount = 1,
            },
        };
    }

    void PipelineBarrier(VkCommandBuffer commandBuffer, const VkImageMemoryBarrier2& barrier) noexcept
    {
        const VkDependencyInfo dependencyInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &barrier,
        };
        vkCmdPipelineBarrier2(commandBuffer, &dependencyInfo);
    }

    // Textures are read by every kind of shader (fragment, compute, ray tracing), so the final barrier targets all of them.
    constexpr VkPipelineStageFlags2 textureReadStages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    constexpr VkAccessFlags2 textureReadAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;

    bool CreateImage(const UploadContext& context, VkFormat format, uint32_t width, uint32_t height, uint32_t mipLevels, GpuTexture& textureOut) noexcept
    {
        const VkImageCreateInfo imageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = { .width = width, .height = height, .depth = 1 },
            .mipLevels = mipLevels,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        const VmaAllocationCreateInfo allocationCreateInfo{
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        };
        if (vkCheckErrors(vmaCreateImage(context.allocator, &imageCreateInfo, &allocationCreateInfo, &textureOut.image, &textureOut.allocation, nullptr)) != VK_SUCCESS)
        {
            return false;
        }

        const VkImageViewCreateInfo imageViewCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = textureOut.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .levelCount = mipLevels,
                .layerCount = 1,
            },
        };
        return (vkCheckErrors(vkCreateImageView(context.device, &imageViewCreateInfo, nullptr, &textureOut.view)) == VK_SUCCESS);
    }

    bool CanGenerateMipmaps(const UploadContext& context, VkFormat format) noexcept
    {
        VkFormatProperties2 formatProperties{
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        };
        vkGetPhysicalDeviceFormatProperties2(context.physicalDevice, format, &formatProperties);
        const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        return (formatProperties.formatProperties.optimalTilingFeatures & required) == required;
    }

    // Creates a texture from tightly packed RGBA8 pixels and generates its mipmap chain on the GPU.
    bool CreateTextureFromPixels(const UploadContext& context, const uint8_t* pixels, uint32_t width, uint32_t height, VkFormat format, GpuTexture& textureOut) noexcept
    {
        const bool generateMipmaps = CanGenerateMipmaps(context, format);
        const uint32_t mipLevels = generateMipmaps ? static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1 : 1;

        if (!CreateImage(context, format, width, height, mipLevels, textureOut))
        {
            return false;
        }

        GpuBuffer staging{};
        if (!CreateStagingBuffer(context, pixels, static_cast<VkDeviceSize>(width) * height * 4, staging))
        {
            return false;
        }

        const bool isSuccessful = ImmediateSubmit(context, [&](VkCommandBuffer commandBuffer) {
            PipelineBarrier(commandBuffer, MakeImageBarrier(textureOut.image, 0, mipLevels,
                VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));

            const VkBufferImageCopy region{
                .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .layerCount = 1 },
                .imageExtent = { .width = width, .height = height, .depth = 1 },
            };
            vkCmdCopyBufferToImage(commandBuffer, staging.buffer, textureOut.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            // Each mip level is a linearly filtered, half-size copy of the previous one.
            int32_t mipWidth = static_cast<int32_t>(width);
            int32_t mipHeight = static_cast<int32_t>(height);
            for (uint32_t level = 1; level < mipLevels; ++level)
            {
                PipelineBarrier(commandBuffer, MakeImageBarrier(textureOut.image, level - 1, 1,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL));

                const int32_t nextWidth = std::max(mipWidth / 2, 1);
                const int32_t nextHeight = std::max(mipHeight / 2, 1);
                const VkImageBlit blit{
                    .srcSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = level - 1, .layerCount = 1 },
                    .srcOffsets = { { 0, 0, 0 }, { mipWidth, mipHeight, 1 } },
                    .dstSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = level, .layerCount = 1 },
                    .dstOffsets = { { 0, 0, 0 }, { nextWidth, nextHeight, 1 } },
                };
                vkCmdBlitImage(commandBuffer, textureOut.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, textureOut.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

                mipWidth = nextWidth;
                mipHeight = nextHeight;
            }

            // All levels but the last were blit sources; the last one was only written to.
            if (mipLevels > 1)
            {
                PipelineBarrier(commandBuffer, MakeImageBarrier(textureOut.image, 0, mipLevels - 1,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    textureReadStages, textureReadAccess, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL));
            }
            PipelineBarrier(commandBuffer, MakeImageBarrier(textureOut.image, mipLevels - 1, 1,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                textureReadStages, textureReadAccess, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL));
        });

        vmaDestroyBuffer(context.allocator, staging.buffer, staging.allocation);
        return isSuccessful;
    }

    // KTX files already contain their mipmaps and their exact Vulkan format.
    bool CreateTextureFromKTX(const UploadContext& context, const std::string& path, GpuTexture& textureOut) noexcept
    {
        ktxTexture* ktx = nullptr;
        if (ktxTexture_CreateFromNamedFile(path.c_str(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &ktx) != KTX_SUCCESS)
        {
            return false;
        }

        const VkFormat format = ktxTexture_GetVkFormat(ktx);
        const bool needsTranscoding = (ktx->classId == ktxTexture2_c) && ktxTexture2_NeedsTranscoding(reinterpret_cast<ktxTexture2*>(ktx));
        if (format == VK_FORMAT_UNDEFINED || needsTranscoding || ktx->numDimensions != 2 || ktx->numFaces != 1 || ktx->isArray)
        {
            Log::Warning("TEXTURE", "{} uses an unsupported KTX layout or format", path);
            ktxTexture_Destroy(ktx);
            return false;
        }

        const uint32_t mipLevels = ktx->numLevels;
        if (!CreateImage(context, format, ktx->baseWidth, ktx->baseHeight, mipLevels, textureOut))
        {
            ktxTexture_Destroy(ktx);
            return false;
        }

        GpuBuffer staging{};
        if (!CreateStagingBuffer(context, ktxTexture_GetData(ktx), ktxTexture_GetDataSize(ktx), staging))
        {
            ktxTexture_Destroy(ktx);
            return false;
        }

        std::vector<VkBufferImageCopy> regions{};
        for (uint32_t level = 0; level < mipLevels; ++level)
        {
            ktx_size_t offset = 0;
            ktxTexture_GetImageOffset(ktx, level, 0, 0, &offset);
            regions.push_back(VkBufferImageCopy{
                .bufferOffset = offset,
                .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = level, .layerCount = 1 },
                .imageExtent = { .width = std::max(ktx->baseWidth >> level, 1u), .height = std::max(ktx->baseHeight >> level, 1u), .depth = 1 },
            });
        }

        const bool isSuccessful = ImmediateSubmit(context, [&](VkCommandBuffer commandBuffer) {
            PipelineBarrier(commandBuffer, MakeImageBarrier(textureOut.image, 0, mipLevels,
                VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
            vkCmdCopyBufferToImage(commandBuffer, staging.buffer, textureOut.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(regions.size()), regions.data());
            PipelineBarrier(commandBuffer, MakeImageBarrier(textureOut.image, 0, mipLevels,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                textureReadStages, textureReadAccess, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL));
        });

        vmaDestroyBuffer(context.allocator, staging.buffer, staging.allocation);
        ktxTexture_Destroy(ktx);
        return isSuccessful;
    }

    bool CreateTextureFromFile(const UploadContext& context, const std::string& path, bool isSRGB, GpuTexture& textureOut) noexcept
    {
        std::string extension = std::filesystem::path(path).extension().string();
        std::ranges::transform(extension, extension.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

        if (extension == ".ktx" || extension == ".ktx2")
        {
            return CreateTextureFromKTX(context, path, textureOut);
        }

        // PNG, JPEG, TGA, BMP, ... decoded to RGBA8.
        int width = 0;
        int height = 0;
        int channels = 0;
        stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
        if (pixels == nullptr)
        {
            Log::Warning("TEXTURE", "failed to decode {}: {}", path, stbi_failure_reason());
            return false;
        }

        const VkFormat format = isSRGB ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        const bool isSuccessful = CreateTextureFromPixels(context, pixels, static_cast<uint32_t>(width), static_cast<uint32_t>(height), format, textureOut);
        stbi_image_free(pixels);
        return isSuccessful;
    }

    void DestroyTexture(const UploadContext& context, GpuTexture& texture) noexcept
    {
        if (texture.view != VK_NULL_HANDLE)
        {
            vkDestroyImageView(context.device, texture.view, nullptr);
        }
        if (texture.image != VK_NULL_HANDLE)
        {
            vmaDestroyImage(context.allocator, texture.image, texture.allocation);
        }
        texture = GpuTexture{};
    }

    void DestroyBuffer(const UploadContext& context, GpuBuffer& buffer) noexcept
    {
        if (buffer.buffer != VK_NULL_HANDLE)
        {
            vmaDestroyBuffer(context.allocator, buffer.buffer, buffer.allocation);
        }
        buffer = GpuBuffer{};
    }

    // Loads every texture a scene references once and maps (path, colour space) to a texture index.
    class TextureLoader
    {
    public:
        TextureLoader(const UploadContext& context, std::vector<GpuTexture>& textures) noexcept : m_context(context), m_textures(textures) {}

        // Returns the index of the texture at `path`, or `fallbackIndex` if there is no texture or it cannot be loaded.
        uint32_t GetIndex(const std::string& path, bool isSRGB, uint32_t fallbackIndex) noexcept
        {
            if (path.empty())
            {
                return fallbackIndex;
            }

            const std::pair<std::string, bool> key{ path, isSRGB };
            if (const auto found = m_indices.find(key); found != m_indices.end())
            {
                return found->second;
            }

            GpuTexture texture{};
            uint32_t index = fallbackIndex;
            if (CreateTextureFromFile(m_context, path, isSRGB, texture))
            {
                index = static_cast<uint32_t>(m_textures.size());
                m_textures.push_back(texture);
            }
            else
            {
                Log::Warning("TEXTURE", "failed to load {}, using a fallback texture", path);
                DestroyTexture(m_context, texture);
            }

            m_indices.emplace(key, index);
            return index;
        }

    private:
        const UploadContext& m_context;
        std::vector<GpuTexture>& m_textures;
        std::map<std::pair<std::string, bool>, uint32_t> m_indices{};
    };
}

bool UploadScene(const UploadContext& context, const Scene& scene, GpuScene& gpuSceneOut) noexcept
{
    if (scene.vertices.empty() || scene.indices.empty())
    {
        Log::Error("SCENE", "cannot upload an empty scene");
        return false;
    }

    const auto startTime = std::chrono::steady_clock::now();
    GpuScene gpuScene{};

    // ---------------------------------------- GEOMETRY ---------------------------------------- //

    // Usable by the rasteriser (vertex/index buffer), by compute shaders through the device address (storage buffer)
    // and as input for building ray tracing acceleration structures.
    const VkBufferUsageFlags geometryUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

    bool isSuccessful =
        CreateDeviceBuffer(context, scene.vertices.data(), sizeof(Vertex) * scene.vertices.size(), geometryUsage | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, gpuScene.vertexBuffer) &&
        CreateDeviceBuffer(context, scene.indices.data(), sizeof(uint32_t) * scene.indices.size(), geometryUsage | VK_BUFFER_USAGE_INDEX_BUFFER_BIT, gpuScene.indexBuffer);

    gpuScene.vertexCount = static_cast<uint32_t>(scene.vertices.size());
    gpuScene.indexCount = static_cast<uint32_t>(scene.indices.size());
    gpuScene.meshes = scene.meshes;

    // ---------------------------------------- TEXTURES ---------------------------------------- //

    const uint8_t whitePixel[4] = { 255, 255, 255, 255 };
    const uint8_t flatNormalPixel[4] = { 128, 128, 255, 255 }; // tangent-space normal (0, 0, 1)
    gpuScene.textures.resize(2);
    isSuccessful = isSuccessful &&
        CreateTextureFromPixels(context, whitePixel, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, gpuScene.textures[whiteTextureIndex]) &&
        CreateTextureFromPixels(context, flatNormalPixel, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, gpuScene.textures[flatNormalTextureIndex]);

    // ---------------------------------------- MATERIALS ---------------------------------------- //

    std::vector<GpuMaterial> materials{};
    TextureLoader textureLoader(context, gpuScene.textures);

    // Colour data is stored in sRGB, while normals, metallic and roughness are linear values.
    for (const Material& material : scene.materials)
    {
        if (!isSuccessful)
        {
            break;
        }

        materials.push_back(GpuMaterial{
            .baseColour = material.baseColour,
            .emissive = material.emissive,
            .metallic = material.metallic,
            .roughness = material.roughness,
            .alphaCutoff = material.alphaCutoff,
            .alphaMode = static_cast<uint32_t>(material.alphaMode),
            .isDoubleSided = material.isDoubleSided ? 1u : 0u,
            .baseColourTexture = textureLoader.GetIndex(material.baseColourTexturePath, true, whiteTextureIndex),
            .metallicRoughnessTexture = textureLoader.GetIndex(material.metallicRoughnessTexturePath, false, whiteTextureIndex),
            .normalTexture = textureLoader.GetIndex(material.normalTexturePath, false, flatNormalTextureIndex),
            .emissiveTexture = textureLoader.GetIndex(material.emissiveTexturePath, true, whiteTextureIndex),
        });
    }

    if (materials.empty())
    {
        const Material defaultMaterial{};
        materials.push_back(GpuMaterial{
            .baseColour = defaultMaterial.baseColour,
            .emissive = defaultMaterial.emissive,
            .metallic = defaultMaterial.metallic,
            .roughness = defaultMaterial.roughness,
            .alphaCutoff = defaultMaterial.alphaCutoff,
            .alphaMode = static_cast<uint32_t>(defaultMaterial.alphaMode),
            .isDoubleSided = 0,
            .baseColourTexture = whiteTextureIndex,
            .metallicRoughnessTexture = whiteTextureIndex,
            .normalTexture = flatNormalTextureIndex,
            .emissiveTexture = whiteTextureIndex,
        });
    }

    isSuccessful = isSuccessful &&
        CreateDeviceBuffer(context, materials.data(), sizeof(GpuMaterial) * materials.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, gpuScene.materialBuffer);

    // ---------------------------------------- SAMPLER ---------------------------------------- //

    VkPhysicalDeviceProperties2 physicalDeviceProperties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    };
    vkGetPhysicalDeviceProperties2(context.physicalDevice, &physicalDeviceProperties);

    const VkSamplerCreateInfo samplerCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .anisotropyEnable = VK_TRUE,
        .maxAnisotropy = std::min(8.0f, physicalDeviceProperties.properties.limits.maxSamplerAnisotropy),
        .maxLod = VK_LOD_CLAMP_NONE,
    };
    isSuccessful = isSuccessful && (vkCheckErrors(vkCreateSampler(context.device, &samplerCreateInfo, nullptr, &gpuScene.sampler)) == VK_SUCCESS);

    if (!isSuccessful)
    {
        Log::Error("SCENE", "failed to upload the scene to the GPU");
        DestroyScene(context, gpuScene);
        return false;
    }

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
    const VkDeviceSize geometryBytes = gpuScene.vertexBuffer.size + gpuScene.indexBuffer.size;
    Log::Info("SCENE", "uploaded {} vertices, {} triangles, {} materials, {} textures ({:.1f} MiB geometry) in {:.2f} s",
        gpuScene.vertexCount, gpuScene.indexCount / 3, materials.size(), gpuScene.textures.size(), static_cast<double>(geometryBytes) / (1024.0 * 1024.0), seconds);

    gpuSceneOut = std::move(gpuScene);
    return true;
}

void DestroyScene(const UploadContext& context, GpuScene& gpuScene) noexcept
{
    if (gpuScene.sampler != VK_NULL_HANDLE)
    {
        vkDestroySampler(context.device, gpuScene.sampler, nullptr);
    }
    for (GpuTexture& texture : gpuScene.textures)
    {
        DestroyTexture(context, texture);
    }
    DestroyBuffer(context, gpuScene.materialBuffer);
    DestroyBuffer(context, gpuScene.indexBuffer);
    DestroyBuffer(context, gpuScene.vertexBuffer);
    gpuScene = GpuScene{};
}
