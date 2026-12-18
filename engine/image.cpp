
#include "image.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <utility>
#include <vector>

#include <ktx.h>
#include <ktxvulkan.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "buffer.hpp"
#include "error.hpp"
#include "log.hpp"

namespace
{
    // Textures are read by every kind of shader (fragment, compute, ray tracing), so the final barrier targets all of them.
    constexpr VkPipelineStageFlags2 textureReadStages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    constexpr VkAccessFlags2 textureReadAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;

    bool CanGenerateMipmaps(const UploadContext& context, VkFormat format) noexcept
    {
        VkFormatProperties2 formatProperties{
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        };
        vkGetPhysicalDeviceFormatProperties2(context.physicalDevice, format, &formatProperties);
        const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        return (formatProperties.formatProperties.optimalTilingFeatures & required) == required;
    }
}

// ---------------------------------------- BARRIERS ---------------------------------------- //

VkImageMemoryBarrier2 MakeImageBarrier(VkImage image, uint32_t baseMipLevel, uint32_t levelCount,
    VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkImageLayout oldLayout,
    VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess, VkImageLayout newLayout,
    VkImageAspectFlags aspect) noexcept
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
            .aspectMask = aspect,
            .baseMipLevel = baseMipLevel,
            .levelCount = levelCount,
            .layerCount = 1,
        },
    };
}

void CmdImageBarrier(VkCommandBuffer commandBuffer, const VkImageMemoryBarrier2& barrier) noexcept
{
    const VkDependencyInfo dependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &barrier,
    };
    vkCmdPipelineBarrier2(commandBuffer, &dependencyInfo);
}

// ---------------------------------------- LIFETIME ---------------------------------------- //

Image::~Image() noexcept
{
    Destroy();
}

Image::Image(Image&& other) noexcept
    : m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
    , m_allocator(std::exchange(other.m_allocator, VK_NULL_HANDLE))
    , m_image(std::exchange(other.m_image, VK_NULL_HANDLE))
    , m_allocation(std::exchange(other.m_allocation, VK_NULL_HANDLE))
    , m_view(std::exchange(other.m_view, VK_NULL_HANDLE))
    , m_format(std::exchange(other.m_format, VK_FORMAT_UNDEFINED))
    , m_extent(std::exchange(other.m_extent, VkExtent2D{}))
    , m_mipLevels(std::exchange(other.m_mipLevels, 0))
{
}

Image& Image::operator=(Image&& other) noexcept
{
    if (this != &other)
    {
        Destroy();
        m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
        m_allocator = std::exchange(other.m_allocator, VK_NULL_HANDLE);
        m_image = std::exchange(other.m_image, VK_NULL_HANDLE);
        m_allocation = std::exchange(other.m_allocation, VK_NULL_HANDLE);
        m_view = std::exchange(other.m_view, VK_NULL_HANDLE);
        m_format = std::exchange(other.m_format, VK_FORMAT_UNDEFINED);
        m_extent = std::exchange(other.m_extent, VkExtent2D{});
        m_mipLevels = std::exchange(other.m_mipLevels, 0);
    }
    return *this;
}

void Image::Destroy() noexcept
{
    if (m_view != VK_NULL_HANDLE)
    {
        vkDestroyImageView(m_device, m_view, nullptr);
    }
    if (m_image != VK_NULL_HANDLE)
    {
        vmaDestroyImage(m_allocator, m_image, m_allocation);
    }
    m_device = VK_NULL_HANDLE;
    m_allocator = VK_NULL_HANDLE;
    m_image = VK_NULL_HANDLE;
    m_allocation = VK_NULL_HANDLE;
    m_view = VK_NULL_HANDLE;
    m_format = VK_FORMAT_UNDEFINED;
    m_extent = VkExtent2D{};
    m_mipLevels = 0;
}

// ---------------------------------------- CREATION ---------------------------------------- //

bool Image::Create(const UploadContext& context, VkFormat format, VkExtent2D extent, uint32_t mipLevels,
    VkImageUsageFlags usage, VkImageAspectFlags aspect, Image& imageOut) noexcept
{
    Image image{};
    image.m_device = context.device;
    image.m_allocator = context.allocator;
    image.m_format = format;
    image.m_extent = extent;
    image.m_mipLevels = mipLevels;

    const VkImageCreateInfo imageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = { .width = extent.width, .height = extent.height, .depth = 1 },
        .mipLevels = mipLevels,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VmaAllocationCreateInfo allocationCreateInfo{
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    if (vkCheckErrors(vmaCreateImage(context.allocator, &imageCreateInfo, &allocationCreateInfo, &image.m_image, &image.m_allocation, nullptr)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create a {}x{} image", extent.width, extent.height);
        return false;
    }

    const VkImageViewCreateInfo imageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image.m_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange = {
            .aspectMask = aspect,
            .levelCount = mipLevels,
            .layerCount = 1,
        },
    };
    if (vkCheckErrors(vkCreateImageView(context.device, &imageViewCreateInfo, nullptr, &image.m_view)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create an image view");
        return false;
    }

    imageOut = std::move(image);
    return true;
}

bool Image::CreateTextureFromPixels(const UploadContext& context, const uint8_t* pixels, uint32_t width, uint32_t height,
    VkFormat format, Image& imageOut) noexcept
{
    const bool generateMipmaps = CanGenerateMipmaps(context, format);
    const uint32_t mipLevels = generateMipmaps ? static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1 : 1;

    Image image{};
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!Create(context, format, VkExtent2D{ width, height }, mipLevels, usage, VK_IMAGE_ASPECT_COLOR_BIT, image))
    {
        return false;
    }

    const VkDeviceSize size = static_cast<VkDeviceSize>(width) * height * 4;
    Buffer staging{};
    if (!Buffer::CreateHostVisible(context, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging))
    {
        return false;
    }
    std::memcpy(staging.GetMappedData(), pixels, static_cast<size_t>(size));
    if (!staging.Flush())
        return false;

    const VkImage handle = image.GetHandle();
    const bool isSuccessful = context.ImmediateSubmit([&](VkCommandBuffer commandBuffer) {
        CmdImageBarrier(commandBuffer, MakeImageBarrier(handle, 0, mipLevels,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));

        const VkBufferImageCopy region{
            .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .layerCount = 1 },
            .imageExtent = { .width = width, .height = height, .depth = 1 },
        };
        vkCmdCopyBufferToImage(commandBuffer, staging.GetHandle(), handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        // Each mip level is a linearly filtered, half-size copy of the previous one.
        int32_t mipWidth = static_cast<int32_t>(width);
        int32_t mipHeight = static_cast<int32_t>(height);
        for (uint32_t level = 1; level < mipLevels; ++level)
        {
            CmdImageBarrier(commandBuffer, MakeImageBarrier(handle, level - 1, 1,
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
            vkCmdBlitImage(commandBuffer, handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

            mipWidth = nextWidth;
            mipHeight = nextHeight;
        }

        // All levels but the last were blit sources; the last one was only written to.
        if (mipLevels > 1)
        {
            CmdImageBarrier(commandBuffer, MakeImageBarrier(handle, 0, mipLevels - 1,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                textureReadStages, textureReadAccess, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL));
        }
        CmdImageBarrier(commandBuffer, MakeImageBarrier(handle, mipLevels - 1, 1,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            textureReadStages, textureReadAccess, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL));
    });
    if (!isSuccessful)
    {
        return false;
    }

    imageOut = std::move(image);
    return true;
}

bool Image::CreateTextureFromKTX(const UploadContext& context, const std::string& path, Image& imageOut) noexcept
{
    ktxTexture* ktx = nullptr;
    if (ktxTexture_CreateFromNamedFile(path.c_str(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &ktx) != KTX_SUCCESS)
    {
        return false;
    }

    // Releases the KTX data on every return path.
    struct KtxDeleter { ktxTexture* texture; ~KtxDeleter() { ktxTexture_Destroy(texture); } } ktxDeleter{ ktx };

    const VkFormat format = ktxTexture_GetVkFormat(ktx);
    const bool needsTranscoding = (ktx->classId == ktxTexture2_c) && ktxTexture2_NeedsTranscoding(reinterpret_cast<ktxTexture2*>(ktx));
    if (!ktx->baseWidth || !ktx->baseHeight || !ktx->numLevels || !ktxTexture_GetData(ktx) ||
        ktx->numLevels > static_cast<uint32_t>(std::bit_width(std::max(ktx->baseWidth, ktx->baseHeight))) ||
        format == VK_FORMAT_UNDEFINED || needsTranscoding || ktx->numDimensions != 2 || ktx->numFaces != 1 || ktx->isArray)
    {
        Log::Warning("TEXTURE", "{} uses an unsupported KTX layout or format", path);
        return false;
    }

    const uint32_t mipLevels = ktx->numLevels;
    Image image{};
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!Create(context, format, VkExtent2D{ ktx->baseWidth, ktx->baseHeight }, mipLevels, usage, VK_IMAGE_ASPECT_COLOR_BIT, image))
    {
        return false;
    }

    Buffer staging{};
    if (!Buffer::CreateHostVisible(context, ktxTexture_GetDataSize(ktx), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging))
    {
        return false;
    }
    std::memcpy(staging.GetMappedData(), ktxTexture_GetData(ktx), ktxTexture_GetDataSize(ktx));
    if (!staging.Flush())
        return false;

    std::vector<VkBufferImageCopy> regions{};
    for (uint32_t level = 0; level < mipLevels; ++level)
    {
        ktx_size_t offset = 0;
        if (ktxTexture_GetImageOffset(ktx, level, 0, 0, &offset) != KTX_SUCCESS ||
            offset >= ktxTexture_GetDataSize(ktx))
            return false;
        regions.push_back(VkBufferImageCopy{
            .bufferOffset = offset,
            .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = level, .layerCount = 1 },
            .imageExtent = { .width = std::max(ktx->baseWidth >> level, 1u), .height = std::max(ktx->baseHeight >> level, 1u), .depth = 1 },
        });
    }

    const VkImage handle = image.GetHandle();
    const bool isSuccessful = context.ImmediateSubmit([&](VkCommandBuffer commandBuffer) {
        CmdImageBarrier(commandBuffer, MakeImageBarrier(handle, 0, mipLevels,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
        vkCmdCopyBufferToImage(commandBuffer, staging.GetHandle(), handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(regions.size()), regions.data());
        CmdImageBarrier(commandBuffer, MakeImageBarrier(handle, 0, mipLevels,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            textureReadStages, textureReadAccess, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL));
    });
    if (!isSuccessful)
    {
        return false;
    }

    imageOut = std::move(image);
    return true;
}

bool Image::CreateTextureFromFile(const UploadContext& context, const std::string& path, bool isSRGB, Image& imageOut) noexcept
{
    std::string extension = std::filesystem::path(path).extension().string();
    std::ranges::transform(extension, extension.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (extension == ".ktx" || extension == ".ktx2")
    {
        return CreateTextureFromKTX(context, path, imageOut);
    }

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
    const bool isSuccessful = CreateTextureFromPixels(context, pixels, static_cast<uint32_t>(width), static_cast<uint32_t>(height), format, imageOut);
    stbi_image_free(pixels);
    return isSuccessful;
}
