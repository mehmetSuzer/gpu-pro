#pragma once

#include <cstdint>
#include <string>

#include <vulkan/vulkan.h>
#include <vma/vk_mem_alloc.h>

#include "upload_context.hpp"

// A 2D Vulkan image, its memory and a view covering all of its mip levels. The image is destroyed when the
// object is destroyed or Destroy() is called, so it must not outlive the device and allocator it was created
// with. Move-only.
//
// Typical uses: textures (CreateTextureFrom...), depth buffers and storage images written by compute or
// ray tracing shaders (Create).
class Image final
{
public:
    Image() noexcept = default;
    ~Image() noexcept;

    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    Image(Image&& other) noexcept;
    Image& operator=(Image&& other) noexcept;

    // Creates an image in device-local memory with undefined content and layout VK_IMAGE_LAYOUT_UNDEFINED.
    static bool Create(const UploadContext& context, VkFormat format, VkExtent2D extent, uint32_t mipLevels,
        VkImageUsageFlags usage, VkImageAspectFlags aspect, Image& imageOut) noexcept;

    // Creates a sampled texture from tightly packed RGBA8 pixels and generates its mipmaps on the GPU
    // (if the format supports linear blits). The result is in VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL.
    static bool CreateTextureFromPixels(const UploadContext& context, const uint8_t* pixels, uint32_t width, uint32_t height,
        VkFormat format, Image& imageOut) noexcept;

    // Loads a texture from a file: KTX/KTX2 (with their own mipmaps and format) or PNG/JPEG/TGA/BMP (decoded to RGBA8).
    // `isSRGB` selects the format of decoded images: true for colours, false for data such as normals or roughness.
    // The result is in VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL.
    static bool CreateTextureFromFile(const UploadContext& context, const std::string& path, bool isSRGB, Image& imageOut) noexcept;

    void Destroy() noexcept;

    bool IsValid() const noexcept { return m_image != VK_NULL_HANDLE; }
    VkImage GetHandle() const noexcept { return m_image; }
    VkImageView GetView() const noexcept { return m_view; }
    VkFormat GetFormat() const noexcept { return m_format; }
    VkExtent2D GetExtent() const noexcept { return m_extent; }
    uint32_t GetMipLevels() const noexcept { return m_mipLevels; }

private:
    static bool CreateTextureFromKTX(const UploadContext& context, const std::string& path, Image& imageOut) noexcept;

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkImage m_image = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkImageView m_view = VK_NULL_HANDLE;
    VkFormat m_format = VK_FORMAT_UNDEFINED;
    VkExtent2D m_extent{};
    uint32_t m_mipLevels = 0;
};

// Builds a layout transition / memory barrier for mip levels [baseMipLevel, baseMipLevel + levelCount) of a colour image.
VkImageMemoryBarrier2 MakeImageBarrier(VkImage image, uint32_t baseMipLevel, uint32_t levelCount,
    VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkImageLayout oldLayout,
    VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess, VkImageLayout newLayout,
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) noexcept;

// Records a single image barrier.
void CmdImageBarrier(VkCommandBuffer commandBuffer, const VkImageMemoryBarrier2& barrier) noexcept;
