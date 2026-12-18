#pragma once

#include <functional>

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

// Vulkan objects needed to create GPU resources and upload data to them.
struct UploadContext
{
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;

    bool hardwareTracing = false;

    // Records commands with `record`, submits them and blocks until the GPU has executed them.
    // Meant for one-off work at load time (uploads, layout transitions), not for per-frame rendering.
    bool ImmediateSubmit(const std::function<void(VkCommandBuffer)>& record) const noexcept;
};
