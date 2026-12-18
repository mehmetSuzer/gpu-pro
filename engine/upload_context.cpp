
#include "upload_context.hpp"

#include "error.hpp"
#include "log.hpp"

bool UploadContext::ImmediateSubmit(const std::function<void(VkCommandBuffer)>& record) const noexcept
{
    const VkCommandBufferAllocateInfo commandBufferAllocateInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = commandPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    if (vkCheckErrors(vkAllocateCommandBuffers(device, &commandBufferAllocateInfo, &commandBuffer)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to allocate a one-time command buffer");
        return false;
    }

    const VkCommandBufferBeginInfo commandBufferBeginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkCheckErrors(vkBeginCommandBuffer(commandBuffer, &commandBufferBeginInfo)) != VK_SUCCESS)
    {
        vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
        return false;
    }
    record(commandBuffer);
    if (vkCheckErrors(vkEndCommandBuffer(commandBuffer)) != VK_SUCCESS)
    {
        vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
        return false;
    }

    const VkFenceCreateInfo fenceCreateInfo{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    VkFence fence = VK_NULL_HANDLE;
    if (vkCheckErrors(vkCreateFence(device, &fenceCreateInfo, nullptr, &fence)) != VK_SUCCESS)
    {
        vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
        return false;
    }

    const VkCommandBufferSubmitInfo commandBufferSubmitInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = commandBuffer,
    };
    const VkSubmitInfo2 submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &commandBufferSubmitInfo,
    };

    bool isSuccessful = (vkCheckErrors(vkQueueSubmit2(queue, 1, &submitInfo, fence)) == VK_SUCCESS);
    isSuccessful = isSuccessful && (vkCheckErrors(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX)) == VK_SUCCESS);

    vkDestroyFence(device, fence, nullptr);
    vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
    return isSuccessful;
}
