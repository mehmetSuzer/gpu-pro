
#include "buffer.hpp"

#include <cstring>
#include <utility>

#include "error.hpp"
#include "log.hpp"

Buffer::~Buffer() noexcept
{
    Destroy();
}

Buffer::Buffer(Buffer&& other) noexcept
    : m_allocator(std::exchange(other.m_allocator, VK_NULL_HANDLE))
    , m_buffer(std::exchange(other.m_buffer, VK_NULL_HANDLE))
    , m_allocation(std::exchange(other.m_allocation, VK_NULL_HANDLE))
    , m_size(std::exchange(other.m_size, 0))
    , m_deviceAddress(std::exchange(other.m_deviceAddress, 0))
    , m_mappedData(std::exchange(other.m_mappedData, nullptr))
{
}

Buffer& Buffer::operator=(Buffer&& other) noexcept
{
    if (this != &other)
    {
        Destroy();
        m_allocator = std::exchange(other.m_allocator, VK_NULL_HANDLE);
        m_buffer = std::exchange(other.m_buffer, VK_NULL_HANDLE);
        m_allocation = std::exchange(other.m_allocation, VK_NULL_HANDLE);
        m_size = std::exchange(other.m_size, 0);
        m_deviceAddress = std::exchange(other.m_deviceAddress, 0);
        m_mappedData = std::exchange(other.m_mappedData, nullptr);
    }
    return *this;
}

void Buffer::Destroy() noexcept
{
    if (m_buffer != VK_NULL_HANDLE)
    {
        vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
    }
    m_allocator = VK_NULL_HANDLE;
    m_buffer = VK_NULL_HANDLE;
    m_allocation = VK_NULL_HANDLE;
    m_size = 0;
    m_deviceAddress = 0;
    m_mappedData = nullptr;
}

bool Buffer::Create(const UploadContext& context, VkDeviceSize size, VkBufferUsageFlags usage, const VmaAllocationCreateInfo& allocationCreateInfo, Buffer& bufferOut) noexcept
{
    Buffer buffer{};
    buffer.m_allocator = context.allocator;
    buffer.m_size = size;

    const VkBufferCreateInfo bufferCreateInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
    };
    VmaAllocationInfo allocationInfo{};
    if (vkCheckErrors(vmaCreateBuffer(context.allocator, &bufferCreateInfo, &allocationCreateInfo, &buffer.m_buffer, &buffer.m_allocation, &allocationInfo)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create a buffer of {} bytes", size);
        return false;
    }
    buffer.m_mappedData = allocationInfo.pMappedData;

    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
    {
        const VkBufferDeviceAddressInfo bufferDeviceAddressInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = buffer.m_buffer,
        };
        buffer.m_deviceAddress = vkGetBufferDeviceAddress(context.device, &bufferDeviceAddressInfo);
    }

    bufferOut = std::move(buffer);
    return true;
}

bool Buffer::CreateDeviceLocal(const UploadContext& context, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& bufferOut) noexcept
{
    const VmaAllocationCreateInfo allocationCreateInfo{
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    return Create(context, size, usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, allocationCreateInfo, bufferOut);
}

bool Buffer::CreateDeviceLocal(const UploadContext& context, const void* data, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& bufferOut) noexcept
{
    Buffer buffer{};
    if (!CreateDeviceLocal(context, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, buffer))
    {
        return false;
    }

    Buffer staging{};
    if (!CreateHostVisible(context, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging))
    {
        return false;
    }
    std::memcpy(staging.GetMappedData(), data, static_cast<size_t>(size));
    if (!staging.Flush())
        return false;

    const bool isSuccessful = context.ImmediateSubmit([&](VkCommandBuffer commandBuffer) {
        const VkBufferCopy region{ .size = size };
        vkCmdCopyBuffer(commandBuffer, staging.GetHandle(), buffer.GetHandle(), 1, &region);
        const VkMemoryBarrier2 ready{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
        };
        const VkDependencyInfo dependency{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1, .pMemoryBarriers = &ready,
        };
        vkCmdPipelineBarrier2(commandBuffer, &dependency);
    });
    if (!isSuccessful)
    {
        Log::Error("VULKAN", "failed to upload {} bytes to a device-local buffer", size);
        return false;
    }

    bufferOut = std::move(buffer);
    return true;
}

bool Buffer::CreateHostVisible(const UploadContext& context, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& bufferOut) noexcept
{
    const VmaAllocationCreateInfo allocationCreateInfo{
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO,
    };
    return Create(context, size, usage, allocationCreateInfo, bufferOut);
}
