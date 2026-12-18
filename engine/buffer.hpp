#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include "upload_context.hpp"

// A Vulkan buffer and its memory. The buffer is destroyed when the object is destroyed or Destroy() is called,
// so it must not outlive the device and allocator it was created with. Move-only.
//
// Typical uses:
//   - device-local: vertex/index buffers, materials, BVH nodes, acceleration structures (CreateDeviceLocal)
//   - host-visible: staging buffers, per-frame data written by the CPU (CreateHostVisible)
class Buffer final
{
public:
    Buffer() noexcept = default;
    ~Buffer() noexcept;

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    // Creates an empty buffer in device-local (fast GPU) memory. The CPU cannot write to it directly.
    static bool CreateDeviceLocal(const UploadContext& context, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& bufferOut) noexcept;

    // Creates a buffer in device-local memory and fills it with `data` through a temporary staging buffer.
    static bool CreateDeviceLocal(const UploadContext& context, const void* data, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& bufferOut) noexcept;

    // Creates a buffer the CPU can write to through GetMappedData(); it stays mapped for its whole lifetime.
    static bool CreateHostVisible(const UploadContext& context, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& bufferOut) noexcept;

    void Destroy() noexcept;

    bool IsValid() const noexcept { return m_buffer != VK_NULL_HANDLE; }
    VkBuffer GetHandle() const noexcept { return m_buffer; }
    VkDeviceSize GetSize() const noexcept { return m_size; }
    bool Flush() const noexcept { return vmaFlushAllocation(m_allocator, m_allocation, 0, VK_WHOLE_SIZE) == VK_SUCCESS; }
    void* GetMappedData() const noexcept { return m_mappedData; } // nullptr unless created with CreateHostVisible

    // GPU address for shaders (pointers in Slang) and acceleration structure builds.
    // 0 unless the buffer was created with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT (CreateDeviceLocal always adds it).
    VkDeviceAddress GetDeviceAddress() const noexcept { return m_deviceAddress; }

private:
    static bool Create(const UploadContext& context, VkDeviceSize size, VkBufferUsageFlags usage, const VmaAllocationCreateInfo& allocationCreateInfo, Buffer& bufferOut) noexcept;

    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkDeviceSize m_size = 0;
    VkDeviceAddress m_deviceAddress = 0;
    void* m_mappedData = nullptr;
};
