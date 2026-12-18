
#include <algorithm>
#include <charconv>
#include <cstring>
#include <format>
#include <string>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#undef VMA_IMPLEMENTATION

#include "log.hpp"
#include "error.hpp"
#include "vertex.hpp"
#include "camera.hpp"
#include "debug_menu.hpp"
#include "transform.hpp"
#include "ray_tracing.hpp"

#define UNUSED(x) (void(x))

// ------------------------------------------------------------ WINDOW --------------------------------------------------------------- //

uint32_t windowWidth = 960;
uint32_t windowHeight = 640;

GLFWwindow* window = nullptr;

// ------------------------------------------------------------ VULKAN CONTEXT --------------------------------------------------------------- //

constexpr uint32_t vulkanAPIMajor = 1;
constexpr uint32_t vulkanAPIMinor = 4;

constexpr uint32_t queueFamilyIndexNotFound = UINT32_MAX;

constexpr std::array rayTracingExtensions{
    VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
    VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
    VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
};

VkInstance instance = VK_NULL_HANDLE;
VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
VkSurfaceKHR surface = VK_NULL_HANDLE;
VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
uint32_t queueFamilyIndex = queueFamilyIndexNotFound;
VkDevice device = VK_NULL_HANDLE;
VkQueue queue = VK_NULL_HANDLE;
VmaAllocator allocator = VMA_NULL;

// ------------------------------------------------------------ SWAPCHAIN --------------------------------------------------------------- //

VkSwapchainKHR swapchain = VK_NULL_HANDLE;
std::vector<VkImage> images{};
std::vector<VkImageView> imageViews{};
VkSurfaceFormatKHR surfaceFormat{};
VkExtent2D extent{};
VkFormat depthFormat = VK_FORMAT_UNDEFINED;
VkImage depthImage = VK_NULL_HANDLE;
VkImageView depthImageView = VK_NULL_HANDLE;
VmaAllocation depthImageAllocation = VMA_NULL;
std::vector<VkSemaphore> renderCompleteSemaphores{};
uint32_t imageIndex = 0;
bool updateSwapchain = false;

// ------------------------------------------------------------ MESH --------------------------------------------------------------- //

Transform transform{
    .position = glm::vec3(0.0f, 0.0f, 0.0f),
    .rotation = glm::identity<glm::quat>(),
    .scale = glm::vec3(1.0f, 1.0f, 1.0f),
};

// ------------------------------------------------------------ COMMAND POOL --------------------------------------------------------------- //

constexpr uint32_t maxFrameCountInFlight = 2;

VkCommandPool commandPool = VK_NULL_HANDLE;
std::array<VkCommandBuffer, maxFrameCountInFlight> commandBuffers{};

// ------------------------------------------------------------ SYNC OBJECTS --------------------------------------------------------------- //

uint32_t frameIndex = 0;
std::array<VkSemaphore, maxFrameCountInFlight> imageAcquireSemaphores{};
std::array<VkFence, maxFrameCountInFlight> fences{};

// ------------------------------------------------------------ SHADER DATA --------------------------------------------------------------- //

struct ShaderData
{
    glm::mat4 modelMatrix;
    glm::mat4 viewMatrix;
    glm::mat4 projectionMatrix;
    glm::mat3 normalMatrix;
    glm::vec3 lightPosition;
};
struct FrameUniforms
{
    ShaderData raster;
    alignas(16) WalkData walk;
};
ShaderData shaderData;

// ------------------------------------------------------------ CAMERA --------------------------------------------------------------- //

const Camera initialCamera(glm::vec3(0.0f, 0.0f, 6.0f), glm::identity<glm::quat>(), glm::radians(45.0f), 0.1f, 100.0f);
Camera camera = initialCamera;
bool resetCameraCursor = true;
bool debugMenuOpen = false;
bool toggleSoftware = false;
bool toggleComparison = false;
bool toggleGraph = false;
bool toggleCamera = false;
bool jumpRequested = false;
bool fixedCamera = false;
constexpr float cursorSensitivity = 0.001f;
constexpr float zoomSensitivity = 0.1f;

// ------------------------------------------------------------ GLFW CALLBACKS --------------------------------------------------------------- //

static void MonitorCallback(GLFWmonitor* monitor, int event) noexcept
{
    const char* name = glfwGetMonitorName(monitor);
    const char* state = (event == GLFW_CONNECTED) ? "connected" : "disconnected";
    Log::Info("GLFW", "monitor {} is {}", name, state);
}

static void ErrorCallback(int error, const char* description) noexcept
{
    switch (error)
    {
        case GLFW_NOT_INITIALIZED:       Log::Error("GLFW", "not initialised: {}", description);           break;
        case GLFW_NO_CURRENT_CONTEXT:    Log::Error("GLFW", "no current context: {}", description);        break;
        case GLFW_INVALID_ENUM:          Log::Error("GLFW", "invalid enum: {}", description);              break;
        case GLFW_INVALID_VALUE:         Log::Error("GLFW", "invalid value: {}", description);             break;
        case GLFW_OUT_OF_MEMORY:         Log::Error("GLFW", "out of memory: {}", description);             break;
        case GLFW_API_UNAVAILABLE:       Log::Error("GLFW", "API unavailable: {}", description);           break;
        case GLFW_VERSION_UNAVAILABLE:   Log::Error("GLFW", "version unavailable: {}", description);       break;
        case GLFW_PLATFORM_ERROR:        Log::Error("GLFW", "platform error: {}", description);            break;
        case GLFW_FORMAT_UNAVAILABLE:    Log::Error("GLFW", "format unavailable: {}", description);        break;
        case GLFW_NO_WINDOW_CONTEXT:     Log::Error("GLFW", "no window context: {}", description);         break;
        case GLFW_CURSOR_UNAVAILABLE:    Log::Error("GLFW", "cursor unavailable: {}", description);        break;
        case GLFW_FEATURE_UNAVAILABLE:   Log::Error("GLFW", "feature unavailable: {}", description);       break;
        case GLFW_FEATURE_UNIMPLEMENTED: Log::Error("GLFW", "feature unimplemented: {}", description);     break;
        case GLFW_PLATFORM_UNAVAILABLE:  Log::Error("GLFW", "platform unavailable: {}", description);      break;
        default:                         Log::Error("GLFW", "unknown error ({}): {}", error, description); break;
    }
}

// ------------------------------------------------------------ WINDOW CALLBACKS --------------------------------------------------------------- //

static void FramebufferSizeCallback(GLFWwindow* w, int width, int height) noexcept
{
    UNUSED(w);
    windowWidth = static_cast<uint32_t>(width);
    windowHeight = static_cast<uint32_t>(height);
    updateSwapchain = true;
}

static void SetDebugMenuOpen(GLFWwindow* w, bool open)
{
    debugMenuOpen = open;
    auto* debugMenu = static_cast<DebugMenu*>(glfwGetWindowUserPointer(w));
    debugMenu->SetOpen(open);
    resetCameraCursor = true;
    glfwSetInputMode(w, GLFW_CURSOR, (open || fixedCamera) ? GLFW_CURSOR_NORMAL : GLFW_CURSOR_DISABLED);
}

static void KeyCallback(GLFWwindow* w, int key, int, int action, int)
{
    if (action != GLFW_PRESS)
        return;

    if (key == GLFW_KEY_F1 && glfwGetWindowUserPointer(w) != nullptr)
        SetDebugMenuOpen(w, !debugMenuOpen);
    else if (key == GLFW_KEY_F2)
        toggleGraph = true;
    else if (key == GLFW_KEY_R && !debugMenuOpen)
        toggleSoftware = true;
    else if (key == GLFW_KEY_C && !debugMenuOpen)
        toggleComparison = true;
    else if (key == GLFW_KEY_V && !debugMenuOpen)
        toggleCamera = true;
    else if (key == GLFW_KEY_SPACE && !debugMenuOpen && !fixedCamera)
        jumpRequested = true;
    else if (key == GLFW_KEY_ESCAPE)
    {
        if (debugMenuOpen)
            SetDebugMenuOpen(w, false);
        else
            glfwSetWindowShouldClose(w, GLFW_TRUE);
    }
}

void ScrollCallback(GLFWwindow* w, double xOffset, double yOffset) noexcept
{
    UNUSED(w);
    UNUSED(xOffset);
    if (debugMenuOpen || fixedCamera)
        return;

    camera.Zoom(static_cast<float>(yOffset), zoomSensitivity);
}

void CursorPositionCallback(GLFWwindow* w, double xPosition, double yPosition) noexcept
{
    UNUSED(w);
    if (debugMenuOpen || fixedCamera)
        return;

    static double xLastPosition = 0.0;
    static double yLastPosition = 0.0;

    if (resetCameraCursor)
    {
        xLastPosition = xPosition;
        yLastPosition = yPosition;
        resetCameraCursor = false;
        return;
    }

    const double dx = xPosition - xLastPosition;
    const double dy = yPosition - yLastPosition;

    xLastPosition = xPosition;
    yLastPosition = yPosition;

    camera.Rotate(static_cast<float>(dx), static_cast<float>(dy), cursorSensitivity);
}

// ------------------------------------------------------------ VULKAN HELPER FUNCTIONS --------------------------------------------------------------- //

static bool AreLayersSupported(const std::vector<const char*>& queriedLayers, const std::vector<VkLayerProperties>& supportedLayers) noexcept
{
    return std::all_of(queriedLayers.begin(), queriedLayers.end(), [&](const char* queriedLayer) {
        return (queriedLayer && std::any_of(supportedLayers.begin(), supportedLayers.end(), [queriedLayer](const VkLayerProperties& supportedLayer) {
            return (std::string_view(queriedLayer) == supportedLayer.layerName);
        }));
    });
}

static bool AreInstanceLayersSupported(const std::vector<const char*>& queriedInstanceLayers) noexcept
{
    uint32_t supportedInstanceLayerCount = 0;
    if (vkCheckErrors(vkEnumerateInstanceLayerProperties(&supportedInstanceLayerCount, nullptr)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate instance layers");
        return false;
    }

    if (supportedInstanceLayerCount == 0)
    {
        return (queriedInstanceLayers.size() == 0);
    }

    std::vector<VkLayerProperties> supportedInstanceLayers(static_cast<size_t>(supportedInstanceLayerCount));
    if (vkCheckErrors(vkEnumerateInstanceLayerProperties(&supportedInstanceLayerCount, supportedInstanceLayers.data())) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate instance layers");
        return false;
    }

    return AreLayersSupported(queriedInstanceLayers, supportedInstanceLayers);
}

static bool AreDeviceLayersSupported(VkPhysicalDevice queriedPhysicalDevice, const std::vector<const char*>& queriedDeviceLayers) noexcept
{
    uint32_t supportedDeviceLayerCount = 0;
    if (vkCheckErrors(vkEnumerateDeviceLayerProperties(queriedPhysicalDevice, &supportedDeviceLayerCount, nullptr)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate device layers");
        return false;
    }

    if (supportedDeviceLayerCount == 0)
    {
        return (queriedDeviceLayers.size() == 0);
    }

    std::vector<VkLayerProperties> supportedDeviceLayers(static_cast<size_t>(supportedDeviceLayerCount));
    if (vkCheckErrors(vkEnumerateDeviceLayerProperties(queriedPhysicalDevice, &supportedDeviceLayerCount, supportedDeviceLayers.data())) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate device layers");
        return false;
    }

    return AreLayersSupported(queriedDeviceLayers, supportedDeviceLayers);
}

static bool AreExtensionsSupported(const std::vector<const char*>& queriedExtensions, const std::vector<VkExtensionProperties>& supportedExtensions) noexcept
{
    return std::all_of(queriedExtensions.begin(), queriedExtensions.end(), [&](const char* queriedExtension) {
        return (queriedExtension && std::any_of(supportedExtensions.begin(), supportedExtensions.end(), [queriedExtension](const VkExtensionProperties& supportedExtension) {
            return (std::string_view(queriedExtension) == supportedExtension.extensionName);
        }));
    });
}

static bool AreInstanceExtensionsSupported(const std::vector<const char*>& queriedInstanceExtensions) noexcept
{
    uint32_t supportedInstanceExtensionCount = 0;
    if (vkCheckErrors(vkEnumerateInstanceExtensionProperties(nullptr, &supportedInstanceExtensionCount, nullptr)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate instance extensions");
        return false;
    }

    if (supportedInstanceExtensionCount == 0)
    {
        return (queriedInstanceExtensions.size() == 0);
    }

    std::vector<VkExtensionProperties> supportedInstanceExtensions(static_cast<size_t>(supportedInstanceExtensionCount));
    if (vkCheckErrors(vkEnumerateInstanceExtensionProperties(nullptr, &supportedInstanceExtensionCount, supportedInstanceExtensions.data())) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate instance extensions");
        return false;
    }

    return AreExtensionsSupported(queriedInstanceExtensions, supportedInstanceExtensions);
}

static bool AreDeviceExtensionsSupported(VkPhysicalDevice queriedPhysicalDevice, const std::vector<const char*>& queriedDeviceExtensions) noexcept
{
    uint32_t supportedDeviceExtensionCount = 0;
    if (vkCheckErrors(vkEnumerateDeviceExtensionProperties(queriedPhysicalDevice, nullptr, &supportedDeviceExtensionCount, nullptr)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate device extensions");
        return false;
    }

    if (supportedDeviceExtensionCount == 0)
    {
        return (queriedDeviceExtensions.size() == 0);
    }

    std::vector<VkExtensionProperties> supportedDeviceExtensions(static_cast<size_t>(supportedDeviceExtensionCount));
    if (vkCheckErrors(vkEnumerateDeviceExtensionProperties(queriedPhysicalDevice, nullptr, &supportedDeviceExtensionCount, supportedDeviceExtensions.data())) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate device extensions");
        return false;
    }

    return AreExtensionsSupported(queriedDeviceExtensions, supportedDeviceExtensions);
}

#ifndef NDEBUG
VKAPI_ATTR VkBool32 VKAPI_CALL DebugUtilsMessengerCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
    VkDebugUtilsMessageTypeFlagsEXT messageTypes,
    const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
    void* userData) noexcept
{
    UNUSED(userData);

    std::string typeNames = "";
    if (messageTypes & VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT)                 { typeNames += "general ";                }
    if (messageTypes & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT)              { typeNames += "validation ";             }
    if (messageTypes & VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT)             { typeNames += "performance ";            }
    if (messageTypes & VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT)  { typeNames += "device-address-binding "; }

    switch (messageSeverity)
    {
        case VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT: Log::Verbose("VULKAN", "{}-> {}", typeNames, callbackData->pMessage); break;
        case VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT:    Log::Info("VULKAN", "{}-> {}", typeNames, callbackData->pMessage);    break;
        case VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT: Log::Warning("VULKAN", "{}-> {}", typeNames, callbackData->pMessage); break;
        case VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT:   Log::Error("VULKAN", "{}-> {}", typeNames, callbackData->pMessage);   break;
        default:                                                                                                                    break;
    }

    return VK_FALSE;
}
#endif

static uint32_t GetQueueFamilyIndex(VkPhysicalDevice queriedPhysicalDevice, VkQueueFlags queriedQueueFlags) noexcept
{
    uint32_t queueFamilyPropertyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties2(queriedPhysicalDevice, &queueFamilyPropertyCount, nullptr);

    std::vector<VkQueueFamilyProperties2> queueFamilyProperties(static_cast<size_t>(queueFamilyPropertyCount), VkQueueFamilyProperties2{
        .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
    });
    vkGetPhysicalDeviceQueueFamilyProperties2(queriedPhysicalDevice, &queueFamilyPropertyCount, queueFamilyProperties.data());

    for (uint32_t i = 0; i < queueFamilyPropertyCount; ++i)
    {
        VkBool32 isSurfaceSupported = VK_FALSE;
        if (vkCheckErrors(vkGetPhysicalDeviceSurfaceSupportKHR(queriedPhysicalDevice, i, surface, &isSurfaceSupported)) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to check physical device surface support");
            return queueFamilyIndexNotFound;
        }

        if ((queueFamilyProperties[i].queueFamilyProperties.queueFlags & queriedQueueFlags) == queriedQueueFlags && isSurfaceSupported)
        {
            return i;
        }
    }

    return queueFamilyIndexNotFound;
}

static bool DoesPhysicalDeviceMeetRequirements(VkPhysicalDevice queriedPhysicalDevice, VkQueueFlags queriedQueueFlags,
    const std::vector<const char*>& requiredDeviceExtensions, bool useRayTracing, uint32_t& queueFamilyIndexOut) noexcept
{
    VkPhysicalDeviceProperties2 physicalDeviceProperties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    };
    vkGetPhysicalDeviceProperties2(queriedPhysicalDevice, &physicalDeviceProperties);

    if (physicalDeviceProperties.properties.apiVersion < VK_MAKE_API_VERSION(0, vulkanAPIMajor, vulkanAPIMinor, 0))
    {
        Log::Verbose("VULKAN", "{} does not support Vulkan {}.{}", physicalDeviceProperties.properties.deviceName, vulkanAPIMajor, vulkanAPIMinor);
        return false;
    }

    const uint32_t queueIndex = GetQueueFamilyIndex(queriedPhysicalDevice, queriedQueueFlags);
    if (queueIndex == queueFamilyIndexNotFound)
    {
        Log::Verbose("VULKAN", "{} does not have any queue family supporting surface presentation and required queue features", physicalDeviceProperties.properties.deviceName);
        return false;
    }

    if (!AreDeviceExtensionsSupported(queriedPhysicalDevice, requiredDeviceExtensions))
    {
        Log::Verbose("VULKAN", "{} does not support all required device extensions", physicalDeviceProperties.properties.deviceName);
        return false;
    }

    VkPhysicalDeviceAccelerationStructureFeaturesKHR physicalDeviceAccelerationStructureFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
    };
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR physicalDeviceRayTracingPipelineFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
        .pNext = &physicalDeviceAccelerationStructureFeatures,
    };
    VkPhysicalDeviceVulkan13Features physicalDeviceVulkan13Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = useRayTracing ? &physicalDeviceRayTracingPipelineFeatures : nullptr,
    };
    VkPhysicalDeviceVulkan12Features physicalDeviceVulkan12Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &physicalDeviceVulkan13Features,
    };
    VkPhysicalDeviceVulkan11Features physicalDeviceVulkan11Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &physicalDeviceVulkan12Features,
    };
    VkPhysicalDeviceFeatures2 physicalDeviceVulkan10Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &physicalDeviceVulkan11Features,
    };
    vkGetPhysicalDeviceFeatures2(queriedPhysicalDevice, &physicalDeviceVulkan10Features);

    if (useRayTracing && !physicalDeviceVulkan11Features.shaderDrawParameters)
    {
        Log::Verbose("VULKAN", "{} does not support shader draw parameters", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (useRayTracing && !physicalDeviceAccelerationStructureFeatures.accelerationStructure)
    {
        Log::Verbose("VULKAN", "{} does not support acceleration structure", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (useRayTracing && !physicalDeviceRayTracingPipelineFeatures.rayTracingPipeline)
    {
        Log::Verbose("VULKAN", "{} does not support ray tracing pipeline", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (!physicalDeviceVulkan13Features.synchronization2)
    {
        Log::Verbose("VULKAN", "{} does not support synchronisation 2", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (!physicalDeviceVulkan13Features.dynamicRendering)
    {
        Log::Verbose("VULKAN", "{} does not support dynamic rendering", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (!physicalDeviceVulkan12Features.descriptorIndexing)
    {
        Log::Verbose("VULKAN", "{} does not support descriptor indexing", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (!physicalDeviceVulkan12Features.shaderSampledImageArrayNonUniformIndexing)
    {
        Log::Verbose("VULKAN", "{} does not support shader sampled image array non-uniform indexing", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (!physicalDeviceVulkan12Features.runtimeDescriptorArray)
    {
        Log::Verbose("VULKAN", "{} does not support runtime descriptor array", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (!physicalDeviceVulkan12Features.bufferDeviceAddress)
    {
        Log::Verbose("VULKAN", "{} does not support buffer device address", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (!physicalDeviceVulkan12Features.scalarBlockLayout)
    {
        Log::Verbose("VULKAN", "{} does not support scalar block layout", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (!physicalDeviceVulkan10Features.features.samplerAnisotropy)
    {
        Log::Verbose("VULKAN", "{} does not support sampler anisotropy", physicalDeviceProperties.properties.deviceName);
        return false;
    }

    queueFamilyIndexOut = queueIndex;
    Log::Verbose("VULKAN", "{} supports all required features", physicalDeviceProperties.properties.deviceName);

    return true;
}

// ------------------------------------------------------------ SWAPCHAIN HELPERS --------------------------------------------------------------- //

static VkExtent2D GetSurfaceExtent(const VkSurfaceCapabilitiesKHR& caps)
{
    if (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.height != UINT32_MAX)
        return caps.currentExtent;

    return {std::clamp(windowWidth, caps.minImageExtent.width, caps.maxImageExtent.width),
            std::clamp(windowHeight, caps.minImageExtent.height, caps.maxImageExtent.height)};
}

static uint32_t GetSwapchainMinImageCount(const VkSurfaceCapabilitiesKHR& caps)
{
    constexpr uint32_t preferredImageCount = 3;
    const uint32_t imageCount = std::max(caps.minImageCount, preferredImageCount);
    return caps.maxImageCount ? std::min(imageCount, caps.maxImageCount) : imageCount;
}

static void DestroySwapchainAttachments()
{
    for (VkSemaphore semaphore : renderCompleteSemaphores)
        vkDestroySemaphore(device, semaphore, nullptr);
    for (VkImageView imageView : imageViews)
        vkDestroyImageView(device, imageView, nullptr);
    renderCompleteSemaphores.clear();
    imageViews.clear();
    images.clear();

    vkDestroyImageView(device, depthImageView, nullptr);
    if (depthImage)
        vmaDestroyImage(allocator, depthImage, depthImageAllocation);
    depthImageView = VK_NULL_HANDLE;
    depthImage = VK_NULL_HANDLE;
    depthImageAllocation = VK_NULL_HANDLE;
}

static bool CreateSwapchainAttachments()
{
    uint32_t imageCount = 0;
    if (vkCheckErrors(vkGetSwapchainImagesKHR(device, swapchain, &imageCount, nullptr)) != VK_SUCCESS || !imageCount)
        return false;
    images.resize(imageCount);
    if (vkCheckErrors(vkGetSwapchainImagesKHR(device, swapchain, &imageCount, images.data())) != VK_SUCCESS)
        return false;
    images.resize(imageCount);
    imageViews.resize(imageCount);
    renderCompleteSemaphores.resize(imageCount);
    const VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkImageViewCreateInfo viewInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = surfaceFormat.format,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    for (uint32_t i = 0; i < imageCount; ++i)
    {
        viewInfo.image = images[i];
        if (vkCheckErrors(vkCreateImageView(device, &viewInfo, nullptr, &imageViews[i])) != VK_SUCCESS ||
            vkCheckErrors(vkCreateSemaphore(device, &semaphoreInfo, nullptr, &renderCompleteSemaphores[i])) != VK_SUCCESS)
            return false;
    }

    const VkImageCreateInfo depthInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = depthFormat,
        .extent = {extent.width, extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    };
    const VmaAllocationCreateInfo depthMemory{.usage = VMA_MEMORY_USAGE_AUTO};
    if (vkCheckErrors(vmaCreateImage(allocator, &depthInfo, &depthMemory, &depthImage, &depthImageAllocation, nullptr)) != VK_SUCCESS)
        return false;

    viewInfo.image = depthImage;
    viewInfo.format = depthFormat;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    return vkCheckErrors(vkCreateImageView(device, &viewInfo, nullptr, &depthImageView)) == VK_SUCCESS;
}

int main(int argc, char** argv)
{
    DebugMenuControls controls;
    std::string scenePath;
    uint32_t frameLimit = 0;
    bool showMenu = false;
    bool walkProfile = false;
    bool bruteForce = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg.starts_with("--renderer=") || arg.starts_with("--compare="))
        {
            const bool compare = arg.starts_with("--compare=");
            const auto name = arg.substr(arg.find('=') + 1);
            Renderer& mode = compare ? controls.other : controls.renderer;
            if (name == "raster") mode = Renderer::Raster;
            else if (name == "software-rt") mode = Renderer::Software;
            else if (name == "vulkan-rt") mode = Renderer::Hardware;
            else if (name == "brute-force") mode = Renderer::Brute;
            else
            {
                Log::Error("MAIN", "Unknown renderer {}", name);
                return -1;
            }
            if (compare) controls.compare = true;
        }
        else if (arg.starts_with("--walk="))
        {
            for (const auto& preset : walkPresets)
                if (arg.substr(7) == preset.id) controls.walk = &preset;
            if (!controls.walk || !scenePath.empty()) return -1;
            scenePath = controls.walk->path;
        }
        else if (arg == "--first-person") controls.thirdPerson = false;
        else if (arg == "--walk-profile") walkProfile = true;
        else if (arg == "--no-reflections") controls.reflections = false;
        else if (arg == "--no-mirror") controls.mirror = false;
        else if (arg == "--no-puddles") controls.puddles = false;
        else if (arg == "--animate") controls.animate = true;
        else if (arg == "--brute-force") bruteForce = true;
        else if (arg == "--fps-graph") controls.showGraph = true;
        else if (arg == "--no-fps") controls.showFps = false;
        else if (arg == "--menu") showMenu = true;
        else if (arg.starts_with("--frames="))
        {
            const auto end = arg.data() + arg.size();
            auto parsed = std::from_chars(arg.data() + 9, end, frameLimit);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !frameLimit)
            {
                Log::Error("MAIN", "expected a positive frame count");
                return -1;
            }
        }
        else if (!arg.starts_with("-") && scenePath.empty()) scenePath = arg;
        else
        {
            Log::Error("MAIN", "Usage: gpu-pro [scene|--walk=sponza|sibenik|breakfast] [--first-person] [--no-mirror] [--no-puddles] [--renderer=raster|software-rt|vulkan-rt|brute-force] [--compare=MODE] [--walk-profile] [--no-reflections] [--menu] [--no-fps] [--fps-graph] [--animate] [--brute-force] [--frames=N]");
            return -1;
        }
    }
    if (bruteForce) controls.renderer = Renderer::Brute;
    if (controls.compare && controls.renderer == controls.other)
    {
        Log::Error("MAIN", "Choose two different renderers for comparison");
        return -1;
    }
    if (walkProfile && (!controls.walk || !frameLimit))
    {
        Log::Error("MAIN", "--walk-profile requires --walk and --frames");
        return -1;
    }
    fixedCamera = frameLimit != 0;
    if (scenePath.empty()) scenePath = ASSETS_DIR "/suzanne.obj";
    std::vector<const char*> requiredDeviceExtensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    auto tracingExtensions = requiredDeviceExtensions;
    tracingExtensions.insert(tracingExtensions.end(), rayTracingExtensions.begin(), rayTracingExtensions.end());
    const bool requireHardware = controls.Uses(Renderer::Hardware);

    // -------------------------------------------------- PLATFORM INITIALISATION -------------------------------------------------- //

    if (glfwInit() != GLFW_TRUE)
    {
        Log::Error("GLFW", "failed to initialise");
        return -1;
    }

    if (glfwVulkanSupported() != GLFW_TRUE)
    {
        Log::Error("GLFW", "no Vulkan support");
        return -1;
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);             // Specifies that we are not using OpenGL or OpenGL ES.
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);                // Allows the user to resize the window by dragging its edges/corners.
    glfwWindowHint(GLFW_VISIBLE, GLFW_TRUE);                  // Controls whether the window is shown immediately after creation.
    glfwWindowHint(GLFW_DECORATED, GLFW_TRUE);                // Toggles OS window decorations (title bar, borders, close/minimise buttons).
    glfwWindowHint(GLFW_FOCUSED, !fixedCamera);                  // Requests that the window receives input focus when created.
    glfwWindowHint(GLFW_AUTO_ICONIFY, GLFW_TRUE);             // Automatically minimises (iconifies) the window when it loses focus in fullscreen mode.
    glfwWindowHint(GLFW_FLOATING, GLFW_FALSE);                // Makes the window “always on top”.
    glfwWindowHint(GLFW_MAXIMIZED, GLFW_FALSE);               // Controls whether the window starts maximised.
    glfwWindowHint(GLFW_CENTER_CURSOR, GLFW_FALSE);           // Centers the mouse cursor in the window when it is created or shown.
    glfwWindowHint(GLFW_TRANSPARENT_FRAMEBUFFER, GLFW_FALSE); // Requests an alpha-capable framebuffer that allows window transparency.
    glfwWindowHint(GLFW_FOCUS_ON_SHOW, !fixedCamera);            // Gives the window focus when it is shown via glfwShowWindow().
    glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_FALSE);        // Automatically scales the window size based on monitor DPI.
    glfwWindowHint(GLFW_REFRESH_RATE, GLFW_DONT_CARE);        // Let the OS choose the best refresh rate.

    glfwSetMonitorCallback(MonitorCallback);
    glfwSetErrorCallback(ErrorCallback);

    int glfwMajor    = 0;
    int glfwMinor    = 0;
    int glfwRevision = 0;
    glfwGetVersion(&glfwMajor, &glfwMinor, &glfwRevision);
    Log::Info("GLFW", "version {}.{}.{}", glfwMajor, glfwMinor, glfwRevision);

    const int platform = glfwGetPlatform();
    const char* platformName =
        (platform == GLFW_PLATFORM_WIN32  ) ? "Win32"   :
        (platform == GLFW_PLATFORM_COCOA  ) ? "Cocoa"   :
        (platform == GLFW_PLATFORM_WAYLAND) ? "Wayland" :
        (platform == GLFW_PLATFORM_X11    ) ? "X11"     :
        (platform == GLFW_PLATFORM_NULL   ) ? "Null"    : "unknown";
    Log::Info("GLFW", "windowing system is {}", platformName);

    GLFWmonitor* primaryMonitor = glfwGetPrimaryMonitor();
    const char* monitorName = glfwGetMonitorName(primaryMonitor);
    Log::Info("GLFW", "monitor {} is detected", monitorName);

    const GLFWvidmode* videoMode = glfwGetVideoMode(primaryMonitor);
    Log::Info("GLFW", "monitor video mode {}x{} {} Hz", videoMode->width, videoMode->height, videoMode->refreshRate);
    Log::Info("GLFW", "initialised");

    // -------------------------------------------------- WINDOW INITIALISATION -------------------------------------------------- //

    window = glfwCreateWindow(static_cast<int>(windowWidth), static_cast<int>(windowHeight), "GPU-Pro Project", nullptr, nullptr);
    if (window == nullptr)
    {
        Log::Error("WINDOW", "failed to create");
        return -1;
    }

    if (!fixedCamera)
    {
        glfwSetCursorPos(window, windowWidth / 2.0, windowHeight / 2.0);
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    }
    glfwSetFramebufferSizeCallback(window, FramebufferSizeCallback);
    glfwSetKeyCallback(window, KeyCallback);
    glfwSetScrollCallback(window, ScrollCallback);
    glfwSetCursorPosCallback(window, CursorPositionCallback);

    Log::Info("WINDOW", "created");

    // -------------------------------------------------- INSTANCE CREATION -------------------------------------------------- //

    std::vector<const char*> requiredInstanceLayers;

#ifndef NDEBUG
    requiredInstanceLayers.emplace_back("VK_LAYER_KHRONOS_validation");
    if (!AreInstanceLayersSupported(requiredInstanceLayers))
    {
        Log::Error("VULKAN", "not all required instance layers are supported");
        return -1;
    }
#endif

    std::vector<const char*> requiredInstanceExtensions = {
        VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME,
    #ifndef NDEBUG
        VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
    #endif
    #ifdef __APPLE__
        VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME,
    #endif
    };

    uint32_t requiredPlatformInstanceExtensionCount = 0;
    const char* const* requiredPlatformInstanceExtensions = glfwGetRequiredInstanceExtensions(&requiredPlatformInstanceExtensionCount);

    for (uint32_t i = 0; i < requiredPlatformInstanceExtensionCount; ++i)
    {
        requiredInstanceExtensions.emplace_back(requiredPlatformInstanceExtensions[i]);
    }

    if (!AreInstanceExtensionsSupported(requiredInstanceExtensions))
    {
        Log::Error("VULKAN", "not all required instance extensions are supported");
        return -1;
    }

    const VkApplicationInfo applicationInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "GPU-Pro Project",
        .apiVersion = VK_MAKE_API_VERSION(0, vulkanAPIMajor, vulkanAPIMinor, 0),
    };

    const VkInstanceCreateInfo instanceCreateInfo{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &applicationInfo,
        .enabledLayerCount = static_cast<uint32_t>(requiredInstanceLayers.size()),
        .ppEnabledLayerNames = requiredInstanceLayers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(requiredInstanceExtensions.size()),
        .ppEnabledExtensionNames = requiredInstanceExtensions.data(),
    #ifdef __APPLE__
        .flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR,
    #endif
    };

    if (vkCheckErrors(vkCreateInstance(&instanceCreateInfo, nullptr, &instance)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create instance");
        return -1;
    }
    Log::Info("VULKAN", "created instance");

    // -------------------------------------------------- DEBUG MESSENGER CREATION -------------------------------------------------- //

#ifndef NDEBUG
    const VkDebugUtilsMessageSeverityFlagsEXT debugUtilsMessageSeverityFlags =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT    |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;

    const VkDebugUtilsMessageTypeFlagsEXT debugUtilsMessageTypeFlags =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT     |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT  |
        VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT;

    const VkDebugUtilsMessengerCreateInfoEXT debugUtilsMessengerCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity = debugUtilsMessageSeverityFlags,
        .messageType = debugUtilsMessageTypeFlags,
        .pfnUserCallback = DebugUtilsMessengerCallback,
    };

    PFN_vkCreateDebugUtilsMessengerEXT createDebugUtilsMessengerEXT =
        reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));

    if (createDebugUtilsMessengerEXT == nullptr)
    {
        Log::Error("VULKAN", "failed to find vkCreateDebugUtilsMessengerEXT");
        return -1;
    }

    if (vkCheckErrors(createDebugUtilsMessengerEXT(instance, &debugUtilsMessengerCreateInfo, nullptr, &debugMessenger)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create debug messenger");
        return -1;
    }
    Log::Info("VULKAN", "created debug messenger");
#endif

    // -------------------------------------------------- SURFACE CREATION -------------------------------------------------- //

    if (vkCheckErrors(glfwCreateWindowSurface(instance, window, nullptr, &surface)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create surface");
        return -1;
    }
    Log::Info("VULKAN", "created surface");

    // -------------------------------------------------- PHYSICAL DEVICE SELECTION -------------------------------------------------- //

    uint32_t physicalDeviceCount = 0;
    if (vkCheckErrors(vkEnumeratePhysicalDevices(instance, &physicalDeviceCount, nullptr)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate physical devices");
        return -1;
    }

    if (physicalDeviceCount == 0)
    {
        Log::Error("VULKAN", "failed to find GPUs with Vulkan support");
        return -1;
    }

    std::vector<VkPhysicalDevice> physicalDevices(static_cast<size_t>(physicalDeviceCount));
    if (vkCheckErrors(vkEnumeratePhysicalDevices(instance, &physicalDeviceCount, physicalDevices.data())) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to enumerate physical devices");
        return -1;
    }

    std::vector<uint32_t> physicalDeviceScores(static_cast<size_t>(physicalDeviceCount), 0);
    std::vector<uint32_t> queueFamilyIndices(static_cast<size_t>(physicalDeviceCount), queueFamilyIndexNotFound);
    std::vector<VkPhysicalDeviceProperties2> physicalDeviceProperties(static_cast<size_t>(physicalDeviceCount), VkPhysicalDeviceProperties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    });

    for (uint32_t i = 0; i < physicalDeviceCount; ++i)
    {
        const VkQueueFlags requiredQueueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if (!DoesPhysicalDeviceMeetRequirements(physicalDevices[i], requiredQueueFlags,
                requireHardware ? tracingExtensions : requiredDeviceExtensions, requireHardware, queueFamilyIndices[i]))
        {
            continue;
        }

        vkGetPhysicalDeviceProperties2(physicalDevices[i], &physicalDeviceProperties[i]);
        switch (physicalDeviceProperties[i].properties.deviceType)
        {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   physicalDeviceScores[i] += 100; break;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: physicalDeviceScores[i] +=  50; break;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    physicalDeviceScores[i] +=  10; break;
            case VK_PHYSICAL_DEVICE_TYPE_CPU:            physicalDeviceScores[i] +=   1; break;
            case VK_PHYSICAL_DEVICE_TYPE_OTHER:          physicalDeviceScores[i] +=   0; break;
            default:                                                                     break;
        }
    }

    const size_t highestScoreIndex = static_cast<size_t>(std::distance(physicalDeviceScores.begin(), std::max_element(physicalDeviceScores.begin(), physicalDeviceScores.end())));
    if (physicalDeviceScores[highestScoreIndex] == 0)
    {
        Log::Error("VULKAN", "no GPU supports the requested renderer");
        return -1;
    }

    physicalDevice = physicalDevices[highestScoreIndex];
    queueFamilyIndex = queueFamilyIndices[highestScoreIndex];
    const char* gpuName = physicalDeviceProperties[highestScoreIndex].properties.deviceName;
    Log::Info("VULKAN", "selected physical device: {}", gpuName);

    // -------------------------------------------------- DEVICE CREATION -------------------------------------------------- //

    const float queuePriorities = 1.0f;
    const bool hardwareTracing = requireHardware || DoesPhysicalDeviceMeetRequirements(physicalDevice,
        VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, tracingExtensions, true, queueFamilyIndex);
    if (hardwareTracing)
        requiredDeviceExtensions = tracingExtensions;

    const VkDeviceQueueCreateInfo deviceQueueCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = queueFamilyIndex,
        .queueCount = 1,
        .pQueuePriorities = &queuePriorities,
    };

    VkPhysicalDeviceAccelerationStructureFeaturesKHR physicalDeviceAccelerationStructureFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .accelerationStructure = VK_TRUE,
    };
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR physicalDeviceRayTracingPipelineFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
        .pNext = &physicalDeviceAccelerationStructureFeatures,
        .rayTracingPipeline = VK_TRUE,
    };
    VkPhysicalDeviceVulkan13Features physicalDeviceVulkan13Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = hardwareTracing ? &physicalDeviceRayTracingPipelineFeatures : nullptr,
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features physicalDeviceVulkan12Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &physicalDeviceVulkan13Features,
        .descriptorIndexing = VK_TRUE,
        .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
        .runtimeDescriptorArray = VK_TRUE,
        .scalarBlockLayout = VK_TRUE, // required for float3x3 and float3 types in the shader code.
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features physicalDeviceVulkan11Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &physicalDeviceVulkan12Features,
        .shaderDrawParameters = hardwareTracing ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceFeatures2 physicalDeviceVulkan10Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &physicalDeviceVulkan11Features,
        .features{
            .samplerAnisotropy = VK_TRUE,
        },
    };

    const VkDeviceCreateInfo deviceCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &physicalDeviceVulkan10Features,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &deviceQueueCreateInfo,
        .enabledExtensionCount = static_cast<uint32_t>(requiredDeviceExtensions.size()),
        .ppEnabledExtensionNames = requiredDeviceExtensions.data(),
    };

    if (vkCheckErrors(vkCreateDevice(physicalDevice, &deviceCreateInfo, nullptr, &device)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create device");
        return -1;
    }
    vkGetDeviceQueue(device, queueFamilyIndex, 0, &queue);

    Log::Info("VULKAN", "created device");

    // -------------------------------------------------- ALLOCATOR CREATION -------------------------------------------------- //

    const VmaVulkanFunctions vulkanFunctions{
        .vkGetInstanceProcAddr = vkGetInstanceProcAddr,
        .vkGetDeviceProcAddr = vkGetDeviceProcAddr,
        .vkCreateImage = vkCreateImage,
    };

    const VmaAllocatorCreateInfo allocatorCreateInfo{
        .flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice = physicalDevice,
        .device = device,
        .pVulkanFunctions = &vulkanFunctions,
        .instance = instance,
        .vulkanApiVersion = VK_MAKE_API_VERSION(0, vulkanAPIMajor, vulkanAPIMinor, 0),
    };

    if (vkCheckErrors(vmaCreateAllocator(&allocatorCreateInfo, &allocator)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create allocator");
        return -1;
    }
    Log::Info("VULKAN", "created allocator");

    // -------------------------------------------------- SWAPCHAIN CREATION -------------------------------------------------- //

    const VkPhysicalDeviceSurfaceInfo2KHR physicalDeviceSurfaceInfo{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
        .surface = surface,
    };

    uint32_t surfaceFormatCount = 0;
    if (vkCheckErrors(vkGetPhysicalDeviceSurfaceFormats2KHR(physicalDevice, &physicalDeviceSurfaceInfo, &surfaceFormatCount, nullptr)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to get physical device surface formats");
        return -1;
    }

    if (surfaceFormatCount == 0)
    {
        Log::Error("VULKAN", "no surface format available");
        return -1;
    }

    std::vector<VkSurfaceFormat2KHR> surfaceFormats(static_cast<size_t>(surfaceFormatCount), VkSurfaceFormat2KHR{
        .sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR,
    });

    if (vkCheckErrors(vkGetPhysicalDeviceSurfaceFormats2KHR(physicalDevice, &physicalDeviceSurfaceInfo, &surfaceFormatCount, surfaceFormats.data())) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to get physical device surface formats");
        return -1;
    }

    surfaceFormat = surfaceFormats[0].surfaceFormat;
    for (uint32_t i = 0; i < surfaceFormatCount; ++i)
    {
        if (surfaceFormats[i].surfaceFormat.format == VK_FORMAT_B8G8R8A8_SRGB &&
            surfaceFormats[i].surfaceFormat.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
        {
            surfaceFormat = surfaceFormats[i].surfaceFormat;
            break;
        }
    }

    uint32_t presentModeCount = 0;
    if (vkCheckErrors(vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &presentModeCount, nullptr)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to get physical device surface present modes");
        return -1;
    }

    if (presentModeCount == 0)
    {
        Log::Error("VULKAN", "no present mode available");
        return -1;
    }

    std::vector<VkPresentModeKHR> presentModes(static_cast<size_t>(presentModeCount));
    if (vkCheckErrors(vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &presentModeCount, presentModes.data())) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to get physical device surface present modes");
        return -1;
    }

    const VkPresentModeKHR presentMode =
        (std::ranges::contains(presentModes, VK_PRESENT_MODE_MAILBOX_KHR)) ? VK_PRESENT_MODE_MAILBOX_KHR :
        (std::ranges::contains(presentModes, VK_PRESENT_MODE_FIFO_KHR))    ? VK_PRESENT_MODE_FIFO_KHR    : presentModes[0];

    VkSurfaceCapabilities2KHR surfaceCapabilities{
        .sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR,
    };

    if (vkCheckErrors(vkGetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice, &physicalDeviceSurfaceInfo, &surfaceCapabilities)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to get physical device surface capabilities");
        return -1;
    }

    extent = GetSurfaceExtent(surfaceCapabilities.surfaceCapabilities);

    uint32_t swapchainMinImageCount = GetSwapchainMinImageCount(surfaceCapabilities.surfaceCapabilities);

    const VkSwapchainCreateInfoKHR swapchainCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface,
        .minImageCount = swapchainMinImageCount,
        .imageFormat = surfaceFormat.format,
        .imageColorSpace = surfaceFormat.colorSpace,
        .imageExtent = extent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = surfaceCapabilities.surfaceCapabilities.currentTransform,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = presentMode,
        .clipped = VK_TRUE,
    };

    if (vkCheckErrors(vkCreateSwapchainKHR(device, &swapchainCreateInfo, nullptr, &swapchain)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create swapchain");
        return -1;
    }

    {
        for (VkFormat format : {VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT})
        {
            VkFormatProperties properties{};
            vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &properties);
            if (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
            {
                depthFormat = format;
                break;
            }
        }
        if (depthFormat == VK_FORMAT_UNDEFINED)
        {
            Log::Error("VULKAN", "no supported raster depth format");
            return -1;
        }
    }
    if (!CreateSwapchainAttachments())
    {
        Log::Error("VULKAN", "failed to create swapchain attachments");
        DestroySwapchainAttachments();
        return -1;
    }
    Log::Info("VULKAN", "created swapchain");

    // -------------------------------------------------- COMMAND POOL CREATION -------------------------------------------------- //

    const VkCommandPoolCreateInfo commandPoolCreateInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queueFamilyIndex,
    };

    if (vkCheckErrors(vkCreateCommandPool(device, &commandPoolCreateInfo, nullptr, &commandPool)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create command pool");
        return -1;
    }

    VkCommandBufferAllocateInfo commandBufferAllocateInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = commandPool,
        .commandBufferCount = maxFrameCountInFlight,
    };

    if (vkCheckErrors(vkAllocateCommandBuffers(device, &commandBufferAllocateInfo, commandBuffers.data())) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to allocate command buffers");
        return -1;
    }
    Log::Info("VULKAN", "created command pool");

    // -------------------------------------------------- SYNC OBJECT CREATION -------------------------------------------------- //

    const VkSemaphoreCreateInfo imageAcquireSemaphoreCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO
    };

    const VkFenceCreateInfo fenceCreateInfo{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT
    };

    for (uint32_t i = 0; i < maxFrameCountInFlight; ++i)
    {
        if (vkCheckErrors(vkCreateFence(device, &fenceCreateInfo, nullptr, &fences[i])) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to create fences");
            return -1;
        }
    }

    for (uint32_t i = 0; i < maxFrameCountInFlight; ++i)
    {
        if (vkCheckErrors(vkCreateSemaphore(device, &imageAcquireSemaphoreCreateInfo, nullptr, &imageAcquireSemaphores[i])) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to create image-acquire sempahores");
            return -1;
        }
    }
    Log::Info("VULKAN", "created sync objects");

    const UploadContext upload{physicalDevice, device, allocator, queue, commandPool, hardwareTracing};
    std::array<Buffer, maxFrameCountInFlight> shaderDataBuffers;
    for (auto& buffer : shaderDataBuffers)
        if (!Buffer::CreateHostVisible(upload, sizeof(FrameUniforms), VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, buffer))
            return -1;

    const auto loadScene = [&](const std::string& path, const WalkPreset* walk) -> std::unique_ptr<RenderScene> {
        auto candidate = std::make_unique<RenderScene>(upload);
        if (!candidate->Initialize(path, extent, surfaceFormat.format, depthFormat, queueFamilyIndex,
                commandBuffers[0], maxFrameCountInFlight, transform.GetModelMatrix(), walk))
            return nullptr;
        return candidate;
    };
    auto scene = loadScene(scenePath, controls.walk);
    if (!scene || (requireHardware && !scene->hardware) ||
        ((controls.Uses(Renderer::Software) || controls.Uses(Renderer::Brute)) && !scene->software.pipeline))
    {
        Log::Error("MAIN", "cannot render {} using the requested backend", scenePath);
        return -1;
    }
    WalkPlayer player{};
    const auto resetView = [&] {
        camera = initialCamera;
        if (const auto* preset = controls.walk)
        {
            player = {.feet = preset->mirror + glm::vec3(2.55f * preset->scale, 0, 0)};
            camera = Camera({}, glm::identity<glm::quat>(), glm::radians(61.0f), 0.1f, 160.0f);
            camera.Rotate(-glm::half_pi<float>(), 0.275f, 1.0f);
        }
        resetCameraCursor = true;
    };
    const auto startWalk = [&] {
        if (controls.walk)
        {
            if (!controls.compare && controls.renderer == Renderer::Raster)
                controls.renderer = scene->hardware ? Renderer::Hardware :
                    (scene->software.pipeline ? Renderer::Software : Renderer::Raster);
            controls.lightPosition = controls.walk->mirror + glm::vec3(2.0f, 4.4f, 0.4f) * controls.walk->scale;
        }
        resetView();
    };
    startWalk();
    const auto walkForward = [] {
        glm::vec3 forward = -glm::vec3(glm::inverse(camera.GetViewMatrix())[2]);
        forward.y = 0;
        return glm::normalize(forward);
    };
    std::string loadError;
    if (scenePath.size() < controls.path.size())
        std::copy(scenePath.begin(), scenePath.end(), controls.path.begin());

    DebugMenu debugMenu;
    bool debugMenuAvailable = debugMenu.Initialize(window, instance, physicalDevice, device, queueFamilyIndex, queue,
        surfaceFormat.format, swapchainMinImageCount, static_cast<uint32_t>(images.size()));
    if (debugMenuAvailable)
    {
        glfwSetWindowUserPointer(window, &debugMenu);
        if (showMenu) SetDebugMenuOpen(window, true);
        Log::Info("MENU", "press F1 to toggle the developer menu");
    }
    else
    {
        debugMenu.Shutdown();
        Log::Warning("MENU", "developer menu could not be initialized");
    }

    // -------------------------------------------------- MAIN LOOP -------------------------------------------------- //

    double previousTime = glfwGetTime();
    double fpsStart = previousTime;
    double nextFpsLog = previousTime + 1.0;
    double fps = 0.0;
    uint32_t fpsFrames = 0;
    FrameHistory history;
    struct Presentation { double time = 0, intervalMs = 0; };
    std::array<Presentation, maxFrameCountInFlight> presentations{};
    double previousPresent = 0;
    const auto resetHistory = [&] {
        history.Clear();
        presentations.fill({});
        previousPresent = 0;
    };
    const auto restartFps = [&] {
        resetHistory();
        fpsStart = previousTime = glfwGetTime();
        fpsFrames = 0;
        fps = 0.0;
    };

    bool frameFailed = false;
    std::vector<double> samples;
    std::vector<double> rightSamples;
    VkExtent2D lastGrid{};
    bool wasComparing = false;
    bool graphEnabled = false;
    Renderer graphLeft = controls.renderer, graphRight = controls.other;
    constexpr uint32_t warmupFrames = 24;
    uint32_t presented = 0;
    WalkPlayer routePlayer{};
    const auto recordSample = [&](uint32_t frame, double ms) {
        if (frame >= warmupFrames)
            samples.push_back(ms);
    };
    double motionTime = 0.0;
    while (!glfwWindowShouldClose(window) && (!frameLimit || presented < frameLimit))
    {
        // -------------------------------------------------- INPUT HANDLING -------------------------------------------------- //

        glfwPollEvents();
        if (glfwWindowShouldClose(window))
            break;

        const double currentTime = glfwGetTime();
        const double deltaTime = currentTime - previousTime;
        previousTime = currentTime;


        // -------------------------------------------------- UPDATE SWAPCHAIN -------------------------------------------------- //

        if (windowWidth == 0 || windowHeight == 0)
        {
            glfwWaitEvents();
            restartFps();
            continue;
        }

        if (updateSwapchain)
        {
			updateSwapchain = false;
            if (vkCheckErrors(vkDeviceWaitIdle(device)) != VK_SUCCESS ||
                vkCheckErrors(vkGetPhysicalDeviceSurfaceCapabilities2KHR(
                    physicalDevice, &physicalDeviceSurfaceInfo, &surfaceCapabilities)) != VK_SUCCESS)
            {
                frameFailed = true;
                break;
            }

            extent = GetSurfaceExtent(surfaceCapabilities.surfaceCapabilities);
            if (extent.width == 0 || extent.height == 0)
            {
                updateSwapchain = true;
                glfwWaitEvents();
                continue;
            }

            swapchainMinImageCount = GetSwapchainMinImageCount(surfaceCapabilities.surfaceCapabilities);
            const VkSwapchainCreateInfoKHR newSwapchainCreateInfo{
                .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
                .surface = surface,
                .minImageCount = swapchainMinImageCount,
                .imageFormat = surfaceFormat.format,
                .imageColorSpace = surfaceFormat.colorSpace,
                .imageExtent = extent,
                .imageArrayLayers = 1,
                .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .preTransform = surfaceCapabilities.surfaceCapabilities.currentTransform,
                .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
                .presentMode = presentMode,
                .clipped = VK_TRUE,
                .oldSwapchain = swapchain,
            };

            VkSwapchainKHR replacement = VK_NULL_HANDLE;
            if (vkCheckErrors(vkCreateSwapchainKHR(device, &newSwapchainCreateInfo, nullptr, &replacement)) != VK_SUCCESS)
            {
                frameFailed = true;
                break;
            }

            DestroySwapchainAttachments();
            vkDestroySwapchainKHR(device, swapchain, nullptr);
            swapchain = replacement;
            if (!CreateSwapchainAttachments())
            {
                Log::Error("VULKAN", "failed to recreate swapchain attachments");
                frameFailed = true;
                break;
            }
            if (!scene->Resize(extent))
            {
                Log::Error("VULKAN", "failed to resize the ray tracing render targets");
                frameFailed = true;
                break;
            }
            restartFps();
            if (debugMenuAvailable && !debugMenu.UpdateSwapchain(surfaceFormat.format, swapchainMinImageCount,
                    static_cast<uint32_t>(images.size())))
            {
                SetDebugMenuOpen(window, false);
                glfwSetWindowUserPointer(window, nullptr);
                debugMenu.Shutdown();
                debugMenuAvailable = false;
                Log::Warning("MENU", "developer menu was disabled after swapchain recreation");
            }
		}

        if (controls.loadRequested)
        {
            controls.loadRequested = false;
            if (vkCheckErrors(vkDeviceWaitIdle(device)) != VK_SUCCESS)
            {
                frameFailed = true;
                break;
            }
            if (auto candidate = loadScene(controls.path.data(), controls.pendingWalk))
            {
                scene = std::move(candidate);
                scenePath = controls.path.data();
                if (controls.walk && !controls.pendingWalk)
                    controls.lightPosition = DebugMenuControls{}.lightPosition;
                controls.walk = controls.pendingWalk;
                controls.animate = false;
                loadError.clear();
                if ((IsCompute(controls.renderer) && !scene->software.pipeline) ||
                    (controls.renderer == Renderer::Hardware && !scene->hardware))
                    controls.renderer = Renderer::Raster;
                startWalk();
            }
            else
                loadError = controls.pendingWalk ? "Missing scene? Run scripts/fetch_walks.py." : "Load failed. Kept the previous scene.";
            controls.pendingWalk = nullptr;
            restartFps();
        }
        if (toggleSoftware)
        {
            toggleSoftware = false;
            if (scene->software.pipeline)
                controls.renderer = controls.renderer == Renderer::Software ? Renderer::Raster : Renderer::Software;
            else
                Log::Warning("MAIN", "software tracing unavailable for this scene");
        }

        // -------------------------------------------------- WAIT FOR CPU-GPU SYNCHRONISATION -------------------------------------------------- //

        if (vkCheckErrors(vkWaitForFences(device, 1, &fences[frameIndex], true, UINT64_MAX)) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to wait for fences");
            frameFailed = true;
            break;
        }

        // -------------------------------------------------- ACQUIRE NEXT IMAGE FROM SWAPCHAIN -------------------------------------------------- //

		VkResult result = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, imageAcquireSemaphores[frameIndex], VK_NULL_HANDLE, &imageIndex);
        if (result == VK_ERROR_OUT_OF_DATE_KHR)
        {
            updateSwapchain = true;
            continue;
        }
        if (result == VK_SUBOPTIMAL_KHR)
            updateSwapchain = true;
        else if (result != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to acquire next image ({})", static_cast<int>(result));
            frameFailed = true;
            break;
        }

        if (toggleComparison)
        {
            toggleComparison = false;
            controls.compare = !controls.compare;
        }
        controls.NormalizeComparison(scene->software.pipeline != VK_NULL_HANDLE, scene->hardware.has_value());
        const Renderer sampledMode = controls.renderer;
        auto gpuTime = scene->ReadTime(2 * frameIndex, sampledMode);
        if (frameLimit && presented >= warmupFrames + maxFrameCountInFlight && gpuTime)
            recordSample(presented - maxFrameCountInFlight, *gpuTime);
        if (toggleGraph)
        {
            toggleGraph = false;
            controls.showGraph = !controls.showGraph;
        }
        const bool drawUi = debugMenuAvailable &&
            (debugMenuOpen || controls.showFps || controls.compare || controls.showGraph);
        if (drawUi)
            debugMenu.BeginFrame(extent);
        if (debugMenuOpen)
        {
            const DebugMenuInfo menuInfo{
                .scene = scenePath.c_str(),
                .loadError = loadError.c_str(),
                .softwareAvailable = scene->software.pipeline != VK_NULL_HANDLE,
                .hardwareAvailable = scene->hardware.has_value(),
                .bvhNodes = scene->software.nodeCount,
                .traceExtent = scene->lastTraceExtent,
                .opaqueTriangles = scene->gpu.opaqueTriangleCount,
                .meshes = static_cast<uint32_t>(scene->gpu.meshes.size()),
                .materials = scene->gpu.materialCount,
                .textures = static_cast<uint32_t>(scene->gpu.textures.size()) - 2,
                .gpuName = gpuName,
                .extent = extent,
                .frameMilliseconds = deltaTime * 1000.0,
                .triangleCount = scene->gpu.indexCount / 3,
                .rayTracing = scene->hardware ? &scene->hardware->GetAccelerationStructureStats() : nullptr,
                .gpuMilliseconds = gpuTime,
            };
            if (debugMenu.Build(menuInfo, controls))
                resetView();
            if (controls.renderer != sampledMode) gpuTime.reset();
        }

        const bool compare = controls.compare && extent.width >= 2;
        // Resolve input once, after ImGui has processed this frame's widgets.
        // Both panes then use the same camera matrices and player position.
        ComparisonInput input{};
        if (debugMenuOpen && compare && !fixedCamera)
        {
            input = debugMenu.ReadComparisonInput();
            if (input.focusViewport)
                SetDebugMenuOpen(window, false);
            if (input.look.x || input.look.y)
                camera.Rotate(input.look.x, input.look.y, cursorSensitivity);
            if (input.scroll)
                camera.Zoom(input.scroll, zoomSensitivity);
        }
        if (toggleCamera || input.switchCamera)
        {
            if (controls.walk) controls.thirdPerson = !controls.thirdPerson;
            toggleCamera = false;
        }
        if (!fixedCamera && (!debugMenuOpen || input.keyboard))
        {
            glm::vec3 cameraDirection(0.0f, 0.0f, 0.0f);
            if      (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)            { cameraDirection.x -= 1.0f; }
            else if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)            { cameraDirection.x += 1.0f; }
            if      (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)            { cameraDirection.z -= 1.0f; }
            else if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)            { cameraDirection.z += 1.0f; }
            const bool down = glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS ||
                              glfwGetKey(window, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS;
            if (controls.walk)
            {
                const bool up = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                                glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
                const auto forward = walkForward();
                const auto right = glm::cross(forward, glm::vec3(0, 1, 0));
                auto move = right * cameraDirection.x - forward * cameraDirection.z;
                if (glm::dot(move, move) > 0) move = glm::normalize(move);
                player.Update(scene->walkMap, move, float(up) - float(down), jumpRequested || input.jump,
                    controls.mirror, static_cast<float>(std::min(deltaTime, 0.05)));
            }
            else
            {
                if (down) cameraDirection.y = -1.f;
                else if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS) cameraDirection.y = 1.f;
                if (cameraDirection != glm::vec3(0.0f))
                    camera.Translate(static_cast<float>(4.0 * deltaTime) * glm::normalize(cameraDirection));
            }
        }
        jumpRequested = false;

        const VkExtent2D panelExtent{compare ? extent.width / 2 : extent.width, extent.height};
        const auto traceExtent = controls.Uses(Renderer::Brute)
            ? BruteForceExtent(panelExtent, scene->gpu.indexCount / 3) : panelExtent;
        // Do not display a full-width or reduced-resolution sample on a new grid.
        if (wasComparing != compare || lastGrid.width != traceExtent.width || lastGrid.height != traceExtent.height)
        {
            resetHistory();
            scene->InvalidateTimings();
            gpuTime.reset();
            wasComparing = compare;
            lastGrid = traceExtent;
        }
        const auto rightTime = compare ? scene->ReadTime(2 * frameIndex + 1, controls.other) : std::nullopt;
        if (frameLimit && presented >= warmupFrames + maxFrameCountInFlight && rightTime)
            rightSamples.push_back(*rightTime);

        if (graphEnabled != controls.showGraph || graphLeft != controls.renderer || (compare && graphRight != controls.other))
        {
            resetHistory();
            graphEnabled = controls.showGraph;
            graphLeft = controls.renderer;
            graphRight = controls.other;
        }
        if (drawUi && graphEnabled)
        {
            // This slot's fence has signaled. Match the timestamp queries to
            // the interval saved when this same submission was presented.
            const auto& sample = presentations[frameIndex];
            if (sample.intervalMs > 0)
                history.Record(sample.time, sample.intervalMs, gpuTime, rightTime);
            debugMenu.DrawGraphs(history, controls, compare, extent, traceExtent);
        }
        else if (drawUi && compare)
            debugMenu.DrawComparison(controls, panelExtent, traceExtent, gpuTime, rightTime, fps);
        else if (drawUi && controls.showFps)
            debugMenu.DrawFps(fps);

        // -------------------------------------------------- UPDATE SHADER DATA -------------------------------------------------- //

		shaderData.modelMatrix = transform.GetModelMatrix();
        shaderData.viewMatrix = camera.GetViewMatrix();
        const float aspectRatio = static_cast<float>(panelExtent.width) / static_cast<float>(panelExtent.height);
        shaderData.projectionMatrix = camera.GetProjectionMatrix(aspectRatio);
        shaderData.normalMatrix = transform.GetNormalMatrix();
        shaderData.lightPosition = controls.lightPosition;
        WalkData walkData{};
        if (const auto* preset = controls.walk)
        {
            const float scale = preset->scale;
            auto forward = walkForward();
            const auto right = glm::cross(forward, glm::vec3(0, 1, 0));
            auto feet = player.feet;
            if (walkProfile)
            {
                // Replay the same movement twice, changing only the viewing direction.
                // The second view faces the dining table in Breakfast Room.
                const uint32_t phase = presented < warmupFrames ? 0 : (presented - warmupFrames) % 120;
                const uint32_t step = phase % 60;
                if (step == 0) routePlayer = player;
                const float speed = step < 15 || step >= 45 ? 1.f : -1.f;
                routePlayer.Update(scene->walkMap, right * speed, 0, step == 7, controls.mirror, 1.f / 60.f);
                feet = routePlayer.feet;
                if (phase >= 60)
                {
                    forward = glm::normalize(glm::vec3(-0.13f, 0, -1));
                    const auto look = glm::normalize(forward + glm::vec3(0, -0.282f, 0));
                    shaderData.viewMatrix = glm::lookAt(glm::vec3(0), look, glm::vec3(0, 1, 0));
                }
            }
            // A reproducible side step for bounded screenshot tests.
            if (!walkProfile && frameLimit && controls.animate)
            {
                const float stride = 0.65f * scale * std::sin(float(presented % 120) * glm::two_pi<float>() / 120.0f);
                feet = scene->walkMap.Move(player.feet, right * stride, controls.mirror);
            }
            const auto view = scene->walkMap.View(feet, shaderData.viewMatrix, controls.thirdPerson, controls.mirror);
            shaderData.viewMatrix = view.view;
            walkData.player = glm::vec4(feet, scale);
            walkData.facing = {forward.x, forward.z, view.showBody ? 1.f : 0.f, controls.puddles ? 1.f : 0.f};
            walkData.reflections = controls.reflections;
            walkData.mirror = glm::vec4(preset->mirror, controls.mirror ? 1.f : 0.f);
        }
        else if (controls.animate)
        {
            // Moving a single rigid scene by M is equivalent to viewing it with V*M
            // and moving the world light by inverse(M). Both BVHs stay in scene space.
            const float phase = frameLimit ? float(presented % 120) * glm::two_pi<float>() / 120.0f
                                           : static_cast<float>(motionTime);
            const glm::vec3 offset(0.8f * std::sin(phase), 0.35f * std::sin(2.0f * phase), 0.0f);
            const auto motion = glm::rotate(glm::translate(glm::mat4(1.0f), offset),
                phase, glm::vec3(0, 1, 0));
            shaderData.viewMatrix *= motion;
            shaderData.lightPosition = glm::vec3(glm::inverse(motion) * glm::vec4(controls.lightPosition, 1.0f));
            motionTime += deltaTime;
        }
        const bool hasRaster = controls.Uses(Renderer::Raster);
        const auto& frame = shaderDataBuffers[frameIndex];
        const VkDeviceAddress walkAddress = controls.walk ? frame.GetDeviceAddress() + offsetof(FrameUniforms, walk) : 0;
        if (hasRaster || controls.walk)
        {
            const FrameUniforms uniforms{shaderData, walkData};
            std::memcpy(frame.GetMappedData(), &uniforms, sizeof(uniforms));
            if (!frame.Flush())
            {
                frameFailed = true;
                break;
            }
        }

        // -------------------------------------------------- RECORD COMMAND BUFFER -------------------------------------------------- //

		VkCommandBuffer commandBuffer = commandBuffers[frameIndex];
        if (vkCheckErrors(vkResetCommandBuffer(commandBuffer, 0)) != VK_SUCCESS)
        {
            frameFailed = true;
            break;
        }

		const VkCommandBufferBeginInfo commandBufferBeginInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkCheckErrors(vkBeginCommandBuffer(commandBuffer, &commandBufferBeginInfo)) != VK_SUCCESS)
        {
            frameFailed = true;
            break;
        }

		const std::array<VkImageMemoryBarrier2, 2> outputBarriers{
			VkImageMemoryBarrier2{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
				.srcAccessMask = 0,
				.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
				.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
				.newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image = images[imageIndex],
				.subresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .levelCount = 1,
                    .layerCount = 1,
                },
			},
			VkImageMemoryBarrier2{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
				.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
				.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
				.newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image = depthImage,
				.subresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                    .levelCount = 1,
                    .layerCount = 1,
                },
			},
		};

        const VkDependencyInfo barrierDependencyInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = hasRaster ? 2u : 1u,
            .pImageMemoryBarriers = outputBarriers.data(),
        };
        vkCmdPipelineBarrier2(commandBuffer, &barrierDependencyInfo);

		const VkRenderingAttachmentInfo colourAttachmentInfo{
			.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
			.imageView = imageViews[imageIndex],
			.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.clearValue{
                .color{ {0.0f, 0.0f, 0.0f, 1.0f} },
            },
		};
		const VkRenderingAttachmentInfo depthAttachmentInfo{
			.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
			.imageView = depthImageView,
			.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.clearValue = {
                .depthStencil = {
                    .depth = 1.0f,
                    .stencil = 0,
                },
            },
		};

        const auto viewProjection = shaderData.projectionMatrix * shaderData.viewMatrix;
        for (uint32_t pane = 0; pane < (compare ? 2u : 1u); ++pane)
        {
            const auto mode = pane ? controls.other : controls.renderer;
            const bool trace = mode != Renderer::Raster;
            const uint32_t slot = 2 * frameIndex + pane;
            VkRect2D panel{{int32_t(pane * panelExtent.width), 0}, panelExtent};
            if (pane) panel.extent.width = extent.width - panelExtent.width;
            const bool scaled = traceExtent.width != panel.extent.width || traceExtent.height != panel.extent.height;
            VkRect2D area{.extent = traceExtent};
            if (trace && !controls.walk && !scaled && mode != Renderer::Brute)
                area = scene->ProjectBounds(viewProjection, traceExtent);

            scene->BeginTiming(commandBuffer, slot, mode, debugMenuOpen || frameLimit || compare);
            if (trace)
            {
                scene->lastTraceExtent = area.extent;
                if (IsCompute(mode))
                    RecordSoftwareRT(commandBuffer, scene->software, area, {
                        shaderData.modelMatrix, shaderData.viewMatrix, shaderData.projectionMatrix,
                        controls.shadows, mode == Renderer::Software, shaderData.lightPosition, walkAddress, traceExtent});
                else
                    scene->hardware->Record(commandBuffer, frameIndex, traceExtent, area,
                        viewProjection, shaderData.lightPosition, controls.shadows, walkAddress);
                scene->EndTiming(commandBuffer, slot);
            }

            // Disjoint render areas preserve the other pane. Present each result before
            // the next compute dispatch can reuse the same storage image.
            const VkRenderingInfo renderingInfo{
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = panel,
                .layerCount = 1,
                .colorAttachmentCount = 1,
                .pColorAttachments = &colourAttachmentInfo,
                .pDepthAttachment = trace ? nullptr : &depthAttachmentInfo,
            };
            vkCmdBeginRendering(commandBuffer, &renderingInfo);
            const VkViewport viewport{
                .x = float(panel.offset.x),
                .width = float(panel.extent.width),
                .height = float(panel.extent.height),
                .maxDepth = 1.0f,
            };
            vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
            VkRect2D scissor = panel;
            if (trace && !scaled)
            {
                scissor = area;
                scissor.offset.x += panel.offset.x;
            }
            if (scissor.extent.width && scissor.extent.height)
            {
                vkCmdSetScissor(commandBuffer, 0, 1, &scissor);
                scene->Draw(commandBuffer, mode, frameIndex, frame.GetDeviceAddress(),
                    {{viewport.x, 0.f}, {traceExtent.width / viewport.width, traceExtent.height / viewport.height}});
            }
            vkCmdEndRendering(commandBuffer);
            if (!trace) scene->EndTiming(commandBuffer, slot);
        }

        if (drawUi)
            debugMenu.Record(commandBuffer, images[imageIndex], imageViews[imageIndex], extent);

		const VkImageMemoryBarrier2 barrierPresent{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstAccessMask = 0,
			.oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
			.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = images[imageIndex],
			.subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .levelCount = 1,
                .layerCount = 1,
            },
		};

		const VkDependencyInfo barrierPresentDependencyInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &barrierPresent,
        };
		vkCmdPipelineBarrier2(commandBuffer, &barrierPresentDependencyInfo);
        if (vkCheckErrors(vkEndCommandBuffer(commandBuffer)) != VK_SUCCESS)
        {
            frameFailed = true;
            break;
        }

        // -------------------------------------------------- SUBMIT QUEUE -------------------------------------------------- //

		const VkSemaphoreSubmitInfo waitSemaphoreInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = imageAcquireSemaphores[frameIndex],
            .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        };
		const VkCommandBufferSubmitInfo commandBufferSubmitInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = commandBuffer,
        };
		const VkSemaphoreSubmitInfo signalSemaphoreInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = renderCompleteSemaphores[imageIndex],
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        };
		const VkSubmitInfo2 submitInfo{
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
			.waitSemaphoreInfoCount = 1,
			.pWaitSemaphoreInfos = &waitSemaphoreInfo,
			.commandBufferInfoCount = 1,
			.pCommandBufferInfos = &commandBufferSubmitInfo,
			.signalSemaphoreInfoCount = 1,
			.pSignalSemaphoreInfos = &signalSemaphoreInfo,
		};
        if (vkCheckErrors(vkResetFences(device, 1, &fences[frameIndex])) != VK_SUCCESS ||
            vkCheckErrors(vkQueueSubmit2(queue, 1, &submitInfo, fences[frameIndex])) != VK_SUCCESS)
        {
            frameFailed = true;
            break;
        }

        const uint32_t submittedSlot = frameIndex;
        frameIndex = (frameIndex + 1) % maxFrameCountInFlight;

        VkPresentInfoKHR presentInfo{
			.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
			.waitSemaphoreCount = 1,
			.pWaitSemaphores = &renderCompleteSemaphores[imageIndex],
			.swapchainCount = 1,
			.pSwapchains = &swapchain,
			.pImageIndices = &imageIndex
		};

        // -------------------------------------------------- PRESENT QUEUE -------------------------------------------------- //

        result = vkQueuePresentKHR(queue, &presentInfo);
        if (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR)
        {
            ++presented;
            ++fpsFrames;
            const double now = glfwGetTime();
            if (graphEnabled)
            {
                if (previousPresent > 0)
                    presentations[submittedSlot] = {now, 1000.0 * (now - previousPresent)};
                previousPresent = now;
            }
            const double elapsed = now - fpsStart;
            // Keep the display stable and count only successful presentations.
            if (elapsed >= 0.25)
            {
                fps = fpsFrames / elapsed;
                fpsStart = now;
                fpsFrames = 0;
                if (now >= nextFpsLog)
                {
                    Log::Verbose("MAINLOOP", "FPS: {:.1f}", fps);
                    nextFpsLog = now + 1.0;
                }
                if (!debugMenuAvailable && controls.showFps)
                    glfwSetWindowTitle(window, std::format("GPU-Pro Project | {:.1f} FPS", fps).c_str());
            }
        }
        if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
        {
            updateSwapchain = true;
        }
        else if (result != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to queue present ({})", static_cast<int>(result));
            frameFailed = true;
            break;
        }
    }

    // -------------------------------------------------- CLEANUP -------------------------------------------------- //

    // Wait until the device is idle.

    vkDeviceWaitIdle(device);
    glfwSetWindowUserPointer(window, nullptr);
    debugMenu.Shutdown();

    if (frameLimit && !frameFailed && presented >= warmupFrames + maxFrameCountInFlight)
    {
        for (uint32_t frame = presented - maxFrameCountInFlight; frame < presented; ++frame)
        {
            const auto slot = 2 * (frame % maxFrameCountInFlight);
            if (const auto ms = scene->ReadTime(slot, controls.renderer))
                recordSample(frame, *ms);
            if (wasComparing)
                if (const auto ms = scene->ReadTime(slot + 1, controls.other))
                    rightSamples.push_back(*ms);
        }
        if (walkProfile && samples.size() == presented - warmupFrames)
        {
            for (size_t side = 0; side < 2; ++side)
            {
                std::vector<double> times;
                for (size_t i = 0; i < samples.size(); ++i)
                    if ((i / 60) % 2 == side) times.push_back(samples[i]);
                if (times.empty()) continue;
                std::ranges::sort(times);
                const size_t n = times.size();
                Log::Info("ROUTE", "{} {} samples, median {:.4f} ms, p95 {:.4f} ms",
                    side ? "side" : "mirror", n, (times[(n-1)/2] + times[n/2]) * 0.5, times[(95*n-1)/100]);
            }
        }
        const auto summarize = [&](std::vector<double>& values, const char* label) {
            if (values.empty()) return;
            std::ranges::sort(values);
            const size_t n = values.size();
            Log::Info("PROFILE", "{}{} GPU samples after {} warmup frames, median {:.4f} ms, p95 {:.4f} ms",
                label, n, warmupFrames, (values[(n - 1) / 2] + values[n / 2]) * 0.5, values[(95 * n - 1) / 100]);
        };
        summarize(samples, wasComparing ? "Left " : "");
        if (wasComparing) summarize(rightSamples, "Right ");
    }
    scene.reset();
    for (auto& buffer : shaderDataBuffers)
        buffer.Destroy();
    Log::Info("MAIN", "presented {} frames", presented);

    // Destroy Sync Objects

    for (VkSemaphore& semaphore : imageAcquireSemaphores)
    {
        vkDestroySemaphore(device, semaphore, nullptr);
    }
    for (VkFence& fence : fences)
    {
        vkDestroyFence(device, fence, nullptr);
    }

    // Destroy Command Pool

    vkDestroyCommandPool(device, commandPool, nullptr);

    // Destroy Swapchain

    DestroySwapchainAttachments();
    vkDestroySwapchainKHR(device, swapchain, nullptr);

    // Destroy Vulkan Context

    vmaDestroyAllocator(allocator);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
#ifndef NDEBUG
    PFN_vkDestroyDebugUtilsMessengerEXT destroyDebugUtilsMessengerEXT =
        reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
    if (destroyDebugUtilsMessengerEXT != nullptr)
    {
        destroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
    }
#endif
    vkDestroyInstance(instance, nullptr);

    // Destroy Window and terminate GLFW

    glfwDestroyWindow(window);
    glfwTerminate();

    if (frameLimit && presented != frameLimit) frameFailed = true;
    if (frameFailed)
        Log::Error("MAIN", "frame rendering failed");
    Log::Info("MAIN", "terminated");

    return frameFailed ? -1 : 0;
}
