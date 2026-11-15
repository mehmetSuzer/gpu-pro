
#include <vector>
#include <fstream>

#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

#define VMA_IMPLEMENTATION
#include <vma/vk_mem_alloc.h>

#include <ktx.h>
#include <ktxvulkan.h>

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"

// TODO: Obj files are not good enough, using a different file format is a better choice.
// #define CGLTF_IMPLEMENTATION
// #include "cgltf.h"

#include "log.hpp"
#include "error.hpp"
#include "vertex.hpp"
#include "camera.hpp"
#include "transform.hpp"

#define UNUSED(x) (void(x))

// ------------------------------------------------------------ WINDOW --------------------------------------------------------------- //

uint32_t windowWidth = 960;
uint32_t windowHeight = 640;

GLFWwindow* window = nullptr;

// ------------------------------------------------------------ VULKAN CONTEXT --------------------------------------------------------------- //

constexpr uint32_t vulkanAPIMajor = 1;
constexpr uint32_t vulkanAPIMinor = 4;

constexpr uint32_t queueFamilyIndexNotFound = UINT32_MAX;

const std::vector<const char*> requiredDeviceExtensions = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,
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
VmaAllocationInfo depthImageAllocationInfo{};
std::vector<VkSemaphore> renderCompleteSemaphores{};
uint32_t imageIndex = 0;
bool updateSwapchain = false;

// ------------------------------------------------------------ MESH --------------------------------------------------------------- //

VkBuffer meshBuffer = VK_NULL_HANDLE;
VmaAllocation meshAllocation = nullptr;
VmaAllocationInfo meshAllocationInfo{};
uint32_t meshVertexCount = 0;
uint32_t meshIndexCount = 0;

// ------------------------------------------------------------ TRANSFORM --------------------------------------------------------------- //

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
ShaderData shaderData;

struct ShaderDataBuffer
{
    VmaAllocation allocation = VK_NULL_HANDLE;
    VmaAllocationInfo allocationInfo{};
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress deviceAddress{};
};
std::array<ShaderDataBuffer, maxFrameCountInFlight> shaderDataBuffers;

// ------------------------------------------------------------ SHADER --------------------------------------------------------------- //

VkShaderModule shaderModule = VK_NULL_HANDLE;

// ------------------------------------------------------------ GRAPHICS PIPELINE --------------------------------------------------------------- //

VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

// ------------------------------------------------------------ TEXTURE --------------------------------------------------------------- //

struct Texture
{
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImage image = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VkSampler sampler = VK_NULL_HANDLE;
};
Texture texture;

VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
VkDescriptorSet descriptorSet = VK_NULL_HANDLE;

// ------------------------------------------------------------ CAMERA --------------------------------------------------------------- //

Camera camera(glm::vec3(0.0f, 0.0f, 6.0f), glm::identity<glm::quat>(), glm::radians(45.0f), 0.1f, 100.0f);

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

void ScrollCallback(GLFWwindow* w, double xOffset, double yOffset) noexcept
{
    UNUSED(w);
    UNUSED(xOffset);
    constexpr float mouseSensitivity = 0.1f;
    camera.Zoom(static_cast<float>(yOffset), mouseSensitivity);
}

void CursorPositionCallback(GLFWwindow* w, double xPosition, double yPosition) noexcept
{
    UNUSED(w);
    static bool isFirstMove = true;
    static double xLastPosition = 0.0;
    static double yLastPosition = 0.0;

    if (isFirstMove)
    {
        xLastPosition = xPosition;
        yLastPosition = yPosition;
        isFirstMove = false;
    }

    const double dx = xPosition - xLastPosition;
    const double dy = yPosition - yLastPosition;

    xLastPosition = xPosition;
    yLastPosition = yPosition;

    constexpr float cursorSensitivity = 0.001f;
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

static bool DoesPhysicalDeviceMeetRequirements(VkPhysicalDevice queriedPhysicalDevice, VkQueueFlags queriedQueueFlags, uint32_t& queueFamilyIndexOut) noexcept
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
    VkPhysicalDeviceVulkan14Features physicalDeviceVulkan14Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
        .pNext = &physicalDeviceRayTracingPipelineFeatures,
    };
    VkPhysicalDeviceVulkan13Features physicalDeviceVulkan13Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &physicalDeviceVulkan14Features,
    };
    VkPhysicalDeviceVulkan12Features physicalDeviceVulkan12Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &physicalDeviceVulkan13Features,
    };
    VkPhysicalDeviceVulkan11Features physicalDeviceVulkan11Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &physicalDeviceVulkan11Features,
    };
    VkPhysicalDeviceFeatures2 physicalDeviceVulkan10Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &physicalDeviceVulkan12Features,
    };
    vkGetPhysicalDeviceFeatures2(queriedPhysicalDevice, &physicalDeviceVulkan10Features);

    if (!physicalDeviceAccelerationStructureFeatures.accelerationStructure)
    {
        Log::Verbose("VULKAN", "{} does not support acceleration structure", physicalDeviceProperties.properties.deviceName);
        return false;
    }
    if (!physicalDeviceRayTracingPipelineFeatures.rayTracingPipeline)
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
    if (!physicalDeviceVulkan12Features.descriptorBindingVariableDescriptorCount)
    {
        Log::Verbose("VULKAN", "{} does not support descriptor binding variable descriptor count", physicalDeviceProperties.properties.deviceName);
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

// ------------------------------------------------------------ SHADER HELPER FUNCTIONS --------------------------------------------------------------- //

static std::vector<char> ReadShaderFile(const std::string& path) noexcept
{
    std::vector<char> shaderCode;

    std::ifstream file(path, std::ios::binary | std::ios::ate);

    if (!file.is_open())
    {
        Log::Error("FILEREAD", "failed to open {}", path);
        return shaderCode; 
    }

    std::streamsize fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    shaderCode.resize(static_cast<size_t>(fileSize));

    if (!file.read(shaderCode.data(), fileSize))
    {
        Log::Error("FILEREAD", "failed to read content of {}", path);
        return shaderCode;
    }
    return shaderCode;
}

int main()
{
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
    glfwWindowHint(GLFW_FOCUSED, GLFW_TRUE);                  // Requests that the window receives input focus when created.
    glfwWindowHint(GLFW_AUTO_ICONIFY, GLFW_TRUE);             // Automatically minimises (iconifies) the window when it loses focus in fullscreen mode.
    glfwWindowHint(GLFW_FLOATING, GLFW_FALSE);                // Makes the window “always on top”.
    glfwWindowHint(GLFW_MAXIMIZED, GLFW_FALSE);               // Controls whether the window starts maximised.
    glfwWindowHint(GLFW_CENTER_CURSOR, GLFW_FALSE);           // Centers the mouse cursor in the window when it is created or shown.
    glfwWindowHint(GLFW_TRANSPARENT_FRAMEBUFFER, GLFW_FALSE); // Requests an alpha-capable framebuffer that allows window transparency.
    glfwWindowHint(GLFW_FOCUS_ON_SHOW, GLFW_TRUE);            // Gives the window focus when it is shown via glfwShowWindow().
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

    glfwSetCursorPos(window, static_cast<double>(windowWidth)/2.0, static_cast<double>(windowHeight)/2.0);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    glfwSetFramebufferSizeCallback(window, FramebufferSizeCallback);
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
        if (!DoesPhysicalDeviceMeetRequirements(physicalDevices[i], requiredQueueFlags, queueFamilyIndices[i]))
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
        Log::Error("VULKAN", "failed to find GPUs supporting all required features");
        return -1;
    }
    
    physicalDevice = physicalDevices[highestScoreIndex];
    queueFamilyIndex = queueFamilyIndices[highestScoreIndex];
    Log::Info("VULKAN", "selected physical device: {}", physicalDeviceProperties[highestScoreIndex].properties.deviceName);

    // -------------------------------------------------- DEVICE CREATION -------------------------------------------------- // 

    const float queuePriorities = 1.0f;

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
    VkPhysicalDeviceVulkan14Features physicalDeviceVulkan14Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
        .pNext = &physicalDeviceRayTracingPipelineFeatures,
    };
    VkPhysicalDeviceVulkan13Features physicalDeviceVulkan13Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &physicalDeviceVulkan14Features,
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features physicalDeviceVulkan12Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &physicalDeviceVulkan13Features,
        .descriptorIndexing = VK_TRUE,
        .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
        .descriptorBindingVariableDescriptorCount = VK_TRUE,
        .runtimeDescriptorArray = VK_TRUE,
        .scalarBlockLayout = VK_TRUE, // required for float3x3 and float3 types in the shader code.
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features physicalDeviceVulkan11Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &physicalDeviceVulkan12Features,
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

    extent = surfaceCapabilities.surfaceCapabilities.currentExtent;
    if (extent.width == UINT32_MAX || extent.height == UINT32_MAX)
    {
        const VkExtent2D& minExtent = surfaceCapabilities.surfaceCapabilities.minImageExtent;
        const VkExtent2D& maxExtent = surfaceCapabilities.surfaceCapabilities.maxImageExtent;
        
        extent.width = std::clamp(windowWidth, minExtent.width, maxExtent.width);
        extent.height = std::clamp(windowHeight, minExtent.height, maxExtent.height);
    }

    const uint32_t minImageCountPreferred = 3;
    uint32_t swapchainMinImageCount = std::max(surfaceCapabilities.surfaceCapabilities.minImageCount, minImageCountPreferred);
    if (surfaceCapabilities.surfaceCapabilities.maxImageCount > 0 && swapchainMinImageCount > surfaceCapabilities.surfaceCapabilities.maxImageCount)
    {
        swapchainMinImageCount = surfaceCapabilities.surfaceCapabilities.maxImageCount;
    }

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

    uint32_t imageCount = 0;
    if (vkCheckErrors(vkGetSwapchainImagesKHR(device, swapchain, &imageCount, nullptr)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to get swapchain images");
        return -1;
    }

    images.resize(static_cast<size_t>(imageCount));
    if (vkCheckErrors(vkGetSwapchainImagesKHR(device, swapchain, &imageCount, images.data())) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to get swapchain images");
        return -1;
    }
    
    VkImageViewCreateInfo imageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = surfaceFormat.format,
        .components = {
            .r = VK_COMPONENT_SWIZZLE_IDENTITY,
            .g = VK_COMPONENT_SWIZZLE_IDENTITY,
            .b = VK_COMPONENT_SWIZZLE_IDENTITY,
            .a = VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };

    imageViews.resize(static_cast<size_t>(imageCount));
    for (uint32_t i = 0; i < imageCount; ++i)
    {
        imageViewCreateInfo.image = images[i];
        if (vkCheckErrors(vkCreateImageView(device, &imageViewCreateInfo, nullptr, &imageViews[i])) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to create image view");
            return -1;
        }
    }

    const std::vector<VkFormat> depthFormatList = { 
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT,
    };

    for (const VkFormat& format : depthFormatList)
    {
        VkFormatProperties2 formatProperties{
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        };
        vkGetPhysicalDeviceFormatProperties2(physicalDevice, format, &formatProperties);
        
        if (formatProperties.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
        {
            depthFormat = format;
            break;
        }
    }

    const VkImageCreateInfo depthImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = depthFormat,
        .extent = {
            .width = windowWidth,
            .height = windowHeight,
            .depth = 1,
        },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };

    const VmaAllocationCreateInfo depthImageAllocationCreateInfo{
        .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO,
    };

    if (vkCheckErrors(vmaCreateImage(allocator, &depthImageCreateInfo, &depthImageAllocationCreateInfo, &depthImage, &depthImageAllocation, &depthImageAllocationInfo)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create depth image");
        return -1;
    }

    const VkImageViewCreateInfo depthImageViewCreateInfo{ 
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = depthImage,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = depthFormat,
        .subresourceRange = { 
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, 
            .levelCount = 1, 
            .layerCount = 1,
        },
    };

    if (vkCheckErrors(vkCreateImageView(device, &depthImageViewCreateInfo, nullptr, &depthImageView)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create depth image view");
        return -1;
    }

    VkSemaphoreCreateInfo renderCompleteSemaphoreCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    };
    
    renderCompleteSemaphores.resize(static_cast<size_t>(imageCount));
    for (uint32_t i = 0; i < imageCount; ++i)
    {
        if (vkCheckErrors(vkCreateSemaphore(device, &renderCompleteSemaphoreCreateInfo, nullptr, &renderCompleteSemaphores[i])) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to create render-complete semaphores");
            return -1;
        }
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

    // -------------------------------------------------- MESH LOADING -------------------------------------------------- // 

    const std::string meshPath = ASSETS_DIR "/suzanne.obj";

    tinyobj::attrib_t meshAttributes;
    std::vector<tinyobj::shape_t> meshShapes;
    std::vector<tinyobj::material_t> meshMaterials;
    if (!tinyobj::LoadObj(&meshAttributes, &meshShapes, &meshMaterials, nullptr, nullptr, meshPath.c_str()))
    {
        Log::Error("TINYOBJ", "failed to load {}", meshPath);
        return -1;
    }

    std::vector<Vertex> vertices{};
    std::vector<uint32_t> indices{};

    for (tinyobj::index_t& index : meshShapes[0].mesh.indices)
    {
        Vertex vertex{
            .position = {
                meshAttributes.vertices[index.vertex_index * 3 + 0], 
                meshAttributes.vertices[index.vertex_index * 3 + 1], 
                meshAttributes.vertices[index.vertex_index * 3 + 2],
            },
            .normal = {
                meshAttributes.normals[index.normal_index * 3 + 0],
                meshAttributes.normals[index.normal_index * 3 + 1], 
                meshAttributes.normals[index.normal_index * 3 + 2],
            },
            .tangent = { 1.0f, 0.0f, 0.0f }, // TODO: tangent vectors are needed for high visual quality
            .colour = { 0.0f, 0.0f, 0.0f }, // TODO: maybe unnecessary
            .texCoord = {
                      meshAttributes.texcoords[index.texcoord_index * 2 + 0], 
                1.0 - meshAttributes.texcoords[index.texcoord_index * 2 + 1],
            },
        };
        vertices.push_back(vertex);
        indices.push_back(indices.size());
    }

    const VkDeviceSize vertexSize = sizeof(Vertex) * vertices.size();
    const VkDeviceSize indexSize = sizeof(uint32_t) * indices.size();
    
    const VkBufferCreateInfo meshBufferCreateInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = vertexSize + indexSize,
        .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    };

    const VmaAllocationCreateInfo meshAllocationCreateInfo{
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT       |
                 VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                 VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO,
    };

    if (vkCheckErrors(vmaCreateBuffer(allocator, &meshBufferCreateInfo, &meshAllocationCreateInfo, &meshBuffer, &meshAllocation, &meshAllocationInfo)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create mesh buffer");
        return -1;
    }

    std::memcpy(meshAllocationInfo.pMappedData, vertices.data(), vertexSize);
    std::memcpy(static_cast<char*>(meshAllocationInfo.pMappedData) + vertexSize, indices.data(), indexSize);

    meshVertexCount = static_cast<uint32_t>(vertices.size());
    meshIndexCount = static_cast<uint32_t>(indices.size());

    Log::Info("VULKAN", "created mesh");

    // -------------------------------------------------- TEXTURE LOADING -------------------------------------------------- // 

	ktxTexture* ktxTexture = nullptr;
	const std::string filename = ASSETS_DIR "/suzanne0.ktx";
	ktxTexture_CreateFromNamedFile(filename.c_str(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &ktxTexture);
	
    const VkImageCreateInfo textureImageCreateInfo{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = ktxTexture_GetVkFormat(ktxTexture),
		.extent = {.width = ktxTexture->baseWidth, .height = ktxTexture->baseHeight, .depth = 1 },
		.mipLevels = ktxTexture->numLevels,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
		
    const VmaAllocationCreateInfo textureAllocationCreateInfo{
        .usage = VMA_MEMORY_USAGE_AUTO,
    };
		
    vkCheckErrors(vmaCreateImage(allocator, &textureImageCreateInfo, &textureAllocationCreateInfo, &texture.image, &texture.allocation, nullptr));
	
    const VkImageViewCreateInfo textureImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, 
        .image = texture.image, 
        .viewType = VK_IMAGE_VIEW_TYPE_2D, 
        .format = textureImageCreateInfo.format, 
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, 
            .levelCount = ktxTexture->numLevels, 
            .layerCount = 1,
        },
    };
	
    vkCheckErrors(vkCreateImageView(device, &textureImageViewCreateInfo, nullptr, &texture.view));
	
    // Upload	
    VkBuffer imageSourceBuffer{};
	VmaAllocation imageSourceAllocation{};
	
    const VkBufferCreateInfo imageSourceBufferCreateInfo{ 
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 
        .size = (uint32_t)ktxTexture->dataSize, 
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    };
	
    const VmaAllocationCreateInfo imageSourceAllocationCreateInfo{
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | 
                 VMA_ALLOCATION_CREATE_MAPPED_BIT, 
        .usage = VMA_MEMORY_USAGE_AUTO,
    };
	
    VmaAllocationInfo imageSourceAllocationInfo{};
	vkCheckErrors(vmaCreateBuffer(allocator, &imageSourceBufferCreateInfo, &imageSourceAllocationCreateInfo, &imageSourceBuffer, &imageSourceAllocation, &imageSourceAllocationInfo));
    std::memcpy(imageSourceAllocationInfo.pMappedData, ktxTexture->pData, ktxTexture->dataSize);
	
    const VkFenceCreateInfo fenceOneTimeCreateInfo{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
	VkFence fenceOneTime = VK_NULL_HANDLE;
	vkCheckErrors(vkCreateFence(device, &fenceOneTimeCreateInfo, nullptr, &fenceOneTime));

	VkCommandBuffer commandBufferOneTime = VK_NULL_HANDLE;
	const VkCommandBufferAllocateInfo commandBufferOneTimeAllocateInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 
        .commandPool = commandPool, 
        .commandBufferCount = 1,
    };

    vkCheckErrors(vkAllocateCommandBuffers(device, &commandBufferOneTimeAllocateInfo, &commandBufferOneTime));

    const VkCommandBufferBeginInfo commandBufferOneTimeBeginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, 
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
	
    vkCheckErrors(vkBeginCommandBuffer(commandBufferOneTime, &commandBufferOneTimeBeginInfo));
	const VkImageMemoryBarrier2 textureImageMemoryBarrier{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_2_NONE,
		.srcAccessMask = VK_ACCESS_2_NONE,
		.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
		.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.image = texture.image,
		.subresourceRange = { 
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, 
            .levelCount = ktxTexture->numLevels, 
            .layerCount = 1,
        },
	};
		
    VkDependencyInfo textureDependecyInfo{ 
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 
        .imageMemoryBarrierCount = 1, 
        .pImageMemoryBarriers = &textureImageMemoryBarrier,
    };
	vkCmdPipelineBarrier2(commandBufferOneTime, &textureDependecyInfo);

	std::vector<VkBufferImageCopy> copyRegions{};
	for (uint32_t j = 0; j < ktxTexture->numLevels; ++j)
    {
		ktx_size_t mipOffset{0};
		KTX_error_code ret = ktxTexture_GetImageOffset(ktxTexture, j, 0, 0, &mipOffset);
        UNUSED(ret);
		copyRegions.push_back({
			.bufferOffset = mipOffset,
			.imageSubresource{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, 
                .mipLevel = static_cast<uint32_t>(j), 
                .layerCount = 1,
            },
			.imageExtent{
                .width = ktxTexture->baseWidth >> j, 
                .height = ktxTexture->baseHeight >> j, 
                .depth = 1,
            },
		});
	}	
    
    vkCmdCopyBufferToImage(commandBufferOneTime, imageSourceBuffer, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(copyRegions.size()), copyRegions.data());

    const VkImageMemoryBarrier2 textureImageMemoryBarrierRead{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
		.image = texture.image,
		.subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, 
            .levelCount = ktxTexture->numLevels, 
            .layerCount = 1,
        },
	};
		
    textureDependecyInfo.pImageMemoryBarriers = &textureImageMemoryBarrierRead;
	vkCmdPipelineBarrier2(commandBufferOneTime, &textureDependecyInfo);
	vkCheckErrors(vkEndCommandBuffer(commandBufferOneTime));

    const VkCommandBufferSubmitInfo commandBufferOneTimeSubmitInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, 
        .commandBuffer = commandBufferOneTime,
    };
	
    const VkSubmitInfo2 oneTimeSubmitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, 
        .commandBufferInfoCount = 1, 
        .pCommandBufferInfos = &commandBufferOneTimeSubmitInfo,
    };
	
    vkCheckErrors(vkQueueSubmit2(queue, 1, &oneTimeSubmitInfo, fenceOneTime));
	vkCheckErrors(vkWaitForFences(device, 1, &fenceOneTime, VK_TRUE, UINT64_MAX));

    vkDestroyFence(device, fenceOneTime, nullptr);
    vmaDestroyBuffer(allocator, imageSourceBuffer, imageSourceAllocation);

    // Sampler
	const VkSamplerCreateInfo samplerCreateInfo{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.anisotropyEnable = VK_TRUE,
		.maxAnisotropy = 8.0f,
		.maxLod = static_cast<float>(ktxTexture->numLevels),
	};
		
    vkCheckErrors(vkCreateSampler(device, &samplerCreateInfo, nullptr, &texture.sampler));
	ktxTexture_Destroy(ktxTexture);
    
    const VkDescriptorImageInfo textureDescriptor{
        .sampler = texture.sampler, 
        .imageView = texture.view, 
        .imageLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
    };

    // Descriptor (indexing)
	const VkDescriptorBindingFlags descriptorBindingFlags = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
	const VkDescriptorSetLayoutBindingFlagsCreateInfo descriptorSetLayoutBindingFlagsCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, 
        .bindingCount = 1, 
        .pBindingFlags = &descriptorBindingFlags,
    };
	const VkDescriptorSetLayoutBinding descriptorSetLayoutBinding{
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 
        .descriptorCount = 1, 
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
	const VkDescriptorSetLayoutCreateInfo descriptorSetLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 
        .pNext = &descriptorSetLayoutBindingFlagsCreateInfo, 
        .bindingCount = 1, 
        .pBindings = &descriptorSetLayoutBinding,
    };
	vkCheckErrors(vkCreateDescriptorSetLayout(device, &descriptorSetLayoutCreateInfo, nullptr, &descriptorSetLayout));
	
    const VkDescriptorPoolSize descriptorPoolSize{
        .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 
        .descriptorCount = 1,
    };
    const VkDescriptorPoolCreateInfo descriptorPoolCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 
        .maxSets = 1, 
        .poolSizeCount = 1, 
        .pPoolSizes = &descriptorPoolSize,
    };

	vkCheckErrors(vkCreateDescriptorPool(device, &descriptorPoolCreateInfo, nullptr, &descriptorPool));
	
    const uint32_t descriptorCount = 1;
	const VkDescriptorSetVariableDescriptorCountAllocateInfo descriptorSetVariableDescriptorCountAllocateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO_EXT, 
        .descriptorSetCount = 1, 
        .pDescriptorCounts = &descriptorCount,
    };

    const VkDescriptorSetAllocateInfo descriptorSetAllocateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 
        .pNext = &descriptorSetVariableDescriptorCountAllocateInfo, 
        .descriptorPool = descriptorPool, 
        .descriptorSetCount = 1, 
        .pSetLayouts = &descriptorSetLayout,
    };
	vkCheckErrors(vkAllocateDescriptorSets(device, &descriptorSetAllocateInfo, &descriptorSet));
	
    const VkWriteDescriptorSet writeDescriptorSet{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 
        .dstSet = descriptorSet, 
        .dstBinding = 0, 
        .descriptorCount = 1, 
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 
        .pImageInfo = &textureDescriptor,
    };
	vkUpdateDescriptorSets(device, 1, &writeDescriptorSet, 0, nullptr);

    // -------------------------------------------------- SHADER DATA BUFFERS -------------------------------------------------- // 
    
    for (uint32_t i = 0; i < maxFrameCountInFlight; ++i)
    {
        const VkBufferCreateInfo shaderBufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(ShaderData),
            .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        };
        const VmaAllocationCreateInfo shaderBufferAllocationCreateInfo{
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT       |
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                     VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };
        if (vkCheckErrors(vmaCreateBuffer(allocator, &shaderBufferCreateInfo, &shaderBufferAllocationCreateInfo, 
            &shaderDataBuffers[i].buffer, &shaderDataBuffers[i].allocation, &shaderDataBuffers[i].allocationInfo)) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to create shader buffer");
            return -1;
        }
        
        const VkBufferDeviceAddressInfo shaderBufferDeviceAddressInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = shaderDataBuffers[i].buffer,
        };
        shaderDataBuffers[i].deviceAddress = vkGetBufferDeviceAddress(device, &shaderBufferDeviceAddressInfo);
    }

    // -------------------------------------------------- SHADER CREATION -------------------------------------------------- // 

    const std::string shaderPath = SHADERS_DIR "/shader.spv";
    const std::vector<char> shaderCode = ReadShaderFile(shaderPath);
    if (shaderCode.empty())
    {
        return -1;
    }

    const VkShaderModuleCreateInfo shaderModuleCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = shaderCode.size(),
        .pCode = reinterpret_cast<const uint32_t*>(shaderCode.data()),
    };


    if (vkCheckErrors(vkCreateShaderModule(device, &shaderModuleCreateInfo, nullptr, &shaderModule)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create shader module");
        return -1;
    }
    
    const std::vector<VkPipelineShaderStageCreateInfo> pipelineShaderStageCreateInfos = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = shaderModule,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = shaderModule,
            .pName = "main",
        },
    };

    Log::Info("VULKAN", "created shader");

    // -------------------------------------------------- GRAPHICS PIPELINE CREATION -------------------------------------------------- // 
   
    const VkPushConstantRange pushConstantRange{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        .size = sizeof(VkDeviceAddress),
    };

	const VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo{ 
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, // 0
        .pSetLayouts = &descriptorSetLayout, // nullptr
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushConstantRange,
    };
	
    if (vkCheckErrors(vkCreatePipelineLayout(device, &pipelineLayoutCreateInfo, nullptr, &pipelineLayout)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create pipeline layout");
        return -1;
    }

	const VkVertexInputBindingDescription vertexInputBindingDescription = Vertex::GetBindingDescription();
    const std::array vertexInputAttributeDescriptions = Vertex::GetAttributeDescriptions();

    const VkPipelineVertexInputStateCreateInfo pipelineVertexInputStateCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertexInputBindingDescription,
		.vertexAttributeDescriptionCount = static_cast<uint32_t>(vertexInputAttributeDescriptions.size()),
		.pVertexAttributeDescriptions = vertexInputAttributeDescriptions.data(),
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
        .pColorAttachmentFormats = &surfaceFormat.format, 
        .depthAttachmentFormat = depthFormat,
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
		.pDepthStencilState = &pipelineDepthStencilStateCreateInfo,
		.pColorBlendState = &pipelineColourBlendStateCreateInfo,
		.pDynamicState = &pipelineDynamicStateCreateInfo,
		.layout = pipelineLayout,
	};
	
    if (vkCheckErrors(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &graphicsPipelineCreateInfo, nullptr, &pipeline)) != VK_SUCCESS)
    {
        Log::Error("VULKAN", "failed to create graphics pipeline");
        return -1;
    }
    Log::Info("VULKAN", "created graphics pipeline");
    
    // -------------------------------------------------- MAIN LOOP -------------------------------------------------- // 

    uint64_t frameCounter = 0;
    double frameTimer = 0.0;

    double previousTime = glfwGetTime();

    while (!glfwWindowShouldClose(window))
    {   
        // -------------------------------------------------- INPUT HANDLING -------------------------------------------------- // 
        
        glfwPollEvents();

        const double currentTime = glfwGetTime();
        const double deltaTime = currentTime - previousTime;
        previousTime = currentTime;

        frameCounter++;
        frameTimer += deltaTime;
        if (frameTimer > 1.0)
        {
            const double fps = static_cast<double>(frameCounter) / frameTimer;
            Log::Verbose("MAINLOOP", "FPS: {:.1f}", fps);
            frameCounter = 0;
            frameTimer = 0.0;
        }

        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) { glfwSetWindowShouldClose(window, GLFW_TRUE); }

        glm::vec3 cameraDirection(0.0f, 0.0f, 0.0f);
        if      (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)            { cameraDirection.x -= 1.0f; }
        else if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)            { cameraDirection.x += 1.0f; }
        if      (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)            { cameraDirection.z -= 1.0f; }
        else if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)            { cameraDirection.z += 1.0f; }
        if      (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS) { cameraDirection.y -= 1.0f; }
        else if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)        { cameraDirection.y += 1.0f; }
        
        if (cameraDirection != glm::vec3(0.0f, 0.0f, 0.0f))
        {
            const double cameraSpeed = 4.0;
            cameraDirection = glm::normalize(cameraDirection);
            camera.Translate(static_cast<float>(cameraSpeed * deltaTime) * cameraDirection);
        }

        // -------------------------------------------------- UPDATE SWAPCHAIN -------------------------------------------------- // 
		
        if (updateSwapchain)
        {
			updateSwapchain = false;
			vkCheckErrors(vkDeviceWaitIdle(device));
			vkCheckErrors(vkGetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice, &physicalDeviceSurfaceInfo, &surfaceCapabilities));

            const VkSwapchainCreateInfoKHR newSwapchainCreateInfo{
                .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
                .surface = surface,
                .minImageCount = swapchainMinImageCount,
                .imageFormat = surfaceFormat.format,
                .imageColorSpace = surfaceFormat.colorSpace,
                .imageExtent = {
                    .width = windowWidth,
                    .height = windowHeight,
                },
                .imageArrayLayers = 1,
                .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .preTransform = surfaceCapabilities.surfaceCapabilities.currentTransform,
                .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
                .presentMode = presentMode,
                .clipped = VK_TRUE,
                .oldSwapchain = swapchain,
            };
			
            vkCheckErrors(vkCreateSwapchainKHR(device, &newSwapchainCreateInfo, nullptr, &swapchain));

			for (uint32_t i = 0; i < imageCount; ++i)
            {
				vkDestroyImageView(device, imageViews[i], nullptr);
			}
			vkCheckErrors(vkGetSwapchainImagesKHR(device, swapchain, &imageCount, nullptr));

            images.resize(imageCount);
			vkCheckErrors(vkGetSwapchainImagesKHR(device, swapchain, &imageCount, images.data()));
			imageViews.resize(imageCount);
			for (uint32_t i = 0; i < imageCount; ++i)
            {
				VkImageViewCreateInfo temporaryImageViewCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, 
                    .image = images[i], .viewType = VK_IMAGE_VIEW_TYPE_2D, 
                    .format = surfaceFormat.format, 
                    .subresourceRange = {
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, 
                        .levelCount = 1, 
                        .layerCount = 1,
                    },
                };
				vkCheckErrors(vkCreateImageView(device, &temporaryImageViewCreateInfo, nullptr, &imageViews[i]));
			}
			for (VkSemaphore& semaphore : renderCompleteSemaphores) 
            {
				vkDestroySemaphore(device, semaphore, nullptr);
			}
		
            renderCompleteSemaphores.resize(imageCount);
			for (VkSemaphore& semaphore : renderCompleteSemaphores)
            {
				vkCheckErrors(vkCreateSemaphore(device, &renderCompleteSemaphoreCreateInfo, nullptr, &semaphore));
			}
			
            vkDestroySwapchainKHR(device, newSwapchainCreateInfo.oldSwapchain, nullptr);

			vmaDestroyImage(allocator, depthImage, depthImageAllocation);
			vkDestroyImageView(device, depthImageView, nullptr);

            const VkImageCreateInfo temporaryDepthImageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = depthFormat,
                .extent = {
                    .width = windowWidth,
                    .height = windowHeight,
                    .depth = 1,
                },
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };

            const VmaAllocationCreateInfo temporaryDepthImageAllocationCreateInfo{
                .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
            };

            if (vkCheckErrors(vmaCreateImage(allocator, &temporaryDepthImageCreateInfo, 
                &temporaryDepthImageAllocationCreateInfo, &depthImage, &depthImageAllocation, &depthImageAllocationInfo)) != VK_SUCCESS)
            {
                Log::Error("VULKAN", "failed to create depth image");
                return -1;
            }

			const VkImageViewCreateInfo temporaryDepthImageViewCreateInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, 
                .image = depthImage, 
                .viewType = VK_IMAGE_VIEW_TYPE_2D, 
                .format = depthFormat, 
                .subresourceRange = {
                    .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, 
                    .levelCount = 1, 
                    .layerCount = 1,
                },
            };
			vkCheckErrors(vkCreateImageView(device, &temporaryDepthImageViewCreateInfo, nullptr, &depthImageView));
		}

        // -------------------------------------------------- WAIT FOR CPU-GPU SYNCHRONISATION -------------------------------------------------- // 

        if (vkCheckErrors(vkWaitForFences(device, 1, &fences[frameIndex], true, UINT64_MAX)) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to wait for fences");
            return -1;
        }

		if (vkCheckErrors(vkResetFences(device, 1, &fences[frameIndex])) != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to reset fence");
            return -1;
        }

        // -------------------------------------------------- ACQUIRE NEXT IMAGE FROM SWAPCHAIN -------------------------------------------------- // 

		VkResult result = vkCheckErrors(vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, imageAcquireSemaphores[frameIndex], VK_NULL_HANDLE, &imageIndex));
        if (result == VK_ERROR_OUT_OF_DATE_KHR)
        {
            updateSwapchain = true;
        }
        else if (result != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to acquire next image");
            return -1;
        }

        // -------------------------------------------------- UPDATE SHADER DATA -------------------------------------------------- // 

		shaderData.modelMatrix = transform.GetModelMatrix();
        shaderData.viewMatrix = camera.GetViewMatrix();
        const float aspectRatio = static_cast<float>(windowWidth) / static_cast<float>(windowHeight);
        shaderData.projectionMatrix = camera.GetProjectionMatrix(aspectRatio);
        shaderData.normalMatrix = transform.GetNormalMatrix();
        shaderData.lightPosition = glm::vec3(4.0f, 10.0f, 0.0f); // TODO: Implement Light classes: PointLight, DirectionalLight, SpotLight, etc...
        std::memcpy(shaderDataBuffers[frameIndex].allocationInfo.pMappedData, &shaderData, sizeof(ShaderData));

        // -------------------------------------------------- RECORD COMMAND BUFFER -------------------------------------------------- // 

		VkCommandBuffer commandBuffer = commandBuffers[frameIndex];
		vkCheckErrors(vkResetCommandBuffer(commandBuffer, 0));

		const VkCommandBufferBeginInfo commandBufferBeginInfo{ 
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, 
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkCheckErrors(vkBeginCommandBuffer(commandBuffer, &commandBufferBeginInfo));

		const std::array<VkImageMemoryBarrier2, 2> outputBarriers{
			VkImageMemoryBarrier2{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
				.srcAccessMask = 0,
				.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
				.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
				.newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
				.image = images[imageIndex],
				.subresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, 
                    .levelCount = 1, 
                    .layerCount = 1,
                },
			},
			VkImageMemoryBarrier2{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
				.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
				.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
				.newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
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
            .imageMemoryBarrierCount = 2, 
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

		const VkRenderingInfo renderingInfo{
			.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
			.renderArea{
                .extent{
                    .width = static_cast<uint32_t>(windowWidth), 
                    .height = static_cast<uint32_t>(windowHeight),
                },
            },
			.layerCount = 1,
			.colorAttachmentCount = 1,
			.pColorAttachments = &colourAttachmentInfo,
			.pDepthAttachment = &depthAttachmentInfo,
		};
		vkCmdBeginRendering(commandBuffer, &renderingInfo);
		
        const VkViewport viewport{
            .width = static_cast<float>(windowWidth), 
            .height = static_cast<float>(windowHeight),
            .minDepth = 0.0f, 
            .maxDepth = 1.0f,
        };
		vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
		
        const VkRect2D scissor{ 
            .extent{ 
                .width = static_cast<uint32_t>(windowWidth),
                .height = static_cast<uint32_t>(windowHeight),
            },
        };
		vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
		vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);

        // The code that renders the mesh
        const VkDeviceSize vertexOffset = 0;
		vkCmdBindVertexBuffers(commandBuffer, 0, 1, &meshBuffer, &vertexOffset);
		vkCmdBindIndexBuffer(commandBuffer, meshBuffer, vertexSize, VK_INDEX_TYPE_UINT32);
   		vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(VkDeviceAddress), &shaderDataBuffers[frameIndex].deviceAddress);
		vkCmdDrawIndexed(commandBuffer, meshIndexCount, 1, 0, 0, 0);
		vkCmdEndRendering(commandBuffer);

		const VkImageMemoryBarrier2 barrierPresent{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstAccessMask = 0,
			.oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
			.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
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
		vkCheckErrors(vkEndCommandBuffer(commandBuffer));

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
            .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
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
		vkCheckErrors(vkQueueSubmit2(queue, 1, &submitInfo, fences[frameIndex]));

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

        result = vkCheckErrors(vkQueuePresentKHR(queue, &presentInfo));
        if (result == VK_ERROR_OUT_OF_DATE_KHR)
        {
            updateSwapchain = true;
        }
        else if (result != VK_SUCCESS)
        {
            Log::Error("VULKAN", "failed to queue present");
            return -1;
        }
    }

    // -------------------------------------------------- CLEANUP -------------------------------------------------- // 

    // Wait until the device is idle.

    vkDeviceWaitIdle(device);

    // Destroy Graphics Pipeline 

    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr);

    // Destroy Shader

    vkDestroyShaderModule(device, shaderModule, nullptr);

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

    // Destroy Shader Buffers

    for (ShaderDataBuffer& shaderDataBuffer : shaderDataBuffers)
    {
        vmaDestroyBuffer(allocator, shaderDataBuffer.buffer, shaderDataBuffer.allocation);
    }

    // Destroy Texture
	
    vkDestroyImageView(device, texture.view, nullptr);
    vkDestroySampler(device, texture.sampler, nullptr);
	vmaDestroyImage(allocator, texture.image, texture.allocation);

    vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
	vkDestroyDescriptorPool(device, descriptorPool, nullptr);

    // Destroy Mesh

    vmaDestroyBuffer(allocator, meshBuffer, meshAllocation);

    // Destroy Swapchain

    for (VkSemaphore& semaphore : renderCompleteSemaphores)
    {
        vkDestroySemaphore(device, semaphore, nullptr);
    }
    vkDestroyImageView(device, depthImageView, nullptr);
    vmaDestroyImage(allocator, depthImage, depthImageAllocation);
    for (VkImageView& imageView : imageViews)
    {
        vkDestroyImageView(device, imageView, nullptr);
    }
    imageViews.clear();
    images.clear();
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

    Log::Info("MAIN", "terminated");

    return 0;
}

