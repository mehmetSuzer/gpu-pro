#pragma once

#include <optional>

#include <glm/vec3.hpp>
#include <vulkan/vulkan.h>

#include "frame_history.hpp"
#include "render_scene.hpp"
#include "walk.hpp"
#include <array>

struct GLFWwindow;
struct ImGuiContext;

struct DebugMenuInfo
{
    const char* scene;
    const char* loadError;
    bool softwareAvailable;
    bool hardwareAvailable;
    uint32_t bvhNodes;
    VkExtent2D traceExtent;
    uint32_t opaqueTriangles;
    uint32_t meshes;
    uint32_t materials;
    uint32_t textures;
    const char* gpuName;
    VkExtent2D extent;
    double frameMilliseconds;
    uint32_t triangleCount;
    const RayTracing::AccelerationStructureStats* rayTracing;
    std::optional<double> gpuMilliseconds;
};

struct DebugMenuControls
{
    Renderer renderer = Renderer::Raster;
    std::array<char, 1024> path{};
    bool loadRequested = false;
    glm::vec3 lightPosition{4.0f, 10.0f, 0.0f};
    bool shadows = true;
    bool compare = false;
    Renderer other = Renderer::Hardware;
    bool Uses(Renderer mode) const { return renderer == mode || (compare && other == mode); }
    void NormalizeComparison(bool software, bool hardware);
    bool animate = false;
    bool showFps = true;
    bool showGraph = false;
    const WalkPreset* walk = nullptr;
    const WalkPreset* pendingWalk = nullptr;
    bool thirdPerson = true;
    bool reflections = true;
    bool mirror = true;
    bool puddles = true;
};

// Viewport gestures while the comparison panel has a free mouse cursor.
struct ComparisonInput
{
    bool keyboard = false;
    bool jump = false;
    bool switchCamera = false;
    bool focusViewport = false;
    glm::vec2 look{};
    float scroll = 0;
};

class DebugMenu
{
public:
    DebugMenu() = default;
    ~DebugMenu();
    DebugMenu(const DebugMenu&) = delete;
    DebugMenu& operator=(const DebugMenu&) = delete;

    bool Initialize(GLFWwindow* window, VkInstance instance, VkPhysicalDevice physicalDevice,
        VkDevice device, uint32_t queueFamily, VkQueue queue, VkFormat colorFormat,
        uint32_t minImageCount, uint32_t imageCount);
    bool UpdateSwapchain(VkFormat colorFormat, uint32_t minImageCount, uint32_t imageCount);
    void SetOpen(bool open);
    void BeginFrame(VkExtent2D extent);
    void DrawFps(double fps);
    void DrawGraphs(const FrameHistory& history, const DebugMenuControls& controls,
        bool compare, VkExtent2D extent, VkExtent2D trace);
    void DrawComparison(const DebugMenuControls& controls, VkExtent2D panel, VkExtent2D trace,
        std::optional<double> left, std::optional<double> right, double fps);
    bool Build(const DebugMenuInfo& info, DebugMenuControls& controls);
    ComparisonInput ReadComparisonInput() const;
    void Record(VkCommandBuffer commandBuffer, VkImage image, VkImageView view, VkExtent2D extent);
    void Shutdown();

private:
    bool InitializeRenderer();

    ImGuiContext* context = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkFormat colorFormat = VK_FORMAT_UNDEFINED;
    uint32_t minImageCount = 0;
    uint32_t imageCount = 0;
    bool glfwInitialized = false;
    bool vulkanInitialized = false;
};
