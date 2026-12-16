#pragma once

#include <optional>
#include "software_rt.hpp"
#include "walk.hpp"
#include "ray_tracing.hpp"

enum class Renderer { Raster, Software, Hardware, Brute };

inline bool IsCompute(Renderer mode) { return mode == Renderer::Software || mode == Renderer::Brute; }

inline constexpr const char* rendererNames[]{"Rasterization", "Compute RT (BVH)", "Hardware RT", "Dumb software RT (brute force)"};

// Map a destination panel to the active region of a full-size trace target.
struct PresentPush
{
    glm::vec2 origin;
    glm::vec2 scale;
};

struct RasterPush
{
    VkDeviceAddress shaderData;
    VkDeviceAddress materials;
    uint32_t materialIndex;
    uint32_t padding;
};
static_assert(sizeof(RasterPush) == 24);

// A replacement owns its resources independently until it is ready to be displayed.
class RenderScene
{
public:
    explicit RenderScene(const UploadContext& upload) : context(upload) {}
    ~RenderScene();
    RenderScene(const RenderScene&) = delete;
    RenderScene& operator=(const RenderScene&) = delete;

    bool Initialize(const std::string& path, VkExtent2D extent, VkFormat colorFormat, VkFormat depthFormat,
        uint32_t family, VkCommandBuffer commands, uint32_t frameCount, const glm::mat4& model, const WalkPreset* walk);
    bool Resize(VkExtent2D extent);
    // Read a slot only after its previous submission fence has signaled.
    std::optional<double> ReadTime(uint32_t slot, Renderer renderer) const;
    void InvalidateTimings()
    {
        for (auto& mode : measured) mode.reset();
    }
    void BeginTiming(VkCommandBuffer commands, uint32_t slot, Renderer renderer, bool measure);
    void EndTiming(VkCommandBuffer commands, uint32_t slot) const;
    VkRect2D ProjectBounds(const glm::mat4& viewProjection, VkExtent2D extent) const;
    void Draw(VkCommandBuffer commands, Renderer renderer, uint32_t slot, VkDeviceAddress shaderData, const PresentPush& mapping) const;

    VkExtent2D lastTraceExtent{};
    WalkMap walkMap;
    GpuScene gpu;
    SoftwareRT software;
    std::optional<RayTracing> hardware;

private:
    bool CreateTextures();
    bool CreateGraphicsPipeline(bool fullscreen, VkFormat colorFormat, VkFormat depthFormat,
        VkPipelineLayout layout, VkPipeline& pipeline);

    glm::vec4 worldCorners[8]{};
    VkQueryPool timings = VK_NULL_HANDLE;
    float timestampPeriod = 0;
    uint64_t timestampMask = 0;
    std::vector<std::optional<Renderer>> measured;
    UploadContext context;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout rasterLayout = VK_NULL_HANDLE;
    VkPipelineLayout presentLayout = VK_NULL_HANDLE;
    VkPipeline rasterPipeline = VK_NULL_HANDLE;
    VkPipeline presentPipeline = VK_NULL_HANDLE;
};
