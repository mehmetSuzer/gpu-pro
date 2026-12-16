#include "debug_menu.hpp"

#include <algorithm>
#include <cstdio>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include "log.hpp"

DebugMenu::~DebugMenu()
{
    Shutdown();
}

bool DebugMenu::Initialize(GLFWwindow* window, VkInstance instanceHandle, VkPhysicalDevice physicalDeviceHandle,
    VkDevice deviceHandle, uint32_t queueFamilyIndex, VkQueue queueHandle, VkFormat swapchainFormat,
    uint32_t swapchainMinImageCount, uint32_t swapchainImageCount)
{
    IMGUI_CHECKVERSION();
    context = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.SetAppAcceptingEvents(false);
    glfwInitialized = ImGui_ImplGlfw_InitForVulkan(window, true);
    if (!glfwInitialized)
        return false;

    instance = instanceHandle;
    physicalDevice = physicalDeviceHandle;
    device = deviceHandle;
    queue = queueHandle;
    queueFamily = queueFamilyIndex;
    return UpdateSwapchain(swapchainFormat, swapchainMinImageCount, swapchainImageCount);
}

bool DebugMenu::InitializeRenderer()
{
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_4;
    info.Instance = instance;
    info.PhysicalDevice = physicalDevice;
    info.Device = device;
    info.QueueFamily = queueFamily;
    info.Queue = queue;
    info.MinImageCount = minImageCount;
    info.ImageCount = imageCount;
    info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE;
    info.UseDynamicRendering = true;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &colorFormat,
    };
    info.CheckVkResultFn = [](VkResult result) {
        if (result != VK_SUCCESS)
            Log::Error("IMGUI", "Vulkan backend failed ({})", static_cast<int>(result));
    };
    return ImGui_ImplVulkan_Init(&info);
}

bool DebugMenu::UpdateSwapchain(VkFormat swapchainFormat, uint32_t swapchainMinImageCount, uint32_t swapchainImageCount)
{
    swapchainMinImageCount = std::max(swapchainMinImageCount, 2u);
    if (swapchainImageCount < swapchainMinImageCount)
    {
        Log::Error("IMGUI", "Vulkan backend needs at least {} swapchain images, got {}",
            swapchainMinImageCount, swapchainImageCount);
        return false;
    }

    if (vulkanInitialized && colorFormat == swapchainFormat && imageCount == swapchainImageCount)
    {
        if (minImageCount != swapchainMinImageCount)
            ImGui_ImplVulkan_SetMinImageCount(swapchainMinImageCount);
        minImageCount = swapchainMinImageCount;
        return true;
    }

    if (vulkanInitialized)
        ImGui_ImplVulkan_Shutdown();

    colorFormat = swapchainFormat;
    minImageCount = swapchainMinImageCount;
    imageCount = swapchainImageCount;
    vulkanInitialized = InitializeRenderer();
    return vulkanInitialized;
}

void DebugMenu::SetOpen(bool open)
{
    ImGuiIO& io = ImGui::GetIO();
    if (!open)
    {
        io.ClearEventsQueue();
        io.ClearInputKeys();
        io.ClearInputMouse();
    }
    io.SetAppAcceptingEvents(open);
}

void DebugMenu::BeginFrame(VkExtent2D extent)
{
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();

    ImGuiIO& io = ImGui::GetIO();
    if (io.DisplaySize.x > 0.0f && io.DisplaySize.y > 0.0f)
    {
        io.DisplayFramebufferScale = {
            static_cast<float>(extent.width) / io.DisplaySize.x,
            static_cast<float>(extent.height) / io.DisplaySize.y,
        };
    }
    ImGui::NewFrame();
}

void DebugMenu::DrawFps(double fps)
{
    const auto* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos({viewport->WorkPos.x + viewport->WorkSize.x - 12.0f, viewport->WorkPos.y + 12.0f},
        ImGuiCond_Always, {1.0f, 0.0f});
    ImGui::SetNextWindowBgAlpha(0.82f);
    constexpr ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoFocusOnAppearing |
        ImGuiWindowFlags_NoNav;
    if (ImGui::Begin("##FrameRate", nullptr, flags))
    {
        if (fps > 0.0)
            ImGui::TextColored({0.52f, 0.94f, 0.72f, 1.0f}, "%.1f FPS", fps);
        else
            ImGui::TextDisabled("-- FPS");
    }
    ImGui::End();
}

void DebugMenuControls::NormalizeComparison(bool software, bool hardware)
{
    if (!compare) return;
    if (other == renderer || (IsCompute(other) && !software) || (other == Renderer::Hardware && !hardware))
    {
        if (software && renderer != Renderer::Software) other = Renderer::Software;
        else if (hardware && renderer != Renderer::Hardware) other = Renderer::Hardware;
        else other = Renderer::Raster;
    }
    compare = other != renderer;
}

void DebugMenu::DrawComparison(const DebugMenuControls& controls, VkExtent2D panel, VkExtent2D trace,
    std::optional<double> left, std::optional<double> right, double fps)
{
    auto* draw = ImGui::GetBackgroundDrawList();
    const auto size = ImGui::GetIO().DisplaySize;
    const float half = size.x * 0.5f;
    const float line = ImGui::GetTextLineHeightWithSpacing();
    draw->AddLine({half, 0}, {half, size.y}, IM_COL32(235, 239, 248, 180));
    for (int i = 0; i < 2; ++i)
    {
        const auto mode = i ? controls.other : controls.renderer;
        const auto ms = i ? right : left;
        const auto resolution = mode == Renderer::Raster ? panel : trace;
        const float x = i * half;
        draw->PushClipRect({x, 0}, {x + half, size.y});
        draw->AddRectFilled({x + 8, 8}, {x + half - 8, 24 + 2 * line}, IM_COL32(14, 20, 32, 225), 5);
        char label[128];
        std::snprintf(label, sizeof(label), "%s   %u x %u", rendererNames[int(mode)], resolution.width, resolution.height);
        draw->AddText({x + 18, 16}, IM_COL32_WHITE, label);
        if (ms && *ms > 0)
            std::snprintf(label, sizeof(label), "%.3f ms GPU   |   %.0f FPS (GPU estimate)", *ms, 1000.0 / *ms);
        else
            std::snprintf(label, sizeof(label), "GPU timing unavailable");
        draw->AddText({x + 18, 16 + line}, IM_COL32(133, 239, 184, 255), label);
        draw->PopClipRect();
    }
    if (controls.showFps && fps > 0)
    {
        char label[96];
        std::snprintf(label, sizeof(label), "Combined   %.2f ms/frame   |   %.1f FPS", 1000.0 / fps, fps);
        const float x = half - ImGui::CalcTextSize(label).x * 0.5f;
        draw->AddRectFilled({x - 10, size.y - line - 24}, {size.x - x + 10, size.y - 8}, IM_COL32(14, 20, 32, 225), 5);
        draw->AddText({x, size.y - line - 16}, IM_COL32_WHITE, label);
    }
}

ComparisonInput DebugMenu::ReadComparisonInput() const
{
    const auto& io = ImGui::GetIO();
    ComparisonInput input{};
    // Keyboard navigation can focus an idle panel. Only give widgets exclusive
    // input while editing, interacting or navigating an open popup.
    if (ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) || ImGui::IsAnyItemActive() || io.WantTextInput)
        return input;

    input.keyboard = true;
    input.switchCamera = ImGui::IsKeyPressed(ImGuiKey_V, false);
    input.jump = !io.NavVisible && ImGui::IsKeyPressed(ImGuiKey_Space, false);
    if (!io.WantCaptureMouse && ImGui::IsMousePosValid())
    {
        input.focusViewport = ImGui::IsMouseClicked(ImGuiMouseButton_Left);
        input.scroll = io.MouseWheel;
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Right, 0.0f))
            input.look = {io.MouseDelta.x, io.MouseDelta.y};
    }
    return input;
}

bool DebugMenu::Build(const DebugMenuInfo& info, DebugMenuControls& controls)
{
    const auto showTiming = [](const char* label, std::optional<double> milliseconds) {
        if (milliseconds)
            ImGui::Text("%s %.3f ms", label, *milliseconds);
        else
            ImGui::TextDisabled("%s N/A", label);
    };

    bool resetCamera = false;
    ImGui::SetNextWindowSize(ImVec2(410.0f, 0.0f), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("GPU-PRO"))
    {
        const auto selectMode = [&](const char* label, Renderer& selected, Renderer alternate) {
            if (!ImGui::BeginCombo(label, rendererNames[int(selected)])) return;
            for (Renderer mode : {Renderer::Raster, Renderer::Software, Renderer::Hardware, Renderer::Brute})
            {
                ImGui::BeginDisabled((IsCompute(mode) && !info.softwareAvailable) ||
                    (mode == Renderer::Hardware && !info.hardwareAvailable) || (controls.compare && mode == alternate));
                if (ImGui::Selectable(rendererNames[int(mode)], mode == selected))
                    selected = mode;
                ImGui::EndDisabled();
            }
            ImGui::EndCombo();
        };
        ImGui::Checkbox("Side by side (C)", &controls.compare);
        controls.NormalizeComparison(info.softwareAvailable, info.hardwareAvailable);
        selectMode(controls.compare ? "Left" : "Renderer", controls.renderer, controls.other);
        if (controls.compare)
        {
            selectMode("Right", controls.other, controls.renderer);
            if (ImGui::Button("Swap sides")) std::swap(controls.renderer, controls.other);
            ImGui::TextDisabled("WASD move  |  Right-drag to look  |  Scroll to zoom");
            ImGui::TextDisabled("Click either view for full mouse look");
        }
        if (controls.Uses(Renderer::Brute))
            ImGui::TextWrapped("All triangles per ray. Large workloads reduce resolution for both ray tracers.");
        if (!info.softwareAvailable)
            ImGui::TextDisabled("Software RT unavailable");
        if (!info.hardwareAvailable)
            ImGui::TextDisabled("Hardware RT unavailable");
        if (controls.compare || controls.renderer != Renderer::Raster)
            ImGui::Checkbox("Shadows", &controls.shadows);
        ImGui::Checkbox("Show FPS", &controls.showFps);
        ImGui::TextUnformatted(info.gpuName);
        ImGui::Text("%u x %u  |  %.2f ms/frame", info.extent.width, info.extent.height, info.frameMilliseconds);

        showTiming(controls.renderer == Renderer::Raster ? "Raster GPU time" : "Trace GPU time", info.gpuMilliseconds);
        ImGui::SeparatorText("Walkthroughs");
        for (const auto& preset : walkPresets)
        {
            if (&preset != walkPresets) ImGui::SameLine();
            if (ImGui::Button(preset.title))
            {
                std::snprintf(controls.path.data(), controls.path.size(), "%s", preset.path);
                controls.pendingWalk = &preset;
                controls.loadRequested = true;
            }
        }
        if (controls.walk)
        {
            if (!controls.compare && controls.renderer == Renderer::Raster)
                ImGui::TextDisabled("Select a ray tracer to see the avatar and reflections.");
            else
            {
                if (ImGui::RadioButton("First person", !controls.thirdPerson)) controls.thirdPerson = false;
                ImGui::SameLine();
                if (ImGui::RadioButton("Third person", controls.thirdPerson)) controls.thirdPerson = true;
                ImGui::Checkbox("Reflections", &controls.reflections);
                ImGui::SameLine();
                ImGui::Checkbox("Mirror", &controls.mirror);
                ImGui::SameLine();
                ImGui::Checkbox("Puddles", &controls.puddles);
            }
            ImGui::TextDisabled("WASD move  |  Mouse look  |  V switch camera");
            ImGui::TextDisabled("Shift rise  |  Ctrl descend  |  Space jump");
        }
        ImGui::SeparatorText("Scene");
        if (!controls.walk) ImGui::TextWrapped("%s", info.scene);
        ImGui::SetNextItemWidth(-65.0f);
        const bool entered = ImGui::InputTextWithHint("##scene", "OBJ, glTF or GLB path", controls.path.data(),
            controls.path.size(), ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        if ((ImGui::Button("Load") || entered) && controls.path[0])
            controls.loadRequested = true;
        if (info.loadError[0])
            ImGui::TextColored(ImVec4(1, 0.55f, 0.35f, 1), "%s", info.loadError);
        ImGui::Text("Meshes %u  |  Materials %u  |  Textures %u", info.meshes, info.materials, info.textures);
        const auto* stats = controls.Uses(Renderer::Hardware) ? info.rayTracing : nullptr;
        ImGui::Text("Triangles %u  |  Instances %u", info.triangleCount, stats ? stats->instanceCount : 1u);
        if (!controls.walk)
            ImGui::Checkbox("Rotate and move model", &controls.animate);
        ImGui::DragFloat3("Light position", &controls.lightPosition.x, 0.1f);
        resetCamera = ImGui::Button("Reset camera");

        ImGui::SeparatorText("Acceleration structures");
        if (controls.compare || controls.renderer != Renderer::Raster)
            ImGui::Text("Ray dispatch %u x %u  |  Masked triangles %u",
                info.traceExtent.width, info.traceExtent.height, info.triangleCount - info.opaqueTriangles);
        if (controls.Uses(Renderer::Software))
            ImGui::Text("BVH nodes %u", info.bvhNodes);
        if (stats)
        {
            ImGui::Text("BLAS %u (%llu bytes)", stats->blasCount, static_cast<unsigned long long>(stats->blasBytes));
            ImGui::Text("TLAS %u (%llu bytes)", stats->tlasCount, static_cast<unsigned long long>(stats->tlasBytes));
            ImGui::Text("Peak build scratch %llu bytes", static_cast<unsigned long long>(stats->peakScratchBytes));
            showTiming("BLAS build", stats->blasBuildMilliseconds);
            showTiming("TLAS build", stats->tlasBuildMilliseconds);
        }
        else if (!controls.compare && controls.renderer == Renderer::Raster)
        {
            ImGui::TextDisabled("Select a ray tracing renderer for details");
        }
        ImGui::TextDisabled("F1 or Esc to close  |  R toggles software RT");
    }
    ImGui::End();
    return resetCamera;
}

void DebugMenu::Record(VkCommandBuffer commandBuffer, VkImage image, VkImageView view, VkExtent2D extent)
{
    ImGui::Render();
    ImDrawData* draws = ImGui::GetDrawData();
    if (draws->CmdListsCount == 0)
        return;

    // Upload pending atlas updates before entering dynamic rendering.
    auto* textures = draws->Textures;
    if (textures)
    {
        for (ImTextureData* texture : *textures)
            if (texture->Status != ImTextureStatus_OK)
                ImGui_ImplVulkan_UpdateTexture(texture);
    }
    draws->Textures = nullptr;

    const VkImageMemoryBarrier2 sceneToMenu{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &sceneToMenu,
    };
    vkCmdPipelineBarrier2(commandBuffer, &dependency);

    const VkRenderingAttachmentInfo colorAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = view,
        .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
    };
    const VkRenderingInfo rendering{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {.extent = extent},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &colorAttachment,
    };
    vkCmdBeginRendering(commandBuffer, &rendering);
    ImGui_ImplVulkan_RenderDrawData(draws, commandBuffer);
    vkCmdEndRendering(commandBuffer);
    draws->Textures = textures;
}

void DebugMenu::Shutdown()
{
    if (!context)
        return;

    if (vulkanInitialized)
        ImGui_ImplVulkan_Shutdown();
    if (glfwInitialized)
        ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext(context);
    context = nullptr;
    glfwInitialized = false;
    vulkanInitialized = false;
}
