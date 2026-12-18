
#include "gpu_scene.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <string>
#include <utility>

#include "error.hpp"
#include "log.hpp"

namespace
{
    // Loads every texture a scene references once and maps (path, colour space) to a texture index.
    class TextureLoader
    {
    public:
        TextureLoader(const UploadContext& context, std::vector<Image>& textures) noexcept : m_context(context), m_textures(textures) {}

        // Returns the index of the texture at `path`, or `fallbackIndex` if there is no texture or it cannot be loaded.
        uint32_t GetIndex(const std::string& path, bool isSRGB, uint32_t fallbackIndex) noexcept
        {
            if (path.empty())
            {
                return fallbackIndex;
            }

            const std::pair<std::string, bool> key{ path, isSRGB };
            if (const auto found = m_indices.find(key); found != m_indices.end())
            {
                return found->second;
            }

            Image texture{};
            uint32_t index = fallbackIndex;
            if (Image::CreateTextureFromFile(m_context, path, isSRGB, texture))
            {
                index = static_cast<uint32_t>(m_textures.size());
                m_textures.push_back(std::move(texture));
            }
            else
            {
                Log::Warning("TEXTURE", "failed to load {}, using a fallback texture", path);
            }

            m_indices.emplace(key, index);
            return index;
        }

    private:
        const UploadContext& m_context;
        std::vector<Image>& m_textures;
        std::map<std::pair<std::string, bool>, uint32_t> m_indices{};
    };

    GpuMaterial ConvertMaterial(const Material& material, TextureLoader& textureLoader) noexcept
    {
        // Colour data is stored in sRGB, while normals, metallic and roughness are linear values.
        return GpuMaterial{
            .baseColour = material.baseColour,
            .emissive = material.emissive,
            .metallic = material.metallic,
            .roughness = material.roughness,
            .alphaCutoff = material.alphaCutoff,
            .alphaMode = static_cast<uint32_t>(material.alphaMode),
            .isDoubleSided = material.isDoubleSided ? 1u : 0u,
            .baseColourTexture = textureLoader.GetIndex(material.baseColourTexturePath, true, whiteTextureIndex),
            .metallicRoughnessTexture = textureLoader.GetIndex(material.metallicRoughnessTexturePath, false, whiteTextureIndex),
            .normalTexture = textureLoader.GetIndex(material.normalTexturePath, false, flatNormalTextureIndex),
            .emissiveTexture = textureLoader.GetIndex(material.emissiveTexturePath, true, whiteTextureIndex),
        };
    }
}

bool UploadScene(const UploadContext& context, Scene& scene, GpuScene& gpuSceneOut) noexcept
{
    if (scene.vertices.empty() || scene.indices.empty() || scene.indices.size() % 3 ||
        scene.vertices.size() > UINT32_MAX || scene.indices.size() > UINT32_MAX ||
        std::ranges::any_of(scene.indices, [&](uint32_t i) { return i >= scene.vertices.size(); }) ||
        std::ranges::any_of(scene.vertices, [](const Vertex& v) {
            return !std::isfinite(v.position.x) || !std::isfinite(v.position.y) || !std::isfinite(v.position.z);
        }))
    {
        Log::Error("SCENE", "invalid or empty triangle scene");
        return false;
    }

    const auto startTime = std::chrono::steady_clock::now();
    GpuScene gpuScene{};

    // A single BLAS can describe opaque and masked triangles separately. Preserve
    // mesh draw order and change only the packed index ranges when needed.
    uint32_t opaqueIndices = 0;
    size_t nextIndex = 0;
    bool sequential = true;
    const auto masked = [&](const Mesh& mesh) {
        return !scene.materials.empty() && scene.materials[mesh.materialIndex].alphaMode == AlphaMode::Mask;
    };
    for (const auto& mesh : scene.meshes)
    {
        if (mesh.indexCount % 3 ||
            mesh.materialIndex >= std::max<size_t>(1, scene.materials.size()) ||
            nextIndex + mesh.indexCount > scene.indices.size())
            return false;
        sequential &= mesh.firstIndex == nextIndex;
        if (!masked(mesh))
            opaqueIndices += mesh.indexCount;
        nextIndex += mesh.indexCount;
    }
    if (nextIndex != scene.indices.size())
        return false;
    // Also accept a previously packed scene when re-uploading to another device.
    uint32_t nextOpaque = 0, nextMasked = opaqueIndices;
    bool alreadyPacked = true;
    for (const auto& mesh : scene.meshes)
    {
        auto& next = masked(mesh) ? nextMasked : nextOpaque;
        alreadyPacked &= mesh.firstIndex == next;
        next += mesh.indexCount;
    }
    if (!alreadyPacked)
    {
        if (!sequential)
            return false;
        std::vector<uint32_t> packed(scene.indices.size());
        uint32_t opaqueStart = 0, maskedStart = opaqueIndices;
        for (auto& mesh : scene.meshes)
        {
            auto& start = masked(mesh) ? maskedStart : opaqueStart;
            std::copy_n(scene.indices.begin() + mesh.firstIndex, mesh.indexCount, packed.begin() + start);
            mesh.firstIndex = start;
            start += mesh.indexCount;
        }
        scene.indices.swap(packed);
    }
    gpuScene.opaqueTriangleCount = opaqueIndices / 3;
    gpuScene.boundsMin = gpuScene.boundsMax = scene.vertices.front().position;
    for (const auto& vertex : scene.vertices)
    {
        gpuScene.boundsMin = glm::min(gpuScene.boundsMin, vertex.position);
        gpuScene.boundsMax = glm::max(gpuScene.boundsMax, vertex.position);
    }

    // ---------------------------------------- GEOMETRY ---------------------------------------- //

    // Usable by the rasteriser (vertex/index buffer), by compute shaders through the device address (storage buffer)
    // and as input for building ray tracing acceleration structures.
    const VkBufferUsageFlags geometryUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        (context.hardwareTracing ? VkBufferUsageFlags{VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR} : 0u);

    bool isSuccessful =
        Buffer::CreateDeviceLocal(context, scene.vertices.data(), sizeof(Vertex) * scene.vertices.size(), geometryUsage | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, gpuScene.vertexBuffer) &&
        Buffer::CreateDeviceLocal(context, scene.indices.data(), sizeof(uint32_t) * scene.indices.size(), geometryUsage | VK_BUFFER_USAGE_INDEX_BUFFER_BIT, gpuScene.indexBuffer);

    gpuScene.vertexCount = static_cast<uint32_t>(scene.vertices.size());
    gpuScene.indexCount = static_cast<uint32_t>(scene.indices.size());
    gpuScene.meshes = scene.meshes;

    // ---------------------------------------- TEXTURES ---------------------------------------- //

    const uint8_t whitePixel[4] = { 255, 255, 255, 255 };
    const uint8_t flatNormalPixel[4] = { 128, 128, 255, 255 }; // tangent-space normal (0, 0, 1)
    gpuScene.textures.resize(2);
    isSuccessful = isSuccessful &&
        Image::CreateTextureFromPixels(context, whitePixel, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, gpuScene.textures[whiteTextureIndex]) &&
        Image::CreateTextureFromPixels(context, flatNormalPixel, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, gpuScene.textures[flatNormalTextureIndex]);

    // ---------------------------------------- MATERIALS ---------------------------------------- //

    std::vector<GpuMaterial> materials{};
    TextureLoader textureLoader(context, gpuScene.textures);

    for (const Material& material : scene.materials)
    {
        if (!isSuccessful)
        {
            break;
        }
        materials.push_back(ConvertMaterial(material, textureLoader));
    }
    if (materials.empty())
    {
        materials.push_back(ConvertMaterial(Material{}, textureLoader));
    }

    gpuScene.materialCount = static_cast<uint32_t>(materials.size());
    isSuccessful = isSuccessful &&
        Buffer::CreateDeviceLocal(context, materials.data(), sizeof(GpuMaterial) * materials.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, gpuScene.materialBuffer);

    // Both ray backends address the same packed data (shaders/scene.slangh).
    std::vector<uint32_t> triangleMaterials(scene.indices.size() / 3);
    for (const auto& mesh : scene.meshes)
    {
        std::fill_n(triangleMaterials.begin() + mesh.firstIndex / 3, mesh.indexCount / 3, mesh.materialIndex);
    }
    isSuccessful = isSuccessful && Buffer::CreateDeviceLocal(context, triangleMaterials.data(),
        triangleMaterials.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, gpuScene.triangleMaterialBuffer);
    struct SceneData
    {
        VkDeviceAddress vertices, indices, materials, triangleMaterials;
        uint32_t triangleCount;
        uint32_t padding[3];
    };
    static_assert(offsetof(SceneData, triangleCount) == 32);
    const SceneData data{gpuScene.vertexBuffer.GetDeviceAddress(), gpuScene.indexBuffer.GetDeviceAddress(),
        gpuScene.materialBuffer.GetDeviceAddress(), gpuScene.triangleMaterialBuffer.GetDeviceAddress(),
        gpuScene.indexCount / 3, {}};
    isSuccessful = isSuccessful && Buffer::CreateDeviceLocal(context, &data, sizeof(data),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, gpuScene.sceneDataBuffer);

    // ---------------------------------------- SAMPLER ---------------------------------------- //

    VkPhysicalDeviceProperties2 physicalDeviceProperties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    };
    vkGetPhysicalDeviceProperties2(context.physicalDevice, &physicalDeviceProperties);

    const VkSamplerCreateInfo samplerCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .anisotropyEnable = VK_TRUE,
        .maxAnisotropy = std::min(8.0f, physicalDeviceProperties.properties.limits.maxSamplerAnisotropy),
        .maxLod = VK_LOD_CLAMP_NONE,
    };
    isSuccessful = isSuccessful && (vkCheckErrors(vkCreateSampler(context.device, &samplerCreateInfo, nullptr, &gpuScene.sampler)) == VK_SUCCESS);

    if (!isSuccessful)
    {
        Log::Error("SCENE", "failed to upload the scene to the GPU");
        DestroyScene(context, gpuScene);
        return false;
    }

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
    const VkDeviceSize geometryBytes = gpuScene.vertexBuffer.GetSize() + gpuScene.indexBuffer.GetSize();
    Log::Info("SCENE", "uploaded {} vertices, {} triangles, {} materials, {} textures ({:.1f} MiB geometry) in {:.2f} s",
        gpuScene.vertexCount, gpuScene.indexCount / 3, gpuScene.materialCount, gpuScene.textures.size(), static_cast<double>(geometryBytes) / (1024.0 * 1024.0), seconds);

    gpuSceneOut = std::move(gpuScene);
    return true;
}

void DestroyScene(const UploadContext& context, GpuScene& gpuScene) noexcept
{
    if (gpuScene.sampler != VK_NULL_HANDLE)
    {
        vkDestroySampler(context.device, gpuScene.sampler, nullptr);
    }
    // Buffers and images release their memory when they are reset.
    gpuScene = GpuScene{};
}
