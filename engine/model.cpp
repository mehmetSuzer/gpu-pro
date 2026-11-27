
#include "model.hpp"

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"

#include "log.hpp"

bool LoadOBJ(const std::string& path, Scene& sceneOut) noexcept
{
    tinyobj::attrib_t attributes;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    if (!tinyobj::LoadObj(&attributes, &shapes, &materials, nullptr, nullptr, path.c_str()))
    {
        Log::Error("TINYOBJ", "failed to load {}", path);
        return false;
    }

    if (shapes.empty())
    {
        Log::Error("TINYOBJ", "{} does not contain any shapes", path);
        return false;
    }

    Scene scene{};

    // TODO: only the first shape is loaded and vertices are not deduplicated yet.
    const uint32_t firstIndex = static_cast<uint32_t>(scene.indices.size());
    for (const tinyobj::index_t& index : shapes[0].mesh.indices)
    {
        const Vertex vertex{
            .position = {
                attributes.vertices[index.vertex_index * 3 + 0],
                attributes.vertices[index.vertex_index * 3 + 1],
                attributes.vertices[index.vertex_index * 3 + 2],
            },
            .normal = {
                attributes.normals[index.normal_index * 3 + 0],
                attributes.normals[index.normal_index * 3 + 1],
                attributes.normals[index.normal_index * 3 + 2],
            },
            .tangent = { 1.0f, 0.0f, 0.0f }, // TODO: tangent vectors are needed for high visual quality
            .colour = { 0.0f, 0.0f, 0.0f },  // TODO: maybe unnecessary
            .texCoord = {
                       attributes.texcoords[index.texcoord_index * 2 + 0],
                1.0f - attributes.texcoords[index.texcoord_index * 2 + 1], // OBJ has v pointing up, Vulkan has it pointing down.
            },
        };
        scene.vertices.push_back(vertex);
        scene.indices.push_back(static_cast<uint32_t>(scene.indices.size()));
    }

    scene.meshes.push_back(Mesh{
        .firstIndex = firstIndex,
        .indexCount = static_cast<uint32_t>(scene.indices.size()) - firstIndex,
        .materialIndex = 0,
    });
    scene.materials.push_back(Material{});

    Log::Info("TINYOBJ", "loaded {} ({} vertices, {} indices, {} meshes)", path, scene.vertices.size(), scene.indices.size(), scene.meshes.size());

    sceneOut = std::move(scene);
    return true;
}
