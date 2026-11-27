
#include "model.hpp"

#include <filesystem>
#include <unordered_map>

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"

#include "log.hpp"

namespace
{
    // Identifies a unique OBJ vertex: OBJ indexes positions, normals and texture coordinates separately,
    // so two corners are the same vertex only if all three indices match.
    struct ObjVertexKey
    {
        int positionIndex;
        int normalIndex;
        int texCoordIndex;

        bool operator==(const ObjVertexKey&) const noexcept = default;
    };

    struct ObjVertexKeyHash
    {
        size_t operator()(const ObjVertexKey& key) const noexcept
        {
            size_t hash = std::hash<int>{}(key.positionIndex);
            hash ^= std::hash<int>{}(key.normalIndex)   + 0x9e3779b9 + (hash << 6) + (hash >> 2);
            hash ^= std::hash<int>{}(key.texCoordIndex) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
            return hash;
        }
    };

    Vertex MakeVertex(const tinyobj::attrib_t& attributes, const tinyobj::index_t& index, const glm::vec3& faceNormal, const glm::vec3& colour) noexcept
    {
        Vertex vertex{
            .position = {
                attributes.vertices[3 * index.vertex_index + 0],
                attributes.vertices[3 * index.vertex_index + 1],
                attributes.vertices[3 * index.vertex_index + 2],
            },
            .normal = faceNormal,
            .tangent = { 1.0f, 0.0f, 0.0f }, // TODO: tangent vectors are needed for normal mapping
            .colour = colour,
            .texCoord = { 0.0f, 0.0f },
        };

        if (index.normal_index >= 0)
        {
            vertex.normal = {
                attributes.normals[3 * index.normal_index + 0],
                attributes.normals[3 * index.normal_index + 1],
                attributes.normals[3 * index.normal_index + 2],
            };
        }

        if (index.texcoord_index >= 0)
        {
            vertex.texCoord = {
                       attributes.texcoords[2 * index.texcoord_index + 0],
                1.0f - attributes.texcoords[2 * index.texcoord_index + 1], // OBJ has v pointing up, Vulkan has it pointing down.
            };
        }

        return vertex;
    }

    glm::vec3 GetPosition(const tinyobj::attrib_t& attributes, const tinyobj::index_t& index) noexcept
    {
        return {
            attributes.vertices[3 * index.vertex_index + 0],
            attributes.vertices[3 * index.vertex_index + 1],
            attributes.vertices[3 * index.vertex_index + 2],
        };
    }
}

bool LoadOBJ(const std::string& path, Scene& sceneOut) noexcept
{
    const std::filesystem::path objDirectory = std::filesystem::path(path).parent_path();
    // tinyobj expects the base directory to end with a separator.
    const std::string materialDirectory = objDirectory.empty() ? std::string{} : (objDirectory.string() + "/");

    tinyobj::attrib_t attributes;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> objMaterials;
    std::string warning;
    std::string error;

    const bool isLoaded = tinyobj::LoadObj(&attributes, &shapes, &objMaterials, &warning, &error, path.c_str(), materialDirectory.c_str(), true);

    // tinyobj terminates its messages with a newline, which the logger already adds.
    while (!warning.empty() && warning.back() == '\n') { warning.pop_back(); }
    while (!error.empty() && error.back() == '\n')     { error.pop_back();   }

    if (!warning.empty()) { Log::Warning("TINYOBJ", "{}", warning); }
    if (!error.empty())   { Log::Error("TINYOBJ", "{}", error);     }

    if (!isLoaded)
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

    // ---------------------------------------- MATERIALS ---------------------------------------- //

    for (const tinyobj::material_t& objMaterial : objMaterials)
    {
        Material material{
            .baseColour = { objMaterial.diffuse[0], objMaterial.diffuse[1], objMaterial.diffuse[2] },
        };
        if (!objMaterial.diffuse_texname.empty())
        {
            material.baseColourTexturePath = (objDirectory / objMaterial.diffuse_texname).string();
        }
        scene.materials.push_back(material);
    }

    // Faces without a material (material id -1) use a default material appended at the end.
    const uint32_t defaultMaterialIndex = static_cast<uint32_t>(scene.materials.size());
    bool isDefaultMaterialUsed = false;

    // ---------------------------------------- GEOMETRY ---------------------------------------- //

    // Faces are grouped by material so that each material becomes one mesh (one draw / one BLAS geometry).
    std::vector<std::vector<uint32_t>> indicesPerMaterial(static_cast<size_t>(defaultMaterialIndex) + 1);
    std::unordered_map<ObjVertexKey, uint32_t, ObjVertexKeyHash> vertexLookup;

    size_t skippedFaceCount = 0;

    for (const tinyobj::shape_t& shape : shapes)
    {
        const tinyobj::mesh_t& mesh = shape.mesh;

        // The file was loaded with triangulation enabled, so every face should have three corners.
        size_t indexOffset = 0;
        for (size_t face = 0; face < mesh.num_face_vertices.size(); ++face)
        {
            const size_t cornerCount = mesh.num_face_vertices[face];
            const size_t faceIndexOffset = indexOffset;
            indexOffset += cornerCount;

            if (cornerCount != 3)
            {
                ++skippedFaceCount;
                continue;
            }

            const int objMaterialIndex = mesh.material_ids.empty() ? -1 : mesh.material_ids[face];
            uint32_t materialIndex = defaultMaterialIndex;
            if (objMaterialIndex >= 0 && static_cast<size_t>(objMaterialIndex) < objMaterials.size())
            {
                materialIndex = static_cast<uint32_t>(objMaterialIndex);
            }
            else
            {
                isDefaultMaterialUsed = true;
            }

            const tinyobj::index_t corners[3] = {
                mesh.indices[faceIndexOffset + 0],
                mesh.indices[faceIndexOffset + 1],
                mesh.indices[faceIndexOffset + 2],
            };

            // Fallback for files without normals: use the flat face normal.
            const glm::vec3 p0 = GetPosition(attributes, corners[0]);
            const glm::vec3 p1 = GetPosition(attributes, corners[1]);
            const glm::vec3 p2 = GetPosition(attributes, corners[2]);
            const glm::vec3 crossProduct = glm::cross(p1 - p0, p2 - p0);
            const glm::vec3 faceNormal = (glm::dot(crossProduct, crossProduct) > 0.0f) ? glm::normalize(crossProduct) : glm::vec3(0.0f, 1.0f, 0.0f);

            const glm::vec3 colour = (materialIndex == defaultMaterialIndex) ? Material{}.baseColour : scene.materials[materialIndex].baseColour;

            for (const tinyobj::index_t& corner : corners)
            {
                // A corner without a normal depends on its face, so it can only be shared when normals exist.
                const ObjVertexKey key{ corner.vertex_index, corner.normal_index, corner.texcoord_index };
                const bool isShareable = (corner.normal_index >= 0);

                uint32_t vertexIndex = 0;
                const auto found = isShareable ? vertexLookup.find(key) : vertexLookup.end();
                if (found != vertexLookup.end())
                {
                    vertexIndex = found->second;
                }
                else
                {
                    vertexIndex = static_cast<uint32_t>(scene.vertices.size());
                    scene.vertices.push_back(MakeVertex(attributes, corner, faceNormal, colour));
                    if (isShareable)
                    {
                        vertexLookup.emplace(key, vertexIndex);
                    }
                }

                indicesPerMaterial[materialIndex].push_back(vertexIndex);
            }
        }
    }

    if (skippedFaceCount > 0)
    {
        Log::Warning("TINYOBJ", "skipped {} faces that are not triangles in {}", skippedFaceCount, path);
    }

    if (isDefaultMaterialUsed)
    {
        scene.materials.push_back(Material{});
    }

    // Concatenate the per-material index lists into one index buffer, one mesh per material.
    for (uint32_t materialIndex = 0; materialIndex < indicesPerMaterial.size(); ++materialIndex)
    {
        const std::vector<uint32_t>& materialIndices = indicesPerMaterial[materialIndex];
        if (materialIndices.empty())
        {
            continue;
        }

        scene.meshes.push_back(Mesh{
            .firstIndex = static_cast<uint32_t>(scene.indices.size()),
            .indexCount = static_cast<uint32_t>(materialIndices.size()),
            .materialIndex = materialIndex,
        });
        scene.indices.insert(scene.indices.end(), materialIndices.begin(), materialIndices.end());
    }

    if (scene.indices.empty())
    {
        Log::Error("TINYOBJ", "{} does not contain any triangles", path);
        return false;
    }

    Log::Info("TINYOBJ", "loaded {} ({} shapes, {} vertices, {} triangles, {} meshes, {} materials)",
        path, shapes.size(), scene.vertices.size(), scene.indices.size() / 3, scene.meshes.size(), scene.materials.size());

    sceneOut = std::move(scene);
    return true;
}
