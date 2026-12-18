
#include "model.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <unordered_map>

#include <glm/gtc/type_ptr.hpp>

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"

#define CGLTF_IMPLEMENTATION
#include "cgltf.h"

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
            .baseColour = { objMaterial.diffuse[0], objMaterial.diffuse[1], objMaterial.diffuse[2], objMaterial.dissolve },
            .metallic = objMaterial.metallic,
            // Convert the Phong shininess exponent (Ns) to a roughness value (Beckmann approximation).
            .roughness = glm::clamp(std::sqrt(2.0f / (objMaterial.shininess + 2.0f)), 0.0f, 1.0f),
            .emissive = { objMaterial.emission[0], objMaterial.emission[1], objMaterial.emission[2] },
            .alphaMode = (objMaterial.dissolve < 1.0f) ? AlphaMode::Blend : AlphaMode::Opaque,
        };
        if (!objMaterial.diffuse_texname.empty())
        {
            material.baseColourTexturePath = (objDirectory / objMaterial.diffuse_texname).string();
        }
        if (!objMaterial.normal_texname.empty() || !objMaterial.bump_texname.empty())
        {
            const std::string& normalTexture = objMaterial.normal_texname.empty() ? objMaterial.bump_texname : objMaterial.normal_texname;
            material.normalTexturePath = (objDirectory / normalTexture).string();
        }
        if (!objMaterial.emissive_texname.empty())
        {
            material.emissiveTexturePath = (objDirectory / objMaterial.emissive_texname).string();
        }
        // TODO: OBJ stores alpha-test masks in a separate texture (map_d) while glTF uses the alpha channel
        // of the base colour texture. Mark the material as alpha-tested; the mask itself is not loaded yet.
        if (!objMaterial.alpha_texname.empty())
        {
            material.alphaMode = AlphaMode::Mask;
            Log::Warning("TINYOBJ", "alpha texture {} of material {} is not supported yet", objMaterial.alpha_texname, objMaterial.name);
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

            for (const auto& corner : corners)
            {
                if (corner.vertex_index < 0 || size_t(corner.vertex_index) >= attributes.vertices.size() / 3 ||
                    (corner.normal_index >= 0 && size_t(corner.normal_index) >= attributes.normals.size() / 3) ||
                    (corner.texcoord_index >= 0 && size_t(corner.texcoord_index) >= attributes.texcoords.size() / 2))
                {
                    Log::Error("TINYOBJ", "invalid vertex reference in {}", path);
                    return false;
                }
            }

            // Fallback for files without normals: use the flat face normal.
            const glm::vec3 p0 = GetPosition(attributes, corners[0]);
            const glm::vec3 p1 = GetPosition(attributes, corners[1]);
            const glm::vec3 p2 = GetPosition(attributes, corners[2]);
            const glm::vec3 crossProduct = glm::cross(p1 - p0, p2 - p0);
            const glm::vec3 faceNormal = (glm::dot(crossProduct, crossProduct) > 0.0f) ? glm::normalize(crossProduct) : glm::vec3(0.0f, 1.0f, 0.0f);

            const glm::vec3 colour = (materialIndex == defaultMaterialIndex) ? glm::vec3(Material{}.baseColour) : glm::vec3(scene.materials[materialIndex].baseColour);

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

// ============================================================ glTF ============================================================ //

namespace
{
    const char* GetResultName(cgltf_result result) noexcept
    {
        switch (result)
        {
            case cgltf_result_success:         return "success";
            case cgltf_result_data_too_short:  return "data too short";
            case cgltf_result_unknown_format:  return "unknown format";
            case cgltf_result_invalid_json:    return "invalid JSON";
            case cgltf_result_invalid_gltf:    return "invalid glTF";
            case cgltf_result_invalid_options: return "invalid options";
            case cgltf_result_file_not_found:  return "file not found";
            case cgltf_result_io_error:        return "I/O error";
            case cgltf_result_out_of_memory:   return "out of memory";
            case cgltf_result_legacy_gltf:     return "legacy glTF 1.0";
            default:                           return "unknown error";
        }
    }

    struct GltfLoadContext
    {
        std::filesystem::path directory{};
        Scene* scene = nullptr;
        size_t skippedPrimitiveCount = 0;
    };

    // Resolves a glTF image to a file path. Images embedded in the file (data URIs or buffer views) are not supported yet.
    std::string GetTexturePath(const cgltf_texture_view& textureView, const std::filesystem::path& directory) noexcept
    {
        if (textureView.texture == nullptr || textureView.texture->image == nullptr)
        {
            return {};
        }

        const cgltf_image* image = textureView.texture->image;
        if (image->uri == nullptr || std::string_view(image->uri).starts_with("data:"))
        {
            Log::Warning("CGLTF", "embedded image {} is not supported yet", (image->name != nullptr) ? image->name : "(unnamed)");
            return {};
        }

        // URIs may contain percent-encoded characters such as %20 for spaces.
        std::string uri = image->uri;
        uri.resize(cgltf_decode_uri(uri.data()));
        return (directory / uri).string();
    }

    Material ConvertMaterial(const cgltf_material& gltfMaterial, const std::filesystem::path& directory) noexcept
    {
        Material material{
            .emissive = glm::make_vec3(gltfMaterial.emissive_factor),
            .alphaMode = 
                (gltfMaterial.alpha_mode == cgltf_alpha_mode_mask)  ? AlphaMode::Mask  :
                (gltfMaterial.alpha_mode == cgltf_alpha_mode_blend) ? AlphaMode::Blend : AlphaMode::Opaque,
            .alphaCutoff = gltfMaterial.alpha_cutoff,
            .isDoubleSided = static_cast<bool>(gltfMaterial.double_sided),
            .normalTexturePath = GetTexturePath(gltfMaterial.normal_texture, directory),
            .emissiveTexturePath = GetTexturePath(gltfMaterial.emissive_texture, directory),
        };

        if (gltfMaterial.has_emissive_strength)
        {
            material.emissive *= gltfMaterial.emissive_strength.emissive_strength;
        }

        if (gltfMaterial.has_pbr_metallic_roughness)
        {
            const cgltf_pbr_metallic_roughness& pbr = gltfMaterial.pbr_metallic_roughness;
            material.baseColour = glm::make_vec4(pbr.base_color_factor);
            material.metallic = pbr.metallic_factor;
            material.roughness = pbr.roughness_factor;
            material.baseColourTexturePath = GetTexturePath(pbr.base_color_texture, directory);
            material.metallicRoughnessTexturePath = GetTexturePath(pbr.metallic_roughness_texture, directory);
        }

        return material;
    }

    // Reads a whole accessor as floats; handles every component type, normalisation and sparse accessors.
    std::vector<float> ReadFloats(const cgltf_accessor* accessor) noexcept
    {
        std::vector<float> values(cgltf_accessor_unpack_floats(accessor, nullptr, 0));
        cgltf_accessor_unpack_floats(accessor, values.data(), values.size());
        return values;
    }

    void LoadPrimitive(const cgltf_data* data, const cgltf_primitive& primitive, const glm::mat4& worldMatrix, GltfLoadContext& context) noexcept
    {
        Scene& scene = *context.scene;

        if (primitive.type != cgltf_primitive_type_triangles || primitive.has_draco_mesh_compression)
        {
            ++context.skippedPrimitiveCount;
            return;
        }

        const cgltf_accessor* positionAccessor = nullptr;
        const cgltf_accessor* normalAccessor = nullptr;
        const cgltf_accessor* tangentAccessor = nullptr;
        const cgltf_accessor* texCoordAccessor = nullptr;

        for (size_t i = 0; i < primitive.attributes_count; ++i)
        {
            const cgltf_attribute& attribute = primitive.attributes[i];
            switch (attribute.type)
            {
                case cgltf_attribute_type_position: positionAccessor = attribute.data; break;
                case cgltf_attribute_type_normal:   normalAccessor = attribute.data;   break;
                case cgltf_attribute_type_tangent:  tangentAccessor = attribute.data;  break;
                case cgltf_attribute_type_texcoord: if (attribute.index == 0) { texCoordAccessor = attribute.data; } break;
                default: break;
            }
        }

        if (positionAccessor == nullptr || positionAccessor->count == 0 || positionAccessor->type != cgltf_type_vec3 ||
            (normalAccessor && normalAccessor->type != cgltf_type_vec3) ||
            (tangentAccessor && tangentAccessor->type != cgltf_type_vec4) ||
            (texCoordAccessor && texCoordAccessor->type != cgltf_type_vec2) ||
            glm::determinant(glm::mat3(worldMatrix)) == 0.0f)
        {
            ++context.skippedPrimitiveCount;
            return;
        }

        const size_t vertexCount = positionAccessor->count;
        const std::vector<float> positions = ReadFloats(positionAccessor);
        const std::vector<float> normals = (normalAccessor != nullptr && normalAccessor->count == vertexCount) ? ReadFloats(normalAccessor) : std::vector<float>{};
        const std::vector<float> tangents = (tangentAccessor != nullptr && tangentAccessor->count == vertexCount) ? ReadFloats(tangentAccessor) : std::vector<float>{};
        const std::vector<float> texCoords = (texCoordAccessor != nullptr && texCoordAccessor->count == vertexCount) ? ReadFloats(texCoordAccessor) : std::vector<float>{};

        // Primitives without an index buffer draw their vertices in order.
        std::vector<uint32_t> localIndices(primitive.indices != nullptr ? primitive.indices->count : vertexCount);
        for (size_t i = 0; i < localIndices.size(); ++i)
        {
            localIndices[i] = (primitive.indices != nullptr) ? static_cast<uint32_t>(cgltf_accessor_read_index(primitive.indices, i)) : static_cast<uint32_t>(i);
        }
        localIndices.resize(localIndices.size() - localIndices.size() % 3);

        if (localIndices.empty() || std::ranges::any_of(localIndices, [vertexCount](uint32_t index) { return index >= vertexCount; }))
        {
            ++context.skippedPrimitiveCount;
            return;
        }

        // A mirroring transform (negative determinant) flips the winding order, which would turn the faces inside out.
        const glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(worldMatrix)));
        const bool isMirrored = glm::determinant(glm::mat3(worldMatrix)) < 0.0f;

        const uint32_t materialIndex = (primitive.material != nullptr) 
            ? static_cast<uint32_t>(cgltf_material_index(data, primitive.material)) 
            : static_cast<uint32_t>(data->materials_count); // default material, appended after the file's materials
        const glm::vec3 colour = (materialIndex < scene.materials.size()) ? glm::vec3(scene.materials[materialIndex].baseColour) : glm::vec3(1.0f);

        const uint32_t firstVertex = static_cast<uint32_t>(scene.vertices.size());

        for (size_t v = 0; v < vertexCount; ++v)
        {
            const glm::vec3 localPosition = glm::make_vec3(&positions[3 * v]);
            Vertex vertex{
                .position = glm::vec3(worldMatrix * glm::vec4(localPosition, 1.0f)),
                .normal = glm::vec3(0.0f, 0.0f, 0.0f),
                .tangent = glm::vec3(1.0f, 0.0f, 0.0f),
                .colour = colour,
                .texCoord = glm::vec2(0.0f, 0.0f), // glTF has the same texture origin (top-left) as Vulkan, no flip needed.
            };

            if (!normals.empty())
            {
                vertex.normal = glm::normalize(normalMatrix * glm::make_vec3(&normals[3 * v]));
            }
            if (!tangents.empty())
            {
                // TODO: tangent.w (handedness of the bitangent) is dropped because Vertex::tangent is a vec3.
                vertex.tangent = glm::normalize(glm::mat3(worldMatrix) * glm::make_vec3(&tangents[4 * v]));
            }
            if (!texCoords.empty())
            {
                vertex.texCoord = glm::make_vec2(&texCoords[2 * v]);
            }

            scene.vertices.push_back(vertex);
        }

        // Fallback for primitives without normals: smooth normals from the area-weighted face normals.
        if (normals.empty())
        {
            for (size_t i = 0; i < localIndices.size(); i += 3)
            {
                Vertex& v0 = scene.vertices[firstVertex + localIndices[i + 0]];
                Vertex& v1 = scene.vertices[firstVertex + localIndices[i + 1]];
                Vertex& v2 = scene.vertices[firstVertex + localIndices[i + 2]];
                glm::vec3 faceNormal = glm::cross(v1.position - v0.position, v2.position - v0.position);
                if (isMirrored) { faceNormal = -faceNormal; }
                v0.normal += faceNormal;
                v1.normal += faceNormal;
                v2.normal += faceNormal;
            }
            for (size_t v = firstVertex; v < scene.vertices.size(); ++v)
            {
                const glm::vec3 normal = scene.vertices[v].normal;
                scene.vertices[v].normal = (glm::dot(normal, normal) > 0.0f) ? glm::normalize(normal) : glm::vec3(0.0f, 1.0f, 0.0f);
            }
        }

        const uint32_t firstIndex = static_cast<uint32_t>(scene.indices.size());
        for (size_t i = 0; i < localIndices.size(); i += 3)
        {
            scene.indices.push_back(firstVertex + localIndices[i + 0]);
            scene.indices.push_back(firstVertex + localIndices[isMirrored ? i + 2 : i + 1]);
            scene.indices.push_back(firstVertex + localIndices[isMirrored ? i + 1 : i + 2]);
        }

        scene.meshes.push_back(Mesh{
            .firstIndex = firstIndex,
            .indexCount = static_cast<uint32_t>(localIndices.size()),
            .materialIndex = materialIndex,
        });
    }

    void LoadNode(const cgltf_data* data, const cgltf_node& node, GltfLoadContext& context) noexcept
    {
        if (node.mesh != nullptr)
        {
            // TODO: a mesh used by several nodes is duplicated; instancing (one BLAS, several TLAS instances) would avoid that.
            glm::mat4 worldMatrix{};
            cgltf_node_transform_world(&node, glm::value_ptr(worldMatrix));

            for (size_t i = 0; i < node.mesh->primitives_count; ++i)
            {
                LoadPrimitive(data, node.mesh->primitives[i], worldMatrix, context);
            }
        }

        for (size_t i = 0; i < node.children_count; ++i)
        {
            LoadNode(data, *node.children[i], context);
        }
    }
}

bool LoadGLTF(const std::string& path, Scene& sceneOut) noexcept
{
    const cgltf_options options{};
    cgltf_data* data = nullptr;

    cgltf_result result = cgltf_parse_file(&options, path.c_str(), &data);
    if (result != cgltf_result_success)
    {
        Log::Error("CGLTF", "failed to parse {}: {}", path, GetResultName(result));
        return false;
    }

    result = cgltf_load_buffers(&options, data, path.c_str());
    if (result != cgltf_result_success)
    {
        Log::Error("CGLTF", "failed to load buffers of {}: {}", path, GetResultName(result));
        cgltf_free(data);
        return false;
    }

    result = cgltf_validate(data);
    if (result != cgltf_result_success)
    {
        Log::Error("CGLTF", "{} is not a valid glTF file: {}", path, GetResultName(result));
        cgltf_free(data);
        return false;
    }

    Scene scene{};
    GltfLoadContext context{
        .directory = std::filesystem::path(path).parent_path(),
        .scene = &scene,
    };

    for (size_t i = 0; i < data->materials_count; ++i)
    {
        scene.materials.push_back(ConvertMaterial(data->materials[i], context.directory));
    }

    // Only the default scene is loaded. Files without scenes load every root node instead.
    const cgltf_scene* gltfScene = (data->scene != nullptr) ? data->scene : ((data->scenes_count > 0) ? &data->scenes[0] : nullptr);
    if (gltfScene != nullptr)
    {
        for (size_t i = 0; i < gltfScene->nodes_count; ++i)
        {
            LoadNode(data, *gltfScene->nodes[i], context);
        }
    }
    else
    {
        for (size_t i = 0; i < data->nodes_count; ++i)
        {
            if (data->nodes[i].parent == nullptr)
            {
                LoadNode(data, data->nodes[i], context);
            }
        }
    }

    // Primitives without a material refer to a default material appended after the file's materials.
    if (std::ranges::any_of(scene.meshes, [&](const Mesh& mesh) { return mesh.materialIndex == data->materials_count; }))
    {
        scene.materials.push_back(Material{});
    }

    cgltf_free(data);

    if (context.skippedPrimitiveCount > 0)
    {
        Log::Warning("CGLTF", "skipped {} primitives (not triangles, Draco-compressed or invalid) in {}", context.skippedPrimitiveCount, path);
    }

    if (scene.indices.empty())
    {
        Log::Error("CGLTF", "{} does not contain any triangles", path);
        return false;
    }

    const size_t maskedMaterialCount = static_cast<size_t>(std::ranges::count(scene.materials, AlphaMode::Mask, &Material::alphaMode));
    Log::Info("CGLTF", "loaded {} ({} vertices, {} triangles, {} meshes, {} materials, {} alpha-tested)",
        path, scene.vertices.size(), scene.indices.size() / 3, scene.meshes.size(), scene.materials.size(), maskedMaterialCount);

    sceneOut = std::move(scene);
    return true;
}

bool LoadScene(const std::string& path, Scene& sceneOut) noexcept
{
    std::string extension = std::filesystem::path(path).extension().string();
    std::ranges::transform(extension, extension.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (extension == ".obj")                         { return LoadOBJ(path, sceneOut);  }
    if (extension == ".gltf" || extension == ".glb") { return LoadGLTF(path, sceneOut); }

    Log::Error("MODEL", "unsupported file format {}", path);
    return false;
}
