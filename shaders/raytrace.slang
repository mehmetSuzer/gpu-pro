// Software ray tracing backend: one compute thread per pixel writes the pixel's colour into `outputImage`,
// which the engine then copies (blits) to the swapchain image.
//
// Step 5: every pixel shoots a ray from the camera, finds the closest hit by testing every triangle of the scene
// (brute force, no acceleration structure yet) and shades it with the scene's materials, textures and the same Phong
// lighting as the rasteriser (shaders/shader.slang). On top of that, a shadow ray towards the light decides whether
// the point is lit: the first effect the rasteriser cannot produce. Alpha-tested surfaces (leaves) let light through
// their cut-out parts, so their shadows have the right shape.
// TraceClosest and TraceAny are the only functions the BVH will replace.

// Must match workgroupSize in engine/software_rt.cpp.
static const uint WORKGROUP_SIZE = 8;

// Vertex (engine/vertex.hpp) is 14 tightly packed floats: position, normal, tangent, colour (3 each), texCoord (2).
// Reading the buffer as floats avoids any difference between C++ and Slang in how float3 members are laid out.
// Must match the static_asserts in engine/software_rt.cpp.
static const uint VERTEX_FLOAT_COUNT = 14;
static const uint VERTEX_POSITION_OFFSET = 0;
static const uint VERTEX_NORMAL_OFFSET = 3;
static const uint VERTEX_TEXCOORD_OFFSET = 12;

// Must match GpuMaterial in engine/gpu_scene.hpp (same as in shaders/shader.slang).
struct Material
{
    float4 baseColour;
    float3 emissive;
    float metallic;
    float roughness;
    float alphaCutoff;
    uint alphaMode; // 0 = opaque, 1 = mask (alpha test), 2 = blend
    uint isDoubleSided;
    uint baseColourTexture;
    uint metallicRoughnessTexture;
    uint normalTexture;
    uint emissiveTexture;
};

static const uint ALPHA_MODE_MASK = 1;

// Must match SceneData in engine/software_rt.cpp. Written once when the backend is created.
struct SceneData
{
    float* vertices;         // GpuScene::vertexBuffer
    uint* indices;           // GpuScene::indexBuffer, three per triangle
    Material* materials;     // GpuScene::materialBuffer
    uint* triangleMaterials; // material index of each triangle
    uint triangleCount;
};

// Must match PushConstants in engine/software_rt.cpp. Written every frame.
// Positions and axes are in the scene's object space (the inverse model matrix is already applied), so rays can be
// tested against the vertex buffer as it is. The camera axes are therefore not necessarily unit length.
struct PushConstants
{
    float4 cameraPosition; // xyz = camera position
    float4 cameraRight;    // xyz = camera right axis, w = tan(horizontal fov / 2)
    float4 cameraUp;       // xyz = camera up axis,    w = tan(vertical fov / 2)
    float4 cameraForward;  // xyz = viewing direction
    float4 lightPosition;  // xyz = point light position
    SceneData* scene;
};

[[vk::push_constant]] PushConstants pushConstants;

// Set 0 is the rasteriser's texture descriptor set: every texture of the scene, referred to by index from materials.
[[vk::binding(0, 0)]]
Sampler2D textures[];

// The device does not enable shaderStorageImageWriteWithoutFormat, so the format has to be declared.
// Must match the format of SoftwareRT::outputImage.
[[vk::binding(0, 1)]]
[format("rgba16f")]
RWTexture2D<float4> outputImage;

struct Ray
{
    float3 origin;
    float3 direction; // normalised
};

struct Hit
{
    float t;             // distance along the ray
    uint triangle;       // index of the triangle, NO_HIT if none
    float2 barycentrics; // weights of the triangle's second and third vertices
};

static const uint NO_HIT = 0xFFFFFFFFu;

// ------------------------------------------------------------ SCENE ACCESS ------------------------------------------------------------ //

float3 LoadVertexFloat3(uint vertex, uint offset)
{
    const uint base = vertex * VERTEX_FLOAT_COUNT + offset;
    float* vertices = pushConstants.scene.vertices;
    return float3(vertices[base], vertices[base + 1], vertices[base + 2]);
}

float2 LoadVertexFloat2(uint vertex, uint offset)
{
    const uint base = vertex * VERTEX_FLOAT_COUNT + offset;
    float* vertices = pushConstants.scene.vertices;
    return float2(vertices[base], vertices[base + 1]);
}

uint3 LoadTriangleIndices(uint triangle)
{
    const uint base = triangle * 3;
    uint* indices = pushConstants.scene.indices;
    return uint3(indices[base], indices[base + 1], indices[base + 2]);
}

Material LoadTriangleMaterial(uint triangle)
{
    return pushConstants.scene.materials[pushConstants.scene.triangleMaterials[triangle]];
}

// Interpolates a float2 / float3 vertex attribute at a point of the triangle given by its barycentric coordinates.
float2 InterpolateFloat2(uint3 indices, uint offset, float2 barycentrics)
{
    const float w0 = 1.0f - barycentrics.x - barycentrics.y;
    return w0 * LoadVertexFloat2(indices.x, offset) + barycentrics.x * LoadVertexFloat2(indices.y, offset) + barycentrics.y * LoadVertexFloat2(indices.z, offset);
}

float3 InterpolateFloat3(uint3 indices, uint offset, float2 barycentrics)
{
    const float w0 = 1.0f - barycentrics.x - barycentrics.y;
    return w0 * LoadVertexFloat3(indices.x, offset) + barycentrics.x * LoadVertexFloat3(indices.y, offset) + barycentrics.y * LoadVertexFloat3(indices.z, offset);
}

float4 SampleTexture(uint texture, float2 texCoord)
{
    // Compute shaders have no screen-space derivatives to choose a mip level from, so the full-resolution level is used.
    return textures[NonUniformResourceIndex(texture)].SampleLevel(texCoord, 0.0f);
}

// ------------------------------------------------------------ RAYS ------------------------------------------------------------ //

// Ray through the centre of pixel `pixel`. Pixel rows grow downwards, so the top row looks along +up.
Ray GenerateCameraRay(uint2 pixel, uint2 size)
{
    const float2 ndc = (float2(pixel) + 0.5f) / float2(size) * 2.0f - 1.0f; // [-1, 1], (-1, -1) = top left

    Ray ray;
    ray.origin = pushConstants.cameraPosition.xyz;
    ray.direction = normalize(
        pushConstants.cameraForward.xyz +
        ndc.x * pushConstants.cameraRight.w * pushConstants.cameraRight.xyz -
        ndc.y * pushConstants.cameraUp.w * pushConstants.cameraUp.xyz);
    return ray;
}

// Möller–Trumbore ray/triangle intersection. Both faces count as hits, because the rasteriser does not cull back faces.
// Returns true if the triangle is hit between tMin and tMax, with the distance and barycentric coordinates of the hit.
bool IntersectTriangle(Ray ray, float3 v0, float3 v1, float3 v2, float tMin, float tMax, out float t, out float2 barycentrics)
{
    t = 0.0f;
    barycentrics = float2(0.0f, 0.0f);

    const float3 edge1 = v1 - v0;
    const float3 edge2 = v2 - v0;
    const float3 p = cross(ray.direction, edge2);
    const float determinant = dot(edge1, p);
    if (abs(determinant) < 1e-8f) // the ray is parallel to the triangle
    {
        return false;
    }

    const float inverseDeterminant = 1.0f / determinant;
    const float3 s = ray.origin - v0;
    const float u = dot(s, p) * inverseDeterminant;
    if (u < 0.0f || u > 1.0f)
    {
        return false;
    }

    const float3 q = cross(s, edge1);
    const float v = dot(ray.direction, q) * inverseDeterminant;
    if (v < 0.0f || u + v > 1.0f)
    {
        return false;
    }

    t = dot(edge2, q) * inverseDeterminant;
    barycentrics = float2(u, v);
    return t > tMin && t < tMax;
}

// Alpha testing, as the rasteriser's `discard`: a hit on a cut-out part of an alpha-masked surface (leaves, fences)
// does not count, and the ray goes on to whatever lies behind it.
bool IsOpaqueAt(uint triangle, float2 barycentrics)
{
    const Material material = LoadTriangleMaterial(triangle);
    if (material.alphaMode != ALPHA_MODE_MASK)
    {
        return true;
    }

    const float2 texCoord = InterpolateFloat2(LoadTriangleIndices(triangle), VERTEX_TEXCOORD_OFFSET, barycentrics);
    const float alpha = material.baseColour.a * SampleTexture(material.baseColourTexture, texCoord).a;
    return alpha >= material.alphaCutoff;
}

// Closest hit along the ray. Brute force: every triangle is tested. The BVH will replace this loop.
Hit TraceClosest(Ray ray)
{
    const float tMin = 1e-4f; // ignores hits at the ray's own origin

    Hit hit;
    hit.t = 1e30f;
    hit.triangle = NO_HIT;
    hit.barycentrics = float2(0.0f, 0.0f);

    for (uint triangle = 0; triangle < pushConstants.scene.triangleCount; ++triangle)
    {
        const uint3 indices = LoadTriangleIndices(triangle);
        float t;
        float2 barycentrics;
        const bool isHit = IntersectTriangle(ray,
            LoadVertexFloat3(indices.x, VERTEX_POSITION_OFFSET),
            LoadVertexFloat3(indices.y, VERTEX_POSITION_OFFSET),
            LoadVertexFloat3(indices.z, VERTEX_POSITION_OFFSET),
            tMin, hit.t, t, barycentrics);

        // Nested tests rather than one `IntersectTriangle(...) && IsOpaqueAt(...)` condition: with the call writing `t`
        // and `barycentrics` inside the condition, the compiled shader rejected every hit. Nesting also guarantees that
        // the alpha test, which samples a texture, only runs for actual hits.
        if (isHit)
        {
            if (IsOpaqueAt(triangle, barycentrics))
            {
                hit.t = t;
                hit.triangle = triangle;
                hit.barycentrics = barycentrics;
            }
        }
    }
    return hit;
}

// Whether anything opaque lies on the ray between tMin and tMax. Used for shadow rays, which only need to know if the
// light is blocked, not by what: it stops at the first opaque hit, so it is cheaper than TraceClosest.
// Brute force: the BVH will replace this loop too.
bool TraceAny(Ray ray, float tMin, float tMax)
{
    for (uint triangle = 0; triangle < pushConstants.scene.triangleCount; ++triangle)
    {
        const uint3 indices = LoadTriangleIndices(triangle);
        float t;
        float2 barycentrics;
        const bool isHit = IntersectTriangle(ray,
            LoadVertexFloat3(indices.x, VERTEX_POSITION_OFFSET),
            LoadVertexFloat3(indices.y, VERTEX_POSITION_OFFSET),
            LoadVertexFloat3(indices.z, VERTEX_POSITION_OFFSET),
            tMin, tMax, t, barycentrics);

        // Nested for the same reason as in TraceClosest. The alpha test is what gives leaves leaf-shaped shadows.
        if (isHit)
        {
            if (IsOpaqueAt(triangle, barycentrics))
            {
                return true;
            }
        }
    }
    return false;
}

// Whether the light is visible from `position` on triangle `triangle`.
// The shadow ray starts slightly off the surface, on the side facing the light: starting exactly on it, rounding
// errors would make the surface hit itself and shadow random pixels ("shadow acne"). The offset uses the flat
// geometric normal, because the interpolated normal does not match the actual triangle at its edges.
bool IsLit(float3 position, uint3 indices, float3 lightPosition)
{
    const float3 v0 = LoadVertexFloat3(indices.x, VERTEX_POSITION_OFFSET);
    const float3 v1 = LoadVertexFloat3(indices.y, VERTEX_POSITION_OFFSET);
    const float3 v2 = LoadVertexFloat3(indices.z, VERTEX_POSITION_OFFSET);
    float3 geometricNormal = normalize(cross(v1 - v0, v2 - v0));

    const float3 toLight = lightPosition - position;
    const float distanceToLight = length(toLight);
    if (dot(geometricNormal, toLight) < 0.0f)
    {
        geometricNormal = -geometricNormal;
    }

    // Floats get coarser farther from the origin, so the offset grows with the size of the coordinates.
    const float offset = 1e-4f * (1.0f + max(abs(position.x), max(abs(position.y), abs(position.z))));

    Ray shadowRay;
    shadowRay.origin = position + geometricNormal * offset;
    shadowRay.direction = toLight / distanceToLight;
    return !TraceAny(shadowRay, 0.0f, distanceToLight - offset);
}

// ------------------------------------------------------------ SHADING ------------------------------------------------------------ //

// The rasteriser's Phong lighting (fragment shader in shaders/shader.slang), evaluated at a ray hit, plus hard shadows.
// The rasteriser works in eye space and this in object space; the dot products are the same as long as the model
// matrix only rotates, translates and scales uniformly.
float3 Shade(Ray ray, Hit hit)
{
    const uint3 indices = LoadTriangleIndices(hit.triangle);
    const Material material = LoadTriangleMaterial(hit.triangle);

    const float2 texCoord = InterpolateFloat2(indices, VERTEX_TEXCOORD_OFFSET, hit.barycentrics);
    const float4 baseColour = material.baseColour * SampleTexture(material.baseColourTexture, texCoord);

    const float3 position = ray.origin + hit.t * ray.direction;
    float3 N = normalize(InterpolateFloat3(indices, VERTEX_NORMAL_OFFSET, hit.barycentrics));
    const float3 L = normalize(pushConstants.lightPosition.xyz - position);
    const float3 V = -ray.direction;

    // Double-sided surfaces (e.g. leaves) are lit on the side facing the camera.
    if (material.isDoubleSided != 0 && dot(N, V) < 0.0f)
    {
        N = -N;
    }

    const float3 R = reflect(-L, N);

    const float3 ambient = 0.2f;
    const float3 diffuse = max(dot(N, L), 0.0025f);
    const float3 specular = pow(max(dot(R, V), 0.0f), 16.0f) * 0.75f * (1.0f - material.roughness * 0.75f);

    // In shadow, only the light that does not come from the point light remains: ambient and emissive.
    if (!IsLit(position, indices, pushConstants.lightPosition.xyz))
    {
        return ambient * baseColour.rgb + material.emissive;
    }
    return (ambient + diffuse) * baseColour.rgb + specular + material.emissive;
}

// The rasteriser clears to black, so a miss is black too, which keeps the two images comparable.
static const float3 BACKGROUND_COLOUR = float3(0.0f, 0.0f, 0.0f);

[shader("compute")]
[numthreads(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    uint width, height;
    outputImage.GetDimensions(width, height);

    // The dispatch is rounded up to whole workgroups, so threads past the image edge do nothing.
    if (threadId.x >= width || threadId.y >= height)
    {
        return;
    }

    const Ray ray = GenerateCameraRay(threadId.xy, uint2(width, height));
    const Hit hit = TraceClosest(ray);

    const float3 colour = (hit.triangle != NO_HIT) ? Shade(ray, hit) : BACKGROUND_COLOUR;
    outputImage[threadId.xy] = float4(colour, 1.0f);
}
