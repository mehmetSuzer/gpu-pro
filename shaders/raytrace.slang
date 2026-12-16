// Software ray tracing backend: one compute thread per pixel writes the pixel's colour into `outputImage`,
// which the engine then presents on the swapchain image.
//
// Primary and shadow rays share a stackless BVH. A zero node count selects
// the reference traversal for image and performance comparisons.

// Must match workgroupSize in engine/software_rt.cpp.
static const uint WORKGROUP_SIZE = 8;

#include "scene.slangh"
#include "walk_data.slangh"

// Must match PushConstants in engine/software_rt.cpp. Written every frame.
// Positions and axes are in the scene's object space (the inverse model matrix is already applied), so rays can be
// tested against the vertex buffer as it is. The camera axes are therefore not necessarily unit length.
struct Node
{
    float3 lower;
    uint skip;
    float3 upper;
    uint triangle;
};

struct PushConstants
{
    float4 cameraPosition; // xyz = camera position
    float4 cameraRight;    // xyz = camera right axis, w = tan(horizontal fov / 2)
    float4 cameraUp;       // xyz = camera up axis,    w = tan(vertical fov / 2)
    float4 cameraForward;  // xyz = viewing direction
    float4 lightPosition;  // xyz = point light position
    SceneData* scene;
    uint shadowsEnabled;
    uint nodeCount;
    Node* nodes;
    uint opaqueTriangleCount;
    uint packedExtent;
    uint2 dispatchOffset;
    WalkData* walk;
};

[[vk::push_constant]] PushConstants pushConstants;

SceneData* sceneData() { return pushConstants.scene; }
#include "ray_access.slangh"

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

// Reuse the reciprocal direction at every node of this ray's traversal.
// Parallel axes impose no interval constraint unless the origin is outside the slab.
bool IntersectsBox(float3 origin, float3 inverseDirection, bool3 parallel, Node node, float tMin, float tMax)
{
    const float3 a = (node.lower - origin) * inverseDirection;
    const float3 b = (node.upper - origin) * inverseDirection;
    float3 nearT = min(a, b);
    float3 farT = max(a, b);
    if (any(parallel))
    {
        if (any(parallel & ((origin < node.lower) | (origin > node.upper))))
            return false;
        nearT = select(parallel, float3(tMin), nearT);
        farT = select(parallel, float3(tMax), farT);
    }
    tMin = max(max(tMin, nearT.x), max(nearT.y, nearT.z));
    tMax = min(min(tMax, farT.x), min(farT.y, farT.z));
    return tMin <= tMax;
}

Hit Trace(Ray ray, float tMin, float tMax, bool anyHit)
{
    Hit hit;
    hit.t = tMax;
    hit.triangle = NO_HIT;
    hit.barycentrics = float2(0.0f);
    bool useBvh = pushConstants.nodeCount != 0;
    uint count = useBvh ? pushConstants.nodeCount : pushConstants.scene.triangleCount;
    const bool3 parallel = ray.direction == 0.0f;
    const float3 inverseDirection = 1.0f / select(parallel, float3(1.0f), ray.direction);
    uint cursor = 0;
    while (cursor < count)
    {
        uint triangle = cursor++;
        if (useBvh)
        {
            Node node = pushConstants.nodes[triangle];
            if (!IntersectsBox(ray.origin, inverseDirection, parallel, node, tMin, hit.t))
            {
                cursor = node.skip;
                continue;
            }
            if (node.triangle == NO_HIT)
                continue;
            triangle = node.triangle;
        }

        uint3 indices = LoadTriangleIndices(triangle);
        float t;
        float2 barycentrics;
        bool isHit = IntersectTriangle(ray,
            LoadVertexFloat3(indices.x, VERTEX_POSITION_OFFSET),
            LoadVertexFloat3(indices.y, VERTEX_POSITION_OFFSET),
            LoadVertexFloat3(indices.z, VERTEX_POSITION_OFFSET),
            tMin, hit.t, t, barycentrics);
        if (!isHit)
            continue;
        // Opaque triangles are packed first. Only the masked range needs material and UV reads.
        if (triangle >= pushConstants.opaqueTriangleCount)
        {
            if (!IsOpaqueAt(triangle, barycentrics))
                continue;
        }

        hit.t = t;
        hit.triangle = triangle;
        hit.barycentrics = barycentrics;
        if (anyHit)
            break;
    }
    return hit;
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
    if (distanceToLight <= offset) return true;
    shadowRay.direction = toLight / distanceToLight;
    return Trace(shadowRay, 0.0f, distanceToLight - offset, true).triangle == NO_HIT;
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
    if (pushConstants.shadowsEnabled != 0 && !IsLit(position, indices, pushConstants.lightPosition.xyz))
    {
        return ambient * baseColour.rgb + material.emissive;
    }
    return (ambient + diffuse) * baseColour.rgb + specular + material.emissive;
}

// The rasteriser clears to black, so a miss is black too, which keeps the two images comparable.
static const float3 BACKGROUND_COLOUR = float3(0.0f, 0.0f, 0.0f);

float4 traceWorld(float3 origin, float3 direction, float farT, bool secondary)
{
    Ray ray = {origin, direction};
    const Hit hit = Trace(ray, 1e-4f, farT, false);
    if (hit.triangle == NO_HIT) return float4(BACKGROUND_COLOUR,-1);
    return float4(Shade(ray, hit), hit.t);
}

#include "walk.slangh"

[shader("compute")]
[numthreads(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy + pushConstants.dispatchOffset;
    uint width = pushConstants.packedExtent & 65535;
    uint height = pushConstants.packedExtent >> 16;
    if (pixel.x >= width || pixel.y >= height) return;
    const Ray ray = GenerateCameraRay(pixel, uint2(width, height));
    float3 colour;
    if (pushConstants.cameraForward.w > 0)
        colour = walkColour(*pushConstants.walk, ray.origin, ray.direction, 1e30f);
    else
        colour = traceWorld(ray.origin, ray.direction, 1e30f, false).xyz;
    outputImage[pixel] = float4(colour, 1.0f);
}
