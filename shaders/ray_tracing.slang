#include "scene.slangh"
#include "walk_data.slangh"

struct FrameData
{
    float4 inverseViewProjectionColumns[4];
    float4 lightPosition;
    uint4 dispatch; // Tile origin, then full render extent.
    SceneData* data;
    uint shadowsEnabled;
    uint opaqueTriangleCount;
    WalkData* walk;
};

struct Payload
{
    float t;
    float3 normal;
    float3 geometricNormal;
    float3 baseColor;
    float3 emissive;
    float roughness;
    uint secondary;
};

[[vk::push_constant]] ConstantBuffer<FrameData> frame;
[[vk::binding(0, 1)]] RaytracingAccelerationStructure scene;
[[vk::binding(1, 1)]] [vk::image_format("rgba16f")] RWTexture2D<float4> outputImage;
SceneData* sceneData() { return frame.data; }
#include "ray_access.slangh"

float2 pixelNdc()
{
    uint2 pixel = DispatchRaysIndex().xy + frame.dispatch.xy;
    return (float2(pixel) + 0.5) * (2.0 / float2(frame.dispatch.zw)) - 1.0;
}

float4 unprojectNear(float2 ndc)
{
    return frame.inverseViewProjectionColumns[0] * ndc.x
         + frame.inverseViewProjectionColumns[1] * ndc.y
         + frame.inverseViewProjectionColumns[3];
}

float3 sampleAlbedo(uint textureIndex, float2 uv, float3 position, float3 geometricNormal, float3 uvGradientU, float3 uvGradientV)
{
    float4 nearPoint = unprojectNear(pixelNdc());
    float4 depthColumn = frame.inverseViewProjectionColumns[2];
    float3 depthAxis = depthColumn.xyz - position * depthColumn.w;
    float planeSlope = dot(geometricNormal, depthAxis);
    if (abs(planeSlope) > 1e-6)
    {
        // Solve for clip depth on the hit plane and differentiate its world position per pixel.
        float depth = -dot(geometricNormal, nearPoint.xyz - position * nearPoint.w) / planeSlope;
        float inverseClipW = nearPoint.w + depth * depthColumn.w;
        if (inverseClipW > 1e-6)
        {
            float4 xColumn = frame.inverseViewProjectionColumns[0];
            float4 yColumn = frame.inverseViewProjectionColumns[1];
            float3 xAxis = xColumn.xyz - position * xColumn.w;
            float3 yAxis = yColumn.xyz - position * yColumn.w;
            float2 pixelScale = 2.0 / (float2(frame.dispatch.zw) * inverseClipW);
            float3 dx = (xAxis - depthAxis * (dot(geometricNormal, xAxis) / planeSlope)) * pixelScale.x;
            float3 dy = (yAxis - depthAxis * (dot(geometricNormal, yAxis) / planeSlope)) * pixelScale.y;
            return textures[NonUniformResourceIndex(textureIndex)].SampleGrad(uv, float2(dot(uvGradientU, dx), dot(uvGradientV, dx)),
                float2(dot(uvGradientU, dy), dot(uvGradientV, dy))).rgb;
        }
    }

    // At a grazing singularity a pixel footprint can cover the entire texture.
    return textures[NonUniformResourceIndex(textureIndex)].SampleGrad(uv, float2(1.0, 0.0), float2(0.0, 1.0)).rgb;
}

float4 traceWorld(float3 origin, float3 direction, float farT, bool secondary)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = farT;
    Payload hit = {};
    hit.secondary = secondary ? 1 : 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 0, 0, ray, hit);
    if (hit.t < 0.0)
        return float4(0,0,0,-1);

    float3 normal = normalize(hit.normal);
    float3 geometricNormal = hit.geometricNormal;
    if (dot(geometricNormal, ray.Direction) > 0.0)
        geometricNormal = -geometricNormal;
    if (dot(normal, geometricNormal) < 0.0)
        normal = -normal;

    float3 position = ray.Origin + hit.t * ray.Direction;
    float3 toLight = frame.lightPosition.xyz - position;
    float lightDistance = length(toLight);
    float3 lightDirection = toLight / max(lightDistance, 0.0001);
    float diffuse = dot(geometricNormal, lightDirection) > 0.0 ? max(dot(normal, lightDirection), 0.0) : 0.0;
    float specular = 0.0;
    float bias = max(0.0001, max(abs(position.x), max(abs(position.y), abs(position.z))) * 0.000001);
    if (diffuse > 0.0 && lightDistance > 2.0 * bias)
    {
        bool occluded = false;
        if (frame.shadowsEnabled != 0)
        {
            RayDesc shadowRay;
            shadowRay.Origin = position + geometricNormal * bias;
            float3 shadowVector = frame.lightPosition.xyz - shadowRay.Origin;
            float shadowDistance = length(shadowVector);
            shadowRay.Direction = shadowVector / shadowDistance;
            shadowRay.TMin = 0.0;
            shadowRay.TMax = shadowDistance - bias;
            Payload shadow = {};
            TraceRay(scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
                     0xff, 0, 0, 0, shadowRay, shadow);

            // An opaque hit skips the closest-hit shader and leaves the payload unchanged.
            occluded = shadow.t >= 0.0;
        }
        if (occluded)
            diffuse = 0.0;
        else
            specular = 0.75 * (1.0 - 0.75 * hit.roughness) * pow(max(dot(reflect(-lightDirection, normal), -ray.Direction), 0.0), 16.0);
    }

    return float4((0.2 + diffuse) * hit.baseColor + specular + hit.emissive, hit.t);
}

#include "walk.slangh"

[shader("raygeneration")]
void rayGeneration()
{
    uint2 pixel = DispatchRaysIndex().xy + frame.dispatch.xy;
    float4 nearPoint = unprojectNear(pixelNdc());
    float4 farPoint = nearPoint + frame.inverseViewProjectionColumns[2];
    float3 rayVector = farPoint.xyz / farPoint.w - nearPoint.xyz / nearPoint.w;

    RayDesc ray;
    ray.Origin = nearPoint.xyz / nearPoint.w;
    ray.TMin = 0.0;
    ray.TMax = length(rayVector);
    ray.Direction = rayVector / ray.TMax;

    float3 colour;
    if (frame.lightPosition.w > 0)
        colour = walkColour(*frame.walk, ray.Origin, ray.Direction, ray.TMax);
    else
        colour = traceWorld(ray.Origin, ray.Direction, ray.TMax, false).xyz;
    outputImage[pixel] = float4(colour, 1);
}

[shader("miss")]
void miss(inout Payload payload)
{
    payload.t = -1.0;
}

// PrimitiveIndex is relative to each geometry. Only a mixed BLAS has a
// second geometry, beginning immediately after the opaque indices.
uint sceneTriangle()
{
    return PrimitiveIndex() + (GeometryIndex() == 0 ? 0 : frame.opaqueTriangleCount);
}

[shader("anyhit")]
void alphaTest(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    if (!IsOpaqueAt(sceneTriangle(), attributes.barycentrics))
        IgnoreHit();
}

[shader("closesthit")]
void closestHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    uint3 indices = LoadTriangleIndices(sceneTriangle());
    Material material = LoadTriangleMaterial(sceneTriangle());
    float2 bary = attributes.barycentrics;
    float3 normal = InterpolateFloat3(indices, VERTEX_NORMAL_OFFSET, bary);
    float3 p0 = LoadVertexFloat3(indices.x, VERTEX_POSITION_OFFSET);
    float3 edge1 = LoadVertexFloat3(indices.y, VERTEX_POSITION_OFFSET) - p0;
    float3 edge2 = LoadVertexFloat3(indices.z, VERTEX_POSITION_OFFSET) - p0;
    float3 faceCross = cross(edge1, edge2);
    float3x3 worldToObject = (float3x3)WorldToObject3x4();

    float2 uv0 = LoadVertexFloat2(indices.x, VERTEX_TEXCOORD_OFFSET);
    float2 uvEdge1 = LoadVertexFloat2(indices.y, VERTEX_TEXCOORD_OFFSET) - uv0;
    float2 uvEdge2 = LoadVertexFloat2(indices.z, VERTEX_TEXCOORD_OFFSET) - uv0;
    float2 uv = uv0 + bary.x * uvEdge1 + bary.y * uvEdge2;
    payload.t = RayTCurrent();
    payload.normal = mul(normal, worldToObject);
    payload.geometricNormal = normalize(mul(faceCross, worldToObject));
    payload.emissive = material.emissive;
    payload.roughness = material.roughness;
    // A reflected ray does not share the primary camera's pixel derivatives.
    if (payload.secondary != 0)
    {
        payload.baseColor = material.baseColour.rgb * SampleTexture(material.baseColourTexture, uv).rgb;
        return;
    }
    // The dual triangle basis maps position changes to barycentric changes.
    float areaSquared = dot(faceCross, faceCross);
    float3 dual1 = cross(edge2, faceCross) / areaSquared;
    float3 dual2 = cross(faceCross, edge1) / areaSquared;
    float3 uvGradientU = mul(uvEdge1.x * dual1 + uvEdge2.x * dual2, worldToObject);
    float3 uvGradientV = mul(uvEdge1.y * dual1 + uvEdge2.y * dual2, worldToObject);

    float3 position = WorldRayOrigin() + payload.t * WorldRayDirection();
    payload.baseColor = material.baseColour.rgb * sampleAlbedo(material.baseColourTexture, uv, position,
        payload.geometricNormal, uvGradientU, uvGradientV);
}
