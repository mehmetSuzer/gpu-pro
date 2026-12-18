
struct ShaderData
{
    float4x4 modelMatrix;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    float3x3 normalMatrix;
    float3 lightPosition;
};

#include "scene.slangh"

// Must match PushConstants in engine/main.cpp.
struct PushConstants
{
    ShaderData* shaderData;
    Material* materials;
    uint materialIndex;
};

[[vk::push_constant]] PushConstants pushConstants;

struct VertexInput
{
    float3 position;
    float3 normal;
    float3 tangent;
    float3 colour;
    float2 texCoord;
};

struct VertexOutput {
    float4 positionClipSpace : SV_Position;
    float3 normalEyeSpace;
    float3 tangentEyeSpace;
    float3 colour;
    float2 texCoord;
    float3 lightVectorEyeSpace;
    float3 viewVectorEyeSpace;
};

[shader("vertex")]
VertexOutput main(VertexInput input)
{
    ShaderData* shaderData = pushConstants.shaderData;

    VertexOutput vertexOutput;
    float4 positionEyeSpace = mul(shaderData.viewMatrix, mul(shaderData.modelMatrix, float4(input.position, 1.0f)));
    vertexOutput.positionClipSpace = mul(shaderData.projectionMatrix, positionEyeSpace);
    vertexOutput.normalEyeSpace = mul((float3x3)shaderData.viewMatrix, mul(shaderData.normalMatrix, input.normal));
    vertexOutput.tangentEyeSpace = mul((float3x3)shaderData.viewMatrix, mul(shaderData.normalMatrix, input.tangent));
    vertexOutput.colour = input.colour;
    vertexOutput.texCoord = input.texCoord;
    vertexOutput.lightVectorEyeSpace = mul(shaderData.viewMatrix, float4(shaderData.lightPosition, 1.0f)).xyz - positionEyeSpace.xyz;
    vertexOutput.viewVectorEyeSpace = -positionEyeSpace.xyz;
    return vertexOutput;
}

[shader("fragment")]
float4 main(VertexOutput fragment) : SV_Target
{
    Material material = pushConstants.materials[pushConstants.materialIndex];

    float4 baseColour = material.baseColour * textures[NonUniformResourceIndex(material.baseColourTexture)].Sample(fragment.texCoord);

    // Alpha testing: cut-out surfaces such as leaves are fully transparent below the cutoff.
    if (material.alphaMode == ALPHA_MODE_MASK && baseColour.a < material.alphaCutoff)
    {
        discard;
    }

    float3 N = normalize(fragment.normalEyeSpace);
    float3 L = normalize(fragment.lightVectorEyeSpace);
    float3 V = normalize(fragment.viewVectorEyeSpace);

    // Double-sided surfaces (e.g. leaves) are lit on the side facing the camera.
    if (material.isDoubleSided != 0 && dot(N, V) < 0.0f)
    {
        N = -N;
    }

    float3 R = reflect(-L, N);

    float3 ambient = 0.2f;
    float3 diffuse = max(dot(N, L), 0.0025f);
    float3 specular = pow(max(dot(R, V), 0.0f), 16.0f) * 0.75f * (1.0f - material.roughness * 0.75f);

    float4 colour = float4((ambient + diffuse) * baseColour.rgb + specular + material.emissive, 1.0f);

    return colour;
}
