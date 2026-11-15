
struct ShaderData
{
    float4x4 modelMatrix;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    float3x3 normalMatrix;
    float3 lightPosition;
};

Sampler2D textures[];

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
    uint32_t instanceID;
};

[shader("vertex")]
VertexOutput main(VertexInput input, uniform ShaderData* shaderData, uint vertexID : SV_VertexID, uint instanceID : SV_VulkanInstanceID)
{
    VertexOutput vertexOutput;
    float4 positionEyeSpace = mul(shaderData.viewMatrix, mul(shaderData.modelMatrix, float4(input.position, 1.0f)));
    vertexOutput.positionClipSpace = mul(shaderData.projectionMatrix, positionEyeSpace);
    vertexOutput.normalEyeSpace = mul((float3x3)shaderData.viewMatrix, mul(shaderData.normalMatrix, input.normal));
    vertexOutput.tangentEyeSpace = mul((float3x3)shaderData.viewMatrix, mul(shaderData.normalMatrix, input.tangent));
    vertexOutput.colour = input.colour;
    vertexOutput.texCoord = input.texCoord;
    vertexOutput.lightVectorEyeSpace = mul(shaderData.viewMatrix, float4(shaderData.lightPosition, 1.0f)).xyz - positionEyeSpace.xyz;
    vertexOutput.viewVectorEyeSpace = -positionEyeSpace.xyz;
    vertexOutput.instanceID = instanceID;
    return vertexOutput;
}

[shader("fragment")]
float4 main(VertexOutput fragment) : SV_Target
{
    float3 N = normalize(fragment.normalEyeSpace);
    float3 T = normalize(fragment.tangentEyeSpace);
    float3 L = normalize(fragment.lightVectorEyeSpace);
    float3 V = normalize(fragment.viewVectorEyeSpace);
    float3 R = reflect(-L, N);

    float3 ambient = 0.2f;
    float3 diffuse = max(dot(N, L), 0.0025f);
    float3 specular = pow(max(dot(R, V), 0.0f), 16.0f) * 0.75f;
   

    float4 colour = float4((ambient + diffuse) * textures[NonUniformResourceIndex(fragment.instanceID)].Sample(fragment.texCoord).rgb + specular, 1.0f);
    // float4 colour = float4((ambient + diffuse) * fragment.colour + specular, 1.0f);

    return colour;
}

