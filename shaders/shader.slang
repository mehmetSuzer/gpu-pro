
struct VertexInput
{
    float3 position;
    float3 normal;
    float3 tangent;
    float3 colour;
    float2 texCoord;
};

struct VertexOutput {
    float4 position : SV_Position;
    float3 normal;
    float3 tangent;
    float3 colour;
    float2 texCoord;
};

[shader("vertex")]
VertexOutput main(VertexInput input, uint vertexID : SV_VertexID)
{
    VertexOutput vertexOutput;
    vertexOutput.position = float4(input.position.xy, 0.0f, 1.0f);
    vertexOutput.normal = input.normal;
    vertexOutput.tangent = input.tangent;
    vertexOutput.colour = input.colour;
    vertexOutput.texCoord = input.texCoord;
    return vertexOutput;
}

[shader("fragment")]
float4 main(VertexOutput fragment) : SV_Target
{
    return float4(fragment.colour, 1.0f);
}

