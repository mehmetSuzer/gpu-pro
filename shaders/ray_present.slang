[[vk::binding(0, 0)]] Texture2D<float4> tracedImage;

struct PresentPush { float2 origin; float2 scale; };
[[vk::push_constant]] ConstantBuffer<PresentPush> mapping;

[shader("vertex")]
float4 fullscreenVertex(uint vertex : SV_VertexID) : SV_Position
{
    float2 corner = float2((vertex << 1) & 2, vertex & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 fullscreenFragment(float4 position : SV_Position) : SV_Target
{
    return tracedImage.Load(int3(int2((position.xy - mapping.origin) * mapping.scale), 0));
}
