// 2D overlay (settings menu): screen-space quads drawn over the presented image inside the
// present pass. Each mesh workgroup expands 32 quads from the per-frame quad buffer into
// 128 vertices and 64 triangles. Text quads take their coverage from the single-channel font
// atlas; solid quads (u0 < 0) are flat. Colours arrive as sRGB RGBA8 and are blended as
// premultiplied alpha in the swapchain's encoding: linear for sRGB and scRGB surfaces, PQ for
// HDR10, where the overlay is placed at about 200 nits.

struct OverlayPushData
{
    uint quadDescriptorIndex;
    uint atlasDescriptorIndex;
    uint quadCount;
    uint outputMode;
    float2 inverseOutputSize;
    float2 unused;
};

[[vk::push_constant]]
OverlayPushData pushData;

// Mirrors GpuOverlayQuad in vulkan_context.cpp.
struct OverlayQuad
{
    float4 rect; // x0, y0, x1, y1 in output pixels
    float4 uv;   // u0, v0, u1, v1; u0 < 0 for a solid quad
    uint color;  // sRGB RGBA8, R in the low byte
    // Scalar padding: a uint3 member would be 16-byte aligned and make the stride 64 bytes.
    uint padding0;
    uint padding1;
    uint padding2;
};

struct OverlayVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation float4 color : COLOR0; // linear, straight alpha
    nointerpolation float solid : TEXCOORD1;
};

static const uint kQuadsPerGroup = 32u;

float srgbToLinear(float value)
{
    return value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4);
}

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void meshMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID,
              out vertices OverlayVertex vertices[128], out indices uint3 triangles[64])
{
    uint first = groupId.x * kQuadsPerGroup;
    uint count = min(kQuadsPerGroup, pushData.quadCount - min(first, pushData.quadCount));
    SetMeshOutputCounts(count * 4u, count * 2u);
    uint lane = localId.x;
    if (lane >= count)
        return;
    StructuredBuffer<OverlayQuad> quads = ResourceDescriptorHeap[pushData.quadDescriptorIndex];
    OverlayQuad quad = quads[first + lane];
    float4 color = float4(quad.color & 0xffu, (quad.color >> 8u) & 0xffu, (quad.color >> 16u) & 0xffu,
                          quad.color >> 24u) / 255.0;
    color.rgb = float3(srgbToLinear(color.r), srgbToLinear(color.g), srgbToLinear(color.b));
    bool solid = quad.uv.x < 0.0;
    [unroll]
    for (uint corner = 0u; corner < 4u; ++corner)
    {
        float2 select = float2(corner & 1u, corner >> 1u);
        float2 position = lerp(quad.rect.xy, quad.rect.zw, select);
        OverlayVertex vertex;
        vertex.position = float4(position * pushData.inverseOutputSize * 2.0 - 1.0, 0.0, 1.0);
        vertex.uv = lerp(quad.uv.xy, quad.uv.zw, select);
        vertex.color = color;
        vertex.solid = solid ? 1.0 : 0.0;
        vertices[lane * 4u + corner] = vertex;
    }
    uint base = lane * 4u;
    triangles[lane * 2u] = uint3(base, base + 1u, base + 2u);
    triangles[lane * 2u + 1u] = uint3(base + 1u, base + 3u, base + 2u);
}

float pq(float value)
{
    const float m1 = 2610.0 / 16384.0;
    const float m2 = 2523.0 / 32.0;
    const float c1 = 3424.0 / 4096.0;
    const float c2 = 2413.0 / 128.0;
    const float c3 = 2392.0 / 128.0;
    float p = pow(saturate(value), m1);
    return pow((c1 + c2 * p) / (1.0 + c3 * p), m2);
}

[shader("fragment")]
float4 fragmentMain(float2 uv : TEXCOORD0, nointerpolation float4 color : COLOR0,
                    nointerpolation float solid : TEXCOORD1) : SV_Target0
{
    float coverage = 1.0;
    if (solid < 0.5)
    {
        Texture2D<float> atlas = ResourceDescriptorHeap[pushData.atlasDescriptorIndex];
        SamplerState sampler = SamplerDescriptorHeap[0];
        coverage = atlas.SampleLevel(sampler, uv, 0.0);
    }
    float alpha = color.a * coverage;
    float3 encoded = color.rgb;
    if (pushData.outputMode == 2u)
        encoded = float3(pq(color.r * 0.02), pq(color.g * 0.02), pq(color.b * 0.02));
    return float4(encoded * alpha, alpha);
}
