struct FramePushData
{
    uint sceneDescriptorIndex;
    uint renderScene;
    uint drawCount;
    uint wireframe;
    float4 mvpRow0;
    float4 mvpRow1;
    float4 mvpRow2;
    float4 mvpRow3;
    uint visibilityDescriptorIndex;
    uint barycentricDescriptorIndex;
    uint hdrStorageDescriptorIndex;
    uint hdrSampledDescriptorIndex;
    uint outputWidth;
    uint outputHeight;
    uint showEnvironment;
    uint outputMode;
    float4 cameraPosition;
    float4 cameraRightTanAspect;
    float4 cameraUpTan;
    float4 cameraForwardExposure;
    float4 sunDirectionIntensity;
    float4 sunColorEnvironment;
    uint exposureDescriptorIndex;
    uint environmentDescriptorIndex;
    uint frameConstantsDescriptorIndex;
    uint cameraCut;
    float4 exposureParameters;
    float4 exposureAdaptation;
};

[[vk::push_constant]]
FramePushData pushData;

struct PresentVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void meshMain(out vertices PresentVertex vertices[3], out indices uint3 triangles[1])
{
    SetMeshOutputCounts(3, 1);
    vertices[0].position = float4(-1.0, -1.0, 0.0, 1.0);
    vertices[1].position = float4(3.0, -1.0, 0.0, 1.0);
    vertices[2].position = float4(-1.0, 3.0, 0.0, 1.0);
    vertices[0].uv = float2(0.0, 1.0);
    vertices[1].uv = float2(2.0, 1.0);
    vertices[2].uv = float2(0.0, -1.0);
    triangles[0] = uint3(0, 1, 2);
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
float4 fragmentMain(float2 uv : TEXCOORD0) : SV_Target0
{
    Texture2D<float4> hdr = ResourceDescriptorHeap[pushData.hdrSampledDescriptorIndex];
    SamplerState sampler = SamplerDescriptorHeap[0];
    float3 color = max(hdr.SampleLevel(sampler, uv, 0.0).rgb, 0.0);
    if (pushData.outputMode == 2u)
        return float4(pq(color.r * 0.1), pq(color.g * 0.1), pq(color.b * 0.1), 1.0);
    return float4(color, 1.0);
}
