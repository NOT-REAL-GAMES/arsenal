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

float loadEdge(Texture2D<float4> edges, int2 pixel, uint channel)
{
    if (pixel.x < 0 || pixel.y < 0 || pixel.x >= int(pushData.outputWidth) ||
        pixel.y >= int(pushData.outputHeight))
        return 0.0;
    float2 edge = edges.Load(int3(pixel, 0)).rg;
    return channel == 0u ? edge.x : edge.y;
}

float searchLength(Texture2D<float4> edges, int2 origin, int2 step, uint channel)
{
    float length = 0.0;
    [unroll]
    for (int index = 1; index <= 24; ++index)
    {
        if (loadEdge(edges, origin + step * index, channel) < 0.05)
            break;
        length += 1.0;
    }
    return length;
}

float areaWeight(Texture2D<float4> edges, int2 origin, int2 negativeStep,
                 int2 positiveStep, uint channel)
{
    float strength = loadEdge(edges, origin, channel);
    if (strength < 0.05)
        return 0.0;
    float negativeLength = searchLength(edges, origin, negativeStep, channel);
    float positiveLength = searchLength(edges, origin, positiveStep, channel);
    // Preserve meaningful coverage on long silhouettes. The previous inverse
    // falloff reduced a 32-pixel edge to roughly five percent coverage, which
    // left high-contrast geometry visibly stair-stepped.
    float normalizedSpan = saturate((negativeLength + positiveLength) / 48.0);
    return strength * lerp(0.48, 0.34, normalizedSpan);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (dispatchThreadId.x >= pushData.outputWidth || dispatchThreadId.y >= pushData.outputHeight)
        return;

    int2 pixel = int2(dispatchThreadId.xy);
    Texture2D<float4> edges = ResourceDescriptorHeap[pushData.hdrSampledDescriptorIndex];
    RWTexture2D<float4> weights = ResourceDescriptorHeap[pushData.hdrStorageDescriptorIndex];

    float left = areaWeight(edges, pixel, int2(0, -1), int2(0, 1), 0u);
    float right = areaWeight(edges, pixel + int2(1, 0), int2(0, -1), int2(0, 1), 0u);
    float top = areaWeight(edges, pixel, int2(-1, 0), int2(1, 0), 1u);
    float bottom = areaWeight(edges, pixel + int2(0, 1), int2(-1, 0), int2(1, 0), 1u);
    weights[pixel] = float4(left, right, top, bottom);
}
