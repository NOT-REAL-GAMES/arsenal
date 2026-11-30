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

groupshared uint sharedBins[256];

// Bins are counted in shared memory and flushed with one global atomic per non-empty bin.
// Atomics straight to the global histogram serialize when most of the screen falls into a
// few bins (one surface filling the view), which cost over a millisecond at 1440p.
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
    sharedBins[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    bool metered = dispatchThreadId.x < pushData.outputWidth && dispatchThreadId.y < pushData.outputHeight;
    // Meter scene surfaces, not the presentation background. This prevents an
    // object occupying a small part of the frame from being blown out by black
    // background pixels and keeps F2 from changing exposure with IBL unchanged.
    if (metered && pushData.renderScene != 0u)
    {
        Texture2D<uint2> visibility = ResourceDescriptorHeap[pushData.visibilityDescriptorIndex];
        metered = visibility.Load(int3(dispatchThreadId.xy, 0)).x != 0xffffffffu;
    }
    if (metered)
    {
        Texture2D<float4> hdr = ResourceDescriptorHeap[pushData.hdrSampledDescriptorIndex];
        float3 color = max(hdr.Load(int3(dispatchThreadId.xy, 0)).rgb, 0.0);
        float luminance = dot(color, float3(0.2126, 0.7152, 0.0722));
        if (!isfinite(luminance))
            luminance = 0.0;
        float normalizedLog = saturate((log2(max(luminance, 1.0e-6)) + 12.0) / 28.0);
        uint bin = min(uint(normalizedLog * 255.0), 255u);
        InterlockedAdd(sharedBins[bin], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    uint count = sharedBins[groupIndex];
    if (count != 0u)
    {
        RWByteAddressBuffer state = ResourceDescriptorHeap[pushData.exposureDescriptorIndex];
        state.InterlockedAdd(groupIndex * 4u, count);
    }
}
