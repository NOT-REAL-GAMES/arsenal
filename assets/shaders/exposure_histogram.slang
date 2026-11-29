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

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (dispatchThreadId.x >= pushData.outputWidth || dispatchThreadId.y >= pushData.outputHeight)
        return;

    // Meter scene surfaces, not the presentation background. This prevents an
    // object occupying a small part of the frame from being blown out by black
    // background pixels and keeps F2 from changing exposure with IBL unchanged.
    if (pushData.renderScene != 0u)
    {
        Texture2D<uint2> visibility = ResourceDescriptorHeap[pushData.visibilityDescriptorIndex];
        if (visibility.Load(int3(dispatchThreadId.xy, 0)).x == 0xffffffffu)
            return;
    }

    Texture2D<float4> hdr = ResourceDescriptorHeap[pushData.hdrSampledDescriptorIndex];
    RWByteAddressBuffer state = ResourceDescriptorHeap[pushData.exposureDescriptorIndex];
    float3 color = max(hdr.Load(int3(dispatchThreadId.xy, 0)).rgb, 0.0);
    float luminance = dot(color, float3(0.2126, 0.7152, 0.0722));
    if (!isfinite(luminance))
        luminance = 0.0;
    float normalizedLog = saturate((log2(max(luminance, 1.0e-6)) + 12.0) / 28.0);
    uint bin = min(uint(normalizedLog * 255.0), 255u);
    state.InterlockedAdd(bin * 4u, 1u);
}
