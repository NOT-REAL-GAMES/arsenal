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

float3 agxDefaultContrast(float3 value)
{
    float3 value2 = value * value;
    float3 value4 = value2 * value2;
    return 15.5 * value4 * value2 - 40.14 * value4 * value + 31.96 * value4 -
           6.868 * value2 * value + 0.4298 * value2 + 0.1191 * value - 0.00232;
}

float3 agxToneMap(float3 color)
{
    const float3x3 rec709To2020 = float3x3(
        0.6274, 0.3293, 0.0433,
        0.0691, 0.9195, 0.0113,
        0.0164, 0.0880, 0.8956);
    const float3x3 rec2020To709 = float3x3(
        1.6605, -0.5876, -0.0728,
        -0.1246, 1.1329, -0.0083,
        -0.0182, -0.1006, 1.1187);
    const float3x3 inset = float3x3(
        0.856627153315983, 0.0951212405381588, 0.0482516061458583,
        0.137318972929847, 0.761241990602591, 0.101439036467562,
        0.11189821299995, 0.0767994186031903, 0.811302368396859);
    const float3x3 outset = float3x3(
        1.1271005818144368, -0.11060664309660323, -0.016493938717834573,
        -0.1413297634984383, 1.157823702216272, -0.016493938717834257,
        -0.14132976349843826, -0.11060664309660294, 1.2519364065950405);
    const float minimumEv = -12.47393;
    const float maximumEv = 4.026069;

    color = mul(rec709To2020, max(color, 0.0));
    color = mul(inset, color);
    color = (log2(max(color, 1.0e-10)) - minimumEv) / (maximumEv - minimumEv);
    color = agxDefaultContrast(saturate(color));
    color = mul(outset, color);
    color = pow(max(color, 0.0), 2.2);
    return saturate(mul(rec2020To709, color));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (dispatchThreadId.x >= pushData.outputWidth || dispatchThreadId.y >= pushData.outputHeight)
        return;

    Texture2D<float4> hdr = ResourceDescriptorHeap[pushData.hdrSampledDescriptorIndex];
    RWTexture2D<float4> output = ResourceDescriptorHeap[pushData.hdrStorageDescriptorIndex];
    ByteAddressBuffer exposure = ResourceDescriptorHeap[pushData.exposureDescriptorIndex];
    float exposureMultiplier = asfloat(exposure.Load(1024u));
    if (!isfinite(exposureMultiplier) || exposureMultiplier <= 0.0)
        exposureMultiplier = pushData.cameraForwardExposure.w;

    float3 color = max(hdr.Load(int3(dispatchThreadId.xy, 0)).rgb, 0.0) * exposureMultiplier;
    if (pushData.outputMode == 1u)
    {
        output[dispatchThreadId.xy] = float4(color, 1.0);
        return;
    }

    color = agxToneMap(color);
    if (pushData.outputMode == 2u)
    {
        const float3x3 rec709To2020 = float3x3(
            0.627404, 0.329283, 0.043313,
            0.069097, 0.919540, 0.011362,
            0.016391, 0.088013, 0.895595);
        color = max(mul(rec709To2020, color), 0.0);
    }
    output[dispatchThreadId.xy] = float4(color, 1.0);
}
