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

[[vk::push_constant]] FramePushData pushData;

groupshared uint histogram[256];
groupshared uint offsets[256];

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    if (pushData.renderScene == 0u || pushData.drawCount == 0u)
        return;
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    RWByteAddressBuffer sorted = ResourceDescriptorHeap[pushData.barycentricDescriptorIndex];
    uint count = pushData.drawCount;
    uint keyA = count * 4u;
    uint indexB = count * 8u;
    uint keyB = count * 12u;
    uint meshletTable = scene.Load<uint>(104u);
    uint instanceTable = scene.Load<uint>(152u);
    uint drawTable = scene.Load<uint>(168u);
    for (uint drawIndex = 0u; drawIndex < count; ++drawIndex)
    {
        uint drawAddress = drawTable + drawIndex * 8u;
        uint instanceIndex = scene.Load<uint>(drawAddress);
        uint meshletIndex = scene.Load<uint>(drawAddress + 4u);
        uint instanceAddress = instanceTable + instanceIndex * 64u;
        uint meshletAddress = meshletTable + meshletIndex * 80u;
        float3 center = float3(asfloat(scene.Load<uint>(meshletAddress + 32u)),
                               asfloat(scene.Load<uint>(meshletAddress + 36u)),
                               asfloat(scene.Load<uint>(meshletAddress + 40u)));
        float4 local = float4(center, 1.0);
        float3 world = float3(
            dot(float4(asfloat(scene.Load<uint>(instanceAddress)),
                       asfloat(scene.Load<uint>(instanceAddress + 4u)),
                       asfloat(scene.Load<uint>(instanceAddress + 8u)),
                       asfloat(scene.Load<uint>(instanceAddress + 12u))), local),
            dot(float4(asfloat(scene.Load<uint>(instanceAddress + 16u)),
                       asfloat(scene.Load<uint>(instanceAddress + 20u)),
                       asfloat(scene.Load<uint>(instanceAddress + 24u)),
                       asfloat(scene.Load<uint>(instanceAddress + 28u))), local),
            dot(float4(asfloat(scene.Load<uint>(instanceAddress + 32u)),
                       asfloat(scene.Load<uint>(instanceAddress + 36u)),
                       asfloat(scene.Load<uint>(instanceAddress + 40u)),
                       asfloat(scene.Load<uint>(instanceAddress + 44u))), local));
        float depth = max(dot(world - pushData.cameraPosition.xyz,
                              pushData.cameraForwardExposure.xyz), 0.0);
        sorted.Store(drawIndex * 4u, drawIndex);
        sorted.Store(keyA + drawIndex * 4u, ~asuint(depth));
    }

    for (uint pass = 0u; pass < 4u; ++pass)
    {
        bool sourceA = (pass & 1u) == 0u;
        uint sourceIndices = sourceA ? 0u : indexB;
        uint sourceKeys = sourceA ? keyA : keyB;
        uint destinationIndices = sourceA ? indexB : 0u;
        uint destinationKeys = sourceA ? keyB : keyA;
        for (uint bucket = 0u; bucket < 256u; ++bucket)
            histogram[bucket] = 0u;
        uint shift = pass * 8u;
        for (uint index = 0u; index < count; ++index)
        {
            uint key = sorted.Load<uint>(sourceKeys + index * 4u);
            histogram[(key >> shift) & 0xffu]++;
        }
        uint prefix = 0u;
        for (uint bucket = 0u; bucket < 256u; ++bucket)
        {
            offsets[bucket] = prefix;
            prefix += histogram[bucket];
        }
        for (uint index = 0u; index < count; ++index)
        {
            uint key = sorted.Load<uint>(sourceKeys + index * 4u);
            uint bucket = (key >> shift) & 0xffu;
            uint destination = offsets[bucket]++;
            sorted.Store(destinationIndices + destination * 4u,
                         sorted.Load<uint>(sourceIndices + index * 4u));
            sorted.Store(destinationKeys + destination * 4u, key);
        }
    }
}
