// Bins this frame's draws (instance_cull.slang) for compute and hybrid rasterization (Nanite's
// split): one thread per draw appends it to the hardware list or the compute list. The task
// shader draws the hardware list and the compute rasterizer is dispatched indirectly over the
// compute list. Dispatched indirectly over the draw count.

#include "compute_raster_common.slang"

struct FramePushData
{
    uint sceneDescriptorIndex;
    uint renderScene;
    uint meshletCount;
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
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    uint drawIndex = threadId.x;
    if (pushData.renderScene == 0u)
        return;
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    RasterParameters parameters = loadRasterParameters(pushData.frameConstantsDescriptorIndex);
    RWByteAddressBuffer lists = ResourceDescriptorHeap[parameters.drawLists];
    uint drawCount = drawListCount(pushData.frameConstantsDescriptorIndex);
    uint kind = drawIndex < drawCount
                    ? classifyDraw(scene, pushData.frameConstantsDescriptorIndex, drawIndex, parameters,
                                   pushData.cameraPosition.xyz, pushData.cameraUpTan.w, pushData.outputHeight)
                    : kDrawSkipped;
    // One atomic per wave and list: the lanes take consecutive slots after it.
    bool hardware = kind == kDrawHardware;
    bool compute = kind == kDrawCompute;
    uint hardwareCount = WaveActiveCountBits(hardware);
    uint computeCount = WaveActiveCountBits(compute);
    uint hardwareBase = 0u;
    uint computeBase = 0u;
    if (WaveIsFirstLane())
    {
        if (hardwareCount != 0u)
            lists.InterlockedAdd(kRasterListHardwareCount * 4u, hardwareCount, hardwareBase);
        if (computeCount != 0u)
        {
            lists.InterlockedAdd(kRasterListComputeDispatch * 4u, computeCount, computeBase);
            // Enables the resolve pass's indirect draw.
            if (computeBase == 0u)
                lists.Store(kRasterListResolveDraw * 4u, 1u);
        }
    }
    hardwareBase = WaveReadLaneFirst(hardwareBase);
    computeBase = WaveReadLaneFirst(computeBase);
    if (hardware)
    {
        uint slot = hardwareBase + WavePrefixCountBits(hardware);
        lists.Store((kRasterListHeaderWords + slot) * 4u, drawIndex);
    }
    else if (compute)
    {
        uint slot = computeBase + WavePrefixCountBits(compute);
        lists.Store((kRasterListHeaderWords + kRasterListCapacity + slot) * 4u, drawIndex);
    }
}
