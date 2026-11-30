// Builds this frame's draw list from the scene's instances (draw_list_common.slang), so scenes
// with millions of GPU instances (EXT_mesh_gpu_instancing) never need a static draw per meshlet.
//
// cullMain: one thread per instance. Frustum- and size-culls its bounds, picks the coarsest LOD
//           whose projected error stays under lodErrorPixels, and appends that LOD's meshlets
//           as batches of up to kDrawBatchMeshlets.
// expandMain: one workgroup per batch. Frustum-culls each meshlet and appends the survivors.
// finalizeMain: clamps the draw count and writes the classify pass's indirect dispatch.

#ifndef ARSENAL_INSTANCE_CULL_SLANG
#define ARSENAL_INSTANCE_CULL_SLANG

#include "draw_list_common.slang"
#include "impostor_common.slang"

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

// Scalar loads: the scene's tables are only 4-byte aligned.
float3 loadFloat3(ByteAddressBuffer scene, uint address)
{
    return float3(asfloat(scene.Load<uint>(address)), asfloat(scene.Load<uint>(address + 4u)),
                  asfloat(scene.Load<uint>(address + 8u)));
}

float4 loadFloat4(ByteAddressBuffer scene, uint address)
{
    return float4(loadFloat3(scene, address), asfloat(scene.Load<uint>(address + 12u)));
}

bool sphereOutside(float4 plane, float3 center, float radius)
{
    float length = max(sqrt(dot(plane.xyz, plane.xyz)), 1e-20);
    return (dot(plane.xyz, center) + plane.w) < -radius * length;
}

// True when a world-space sphere is at least partly inside the view frustum. The planes come
// from the view-projection rows (Gribb-Hartmann); reverse-Z infinite projection keeps only the
// near plane (z <= w), and there is no far plane. (A loop over a plane array miscompiled.)
bool sphereVisible(float3 center, float radius)
{
    return !(sphereOutside(pushData.mvpRow3 + pushData.mvpRow0, center, radius) ||
             sphereOutside(pushData.mvpRow3 - pushData.mvpRow0, center, radius) ||
             sphereOutside(pushData.mvpRow3 + pushData.mvpRow1, center, radius) ||
             sphereOutside(pushData.mvpRow3 - pushData.mvpRow1, center, radius) ||
             sphereOutside(pushData.mvpRow3 - pushData.mvpRow2, center, radius));
}

struct InstanceTransform
{
    float4 row0;
    float4 row1;
    float4 row2;
};

InstanceTransform loadInstance(ByteAddressBuffer scene, uint instanceAddress)
{
    InstanceTransform transform;
    transform.row0 = loadFloat4(scene, instanceAddress + 0u);
    transform.row1 = loadFloat4(scene, instanceAddress + 16u);
    transform.row2 = loadFloat4(scene, instanceAddress + 32u);
    return transform;
}

float3 transformPoint(InstanceTransform transform, float3 local)
{
    return float3(dot(transform.row0.xyz, local) + transform.row0.w, dot(transform.row1.xyz, local) + transform.row1.w,
                  dot(transform.row2.xyz, local) + transform.row2.w);
}

float maximumScale(InstanceTransform transform)
{
    float3 x = float3(transform.row0.x, transform.row1.x, transform.row2.x);
    float3 y = float3(transform.row0.y, transform.row1.y, transform.row2.y);
    float3 z = float3(transform.row0.z, transform.row1.z, transform.row2.z);
    return sqrt(max(dot(x, x), max(dot(y, y), dot(z, z))));
}

// Pixels per world unit at `distance` along the view.
float pixelsPerUnit(float distance)
{
    return float(pushData.outputHeight) / (2.0 * max(distance, 1e-4) * pushData.cameraUpTan.w);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cullMain(uint3 threadId: SV_DispatchThreadID)
{
    if (pushData.renderScene == 0u)
        return;
    DrawParameters parameters = loadDrawParameters(pushData.frameConstantsDescriptorIndex);
    uint instanceIndex = threadId.x;
    bool visible = false;
    bool impostorVisible = false;
    uint meshletOffset = 0u;
    uint meshletCount = 0u;
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    if (instanceIndex < parameters.instanceCount)
    {
        uint primitiveTable = scene.Load<uint>(72u);
        uint lodTable = scene.Load<uint>(80u);
        uint instanceTable = scene.Load<uint>(152u);
        uint instanceAddress = instanceTable + instanceIndex * 64u;
        InstanceTransform transform = loadInstance(scene, instanceAddress);
        uint primitiveIndex = scene.Load<uint>(instanceAddress + 48u);
        uint primitiveAddress = primitiveTable + primitiveIndex * 64u;
        float3 extent = loadFloat3(scene, primitiveAddress + 52u);
        float3 center = transformPoint(transform, loadFloat3(scene, primitiveAddress + 40u) + extent * 0.5);
        float scale = maximumScale(transform);
        // Far enough away, an instance with an impostor draws that instead of its meshlets. Every
        // primitive of the instance decides from the same impostor sphere, so they agree, and
        // only the primary one appends the impostor.
        uint instanceFlags = scene.Load<uint>(instanceAddress + 60u);
        bool useImpostor = false;
        if ((instanceFlags >> kInstanceImpostorShift) != 0u && parameters.impostorPixels > 0.0)
        {
            Impostor impostor = loadImpostor(scene, (instanceFlags >> kInstanceImpostorShift) - 1u);
            float3 impostorCenter = transformPoint(transform, impostor.center);
            float impostorRadius = impostor.radius * scale;
            float impostorDistance = length(impostorCenter - pushData.cameraPosition.xyz);
            float impostorDiameter = 2.0 * impostorRadius * pixelsPerUnit(impostorDistance);
            if (impostorDistance > impostorRadius * 1.5 && impostorDiameter < parameters.impostorPixels)
            {
                useImpostor = true;
                impostorVisible = (instanceFlags & kInstanceImpostorPrimary) != 0u &&
                                  impostorDiameter >= parameters.minimumPixels &&
                                  sphereVisible(impostorCenter, impostorRadius);
            }
        }
        float radius = 0.5 * length(extent) * scale;
        float distance = length(center - pushData.cameraPosition.xyz);
        // Distance to the nearest point of the bounds, which bounds every triangle's error.
        float surfaceDistance = max(distance - radius, 0.0);
        float projection = pixelsPerUnit(surfaceDistance);
        bool inside = surfaceDistance <= 0.0;
        if (!useImpostor && sphereVisible(center, radius) &&
            (inside || 2.0 * radius * projection >= parameters.minimumPixels))
        {
            uint lodOffset = scene.Load<uint>(primitiveAddress + 16u);
            uint lodCount = max(scene.Load<uint>(primitiveAddress + 24u), 1u);
            uint chosen = 0u;
            if (!inside)
            {
                for (uint level = lodCount - 1u; level > 0u; --level)
                {
                    float error = asfloat(scene.Load<uint>(lodTable + (lodOffset + level) * 32u + 28u));
                    if (error * scale * projection <= parameters.lodErrorPixels)
                    {
                        chosen = level;
                        break;
                    }
                }
            }
            uint lodAddress = lodTable + (lodOffset + chosen) * 32u;
            meshletOffset = scene.Load<uint>(lodAddress + 16u);
            meshletCount = scene.Load<uint>(lodAddress + 24u);
            visible = meshletCount != 0u;
        }
    }

    RWByteAddressBuffer list = ResourceDescriptorHeap[parameters.drawList];
    uint batches = visible ? (meshletCount + kDrawBatchMeshlets - 1u) / kDrawBatchMeshlets : 0u;
    // One atomic per wave: the lanes take consecutive batch slots after it.
    uint waveBatches = WaveActiveSum(batches);
    uint waveVisible = WaveActiveCountBits(visible);
    uint base = 0u;
    if (WaveIsFirstLane() && waveBatches != 0u)
    {
        list.InterlockedAdd(kDrawListExpandDispatch * 4u, waveBatches, base);
        uint ignored;
        list.InterlockedAdd(kDrawListVisibleInstances * 4u, waveVisible, ignored);
    }
    uint waveImpostors = WaveActiveCountBits(impostorVisible);
    uint impostorBase = 0u;
    if (WaveIsFirstLane() && waveImpostors != 0u)
    {
        list.InterlockedAdd(kDrawListImpostorRawCount * 4u, waveImpostors, impostorBase);
        uint ignored;
        list.InterlockedAdd(kDrawListVisibleInstances * 4u, waveImpostors, ignored);
    }
    uint impostorSlot = WaveReadLaneFirst(impostorBase) + WavePrefixCountBits(impostorVisible);
    if (impostorVisible && impostorSlot < parameters.impostorCapacity)
        list.Store(drawListImpostorAddress(parameters, impostorSlot), instanceIndex);
    base = WaveReadLaneFirst(base) + WavePrefixSum(batches);
    for (uint batch = 0u; batch < batches; ++batch)
    {
        uint slot = base + batch;
        if (slot >= parameters.batchCapacity)
            break;
        uint first = meshletOffset + batch * kDrawBatchMeshlets;
        uint count = min(kDrawBatchMeshlets, meshletCount - batch * kDrawBatchMeshlets);
        list.Store<uint2>(drawListBatchAddress(parameters, slot),
                          uint2(instanceIndex, first | ((count - 1u) << kDrawBatchFirstBits)));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void expandMain(uint threadIndex: SV_GroupIndex, uint3 groupId: SV_GroupID)
{
    DrawParameters parameters = loadDrawParameters(pushData.frameConstantsDescriptorIndex);
    RWByteAddressBuffer list = ResourceDescriptorHeap[parameters.drawList];
    if (groupId.x >= parameters.batchCapacity)
        return;
    uint2 batch = list.Load<uint2>(drawListBatchAddress(parameters, groupId.x));
    uint instanceIndex = batch.x;
    uint first = batch.y & ((1u << kDrawBatchFirstBits) - 1u);
    uint count = (batch.y >> kDrawBatchFirstBits) + 1u;
    bool visible = false;
    uint meshletIndex = first + threadIndex;
    if (threadIndex < count)
    {
        ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
        uint meshletTable = scene.Load<uint>(104u);
        uint instanceTable = scene.Load<uint>(152u);
        InstanceTransform transform = loadInstance(scene, instanceTable + instanceIndex * 64u);
        uint meshletAddress = meshletTable + meshletIndex * 80u;
        float3 center = transformPoint(transform, loadFloat3(scene, meshletAddress + 32u));
        float radius = asfloat(scene.Load<uint>(meshletAddress + 44u)) * maximumScale(transform);
        visible = sphereVisible(center, radius);
    }
    uint waveCount = WaveActiveCountBits(visible);
    uint base = 0u;
    if (WaveIsFirstLane() && waveCount != 0u)
    {
        list.InterlockedAdd(kDrawListRawCount * 4u, waveCount, base);
    }
    uint slot = WaveReadLaneFirst(base) + WavePrefixCountBits(visible);
    if (visible && slot < parameters.drawCapacity)
    {
        list.Store<uint2>(drawListDrawAddress(parameters, slot), uint2(instanceIndex, meshletIndex));
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void finalizeMain()
{
    DrawParameters parameters = loadDrawParameters(pushData.frameConstantsDescriptorIndex);
    RWByteAddressBuffer list = ResourceDescriptorHeap[parameters.drawList];
    uint count = min(list.Load<uint>(kDrawListRawCount * 4u), parameters.drawCapacity);
    list.Store(kDrawListCount * 4u, count);
    list.Store<uint3>(kDrawListClassifyDispatch * 4u, uint3((count + 63u) / 64u, 1u, 1u));
    uint impostors = min(list.Load<uint>(kDrawListImpostorRawCount * 4u), parameters.impostorCapacity);
    list.Store(kDrawListImpostorCount * 4u, impostors);
    list.Store<uint3>(kDrawListImpostorDraw * 4u,
                      uint3((impostors + kImpostorsPerGroup - 1u) / kImpostorsPerGroup, 1u, 1u));
}

#endif
