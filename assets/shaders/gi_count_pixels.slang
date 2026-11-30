#include "gi_common.slang"
#include "reflection_common.slang"

// Counts the rays each cascade-0 probe receives (one per traced pixel, primary LOD) and records
// each ray's rank within its probe for R2 index assignment (Algorithm 3, lines 4-6).

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    int2 pixel = giTracedPixel(frame, dispatchThreadId.xy);
    if (!insideOutput(pixel))
        return;
    GiConstants gi = loadGiConstants(frame);
    RWStructuredBuffer<uint2> records = ResourceDescriptorHeap[gi.misc.z];
    uint recordIndex = dispatchThreadId.y * pushData.outputWidth + dispatchThreadId.x;
    ReflectionSurface surface = loadReflectionSurface(frame.reflectionGuide, pixel);
    uint slot = kGiInvalid;
    uint rank = 0u;
    if (surface.valid)
    {
        float3 position = reconstructWorldPosition(uint2(pixel), surface.distance);
        GiLodSelection lod = giSelectLod(frame, position);
        slot = giFind(gi, 0u, giKey(giCell(position, lod.primary, 0u), lod.primary));
        if (slot != kGiInvalid)
        {
            RWStructuredBuffer<GiProbe> probes = ResourceDescriptorHeap[gi.probes[0]];
            InterlockedAdd(probes[slot].rayCount, 1u, rank);
        }
    }
    records[recordIndex] = uint2(slot, rank);
}
