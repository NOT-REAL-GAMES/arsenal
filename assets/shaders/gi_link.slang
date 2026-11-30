#include "gi_common.slang"

// Links every cascade n-1 probe to its cascade-n parent and accumulates ray counts upwards
// (Algorithm 3, lines 7-9).

[[vk::constant_id(0)]] const uint kCascade = 1;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    GiConstants gi = loadGiConstants(frame);
    uint index = dispatchThreadId.x;
    if (index >= giProbeCount(gi, kCascade - 1u))
        return;
    RWStructuredBuffer<GiProbe> children = ResourceDescriptorHeap[gi.probes[kCascade - 1u]];
    RWStructuredBuffer<GiProbe> parents = ResourceDescriptorHeap[gi.probes[kCascade]];
    GiProbe child = children[index];
    float3 position = giProbePosition(child.coordinate.xyz, child.coordinate.w, kCascade - 1u);
    uint parent = giFind(gi, kCascade, giKey(giCell(position, child.coordinate.w, kCascade), child.coordinate.w));
    children[index].parent = parent;
    if (parent != kGiInvalid)
        InterlockedAdd(parents[parent].rayCount, child.rayCount);
}
