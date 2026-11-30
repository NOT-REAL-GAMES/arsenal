#include "gi_common.slang"

// Inserts the nearest cascade-n probe (same LOD) of every cascade n-1 probe (Algorithm 1, line 8).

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
    int4 coordinate = children[index].coordinate;
    float3 position = giProbePosition(coordinate.xyz, coordinate.w, kCascade - 1u);
    giInsert(gi, kCascade, giKey(giCell(position, coordinate.w, kCascade), coordinate.w));
}
