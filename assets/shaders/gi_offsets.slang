#include "gi_common.slang"

// Hierarchical prefix offsets (Algorithm 3, lines 10-20): every probe receives a contiguous
// range of the global R2 sequence nested inside its parent's range, so the rays of any probe at
// any cascade are a contiguous - and therefore evenly distributed - segment of the sequence.

[[vk::constant_id(0)]] const uint kCascade = 3;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    GiConstants gi = loadGiConstants(frame);
    uint index = dispatchThreadId.x;
    if (index >= giProbeCount(gi, kCascade))
        return;
    RWStructuredBuffer<GiProbe> probes = ResourceDescriptorHeap[gi.probes[kCascade]];
    GiProbe probe = probes[index];
    uint offset;
    if (kCascade + 1u < kGiCascadeCount && probe.parent != kGiInvalid)
    {
        RWStructuredBuffer<GiProbe> parents = ResourceDescriptorHeap[gi.probes[min(kCascade + 1u, kGiCascadeCount - 1u)]];
        uint local;
        InterlockedAdd(parents[probe.parent].cursor, probe.rayCount, local);
        offset = parents[probe.parent].offset + local;
    }
    else
    {
        RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[gi.misc.y];
        InterlockedAdd(counters[kGiCounterRayCursor], probe.rayCount, offset);
    }
    probes[index].offset = offset;
}
