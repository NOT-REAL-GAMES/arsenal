#include "gi_common.slang"

// Gives every occupied hash entry of one cascade a dense probe slot. Running this as its own pass
// keeps insertion lockless: no thread ever waits for another to publish a slot.

[[vk::constant_id(0)]] const uint kCascade = 0;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    GiConstants gi = loadGiConstants(frame);
    uint entry = dispatchThreadId.x;
    if (entry > gi.hashMask[kCascade])
        return;
    RWStructuredBuffer<uint64_t> keys = ResourceDescriptorHeap[gi.hashKeys[kCascade]];
    uint64_t key = keys[entry];
    if (key == kGiEmptyKey)
        return;
    RWStructuredBuffer<uint> slots = ResourceDescriptorHeap[gi.hashSlots[kCascade]];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[gi.misc.y];
    uint slot;
    InterlockedAdd(counters[kCascade], 1u, slot);
    if (slot >= gi.probeCapacity[kCascade])
    {
        slots[entry] = kGiInvalid;
        InterlockedAdd(counters[kGiCounterProbeOverflow], 1u);
        return;
    }
    slots[entry] = slot;
    RWStructuredBuffer<GiProbe> probes = ResourceDescriptorHeap[gi.probes[kCascade]];
    GiProbe probe;
    probe.coordinate = giDecodeKey(key);
    probe.rayCount = 0u;
    probe.cursor = 0u;
    probe.offset = 0u;
    probe.parent = kGiInvalid;
    probes[slot] = probe;
}
