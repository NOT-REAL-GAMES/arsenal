// Builds one level of the occlusion HZB (instance_cull.slang) per dispatch: level 0 from the
// visibility depth, each further level from the one before. Every texel keeps the minimum, which
// under reverse-Z is the farthest depth it covers. The level comes in FramePushData.meshletCount.
#include "instance_cull.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void hzbMain(uint3 threadId: SV_DispatchThreadID)
{
    OcclusionParameters occlusion = loadOcclusionParameters(pushData.frameConstantsDescriptorIndex);
    if (occlusion.buffer == 0u)
        return;
    uint level = pushData.meshletCount;
    uint2 extent = hzbLevelExtent(level);
    if (any(threadId.xy >= extent))
        return;
    RWByteAddressBuffer buffer = ResourceDescriptorHeap[occlusion.buffer];
    float farthest = 1.0e30;
    if (level == 0u)
    {
        Texture2D<float> depth = ResourceDescriptorHeap[occlusion.depth];
        uint2 source = uint2(pushData.outputWidth, pushData.outputHeight);
        for (uint y = 0u; y < 2u; ++y)
            for (uint x = 0u; x < 2u; ++x)
                farthest = min(farthest, depth.Load(int3(min(threadId.xy * 2u + uint2(x, y), source - 1u), 0)));
    }
    else
    {
        uint2 source = hzbLevelExtent(level - 1u);
        uint sourceBase = hzbLevelOffset(occlusion, level - 1u);
        for (uint y = 0u; y < 2u; ++y)
            for (uint x = 0u; x < 2u; ++x)
            {
                uint2 texel = min(threadId.xy * 2u + uint2(x, y), source - 1u);
                farthest = min(farthest, asfloat(buffer.Load((sourceBase + texel.y * source.x + texel.x) * 4u)));
            }
    }
    buffer.Store((hzbLevelOffset(occlusion, level) + threadId.y * extent.x + threadId.x) * 4u, asuint(farthest));
}
