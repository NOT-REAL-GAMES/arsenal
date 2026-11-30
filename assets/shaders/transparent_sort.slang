// Back-to-front ordering of the scene's transparent meshlets for the forward pass.
//
// The renderer finds the transparent meshlets (alpha-blended or transmissive materials, LOD 0)
// once at scene upload, so only those are sorted per frame. Storage layout, in uints, for N
// transparent draws and P = the next power of two >= N:
//   [0, N)            sorted draw indices, read by the forward mesh shader
//   [N, 2N)           the static list of transparent draw indices
//   [2N, 2N + 2P)     (key, draw) pairs for the multi-dispatch path
// Keys are the bitwise-inverted view depth of each meshlet's centre, so ascending keys are
// back to front; padding entries use the largest key and sort last.
//
// Up to kSharedCapacity draws are sorted by one workgroup with a bitonic network in shared
// memory (mode 0). Larger lists use a global bitonic sort: mode 1 writes the keyed pairs, mode 2
// runs one compare-exchange stage per dispatch, mode 3 writes the sorted indices.

struct SortPushData
{
    uint sceneDescriptorIndex;
    uint sortDescriptorIndex;
    uint count;
    uint paddedCount;
    uint mode;
    uint stageSize; // k: size of the bitonic sequences being merged
    uint stageStride; // j: compare-exchange distance
    uint unused;
    float4 cameraPosition;
    float4 cameraForward;
};

[[vk::push_constant]] SortPushData pushData;

static const uint kThreads = 1024u;
static const uint kSharedCapacity = 4096u;
static const uint kPaddingKey = 0xffffffffu;

groupshared uint2 sharedPairs[kSharedCapacity];

uint2 keyedDraw(ByteAddressBuffer scene, RWByteAddressBuffer storage, uint index)
{
    if (index >= pushData.count)
        return uint2(kPaddingKey, 0u);
    uint drawIndex = storage.Load<uint>((pushData.count + index) * 4u);
    uint meshletTable = scene.Load<uint>(104u);
    uint instanceTable = scene.Load<uint>(152u);
    uint drawTable = scene.Load<uint>(168u);
    uint drawAddress = drawTable + drawIndex * 8u;
    uint instanceAddress = instanceTable + scene.Load<uint>(drawAddress) * 64u;
    uint meshletAddress = meshletTable + scene.Load<uint>(drawAddress + 4u) * 80u;
    float4 local = float4(asfloat(scene.Load<uint>(meshletAddress + 32u)),
                          asfloat(scene.Load<uint>(meshletAddress + 36u)),
                          asfloat(scene.Load<uint>(meshletAddress + 40u)), 1.0);
    float3 world;
    [unroll]
    for (uint row = 0u; row < 3u; ++row)
    {
        uint rowAddress = instanceAddress + row * 16u;
        world[row] = dot(float4(asfloat(scene.Load<uint>(rowAddress)), asfloat(scene.Load<uint>(rowAddress + 4u)),
                                asfloat(scene.Load<uint>(rowAddress + 8u)),
                                asfloat(scene.Load<uint>(rowAddress + 12u))),
                         local);
    }
    float depth = max(dot(world - pushData.cameraPosition.xyz, pushData.cameraForward.xyz), 0.0);
    // Ties (and padding) are broken by draw index so the order is deterministic.
    return uint2(~asuint(depth), drawIndex);
}

bool pairLess(uint2 a, uint2 b)
{
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void main(uint3 threadId : SV_DispatchThreadID, uint3 localId : SV_GroupThreadID)
{
    if (pushData.count == 0u)
        return;
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    RWByteAddressBuffer storage = ResourceDescriptorHeap[pushData.sortDescriptorIndex];
    uint pairsAddress = pushData.count * 8u;

    if (pushData.mode == 0u)
    {
        uint lane = localId.x;
        uint padded = pushData.paddedCount;
        for (uint index = lane; index < padded; index += kThreads)
            sharedPairs[index] = keyedDraw(scene, storage, index);
        GroupMemoryBarrierWithGroupSync();
        for (uint size = 2u; size <= padded; size <<= 1u)
        {
            for (uint stride = size >> 1u; stride > 0u; stride >>= 1u)
            {
                for (uint index = lane; index < padded; index += kThreads)
                {
                    uint partner = index ^ stride;
                    if (partner > index)
                    {
                        bool ascending = (index & size) == 0u;
                        uint2 a = sharedPairs[index];
                        uint2 b = sharedPairs[partner];
                        if (pairLess(b, a) == ascending)
                        {
                            sharedPairs[index] = b;
                            sharedPairs[partner] = a;
                        }
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
        for (uint index = lane; index < pushData.count; index += kThreads)
            storage.Store(index * 4u, sharedPairs[index].y);
        return;
    }

    uint index = threadId.x;
    if (index >= pushData.paddedCount)
        return;
    if (pushData.mode == 1u)
    {
        storage.Store2(pairsAddress + index * 8u, keyedDraw(scene, storage, index));
    }
    else if (pushData.mode == 2u)
    {
        uint partner = index ^ pushData.stageStride;
        if (partner > index)
        {
            bool ascending = (index & pushData.stageSize) == 0u;
            uint2 a = storage.Load2(pairsAddress + index * 8u);
            uint2 b = storage.Load2(pairsAddress + partner * 8u);
            if (pairLess(b, a) == ascending)
            {
                storage.Store2(pairsAddress + index * 8u, b);
                storage.Store2(pairsAddress + partner * 8u, a);
            }
        }
    }
    else if (index < pushData.count)
    {
        storage.Store(index * 4u, storage.Load2(pairsAddress + index * 8u).y);
    }
}
