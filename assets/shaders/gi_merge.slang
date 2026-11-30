#include "gi_common.slang"

// Top-down cascade merge (Eq. 7) with one workgroup per probe. Each direction's interval is
// J = sum / count and beta = transmitted / count; directions that received no rays are ignored.
// The radiance beyond the interval is the sparse trilinear interpolation, over the existing
// parent probes, of the parent cascade's pre-averaged cones, so
//   I_n(p, w) = J_n(p, w) + beta_n(p, w) * Interp(A_{n+1})(p, w).
// Cascades above 0 store only A_n, the average of each group of four child directions, since
// that is all the next merge reads. Cascade 0 instead projects I_0 to cosine-convolved SH and
// accumulates it over frames per world-space probe.
// Accumulators are cleared as they are consumed, so they are zero at the start of every frame.

[[vk::constant_id(0)]] const uint kCascade = 0;

static const uint kGroupSize = 64u;
static const uint kGroupsPerRow = 1024u;

groupshared uint sharedParentSlot[8];
groupshared float sharedParentWeight[8];
groupshared float4 sharedValues[kGroupSize];
groupshared float3 sharedProjection[9 * kGiBaseDirectionCount];
groupshared uint sharedHistorySlot;
groupshared float sharedHistoryLimit;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    GiConstants gi = loadGiConstants(frame);
    uint probeIndex = groupId.y * kGroupsPerRow + groupId.x;
    if (probeIndex >= giProbeCount(gi, kCascade))
        return;
    uint lane = localId.x;
    RWStructuredBuffer<GiProbe> probes = ResourceDescriptorHeap[gi.probes[kCascade]];
    int4 coordinate = probes[probeIndex].coordinate;
    bool hasParent = kCascade + 1u < kGiCascadeCount;
    uint parentCascade = min(kCascade + 1u, kGiCascadeCount - 1u);

    if (lane < 8u)
    {
        uint slot = kGiInvalid;
        float weight = 0.0;
        if (hasParent)
        {
            float3 position = giProbePosition(coordinate.xyz, coordinate.w, kCascade);
            float3 continuous = position / giProbeSpacing(coordinate.w, parentCascade) - 0.5;
            int3 base = int3(floor(continuous));
            float3 fraction = continuous - float3(base);
            int3 corner = int3(lane & 1u, (lane >> 1u) & 1u, lane >> 2u);
            float3 axisWeight = lerp(1.0 - fraction, fraction, float3(corner));
            slot = giFind(gi, parentCascade, giKey(base + corner, coordinate.w));
            weight = slot == kGiInvalid ? 0.0 : axisWeight.x * axisWeight.y * axisWeight.z;
        }
        sharedParentSlot[lane] = slot;
        sharedParentWeight[lane] = weight;
    }
    GroupMemoryBarrierWithGroupSync();

    uint directionCount = giDirectionCount(kCascade);
    RWStructuredBuffer<uint4> accumulators = ResourceDescriptorHeap[gi.accumulators[kCascade]];
    RWStructuredBuffer<uint2> parentMerged = ResourceDescriptorHeap[gi.merged[parentCascade]];
    for (uint first = 0u; first < directionCount; first += kGroupSize)
    {
        uint direction = first + lane;
        float4 value = 0.0;
        if (direction < directionCount)
        {
            uint index = probeIndex * directionCount + direction;
            uint4 sum = accumulators[index];
            uint rays = sum.w & 0xffffu;
            if (rays > 0u)
            {
                float inverse = 1.0 / float(rays);
                float3 interval = float3(sum.xyz) * (inverse / kGiRadianceScale);
                float transmittance = float(sum.w >> 16u) * inverse;
                float3 beyond = 0.0;
                if (hasParent && transmittance > 0.0)
                {
                    float3 weighted = 0.0;
                    float weightSum = 0.0;
                    for (uint corner = 0u; corner < 8u; ++corner)
                    {
                        float weight = sharedParentWeight[corner];
                        if (weight <= 0.0)
                            continue;
                        float4 cone = giUnpackHalf4(parentMerged[sharedParentSlot[corner] * directionCount + direction]);
                        if (cone.w <= 0.0)
                            continue;
                        weighted += cone.rgb * weight;
                        weightSum += weight;
                    }
                    beyond = weightSum > 0.0 ? weighted / weightSum : 0.0;
                }
                value = float4(interval + transmittance * beyond, 1.0);
            }
            // Most upper-cascade directions receive no ray; only rewrite the ones that did.
            if (any(sum != 0u))
                accumulators[index] = uint4(0u);
        }
        sharedValues[lane] = value;
        GroupMemoryBarrierWithGroupSync();
        if (kCascade > 0u && (lane & 3u) == 0u && direction < directionCount)
        {
            float4 total = sharedValues[lane] + sharedValues[lane + 1u] + sharedValues[lane + 2u] + sharedValues[lane + 3u];
            float4 averaged = total.w > 0.0 ? float4(total.rgb / total.w, 1.0) : float4(0.0);
            RWStructuredBuffer<uint2> merged = ResourceDescriptorHeap[gi.merged[kCascade]];
            merged[probeIndex * (directionCount / 4u) + direction / 4u] = giPackHalf4(averaged);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (kCascade == 0u)
    {
        // Directions that received no ray this frame take the mean of those that did: treating
        // them as black would darken probes covering only a few pixels. Below-surface directions
        // are among them, and barely affect irradiance around the surface normal.
        float4 covered = 0.0;
        for (uint direction = 0u; direction < kGiBaseDirectionCount; ++direction)
            covered += sharedValues[direction];
        float3 fill = covered.w > 0.0 ? covered.rgb / covered.w : float3(0.0);

        // One lane per direction projects it onto the 9 SH bases; nine lanes then sum.
        if (lane < kGiBaseDirectionCount)
        {
            float4 radiance = sharedValues[lane];
            float basis[9];
            giShBasis(giDirectionFromIndex(lane, 0u), basis);
            for (uint coefficient = 0u; coefficient < 9u; ++coefficient)
                sharedProjection[coefficient * kGiBaseDirectionCount + lane] =
                    (radiance.w > 0.0 ? radiance.rgb : fill) * basis[coefficient];
        }
        // World-space temporal accumulation: blend with this probe's value from last frame,
        // found by key in last frame's hashmap. A probe new to this LOD is seeded from the
        // overlapping probe of the neighbouring LODs with a small weight, so LOD transitions
        // under camera motion do not restart from a single noisy frame.
        if (lane == 0u)
        {
            float countLimit = 1.0e30;
            uint previous = giFindPrevious(frame, gi, giKey(coordinate.xyz, coordinate.w));
            if (previous == kGiInvalid)
            {
                float3 position = giProbePosition(coordinate.xyz, coordinate.w, 0u);
                for (int offset = 1; offset >= -1 && previous == kGiInvalid; offset -= 2)
                {
                    int lod = coordinate.w + offset;
                    previous = giFindPrevious(frame, gi, giKey(giCell(position, lod, 0u), lod));
                }
                countLimit = 4.0;
            }
            sharedHistorySlot = previous;
            sharedHistoryLimit = countLimit;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < 9u)
        {
            float3 coefficient = 0.0;
            for (uint direction = 0u; direction < kGiBaseDirectionCount; ++direction)
                coefficient += sharedProjection[lane * kGiBaseDirectionCount + direction];
            // Equal-area bins: every direction subtends 4 pi / 32 steradians.
            coefficient *= kGiShCosineLobe[lane] * (4.0 * kPi / float(kGiBaseDirectionCount));

            float historyCount = 0.0;
            float3 history = 0.0;
            uint previous = sharedHistorySlot;
            if (previous != kGiInvalid)
            {
                RWStructuredBuffer<uint2> previousIrradiance = ResourceDescriptorHeap[gi.previous.z];
                historyCount = min(giUnpackHalf4(previousIrradiance[previous * 9u]).w, sharedHistoryLimit);
                history = giUnpackHalf4(previousIrradiance[previous * 9u + lane]).rgb;
            }
            // With ray subsampling a probe can receive no ray in a frame: it then keeps its
            // history, or stays empty (count 0, skipped by the gather) if it has none.
            float count;
            float3 blended;
            if (covered.w <= 0.0)
            {
                count = historyCount;
                blended = history;
            }
            else
            {
                count = min(historyCount + 1.0, max(frame.giJitter.z, 1.0));
                blended = historyCount > 0.0 ? lerp(history, coefficient, 1.0 / count) : coefficient;
            }
            // Half-precision SH (9 x RGB + the history count) halves the gather's memory traffic.
            RWStructuredBuffer<uint2> irradiance = ResourceDescriptorHeap[gi.misc.x];
            blended = isfinite(blended.x + blended.y + blended.z) ? clamp(blended, -60000.0, 60000.0) : float3(0.0);
            irradiance[probeIndex * 9u + lane] = giPackHalf4(float4(blended, count));
        }
    }
}
