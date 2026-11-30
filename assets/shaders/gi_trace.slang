#include "gi_common.slang"
#include "hit_shading.slang"
#include "reflection_common.slang"

// Ray splitting (Section 5): one ray per traced pixel (see giTracedPixel) in an R2 direction from its probe's
// contiguous sequence range, jittered per frame and flipped into the surface hemisphere. A hit
// at distance t in cascade n's interval (t_{n-1}, t_n] makes every lower cascade transparent
// (J = 0, beta = 1) and deposits the hit radiance with beta = 0 into cascade n; higher cascades
// receive nothing. Misses deposit the environment into the last cascade, whose interval is
// unbounded. Deposits are fixed-point atomic sums divided by the ray count when merging.

void giDeposit(GiConstants gi, uint cascade, uint slot, uint direction, float3 radiance, bool transmits)
{
    RWStructuredBuffer<uint4> accumulators = ResourceDescriptorHeap[gi.accumulators[cascade]];
    uint index = slot * giDirectionCount(cascade) + direction;
    if (transmits)
    {
        InterlockedAdd(accumulators[index].w, 1u | (1u << 16u));
        return;
    }
    uint3 fixedPoint = uint3(min(radiance * kGiRadianceScale, 4.0e9));
    if (fixedPoint.x != 0u)
        InterlockedAdd(accumulators[index].x, fixedPoint.x);
    if (fixedPoint.y != 0u)
        InterlockedAdd(accumulators[index].y, fixedPoint.y);
    if (fixedPoint.z != 0u)
        InterlockedAdd(accumulators[index].z, fixedPoint.z);
    InterlockedAdd(accumulators[index].w, 1u);
}

// GI rays run the exact alpha test only this far (world units); see main.
static const float kGiAlphaTestedDistance = 1.5;

void giSplitRay(GiConstants gi, FrameConstants frame, int lod, float3 origin, float3 direction, float hitDistance,
                float3 radiance)
{
    for (uint cascade = 0u; cascade < kGiCascadeCount; ++cascade)
    {
        bool last = cascade + 1u == kGiCascadeCount;
        bool hitHere = last || hitDistance <= giIntervalEnd(frame, lod, cascade);
        uint slot = giFind(gi, cascade, giKey(giCell(origin, lod, cascade), lod));
        if (slot != kGiInvalid)
            giDeposit(gi, cascade, slot, giDirectionIndex(direction, cascade), radiance, !hitHere);
        if (hitHere)
            return;
    }
}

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
    uint2 record = records[dispatchThreadId.y * pushData.outputWidth + dispatchThreadId.x];
    if (record.x == kGiInvalid)
        return;
    ReflectionSurface surface = loadReflectionSurface(frame.reflectionGuide, pixel);
    if (!surface.valid)
        return;

    RWStructuredBuffer<GiProbe> probes = ResourceDescriptorHeap[gi.probes[0]];
    uint sequenceIndex = probes[record.x].offset + record.y;
    float3 direction = giDecodeDirection(frac(giR2(sequenceIndex) + frame.giJitter.xy));
    if (dot(direction, surface.geometricNormal) < 0.0)
        direction = -direction;

    float3 position = reconstructWorldPosition(uint2(pixel), surface.distance);
    float pixelSpread = frame.previousCameraPositionPixelSpread.w;
    float coordinateScale = max(abs(position.x), max(abs(position.y), abs(position.z)));
    float bias = max(1.0e-4, max(coordinateScale * 2.0e-6, surface.distance * pixelSpread * 0.05));
    RayDesc ray;
    ray.Origin = position + surface.geometricNormal * bias;
    ray.Direction = direction;
    ray.TMin = bias * 0.25;
    ray.TMax = 1.0e6;

    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    // Alpha tests on foliage cards were most of this pass's cost. They run only over the first
    // stretch of the ray, where a canopy shades itself; past it each ray takes the cards as solid
    // or as absent (stochasticAlphaMask) and the probe history averages the two.
    uint maskSeed = (uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + frame.giRaySelection * 26699u) | 1u;
    maskSeed ^= maskSeed >> 16u;
    maskSeed *= 0x7feb352du;
    maskSeed ^= maskSeed >> 15u;
    maskSeed *= 0x846ca68bu;
    maskSeed ^= maskSeed >> 16u;
    bool hit = false;
    float hitT = 0.0;
    uint hitInstance = 0u;
    uint hitPrimitive = 0u;
    float2 hitBarycentrics = float2(0.0);
    RayDesc nearRay = ray;
    nearRay.TMax = min(ray.TMax, kGiAlphaTestedDistance);
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> nearQuery;
    nearQuery.TraceRayInline(frameTlas(frame), RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0xff, nearRay);
    while (nearQuery.Proceed())
    {
        if (nearQuery.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            sampleShadowAlpha(scene, nearQuery.CandidateInstanceID(), nearQuery.CandidatePrimitiveIndex(),
                              nearQuery.CandidateTriangleBarycentrics()) >= 0.0)
            nearQuery.CommitNonOpaqueTriangleHit();
    }
    if (nearQuery.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        hit = true;
        hitT = nearQuery.CommittedRayT();
        hitInstance = nearQuery.CommittedInstanceID();
        hitPrimitive = nearQuery.CommittedPrimitiveIndex();
        hitBarycentrics = nearQuery.CommittedTriangleBarycentrics();
    }
    else if (ray.TMax > nearRay.TMax)
    {
        RayDesc farRay = ray;
        farRay.TMin = nearRay.TMax;
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> farQuery;
        farQuery.TraceRayInline(frameTlas(frame), RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE,
                                stochasticAlphaMask(float(maskSeed >> 16u) / 65536.0), farRay);
        farQuery.Proceed();
        if (farQuery.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            hit = true;
            hitT = farQuery.CommittedRayT();
            hitInstance = farQuery.CommittedInstanceID();
            hitPrimitive = farQuery.CommittedPrimitiveIndex();
            hitBarycentrics = farQuery.CommittedTriangleBarycentrics();
        }
    }

    GiLodSelection lod = giSelectLod(frame, position);
    float3 radiance;
    float hitDistance;
    if (hit)
    {
        hitDistance = hitT;
        // The cone spans a c0 probe cell, the footprint this ray's radiance is averaged over.
        float coneWidth = exp2(float(lod.primary)) + hitDistance * 0.2;
        radiance = shadeSceneHit(scene, frame, ray.Origin, direction, hitDistance, hitInstance, hitPrimitive,
                                 hitBarycentrics, coneWidth,
                                 0.0, float(maskSeed & 0xffffu) / 65536.0);
    }
    else
    {
        hitDistance = 1.0e30;
        radiance = environmentRadiance(direction, frame.giParameters.w) * pushData.sunColorEnvironment.w;
    }
    radiance = isfinite(luminance(radiance)) ? max(radiance, 0.0) : float3(0.0);
    float radianceLuminance = luminance(radiance);
    if (radianceLuminance > frame.giParameters.z)
        radiance *= frame.giParameters.z / radianceLuminance;

    // Intervals are measured from the ray origin; probes are the nearest of each cascade to it.
    giSplitRay(gi, frame, lod.primary, position, direction, hitDistance, radiance);
    if (lod.secondaryWeight > 0.0)
        giSplitRay(gi, frame, lod.primary + 1, position, direction, hitDistance, radiance);
}
