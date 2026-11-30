#include "gi_common.slang"
#include "reflection_common.slang"

// Final gather: sparse trilinear interpolation of cascade-0 SH irradiance over the probes that
// exist around the pixel (weights renormalized over present probes), blended across the LOD
// overlap band, then modulated by the PBR pass's diffuse albedo and added to the HDR target.
//
// The ratio of gathered to unoccluded environment irradiance also scales the cubemap-derived
// specular the PBR pass deferred to here, so prefiltered reflections darken in occluded areas
// and brighten where bounced light exceeds the sky's. The ratio is stored in the diffuse-albedo
// alpha for the reflection tracer, which applies it to the image-based lighting at its hits.

// Gathers from this frame's probes, or with usePrevious from last frame's, which covers probes
// that this frame dropped for lack of pool space.
float4 giGatherIrradiance(FrameConstants frame, GiConstants gi, float3 position, float3 normal, int lod,
                          bool usePrevious)
{
    RWStructuredBuffer<uint2> irradiance = ResourceDescriptorHeap[usePrevious ? gi.previous.z : gi.misc.x];
    float3 continuous = position / giProbeSpacing(lod, 0u) - 0.5;
    int3 base = int3(floor(continuous));
    float3 fraction = continuous - float3(base);
    float basis[9];
    giShBasis(normal, basis);
    float3 sum = 0.0;
    float weightSum = 0.0;
    for (uint corner = 0u; corner < 8u; ++corner)
    {
        int3 offset = int3(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
        float3 axisWeight = lerp(1.0 - fraction, fraction, float3(offset));
        float weight = axisWeight.x * axisWeight.y * axisWeight.z;
        if (weight <= 1.0e-6)
            continue;
        uint64_t key = giKey(base + offset, lod);
        uint slot = usePrevious ? giFindPrevious(frame, gi, key) : giFind(gi, 0u, key);
        if (slot == kGiInvalid || giUnpackHalf4(irradiance[slot * 9u]).w <= 0.0)
            continue;
        float3 value = 0.0;
        for (uint coefficient = 0u; coefficient < 9u; ++coefficient)
            value += giUnpackHalf4(irradiance[slot * 9u + coefficient]).rgb * basis[coefficient];
        sum += max(value, 0.0) * weight;
        weightSum += weight;
    }
    return float4(weightSum > 0.0 ? sum / weightSum : float3(0.0), weightSum);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    int2 pixel = int2(dispatchThreadId.xy);
    if (!insideOutput(pixel))
        return;
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    ReflectionSurface surface = loadReflectionSurface(frame.reflectionGuide, pixel);
    if (!surface.valid)
        return;
    GiConstants gi = loadGiConstants(frame);
    float3 position = reconstructWorldPosition(uint2(pixel), surface.distance);
    GiLodSelection lod = giSelectLod(frame, position);
    float3 normal = surface.shadingNormal;
    float3 irradiance = 0.0;
    bool covered = false;
    for (uint pass = 0u; pass < 2u && !covered; ++pass)
    {
        bool usePrevious = pass == 1u;
        float4 primary = giGatherIrradiance(frame, gi, position, normal, lod.primary, usePrevious);
        float4 secondary = lod.secondaryWeight > 0.0
                               ? giGatherIrradiance(frame, gi, position, normal, lod.primary + 1, usePrevious)
                               : float4(0.0);
        if (primary.w > 0.0 && secondary.w > 0.0)
            irradiance = lerp(primary.rgb, secondary.rgb, lod.secondaryWeight);
        else if (primary.w > 0.0 || secondary.w > 0.0)
            irradiance = primary.w > 0.0 ? primary.rgb : secondary.rgb;
        covered = primary.w > 0.0 || secondary.w > 0.0;
    }
    float3 environment = diffuseIrradiance(normal) * pushData.sunColorEnvironment.w;
    // Only when neither this frame nor the last had probes here (a pool overflow on a newly
    // visible surface) does the pixel fall back to unoccluded image-based irradiance.
    if (!covered)
        irradiance = environment;
    float ratio = clamp(luminance(irradiance) / max(luminance(environment), 1.0e-4), 0.0, frame.giJitter.w);

    RWTexture2D<float4> albedo = ResourceDescriptorHeap[frame.diffuseAlbedo];
    RWTexture2D<float4> deferredSpecular = ResourceDescriptorHeap[frame.environmentSpecular];
    RWTexture2D<float4> hdrImage = ResourceDescriptorHeap[pushData.hdrStorageDescriptorIndex];
    float4 weight = albedo[pixel];
    float4 color = hdrImage[pixel];
    color.rgb += irradiance * weight.rgb + deferredSpecular[pixel].rgb * ratio;
    hdrImage[pixel] = color;
    albedo[pixel] = float4(weight.rgb, ratio);
}
