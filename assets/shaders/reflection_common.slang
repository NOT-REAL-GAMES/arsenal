#ifndef ARSENAL_REFLECTION_COMMON_SLANG
#define ARSENAL_REFLECTION_COMMON_SLANG

// Shared helpers for the stochastic ray-traced reflection passes:
//   reflection_trace     one GGX-sampled ray per pixel, shaded at the hit
//   reflection_temporal  reprojected accumulation with neighborhood-clamped history
//   reflection_filter    edge-aware a-trous iteration (step 1)
//   reflection_composite second a-trous iteration (step 2), added into the HDR target

#include "scene_common.slang"

struct ReflectionSurface
{
    float3 shadingNormal;
    float3 geometricNormal;
    float roughness;
    float distance;
    bool valid;
};

ReflectionSurface decodeReflectionGuide(uint4 guide)
{
    ReflectionSurface surface;
    surface.valid = guide.z != 0xffffffffu;
    surface.shadingNormal = surface.valid ? unpackOctahedral(guide.x) : float3(0.0, 0.0, 1.0);
    surface.geometricNormal = surface.valid ? unpackOctahedral(guide.y) : float3(0.0, 0.0, 1.0);
    surface.roughness = surface.valid ? asfloat(guide.z) : 1.0;
    surface.distance = surface.valid ? asfloat(guide.w) : 0.0;
    return surface;
}

ReflectionSurface loadReflectionSurface(uint descriptor, int2 pixel)
{
    RWTexture2D<uint4> guide = ResourceDescriptorHeap[descriptor];
    return decodeReflectionGuide(guide[pixel]);
}

bool insideOutput(int2 pixel)
{
    return all(pixel >= int2(0)) && pixel.x < int(pushData.outputWidth) &&
           pixel.y < int(pushData.outputHeight);
}

// The guide stores distance along the pixel's primary ray, so positions are rebuilt
// exactly the way backgroundDirection() generates camera rays.
float3 reconstructWorldPosition(uint2 pixel, float distance)
{
    return pushData.cameraPosition.xyz + backgroundDirection(pixel) * distance;
}

uint hashPcg(uint value)
{
    uint state = value * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// A per-pixel random offset advanced by the R2 low-discrepancy sequence each frame, so the
// temporal accumulator sees well-stratified samples instead of independent white noise.
float2 reflectionRandom(uint2 pixel, uint frameIndex)
{
    uint seed = hashPcg(pixel.x + hashPcg(pixel.y));
    float2 offset = float2(float(seed & 0xffffu), float(seed >> 16u)) / 65536.0;
    return frac(offset + float(frameIndex & 0xffffu) * float2(0.7548776662, 0.5698402910));
}

float luminance(float3 color)
{
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

// Edge-stopping weight between two surfaces for spatial and temporal reuse.
float surfaceSimilarity(ReflectionSurface center, ReflectionSurface other, float normalPower)
{
    if (!other.valid)
        return 0.0;
    float normalWeight = pow(saturate(dot(center.shadingNormal, other.shadingNormal)), normalPower);
    float depthWeight = exp(-abs(center.distance - other.distance) / max(center.distance * 0.02, 1.0e-4));
    float roughnessWeight = exp(-abs(center.roughness - other.roughness) * 16.0);
    return normalWeight * depthWeight * roughnessWeight;
}

// How far the spatial filter may spread for a surface. Near-mirror surfaces reflect a
// single direction, need no spatial reuse, and would visibly blur if filtered.
float reflectionFilterScale(float roughness)
{
    return saturate((roughness - 0.06) * 3.0);
}

// One 5x5 a-trous iteration over the B3-spline kernel, guided by normals, depth, and
// roughness. A wider kernel is used while temporal history is still short.
float3 filterReflection(RWTexture2D<float4> source, uint guideDescriptor, int2 pixel,
                        ReflectionSurface center, int stepSize)
{
    float4 centerValue = source[pixel];
    float scale = reflectionFilterScale(center.roughness);
    if (scale <= 0.0)
        return centerValue.rgb;
    float historyBoost = 1.0 + 2.0 * saturate(1.0 - centerValue.a / 8.0);
    int step = max(1, int(round(float(stepSize) * (0.5 + 1.5 * scale) * historyBoost)));
    static const float kKernel[3] = { 0.375, 0.25, 0.0625 };
    float3 sum = 0.0;
    float weightSum = 0.0;
    for (int y = -2; y <= 2; ++y)
    {
        for (int x = -2; x <= 2; ++x)
        {
            int2 tap = pixel + int2(x, y) * step;
            if (!insideOutput(tap))
                continue;
            ReflectionSurface other = (x == 0 && y == 0) ? center : loadReflectionSurface(guideDescriptor, tap);
            float weight = kKernel[abs(x)] * kKernel[abs(y)] * surfaceSimilarity(center, other, 64.0);
            if (weight <= 0.0)
                continue;
            sum += source[tap].rgb * weight;
            weightSum += weight;
        }
    }
    return weightSum > 0.0 ? sum / weightSum : centerValue.rgb;
}

#endif
