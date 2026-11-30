#ifndef ARSENAL_SCENE_COMMON_SLANG
#define ARSENAL_SCENE_COMMON_SLANG

// Shared by the compute passes that decode the cooked scene buffer: push data,
// vertex/material decoding, image-based lighting, and alpha-tested traversal.

#include "proxima_ggx.slang"
#include "ray_tracing.slang"

static const uint kInvalidIndex = 0xffffffffu;
static const float kPi = 3.14159265358979323846;

struct FramePushData
{
    uint sceneDescriptorIndex;
    uint renderScene;
    uint drawCount;
    uint wireframe;
    float4 mvpRow0;
    float4 mvpRow1;
    float4 mvpRow2;
    float4 mvpRow3;
    uint visibilityDescriptorIndex;
    uint barycentricDescriptorIndex;
    uint hdrStorageDescriptorIndex;
    uint hdrSampledDescriptorIndex;
    uint outputWidth;
    uint outputHeight;
    uint showEnvironment;
    uint outputMode;
    float4 cameraPosition;
    float4 cameraRightTanAspect;
    float4 cameraUpTan;
    float4 cameraForwardExposure;
    float4 sunDirectionIntensity;
    float4 sunColorEnvironment;
    uint exposureDescriptorIndex;
    uint environmentDescriptorIndex;
    uint frameConstantsDescriptorIndex;
    uint cameraCut;
    float4 exposureParameters;
    float4 exposureAdaptation;
};

[[vk::push_constant]]
FramePushData pushData;

uint loadByte(ByteAddressBuffer buffer, uint address)
{
    uint word = buffer.Load<uint>(address & ~3u);
    return (word >> ((address & 3u) * 8u)) & 0xffu;
}

float unpackFloat16(uint bits)
{
    float sign = (bits & 0x8000u) != 0 ? -1.0 : 1.0;
    uint exponent = (bits >> 10u) & 0x1fu;
    uint mantissa = bits & 0x3ffu;
    if (exponent == 0u)
        return sign * float(mantissa) * (1.0 / 16777216.0);
    if (exponent == 31u)
        return sign * (mantissa == 0u ? asfloat(0x7f800000u) : asfloat(0x7fc00000u));
    return sign * (1.0 + float(mantissa) * (1.0 / 1024.0)) * exp2(float(int(exponent) - 15));
}

float unpackSnorm16(uint bits)
{
    int value = int(bits << 16u) >> 16;
    return max(float(value) / 32767.0, -1.0);
}

float3 loadPosition(ByteAddressBuffer scene, uint vertexAddress, float3 minimum, float3 extent)
{
    uint packedXY = scene.Load<uint>(vertexAddress);
    uint packedZ = scene.Load<uint>(vertexAddress + 4u) & 0xffffu;
    float3 quantized = float3(float(packedXY & 0xffffu), float(packedXY >> 16u), float(packedZ)) / 65535.0;
    return minimum + quantized * extent;
}

float3 loadNormal(ByteAddressBuffer scene, uint vertexAddress)
{
    uint packedXY = scene.Load<uint>(vertexAddress + 8u);
    uint packedZW = scene.Load<uint>(vertexAddress + 12u);
    return float3(unpackSnorm16(packedXY & 0xffffu), unpackSnorm16(packedXY >> 16u),
                  unpackSnorm16(packedZW & 0xffffu));
}

float4 loadTangent(ByteAddressBuffer scene, uint vertexAddress)
{
    uint packedXY = scene.Load<uint>(vertexAddress + 16u);
    uint packedZW = scene.Load<uint>(vertexAddress + 20u);
    return float4(unpackSnorm16(packedXY & 0xffffu), unpackSnorm16(packedXY >> 16u),
                  unpackSnorm16(packedZW & 0xffffu), unpackSnorm16(packedZW >> 16u));
}

float2 loadUv(ByteAddressBuffer scene, uint vertexAddress, uint setIndex)
{
    uint packed = scene.Load<uint>(vertexAddress + (setIndex == 0u ? 24u : 28u));
    return float2(unpackFloat16(packed & 0xffffu), unpackFloat16(packed >> 16u));
}

float3 transformPoint(float4 row0, float4 row1, float4 row2, float3 point)
{
    float4 local = float4(point, 1.0);
    return float3(dot(row0, local), dot(row1, local), dot(row2, local));
}

float3 transformNormal(float4 row0, float4 row1, float4 row2, float3 normal)
{
    float3 cofactor0 = cross(row1.xyz, row2.xyz);
    float3 cofactor1 = cross(row2.xyz, row0.xyz);
    float3 cofactor2 = cross(row0.xyz, row1.xyz);
    return normalize(float3(dot(cofactor0, normal), dot(cofactor1, normal), dot(cofactor2, normal)));
}

float2 transformUv(ByteAddressBuffer scene, uint bindingAddress, float2 uv0, float2 uv1)
{
    uint setIndex = scene.Load<uint>(bindingAddress + 4u);
    float2 uv = setIndex == 1u ? uv1 : uv0;
    float2 offset = float2(asfloat(scene.Load<uint>(bindingAddress + 8u)),
                           asfloat(scene.Load<uint>(bindingAddress + 12u)));
    float2 scale = float2(asfloat(scene.Load<uint>(bindingAddress + 16u)),
                          asfloat(scene.Load<uint>(bindingAddress + 20u)));
    float rotation = asfloat(scene.Load<uint>(bindingAddress + 24u));
    float sine;
    float cosine;
    sincos(rotation, sine, cosine);
    uv *= scale;
    return float2(cosine * uv.x - sine * uv.y, sine * uv.x + cosine * uv.y) + offset;
}

bool touchesBackground(Texture2D<uint2> visibility, int2 pixel)
{
    if (pixel.x <= 0 || pixel.y <= 0 || pixel.x + 1 >= int(pushData.outputWidth) ||
        pixel.y + 1 >= int(pushData.outputHeight))
        return true;
    return visibility.Load(int3(pixel + int2(-1, 0), 0)).x == kInvalidIndex ||
           visibility.Load(int3(pixel + int2(1, 0), 0)).x == kInvalidIndex ||
           visibility.Load(int3(pixel + int2(0, -1), 0)).x == kInvalidIndex ||
           visibility.Load(int3(pixel + int2(0, 1), 0)).x == kInvalidIndex;
}

float4 sampleMaterialTexture(ByteAddressBuffer scene, uint materialAddress, uint slot,
                             float2 uv0, float2 uv1, float4 fallback)
{
    uint bindingAddress = materialAddress + 128u + slot * 32u;
    uint textureIndex = scene.Load<uint>(bindingAddress);
    if (textureIndex == kInvalidIndex)
        return fallback;
    uint samplerIndex = scene.Load<uint>(bindingAddress + 28u);
    float2 uv = transformUv(scene, bindingAddress, uv0, uv1);
    Texture2D<float4> texture = ResourceDescriptorHeap[textureIndex];
    SamplerState sampler = SamplerDescriptorHeap[samplerIndex];
    return texture.SampleGrad(sampler, uv, ddx(uv), ddy(uv));
}

float3 rotateEnvironment(float3 direction)
{
    float angle = pushData.exposureAdaptation.w;
    float sine;
    float cosine;
    sincos(angle, sine, cosine);
    return float3(cosine * direction.x - sine * direction.y,
                  sine * direction.x + cosine * direction.y, direction.z);
}

float3 environmentRadiance(float3 direction, float roughness)
{
    direction = rotateEnvironment(normalize(direction));
    if (pushData.environmentDescriptorIndex != 0u)
    {
        TextureCube<float4> specularEnvironment =
            ResourceDescriptorHeap[pushData.environmentDescriptorIndex + 2u];
        SamplerState sampler = SamplerDescriptorHeap[0];
        return max(specularEnvironment.SampleLevel(sampler, direction,
                                                    saturate(roughness) * 8.0).rgb, 0.0);
    }
    float horizon = saturate(direction.z * 0.5 + 0.5);
    float3 ground = float3(0.025, 0.022, 0.020);
    float3 sky = lerp(float3(0.12, 0.15, 0.20), float3(0.42, 0.52, 0.70), horizon);
    float gloss = lerp(192.0, 3.0, saturate(roughness));
    float key = pow(saturate(dot(direction, normalize(float3(-0.35, 0.55, 0.76)))), gloss);
    float fill = pow(saturate(dot(direction, normalize(float3(0.72, -0.24, 0.65)))), gloss * 0.45);
    float rim = pow(saturate(dot(direction, normalize(float3(-0.65, -0.62, 0.42)))), gloss * 0.65);
    return lerp(ground, sky, smoothstep(-0.12, 0.18, direction.z)) +
           key * float3(3.0, 2.8, 2.55) + fill * float3(0.65, 0.85, 1.15) +
           rim * float3(0.8, 0.35, 0.18);
}

float3 diffuseIrradiance(float3 normal)
{
    if (pushData.environmentDescriptorIndex != 0u)
    {
        TextureCube<float4> irradiance =
            ResourceDescriptorHeap[pushData.environmentDescriptorIndex + 1u];
        SamplerState sampler = SamplerDescriptorHeap[0];
        return max(irradiance.SampleLevel(sampler, rotateEnvironment(normalize(normal)), 0.0).rgb,
                   0.0);
    }
    float sky = saturate(normal.z * 0.5 + 0.5);
    return lerp(float3(0.06, 0.055, 0.05), float3(0.48, 0.58, 0.75), sky) * kPi;
}

float3 backgroundDirection(uint2 pixel)
{
    float2 uv = (float2(pixel) + 0.5) / float2(pushData.outputWidth, pushData.outputHeight);
    // The HDR framebuffer uses Vulkan's positive-height viewport orientation and
    // is flipped once by the presentation pass. Match the rasterized geometry in
    // this intermediate image so the final sky remains above the horizon.
    float2 ndc = uv * 2.0 - 1.0;
    return normalize(pushData.cameraForwardExposure.xyz +
                     pushData.cameraRightTanAspect.xyz * (ndc.x * pushData.cameraRightTanAspect.w) +
                     pushData.cameraUpTan.xyz * (ndc.y * pushData.cameraUpTan.w));
}

static const float kAnyHitAlphaMip = 2.0;

float sampleShadowAlpha(ByteAddressBuffer scene, uint instanceIndex, uint triangleIndex,
                        float2 candidateBarycentrics)
{
    uint primitiveTable = scene.Load<uint>(72u);
    uint lodTable = scene.Load<uint>(80u);
    uint vertexTable = scene.Load<uint>(88u);
    uint indexTable = scene.Load<uint>(96u);
    uint materialTable = scene.Load<uint>(136u);
    uint instanceTable = scene.Load<uint>(152u);
    uint primitiveIndex = scene.Load<uint>(instanceTable + instanceIndex * 64u + 48u);
    uint primitiveAddress = primitiveTable + primitiveIndex * 64u;
    uint primitiveVertexOffset = scene.Load<uint>(primitiveAddress + 0u);
    uint lodIndex = scene.Load<uint>(primitiveAddress + 16u);
    uint materialIndex = scene.Load<uint>(primitiveAddress + 28u);
    uint lodAddress = lodTable + lodIndex * 32u;
    uint triangleAddress = indexTable + scene.Load<uint>(lodAddress) * 4u + triangleIndex * 12u;
    uint3 vertexIndices = uint3(scene.Load<uint>(triangleAddress),
                                scene.Load<uint>(triangleAddress + 4u),
                                scene.Load<uint>(triangleAddress + 8u));
    float3 bary = float3(1.0 - candidateBarycentrics.x - candidateBarycentrics.y,
                         candidateBarycentrics.x, candidateBarycentrics.y);
    uint3 vertexAddresses = vertexTable + (primitiveVertexOffset + vertexIndices) * 32u;
    float2 uv0 = loadUv(scene, vertexAddresses.x, 0u) * bary.x +
                 loadUv(scene, vertexAddresses.y, 0u) * bary.y +
                 loadUv(scene, vertexAddresses.z, 0u) * bary.z;
    float2 uv1 = loadUv(scene, vertexAddresses.x, 1u) * bary.x +
                 loadUv(scene, vertexAddresses.y, 1u) * bary.y +
                 loadUv(scene, vertexAddresses.z, 1u) * bary.z;
    uint materialAddress = materialTable + materialIndex * 512u;
    float alpha = asfloat(scene.Load<uint>(materialAddress + 12u));
    uint bindingAddress = materialAddress + 128u;
    uint textureIndex = scene.Load<uint>(bindingAddress);
    if (textureIndex != kInvalidIndex)
    {
        uint samplerIndex = scene.Load<uint>(bindingAddress + 28u);
        float2 uv = transformUv(scene, bindingAddress, uv0, uv1);
        Texture2D<float4> texture = ResourceDescriptorHeap[textureIndex];
        SamplerState sampler = SamplerDescriptorHeap[samplerIndex];
        // A coarser mip: any-hit tests are incoherent, and mip 0 of a 2K card atlas thrashes the
        // texture cache for a cut-out that a quarter of the resolution resolves as well.
        alpha *= texture.SampleLevel(sampler, uv, kAnyHitAlphaMip).a;
    }
    return alpha - asfloat(scene.Load<uint>(materialAddress + 48u));
}

// TLAS instance masks (vulkan_context.cpp): opaque instances, and alpha-masked ones such as
// foliage cards, which GI rays include as opaque only for a fraction of rays.
static const uint kRayMaskOpaque = 0x01u;
static const uint kRayMaskAlphaMasked = 0x02u;
// The share of an alpha-masked card's area taken to be solid, for rays that skip the alpha test.
static const float kAlphaMaskedCoverage = 0.75;

// Mask for a ray that treats alpha-masked instances as solid with probability
// kAlphaMaskedCoverage, given a uniform random number u: across rays and frames this averages
// to their partial occlusion without running the alpha test.
uint stochasticAlphaMask(float u)
{
    return kRayMaskOpaque | (u < kAlphaMaskedCoverage ? kRayMaskAlphaMasked : 0u);
}

// Traces an any-hit visibility ray. Alpha-masked candidates are resolved against the
// material's base-color alpha; everything else in the TLAS is opaque.
bool traceVisibility(ByteAddressBuffer scene, RaytracingAccelerationStructure tlas, float3 origin,
                     float3 direction, float tMin, float tMax)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
    query.TraceRayInline(tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES,
                         0xff, ray);
    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            sampleShadowAlpha(scene, query.CandidateInstanceID(), query.CandidatePrimitiveIndex(),
                              query.CandidateTriangleBarycentrics()) >= 0.0)
            query.CommitNonOpaqueTriangleHit();
    }
    return query.CommittedStatus() == COMMITTED_NOTHING;
}

// A visibility ray with no alpha tests: alpha-masked instances block it when u falls under
// their coverage (stochasticAlphaMask). For rays whose result is averaged, such as GI.
bool traceVisibilityStochastic(RaytracingAccelerationStructure tlas, float3 origin, float3 direction, float tMin,
                               float tMax, float u)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
             RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(tlas,
                         RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
                             RAY_FLAG_FORCE_OPAQUE,
                         stochasticAlphaMask(u), ray);
    query.Proceed();
    return query.CommittedStatus() == COMMITTED_NOTHING;
}

// Octahedral unit-vector encoding packed as two snorm16 values.
uint packOctahedral(float3 n)
{
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1.0e-20);
    float2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0,
                                                                 n.y >= 0.0 ? 1.0 : -1.0);
    int2 q = int2(round(clamp(e, -1.0, 1.0) * 32767.0));
    return (uint(q.x) & 0xffffu) | (uint(q.y) << 16u);
}

float3 unpackOctahedral(uint packed)
{
    float2 e = float2(float(int(packed << 16u) >> 16), float(int(packed) >> 16)) / 32767.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.xy += float2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
    return normalize(n);
}

#endif
