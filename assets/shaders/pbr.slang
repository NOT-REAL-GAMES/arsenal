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
    uint rayTracingDescriptorIndex;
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
        alpha *= texture.SampleLevel(sampler, uv, 0.0).a;
    }
    return alpha - asfloat(scene.Load<uint>(materialAddress + 48u));
}

float traceSunVisibility(ByteAddressBuffer scene, float3 worldPosition, float3 geometricNormal,
                         float3 light)
{
    if (!sceneHasTlas(pushData.rayTracingDescriptorIndex) || pushData.cameraPosition.w < 0.5)
        return 1.0;
    RaytracingAccelerationStructure tlas = loadSceneTlas(pushData.rayTracingDescriptorIndex);
    const uint rayFlags = RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
                          RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
    RayDesc ray;
    float coordinateScale = max(abs(worldPosition.x),
                                max(abs(worldPosition.y), abs(worldPosition.z)));
    float pixelFootprint = max(length(ddx(worldPosition)), length(ddy(worldPosition)));
    float bias = max(1.0e-4, max(coordinateScale * 2.0e-6, pixelFootprint * 0.02));
    // A normal map is a shading perturbation, not a displaced surface. Offsetting
    // along it can put the ray origin below the actual triangle and make every
    // sample self-shadow. Always leave from the light-facing geometric side.
    float3 offsetNormal = dot(geometricNormal, light) >= 0.0
                              ? geometricNormal
                              : -geometricNormal;
    ray.Origin = worldPosition + offsetNormal * bias;
    ray.Direction = light;
    ray.TMin = bias * 0.25;
    ray.TMax = 1.0e6;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
             RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
    query.TraceRayInline(tlas, rayFlags, 0xff, ray);
    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            sampleShadowAlpha(scene, query.CandidateInstanceID(),
                              query.CandidatePrimitiveIndex(),
                              query.CandidateTriangleBarycentrics()) >= 0.0)
            query.CommitNonOpaqueTriangleHit();
    }
    return query.CommittedStatus() == COMMITTED_NOTHING ? 1.0 : 0.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint2 pixel = dispatchThreadId.xy;
    if (pixel.x >= pushData.outputWidth || pixel.y >= pushData.outputHeight)
        return;
    Texture2D<uint2> visibilityImage = ResourceDescriptorHeap[pushData.visibilityDescriptorIndex];
    Texture2D<float2> barycentricImage = ResourceDescriptorHeap[pushData.barycentricDescriptorIndex];
    RWTexture2D<float4> hdrImage = ResourceDescriptorHeap[pushData.hdrStorageDescriptorIndex];
    uint2 visibility = visibilityImage.Load(int3(pixel, 0));
    if (pushData.renderScene == 0u || visibility.x == kInvalidIndex)
    {
        float3 background = pushData.showEnvironment != 0u
                                ? environmentRadiance(backgroundDirection(pixel), 0.0) *
                                      pushData.sunColorEnvironment.w
                                : float3(0.0);
        hdrImage[pixel] = float4(background, 1.0);
        return;
    }

    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    uint primitiveTable = scene.Load<uint>(72u);
    uint vertexTable = scene.Load<uint>(88u);
    uint meshletTable = scene.Load<uint>(104u);
    uint meshletVertexTable = scene.Load<uint>(112u);
    uint meshletTriangleTable = scene.Load<uint>(120u);
    uint materialCount = scene.Load<uint>(128u);
    uint materialTable = scene.Load<uint>(136u);
    uint instanceTable = scene.Load<uint>(152u);

    uint instanceAddress = instanceTable + visibility.x * 64u;
    float4 worldRow0 = float4(asfloat(scene.Load<uint>(instanceAddress + 0u)),
                              asfloat(scene.Load<uint>(instanceAddress + 4u)),
                              asfloat(scene.Load<uint>(instanceAddress + 8u)),
                              asfloat(scene.Load<uint>(instanceAddress + 12u)));
    float4 worldRow1 = float4(asfloat(scene.Load<uint>(instanceAddress + 16u)),
                              asfloat(scene.Load<uint>(instanceAddress + 20u)),
                              asfloat(scene.Load<uint>(instanceAddress + 24u)),
                              asfloat(scene.Load<uint>(instanceAddress + 28u)));
    float4 worldRow2 = float4(asfloat(scene.Load<uint>(instanceAddress + 32u)),
                              asfloat(scene.Load<uint>(instanceAddress + 36u)),
                              asfloat(scene.Load<uint>(instanceAddress + 40u)),
                              asfloat(scene.Load<uint>(instanceAddress + 44u)));
    uint primitiveIndex = scene.Load<uint>(instanceAddress + 48u);
    uint meshletIndex = visibility.y >> 8u;
    uint triangleIndex = visibility.y & 0xffu;
    uint meshletAddress = meshletTable + meshletIndex * 80u;
    uint meshletVertexOffset = scene.Load<uint>(meshletAddress + 0u);
    uint meshletTriangleOffset = scene.Load<uint>(meshletAddress + 8u);
    uint triangleAddress = meshletTriangleTable + meshletTriangleOffset + triangleIndex * 3u;
    uint3 localIndices = uint3(loadByte(scene, triangleAddress), loadByte(scene, triangleAddress + 1u),
                               loadByte(scene, triangleAddress + 2u));
    uint3 vertexIndices = uint3(
        scene.Load<uint>(meshletVertexTable + (meshletVertexOffset + localIndices.x) * 4u),
        scene.Load<uint>(meshletVertexTable + (meshletVertexOffset + localIndices.y) * 4u),
        scene.Load<uint>(meshletVertexTable + (meshletVertexOffset + localIndices.z) * 4u));
    uint primitiveAddress = primitiveTable + primitiveIndex * 64u;
    uint primitiveVertexOffset = scene.Load<uint>(primitiveAddress + 0u);
    uint materialIndex = scene.Load<uint>(primitiveAddress + 28u);
    float3 minimum = float3(asfloat(scene.Load<uint>(primitiveAddress + 40u)),
                            asfloat(scene.Load<uint>(primitiveAddress + 44u)),
                            asfloat(scene.Load<uint>(primitiveAddress + 48u)));
    float3 extent = float3(asfloat(scene.Load<uint>(primitiveAddress + 52u)),
                           asfloat(scene.Load<uint>(primitiveAddress + 56u)),
                           asfloat(scene.Load<uint>(primitiveAddress + 60u)));
    uint3 addresses = (primitiveVertexOffset + vertexIndices) * 32u + vertexTable;
    float2 storedBary = barycentricImage.Load(int3(pixel, 0));
    float3 bary = float3(storedBary, max(0.0, 1.0 - storedBary.x - storedBary.y));
    float3 localPosition = loadPosition(scene, addresses.x, minimum, extent) * bary.x +
                           loadPosition(scene, addresses.y, minimum, extent) * bary.y +
                           loadPosition(scene, addresses.z, minimum, extent) * bary.z;
    float3 localNormal = normalize(loadNormal(scene, addresses.x) * bary.x +
                                   loadNormal(scene, addresses.y) * bary.y +
                                   loadNormal(scene, addresses.z) * bary.z);
    float4 localTangent = loadTangent(scene, addresses.x) * bary.x +
                          loadTangent(scene, addresses.y) * bary.y +
                          loadTangent(scene, addresses.z) * bary.z;
    float2 uv0 = loadUv(scene, addresses.x, 0u) * bary.x + loadUv(scene, addresses.y, 0u) * bary.y +
                 loadUv(scene, addresses.z, 0u) * bary.z;
    float2 uv1 = loadUv(scene, addresses.x, 1u) * bary.x + loadUv(scene, addresses.y, 1u) * bary.y +
                 loadUv(scene, addresses.z, 1u) * bary.z;
    float3 worldPosition = transformPoint(worldRow0, worldRow1, worldRow2, localPosition);
    float3 geometricNormal = transformNormal(worldRow0, worldRow1, worldRow2, localNormal);
    float3 normal = geometricNormal;
    float3 tangent = normalize(transformPoint(float4(worldRow0.xyz, 0.0), float4(worldRow1.xyz, 0.0),
                                              float4(worldRow2.xyz, 0.0), localTangent.xyz));
    tangent = normalize(tangent - normal * dot(normal, tangent));
    float3 bitangent = cross(normal, tangent) * (localTangent.w < 0.0 ? -1.0 : 1.0);

    float4 baseColor = float4(1.0);
    float3 emissive = float3(0.0);
    float metallic = 1.0;
    float roughness = 1.0;
    float normalScale = 1.0;
    float occlusionStrength = 1.0;
    float ior = 1.5;
    float3 specularColor = float3(1.0);
    float specularFactor = 1.0;
    float clearcoat = 0.0;
    float clearcoatRoughness = 0.0;
    float clearcoatNormalScale = 1.0;
    uint flags = 0u;
    if (materialIndex < materialCount)
    {
        uint materialAddress = materialTable + materialIndex * 512u;
        baseColor = float4(asfloat(scene.Load<uint>(materialAddress + 0u)),
                           asfloat(scene.Load<uint>(materialAddress + 4u)),
                           asfloat(scene.Load<uint>(materialAddress + 8u)),
                           asfloat(scene.Load<uint>(materialAddress + 12u)));
        float4 emissiveFactor = float4(asfloat(scene.Load<uint>(materialAddress + 16u)),
                                       asfloat(scene.Load<uint>(materialAddress + 20u)),
                                       asfloat(scene.Load<uint>(materialAddress + 24u)),
                                       asfloat(scene.Load<uint>(materialAddress + 28u)));
        metallic = asfloat(scene.Load<uint>(materialAddress + 32u));
        roughness = asfloat(scene.Load<uint>(materialAddress + 36u));
        normalScale = asfloat(scene.Load<uint>(materialAddress + 40u));
        occlusionStrength = asfloat(scene.Load<uint>(materialAddress + 44u));
        ior = asfloat(scene.Load<uint>(materialAddress + 52u));
        specularColor = float3(asfloat(scene.Load<uint>(materialAddress + 80u)),
                               asfloat(scene.Load<uint>(materialAddress + 84u)),
                               asfloat(scene.Load<uint>(materialAddress + 88u)));
        specularFactor = asfloat(scene.Load<uint>(materialAddress + 92u));
        clearcoat = asfloat(scene.Load<uint>(materialAddress + 96u));
        clearcoatRoughness = asfloat(scene.Load<uint>(materialAddress + 100u));
        clearcoatNormalScale = asfloat(scene.Load<uint>(materialAddress + 104u));
        flags = scene.Load<uint>(materialAddress + 112u);
        baseColor *= sampleMaterialTexture(scene, materialAddress, 0u, uv0, uv1, float4(1.0));
        float4 mr = sampleMaterialTexture(scene, materialAddress, 1u, uv0, uv1, float4(1.0));
        roughness *= mr.g;
        metallic *= mr.b;
        float2 mappedNormalXY = sampleMaterialTexture(scene, materialAddress, 2u, uv0, uv1,
                                                      float4(0.5, 0.5, 1.0, 1.0)).xy * 2.0 - 1.0;
        float3 mappedNormal = float3(mappedNormalXY,
                                    sqrt(saturate(1.0 - dot(mappedNormalXY, mappedNormalXY))));
        mappedNormal.xy *= normalScale;
        normal = normalize(tangent * mappedNormal.x + bitangent * mappedNormal.y +
                           normal * mappedNormal.z);
        float ao = sampleMaterialTexture(scene, materialAddress, 3u, uv0, uv1, float4(1.0)).r;
        occlusionStrength = lerp(1.0, ao, occlusionStrength);
        emissive = emissiveFactor.rgb * emissiveFactor.a *
                   sampleMaterialTexture(scene, materialAddress, 4u, uv0, uv1, float4(1.0)).rgb;
        clearcoat *= sampleMaterialTexture(scene, materialAddress, 5u, uv0, uv1, float4(1.0)).r;
        clearcoatRoughness *=
            sampleMaterialTexture(scene, materialAddress, 6u, uv0, uv1, float4(1.0)).g;
        specularFactor *= sampleMaterialTexture(scene, materialAddress, 10u, uv0, uv1, float4(1.0)).a;
        specularColor *= sampleMaterialTexture(scene, materialAddress, 11u, uv0, uv1, float4(1.0)).rgb;
    }

    if ((flags & 8u) != 0u)
    {
        hdrImage[pixel] = float4(baseColor.rgb, baseColor.a);
        return;
    }
    float3 view = normalize(pushData.cameraPosition.xyz - worldPosition);
    if ((flags & 4u) != 0u && dot(geometricNormal, view) < 0.0)
    {
        geometricNormal = -geometricNormal;
        normal = -normal;
    }
    roughness = clamp(roughness, 0.045, 1.0);
    metallic = saturate(metallic);
    bool silhouettePixel = touchesBackground(visibilityImage, int2(pixel));
    // Increase microfacet roughness when the shading normal changes by more
    // than a pixel. This filters grazing-angle GGX highlights that otherwise
    // collapse into bright, unstable silhouette pixels.
    float3 normalDx = ddx(normal);
    float3 normalDy = ddy(normal);
    float normalVariance = 0.5 * (dot(normalDx, normalDx) + dot(normalDy, normalDy));
    normalVariance = isfinite(normalVariance) ? min(normalVariance, 0.25) : 0.0;
    roughness = sqrt(saturate(roughness * roughness + normalVariance));
    if (silhouettePixel)
        roughness = max(roughness, 0.25);
    float dielectricF0 = pow((ior - 1.0) / max(ior + 1.0, 1.0e-3), 2.0);
    float3 f0 = lerp(dielectricF0 * specularFactor * specularColor, baseColor.rgb, metallic);
    float3 diffuseColor = baseColor.rgb * (1.0 - metallic);
    float noV = saturate(dot(normal, view));

    float3 light = normalize(pushData.sunDirectionIntensity.xyz);
    float3 halfVector = normalize(view + light);
    float voH = saturate(dot(view, halfVector));
    ProximaDirectBrdf sunBrdf =
        evaluateProximaDirect(normal, view, light, diffuseColor, f0, roughness);
    float3 direct = (sunBrdf.diffuse + sunBrdf.specular) * sunBrdf.noL *
                    pushData.sunColorEnvironment.rgb *
                    pushData.sunDirectionIntensity.w;
    float sunVisibility = traceSunVisibility(scene, worldPosition, geometricNormal, light);

    float3 reflection = reflect(-view, normal);
    float3 iblFresnel = proximaFresnelSchlick(noV, f0);
    float3 environmentSpecular;
    if (pushData.environmentDescriptorIndex != 0u)
    {
        Texture2D<float2> brdfLut =
            ResourceDescriptorHeap[pushData.environmentDescriptorIndex + 3u];
        SamplerState sampler = SamplerDescriptorHeap[0];
        float2 splitSum = brdfLut.SampleLevel(sampler, float2(noV, roughness), 0.0);
        environmentSpecular = environmentRadiance(reflection, roughness) *
                              (f0 * splitSum.x + splitSum.y);
    }
    else
    {
        environmentSpecular = environmentRadiance(reflection, roughness) *
                              (iblFresnel * (1.0 - 0.45 * roughness) + 0.04 * roughness);
    }
    float3 environmentDiffuse = diffuseIrradiance(normal) * diffuseColor / kPi;
    float3 indirect = (environmentDiffuse * (1.0 - iblFresnel) + environmentSpecular) *
                      occlusionStrength * pushData.sunColorEnvironment.w;
    if (clearcoat > 0.0)
    {
        uint materialAddress = materialTable + materialIndex * 512u;
        float2 clearcoatMappedXY = sampleMaterialTexture(scene, materialAddress, 7u, uv0, uv1,
                                                         float4(0.5, 0.5, 1.0, 1.0)).xy * 2.0 - 1.0;
        float3 clearcoatMapped = float3(
            clearcoatMappedXY, sqrt(saturate(1.0 - dot(clearcoatMappedXY, clearcoatMappedXY))));
        clearcoatMapped.xy *= clearcoatNormalScale;
        float3 clearcoatNormal = normalize(tangent * clearcoatMapped.x + bitangent * clearcoatMapped.y +
                                           normal * clearcoatMapped.z);
        float3 clearcoatDx = ddx(clearcoatNormal);
        float3 clearcoatDy = ddy(clearcoatNormal);
        float clearcoatVariance =
            0.5 * (dot(clearcoatDx, clearcoatDx) + dot(clearcoatDy, clearcoatDy));
        clearcoatVariance = isfinite(clearcoatVariance) ? min(clearcoatVariance, 0.25) : 0.0;
        float filteredClearcoatRoughness =
            sqrt(saturate(clearcoatRoughness * clearcoatRoughness + clearcoatVariance));
        filteredClearcoatRoughness = clamp(filteredClearcoatRoughness, 0.045, 1.0);
        if (silhouettePixel)
            filteredClearcoatRoughness = max(filteredClearcoatRoughness, 0.25);
        float coatNoV = saturate(dot(clearcoatNormal, view));
        float coatNoL = saturate(dot(clearcoatNormal, light));
        float coatNoH = saturate(dot(clearcoatNormal, halfVector));
        float3 coatF = proximaFresnelSchlick(voH, float3(0.04));
        float coat = proximaDistributionGgx(coatNoH, filteredClearcoatRoughness) *
                     proximaVisibilitySmithGgx(coatNoV, coatNoL,
                                               filteredClearcoatRoughness);
        direct = direct * (1.0 - clearcoat * coatF) +
                 clearcoat * coat * coatF * coatNoL * pushData.sunColorEnvironment.rgb *
                     pushData.sunDirectionIntensity.w;
        float3 coatReflection = reflect(-view, clearcoatNormal);
        indirect = indirect * (1.0 - clearcoat * proximaFresnelSchlick(coatNoV, float3(0.04))) +
                   clearcoat * environmentRadiance(coatReflection, filteredClearcoatRoughness) *
                       proximaFresnelSchlick(coatNoV, float3(0.04)) *
                       pushData.sunColorEnvironment.w;
    }
    // Visibility applies to every direct-light lobe, including clearcoat.
    direct *= sunVisibility;
    float3 color = direct + indirect + emissive;
    if (pushData.wireframe != 0u)
    {
        float edge = saturate(min(bary.x, min(bary.y, bary.z)) * 36.0);
        color = lerp(float3(0.95, 0.98, 1.0), color, edge);
    }
    hdrImage[pixel] = float4(max(color, 0.0), baseColor.a);
}
