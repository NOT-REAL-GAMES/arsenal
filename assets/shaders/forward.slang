#include "proxima_ggx.slang"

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

[[vk::push_constant]] FramePushData pushData;

struct Payload { uint unused; };
struct Vertex
{
    float4 position : SV_Position;
    float3 worldPosition : POSITION0;
    float3 normal : NORMAL0;
    float4 tangent : TANGENT0;
    float2 uv0 : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
};
struct Primitive { uint materialIndex : MATERIAL0; };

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
    if (exponent == 0u) return sign * float(mantissa) * (1.0 / 16777216.0);
    if (exponent == 31u) return sign * (mantissa == 0u ? asfloat(0x7f800000u) : asfloat(0x7fc00000u));
    return sign * (1.0 + float(mantissa) / 1024.0) * exp2(float(int(exponent) - 15));
}
float unpackSnorm16(uint bits)
{
    int value = int(bits << 16u) >> 16;
    return max(float(value) / 32767.0, -1.0);
}
float3 transformPoint(float4 row0, float4 row1, float4 row2, float3 point)
{
    float4 value = float4(point, 1.0);
    return float3(dot(row0, value), dot(row1, value), dot(row2, value));
}
float3 transformDirection(float4 row0, float4 row1, float4 row2, float3 direction)
{
    return normalize(float3(dot(row0.xyz, direction), dot(row1.xyz, direction),
                            dot(row2.xyz, direction)));
}
float3 transformNormal(float4 row0, float4 row1, float4 row2, float3 normal)
{
    return normalize(float3(dot(cross(row1.xyz, row2.xyz), normal),
                            dot(cross(row2.xyz, row0.xyz), normal),
                            dot(cross(row0.xyz, row1.xyz), normal)));
}

[shader("amplification")]
[numthreads(1, 1, 1)]
void taskMain(uint threadIndex : SV_GroupIndex)
{
    Payload payload;
    payload.unused = 0u;
    if (threadIndex == 0u && pushData.renderScene != 0u)
        DispatchMesh(pushData.drawCount, 1, 1, payload);
}

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void meshMain(uint threadIndex : SV_GroupIndex, uint3 groupId : SV_GroupID,
              in payload Payload payload,
              out vertices Vertex vertices[64], out indices uint3 triangles[124],
              out primitives Primitive primitiveData[124])
{
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    uint primitiveTable = scene.Load<uint>(72u);
    uint vertexTable = scene.Load<uint>(88u);
    uint meshletTable = scene.Load<uint>(104u);
    uint meshletVertexTable = scene.Load<uint>(112u);
    uint meshletTriangleTable = scene.Load<uint>(120u);
    uint materialTable = scene.Load<uint>(136u);
    uint instanceTable = scene.Load<uint>(152u);
    uint drawTable = scene.Load<uint>(168u);
    ByteAddressBuffer sortedDraws = ResourceDescriptorHeap[pushData.barycentricDescriptorIndex];
    uint drawAddress = drawTable + sortedDraws.Load<uint>(groupId.x * 4u) * 8u;
    uint instanceIndex = scene.Load<uint>(drawAddress);
    uint meshletIndex = scene.Load<uint>(drawAddress + 4u);
    uint instanceAddress = instanceTable + instanceIndex * 64u;
    uint meshletAddress = meshletTable + meshletIndex * 80u;
    uint primitiveIndex = scene.Load<uint>(meshletAddress + 24u);
    uint primitiveAddress = primitiveTable + primitiveIndex * 64u;
    uint materialIndex = scene.Load<uint>(primitiveAddress + 28u);
    uint materialAddress = materialTable + materialIndex * 512u;
    uint flags = scene.Load<uint>(materialAddress + 112u);
    float transmission = asfloat(scene.Load<uint>(materialAddress + 56u));
    uint lodLevel = scene.Load<uint>(meshletAddress + 28u);
    if (((flags & 2u) == 0u && transmission <= 0.0) || lodLevel != 0u)
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    uint vertexCount = scene.Load<uint>(meshletAddress + 16u);
    uint triangleCount = scene.Load<uint>(meshletAddress + 20u);
    SetMeshOutputCounts(vertexCount, triangleCount);

    float4 row0 = float4(asfloat(scene.Load<uint>(instanceAddress)),
                         asfloat(scene.Load<uint>(instanceAddress + 4u)),
                         asfloat(scene.Load<uint>(instanceAddress + 8u)),
                         asfloat(scene.Load<uint>(instanceAddress + 12u)));
    float4 row1 = float4(asfloat(scene.Load<uint>(instanceAddress + 16u)),
                         asfloat(scene.Load<uint>(instanceAddress + 20u)),
                         asfloat(scene.Load<uint>(instanceAddress + 24u)),
                         asfloat(scene.Load<uint>(instanceAddress + 28u)));
    float4 row2 = float4(asfloat(scene.Load<uint>(instanceAddress + 32u)),
                         asfloat(scene.Load<uint>(instanceAddress + 36u)),
                         asfloat(scene.Load<uint>(instanceAddress + 40u)),
                         asfloat(scene.Load<uint>(instanceAddress + 44u)));
    uint primitiveVertexOffset = scene.Load<uint>(primitiveAddress);
    float3 minimum = float3(asfloat(scene.Load<uint>(primitiveAddress + 40u)),
                            asfloat(scene.Load<uint>(primitiveAddress + 44u)),
                            asfloat(scene.Load<uint>(primitiveAddress + 48u)));
    float3 extent = float3(asfloat(scene.Load<uint>(primitiveAddress + 52u)),
                           asfloat(scene.Load<uint>(primitiveAddress + 56u)),
                           asfloat(scene.Load<uint>(primitiveAddress + 60u)));
    uint meshletVertexOffset = scene.Load<uint>(meshletAddress);
    if (threadIndex < vertexCount)
    {
        uint localVertex = scene.Load<uint>(meshletVertexTable + (meshletVertexOffset + threadIndex) * 4u);
        uint vertexAddress = vertexTable + (primitiveVertexOffset + localVertex) * 32u;
        uint packedXY = scene.Load<uint>(vertexAddress);
        uint packedZ = scene.Load<uint>(vertexAddress + 4u);
        float3 localPosition = minimum + float3(float(packedXY & 0xffffu),
                                                float(packedXY >> 16u),
                                                float(packedZ & 0xffffu)) / 65535.0 * extent;
        uint packedNormalXY = scene.Load<uint>(vertexAddress + 8u);
        uint packedNormalZ = scene.Load<uint>(vertexAddress + 12u);
        float3 localNormal = float3(unpackSnorm16(packedNormalXY & 0xffffu),
                                    unpackSnorm16(packedNormalXY >> 16u),
                                    unpackSnorm16(packedNormalZ & 0xffffu));
        uint packedTangentXY = scene.Load<uint>(vertexAddress + 16u);
        uint packedTangentZW = scene.Load<uint>(vertexAddress + 20u);
        float4 localTangent = float4(unpackSnorm16(packedTangentXY & 0xffffu),
                                     unpackSnorm16(packedTangentXY >> 16u),
                                     unpackSnorm16(packedTangentZW & 0xffffu),
                                     unpackSnorm16(packedTangentZW >> 16u));
        float3 worldPosition = transformPoint(row0, row1, row2, localPosition);
        vertices[threadIndex].worldPosition = worldPosition;
        vertices[threadIndex].position = float4(dot(pushData.mvpRow0, float4(worldPosition, 1.0)),
                                                dot(pushData.mvpRow1, float4(worldPosition, 1.0)),
                                                dot(pushData.mvpRow2, float4(worldPosition, 1.0)),
                                                dot(pushData.mvpRow3, float4(worldPosition, 1.0)));
        vertices[threadIndex].normal = transformNormal(row0, row1, row2, localNormal);
        vertices[threadIndex].tangent = float4(transformDirection(row0, row1, row2, localTangent.xyz),
                                               localTangent.w);
        uint uv0 = scene.Load<uint>(vertexAddress + 24u);
        uint uv1 = scene.Load<uint>(vertexAddress + 28u);
        vertices[threadIndex].uv0 = float2(unpackFloat16(uv0 & 0xffffu), unpackFloat16(uv0 >> 16u));
        vertices[threadIndex].uv1 = float2(unpackFloat16(uv1 & 0xffffu), unpackFloat16(uv1 >> 16u));
    }
    if (threadIndex < triangleCount)
    {
        uint triangleAddress = meshletTriangleTable + scene.Load<uint>(meshletAddress + 8u) +
                               threadIndex * 3u;
        triangles[threadIndex] = uint3(loadByte(scene, triangleAddress),
                                       loadByte(scene, triangleAddress + 1u),
                                       loadByte(scene, triangleAddress + 2u));
        primitiveData[threadIndex].materialIndex = materialIndex;
    }
}

float2 transformUv(ByteAddressBuffer scene, uint bindingAddress, float2 uv0, float2 uv1)
{
    float2 uv = scene.Load<uint>(bindingAddress + 4u) == 1u ? uv1 : uv0;
    float2 offset = float2(asfloat(scene.Load<uint>(bindingAddress + 8u)),
                           asfloat(scene.Load<uint>(bindingAddress + 12u)));
    float2 scale = float2(asfloat(scene.Load<uint>(bindingAddress + 16u)),
                          asfloat(scene.Load<uint>(bindingAddress + 20u)));
    float angle = asfloat(scene.Load<uint>(bindingAddress + 24u));
    float sine, cosine;
    sincos(angle, sine, cosine);
    uv *= scale;
    return float2(cosine * uv.x - sine * uv.y, sine * uv.x + cosine * uv.y) + offset;
}
float4 sampleSlot(ByteAddressBuffer scene, uint materialAddress, uint slot, float2 uv0, float2 uv1,
                  float4 fallback)
{
    uint bindingAddress = materialAddress + 128u + slot * 32u;
    uint textureIndex = scene.Load<uint>(bindingAddress);
    if (textureIndex == kInvalidIndex) return fallback;
    Texture2D<float4> texture = ResourceDescriptorHeap[textureIndex];
    SamplerState sampler = SamplerDescriptorHeap[scene.Load<uint>(bindingAddress + 28u)];
    return texture.Sample(sampler, transformUv(scene, bindingAddress, uv0, uv1));
}
float3 rotateEnvironmentDirection(float3 direction)
{
    float sine, cosine;
    sincos(pushData.exposureAdaptation.w, sine, cosine);
    return float3(cosine * direction.x - sine * direction.y,
                  sine * direction.x + cosine * direction.y, direction.z);
}
float3 environment(float3 direction, float roughness)
{
    direction = rotateEnvironmentDirection(normalize(direction));
    if (pushData.environmentDescriptorIndex != 0u)
    {
        TextureCube<float4> cube = ResourceDescriptorHeap[pushData.environmentDescriptorIndex + 2u];
        SamplerState sampler = SamplerDescriptorHeap[0];
        return cube.SampleLevel(sampler, direction, roughness * 8.0).rgb;
    }
    return lerp(float3(0.04, 0.045, 0.05), float3(0.45, 0.55, 0.72),
                saturate(direction.z * 0.5 + 0.5));
}
float3 environmentDiffuse(float3 normal)
{
    normal = rotateEnvironmentDirection(normalize(normal));
    if (pushData.environmentDescriptorIndex != 0u)
    {
        TextureCube<float4> cube = ResourceDescriptorHeap[pushData.environmentDescriptorIndex + 1u];
        SamplerState sampler = SamplerDescriptorHeap[0];
        return max(cube.SampleLevel(sampler, normal, 0.0).rgb, 0.0);
    }
    return lerp(float3(0.06, 0.055, 0.05), float3(0.48, 0.58, 0.75),
                saturate(normal.z * 0.5 + 0.5)) * kPi;
}

[shader("fragment")]
float4 fragmentMain(Vertex input, float3 barycentrics : SV_Barycentrics,
                    nointerpolation uint materialIndex : MATERIAL0) : SV_Target0
{
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    uint materialAddress = scene.Load<uint>(136u) + materialIndex * 512u;
    float4 baseColor = float4(asfloat(scene.Load<uint>(materialAddress)),
                              asfloat(scene.Load<uint>(materialAddress + 4u)),
                              asfloat(scene.Load<uint>(materialAddress + 8u)),
                              asfloat(scene.Load<uint>(materialAddress + 12u)));
    baseColor *= sampleSlot(scene, materialAddress, 0u, input.uv0, input.uv1, float4(1.0));
    if (baseColor.a <= 1.0e-4) discard;
    float4 mr = sampleSlot(scene, materialAddress, 1u, input.uv0, input.uv1, float4(1.0));
    float metallic = saturate(asfloat(scene.Load<uint>(materialAddress + 32u)) * mr.b);
    float roughness = clamp(asfloat(scene.Load<uint>(materialAddress + 36u)) * mr.g, 0.045, 1.0);
    float3 normal = normalize(input.normal);
    float3 tangent = normalize(input.tangent.xyz - normal * dot(normal, input.tangent.xyz));
    float3 bitangent = cross(normal, tangent) * (input.tangent.w < 0.0 ? -1.0 : 1.0);
    float2 mappedXY = sampleSlot(scene, materialAddress, 2u, input.uv0, input.uv1,
                                 float4(0.5, 0.5, 1.0, 1.0)).xy * 2.0 - 1.0;
    float3 mapped = float3(mappedXY, sqrt(saturate(1.0 - dot(mappedXY, mappedXY))));
    mapped.xy *= asfloat(scene.Load<uint>(materialAddress + 40u));
    normal = normalize(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z);
    float3 view = normalize(pushData.cameraPosition.xyz - input.worldPosition);
    uint flags = scene.Load<uint>(materialAddress + 112u);
    if ((flags & 4u) != 0u && dot(normal, view) < 0.0)
        normal = -normal;

    // Filter sub-pixel normal variation before evaluating either reflection or
    // transmission. Besides reducing specular fireflies, this gives rough glass
    // a stable refraction footprint rather than a sharp, shimmering offset.
    float3 normalDx = ddx(normal);
    float3 normalDy = ddy(normal);
    float normalVariance = 0.5 * (dot(normalDx, normalDx) + dot(normalDy, normalDy));
    normalVariance = isfinite(normalVariance) ? min(normalVariance, 0.25) : 0.0;
    roughness = sqrt(saturate(roughness * roughness + normalVariance));
    float3 light = normalize(pushData.sunDirectionIntensity.xyz);
    float ior = max(asfloat(scene.Load<uint>(materialAddress + 52u)), 1.001);
    float specularFactor = asfloat(scene.Load<uint>(materialAddress + 92u));
    float3 specularColor = float3(asfloat(scene.Load<uint>(materialAddress + 80u)),
                                  asfloat(scene.Load<uint>(materialAddress + 84u)),
                                  asfloat(scene.Load<uint>(materialAddress + 88u)));
    specularFactor *=
        sampleSlot(scene, materialAddress, 10u, input.uv0, input.uv1, float4(1.0)).a;
    specularColor *=
        sampleSlot(scene, materialAddress, 11u, input.uv0, input.uv1, float4(1.0)).rgb;
    float dielectricF0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    float3 f0 = lerp(dielectricF0 * specularFactor * specularColor, baseColor.rgb, metallic);
    float3 diffuseColor = baseColor.rgb * (1.0 - metallic);
    ProximaDirectBrdf sunBrdf =
        evaluateProximaDirect(normal, view, light, diffuseColor, f0, roughness);
    float3 sunLighting = pushData.sunColorEnvironment.rgb * pushData.sunDirectionIntensity.w;
    float3 surfaceDiffuse = sunBrdf.diffuse * sunBrdf.noL * sunLighting;
    float3 surfaceSpecular = sunBrdf.specular * sunBrdf.noL * sunLighting;
    float noV = saturate(dot(normal, view));
    float3 iblFresnel = proximaFresnelSchlick(noV, f0);
    float3 environmentSpecular;
    if (pushData.environmentDescriptorIndex != 0u)
    {
        Texture2D<float2> brdfLut =
            ResourceDescriptorHeap[pushData.environmentDescriptorIndex + 3u];
        SamplerState sampler = SamplerDescriptorHeap[0];
        float2 splitSum = brdfLut.SampleLevel(sampler, float2(noV, roughness), 0.0);
        environmentSpecular =
            environment(reflect(-view, normal), roughness) * (f0 * splitSum.x + splitSum.y);
    }
    else
    {
        environmentSpecular = environment(reflect(-view, normal), roughness) *
                              (iblFresnel * (1.0 - 0.45 * roughness) + 0.04 * roughness);
    }
    surfaceDiffuse += environmentDiffuse(normal) * diffuseColor * (1.0 - iblFresnel) /
                      kPi * pushData.sunColorEnvironment.w;
    surfaceSpecular += environmentSpecular * pushData.sunColorEnvironment.w;
    float3 emissiveFactor = float3(asfloat(scene.Load<uint>(materialAddress + 16u)),
                                   asfloat(scene.Load<uint>(materialAddress + 20u)),
                                   asfloat(scene.Load<uint>(materialAddress + 24u)));
    float3 emissive = emissiveFactor * asfloat(scene.Load<uint>(materialAddress + 28u)) *
                      sampleSlot(scene, materialAddress, 4u, input.uv0, input.uv1,
                                 float4(1.0)).rgb;
    float transmission = saturate(asfloat(scene.Load<uint>(materialAddress + 56u)) *
                                  sampleSlot(scene, materialAddress, 8u, input.uv0, input.uv1,
                                             float4(1.0)).r) * (1.0 - metallic);
    float3 color = surfaceDiffuse + surfaceSpecular + emissive;
    if (transmission > 0.0)
    {
        float thickness = max(0.0, asfloat(scene.Load<uint>(materialAddress + 60u)) *
                                    sampleSlot(scene, materialAddress, 9u, input.uv0, input.uv1,
                                               float4(1.0)).g);
        Texture2D<float4> opaque = ResourceDescriptorHeap[pushData.visibilityDescriptorIndex];
        SamplerState sampler = SamplerDescriptorHeap[0];
        float2 dimensions = float2(pushData.outputWidth, pushData.outputHeight);
        float2 pixelSize = 1.0 / dimensions;
        float2 screenUv = input.position.xy / dimensions;

        // KHR_materials_volume gives the surface a finite thickness. Refract
        // the view ray through that distance, then project its estimated exit
        // point back into the opaque scene copy. Thin transmission intentionally
        // remains at the current pixel, as required by the thin-surface model.
        float3 incident = -view;
        float3 refractedDirection = refract(incident, normal, 1.0 / ior);
        if (dot(refractedDirection, refractedDirection) < 1.0e-6)
            refractedDirection = incident;
        refractedDirection = normalize(refractedDirection);
        float pathLength = thickness > 0.0
                               ? thickness / max(abs(dot(refractedDirection, normal)), 0.1)
                               : 0.0;
        float2 refractedUv = screenUv;
        if (pathLength > 0.0)
        {
            float3 exitPosition = input.worldPosition + refractedDirection * pathLength;
            float4 exitClip = float4(dot(pushData.mvpRow0, float4(exitPosition, 1.0)),
                                     dot(pushData.mvpRow1, float4(exitPosition, 1.0)),
                                     dot(pushData.mvpRow2, float4(exitPosition, 1.0)),
                                     dot(pushData.mvpRow3, float4(exitPosition, 1.0)));
            if (exitClip.w > 1.0e-5)
                refractedUv = exitClip.xy / exitClip.w * 0.5 + 0.5;
        }
        float2 minimumUv = pixelSize * 0.5;
        float2 maximumUv = 1.0 - minimumUv;
        refractedUv = clamp(refractedUv, minimumUv, maximumUv);

        // The opaque copy has one mip, so approximate rough transmission with
        // a compact three-tap footprint perpendicular to the refraction offset.
        float2 refractionOffset = refractedUv - screenUv;
        float2 blurDirection = length(refractionOffset) > 1.0e-5
                                   ? normalize(float2(-refractionOffset.y, refractionOffset.x))
                                   : float2(1.0, 0.0);
        float2 blurOffset = blurDirection * pixelSize * (4.0 * roughness * roughness);
        float2 positiveUv = clamp(refractedUv + blurOffset, minimumUv, maximumUv);
        float2 negativeUv = clamp(refractedUv - blurOffset, minimumUv, maximumUv);
        float3 transmitted = opaque.SampleLevel(sampler, refractedUv, 0.0).rgb * 0.5 +
                             opaque.SampleLevel(sampler, positiveUv, 0.0).rgb * 0.25 +
                             opaque.SampleLevel(sampler, negativeUv, 0.0).rgb * 0.25;
        float attenuationDistance = asfloat(scene.Load<uint>(materialAddress + 76u));
        if (attenuationDistance > 0.0)
        {
            float3 attenuationColor = max(float3(asfloat(scene.Load<uint>(materialAddress + 64u)),
                                                  asfloat(scene.Load<uint>(materialAddress + 68u)),
                                                  asfloat(scene.Load<uint>(materialAddress + 72u))),
                                          1.0e-4);
            transmitted *= exp(log(attenuationColor) * pathLength / attenuationDistance);
        }
        // Transmission replaces only the diffuse/base layer. Fresnel reflection
        // remains visible even for perfectly transparent glass, and baseColor
        // tints the light that enters the material rather than its reflection.
        float3 transmittedBase = transmitted * baseColor.rgb * (1.0 - iblFresnel);
        color = surfaceSpecular + lerp(surfaceDiffuse, transmittedBase, transmission) + emissive;
    }
    if (pushData.wireframe != 0u)
    {
        float edge = saturate(min(barycentrics.x, min(barycentrics.y, barycentrics.z)) * 36.0);
        color = lerp(float3(0.95, 0.98, 1.0), color, edge);
    }
    return float4(max(color, 0.0), baseColor.a);
}
