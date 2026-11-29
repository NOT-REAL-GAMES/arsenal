#include "reflection_common.slang"

// Stochastic glossy reflections: one GGX visible-normal sample per pixel per frame, traced as an
// inline ray query against the scene TLAS and shaded with a single bounce of direct sun, sun
// shadow, image-based lighting, and emission. The output is the incident radiance along the
// sampled direction; the split-sum specular albedo written by the PBR pass is applied at
// composite time, so the denoisers operate on demodulated radiance.

// Builds an orthonormal basis around n (Duff et al. 2017).
void orthonormalBasis(float3 n, out float3 tangent, out float3 bitangent)
{
    float sign = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (sign + n.z);
    float b = n.x * n.y * a;
    tangent = float3(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    bitangent = float3(b, sign + n.y * n.y * a, -n.y);
}

// Samples a GGX visible normal in tangent space using spherical caps (Dupuy and Benyoub 2023).
float3 sampleGgxVisibleNormal(float3 viewTangent, float alpha, float2 u)
{
    float3 stretched = normalize(float3(alpha * viewTangent.xy, viewTangent.z));
    float phi = 2.0 * kPi * u.x;
    float z = (1.0 - u.y) * (1.0 + stretched.z) - stretched.z;
    float sinTheta = sqrt(saturate(1.0 - z * z));
    float3 cap = float3(sinTheta * cos(phi), sinTheta * sin(phi), z);
    float3 halfVector = cap + stretched;
    return normalize(float3(alpha * halfVector.xy, max(halfVector.z, 0.0)));
}

// Material texture lookup with an explicit ray-cone level of detail. `lodBase` is
// log2(cone width / projected triangle size in UV space) and excludes the texture size.
float4 sampleMaterialTextureCone(ByteAddressBuffer scene, uint materialAddress, uint slot, float2 uv0,
                                 float2 uv1, float4 fallback, float lodBase)
{
    uint bindingAddress = materialAddress + 128u + slot * 32u;
    uint textureIndex = scene.Load<uint>(bindingAddress);
    if (textureIndex == kInvalidIndex)
        return fallback;
    uint samplerIndex = scene.Load<uint>(bindingAddress + 28u);
    float2 uv = transformUv(scene, bindingAddress, uv0, uv1);
    Texture2D<float4> texture = ResourceDescriptorHeap[textureIndex];
    SamplerState sampler = SamplerDescriptorHeap[samplerIndex];
    uint width;
    uint height;
    uint levels;
    texture.GetDimensions(0u, width, height, levels);
    float lod = lodBase + 0.5 * log2(max(float(width) * float(height), 1.0));
    return texture.SampleLevel(sampler, uv, clamp(lod, 0.0, float(levels)));
}

float3 shadeReflectionHit(ByteAddressBuffer scene, FrameConstants frame, float3 rayOrigin,
                          float3 rayDirection, float hitT, uint instanceIndex, uint triangleIndex,
                          float2 hitBarycentrics, float coneWidth)
{
    uint primitiveTable = scene.Load<uint>(72u);
    uint lodTable = scene.Load<uint>(80u);
    uint vertexTable = scene.Load<uint>(88u);
    uint indexTable = scene.Load<uint>(96u);
    uint materialCount = scene.Load<uint>(128u);
    uint materialTable = scene.Load<uint>(136u);
    uint instanceTable = scene.Load<uint>(152u);

    uint instanceAddress = instanceTable + instanceIndex * 64u;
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
    uint primitiveAddress = primitiveTable + primitiveIndex * 64u;
    uint primitiveVertexOffset = scene.Load<uint>(primitiveAddress + 0u);
    uint lodIndex = scene.Load<uint>(primitiveAddress + 16u);
    uint materialIndex = scene.Load<uint>(primitiveAddress + 28u);
    float3 minimum = float3(asfloat(scene.Load<uint>(primitiveAddress + 40u)),
                            asfloat(scene.Load<uint>(primitiveAddress + 44u)),
                            asfloat(scene.Load<uint>(primitiveAddress + 48u)));
    float3 extent = float3(asfloat(scene.Load<uint>(primitiveAddress + 52u)),
                           asfloat(scene.Load<uint>(primitiveAddress + 56u)),
                           asfloat(scene.Load<uint>(primitiveAddress + 60u)));
    uint lodAddress = lodTable + lodIndex * 32u;
    uint triangleAddress = indexTable + scene.Load<uint>(lodAddress) * 4u + triangleIndex * 12u;
    uint3 vertexIndices = uint3(scene.Load<uint>(triangleAddress), scene.Load<uint>(triangleAddress + 4u),
                                scene.Load<uint>(triangleAddress + 8u));
    uint3 addresses = vertexTable + (primitiveVertexOffset + vertexIndices) * 32u;
    float3 bary = float3(1.0 - hitBarycentrics.x - hitBarycentrics.y, hitBarycentrics.x, hitBarycentrics.y);

    float3 p0 = transformPoint(worldRow0, worldRow1, worldRow2, loadPosition(scene, addresses.x, minimum, extent));
    float3 p1 = transformPoint(worldRow0, worldRow1, worldRow2, loadPosition(scene, addresses.y, minimum, extent));
    float3 p2 = transformPoint(worldRow0, worldRow1, worldRow2, loadPosition(scene, addresses.z, minimum, extent));
    float2 t0 = loadUv(scene, addresses.x, 0u);
    float2 t1 = loadUv(scene, addresses.y, 0u);
    float2 t2 = loadUv(scene, addresses.z, 0u);
    float2 uv0 = t0 * bary.x + t1 * bary.y + t2 * bary.z;
    float2 uv1 = loadUv(scene, addresses.x, 1u) * bary.x + loadUv(scene, addresses.y, 1u) * bary.y +
                 loadUv(scene, addresses.z, 1u) * bary.z;
    float3 worldPosition = rayOrigin + rayDirection * hitT;
    float3 faceCross = cross(p1 - p0, p2 - p0);
    float worldArea = length(faceCross);
    float3 geometricNormal = worldArea > 0.0 ? faceCross / worldArea : -rayDirection;
    float3 localNormal = normalize(loadNormal(scene, addresses.x) * bary.x + loadNormal(scene, addresses.y) * bary.y +
                                   loadNormal(scene, addresses.z) * bary.z);
    float3 normal = transformNormal(worldRow0, worldRow1, worldRow2, localNormal);
    // Shade the side the ray arrived from; reflections see back faces of open meshes too.
    if (dot(geometricNormal, rayDirection) > 0.0)
        geometricNormal = -geometricNormal;
    if (dot(normal, geometricNormal) < 0.0)
        normal = -normal;

    // Ray-cone texture LOD (Akenine-Moller et al. 2021): the cone footprint over the
    // triangle's texel density, widened at grazing incidence.
    float uvArea = abs((t1.x - t0.x) * (t2.y - t0.y) - (t2.x - t0.x) * (t1.y - t0.y));
    float lodBase = 0.5 * log2(max(uvArea, 1.0e-12) / max(worldArea, 1.0e-12)) +
                    log2(max(coneWidth, 1.0e-6) / max(abs(dot(rayDirection, geometricNormal)), 0.05));

    float4 baseColor = float4(1.0);
    float3 emissive = float3(0.0);
    float metallic = 1.0;
    float roughness = 1.0;
    float occlusion = 1.0;
    float ior = 1.5;
    float3 specularColor = float3(1.0);
    float specularFactor = 1.0;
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
        float occlusionStrength = asfloat(scene.Load<uint>(materialAddress + 44u));
        ior = asfloat(scene.Load<uint>(materialAddress + 52u));
        specularColor = float3(asfloat(scene.Load<uint>(materialAddress + 80u)),
                               asfloat(scene.Load<uint>(materialAddress + 84u)),
                               asfloat(scene.Load<uint>(materialAddress + 88u)));
        specularFactor = asfloat(scene.Load<uint>(materialAddress + 92u));
        flags = scene.Load<uint>(materialAddress + 112u);
        baseColor *= sampleMaterialTextureCone(scene, materialAddress, 0u, uv0, uv1, float4(1.0), lodBase);
        float4 mr = sampleMaterialTextureCone(scene, materialAddress, 1u, uv0, uv1, float4(1.0), lodBase);
        roughness *= mr.g;
        metallic *= mr.b;
        float ao = sampleMaterialTextureCone(scene, materialAddress, 3u, uv0, uv1, float4(1.0), lodBase).r;
        occlusion = lerp(1.0, ao, occlusionStrength);
        emissive = emissiveFactor.rgb * emissiveFactor.a *
                   sampleMaterialTextureCone(scene, materialAddress, 4u, uv0, uv1, float4(1.0), lodBase).rgb;
        specularFactor *=
            sampleMaterialTextureCone(scene, materialAddress, 10u, uv0, uv1, float4(1.0), lodBase).a;
        specularColor *=
            sampleMaterialTextureCone(scene, materialAddress, 11u, uv0, uv1, float4(1.0), lodBase).rgb;
    }
    if ((flags & 8u) != 0u)
        return baseColor.rgb;

    // Normal maps are skipped at reflection hits: their detail is far below the reflected
    // footprint once filtered, and the vertex normal keeps the hit shading stable.
    float3 view = -rayDirection;
    roughness = clamp(roughness, 0.045, 1.0);
    metallic = saturate(metallic);
    float dielectricF0 = pow((ior - 1.0) / max(ior + 1.0, 1.0e-3), 2.0);
    float3 f0 = lerp(dielectricF0 * specularFactor * specularColor, baseColor.rgb, metallic);
    float3 diffuseColor = baseColor.rgb * (1.0 - metallic);
    float noV = saturate(dot(normal, view));

    float3 light = normalize(pushData.sunDirectionIntensity.xyz);
    ProximaDirectBrdf sunBrdf = evaluateProximaDirect(normal, view, light, diffuseColor, f0, roughness);
    float3 direct = (sunBrdf.diffuse + sunBrdf.specular) * sunBrdf.noL * pushData.sunColorEnvironment.rgb *
                    pushData.sunDirectionIntensity.w;
    if (sunBrdf.noL > 0.0 && dot(geometricNormal, light) > 0.0 && pushData.cameraPosition.w >= 0.5)
    {
        float coordinateScale = max(abs(worldPosition.x), max(abs(worldPosition.y), abs(worldPosition.z)));
        float bias = max(1.0e-4, max(coordinateScale * 2.0e-6, coneWidth * 0.05));
        if (!traceVisibility(scene, frameTlas(frame), worldPosition + geometricNormal * bias, light, bias * 0.25,
                             1.0e6))
            direct = 0.0;
    }
    else if (dot(geometricNormal, light) <= 0.0)
    {
        direct = 0.0;
    }

    float3 iblFresnel = proximaFresnelSchlick(noV, f0);
    float3 specularWeight;
    if (pushData.environmentDescriptorIndex != 0u)
    {
        Texture2D<float2> brdfLut = ResourceDescriptorHeap[pushData.environmentDescriptorIndex + 3u];
        SamplerState sampler = SamplerDescriptorHeap[0];
        float2 splitSum = brdfLut.SampleLevel(sampler, float2(noV, roughness), 0.0);
        specularWeight = f0 * splitSum.x + splitSum.y;
    }
    else
    {
        specularWeight = iblFresnel * (1.0 - 0.45 * roughness) + 0.04 * roughness;
    }
    float3 indirect = (diffuseIrradiance(normal) * diffuseColor / kPi * (1.0 - iblFresnel) +
                       environmentRadiance(reflect(-view, normal), roughness) * specularWeight) *
                      occlusion * pushData.sunColorEnvironment.w;
    return direct + indirect + emissive;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint2 pixel = dispatchThreadId.xy;
    if (pixel.x >= pushData.outputWidth || pixel.y >= pushData.outputHeight)
        return;
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    RWTexture2D<float4> radianceImage = ResourceDescriptorHeap[frame.reflectionRadiance];
    ReflectionSurface surface = loadReflectionSurface(frame.reflectionGuide, int2(pixel));
    if (!surface.valid)
    {
        radianceImage[pixel] = float4(0.0);
        return;
    }

    float3 primaryDirection = backgroundDirection(pixel);
    float3 position = pushData.cameraPosition.xyz + primaryDirection * surface.distance;
    float3 view = -primaryDirection;
    float3 normal = surface.shadingNormal;
    if (dot(normal, view) <= 0.0)
        normal = normalize(normal + view * (1.0e-3 - dot(normal, view)));
    float3 tangent;
    float3 bitangent;
    orthonormalBasis(normal, tangent, bitangent);
    float3 viewTangent = float3(dot(view, tangent), dot(view, bitangent), dot(view, normal));
    float alpha = max(surface.roughness * surface.roughness, 1.0e-3);
    float3 microNormal = sampleGgxVisibleNormal(viewTangent, alpha, reflectionRandom(pixel, frame.frameIndex));
    float3 halfVector = normalize(tangent * microNormal.x + bitangent * microNormal.y + normal * microNormal.z);
    float3 direction = reflect(-view, halfVector);
    // Directions below the geometric surface cannot leave it; mirror them back above it
    // rather than discarding the sample, which would bias the estimate towards black.
    float belowSurface = dot(direction, surface.geometricNormal);
    if (belowSurface <= 1.0e-4)
        direction = normalize(direction - surface.geometricNormal * (belowSurface * 2.0 - 1.0e-3));

    float pixelSpread = frame.previousCameraPositionPixelSpread.w;
    float coordinateScale = max(abs(position.x), max(abs(position.y), abs(position.z)));
    float bias = max(1.0e-4, max(coordinateScale * 2.0e-6, surface.distance * pixelSpread * 0.05));
    RayDesc ray;
    ray.Origin = position + surface.geometricNormal * bias;
    ray.Direction = direction;
    ray.TMin = bias * 0.25;
    ray.TMax = 1.0e6;

    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    RaytracingAccelerationStructure tlas = frameTlas(frame);
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
    query.TraceRayInline(tlas, RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0xff, ray);
    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            sampleShadowAlpha(scene, query.CandidateInstanceID(), query.CandidatePrimitiveIndex(),
                              query.CandidateTriangleBarycentrics()) >= 0.0)
            query.CommitNonOpaqueTriangleHit();
    }

    float3 radiance;
    float hitDistance;
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        hitDistance = query.CommittedRayT();
        float coneWidth = (surface.distance + hitDistance) * pixelSpread;
        radiance = shadeReflectionHit(scene, frame, ray.Origin, direction, hitDistance,
                                      query.CommittedInstanceID(), query.CommittedPrimitiveIndex(),
                                      query.CommittedTriangleBarycentrics(), coneWidth);
    }
    else
    {
        // Misses use the cubemap prefiltered for this surface's roughness. Sampling the
        // sharp level per ray would be unbiased but turns bright HDR skies into fireflies.
        hitDistance = 1.0e6;
        radiance = environmentRadiance(direction, surface.roughness) * pushData.sunColorEnvironment.w;
    }
    radiance = isfinite(luminance(radiance)) ? max(radiance, 0.0) : float3(0.0);
    float clampLuminance = frame.reflectionParameters.y;
    float radianceLuminance = luminance(radiance);
    if (radianceLuminance > clampLuminance)
        radiance *= clampLuminance / radianceLuminance;
    radianceImage[pixel] = float4(radiance, hitDistance);
}
