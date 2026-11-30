#include "scene_common.slang"
#include "impostor_common.slang"

float traceSunVisibility(ByteAddressBuffer scene, FrameConstants frame, float3 worldPosition,
                         float3 geometricNormal, float3 light)
{
    if (!frameHasTlas(frame) || pushData.cameraPosition.w < 0.5)
        return 1.0;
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
    return traceVisibility(scene, frameTlas(frame), worldPosition + offsetNormal * bias, light,
                           bias * 0.25, 1.0e6)
               ? 1.0
               : 0.0;
}

static const uint4 kInvalidReflectionGuide = uint4(0u, 0u, 0xffffffffu, 0u);

// Inputs for the ray-traced passes. The guide holds the shading and geometric normals, the
// filtered roughness, and the distance from the camera; it is shared by reflections, split
// radiance cascades and scaled sun shadows. The albedos are the weights their radiance is
// multiplied by when composited.
void writeRayTracedInputs(FrameConstants frame, uint2 pixel, uint4 guide, float3 specularAlbedo,
                          float3 diffuseAlbedo, float3 environmentSpecular)
{
    if ((frame.flags & (kFrameFlagRayTracedReflections | kFrameFlagGlobalIllumination |
                        kFrameFlagScaledShadows)) == 0u)
        return;
    RWTexture2D<uint4> guideImage = ResourceDescriptorHeap[frame.reflectionGuide];
    guideImage[pixel] = guide;
    if ((frame.flags & kFrameFlagRayTracedReflections) != 0u)
    {
        RWTexture2D<float4> albedoImage = ResourceDescriptorHeap[frame.specularAlbedo];
        albedoImage[pixel] = float4(specularAlbedo, 1.0);
    }
    if ((frame.flags & kFrameFlagGlobalIllumination) != 0u)
    {
        RWTexture2D<float4> albedoImage = ResourceDescriptorHeap[frame.diffuseAlbedo];
        albedoImage[pixel] = float4(diffuseAlbedo, 1.0);
        RWTexture2D<float4> specularImage = ResourceDescriptorHeap[frame.environmentSpecular];
        specularImage[pixel] = float4(environmentSpecular, 1.0);
    }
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
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    bool tracedReflections = (frame.flags & kFrameFlagRayTracedReflections) != 0u;
    bool globalIllumination = (frame.flags & kFrameFlagGlobalIllumination) != 0u;
    uint2 visibility = visibilityImage.Load(int3(pixel, 0));
    if (pushData.renderScene == 0u || visibility.x == kInvalidIndex)
    {
        float3 background = pushData.showEnvironment != 0u
                                ? environmentRadiance(backgroundDirection(pixel), 0.0) *
                                      pushData.sunColorEnvironment.w
                                : float3(0.0);
        hdrImage[pixel] = float4(background, 1.0);
        writeRayTracedInputs(frame, pixel, kInvalidReflectionGuide, float3(0.0), float3(0.0), float3(0.0));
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

    // Outputs of the surface reconstruction: a triangle of the visibility buffer, or a texel of
    // an impostor's atlases (impostor.slang).
    float3 bary = float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    float2 uv0 = float2(0.0);
    float2 uv1 = float2(0.0);
    float3 worldPosition;
    float3 geometricNormal;
    float3 normal;
    float3 tangent;
    float3 bitangent;
    uint materialIndex = kInvalidIndex;
    bool impostor = impostorPixel(visibility);
    float4 impostorAlbedo = float4(1.0);
    float impostorRoughness = 1.0;
    if (impostor)
    {
        uint instanceAddress = instanceTable + visibility.x * 64u;
        float4 row0 = float4(asfloat(scene.Load<uint>(instanceAddress + 0u)), asfloat(scene.Load<uint>(instanceAddress + 4u)),
                             asfloat(scene.Load<uint>(instanceAddress + 8u)), asfloat(scene.Load<uint>(instanceAddress + 12u)));
        float4 row1 = float4(asfloat(scene.Load<uint>(instanceAddress + 16u)), asfloat(scene.Load<uint>(instanceAddress + 20u)),
                             asfloat(scene.Load<uint>(instanceAddress + 24u)), asfloat(scene.Load<uint>(instanceAddress + 28u)));
        float4 row2 = float4(asfloat(scene.Load<uint>(instanceAddress + 32u)), asfloat(scene.Load<uint>(instanceAddress + 36u)),
                             asfloat(scene.Load<uint>(instanceAddress + 40u)), asfloat(scene.Load<uint>(instanceAddress + 44u)));
        Impostor record = loadImpostor(scene, (scene.Load<uint>(instanceAddress + 60u) >> kInstanceImpostorShift) - 1u);
        float2 atlasUv = barycentricImage.Load(int3(pixel, 0));
        float grid = float(record.grid);
        uint2 cell = min(uint2(atlasUv * grid), uint2(record.grid - 1u, record.grid - 1u));
        float2 tile = atlasUv * grid - float2(cell);
        float3 direction = impostorCellDirection(record, cell);
        float3 right;
        float3 up;
        impostorBasis(direction, right, up);
        uint bindingAddress = materialTable + record.materialIndex * 512u + 128u;
        float4 data = float4(0.5, 0.5, 0.5, 1.0);
        for (uint slot = 0u; slot < 2u; ++slot)
        {
            uint textureIndex = scene.Load<uint>(bindingAddress + slot * 32u);
            if (textureIndex == kInvalidIndex)
                continue;
            Texture2D<float4> atlas = ResourceDescriptorHeap[textureIndex];
            SamplerState sampler = SamplerDescriptorHeap[scene.Load<uint>(bindingAddress + slot * 32u + 28u)];
            float4 value = atlas.SampleLevel(sampler, atlasUv, 0.0);
            if (slot == 0u)
                impostorAlbedo = value;
            else
                data = value;
        }
        float3 localPosition = record.center +
                               (right * (tile.x * 2.0 - 1.0) + up * (1.0 - tile.y * 2.0) +
                                direction * (data.b * 2.0 - 1.0)) * record.radius;
        float3 localNormal = octahedralDirection(data.rg);
        worldPosition = transformPoint(row0, row1, row2, localPosition);
        geometricNormal = transformNormal(row0, row1, row2, localNormal);
        normal = geometricNormal;
        float3 helper = abs(normal.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
        tangent = normalize(cross(helper, normal));
        bitangent = cross(normal, tangent);
        impostorRoughness = data.a;
    }
    else
    {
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
        materialIndex = scene.Load<uint>(primitiveAddress + 28u);
        float3 minimum = float3(asfloat(scene.Load<uint>(primitiveAddress + 40u)),
                                asfloat(scene.Load<uint>(primitiveAddress + 44u)),
                                asfloat(scene.Load<uint>(primitiveAddress + 48u)));
        float3 extent = float3(asfloat(scene.Load<uint>(primitiveAddress + 52u)),
                               asfloat(scene.Load<uint>(primitiveAddress + 56u)),
                               asfloat(scene.Load<uint>(primitiveAddress + 60u)));
        uint3 addresses = (primitiveVertexOffset + vertexIndices) * 32u + vertexTable;
        float2 storedBary = barycentricImage.Load(int3(pixel, 0));
        bary = float3(storedBary, max(0.0, 1.0 - storedBary.x - storedBary.y));
        float3 localPosition = loadPosition(scene, addresses.x, minimum, extent) * bary.x +
                               loadPosition(scene, addresses.y, minimum, extent) * bary.y +
                               loadPosition(scene, addresses.z, minimum, extent) * bary.z;
        float3 localNormal = normalize(loadNormal(scene, addresses.x) * bary.x +
                                       loadNormal(scene, addresses.y) * bary.y +
                                       loadNormal(scene, addresses.z) * bary.z);
        float4 localTangent = loadTangent(scene, addresses.x) * bary.x +
                              loadTangent(scene, addresses.y) * bary.y +
                              loadTangent(scene, addresses.z) * bary.z;
        uv0 = loadUv(scene, addresses.x, 0u) * bary.x + loadUv(scene, addresses.y, 0u) * bary.y +
                     loadUv(scene, addresses.z, 0u) * bary.z;
        uv1 = loadUv(scene, addresses.x, 1u) * bary.x + loadUv(scene, addresses.y, 1u) * bary.y +
                     loadUv(scene, addresses.z, 1u) * bary.z;
        worldPosition = transformPoint(worldRow0, worldRow1, worldRow2, localPosition);
        geometricNormal = transformNormal(worldRow0, worldRow1, worldRow2, localNormal);
        normal = geometricNormal;
        tangent = normalize(transformPoint(float4(worldRow0.xyz, 0.0), float4(worldRow1.xyz, 0.0),
                                                  float4(worldRow2.xyz, 0.0), localTangent.xyz));
        tangent = normalize(tangent - normal * dot(normal, tangent));
        bitangent = cross(normal, tangent) * (localTangent.w < 0.0 ? -1.0 : 1.0);
    }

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

    if (impostor)
    {
        baseColor = impostorAlbedo;
        metallic = 0.0;
        roughness = impostorRoughness;
    }
    if ((flags & 8u) != 0u)
    {
        hdrImage[pixel] = float4(baseColor.rgb, baseColor.a);
        writeRayTracedInputs(frame, pixel, kInvalidReflectionGuide, float3(0.0), float3(0.0), float3(0.0));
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
    // Scaled shadows are traced after this pass from the guide (sun_shadow.slang); the
    // unshadowed sun term is left for their resolve to add.
    bool scaledShadows = (frame.flags & kFrameFlagScaledShadows) != 0u;
    float sunVisibility =
        scaledShadows ? 1.0 : traceSunVisibility(scene, frame, worldPosition, geometricNormal, light);

    float3 reflection = reflect(-view, normal);
    float3 iblFresnel = proximaFresnelSchlick(noV, f0);
    float3 specularWeight;
    if (pushData.environmentDescriptorIndex != 0u)
    {
        Texture2D<float2> brdfLut =
            ResourceDescriptorHeap[pushData.environmentDescriptorIndex + 3u];
        SamplerState sampler = SamplerDescriptorHeap[0];
        float2 splitSum = brdfLut.SampleLevel(sampler, float2(noV, roughness), 0.0);
        specularWeight = f0 * splitSum.x + splitSum.y;
    }
    else
    {
        specularWeight = iblFresnel * (1.0 - 0.45 * roughness) + 0.04 * roughness;
    }
    // With traced reflections the specular lobe is integrated by the reflection passes and
    // composited later; the prefiltered cubemap is then only their miss fallback.
    float3 environmentSpecular =
        tracedReflections ? float3(0.0) : environmentRadiance(reflection, roughness) * specularWeight;
    // Traced radiance already includes the environment intensity on misses.
    float3 tracedSpecularWeight = tracedReflections ? specularWeight * occlusionStrength : float3(0.0);
    // With split radiance cascades the diffuse irradiance is gathered and composited later.
    float3 environmentDiffuse = globalIllumination ? float3(0.0) : diffuseIrradiance(normal) * diffuseColor / kPi;
    float3 tracedDiffuseWeight =
        globalIllumination ? diffuseColor / kPi * (1.0 - iblFresnel) * occlusionStrength : float3(0.0);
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
        tracedSpecularWeight *= 1.0 - clearcoat * proximaFresnelSchlick(coatNoV, float3(0.04));
        tracedDiffuseWeight *= 1.0 - clearcoat * proximaFresnelSchlick(coatNoV, float3(0.04));
        indirect = indirect * (1.0 - clearcoat * proximaFresnelSchlick(coatNoV, float3(0.04))) +
                   clearcoat * environmentRadiance(coatReflection, filteredClearcoatRoughness) *
                       proximaFresnelSchlick(coatNoV, float3(0.04)) *
                       pushData.sunColorEnvironment.w;
    }
    // Visibility applies to every direct-light lobe, including clearcoat.
    direct *= sunVisibility;
    // With split radiance cascades every remaining indirect term is cubemap specular; the GI
    // composite adds it scaled by the gathered / environment irradiance ratio.
    float3 deferredSpecular = globalIllumination ? indirect : float3(0.0);
    if (scaledShadows)
    {
        RWTexture2D<float4> sunDirectImage = ResourceDescriptorHeap[frame.shadowTargets.x];
        sunDirectImage[pixel] = float4(max(direct, 0.0), 1.0);
    }
    float3 color = (scaledShadows ? float3(0.0) : direct) + (globalIllumination ? float3(0.0) : indirect) + emissive;
    if (pushData.wireframe != 0u)
    {
        float edge = saturate(min(bary.x, min(bary.y, bary.z)) * 36.0);
        color = lerp(float3(0.95, 0.98, 1.0), color, edge);
    }
    hdrImage[pixel] = float4(max(color, 0.0), baseColor.a);
    writeRayTracedInputs(frame, pixel,
                         uint4(packOctahedral(normal), packOctahedral(geometricNormal), asuint(roughness),
                               asuint(length(worldPosition - pushData.cameraPosition.xyz))),
                         tracedSpecularWeight, tracedDiffuseWeight, deferredSpecular);
}
