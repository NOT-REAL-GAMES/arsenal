#include "gi_common.slang"
#include "reflection_common.slang"
#include "hit_shading.slang"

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

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    // One ray per reflection-grid cell, from the output pixel the cell stands for.
    int2 cell = int2(dispatchThreadId.xy);
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    if (!insideReflectionGrid(frame, cell))
        return;
    // Trace from this frame's jittered pixel of the cell, unless it lies on a different surface
    // than the cell's centre: across a silhouette, or on detail such as trim whose normal or
    // roughness differs. Its rays would reflect elsewhere (often the sky), and that radiance,
    // filtered and upsampled, would show as bright dots over the cell's surface. The test is
    // stricter than surfaceSimilarity, which relaxes normals on rough surfaces.
    uint2 pixel = uint2(reflectionCellPixel(frame, cell));
    RWTexture2D<float4> radianceImage = ResourceDescriptorHeap[frame.reflectionRadiance];
    ReflectionSurface surface = loadReflectionSurface(frame.reflectionGuide, int2(pixel));
    if (!surface.valid)
    {
        radianceImage[cell] = float4(0.0);
        return;
    }
    uint2 samplePixel = uint2(reflectionSamplePixel(frame, cell));
    ReflectionSurface sampleSurface = loadReflectionSurface(frame.reflectionGuide, int2(samplePixel));
    if (any(samplePixel != pixel) && sampleSurface.valid &&
        dot(surface.shadingNormal, sampleSurface.shadingNormal) > 0.95 &&
        abs(surface.roughness - sampleSurface.roughness) < 0.05 &&
        abs(surface.distance - sampleSurface.distance) < surface.distance * 0.02)
    {
        pixel = samplePixel;
        surface = sampleSurface;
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

    // Rough lobes take the split radiance cascades instead of a ray: the cascade-0 irradiance
    // around the reflected direction, over pi, is the radiance a wide lobe averages, and it is
    // already occluded by the scene (a forest reflects its trees, not the sky). Without GI, or
    // where no probe exists yet, they fall back to the prefiltered environment.
    if (surface.roughness > frame.reflectionParameters.w)
    {
        float3 radiance = environmentRadiance(direction, surface.roughness) * pushData.sunColorEnvironment.w;
        if ((frame.flags & kFrameFlagGlobalIllumination) != 0u)
        {
            GiConstants gi = loadGiConstants(frame);
            GiLodSelection lod = giSelectLod(frame, position);
            float4 gathered = giGatherIrradiance(frame, gi, position, direction, lod.primary, false);
            if (gathered.w <= 0.0)
                gathered = giGatherIrradiance(frame, gi, position, direction, lod.primary, true);
            if (gathered.w > 0.0)
                radiance = gathered.rgb * (1.0 / kPi);
            // The probes sit in open space between leaves and miss the canopy's own occlusion; the
            // pixel's diffuse occlusion (gathered over open irradiance, from gi_composite) restores it.
            RWTexture2D<float4> albedo = ResourceDescriptorHeap[frame.diffuseAlbedo];
            radiance *= saturate(albedo[pixel].a);
        }
        radiance = isfinite(luminance(radiance)) ? max(radiance, 0.0) : float3(0.0);
        radianceImage[cell] = float4(radiance, 1.0e6);
        return;
    }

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
        // The hit's image-based lighting assumes an open sky; with GI, scale it by how occluded
        // the reflecting pixel's own environment lighting turned out to be.
        float indirectScale = 1.0;
        if ((frame.flags & kFrameFlagGlobalIllumination) != 0u)
        {
            RWTexture2D<float4> albedo = ResourceDescriptorHeap[frame.diffuseAlbedo];
            indirectScale = albedo[pixel].a;
        }
        radiance = shadeSceneHit(scene, frame, ray.Origin, direction, hitDistance, query.CommittedInstanceID(),
                                 query.CommittedPrimitiveIndex(), query.CommittedTriangleBarycentrics(), coneWidth,
                                 indirectScale);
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
    radianceImage[cell] = float4(radiance, hitDistance);
}
