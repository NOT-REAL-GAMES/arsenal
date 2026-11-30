#include "reflection_common.slang"

// Reduced-resolution sun shadows: one visibility ray per cell of the shadow grid, from the
// output pixel the cell stands for, rebuilt from the PBR pass's guide (distance and geometric
// normal). The resolve (sun_shadow_resolve.slang) upsamples the mask against full-resolution
// surfaces and applies it to the unshadowed sun term the PBR pass deferred.

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    int2 cell = int2(dispatchThreadId.xy);
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    uint2 extent = unpackExtent(frame.scaledExtents.z);
    if (any(uint2(cell) >= extent))
        return;
    int2 pixel = scaledGridPixel(cell, extent, uint2(pushData.outputWidth, pushData.outputHeight));
    RWTexture2D<float> mask = ResourceDescriptorHeap[frame.shadowTargets.y];
    ReflectionSurface surface = loadReflectionSurface(frame.reflectionGuide, pixel);
    if (!surface.valid || !frameHasTlas(frame) || pushData.cameraPosition.w < 0.5)
    {
        mask[cell] = 1.0;
        return;
    }
    float3 light = normalize(pushData.sunDirectionIntensity.xyz);
    float3 position = reconstructWorldPosition(uint2(pixel), surface.distance);
    float coordinateScale = max(abs(position.x), max(abs(position.y), abs(position.z)));
    float pixelSpread = frame.previousCameraPositionPixelSpread.w;
    float bias = max(1.0e-4, max(coordinateScale * 2.0e-6, surface.distance * pixelSpread * 0.05));
    // Leave from the light-facing geometric side, as the inline PBR shadow ray does.
    float3 offsetNormal = dot(surface.geometricNormal, light) >= 0.0 ? surface.geometricNormal
                                                                    : -surface.geometricNormal;
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    mask[cell] = traceVisibility(scene, frameTlas(frame), position + offsetNormal * bias, light, bias * 0.25, 1.0e6)
                     ? 1.0
                     : 0.0;
}
