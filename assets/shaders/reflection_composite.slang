#include "reflection_common.slang"

// Modulates the denoised reflections by the PBR pass's split-sum specular albedo and adds them
// to the HDR target, per output pixel. At full resolution this pass also runs the second a-trous
// iteration (twice the step of reflection_filter); on a reduced grid that iteration has already
// run there (reflection_filter, kIteration 1) and this pass takes a joint-bilateral bilinear
// upsample against the pixel's own full-resolution surface.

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
    RWTexture2D<float4> filtered = ResourceDescriptorHeap[frame.reflectionFiltered];
    RWTexture2D<float4> specularAlbedo = ResourceDescriptorHeap[frame.specularAlbedo];
    RWTexture2D<float4> hdrImage = ResourceDescriptorHeap[pushData.hdrStorageDescriptorIndex];
    float3 radiance;
    uint2 extent = reflectionGridExtent(frame);
    if (extent.x == pushData.outputWidth && extent.y == pushData.outputHeight)
    {
        radiance = filterReflection(frame, filtered, frame.reflectionGuide, pixel, surface, 2);
    }
    else
    {
        RWTexture2D<float4> denoised = ResourceDescriptorHeap[frame.reflectionRadiance];
        radiance = upsampleReflection(frame, denoised, frame.reflectionGuide, pixel, surface);
    }
    float4 color = hdrImage[pixel];
    color.rgb += radiance * specularAlbedo[pixel].rgb;
    hdrImage[pixel] = color;
}
