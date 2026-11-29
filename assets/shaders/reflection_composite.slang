#include "reflection_common.slang"

// Second a-trous iteration (twice the step of reflection_filter), then modulates the denoised
// radiance by the PBR pass's split-sum specular albedo and adds it to the HDR target.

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
    float3 radiance = filterReflection(filtered, frame.reflectionGuide, pixel, surface, 2);
    float4 color = hdrImage[pixel];
    color.rgb += radiance * specularAlbedo[pixel].rgb;
    hdrImage[pixel] = color;
}
