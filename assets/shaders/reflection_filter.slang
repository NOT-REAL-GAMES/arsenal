#include "reflection_common.slang"

// First edge-aware a-trous iteration over the temporally accumulated reflections. The history
// length is carried through in alpha so the composite iteration can widen its kernel as well.

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    int2 pixel = int2(dispatchThreadId.xy);
    if (!insideOutput(pixel))
        return;
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    RWTexture2D<float4> history = ResourceDescriptorHeap[frame.reflectionHistory];
    RWTexture2D<float4> filtered = ResourceDescriptorHeap[frame.reflectionFiltered];
    ReflectionSurface surface = loadReflectionSurface(frame.reflectionGuide, pixel);
    if (!surface.valid)
    {
        filtered[pixel] = float4(0.0);
        return;
    }
    filtered[pixel] = float4(filterReflection(history, frame.reflectionGuide, pixel, surface, 1),
                             history[pixel].a);
}
