#include "reflection_common.slang"

// Edge-aware a-trous iterations over the temporally accumulated reflections, on the reflection
// grid. The history length is carried through in alpha so later iterations can widen their
// kernel as well.
//   kIteration 0: history -> filtered, step 1 (always).
//   kIteration 1: filtered -> radiance, step 2, only on a reduced grid: the composite then just
//   upsamples. At full resolution the composite runs this iteration itself instead. The radiance
//   target is free to reuse because the temporal pass has consumed this frame's trace.
[[vk::constant_id(0)]] const uint kIteration = 0;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    int2 pixel = int2(dispatchThreadId.xy);
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    if (!insideReflectionGrid(frame, pixel))
        return;
    RWTexture2D<float4> source = ResourceDescriptorHeap[kIteration == 0u ? frame.reflectionHistory
                                                                          : frame.reflectionFiltered];
    RWTexture2D<float4> destination = ResourceDescriptorHeap[kIteration == 0u ? frame.reflectionFiltered
                                                                               : frame.reflectionRadiance];
    ReflectionSurface surface = loadReflectionCell(frame, frame.reflectionGuide, pixel);
    if (!surface.valid)
    {
        destination[pixel] = float4(0.0);
        return;
    }
    int step = kIteration == 0u ? 1 : 2;
    destination[pixel] = float4(filterReflection(frame, source, frame.reflectionGuide, pixel, surface, step),
                                source[pixel].a);
}
