#include "gi_common.slang"
#include "reflection_common.slang"

// Inserts the nearest cascade-0 probe of every visible pixel. Pixels in a LOD blend band also
// insert the probe of the next LOD so both can be interpolated at shading time.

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
    GiConstants gi = loadGiConstants(frame);
    float3 position = reconstructWorldPosition(uint2(pixel), surface.distance);
    GiLodSelection lod = giSelectLod(frame, position);
    giInsert(gi, 0u, giKey(giCell(position, lod.primary, 0u), lod.primary));
    if (lod.secondaryWeight > 0.0)
        giInsert(gi, 0u, giKey(giCell(position, lod.primary + 1, 0u), lod.primary + 1));
}
