#include "reflection_common.slang"

// Applies reduced-resolution sun shadows: a joint-bilateral bilinear upsample of the shadow
// mask (the four surrounding cells, weighted by how closely their surfaces match this pixel's
// normal, depth and roughness) scales the unshadowed sun light the PBR pass deferred, which is
// then added to the HDR target. A pixel no neighbouring cell resembles, such as a thin feature
// the grid skipped, takes the most similar cell.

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
    uint2 output = uint2(pushData.outputWidth, pushData.outputHeight);
    uint2 extent = unpackExtent(frame.scaledExtents.z);
    RWTexture2D<float> mask = ResourceDescriptorHeap[frame.shadowTargets.y];
    float2 position = scaledGridPosition(pixel, extent, output);
    int2 base = int2(floor(position));
    float2 fraction = position - float2(base);
    float4 taps;
    [unroll]
    for (int corner = 0; corner < 4; ++corner)
        taps[corner] = mask[clamp(base + int2(corner & 1, corner >> 1), int2(0), int2(extent) - 1)];
    RWTexture2D<float4> sunDirect = ResourceDescriptorHeap[frame.shadowTargets.x];
    RWTexture2D<float4> hdrImage = ResourceDescriptorHeap[pushData.hdrStorageDescriptorIndex];
    // Away from shadow edges the four cells agree and no surface weighting is needed.
    if (all(taps == taps.x))
    {
        if (taps.x > 0.0)
        {
            float4 lit = hdrImage[pixel];
            lit.rgb += sunDirect[pixel].rgb;
            hdrImage[pixel] = lit;
        }
        return;
    }
    float sum = 0.0;
    float weightSum = 0.0;
    float best = 1.0;
    float bestSimilarity = -1.0;
    for (int tapIndex = 0; tapIndex < 4; ++tapIndex)
    {
        int2 offset = int2(tapIndex & 1, tapIndex >> 1);
        int2 tap = clamp(base + offset, int2(0), int2(extent) - 1);
        ReflectionSurface other = loadReflectionSurface(frame.reflectionGuide, scaledGridPixel(tap, extent, output));
        float similarity = surfaceSimilarity(surface, other, 8.0);
        float value = taps[tapIndex];
        if (similarity > bestSimilarity)
        {
            bestSimilarity = similarity;
            best = value;
        }
        float2 bilinear = lerp(1.0 - fraction, fraction, float2(offset));
        float weight = bilinear.x * bilinear.y * similarity;
        sum += value * weight;
        weightSum += weight;
    }
    float visibility = weightSum > 1.0e-4 ? sum / weightSum : best;
    float4 color = hdrImage[pixel];
    color.rgb += sunDirect[pixel].rgb * visibility;
    hdrImage[pixel] = color;
}
