#include "reflection_common.slang"

// Temporal accumulation for traced reflections. History is fetched by reprojecting the shaded
// surface point with the previous frame's view-projection, validated per bilinear tap against the
// previous guide (normal, roughness, and the distance the previous camera should have seen),
// clamped to this frame's local radiance distribution, and blended with an exponential
// moving average whose length is capped by roughness.
//
// Reprojecting the surface rather than the reflected virtual point lags glossy reflections
// during camera motion; the roughness-dependent history cap and the neighborhood clamp keep
// that lag short on near-mirror surfaces where it would be most visible.
//
// Everything here runs on the reflection grid (see reflectionGridExtent); the history is kept at
// that resolution and restarts whenever the reflection scale changes.

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    int2 pixel = int2(dispatchThreadId.xy);
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    if (!insideReflectionGrid(frame, pixel))
        return;
    RWTexture2D<float4> radianceImage = ResourceDescriptorHeap[frame.reflectionRadiance];
    RWTexture2D<float4> historyImage = ResourceDescriptorHeap[frame.reflectionHistory];
    ReflectionSurface surface = loadReflectionCell(frame, frame.reflectionGuide, pixel);
    if (!surface.valid)
    {
        historyImage[pixel] = float4(0.0);
        return;
    }

    float3 current = radianceImage[pixel].rgb;
    float3 firstMoment = 0.0;
    float3 secondMoment = 0.0;
    float sampleCount = 0.0;
    float neighbourMaximum = 0.0;
    bool hasNeighbour = false;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 tap = pixel + int2(x, y);
            if (!insideReflectionGrid(frame, tap))
                continue;
            ReflectionSurface other = loadReflectionCell(frame, frame.reflectionGuide, tap);
            if (surfaceSimilarity(surface, other, 16.0) < 0.05)
                continue;
            float3 value = radianceImage[tap].rgb;
            firstMoment += value;
            secondMoment += value * value;
            sampleCount += 1.0;
            if (x != 0 || y != 0)
            {
                neighbourMaximum = max(neighbourMaximum, luminance(value));
                hasNeighbour = true;
            }
        }
    }
    float3 mean = firstMoment / max(sampleCount, 1.0);
    float3 sigma = sqrt(max(secondMoment / max(sampleCount, 1.0) - mean * mean, 0.0));

    float4 history = float4(0.0);
    if ((frame.flags & kFrameFlagReflectionHistoryValid) != 0u)
    {
        float3 position = reconstructWorldPosition(uint2(reflectionCellPixel(frame, pixel)), surface.distance);
        float4 previousClip = float4(dot(frame.previousViewProjectionRow0, float4(position, 1.0)),
                                     dot(frame.previousViewProjectionRow1, float4(position, 1.0)),
                                     dot(frame.previousViewProjectionRow2, float4(position, 1.0)),
                                     dot(frame.previousViewProjectionRow3, float4(position, 1.0)));
        if (previousClip.w > 0.0)
        {
            float2 previousUv = previousClip.xy / previousClip.w * 0.5 + 0.5;
            float2 previousPixel = previousUv * float2(reflectionGridExtent(frame)) - 0.5;
            int2 base = int2(floor(previousPixel));
            float2 fraction = previousPixel - float2(base);
            ReflectionSurface expected = surface;
            expected.distance = length(position - frame.previousCameraPositionPixelSpread.xyz);
            RWTexture2D<float4> previousHistory = ResourceDescriptorHeap[frame.previousReflectionHistory];
            float4 sum = 0.0;
            float weightSum = 0.0;
            for (int tapIndex = 0; tapIndex < 4; ++tapIndex)
            {
                int2 offset = int2(tapIndex & 1, tapIndex >> 1);
                int2 tap = base + offset;
                if (!insideReflectionGrid(frame, tap))
                    continue;
                float2 bilinear = lerp(1.0 - fraction, fraction, float2(offset));
                ReflectionSurface previous = loadReflectionCell(frame, frame.previousReflectionGuide, tap);
                float weight = bilinear.x * bilinear.y * surfaceSimilarity(expected, previous, 16.0);
                if (weight <= 1.0e-4)
                    continue;
                sum += previousHistory[tap] * weight;
                weightSum += weight;
            }
            if (weightSum > 0.05)
                history = sum / weightSum;
        }
    }

    // Firefly suppression for glossy surfaces: a sample more than twice as bright as every
    // matching neighbour is scaled down to that; on a thin feature with no matching neighbour,
    // to four times its own history. Left in, one rare bright ray (a sky or sunlit hit from a dark
    // surface) lingers in the history for its whole length, and on a reduced grid the filters and
    // upsample spread it into a block or a dotted lattice. The moments keep the raw sample, so
    // the history clamp still widens where the radiance really is high-variance. Near-mirror
    // surfaces, whose thin highlights are legitimately brighter than their surroundings and whose
    // history is short anyway, are exempt.
    bool hasHistory = history.a > 0.0;
    float currentLuminance = luminance(current);
    if (reflectionFilterScale(surface.roughness) > 0.0 && currentLuminance > 0.0 && (hasNeighbour || hasHistory))
    {
        float ceiling = hasNeighbour ? 2.0 * neighbourMaximum : 4.0 * luminance(history.rgb) + 1.0e-4;
        if (currentLuminance > ceiling)
            current *= ceiling / currentLuminance;
    }

    float maximumHistory = 1.0 + (frame.reflectionParameters.x - 1.0) * saturate(surface.roughness * 3.0);
    float historyLength = min(history.a + 1.0, maximumHistory);
    float3 accumulated = current;
    if (hasHistory)
    {
        float clampSigma = frame.reflectionParameters.z;
        float3 clamped = clamp(history.rgb, mean - sigma * clampSigma, mean + sigma * clampSigma);
        accumulated = lerp(clamped, current, 1.0 / historyLength);
        // Cells with no matching neighbour (thin features such as trim) get no help from the
        // spatial filter and no neighbour ceiling, so their history also uses a luminance-
        // weighted blend (Karis), each side weighted by 1 / (1 + L / history luminance), which
        // keeps outliers from dominating it. It darkens high-variance signals slightly, so it
        // is not used where the filter can average instead.
        if (!hasNeighbour)
        {
            float reference = max(luminance(clamped), 1.0e-4);
            float currentWeight = (1.0 / historyLength) / (1.0 + luminance(current) / reference);
            float historyWeight = (1.0 - 1.0 / historyLength) / (1.0 + luminance(clamped) / reference);
            accumulated = (current * currentWeight + clamped * historyWeight) / (currentWeight + historyWeight);
        }
    }
    historyImage[pixel] = float4(accumulated, historyLength);
}
