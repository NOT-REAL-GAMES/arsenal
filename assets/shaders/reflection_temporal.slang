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

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    int2 pixel = int2(dispatchThreadId.xy);
    if (!insideOutput(pixel))
        return;
    FrameConstants frame = loadFrameConstants(pushData.frameConstantsDescriptorIndex);
    RWTexture2D<float4> radianceImage = ResourceDescriptorHeap[frame.reflectionRadiance];
    RWTexture2D<float4> historyImage = ResourceDescriptorHeap[frame.reflectionHistory];
    ReflectionSurface surface = loadReflectionSurface(frame.reflectionGuide, pixel);
    if (!surface.valid)
    {
        historyImage[pixel] = float4(0.0);
        return;
    }

    float3 current = radianceImage[pixel].rgb;
    float3 firstMoment = 0.0;
    float3 secondMoment = 0.0;
    float sampleCount = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 tap = pixel + int2(x, y);
            if (!insideOutput(tap))
                continue;
            ReflectionSurface other = loadReflectionSurface(frame.reflectionGuide, tap);
            if (surfaceSimilarity(surface, other, 16.0) < 0.05)
                continue;
            float3 value = radianceImage[tap].rgb;
            firstMoment += value;
            secondMoment += value * value;
            sampleCount += 1.0;
        }
    }
    float3 mean = firstMoment / max(sampleCount, 1.0);
    float3 sigma = sqrt(max(secondMoment / max(sampleCount, 1.0) - mean * mean, 0.0));

    float4 history = float4(0.0);
    if ((frame.flags & kFrameFlagReflectionHistoryValid) != 0u)
    {
        float3 position = reconstructWorldPosition(uint2(pixel), surface.distance);
        float4 previousClip = float4(dot(frame.previousViewProjectionRow0, float4(position, 1.0)),
                                     dot(frame.previousViewProjectionRow1, float4(position, 1.0)),
                                     dot(frame.previousViewProjectionRow2, float4(position, 1.0)),
                                     dot(frame.previousViewProjectionRow3, float4(position, 1.0)));
        if (previousClip.w > 0.0)
        {
            float2 previousUv = previousClip.xy / previousClip.w * 0.5 + 0.5;
            float2 previousPixel = previousUv * float2(pushData.outputWidth, pushData.outputHeight) - 0.5;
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
                if (!insideOutput(tap))
                    continue;
                float2 bilinear = lerp(1.0 - fraction, fraction, float2(offset));
                ReflectionSurface previous = loadReflectionSurface(frame.previousReflectionGuide, tap);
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

    float maximumHistory = 1.0 + (frame.reflectionParameters.x - 1.0) * saturate(surface.roughness * 3.0);
    float historyLength = min(history.a + 1.0, maximumHistory);
    float3 accumulated = current;
    if (history.a > 0.0)
    {
        float clampSigma = frame.reflectionParameters.z;
        float3 clamped = clamp(history.rgb, mean - sigma * clampSigma, mean + sigma * clampSigma);
        accumulated = lerp(clamped, current, 1.0 / historyLength);
    }
    historyImage[pixel] = float4(accumulated, historyLength);
}
