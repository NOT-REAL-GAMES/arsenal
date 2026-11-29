struct FramePushData
{
    uint sceneDescriptorIndex;
    uint renderScene;
    uint drawCount;
    uint wireframe;
    float4 mvpRow0;
    float4 mvpRow1;
    float4 mvpRow2;
    float4 mvpRow3;
    uint visibilityDescriptorIndex;
    uint barycentricDescriptorIndex;
    uint hdrStorageDescriptorIndex;
    uint hdrSampledDescriptorIndex;
    uint outputWidth;
    uint outputHeight;
    uint showEnvironment;
    uint outputMode;
    float4 cameraPosition;
    float4 cameraRightTanAspect;
    float4 cameraUpTan;
    float4 cameraForwardExposure;
    float4 sunDirectionIntensity;
    float4 sunColorEnvironment;
    uint exposureDescriptorIndex;
    uint environmentDescriptorIndex;
    uint frameConstantsDescriptorIndex;
    uint cameraCut;
    float4 exposureParameters;
    float4 exposureAdaptation;
};

[[vk::push_constant]]
FramePushData pushData;

int2 clampPixel(int2 pixel)
{
    return clamp(pixel, int2(0), int2(pushData.outputWidth, pushData.outputHeight) - 1);
}

float4 loadHdr(Texture2D<float4> hdr, int2 pixel)
{
    return hdr.Load(int3(clampPixel(pixel), 0));
}

float perceptualLuma(float3 hdrColor)
{
    float3 color = max(hdrColor, 0.0);
    float3 compressed = pushData.outputMode == 1u ? sqrt(color / (1.0 + color))
                                                  : sqrt(saturate(color));
    return dot(compressed, float3(0.2126, 0.7152, 0.0722));
}

float sampleLuma(Texture2D<float4> hdr, SamplerState linearSampler, float2 uv,
                 float2 inverseExtent)
{
    uv = clamp(uv, inverseExtent * 0.5, 1.0 - inverseExtent * 0.5);
    return perceptualLuma(hdr.SampleLevel(linearSampler, uv, 0.0).rgb);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (dispatchThreadId.x >= pushData.outputWidth || dispatchThreadId.y >= pushData.outputHeight)
        return;

    int2 pixel = int2(dispatchThreadId.xy);
    Texture2D<float4> hdr = ResourceDescriptorHeap[pushData.hdrSampledDescriptorIndex];
    Texture2D<float4> weightsImage = ResourceDescriptorHeap[pushData.visibilityDescriptorIndex];
    RWTexture2D<float4> resolved = ResourceDescriptorHeap[pushData.hdrStorageDescriptorIndex];
    SamplerState linearSampler = SamplerDescriptorHeap[0];
    float4 center = loadHdr(hdr, pixel);
    float4 weights = weightsImage.Load(int3(pixel, 0));
    float horizontal = weights.x + weights.y;
    float vertical = weights.z + weights.w;
    float morphologicalStrength = max(horizontal, vertical);
    float4 morphological = center;

    if (max(horizontal, vertical) > 1.0e-5)
    {
        if (horizontal >= vertical)
        {
            float scale = horizontal > 0.55 ? 0.55 / horizontal : 1.0;
            weights.xy *= scale;
            horizontal = weights.x + weights.y;
            float4 left = loadHdr(hdr, pixel + int2(-1, 0));
            float4 right = loadHdr(hdr, pixel + int2(1, 0));
            morphological = center * (1.0 - horizontal) + left * weights.x + right * weights.y;
        }
        else
        {
            float scale = vertical > 0.55 ? 0.55 / vertical : 1.0;
            weights.zw *= scale;
            vertical = weights.z + weights.w;
            float4 top = loadHdr(hdr, pixel + int2(0, -1));
            float4 bottom = loadHdr(hdr, pixel + int2(0, 1));
            morphological = center * (1.0 - vertical) + top * weights.z + bottom * weights.w;
        }
    }

    // A conservative FXAA-quality search catches residual subpixel aliasing in
    // normal maps, emissive detail, and thin geometry not represented by the
    // visibility boundary map. It runs in perceptually compressed HDR space so
    // very bright highlights do not dominate the contrast threshold.
    float lumaCenter = perceptualLuma(center.rgb);
    float lumaNorth = perceptualLuma(loadHdr(hdr, pixel + int2(0, -1)).rgb);
    float lumaSouth = perceptualLuma(loadHdr(hdr, pixel + int2(0, 1)).rgb);
    float lumaWest = perceptualLuma(loadHdr(hdr, pixel + int2(-1, 0)).rgb);
    float lumaEast = perceptualLuma(loadHdr(hdr, pixel + int2(1, 0)).rgb);
    float lumaNorthWest = perceptualLuma(loadHdr(hdr, pixel + int2(-1, -1)).rgb);
    float lumaNorthEast = perceptualLuma(loadHdr(hdr, pixel + int2(1, -1)).rgb);
    float lumaSouthWest = perceptualLuma(loadHdr(hdr, pixel + int2(-1, 1)).rgb);
    float lumaSouthEast = perceptualLuma(loadHdr(hdr, pixel + int2(1, 1)).rgb);

    float lumaMinimum = min(lumaCenter, min(min(lumaNorth, lumaSouth), min(lumaWest, lumaEast)));
    float lumaMaximum = max(lumaCenter, max(max(lumaNorth, lumaSouth), max(lumaWest, lumaEast)));
    float lumaRange = lumaMaximum - lumaMinimum;
    float rangeThreshold = max(0.025, lumaMaximum * 0.055);
    if (lumaRange < rangeThreshold)
    {
        resolved[pixel] = morphological;
        return;
    }

    float horizontalEdge = abs(lumaNorthWest - 2.0 * lumaNorth + lumaNorthEast) +
                           2.0 * abs(lumaWest - 2.0 * lumaCenter + lumaEast) +
                           abs(lumaSouthWest - 2.0 * lumaSouth + lumaSouthEast);
    float verticalEdge = abs(lumaNorthWest - 2.0 * lumaWest + lumaSouthWest) +
                         2.0 * abs(lumaNorth - 2.0 * lumaCenter + lumaSouth) +
                         abs(lumaNorthEast - 2.0 * lumaEast + lumaSouthEast);
    bool isHorizontal = horizontalEdge >= verticalEdge;

    float lumaNegative = isHorizontal ? lumaNorth : lumaWest;
    float lumaPositive = isHorizontal ? lumaSouth : lumaEast;
    float gradientNegative = abs(lumaNegative - lumaCenter);
    float gradientPositive = abs(lumaPositive - lumaCenter);
    bool negativeIsSteepest = gradientNegative >= gradientPositive;
    float scaledGradient = max(gradientNegative, gradientPositive) * 0.25;

    float2 inverseExtent = 1.0 / float2(pushData.outputWidth, pushData.outputHeight);
    float2 uv = (float2(pixel) + 0.5) * inverseExtent;
    float normalStep = isHorizontal ? inverseExtent.y : inverseExtent.x;
    float selectedLuma = negativeIsSteepest ? lumaNegative : lumaPositive;
    if (negativeIsSteepest)
        normalStep = -normalStep;

    float lumaLocalAverage = 0.5 * (lumaCenter + selectedLuma);
    float2 searchOrigin = uv;
    if (isHorizontal)
        searchOrigin.y += normalStep * 0.5;
    else
        searchOrigin.x += normalStep * 0.5;

    float2 tangentStep = isHorizontal ? float2(inverseExtent.x, 0.0)
                                      : float2(0.0, inverseExtent.y);
    float2 negativeUv = searchOrigin - tangentStep;
    float2 positiveUv = searchOrigin + tangentStep;
    float negativeEnd = sampleLuma(hdr, linearSampler, negativeUv, inverseExtent) - lumaLocalAverage;
    float positiveEnd = sampleLuma(hdr, linearSampler, positiveUv, inverseExtent) - lumaLocalAverage;
    bool negativeDone = abs(negativeEnd) >= scaledGradient;
    bool positiveDone = abs(positiveEnd) >= scaledGradient;

    [unroll]
    for (int index = 0; index < 11; ++index)
    {
        if (!negativeDone)
        {
            negativeUv -= tangentStep;
            negativeEnd = sampleLuma(hdr, linearSampler, negativeUv, inverseExtent) - lumaLocalAverage;
            negativeDone = abs(negativeEnd) >= scaledGradient;
        }
        if (!positiveDone)
        {
            positiveUv += tangentStep;
            positiveEnd = sampleLuma(hdr, linearSampler, positiveUv, inverseExtent) - lumaLocalAverage;
            positiveDone = abs(positiveEnd) >= scaledGradient;
        }
    }

    float negativeDistance = isHorizontal ? uv.x - negativeUv.x : uv.y - negativeUv.y;
    float positiveDistance = isHorizontal ? positiveUv.x - uv.x : positiveUv.y - uv.y;
    float shortestDistance = min(negativeDistance, positiveDistance);
    float edgeLength = max(negativeDistance + positiveDistance, 1.0e-6);
    float edgeOffset = saturate(0.5 - shortestDistance / edgeLength);
    float selectedEnd = negativeDistance < positiveDistance ? negativeEnd : positiveEnd;
    bool centerIsDarker = lumaCenter < lumaLocalAverage;
    if ((selectedEnd < 0.0) == centerIsDarker)
        edgeOffset = 0.0;

    float neighborhoodLuma = (2.0 * (lumaNorth + lumaSouth + lumaWest + lumaEast) +
                              lumaNorthWest + lumaNorthEast + lumaSouthWest + lumaSouthEast) /
                             12.0;
    float subpixel = saturate(abs(neighborhoodLuma - lumaCenter) / max(lumaRange, 1.0e-6));
    subpixel = subpixel * subpixel * (3.0 - 2.0 * subpixel);
    subpixel = subpixel * subpixel * 0.75;
    float finalOffset = max(edgeOffset, subpixel);

    float2 finalUv = uv;
    if (isHorizontal)
        finalUv.y += normalStep * finalOffset;
    else
        finalUv.x += normalStep * finalOffset;
    finalUv = clamp(finalUv, inverseExtent * 0.5, 1.0 - inverseExtent * 0.5);
    float4 fxaa = hdr.SampleLevel(linearSampler, finalUv, 0.0);
    float residualStrength = saturate((lumaRange - rangeThreshold) / max(lumaRange, 1.0e-6));
    // FXAA is only a fallback for detail that the morphological pass missed.
    // Letting it dominate an already-classified silhouette shifted the sample
    // back onto the bright surface and recreated a one-pixel white contour.
    float residualSuppression = 1.0 - saturate(morphologicalStrength * 8.0);
    resolved[pixel] = lerp(morphological, fxaa,
                           residualStrength * residualSuppression * 0.70);
}
