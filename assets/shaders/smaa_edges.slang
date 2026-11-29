static const uint kInvalidIndex = 0xffffffffu;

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

float3 perceptualColor(Texture2D<float4> hdr, int2 pixel)
{
    float3 color = max(hdr.Load(int3(clampPixel(pixel), 0)).rgb, 0.0);
    if (pushData.outputMode == 1u)
        return sqrt(color / (1.0 + color));
    return sqrt(saturate(color));
}

float colorDifference(float3 a, float3 b)
{
    float3 difference = abs(a - b);
    return max(difference.r, max(difference.g, difference.b));
}

bool surfaceBoundary(Texture2D<uint2> visibility, int2 a, int2 b)
{
    uint aInstance = visibility.Load(int3(clampPixel(a), 0)).x;
    uint bInstance = visibility.Load(int3(clampPixel(b), 0)).x;
    bool aGeometry = aInstance != kInvalidIndex;
    bool bGeometry = bInstance != kInvalidIndex;
    // A cooked glTF commonly has one flattened instance per primitive. Treating
    // every instance change as a silhouette forces a white outline around every
    // material part. Only foreground/background transitions are unconditionally
    // structural; geometry/geometry boundaries still use color contrast.
    return aGeometry != bGeometry;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (dispatchThreadId.x >= pushData.outputWidth || dispatchThreadId.y >= pushData.outputHeight)
        return;

    int2 pixel = int2(dispatchThreadId.xy);
    Texture2D<float4> hdr = ResourceDescriptorHeap[pushData.hdrSampledDescriptorIndex];
    Texture2D<uint2> visibility = ResourceDescriptorHeap[pushData.visibilityDescriptorIndex];
    RWTexture2D<float4> edges = ResourceDescriptorHeap[pushData.hdrStorageDescriptorIndex];

    float3 center = perceptualColor(hdr, pixel);
    float leftDelta = colorDifference(center, perceptualColor(hdr, pixel + int2(-1, 0)));
    float topDelta = colorDifference(center, perceptualColor(hdr, pixel + int2(0, -1)));
    float rightDelta = colorDifference(center, perceptualColor(hdr, pixel + int2(1, 0)));
    float bottomDelta = colorDifference(center, perceptualColor(hdr, pixel + int2(0, 1)));
    float left2Delta = colorDifference(perceptualColor(hdr, pixel + int2(-1, 0)),
                                       perceptualColor(hdr, pixel + int2(-2, 0)));
    float top2Delta = colorDifference(perceptualColor(hdr, pixel + int2(0, -1)),
                                      perceptualColor(hdr, pixel + int2(0, -2)));
    float localMaximum = max(max(leftDelta, topDelta),
                             max(max(rightDelta, bottomDelta), max(left2Delta, top2Delta)));

    // Ultra-quality preset: retain lower-contrast subpixel edges while the
    // local-contrast test below keeps broad gradients out of the edge map.
    const float threshold = 0.050;
    float leftEdge = leftDelta >= threshold && leftDelta >= localMaximum * 0.5
                         ? saturate((leftDelta - threshold) / (threshold * 1.5))
                         : 0.0;
    float topEdge = topDelta >= threshold && topDelta >= localMaximum * 0.5
                        ? saturate((topDelta - threshold) / (threshold * 1.5))
                        : 0.0;
    if (surfaceBoundary(visibility, pixel, pixel + int2(-1, 0)))
        leftEdge = 1.0;
    if (surfaceBoundary(visibility, pixel, pixel + int2(0, -1)))
        topEdge = 1.0;

    edges[pixel] = float4(leftEdge, topEdge, 0.0, 1.0);
}
