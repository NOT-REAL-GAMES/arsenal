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

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    RWByteAddressBuffer state = ResourceDescriptorHeap[pushData.exposureDescriptorIndex];
    uint total = 0u;
    for (uint bin = 0u; bin < 256u; ++bin)
        total += state.Load<uint>(bin * 4u);

    float targetEv = pushData.exposureParameters.x;
    if (pushData.exposureAdaptation.z > 0.5 && total != 0u)
    {
        uint low = uint(float(total) * 0.01);
        uint high = uint(float(total) * 0.95);
        uint highlightRank = max(uint(float(total) * 0.98), 1u);
        uint cumulative = 0u;
        uint accepted = 0u;
        float weightedLogLuminance = 0.0;
        float highlightLogLuminance = 16.0;
        bool foundHighlight = false;
        for (uint bin = 0u; bin < 256u; ++bin)
        {
            uint count = state.Load<uint>(bin * 4u);
            uint next = cumulative + count;
            uint begin = max(cumulative, low);
            uint end = min(next, high);
            uint used = end > begin ? end - begin : 0u;
            float logLuminance = -12.0 + (float(bin) + 0.5) * (28.0 / 256.0);
            weightedLogLuminance += logLuminance * float(used);
            accepted += used;
            if (!foundHighlight && next >= highlightRank)
            {
                highlightLogLuminance = logLuminance;
                foundHighlight = true;
            }
            cumulative = next;
        }
        if (accepted != 0u)
        {
            float averageLogLuminance = weightedLogLuminance / float(accepted);
            targetEv = log2(0.18) - averageLogLuminance + pushData.exposureParameters.x;
            // Keep the 98th percentile near the start of AgX's shoulder instead
            // of allowing a dark geometric mean to drive bright materials into
            // a featureless white clip. Explicit EV compensation moves the
            // highlight target along with the user's intent.
            float highlightLimitEv = 2.0 + pushData.exposureParameters.x -
                                     highlightLogLuminance;
            targetEv = min(targetEv, highlightLimitEv);
        }
    }
    targetEv = clamp(targetEv, pushData.exposureParameters.y, pushData.exposureParameters.z);

    uint initialized = state.Load<uint>(1032u);
    float previousEv = asfloat(state.Load<uint>(1028u));
    bool reset = pushData.cameraCut != 0u || initialized == 0u || !isfinite(previousEv);
    float adaptedEv = targetEv;
    if (!reset)
    {
        float speed = targetEv > previousEv ? pushData.exposureAdaptation.x
                                            : pushData.exposureAdaptation.y;
        float blend = 1.0 - exp(-max(speed, 0.0) * max(pushData.exposureParameters.w, 0.0));
        adaptedEv = lerp(previousEv, targetEv, saturate(blend));
    }
    state.Store(1024u, asuint(exp2(adaptedEv)));
    state.Store(1028u, asuint(adaptedEv));
    state.Store(1032u, 1u);
}
