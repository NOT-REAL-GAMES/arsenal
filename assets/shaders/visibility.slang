#include "compute_raster_common.slang"
#include "draw_list_common.slang"

struct VisibilityVertex
{
    float4 position : SV_Position;
    float3 color : COLOR0;
    float2 texcoord0 : TEXCOORD0;
    float2 texcoord1 : TEXCOORD1;
};

struct VisibilityPayload
{
    // First draw (or hardware-list slot) of this task group's mesh groups.
    uint base;
};

// Mesh groups one task group launches; the CPU launches enough task groups to cover the draw
// list's capacity (maxMeshWorkGroupTotalCount is 2^22 on current GPUs).
static const uint kVisibilityDrawsPerTask = 1u << 22u;

struct VisibilityPrimitive
{
    uint2 visibility : VISIBILITY0;
    uint materialIndex : MATERIAL0;
};

struct FramePushData
{
    uint sceneDescriptorIndex;
    uint renderScene;
    uint meshletCount;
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

[shader("amplification")]
[numthreads(1, 1, 1)]
void taskMain(uint threadIndex : SV_GroupIndex, uint3 groupId : SV_GroupID)
{
    VisibilityPayload payload;
    payload.base = groupId.x * kVisibilityDrawsPerTask;
    if (threadIndex == 0)
    {
        uint drawCount = groupId.x == 0u ? 1u : 0u;
        if (pushData.renderScene != 0)
        {
            drawCount = drawListCount(pushData.frameConstantsDescriptorIndex);
            // Compute and hybrid modes draw only the hardware list raster_classify.slang built.
            RasterParameters raster = loadRasterParameters(pushData.frameConstantsDescriptorIndex);
            if (raster.mode != kRasterModeMesh)
            {
                ByteAddressBuffer lists = ResourceDescriptorHeap[raster.drawLists];
                drawCount = lists.Load<uint>(kRasterListHardwareCount * 4u);
            }
            drawCount = drawCount > payload.base ? min(drawCount - payload.base, kVisibilityDrawsPerTask) : 0u;
        }
        DispatchMesh(drawCount, 1, 1, payload);
    }
}

uint loadByte(ByteAddressBuffer buffer, uint address)
{
    uint word = buffer.Load<uint>(address & ~3u);
    return (word >> ((address & 3u) * 8u)) & 0xffu;
}

float unpackFloat16(uint bits)
{
    float sign = (bits & 0x8000u) != 0 ? -1.0 : 1.0;
    uint exponent = (bits >> 10u) & 0x1fu;
    uint mantissa = bits & 0x3ffu;
    if (exponent == 0u)
    {
        return sign * float(mantissa) * (1.0 / 16777216.0);
    }
    if (exponent == 31u)
    {
        return sign * (mantissa == 0u ? asfloat(0x7f800000u) : asfloat(0x7fc00000u));
    }
    return sign * (1.0 + float(mantissa) * (1.0 / 1024.0)) * exp2(float(int(exponent) - 15));
}

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void meshMain(
    uint threadIndex : SV_GroupIndex,
    uint3 groupId : SV_GroupID,
    in payload VisibilityPayload payload,
    out vertices VisibilityVertex vertices[64],
    out indices uint3 triangles[124],
    out primitives VisibilityPrimitive primitiveData[124])
{
    if (pushData.renderScene == 0)
    {
        SetMeshOutputCounts(3, 1);
        if (threadIndex == 0)
        {
            vertices[0].position = float4(-0.65,  0.55, 0.5, 1.0);
            vertices[1].position = float4( 0.65,  0.55, 0.5, 1.0);
            vertices[2].position = float4( 0.00, -0.65, 0.5, 1.0);
            vertices[0].color = float3(0.08, 0.45, 1.00);
            vertices[1].color = float3(0.12, 1.00, 0.48);
            vertices[2].color = float3(1.00, 0.16, 0.28);
            vertices[0].texcoord0 = float2(0.0, 0.0);
            vertices[1].texcoord0 = float2(1.0, 0.0);
            vertices[2].texcoord0 = float2(0.5, 1.0);
            vertices[0].texcoord1 = float2(0.0, 0.0);
            vertices[1].texcoord1 = float2(1.0, 0.0);
            vertices[2].texcoord1 = float2(0.5, 1.0);
            triangles[0] = uint3(0, 1, 2);
            primitiveData[0].visibility = uint2(0, 0);
            primitiveData[0].materialIndex = 0xffffffffu;
        }
        return;
    }

    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    uint primitiveTable = scene.Load<uint>(72);
    uint vertexTable = scene.Load<uint>(88);
    uint meshletTable = scene.Load<uint>(104);
    uint meshletVertexTable = scene.Load<uint>(112);
    uint meshletTriangleTable = scene.Load<uint>(120);
    uint instanceTable = scene.Load<uint>(152);
    uint drawIndex = payload.base + groupId.x;
    RasterParameters raster = loadRasterParameters(pushData.frameConstantsDescriptorIndex);
    if (raster.mode != kRasterModeMesh)
    {
        ByteAddressBuffer lists = ResourceDescriptorHeap[raster.drawLists];
        drawIndex = lists.Load<uint>((kRasterListHeaderWords + drawIndex) * 4u);
    }
    uint2 draw = loadDraw(pushData.frameConstantsDescriptorIndex, drawIndex);
    uint instanceIndex = draw.x;
    uint meshletIndex = draw.y;
    uint instanceAddress = instanceTable + instanceIndex * 64u;
    float4 worldRow0 = float4(
        asfloat(scene.Load<uint>(instanceAddress + 0u)),
        asfloat(scene.Load<uint>(instanceAddress + 4u)),
        asfloat(scene.Load<uint>(instanceAddress + 8u)),
        asfloat(scene.Load<uint>(instanceAddress + 12u)));
    float4 worldRow1 = float4(
        asfloat(scene.Load<uint>(instanceAddress + 16u)),
        asfloat(scene.Load<uint>(instanceAddress + 20u)),
        asfloat(scene.Load<uint>(instanceAddress + 24u)),
        asfloat(scene.Load<uint>(instanceAddress + 28u)));
    float4 worldRow2 = float4(
        asfloat(scene.Load<uint>(instanceAddress + 32u)),
        asfloat(scene.Load<uint>(instanceAddress + 36u)),
        asfloat(scene.Load<uint>(instanceAddress + 40u)),
        asfloat(scene.Load<uint>(instanceAddress + 44u)));
    uint meshletAddress = meshletTable + meshletIndex * 80u;
    uint meshletVertexOffset = scene.Load<uint>(meshletAddress + 0u);
    uint meshletTriangleOffset = scene.Load<uint>(meshletAddress + 8u);
    uint vertexCount = scene.Load<uint>(meshletAddress + 16u);
    uint triangleCount = scene.Load<uint>(meshletAddress + 20u);
    uint primitiveIndex = scene.Load<uint>(meshletAddress + 24u);

    SetMeshOutputCounts(vertexCount, triangleCount);
    uint primitiveAddress = primitiveTable + primitiveIndex * 64u;
    uint primitiveVertexOffset = scene.Load<uint>(primitiveAddress + 0u);
    float3 positionMinimum = float3(
        asfloat(scene.Load<uint>(primitiveAddress + 40u)),
        asfloat(scene.Load<uint>(primitiveAddress + 44u)),
        asfloat(scene.Load<uint>(primitiveAddress + 48u)));
    float3 positionExtent = float3(
        asfloat(scene.Load<uint>(primitiveAddress + 52u)),
        asfloat(scene.Load<uint>(primitiveAddress + 56u)),
        asfloat(scene.Load<uint>(primitiveAddress + 60u)));

    if (threadIndex < vertexCount)
    {
        uint localVertex = scene.Load<uint>(meshletVertexTable + (meshletVertexOffset + threadIndex) * 4u);
        uint vertexAddress = vertexTable + (primitiveVertexOffset + localVertex) * 32u;
        uint packedXY = scene.Load<uint>(vertexAddress);
        uint packedZ = scene.Load<uint>(vertexAddress + 4u) & 0xffffu;
        float3 quantizedPosition = float3(
            float(packedXY & 0xffffu), float(packedXY >> 16u), float(packedZ)) / 65535.0;
        float3 position = positionMinimum + quantizedPosition * positionExtent;
        float4 localPosition = float4(position, 1.0);
        float4 worldPosition = float4(
            dot(worldRow0, localPosition),
            dot(worldRow1, localPosition),
            dot(worldRow2, localPosition),
            1.0);
        vertices[threadIndex].position = float4(
            dot(pushData.mvpRow0, worldPosition),
            dot(pushData.mvpRow1, worldPosition),
            dot(pushData.mvpRow2, worldPosition),
            dot(pushData.mvpRow3, worldPosition));
        float colorSeed = frac(float(primitiveIndex) * 0.61803398875);
        vertices[threadIndex].color = 0.35 + 0.65 * float3(
            frac(colorSeed + 0.00), frac(colorSeed + 0.37), frac(colorSeed + 0.73));
        uint packedTexcoord = scene.Load<uint>(vertexAddress + 24u);
        vertices[threadIndex].texcoord0 = float2(
            unpackFloat16(packedTexcoord & 0xffffu), unpackFloat16(packedTexcoord >> 16u));
        uint packedTexcoord1 = scene.Load<uint>(vertexAddress + 28u);
        vertices[threadIndex].texcoord1 = float2(
            unpackFloat16(packedTexcoord1 & 0xffffu), unpackFloat16(packedTexcoord1 >> 16u));
    }

    if (threadIndex < triangleCount)
    {
        uint triangleAddress = meshletTriangleTable + meshletTriangleOffset + threadIndex * 3u;
        triangles[threadIndex] = uint3(
            loadByte(scene, triangleAddress + 0u),
            loadByte(scene, triangleAddress + 1u),
            loadByte(scene, triangleAddress + 2u));
        primitiveData[threadIndex].visibility = uint2(instanceIndex, (meshletIndex << 8u) | threadIndex);
        primitiveData[threadIndex].materialIndex = scene.Load<uint>(primitiveAddress + 28u);
    }
}

struct FragmentOutput
{
    uint2 visibility : SV_Target0;
    float2 barycentrics : SV_Target1;
};

[shader("fragment")]
FragmentOutput fragmentMain(
    float3 color : COLOR0,
    float2 texcoord0 : TEXCOORD0,
    float2 texcoord1 : TEXCOORD1,
    float3 barycentrics : SV_Barycentrics,
    nointerpolation uint2 visibility : VISIBILITY0,
    nointerpolation uint materialIndex : MATERIAL0)
{
    float4 surfaceColor = float4(color, 1.0);
    if (pushData.renderScene != 0)
    {
        ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
        uint materialCount = scene.Load<uint>(128u);
        uint materialTable = scene.Load<uint>(136u);
        if (materialIndex < materialCount)
        {
            uint materialAddress = materialTable + materialIndex * 512u;
            surfaceColor = float4(
                asfloat(scene.Load<uint>(materialAddress + 0u)),
                asfloat(scene.Load<uint>(materialAddress + 4u)),
                asfloat(scene.Load<uint>(materialAddress + 8u)),
                asfloat(scene.Load<uint>(materialAddress + 12u)));

            // Base color is slot zero. Upload patches glTF texture indices to
            // resource descriptor-heap indices before copying this buffer.
            uint bindingAddress = materialAddress + 128u;
            uint textureIndex = scene.Load<uint>(bindingAddress + 0u);
            if (textureIndex != 0xffffffffu)
            {
                float2 offset = float2(
                    asfloat(scene.Load<uint>(bindingAddress + 8u)),
                    asfloat(scene.Load<uint>(bindingAddress + 12u)));
                float2 scale = float2(
                    asfloat(scene.Load<uint>(bindingAddress + 16u)),
                    asfloat(scene.Load<uint>(bindingAddress + 20u)));
                float rotation = asfloat(scene.Load<uint>(bindingAddress + 24u));
                float sine;
                float cosine;
                sincos(rotation, sine, cosine);
                uint texCoordIndex = scene.Load<uint>(bindingAddress + 4u);
                float2 transformed = (texCoordIndex == 1u ? texcoord1 : texcoord0) * scale;
                transformed = float2(
                    cosine * transformed.x - sine * transformed.y,
                    sine * transformed.x + cosine * transformed.y) + offset;
                Texture2D<float4> baseColorTexture = ResourceDescriptorHeap[textureIndex];
                uint samplerIndex = scene.Load<uint>(bindingAddress + 28u);
                SamplerState materialSampler = SamplerDescriptorHeap[samplerIndex];
            surfaceColor *= baseColorTexture.Sample(materialSampler, transformed);
            }
            uint flags = scene.Load<uint>(materialAddress + 112u);
            float alphaCutoff = asfloat(scene.Load<uint>(materialAddress + 48u));
            float transmission = asfloat(scene.Load<uint>(materialAddress + 56u));
            if ((flags & 2u) != 0u || transmission > 0.0)
            {
                discard;
            }
            if ((flags & 1u) != 0u && surfaceColor.a < alphaCutoff)
            {
                discard;
            }
        }
    }
    FragmentOutput output;
    output.visibility = visibility;
    output.barycentrics = barycentrics.xy;
    return output;
}
