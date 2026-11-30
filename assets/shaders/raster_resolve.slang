// Merges the compute rasterizer's 64-bit depth | payload buffer into the visibility attachments.
// Drawn full screen inside the visibility pass, after the mesh-shader draws, and only when the
// compute list is non-empty: SV_Depth with the GREATER test keeps whichever rasterizer is nearer, and
// the winning pixels get the same visibility IDs and perspective-correct barycentrics the
// hardware path writes, so compute reconstruction downstream is unchanged.

#include "compute_raster_common.slang"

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

uint loadByte(ByteAddressBuffer buffer, uint address)
{
    uint word = buffer.Load<uint>(address & ~3u);
    return (word >> ((address & 3u) * 8u)) & 0xffu;
}

struct ResolveOutput
{
    uint2 visibility : SV_Target0;
    float2 barycentrics : SV_Target1;
    float depth : SV_Depth;
};

float4 clipPosition(ByteAddressBuffer scene, uint vertexTable, uint primitiveVertexOffset, uint localVertex,
                    float3 positionMinimum, float3 positionExtent, float4 row0, float4 row1, float4 row2)
{
    uint vertexAddress = vertexTable + (primitiveVertexOffset + localVertex) * 32u;
    uint packedXY = scene.Load<uint>(vertexAddress);
    uint packedZ = scene.Load<uint>(vertexAddress + 4u) & 0xffffu;
    float3 quantized = float3(float(packedXY & 0xffffu), float(packedXY >> 16u), float(packedZ)) / 65535.0;
    float4 local = float4(positionMinimum + quantized * positionExtent, 1.0);
    float4 world = float4(dot(row0, local), dot(row1, local), dot(row2, local), 1.0);
    return float4(dot(pushData.mvpRow0, world), dot(pushData.mvpRow1, world), dot(pushData.mvpRow2, world),
                  dot(pushData.mvpRow3, world));
}

struct ResolveVertex
{
    float4 position : SV_Position;
};

// One full-screen triangle, drawn indirectly so the pass costs nothing when compute has no work.
[shader("mesh")]
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void meshMain(out vertices ResolveVertex vertices[3], out indices uint3 triangles[1])
{
    SetMeshOutputCounts(3, 1);
    vertices[0].position = float4(-1.0, -1.0, 0.0, 1.0);
    vertices[1].position = float4(3.0, -1.0, 0.0, 1.0);
    vertices[2].position = float4(-1.0, 3.0, 0.0, 1.0);
    triangles[0] = uint3(0, 1, 2);
}

[shader("fragment")]
ResolveOutput fragmentMain(float4 position: SV_Position)
{
    RasterParameters parameters = loadRasterParameters(pushData.frameConstantsDescriptorIndex);
    RWStructuredBuffer<uint64_t> buffer = ResourceDescriptorHeap[parameters.visibilityBuffer];
    uint2 pixel = uint2(position.xy);
    uint index = pixel.y * pushData.outputWidth + pixel.x;
    uint64_t value = buffer[index];
    if (value == 0u)
    {
        discard;
    }
    // Leave the buffer cleared for next frame, so no separate clear pass is needed.
    buffer[index] = 0u;
    uint payload = uint(value & 0xffffffffu);
    float depth = asfloat(uint(value >> 32u));
    uint drawIndex = payload >> kRasterTriangleBits;
    uint triangleIndex = payload & ((1u << kRasterTriangleBits) - 1u);

    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    uint primitiveTable = scene.Load<uint>(72u);
    uint vertexTable = scene.Load<uint>(88u);
    uint meshletTable = scene.Load<uint>(104u);
    uint meshletVertexTable = scene.Load<uint>(112u);
    uint meshletTriangleTable = scene.Load<uint>(120u);
    uint instanceTable = scene.Load<uint>(152u);
    uint drawTable = scene.Load<uint>(168u);
    uint instanceIndex = scene.Load<uint>(drawTable + drawIndex * 8u);
    uint meshletIndex = scene.Load<uint>(drawTable + drawIndex * 8u + 4u);
    uint instanceAddress = instanceTable + instanceIndex * 64u;
    float4 row0 = rasterLoadFloat4(scene, instanceAddress + 0u);
    float4 row1 = rasterLoadFloat4(scene, instanceAddress + 16u);
    float4 row2 = rasterLoadFloat4(scene, instanceAddress + 32u);
    uint meshletAddress = meshletTable + meshletIndex * 80u;
    uint meshletVertexOffset = scene.Load<uint>(meshletAddress + 0u);
    uint meshletTriangleOffset = scene.Load<uint>(meshletAddress + 8u);
    uint primitiveIndex = scene.Load<uint>(meshletAddress + 24u);
    uint primitiveAddress = primitiveTable + primitiveIndex * 64u;
    uint primitiveVertexOffset = scene.Load<uint>(primitiveAddress + 0u);
    float3 positionMinimum = rasterLoadFloat3(scene, primitiveAddress + 40u);
    float3 positionExtent = rasterLoadFloat3(scene, primitiveAddress + 52u);
    uint triangleAddress = meshletTriangleTable + meshletTriangleOffset + triangleIndex * 3u;
    uint3 local = uint3(loadByte(scene, triangleAddress), loadByte(scene, triangleAddress + 1u),
                        loadByte(scene, triangleAddress + 2u));
    float4 c0 = clipPosition(scene, vertexTable, primitiveVertexOffset,
                             scene.Load<uint>(meshletVertexTable + (meshletVertexOffset + local.x) * 4u),
                             positionMinimum, positionExtent, row0, row1, row2);
    float4 c1 = clipPosition(scene, vertexTable, primitiveVertexOffset,
                             scene.Load<uint>(meshletVertexTable + (meshletVertexOffset + local.y) * 4u),
                             positionMinimum, positionExtent, row0, row1, row2);
    float4 c2 = clipPosition(scene, vertexTable, primitiveVertexOffset,
                             scene.Load<uint>(meshletVertexTable + (meshletVertexOffset + local.z) * 4u),
                             positionMinimum, positionExtent, row0, row1, row2);

    // Perspective-correct barycentrics in homogeneous clip space (valid even when a vertex is
    // behind the eye): the weights b with sum(b_i * (x_i - px w_i)) = 0, sum(b_i * (y_i - py w_i)) = 0.
    float2 ndc = (position.xy / float2(float(pushData.outputWidth), float(pushData.outputHeight))) * 2.0 - 1.0;
    float3 a = float3(c0.x - ndc.x * c0.w, c1.x - ndc.x * c1.w, c2.x - ndc.x * c2.w);
    float3 b = float3(c0.y - ndc.y * c0.w, c1.y - ndc.y * c1.w, c2.y - ndc.y * c2.w);
    float3 weights = cross(a, b);
    float sum = weights.x + weights.y + weights.z;
    weights = abs(sum) > 1e-30 ? weights / sum : float3(1.0 / 3.0);
    weights = saturate(weights);

    ResolveOutput output;
    output.visibility = uint2(instanceIndex, (meshletIndex << 8u) | triangleIndex);
    output.barycentrics = weights.xy;
    output.depth = depth;
    return output;
}
