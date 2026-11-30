#ifndef ARSENAL_COMPUTE_RASTER_COMMON_SLANG
#define ARSENAL_COMPUTE_RASTER_COMMON_SLANG

// Shared by the visibility mesh shader, the compute rasterizer and the resolve pass, so all three
// agree on which draws (meshlet placements) each rasterizer owns.
//
// Mesh: every draw goes through task/mesh/fragment shaders (the original path).
// Compute: every opaque draw is rasterized in compute into a 64-bit depth | payload buffer; only
//          alpha-tested draws stay on the mesh pipeline, which can discard.
// Hybrid: as compute, but only draws whose bounding sphere projects smaller than
//         clusterPixels go to compute (Nanite's split: tiny triangles are cheaper in compute,
//         large ones in the hardware rasterizer).

static const uint kRasterModeMesh = 0u;
static const uint kRasterModeCompute = 1u;
static const uint kRasterModeHybrid = 2u;

static const uint kDrawSkipped = 0u;
static const uint kDrawHardware = 1u;
static const uint kDrawCompute = 2u;

// The compute rasterizer's 32-bit payload: draw index << 7 | triangle (meshlets hold at most 124).
static const uint kRasterTriangleBits = 7u;
static const uint kRasterMaxDraws = 1u << (32u - kRasterTriangleBits);

struct RasterParameters
{
    uint mode;
    float clusterPixels;
    uint visibilityBuffer;
    // Draw lists written by raster_classify.slang each frame (uint words): [0..2] the compute
    // rasterizer's indirect dispatch (count, 1, 1), [3] the hardware draw count, then the
    // hardware draw indices from word 4 and the compute ones from word 4 + drawCount.
    uint drawLists;
};

static const uint kRasterListHeaderWords = 4u;

// FrameConstants.rasterParameters sits at byte 240 (see vulkan_context.hpp).
RasterParameters loadRasterParameters(uint frameConstantsDescriptorIndex)
{
    ByteAddressBuffer constants = ResourceDescriptorHeap[frameConstantsDescriptorIndex];
    uint4 packed = constants.Load<uint4>(240u);
    RasterParameters parameters;
    parameters.mode = packed.x;
    parameters.clusterPixels = asfloat(packed.y);
    parameters.visibilityBuffer = packed.z;
    parameters.drawLists = packed.w;
    return parameters;
}

float3 rasterLoadFloat3(ByteAddressBuffer scene, uint address)
{
    return float3(asfloat(scene.Load<uint>(address)), asfloat(scene.Load<uint>(address + 4u)),
                  asfloat(scene.Load<uint>(address + 8u)));
}

float4 rasterLoadFloat4(ByteAddressBuffer scene, uint address)
{
    return float4(asfloat(scene.Load<uint>(address)), asfloat(scene.Load<uint>(address + 4u)),
                  asfloat(scene.Load<uint>(address + 8u)), asfloat(scene.Load<uint>(address + 12u)));
}

// Which rasterizer owns a draw. Draws the visibility pass never shows (coarser LODs, blended or
// transmissive materials) are skipped by the compute rasterizer and left to the mesh shader,
// which already drops or discards them.
uint classifyDraw(ByteAddressBuffer scene, uint drawIndex, RasterParameters parameters, float3 eye,
                  float tanHalfFov, uint outputHeight)
{
    if (parameters.mode == kRasterModeMesh || drawIndex >= kRasterMaxDraws)
    {
        return kDrawHardware;
    }
    uint instanceTable = scene.Load<uint>(152u);
    uint drawTable = scene.Load<uint>(168u);
    uint meshletTable = scene.Load<uint>(104u);
    uint primitiveTable = scene.Load<uint>(72u);
    uint instanceIndex = scene.Load<uint>(drawTable + drawIndex * 8u);
    uint meshletIndex = scene.Load<uint>(drawTable + drawIndex * 8u + 4u);
    uint meshletAddress = meshletTable + meshletIndex * 80u;
    if (scene.Load<uint>(meshletAddress + 28u) != 0u)
    {
        return kDrawSkipped;
    }
    uint primitiveIndex = scene.Load<uint>(meshletAddress + 24u);
    uint materialIndex = scene.Load<uint>(primitiveTable + primitiveIndex * 64u + 28u);
    if (materialIndex < scene.Load<uint>(128u))
    {
        uint materialAddress = scene.Load<uint>(136u) + materialIndex * 512u;
        uint flags = scene.Load<uint>(materialAddress + 112u);
        float transmission = asfloat(scene.Load<uint>(materialAddress + 56u));
        if ((flags & 3u) != 0u || transmission > 0.0)
        {
            return kDrawHardware;
        }
    }
    if (parameters.mode == kRasterModeCompute)
    {
        return kDrawCompute;
    }

    uint instanceAddress = instanceTable + instanceIndex * 64u;
    float4 row0 = rasterLoadFloat4(scene, instanceAddress + 0u);
    float4 row1 = rasterLoadFloat4(scene, instanceAddress + 16u);
    float4 row2 = rasterLoadFloat4(scene, instanceAddress + 32u);
    float3 center = rasterLoadFloat3(scene, meshletAddress + 32u);
    float radius = asfloat(scene.Load<uint>(meshletAddress + 44u));
    float3 worldCenter = float3(dot(row0.xyz, center) + row0.w, dot(row1.xyz, center) + row1.w,
                                dot(row2.xyz, center) + row2.w);
    float scale = sqrt(max(dot(float3(row0.x, row1.x, row2.x), float3(row0.x, row1.x, row2.x)),
                           max(dot(float3(row0.y, row1.y, row2.y), float3(row0.y, row1.y, row2.y)),
                               dot(float3(row0.z, row1.z, row2.z), float3(row0.z, row1.z, row2.z)))));
    float worldRadius = radius * scale;
    float distance = length(worldCenter - eye);
    if (distance <= worldRadius)
    {
        return kDrawHardware;
    }
    float diameterPixels = worldRadius * float(outputHeight) / (distance * tanHalfFov);
    return diameterPixels < parameters.clusterPixels ? kDrawCompute : kDrawHardware;
}

#endif
