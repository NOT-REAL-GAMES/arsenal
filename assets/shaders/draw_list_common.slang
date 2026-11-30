#ifndef ARSENAL_DRAW_LIST_COMMON_SLANG
#define ARSENAL_DRAW_LIST_COMMON_SLANG

// The per-frame draw list (instance_cull.slang): every pass that rasterizes the visibility
// buffer reads its draws (instance, meshlet) from here instead of the scene's static table.
//
// Buffer layout, in uint words:
//   0..2   expand dispatch (x = cluster batches written by the instance pass)
//   3      draws appended by the expand pass (may exceed the capacity)
//   4..6   classify dispatch (x = ceil(draw count / 64)), written by the finalize pass
//   7      draw count clamped to the capacity, written by the finalize pass
//   8      instances that passed culling (statistics)
//   9      impostors appended by the instance pass (may exceed the capacity)
//   10..12 impostor mesh-task draw (x = ceil(impostor count / kImpostorsPerGroup)), finalize pass
//   13     impostor count clamped to the capacity, written by the finalize pass
//   16..   batches: uint2 (instance, first meshlet | (meshlet count - 1) << 26)
//   then   draws: uint2 (instance, meshlet)
//   then   impostors: uint instance

static const uint kDrawListExpandDispatch = 0u;
static const uint kDrawListRawCount = 3u;
static const uint kDrawListClassifyDispatch = 4u;
static const uint kDrawListCount = 7u;
static const uint kDrawListVisibleInstances = 8u;
static const uint kDrawListImpostorRawCount = 9u;
static const uint kDrawListImpostorDraw = 10u;
static const uint kDrawListImpostorCount = 13u;
// Impostor quads one mesh-shader group draws (impostor.slang).
static const uint kImpostorsPerGroup = 32u;
static const uint kDrawListHeaderWords = 16u;
// One batch covers up to this many consecutive meshlets of one instance's chosen LOD.
static const uint kDrawBatchMeshlets = 64u;
static const uint kDrawBatchFirstBits = 26u;

struct DrawParameters
{
    uint drawList;
    uint batchCapacity;
    uint drawCapacity;
    // Largest projected LOD error, in pixels, an instance may show.
    float lodErrorPixels;
    uint instanceCount;
    // Instances whose bounds project smaller than this many pixels across are skipped.
    float minimumPixels;
    // Instances with an impostor draw it when their bounds project smaller than this.
    float impostorPixels;
    uint impostorCapacity;
};

// FrameConstants.drawParameters sits at byte 272 and drawParameters2 at 288 (vulkan_context.hpp).
DrawParameters loadDrawParameters(uint frameConstantsDescriptorIndex)
{
    ByteAddressBuffer constants = ResourceDescriptorHeap[frameConstantsDescriptorIndex];
    uint4 packed = constants.Load<uint4>(272u);
    uint4 packed2 = constants.Load<uint4>(288u);
    DrawParameters parameters;
    parameters.drawList = packed.x;
    parameters.batchCapacity = packed.y;
    parameters.drawCapacity = packed.z;
    parameters.lodErrorPixels = asfloat(packed.w);
    parameters.instanceCount = packed2.x;
    parameters.minimumPixels = asfloat(packed2.y);
    parameters.impostorPixels = asfloat(packed2.z);
    parameters.impostorCapacity = packed2.w;
    return parameters;
}

uint drawListBatchAddress(DrawParameters parameters, uint batch)
{
    return (kDrawListHeaderWords + batch * 2u) * 4u;
}

uint drawListDrawAddress(DrawParameters parameters, uint draw)
{
    return (kDrawListHeaderWords + parameters.batchCapacity * 2u + draw * 2u) * 4u;
}

uint drawListImpostorAddress(DrawParameters parameters, uint impostor)
{
    return (kDrawListHeaderWords + parameters.batchCapacity * 2u + parameters.drawCapacity * 2u + impostor) * 4u;
}

uint drawListCount(uint frameConstantsDescriptorIndex)
{
    DrawParameters parameters = loadDrawParameters(frameConstantsDescriptorIndex);
    ByteAddressBuffer list = ResourceDescriptorHeap[parameters.drawList];
    return list.Load<uint>(kDrawListCount * 4u);
}

// (instance index, meshlet index) of this frame's draw.
uint2 loadDraw(uint frameConstantsDescriptorIndex, uint drawIndex)
{
    DrawParameters parameters = loadDrawParameters(frameConstantsDescriptorIndex);
    ByteAddressBuffer list = ResourceDescriptorHeap[parameters.drawList];
    return list.Load<uint2>(drawListDrawAddress(parameters, drawIndex));
}

#endif
