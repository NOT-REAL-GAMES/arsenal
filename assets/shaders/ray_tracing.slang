#ifndef ARSENAL_RAY_TRACING_SLANG
#define ARSENAL_RAY_TRACING_SLANG

// Per-frame constants shared by every ray-query pass. Mirrors arsenal::vulkan::FrameConstants.
// Push data is already at the 256-byte device limit, so anything that does not fit there lives
// in this host-written buffer, one copy per frame in flight.
//
// The TLAS is reached through its device address rather than an acceleration-structure heap
// descriptor: Slang lowers ResourceDescriptorHeap[i] for RaytracingAccelerationStructure to an
// 8-byte-strided view of the heap that ignores the unified descriptor stride, which makes
// traversal read unrelated heap bytes.

static const uint kFrameFlagRayTracedReflections = 1u;
static const uint kFrameFlagReflectionHistoryValid = 2u;

struct FrameConstants
{
    uint2 tlasAddress;
    uint instanceCount;
    uint flags;
    float4 previousViewProjectionRow0;
    float4 previousViewProjectionRow1;
    float4 previousViewProjectionRow2;
    float4 previousViewProjectionRow3;
    // xyz: previous camera position. w: tan(half vertical FOV) * 2 / output height, the angle
    // a pixel subtends, used for ray-cone texture filtering and ray offsets.
    float4 previousCameraPositionPixelSpread;
    uint frameIndex;
    // Storage-image descriptors for this frame's reflection targets and the previous frame's
    // history, all kept in VK_IMAGE_LAYOUT_GENERAL.
    uint reflectionGuide;
    uint previousReflectionGuide;
    uint specularAlbedo;
    uint reflectionRadiance;
    uint reflectionHistory;
    uint previousReflectionHistory;
    uint reflectionFiltered;
    // x: maximum history frames, y: firefly luminance clamp, z: history clamp sigma, w: unused.
    float4 reflectionParameters;
};

FrameConstants loadFrameConstants(uint frameConstantsDescriptorIndex)
{
    StructuredBuffer<FrameConstants> constants = ResourceDescriptorHeap[frameConstantsDescriptorIndex];
    return constants[0];
}

bool frameHasTlas(FrameConstants frame)
{
    return any(frame.tlasAddress != uint2(0u));
}

// Slang's RaytracingAccelerationStructure(uint64_t) constructor also declares
// SPV_KHR_ray_tracing, which requires VK_KHR_ray_tracing_pipeline. Arsenal uses ray queries
// only, and OpConvertUToAccelerationStructureKHR is equally valid under SPV_KHR_ray_query.
RaytracingAccelerationStructure accelerationStructureFromAddress(uint64_t address)
{
    return spirv_asm {
        OpCapability RayQueryKHR;
        OpExtension "SPV_KHR_ray_query";
        result:$$RaytracingAccelerationStructure = OpConvertUToAccelerationStructureKHR $address
    };
}

RaytracingAccelerationStructure frameTlas(FrameConstants frame)
{
    return accelerationStructureFromAddress(uint64_t(frame.tlasAddress.x) |
                                            (uint64_t(frame.tlasAddress.y) << 32));
}

#endif
