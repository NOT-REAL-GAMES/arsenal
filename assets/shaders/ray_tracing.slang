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
static const uint kFrameFlagGlobalIllumination = 4u;
static const uint kFrameFlagGiHistoryValid = 8u;
// Sun shadows are traced at reduced resolution by sun_shadow.slang instead of inline in PBR.
static const uint kFrameFlagScaledShadows = 16u;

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
    // Split radiance cascades: GiConstants buffer and the diffuse-albedo storage image.
    uint giConstants;
    uint diffuseAlbedo;
    // Cubemap specular the PBR pass leaves for the GI composite to scale (RGBA16F image).
    uint environmentSpecular;
    // This frame's offset of the traced pixel within each GI ray-grid cell, x / y in 0.16 fixed
    // point (low / high 16 bits).
    uint giRaySelection;
    // x: LOD scale (pixel angle * probe spacing in pixels), y: c0 interval length in probe
    // spacings, z: firefly luminance clamp, w: environment roughness used for misses.
    float4 giParameters;
    // xy: per-frame ray-direction jitter in [0, 1)^2, z: maximum history frames per probe,
    // w: largest factor the GI / environment ratio may scale cubemap specular by.
    float4 giJitter;
    // x: opaque-copy mip refraction samples (-log2 of the refraction scale), y: the copy's last
    // mip level, zw: unused.
    float4 refractionParameters;
    // Grids the scaled effects run on, packed width | height << 16: x reflections, y GI rays,
    // z sun shadows. Each grid cell stands for the output pixel scaledGridPixel gives. w: this
    // frame's offset of the traced pixel within each reflection cell, x / y in 0.16 fixed point.
    uint4 scaledExtents;
    // Scaled sun shadows: x unshadowed sun light (RGBA16F), y visibility mask (R32F) storage
    // images, zw unused.
    uint4 shadowTargets;
    // Visibility rasterizer (compute_raster_common.slang): x mode, y hybrid cluster size in
    // pixels (float bits), z the compute rasterizer's 64-bit buffer, w unused.
    uint4 rasterParameters;
    // x: hybrid triangle-size threshold in pixels (float bits), yzw unused.
    uint4 rasterParameters2;
};

uint2 unpackExtent(uint packed)
{
    return uint2(packed & 0xffffu, packed >> 16u);
}

// The output pixel a cell of a reduced-resolution grid samples: the pixel under the cell centre.
int2 scaledGridPixel(int2 cell, uint2 extent, uint2 output)
{
    float2 centre = (float2(cell) + 0.5) * float2(output) / float2(extent);
    return int2(min(centre, float2(output) - 1.0));
}

// Continuous grid coordinate of an output pixel's centre, for bilinear upsampling.
float2 scaledGridPosition(int2 pixel, uint2 extent, uint2 output)
{
    return (float2(pixel) + 0.5) * float2(extent) / float2(output) - 0.5;
}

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
