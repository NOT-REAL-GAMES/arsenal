// Shared ray-query access. Mirrors arsenal::vulkan::RayTracingConstants.
//
// The TLAS is reached through a storage buffer holding its device address rather than an
// acceleration-structure heap descriptor: Slang lowers ResourceDescriptorHeap[i] for
// RaytracingAccelerationStructure to an 8-byte-strided view of the heap that ignores the
// unified descriptor stride, which makes traversal read unrelated heap bytes.
struct RayTracingConstants
{
    uint2 tlasAddress;
    uint instanceCount;
    uint reserved;
};

bool sceneHasTlas(uint rayTracingDescriptorIndex)
{
    return rayTracingDescriptorIndex != 0u;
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

RaytracingAccelerationStructure loadSceneTlas(uint rayTracingDescriptorIndex)
{
    StructuredBuffer<RayTracingConstants> constants = ResourceDescriptorHeap[rayTracingDescriptorIndex];
    uint2 address = constants[0].tlasAddress;
    return accelerationStructureFromAddress(uint64_t(address.x) | (uint64_t(address.y) << 32));
}
