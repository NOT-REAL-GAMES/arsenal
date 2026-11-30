// Draws this frame's impostors (instance_cull.slang appends them): one camera-independent quad
// per instance, facing the baked view nearest the viewer, alpha-tested against that view's
// coverage. Impostor pixels go into the visibility buffer as (instance, kVisibilityImpostor)
// with the atlas UV in the barycentric target; pbr.slang reads the rest from the atlases.

#include "draw_list_common.slang"
#include "impostor_common.slang"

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

struct ImpostorVertex
{
    float4 position : SV_Position;
    float2 quad : TEXCOORD0;
};

struct ImpostorPrimitive
{
    uint instanceIndex : INSTANCE0;
    // cell x | cell y << 8 | grid << 16
    uint cell : CELL0;
    uint materialIndex : MATERIAL0;
};

float4 loadRow(ByteAddressBuffer scene, uint address)
{
    return float4(asfloat(scene.Load<uint>(address)), asfloat(scene.Load<uint>(address + 4u)),
                  asfloat(scene.Load<uint>(address + 8u)), asfloat(scene.Load<uint>(address + 12u)));
}

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void meshMain(uint threadIndex : SV_GroupIndex, uint3 groupId : SV_GroupID,
              out vertices ImpostorVertex vertices[128], out indices uint3 triangles[64],
              out primitives ImpostorPrimitive primitiveData[64])
{
    DrawParameters parameters = loadDrawParameters(pushData.frameConstantsDescriptorIndex);
    ByteAddressBuffer list = ResourceDescriptorHeap[parameters.drawList];
    uint count = list.Load<uint>(kDrawListImpostorCount * 4u);
    uint first = groupId.x * kImpostorsPerGroup;
    uint quads = count > first ? min(count - first, kImpostorsPerGroup) : 0u;
    SetMeshOutputCounts(quads * 4u, quads * 2u);
    if (threadIndex >= quads)
        return;
    uint instanceIndex = list.Load<uint>(drawListImpostorAddress(parameters, first + threadIndex));
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    uint instanceAddress = scene.Load<uint>(152u) + instanceIndex * 64u;
    float4 row0 = loadRow(scene, instanceAddress);
    float4 row1 = loadRow(scene, instanceAddress + 16u);
    float4 row2 = loadRow(scene, instanceAddress + 32u);
    uint flags = scene.Load<uint>(instanceAddress + 60u);
    Impostor impostor = loadImpostor(scene, (flags >> kInstanceImpostorShift) - 1u);

    // The viewer in mesh space, through the inverse of the instance's linear part.
    float3x3 linear = float3x3(row0.xyz, row1.xyz, row2.xyz);
    float3 eye = pushData.cameraPosition.xyz - float3(row0.w, row1.w, row2.w);
    float3 c0 = cross(linear[1], linear[2]);
    float3 c1 = cross(linear[2], linear[0]);
    float3 c2 = cross(linear[0], linear[1]);
    float determinant = dot(linear[0], c0);
    float3 localEye = (c0 * eye.x + c1 * eye.y + c2 * eye.z) / determinant;
    uint2 cell = impostorCell(impostor, localEye - impostor.center);
    float3 direction = impostorCellDirection(impostor, cell);
    float3 right;
    float3 up;
    impostorBasis(direction, right, up);

    static const float2 kCorners[4] = { float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0) };
    for (uint corner = 0u; corner < 4u; ++corner)
    {
        float3 local = impostor.center + (right * kCorners[corner].x + up * kCorners[corner].y) * impostor.radius;
        float4 world = float4(dot(row0.xyz, local) + row0.w, dot(row1.xyz, local) + row1.w,
                              dot(row2.xyz, local) + row2.w, 1.0);
        uint vertex = threadIndex * 4u + corner;
        vertices[vertex].position = float4(dot(pushData.mvpRow0, world), dot(pushData.mvpRow1, world),
                                           dot(pushData.mvpRow2, world), dot(pushData.mvpRow3, world));
        vertices[vertex].quad = kCorners[corner];
    }
    uint base = threadIndex * 4u;
    triangles[threadIndex * 2u] = uint3(base, base + 1u, base + 2u);
    triangles[threadIndex * 2u + 1u] = uint3(base, base + 2u, base + 3u);
    ImpostorPrimitive primitive;
    primitive.instanceIndex = instanceIndex;
    primitive.cell = cell.x | (cell.y << 8u) | (impostor.grid << 16u);
    primitive.materialIndex = impostor.materialIndex;
    primitiveData[threadIndex * 2u] = primitive;
    primitiveData[threadIndex * 2u + 1u] = primitive;
}

struct FragmentOutput
{
    uint2 visibility : SV_Target0;
    float2 barycentrics : SV_Target1;
};

[shader("fragment")]
FragmentOutput fragmentMain(float2 quad : TEXCOORD0, nointerpolation uint instanceIndex : INSTANCE0,
                            nointerpolation uint cell : CELL0, nointerpolation uint materialIndex : MATERIAL0)
{
    float grid = float(cell >> 16u);
    float2 tile = clamp(float2(quad.x * 0.5 + 0.5, 0.5 - quad.y * 0.5), 0.0, 1.0);
    float2 uv = (float2(float(cell & 0xffu), float((cell >> 8u) & 0xffu)) + tile) / grid;
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    uint bindingAddress = scene.Load<uint>(136u) + materialIndex * 512u + 128u;
    uint textureIndex = scene.Load<uint>(bindingAddress);
    if (textureIndex != 0xffffffffu)
    {
        Texture2D<float4> albedo = ResourceDescriptorHeap[textureIndex];
        SamplerState sampler = SamplerDescriptorHeap[scene.Load<uint>(bindingAddress + 28u)];
        // At most one mip down: coverage averages away in the smaller mips and the cut-out would
        // thin out at a distance.
        float level = min(albedo.CalculateLevelOfDetail(sampler, uv), 1.0);
        if (albedo.SampleLevel(sampler, uv, level).a < 0.5)
            discard;
    }
    FragmentOutput output;
    output.visibility = uint2(instanceIndex, kVisibilityImpostor);
    output.barycentrics = uv;
    return output;
}
