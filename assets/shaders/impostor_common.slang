#ifndef ARSENAL_IMPOSTOR_COMMON_SLANG
#define ARSENAL_IMPOSTOR_COMMON_SLANG

// Octahedral impostors (impostor_baker.cpp, which must match): grid x grid orthographic views
// of a mesh's bounding sphere in its own (glTF, Y-up) space. View (cx, cy) looks along
// -octahedralDirection((c + 0.5) / grid); its tile's texel (s, t) in [0, 1] is the point
// center + (right * (2s - 1) + up * (1 - 2t)) * radius, moved by depth * radius along the view.

struct Impostor
{
    float3 center;
    float radius;
    uint materialIndex;
    uint grid;
    uint tile;
};

// CookedInstance::flags: bit 1 marks the primitive that draws the impostor; bits 8..31 hold
// the impostor index + 1.
static const uint kInstanceImpostorPrimary = 2u;
static const uint kInstanceImpostorShift = 8u;
// The visibility buffer's second word for impostor pixels; the barycentrics hold the atlas UV.
static const uint kVisibilityImpostor = 0xffffff00u;

bool impostorPixel(uint2 visibility)
{
    return (visibility.y & 0xffffff00u) == kVisibilityImpostor;
}

Impostor loadImpostor(ByteAddressBuffer scene, uint impostorIndex)
{
    uint address = scene.Load<uint>(184u) + impostorIndex * 32u;
    Impostor impostor;
    impostor.center = float3(asfloat(scene.Load<uint>(address)), asfloat(scene.Load<uint>(address + 4u)),
                             asfloat(scene.Load<uint>(address + 8u)));
    impostor.radius = asfloat(scene.Load<uint>(address + 12u));
    impostor.materialIndex = scene.Load<uint>(address + 16u);
    impostor.grid = scene.Load<uint>(address + 20u);
    impostor.tile = scene.Load<uint>(address + 24u);
    return impostor;
}

float3 octahedralDirection(float2 uv)
{
    float x = uv.x * 2.0 - 1.0;
    float z = uv.y * 2.0 - 1.0;
    float y = 1.0 - abs(x) - abs(z);
    if (y < 0.0)
    {
        float foldedX = (1.0 - abs(z)) * (x >= 0.0 ? 1.0 : -1.0);
        float foldedZ = (1.0 - abs(x)) * (z >= 0.0 ? 1.0 : -1.0);
        x = foldedX;
        z = foldedZ;
    }
    return normalize(float3(x, y, z));
}

float2 octahedralEncode(float3 n)
{
    float sum = abs(n.x) + abs(n.y) + abs(n.z);
    float x = n.x / sum;
    float z = n.z / sum;
    if (n.y < 0.0)
    {
        float foldedX = (1.0 - abs(z)) * (x >= 0.0 ? 1.0 : -1.0);
        float foldedZ = (1.0 - abs(x)) * (z >= 0.0 ? 1.0 : -1.0);
        x = foldedX;
        z = foldedZ;
    }
    return float2(x, z) * 0.5 + 0.5;
}

void impostorBasis(float3 direction, out float3 right, out float3 up)
{
    float3 reference = abs(direction.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0);
    right = normalize(cross(reference, direction));
    up = cross(direction, right);
}

// The view whose direction is nearest the mesh-space direction towards the viewer.
uint2 impostorCell(Impostor impostor, float3 towardsViewer)
{
    float2 uv = octahedralEncode(normalize(towardsViewer));
    return min(uint2(uv * float(impostor.grid)), uint2(impostor.grid - 1u, impostor.grid - 1u));
}

float3 impostorCellDirection(Impostor impostor, uint2 cell)
{
    return octahedralDirection((float2(cell) + 0.5) / float(impostor.grid));
}

#endif
