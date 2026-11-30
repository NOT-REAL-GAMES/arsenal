// Compute rasterizer for the draws classifyDraw gives to compute (ported from Sunshaft's
// raster_sw.comp). One workgroup per draw: its vertices are transformed once into shared memory,
// each thread sets up one triangle (clipped against the near plane and a guard band when it
// crosses them), then the workgroup walks the pixel centres inside all of its triangles' bounding
// boxes together, so large and small triangles are spread over the same 128 threads. Coverage uses
// exact integer edge functions on 1/256-pixel snapped vertices with the top-left rule; the nearest
// triangle per pixel wins a 64-bit atomic max of (reverse-Z depth << 32 | draw << 7 | triangle).
// raster_resolve.slang turns the winners into visibility IDs, barycentrics and depth.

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

static const uint kGroupSize = 128u;
// Guard band: clip-space |x|, |y| <= kGuard * w keeps snapped coordinates well inside int32.
static const float kGuard = 8.0;

groupshared float4 sClip[64];
groupshared int sA[3][kGroupSize];
groupshared int sB[3][kGroupSize];
groupshared int64_t sC[3][kGroupSize];
groupshared float3 sZ[kGroupSize];
groupshared uint sPayload[kGroupSize];
groupshared uint sOrigin[kGroupSize];
groupshared uint sWidth[kGroupSize];
groupshared uint sPrefix[kGroupSize];
groupshared uint sScan[kGroupSize];
groupshared uint sRounds;
// round + 1 once any triangle of that round is too large for the per-thread loop.
groupshared uint sLargeRound;

// Triangles with at most this many candidate pixel centres are walked by their own thread, as
// Nanite's software rasterizer does; larger ones are spread over the workgroup.
static const uint kSmallTrianglePixels = 16u;

void rasterizePixel(RWStructuredBuffer<uint64_t> visibility, uint s, uint lx, uint ly, uint width)
{
    int64_t x = int64_t(lx << 8u);
    int64_t y = int64_t(ly << 8u);
    if (int64_t(sA[0][s]) * x + int64_t(sB[0][s]) * y + sC[0][s] >= 0 &&
        int64_t(sA[1][s]) * x + int64_t(sB[1][s]) * y + sC[1][s] >= 0 &&
        int64_t(sA[2][s]) * x + int64_t(sB[2][s]) * y + sC[2][s] >= 0)
    {
        uint origin = sOrigin[s];
        float3 z = sZ[s];
        float depth = clamp(z.x + z.y * float(lx) + z.z * float(ly), 1e-30, 1.0);
        uint64_t value = (uint64_t(asuint(depth)) << 32u) | uint64_t(sPayload[s]);
        uint pixel = ((origin >> 16u) + ly) * width + (origin & 0xffffu) + lx;
        InterlockedMax(visibility[pixel], value);
    }
}

uint loadByte(ByteAddressBuffer buffer, uint address)
{
    uint word = buffer.Load<uint>(address & ~3u);
    return (word >> ((address & 3u) * 8u)) & 0xffu;
}

// Clip planes: 0 near (reverse-Z infinite projection: z is the near distance, so z <= w), 1-4 guard band.
float planeDistance(float4 v, int plane)
{
    if (plane == 0)
        return v.w - v.z;
    if (plane == 1)
        return kGuard * v.w - v.x;
    if (plane == 2)
        return kGuard * v.w + v.x;
    if (plane == 3)
        return kGuard * v.w - v.y;
    return kGuard * v.w + v.y;
}

bool lessThan4(float4 a, float4 b)
{
    if (a.x != b.x)
        return a.x < b.x;
    if (a.y != b.y)
        return a.y < b.y;
    if (a.z != b.z)
        return a.z < b.z;
    return a.w < b.w;
}

// Edge-plane intersection computed from the same endpoint whichever triangle asks, so neighbours agree exactly.
float4 intersectPlane(float4 a, float4 b, int plane)
{
    if (lessThan4(b, a))
    {
        float4 t = a;
        a = b;
        b = t;
    }
    float da = planeDistance(a, plane);
    float db = planeDistance(b, plane);
    return lerp(a, b, da / (da - db));
}

bool insideAll(float4 v)
{
    for (int plane = 0; plane < 5; ++plane)
    {
        if (planeDistance(v, plane) < 0.0)
            return false;
    }
    return true;
}

// Sutherland-Hodgman against the near plane and the guard band. Returns 0, or 3 to 8 vertices.
int clipPolygon(float4 a, float4 b, float4 c, out float4 polygon[9])
{
    float4 scratch[9];
    polygon[0] = a;
    polygon[1] = b;
    polygon[2] = c;
    for (int i = 3; i < 9; ++i)
        polygon[i] = float4(0.0);
    int count = 3;
    for (int plane = 0; plane < 5; ++plane)
    {
        int written = 0;
        for (int i = 0; i < count; ++i)
        {
            float4 p = polygon[i];
            float4 q = polygon[(i + 1) % count];
            float dp = planeDistance(p, plane);
            float dq = planeDistance(q, plane);
            if (dp >= 0.0)
                scratch[written++] = p;
            if ((dp >= 0.0) != (dq >= 0.0))
                scratch[written++] = intersectPlane(p, q, plane);
        }
        count = written;
        for (int i = 0; i < count; ++i)
            polygon[i] = scratch[i];
        if (count < 3)
            return 0;
    }
    return count;
}

int2 snapPixel(float4 v, out float z)
{
    float2 ndc = v.xy / v.w;
    z = v.z / v.w;
    float2 screen = (ndc * 0.5 + 0.5) * float2(float(pushData.outputWidth), float(pushData.outputHeight));
    return int2(round(screen * 256.0));
}

int floorDiv256(int v)
{
    return v >> 8; // arithmetic shift floors negative values too
}

// Sets up `slot` for triangle (a, b, c) in clip space; returns its candidate pixel-centre count.
// Arsenal draws every surface double-sided (cull mode none), so both windings are kept.
uint setupTriangle(uint slot, float4 a, float4 b, float4 c, uint payload)
{
    float za, zb, zc;
    int2 ia = snapPixel(a, za);
    int2 ib = snapPixel(b, zb);
    int2 ic = snapPixel(c, zc);
    int64_t area = int64_t(ib.x - ia.x) * int64_t(ic.y - ia.y) - int64_t(ib.y - ia.y) * int64_t(ic.x - ia.x);
    if (area == 0)
        return 0u;
    if (area < 0)
    {
        int2 t = ib;
        ib = ic;
        ic = t;
        float tz = zb;
        zb = zc;
        zc = tz;
    }
    int2 lo = min(ia, min(ib, ic));
    int2 hi = max(ia, max(ib, ic));
    // Pixel centres sit at 256 * p + 128.
    int px0 = max(floorDiv256(lo.x - 128 + 255), 0);
    int py0 = max(floorDiv256(lo.y - 128 + 255), 0);
    int px1 = min(floorDiv256(hi.x - 128), int(pushData.outputWidth) - 1);
    int py1 = min(floorDiv256(hi.y - 128), int(pushData.outputHeight) - 1);
    if (px1 < px0 || py1 < py0)
        return 0u;
    int2 origin = int2(px0 * 256 + 128, py0 * 256 + 128);
    int2 v[3] = { ia - origin, ib - origin, ic - origin };
    for (int e = 0; e < 3; ++e)
    {
        int2 p = v[e];
        int2 q = v[(e + 1) % 3];
        // E(X) = cross(q - p, X - p) >= 0 inside a positive-area triangle; the top-left rule
        // moves the boundary of the other edges by one 1/256 step (as Sunshaft's raster_sw.comp).
        bool topLeft = (q.y - p.y) < 0 || ((q.y == p.y) && (q.x > p.x));
        sA[e][slot] = p.y - q.y;
        sB[e][slot] = q.x - p.x;
        sC[e][slot] = int64_t(p.x) * int64_t(q.y) - int64_t(p.y) * int64_t(q.x) - (topLeft ? 0 : 1);
    }
    float2 fa = float2(v[0]) / 256.0;
    float2 fb = float2(v[1]) / 256.0;
    float2 fc = float2(v[2]) / 256.0;
    float det = (fb.x - fa.x) * (fc.y - fa.y) - (fc.x - fa.x) * (fb.y - fa.y);
    float dzdx = ((zb - za) * (fc.y - fa.y) - (zc - za) * (fb.y - fa.y)) / det;
    float dzdy = ((zc - za) * (fb.x - fa.x) - (zb - za) * (fc.x - fa.x)) / det;
    sZ[slot] = float3(za - dzdx * fa.x - dzdy * fa.y, dzdx, dzdy);
    sOrigin[slot] = uint(px0) | (uint(py0) << 16u);
    uint boxWidth = uint(px1 - px0 + 1);
    uint boxHeight = uint(py1 - py0 + 1);
    sWidth[slot] = boxWidth;
    sPayload[slot] = payload;
    return boxWidth * boxHeight;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint threadIndex: SV_GroupIndex, uint3 groupId: SV_GroupID)
{
    if (pushData.renderScene == 0u)
        return;
    ByteAddressBuffer scene = ResourceDescriptorHeap[pushData.sceneDescriptorIndex];
    RasterParameters parameters = loadRasterParameters(pushData.frameConstantsDescriptorIndex);
    // Dispatched indirectly over the compute list raster_classify.slang built.
    ByteAddressBuffer lists = ResourceDescriptorHeap[parameters.drawLists];
    uint drawIndex = lists.Load<uint>((kRasterListHeaderWords + pushData.meshletCount + groupId.x) * 4u);
    RWStructuredBuffer<uint64_t> visibility = ResourceDescriptorHeap[parameters.visibilityBuffer];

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
    float4 worldRow0 = rasterLoadFloat4(scene, instanceAddress + 0u);
    float4 worldRow1 = rasterLoadFloat4(scene, instanceAddress + 16u);
    float4 worldRow2 = rasterLoadFloat4(scene, instanceAddress + 32u);
    uint meshletAddress = meshletTable + meshletIndex * 80u;
    uint meshletVertexOffset = scene.Load<uint>(meshletAddress + 0u);
    uint meshletTriangleOffset = scene.Load<uint>(meshletAddress + 8u);
    uint vertexCount = min(scene.Load<uint>(meshletAddress + 16u), 64u);
    uint triangleCount = min(scene.Load<uint>(meshletAddress + 20u), kGroupSize);
    uint primitiveIndex = scene.Load<uint>(meshletAddress + 24u);
    uint primitiveAddress = primitiveTable + primitiveIndex * 64u;
    uint primitiveVertexOffset = scene.Load<uint>(primitiveAddress + 0u);
    float3 positionMinimum = rasterLoadFloat3(scene, primitiveAddress + 40u);
    float3 positionExtent = rasterLoadFloat3(scene, primitiveAddress + 52u);

    if (threadIndex < vertexCount)
    {
        uint localVertex = scene.Load<uint>(meshletVertexTable + (meshletVertexOffset + threadIndex) * 4u);
        uint vertexAddress = vertexTable + (primitiveVertexOffset + localVertex) * 32u;
        uint packedXY = scene.Load<uint>(vertexAddress);
        uint packedZ = scene.Load<uint>(vertexAddress + 4u) & 0xffffu;
        float3 quantized = float3(float(packedXY & 0xffffu), float(packedXY >> 16u), float(packedZ)) / 65535.0;
        float4 local = float4(positionMinimum + quantized * positionExtent, 1.0);
        float4 world = float4(dot(worldRow0, local), dot(worldRow1, local), dot(worldRow2, local), 1.0);
        sClip[threadIndex] = float4(dot(pushData.mvpRow0, world), dot(pushData.mvpRow1, world),
                                    dot(pushData.mvpRow2, world), dot(pushData.mvpRow3, world));
    }
    if (threadIndex == 0u)
    {
        sRounds = 1u;
        sLargeRound = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    bool live = threadIndex < triangleCount;
    float4 q0 = float4(0.0);
    float4 q1 = float4(0.0);
    float4 q2 = float4(0.0);
    bool needClip = false;
    uint pieces = 0u;
    if (live)
    {
        uint triangleAddress = meshletTriangleTable + meshletTriangleOffset + threadIndex * 3u;
        q0 = sClip[loadByte(scene, triangleAddress + 0u)];
        q1 = sClip[loadByte(scene, triangleAddress + 1u)];
        q2 = sClip[loadByte(scene, triangleAddress + 2u)];
        needClip = !(insideAll(q0) && insideAll(q1) && insideAll(q2));
        pieces = 1u;
        if (needClip)
        {
            float4 polygon[9];
            int count = clipPolygon(q0, q1, q2, polygon);
            pieces = count >= 3 ? uint(count - 2) : 0u;
            if (pieces > 1u)
            {
                uint previous;
                InterlockedMax(sRounds, pieces, previous);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint rounds = sRounds;
    uint payload = (drawIndex << kRasterTriangleBits) | threadIndex;
    uint width = pushData.outputWidth;
    for (uint round = 0u; round < rounds; ++round)
    {
        uint count = 0u;
        if (live && round < pieces)
        {
            if (!needClip)
            {
                count = setupTriangle(threadIndex, q0, q1, q2, payload);
            }
            else
            {
                float4 polygon[9];
                clipPolygon(q0, q1, q2, polygon);
                count = setupTriangle(threadIndex, polygon[0], polygon[round + 1u], polygon[round + 2u], payload);
            }
        }
        // Small triangles: this thread walks its own box.
        bool small = count <= kSmallTrianglePixels;
        if (small)
        {
            uint boxWidth = max(sWidth[threadIndex], 1u);
            for (uint i = 0u; i < count; ++i)
            {
                uint ly = i / boxWidth;
                rasterizePixel(visibility, threadIndex, i - ly * boxWidth, ly, width);
            }
        }
        uint large = small ? 0u : count;
        if (large != 0u)
        {
            uint previous;
            InterlockedMax(sLargeRound, round + 1u, previous);
        }
        GroupMemoryBarrierWithGroupSync();
        if (sLargeRound == round + 1u)
        {
            // Large triangles: workgroup inclusive scan of their pixel counts (Hillis-Steele), then
            // every thread takes pixel centres from all of them.
            sScan[threadIndex] = large;
            GroupMemoryBarrierWithGroupSync();
            for (uint offset = 1u; offset < kGroupSize; offset <<= 1u)
            {
                uint addend = threadIndex >= offset ? sScan[threadIndex - offset] : 0u;
                GroupMemoryBarrierWithGroupSync();
                sScan[threadIndex] += addend;
                GroupMemoryBarrierWithGroupSync();
            }
            sPrefix[threadIndex] = sScan[threadIndex] - large;
            uint total = sScan[kGroupSize - 1u];
            GroupMemoryBarrierWithGroupSync();
            for (uint p = threadIndex; p < total; p += kGroupSize)
            {
                uint lo = 0u;
                uint hi = kGroupSize - 1u;
                while (lo < hi)
                {
                    uint mid = (lo + hi + 1u) >> 1u;
                    if (sPrefix[mid] <= p)
                        lo = mid;
                    else
                        hi = mid - 1u;
                }
                uint local = p - sPrefix[lo];
                uint boxWidth = sWidth[lo];
                uint ly = local / boxWidth;
                rasterizePixel(visibility, lo, local - ly * boxWidth, ly, width);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
