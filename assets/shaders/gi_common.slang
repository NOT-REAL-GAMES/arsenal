#ifndef ARSENAL_GI_COMMON_SLANG
#define ARSENAL_GI_COMMON_SLANG

// Split Radiance Cascades (Freeman, Sannikov, Pitt-Francis 2026, arXiv:2607.20384): sparse
// world-space radiance cascades stored in per-cascade hashmaps near visible surfaces, filled by
// ray splitting, merged top-down, and gathered per pixel as diffuse irradiance.
//
// Parameters follow the paper's results section: branching factor K = 4, length scaling l = 4,
// |Omega_0| = 32 directions (equal-area 8x4), base interval t0 ~= 1.6 * probe spacing, N = 4.
//
// Passes, in order (one dispatch each, separated by compute barriers):
//   gi_insert_pixels   insert the nearest c0 probe of every visible pixel (both LODs in a blend band)
//   gi_assign    (n)  give every occupied hash entry of cascade n a probe slot
//   gi_count_pixels    rank each pixel's ray within its primary c0 probe
//   gi_insert_parents (n), gi_assign (n), gi_link (n)   for n = 1..3
//   gi_offsets   (n)  hierarchical prefix offsets so R2 indices are contiguous per probe (Alg. 3)
//   gi_trace          one ray per pixel, split by hit distance and deposited into every cascade
//   gi_merge     (n)  n = 3..0, Eq. 7 with sparse trilinear interpolation; c0 also projects to SH
//                     and blends it with the same world-space probe's history from last frame
//   gi_composite      sparse trilinear SH irradiance gather, added to the HDR target, plus the
//                     cubemap specular scaled by the GI / environment irradiance ratio
//
// Cascade 0's hashmap and irradiance are double-buffered so last frame's probes can be found by
// key: probes persist across frames as world-space cache entries even though the hashmaps are
// rebuilt every frame.

#include "scene_common.slang"

static const uint kGiCascadeCount = 4u;
static const uint kGiBaseDirectionsU = 8u;
static const uint kGiBaseDirectionsV = 4u;
static const uint kGiBaseDirectionCount = kGiBaseDirectionsU * kGiBaseDirectionsV;
static const uint kGiInvalid = 0xffffffffu;
static const uint64_t kGiEmptyKey = 0xffffffffffffffffull;
static const uint kGiMaximumProbeSteps = 64u;
// Radiance is deposited with 32-bit integer atomics in this fixed-point scale.
static const float kGiRadianceScale = 1024.0;
static const int kGiLodBias = 512;

struct GiConstants
{
    uint4 hashKeys;
    uint4 hashSlots;
    uint4 probes;
    uint4 accumulators;
    // Pre-averaged merged radiance A_n of cascade n, one entry per cascade n-1 direction.
    uint4 merged;
    uint4 hashMask;
    uint4 probeCapacity;
    // x: c0 irradiance SH, y: counters, z: per-pixel ray records, w: unused.
    uint4 misc;
    // Last frame's cascade 0: x hash keys, y hash slots, z irradiance SH, w unused.
    uint4 previous;
};

struct GiProbe
{
    int4 coordinate; // xyz: cell, w: LOD
    uint rayCount;
    uint cursor;
    uint offset;
    uint parent;
};

// Counters buffer layout (uint): [0..3] probe count per cascade, [4] global ray cursor,
// [5] hash-overflow count, [6] probe-overflow count.
static const uint kGiCounterRayCursor = 4u;
static const uint kGiCounterHashOverflow = 5u;
static const uint kGiCounterProbeOverflow = 6u;

GiConstants loadGiConstants(FrameConstants frame)
{
    StructuredBuffer<GiConstants> constants = ResourceDescriptorHeap[frame.giConstants];
    return constants[0];
}

uint giDirectionCount(uint cascade)
{
    return kGiBaseDirectionCount << (2u * cascade);
}

// Probe spacing for cascade n of a LOD: 2^lod * 2^n world units.
float giProbeSpacing(int lod, uint cascade)
{
    return exp2(float(lod + int(cascade)));
}

// End of the cascade n interval: t_n = t0 * l^n with t0 = factor * spacing_0, l = 4.
float giIntervalEnd(FrameConstants frame, int lod, uint cascade)
{
    return frame.giParameters.y * exp2(float(lod)) * exp2(2.0 * float(cascade));
}

int3 giCell(float3 position, int lod, uint cascade)
{
    return int3(floor(position / giProbeSpacing(lod, cascade)));
}

float3 giProbePosition(int3 cell, int lod, uint cascade)
{
    return (float3(cell) + 0.5) * giProbeSpacing(lod, cascade);
}

uint64_t giKey(int3 cell, int lod)
{
    uint3 wrapped = uint3(cell) & 0x3ffffu;
    return uint64_t(wrapped.x) | (uint64_t(wrapped.y) << 18) | (uint64_t(wrapped.z) << 36) |
           (uint64_t(uint(lod + kGiLodBias) & 0x3ffu) << 54);
}

int4 giDecodeKey(uint64_t key)
{
    uint3 wrapped = uint3(uint(key & 0x3ffffull), uint((key >> 18) & 0x3ffffull), uint((key >> 36) & 0x3ffffull));
    int3 cell = (int3(wrapped << 14u)) >> 14; // sign-extend 18 bits
    return int4(cell, int(uint(key >> 54) & 0x3ffu) - kGiLodBias);
}

uint giHash(uint64_t key)
{
    uint h = uint(key) ^ (uint(key >> 32) * 0x9e3779b9u);
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

void giInsert(GiConstants gi, uint cascade, uint64_t key)
{
    RWStructuredBuffer<uint64_t> keys = ResourceDescriptorHeap[gi.hashKeys[cascade]];
    uint mask = gi.hashMask[cascade];
    uint index = giHash(key) & mask;
    for (uint step = 0u; step < kGiMaximumProbeSteps; ++step)
    {
        if (keys[index] == key)
            return;
        uint64_t original;
        InterlockedCompareExchange(keys[index], kGiEmptyKey, key, original);
        if (original == kGiEmptyKey || original == key)
            return;
        index = (index + 1u) & mask;
    }
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[gi.misc.y];
    InterlockedAdd(counters[kGiCounterHashOverflow], 1u);
}

// Returns the probe slot for a key, or kGiInvalid when it was never inserted or overflowed.
uint giFindIn(uint keysDescriptor, uint slotsDescriptor, uint mask, uint64_t key)
{
    RWStructuredBuffer<uint64_t> keys = ResourceDescriptorHeap[keysDescriptor];
    RWStructuredBuffer<uint> slots = ResourceDescriptorHeap[slotsDescriptor];
    uint index = giHash(key) & mask;
    for (uint step = 0u; step < kGiMaximumProbeSteps; ++step)
    {
        uint64_t stored = keys[index];
        if (stored == key)
            return slots[index];
        if (stored == kGiEmptyKey)
            return kGiInvalid;
        index = (index + 1u) & mask;
    }
    return kGiInvalid;
}

uint giFind(GiConstants gi, uint cascade, uint64_t key)
{
    return giFindIn(gi.hashKeys[cascade], gi.hashSlots[cascade], gi.hashMask[cascade], key);
}

// Last frame's slot of a cascade-0 probe (same capacity and hash size as this frame's).
uint giFindPrevious(FrameConstants frame, GiConstants gi, uint64_t key)
{
    if ((frame.flags & kFrameFlagGiHistoryValid) == 0u)
        return kGiInvalid;
    return giFindIn(gi.previous.x, gi.previous.y, gi.hashMask[0], key);
}

// GI rays are traced from one pixel per stride x stride block, a different one each frame; the
// world-space probe history integrates them. Thread ids of the ray passes index blocks.
// The pixel a GI ray-grid cell traces this frame: one jittered pixel of the output block the
// cell covers, or (-1, -1) for threads beyond the grid.
int2 giTracedPixel(FrameConstants frame, uint2 cell)
{
    uint2 extent = unpackExtent(frame.scaledExtents.y);
    if (any(cell >= extent))
        return int2(-1);
    float2 offset = float2(frame.giRaySelection & 0xffffu, frame.giRaySelection >> 16u) / 65536.0;
    float2 output = float2(pushData.outputWidth, pushData.outputHeight);
    return int2(min(floor((float2(cell) + offset) * output / float2(extent)), output - 1.0));
}

uint giProbeCount(GiConstants gi, uint cascade)
{
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[gi.misc.y];
    return min(counters[cascade], gi.probeCapacity[cascade]);
}

// LOD selection from the Chebyshev camera distance so probes keep a constant on-screen size.
// LOD L covers scaled distances [2^L, 2^(L+1)); LOD L+1 starts early at 0.9 * 2^(L+1) and the
// two are blended linearly across that overlap.
struct GiLodSelection
{
    int primary;
    float secondaryWeight; // weight of LOD primary + 1
};

GiLodSelection giSelectLod(FrameConstants frame, float3 position)
{
    float3 offset = abs(position - pushData.cameraPosition.xyz);
    float scaled = max(max(offset.x, max(offset.y, offset.z)) * frame.giParameters.x, 1.0e-20);
    GiLodSelection selection;
    selection.primary = int(floor(log2(scaled)));
    float fraction = scaled / exp2(float(selection.primary + 1));
    selection.secondaryWeight = saturate((fraction - 0.9) / 0.1);
    return selection;
}

// Equal-area spherical mapping (Algorithm 2).
float2 giEncodeDirection(float3 direction)
{
    float phi = atan2(direction.y, direction.x);
    return float2(frac(phi / (2.0 * kPi)), saturate((direction.z + 1.0) * 0.5));
}

float3 giDecodeDirection(float2 uv)
{
    float phi = uv.x * 2.0 * kPi;
    float z = 2.0 * uv.y - 1.0;
    float r = sqrt(saturate(1.0 - z * z));
    return float3(r * cos(phi), r * sin(phi), z);
}

// Direction indices are hierarchical: the four cascade n+1 directions that map to one cascade n
// direction d are 4d..4d+3, so merging reads contiguous data (the paper's Morton ordering).
uint giDirectionIndex(float3 direction, uint cascade)
{
    float2 uv = giEncodeDirection(direction);
    uint resolutionU = kGiBaseDirectionsU << cascade;
    uint resolutionV = kGiBaseDirectionsV << cascade;
    uint u = min(uint(uv.x * float(resolutionU)), resolutionU - 1u);
    uint v = min(uint(uv.y * float(resolutionV)), resolutionV - 1u);
    uint index = (v >> cascade) * kGiBaseDirectionsU + (u >> cascade);
    for (uint level = 1u; level <= cascade; ++level)
    {
        uint shift = cascade - level;
        index = index * 4u + ((u >> shift) & 1u) + (((v >> shift) & 1u) << 1u);
    }
    return index;
}

float3 giDirectionFromIndex(uint index, uint cascade)
{
    uint u = 0u;
    uint v = 0u;
    for (uint level = 0u; level < cascade; ++level)
    {
        uint local = index & 3u;
        index >>= 2u;
        u |= (local & 1u) << level;
        v |= (local >> 1u) << level;
    }
    u |= (index % kGiBaseDirectionsU) << cascade;
    v |= (index / kGiBaseDirectionsU) << cascade;
    float2 uv = (float2(u, v) + 0.5) / float2(kGiBaseDirectionsU << cascade, kGiBaseDirectionsV << cascade);
    return giDecodeDirection(uv);
}

// R2 low-discrepancy sequence evaluated in 32-bit fixed point so indices in the millions stay exact.
float2 giR2(uint index)
{
    uint2 bits = uint2(index * 3242174889u, index * 2447445413u) + 2147483648u;
    return float2(bits >> 8u) * (1.0 / 16777216.0);
}

// Second-order spherical harmonics, pre-convolved with the clamped cosine so evaluation at a
// normal directly gives irradiance.
void giShBasis(float3 n, out float basis[9])
{
    basis[0] = 0.282095;
    basis[1] = 0.488603 * n.y;
    basis[2] = 0.488603 * n.z;
    basis[3] = 0.488603 * n.x;
    basis[4] = 1.092548 * n.x * n.y;
    basis[5] = 1.092548 * n.y * n.z;
    basis[6] = 0.315392 * (3.0 * n.z * n.z - 1.0);
    basis[7] = 1.092548 * n.x * n.z;
    basis[8] = 0.546274 * (n.x * n.x - n.y * n.y);
}

static const float kGiShCosineLobe[9] = { kPi, 2.0943951, 2.0943951, 2.0943951, 0.7853982, 0.7853982,
                                          0.7853982, 0.7853982, 0.7853982 };

// GLSL.std.450 PackHalf2x16 (58) / UnpackHalf2x16 (62) need only the Shader capability, unlike
// f32tof16, which Slang lowers through Float16/Int16 types the device does not enable.
uint giPackHalf2(float2 value)
{
    return spirv_asm { result:$$uint = OpExtInst glsl450 58 $value };
}

float2 giUnpackHalf2(uint value)
{
    return spirv_asm { result:$$float2 = OpExtInst glsl450 62 $value };
}

uint2 giPackHalf4(float4 value)
{
    return uint2(giPackHalf2(value.xy), giPackHalf2(value.zw));
}

float4 giUnpackHalf4(uint2 packed)
{
    return float4(giUnpackHalf2(packed.x), giUnpackHalf2(packed.y));
}

// Gathers from this frame's probes, or with usePrevious from last frame's, which covers probes
// that this frame dropped for lack of pool space.
float4 giGatherIrradiance(FrameConstants frame, GiConstants gi, float3 position, float3 normal, int lod,
                          bool usePrevious)
{
    RWStructuredBuffer<uint2> irradiance = ResourceDescriptorHeap[usePrevious ? gi.previous.z : gi.misc.x];
    float3 continuous = position / giProbeSpacing(lod, 0u) - 0.5;
    int3 base = int3(floor(continuous));
    float3 fraction = continuous - float3(base);
    float basis[9];
    giShBasis(normal, basis);
    float3 sum = 0.0;
    float weightSum = 0.0;
    for (uint corner = 0u; corner < 8u; ++corner)
    {
        int3 offset = int3(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
        float3 axisWeight = lerp(1.0 - fraction, fraction, float3(offset));
        float weight = axisWeight.x * axisWeight.y * axisWeight.z;
        if (weight <= 1.0e-6)
            continue;
        uint64_t key = giKey(base + offset, lod);
        uint slot = usePrevious ? giFindPrevious(frame, gi, key) : giFind(gi, 0u, key);
        if (slot == kGiInvalid || giUnpackHalf4(irradiance[slot * 9u]).w <= 0.0)
            continue;
        float3 value = 0.0;
        for (uint coefficient = 0u; coefficient < 9u; ++coefficient)
            value += giUnpackHalf4(irradiance[slot * 9u + coefficient]).rgb * basis[coefficient];
        sum += max(value, 0.0) * weight;
        weightSum += weight;
    }
    return float4(weightSum > 0.0 ? sum / weightSum : float3(0.0), weightSum);
}


#endif
