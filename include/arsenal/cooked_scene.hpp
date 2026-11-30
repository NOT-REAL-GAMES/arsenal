#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace arsenal::assets {

inline constexpr std::array<char, 4> kSceneChunkMagic{'A', 'S', 'C', 'N'};
inline constexpr std::array<char, 4> kMeshChunkMagic{'A', 'M', 'S', 'H'};
inline constexpr std::array<char, 4> kTextureChunkMagic{'A', 'T', 'E', 'X'};
inline constexpr std::array<char, 4> kRayTracingChunkMagic{'A', 'R', 'R', 'T'};
inline constexpr std::uint32_t kCookedSceneVersion = 5;
inline constexpr std::uint32_t kCookedMeshVersion = 10;
inline constexpr std::uint32_t kCookedTextureVersion = 3;
inline constexpr std::uint32_t kCookedRayTracingVersion = 1;
inline constexpr std::uint32_t kInvalidMaterial = ~std::uint32_t{};
inline constexpr std::uint32_t kInvalidIndex = ~std::uint32_t{};

enum class CookedPrimitiveFlags : std::uint32_t {
    None = 0,
    GeneratedNormals = 1U << 0U,
    GeneratedTangents = 1U << 1U,
    HasTexcoords = 1U << 2U,
    HasMorphTargets = 1U << 3U,
    HasTexcoords1 = 1U << 4U,
};

enum class CookedMaterialFlags : std::uint32_t {
    None = 0,
    AlphaMask = 1U << 0U,
    AlphaBlend = 1U << 1U,
    DoubleSided = 1U << 2U,
    Unlit = 1U << 3U,
};

enum class CookedTextureSlot : std::uint32_t {
    BaseColor,
    MetallicRoughness,
    Normal,
    Occlusion,
    Emissive,
    Clearcoat,
    ClearcoatRoughness,
    ClearcoatNormal,
    Transmission,
    Thickness,
    Specular,
    SpecularColor,
    Count,
};

#pragma pack(push, 1)
struct CookedSceneHeader {
    std::array<char, 4> magic{kSceneChunkMagic};
    std::uint32_t version{kCookedSceneVersion};
    std::uint32_t headerSize{sizeof(CookedSceneHeader)};
    std::uint32_t reserved{};
    std::uint64_t nodeCount{};
    std::uint64_t meshCount{};
    std::uint64_t primitiveCount{};
    std::uint64_t materialCount{};
    std::uint64_t textureCount{};
    std::uint64_t imageCount{};
    std::uint64_t samplerCount{};
    std::uint64_t lightCount{};
    std::uint64_t animationCount{};
    std::uint64_t skinCount{};
    std::uint64_t nodeOffset{};
    std::uint64_t materialOffset{};
    std::uint64_t childIndexOffset{};
    std::uint64_t childIndexCount{};
    std::uint64_t rootNodeOffset{};
    std::uint64_t rootNodeCount{};
};

struct CookedNode {
    std::array<float, 4> translation{};
    std::array<float, 4> rotation{0.0F, 0.0F, 0.0F, 1.0F};
    std::array<float, 4> scale{1.0F, 1.0F, 1.0F, 0.0F};
    std::uint32_t meshIndex{kInvalidIndex};
    std::uint32_t skinIndex{kInvalidIndex};
    std::uint32_t lightIndex{kInvalidIndex};
    std::uint32_t childOffset{};
    std::uint32_t childCount{};
    std::array<std::uint32_t, 3> reserved{};
};

struct CookedTextureBinding {
    std::uint32_t textureIndex{kInvalidIndex};
    std::uint32_t texCoordIndex{};
    std::array<float, 2> offset{};
    std::array<float, 2> scale{1.0F, 1.0F};
    float rotation{};
    std::uint32_t samplerIndex{kInvalidIndex};
};

struct CookedMaterial {
    std::array<float, 4> baseColor{1.0F, 1.0F, 1.0F, 1.0F};
    std::array<float, 4> emissiveAndStrength{0.0F, 0.0F, 0.0F, 1.0F};
    std::array<float, 4> surface{1.0F, 1.0F, 1.0F, 1.0F};
    std::array<float, 4> optical{0.5F, 1.5F, 0.0F, 0.0F};
    std::array<float, 4> attenuation{1.0F, 1.0F, 1.0F, 0.0F};
    std::array<float, 4> specular{1.0F, 1.0F, 1.0F, 1.0F};
    std::array<float, 4> clearcoat{};
    CookedMaterialFlags flags{CookedMaterialFlags::None};
    std::array<std::uint32_t, 3> reserved{};
    std::array<CookedTextureBinding, static_cast<std::size_t>(CookedTextureSlot::Count)> textures{};
};

struct CookedMeshHeader {
    std::array<char, 4> magic{kMeshChunkMagic};
    std::uint32_t version{kCookedMeshVersion};
    std::uint32_t headerSize{sizeof(CookedMeshHeader)};
    std::uint32_t vertexStride{};
    std::uint64_t primitiveCount{};
    std::uint64_t lodCount{};
    std::uint64_t vertexCount{};
    std::uint64_t indexCount{};
    std::uint64_t meshletCount{};
    std::uint64_t meshletVertexCount{};
    std::uint64_t meshletTriangleByteCount{};
    std::uint64_t primitiveOffset{};
    std::uint64_t lodOffset{};
    std::uint64_t vertexOffset{};
    std::uint64_t indexOffset{};
    std::uint64_t meshletOffset{};
    std::uint64_t meshletVertexOffset{};
    std::uint64_t meshletTriangleOffset{};
    std::uint64_t materialCount{};
    std::uint64_t materialOffset{};
    std::uint64_t instanceCount{};
    std::uint64_t instanceOffset{};
    std::uint64_t drawCount{};
    std::uint64_t drawOffset{};
    std::uint64_t impostorCount{};
    std::uint64_t impostorOffset{};
};

struct CookedInstance {
    std::array<float, 4> worldRow0{1.0F, 0.0F, 0.0F, 0.0F};
    std::array<float, 4> worldRow1{0.0F, 1.0F, 0.0F, 0.0F};
    std::array<float, 4> worldRow2{0.0F, 0.0F, 1.0F, 0.0F};
    std::uint32_t primitiveIndex{};
    std::uint32_t meshletOffset{};
    std::uint32_t meshletCount{};
    std::uint32_t flags{};
};

// CookedInstance::flags: placed by EXT_mesh_gpu_instancing, so absent from the static draw list.
inline constexpr std::uint32_t kCookedInstanceGpuInstanced = 1U;
// The first primitive of an instance that has an impostor: it alone draws the impostor, and
// the instance's other primitives are skipped while the impostor stands in.
inline constexpr std::uint32_t kCookedInstanceImpostorPrimary = 2U;
// Bits 8..31: impostor index + 1, or 0 when the instance has none.
inline constexpr std::uint32_t kCookedInstanceImpostorShift = 8U;

// Octahedral impostor of one glTF mesh (impostor_baker.hpp): grid x grid orthographic views of
// its bounding sphere in mesh space. The material holds the albedo-coverage atlas in its base
// colour slot and the normal-depth-roughness atlas in its metallic-roughness slot.
struct CookedImpostor {
    std::array<float, 3> center{};
    float radius{};
    std::uint32_t materialIndex{kInvalidMaterial};
    std::uint32_t grid{};
    std::uint32_t tile{};
    std::uint32_t reserved{};
};

struct CookedDraw {
    std::uint32_t instanceIndex{};
    std::uint32_t meshletIndex{};
};

struct CookedTextureHeader {
    std::array<char, 4> magic{kTextureChunkMagic};
    std::uint32_t version{kCookedTextureVersion};
    std::uint32_t headerSize{sizeof(CookedTextureHeader)};
    std::uint32_t samplerCount{};
    std::uint64_t variantCount{};
    std::uint64_t textureCount{};
    std::uint64_t variantOffset{};
    std::uint64_t textureOffset{};
    std::uint64_t samplerOffset{};
    std::uint64_t mipOffset{};
    std::uint64_t mipCount{};
};

enum class CookedFilter : std::uint32_t { Nearest, Linear };
enum class CookedMipmapMode : std::uint32_t { Nearest, Linear };
enum class CookedAddressMode : std::uint32_t { Repeat, MirroredRepeat, ClampToEdge };

struct CookedSampler {
    CookedFilter magFilter{CookedFilter::Linear};
    CookedFilter minFilter{CookedFilter::Linear};
    CookedMipmapMode mipmapMode{CookedMipmapMode::Linear};
    CookedAddressMode addressU{CookedAddressMode::Repeat};
    CookedAddressMode addressV{CookedAddressMode::Repeat};
    std::array<std::uint32_t, 3> reserved{};
};

enum class CookedTextureSemantic : std::uint32_t {
    Srgb,
    Linear,
    Normal,
    ScalarR,
    ScalarG,
    ScalarB,
    ScalarA,
};
enum class CookedGpuFormat : std::uint32_t { Bc4Unorm, Bc5Unorm, Bc7Unorm, Bc7Srgb };

struct CookedTextureVariant {
    std::uint32_t sourceImageIndex{kInvalidIndex};
    CookedTextureSemantic semantic{CookedTextureSemantic::Linear};
    CookedGpuFormat format{CookedGpuFormat::Bc7Unorm};
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t mipCount{};
    std::uint32_t firstMip{};
    std::uint32_t reserved{};
};

struct CookedTextureMip {
    std::uint64_t assetId{};
    std::uint32_t level{};
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t bytes{};
    std::uint32_t flags{};
    std::uint32_t reserved{};
};

struct CookedTexture {
    std::uint32_t imageIndex{kInvalidIndex};
    std::uint32_t samplerIndex{kInvalidIndex};
    std::uint32_t flags{};
    std::uint32_t reserved{};
};

struct CookedRayTracingHeader {
    std::array<char, 4> magic{kRayTracingChunkMagic};
    std::uint32_t version{kCookedRayTracingVersion};
    std::uint32_t headerSize{sizeof(CookedRayTracingHeader)};
    std::uint32_t reserved{};
    std::uint64_t primitiveCount{};
    std::uint64_t primitiveOffset{};
    std::uint64_t positionCount{};
    std::uint64_t positionOffset{};
    std::uint64_t indexCount{};
    std::uint64_t indexOffset{};
};

struct CookedRayTracingPrimitive {
    std::uint64_t positionOffset{};
    std::uint64_t vertexCount{};
    std::uint64_t indexOffset{};
    std::uint64_t indexCount{};
};

struct CookedPrimitive {
    std::uint64_t vertexOffset{};
    std::uint64_t vertexCount{};
    std::uint64_t lodOffset{};
    std::uint32_t lodCount{};
    std::uint32_t materialIndex{kInvalidMaterial};
    CookedPrimitiveFlags flags{CookedPrimitiveFlags::None};
    std::uint32_t meshIndex{kInvalidIndex};
    std::array<float, 3> positionMinimum{};
    std::array<float, 3> positionExtent{};
};

struct CookedLod {
    std::uint64_t indexOffset{};
    std::uint64_t indexCount{};
    std::uint64_t meshletOffset{};
    std::uint32_t meshletCount{};
    float geometricError{};
};

struct CookedMeshlet {
    std::uint64_t vertexOffset{};
    std::uint64_t triangleOffset{};
    std::uint32_t vertexCount{};
    std::uint32_t triangleCount{};
    std::uint32_t primitiveIndex{};
    std::uint32_t lodLevel{};
    std::array<float, 3> center{};
    float radius{};
    std::array<float, 3> coneApex{};
    std::array<float, 3> coneAxis{};
    float coneCutoff{};
    std::array<std::int8_t, 3> packedConeAxis{};
    std::int8_t packedConeCutoff{};
};

struct PackedVertex {
    std::array<std::uint16_t, 4> position{};
    std::array<std::int16_t, 4> normal{};
    std::array<std::int16_t, 4> tangent{};
    std::array<std::uint16_t, 2> texcoord{};
    std::array<std::uint16_t, 2> texcoord1{};
};
#pragma pack(pop)

static_assert(sizeof(CookedSceneHeader) == 144);
static_assert(sizeof(CookedNode) == 80);
static_assert(sizeof(CookedTextureBinding) == 32);
static_assert(sizeof(CookedMaterial) == 512);
static_assert(sizeof(CookedMeshHeader) == 192);
static_assert(sizeof(CookedImpostor) == 32);
static_assert(sizeof(CookedInstance) == 64);
static_assert(sizeof(CookedDraw) == 8);
static_assert(sizeof(CookedTextureHeader) == 72);
static_assert(sizeof(CookedSampler) == 32);
static_assert(sizeof(CookedTextureVariant) == 32);
static_assert(sizeof(CookedTextureMip) == 32);
static_assert(sizeof(CookedTexture) == 16);
static_assert(sizeof(CookedRayTracingHeader) == 64);
static_assert(sizeof(CookedRayTracingPrimitive) == 32);
static_assert(sizeof(CookedPrimitive) == 64);
static_assert(sizeof(CookedLod) == 32);
static_assert(sizeof(CookedMeshlet) == 80);
static_assert(sizeof(PackedVertex) == 32);

} // namespace arsenal::assets
