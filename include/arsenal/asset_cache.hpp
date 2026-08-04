#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace arsenal::assets {

inline constexpr std::array<char, 4> kCacheMagic{'A', 'R', 'S', 'N'};
inline constexpr std::uint32_t kCacheVersion = 9;
inline constexpr std::uint32_t kEndianMarker = 0x01020304U;
inline constexpr std::uint32_t kCacheHeaderSize = 128;
inline constexpr std::uint64_t kCachePageAlignment = 64U * 1024U;
inline constexpr std::uint64_t kMaximumCachePageBytes = 4U * 1024U * 1024U;

using Digest = std::array<std::byte, 32>;

enum class ChunkType : std::uint32_t {
    SourceGltf = 1,
    Scene = 2,
    Meshes = 3,
    Textures = 4,
    Animation = 5,
    RayTracing = 6,
    Environment = 7
};

enum class PageCodec : std::uint32_t {
    Raw,
    MeshoptVertex,
    MeshoptIndex,
    MeshoptIndexSequence,
};

enum class PageFlags : std::uint32_t {
    None = 0,
    Critical = 1U << 0U,
    Optional = 1U << 1U,
    TextureMipTail = 1U << 2U,
};

#pragma pack(push, 1)
struct CacheHeader {
    std::array<char, 4> magic{kCacheMagic};
    std::uint32_t version{kCacheVersion};
    std::uint32_t endian{kEndianMarker};
    std::uint32_t headerSize{kCacheHeaderSize};
    Digest contentHash{};
    Digest sourceHash{};
    std::uint64_t chunkCount{};
    std::uint64_t chunkTableOffset{sizeof(CacheHeader)};
    std::uint64_t dependencyCount{};
    std::uint64_t dependencyTableOffset{};
    std::uint64_t manifestPageId{};
    std::uint64_t fileSize{};
};

struct CacheChunk {
    ChunkType type{ChunkType::Scene};
    PageCodec codec{PageCodec::Raw};
    std::uint32_t flags{};
    std::uint32_t priority{};
    std::uint64_t pageId{};
    std::uint64_t assetId{};
    std::uint64_t logicalOffset{};
    std::uint64_t offset{};
    std::uint64_t size{};
    std::uint64_t uncompressedSize{};
    std::uint64_t dependencyOffset{};
    std::uint32_t dependencyCount{};
    std::uint32_t reserved{};
    Digest hash{};
    std::uint64_t codecParameter0{};
    std::uint64_t codecParameter1{};
};
#pragma pack(pop)

static_assert(sizeof(CacheHeader) == kCacheHeaderSize);
static_assert(sizeof(CacheChunk) == 128);

struct CacheFile {
    CacheHeader header;
    std::vector<CacheChunk> chunks;
    std::vector<std::uint64_t> dependencies;
};

struct ChunkPayload {
    ChunkPayload() = default;
    ChunkPayload(ChunkType pageType, std::uint32_t pageFlags, std::span<const std::byte> pageBytes)
        : type(pageType), flags(pageFlags), bytes(pageBytes) {}

    ChunkType type{ChunkType::Scene};
    std::uint32_t flags{};
    std::span<const std::byte> bytes;
    PageCodec codec{PageCodec::Raw};
    std::uint32_t priority{};
    std::uint64_t assetId{};
    std::uint64_t logicalOffset{};
    std::span<const std::uint64_t> dependencies;
    std::uint64_t uncompressedSize{};
    std::uint64_t codecParameter0{};
    std::uint64_t codecParameter1{};
};

[[nodiscard]] Digest digest(std::span<const std::byte> bytes);
[[nodiscard]] std::string digestString(const Digest& value);
[[nodiscard]] std::expected<CacheFile, std::string> inspect(const std::filesystem::path& path);
[[nodiscard]] std::expected<std::vector<std::byte>, std::string>
readPage(const std::filesystem::path& path, const CacheChunk& page);
[[nodiscard]] const CacheChunk* findPage(const CacheFile& file, std::uint64_t pageId);
[[nodiscard]] std::expected<void, std::string>
write(const std::filesystem::path& output, std::span<const ChunkPayload> chunks, const Digest& sourceHash);
[[nodiscard]] std::expected<void, std::string> writeSingleChunk(const std::filesystem::path& output,
                                                                ChunkType type,
                                                                std::span<const std::byte> payload,
                                                                const Digest& sourceHash);

} // namespace arsenal::assets
