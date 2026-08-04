#pragma once

#include "arsenal/asset_cache.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace arsenal::assets {

inline constexpr std::array<char, 4> kEnvironmentMagic{'A', 'E', 'N', 'V'};
inline constexpr std::uint32_t kEnvironmentCacheVersion = 1;
inline constexpr std::uint32_t kEnvironmentFilterVersion = 1;

#pragma pack(push, 1)
struct EnvironmentCacheHeader {
    std::array<char, 4> magic{kEnvironmentMagic};
    std::uint32_t version{kEnvironmentCacheVersion};
    std::uint32_t headerSize{sizeof(EnvironmentCacheHeader)};
    std::uint32_t reserved{};
    Digest sourceHash{};
    std::uint32_t sourceResolution{512};
    std::uint32_t irradianceResolution{32};
    std::uint32_t specularResolution{256};
    std::uint32_t specularMipCount{9};
    std::uint32_t brdfResolution{256};
    std::uint32_t format{1};
    std::uint32_t filterVersion{kEnvironmentFilterVersion};
    std::uint32_t reserved2{};
    std::uint64_t sourceOffset{};
    std::uint64_t irradianceOffset{};
    std::uint64_t specularOffset{};
    std::uint64_t brdfOffset{};
    std::uint64_t payloadBytes{};
};
#pragma pack(pop)

static_assert(sizeof(EnvironmentCacheHeader) == 120);

struct EnvironmentCacheData {
    EnvironmentCacheHeader header;
    std::vector<std::byte> payload;
};

[[nodiscard]] std::expected<std::uint64_t, std::string>
environmentPayloadSize(const EnvironmentCacheHeader& header);
[[nodiscard]] std::expected<EnvironmentCacheData, std::string>
loadEnvironmentCache(const std::filesystem::path& path, const Digest& expectedSourceHash);
[[nodiscard]] std::expected<void, std::string> writeEnvironmentCache(const std::filesystem::path& path,
                                                                     EnvironmentCacheData data);

} // namespace arsenal::assets
