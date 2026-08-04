#include "arsenal/environment_cache.hpp"
#include "arsenal/asset_streaming.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace arsenal::assets {
namespace {

[[nodiscard]] std::expected<std::uint64_t, std::string> checkedAdd(std::uint64_t left, std::uint64_t right) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
        return std::unexpected("environment cache size overflow");
    }
    return left + right;
}

[[nodiscard]] std::expected<std::uint64_t, std::string> cubeBytes(std::uint32_t resolution,
                                                                  std::uint32_t mipCount) {
    if (resolution == 0 || mipCount == 0 || mipCount > 32) {
        return std::unexpected("environment cache has invalid cube dimensions");
    }
    std::uint64_t total{};
    std::uint32_t extent = resolution;
    for (std::uint32_t mip = 0; mip < mipCount; ++mip) {
        const std::uint64_t texels = static_cast<std::uint64_t>(extent) * extent * 6ULL;
        auto sum = checkedAdd(total, texels * 8ULL);
        if (!sum) {
            return sum;
        }
        total = *sum;
        extent = std::max(1U, extent / 2U);
    }
    return total;
}

} // namespace

std::expected<std::uint64_t, std::string> environmentPayloadSize(const EnvironmentCacheHeader& header) {
    if (header.magic != kEnvironmentMagic || header.version != kEnvironmentCacheVersion ||
        header.headerSize != sizeof(EnvironmentCacheHeader) || header.format != 1 ||
        header.filterVersion != kEnvironmentFilterVersion || header.brdfResolution == 0) {
        return std::unexpected("invalid or unsupported environment cache header");
    }
    auto source = cubeBytes(header.sourceResolution, 1);
    auto irradiance = cubeBytes(header.irradianceResolution, 1);
    auto specular = cubeBytes(header.specularResolution, header.specularMipCount);
    if (!source || !irradiance || !specular) {
        return std::unexpected(!source ? source.error()
                                       : (!irradiance ? irradiance.error() : specular.error()));
    }
    const std::uint64_t brdf =
        static_cast<std::uint64_t>(header.brdfResolution) * header.brdfResolution * 4ULL;
    auto total = checkedAdd(*source, *irradiance);
    if (total) {
        total = checkedAdd(*total, *specular);
    }
    if (total) {
        total = checkedAdd(*total, brdf);
    }
    return total;
}

std::expected<EnvironmentCacheData, std::string> loadEnvironmentCache(const std::filesystem::path& path,
                                                                      const Digest& expectedSourceHash) {
    auto cache = inspect(path);
    if (!cache) {
        return std::unexpected(cache.error());
    }
    if (cache->header.sourceHash != expectedSourceHash ||
        std::ranges::none_of(cache->chunks,
                            [](const CacheChunk& page) { return page.type == ChunkType::Environment; })) {
        return std::unexpected("environment cache key or chunk layout does not match");
    }
    auto bytes = readPagedAsset(path, *cache, ChunkType::Environment);
    if (!bytes || bytes->size() < sizeof(EnvironmentCacheHeader)) {
        return std::unexpected(bytes ? "environment cache payload metadata is invalid" : bytes.error());
    }
    EnvironmentCacheData result;
    std::memcpy(&result.header, bytes->data(), sizeof(result.header));
    auto expectedBytes = environmentPayloadSize(result.header);
    if (!expectedBytes || result.header.sourceHash != expectedSourceHash ||
        result.header.payloadBytes != *expectedBytes ||
        bytes->size() != sizeof(EnvironmentCacheHeader) + *expectedBytes ||
        *expectedBytes > std::numeric_limits<std::size_t>::max()) {
        return std::unexpected("environment cache payload metadata is invalid");
    }
    result.payload.resize(static_cast<std::size_t>(*expectedBytes));
    std::memcpy(result.payload.data(), bytes->data() + sizeof(result.header), result.payload.size());
    return result;
}

std::expected<void, std::string> writeEnvironmentCache(const std::filesystem::path& path,
                                                       EnvironmentCacheData data) {
    auto expectedBytes = environmentPayloadSize(data.header);
    if (!expectedBytes || data.payload.size() != *expectedBytes) {
        return std::unexpected(expectedBytes ? "environment payload size does not match its header"
                                             : expectedBytes.error());
    }
    data.header.payloadBytes = *expectedBytes;
    data.header.sourceOffset = sizeof(EnvironmentCacheHeader);
    const auto sourceBytes = cubeBytes(data.header.sourceResolution, 1);
    const auto irradianceBytes = cubeBytes(data.header.irradianceResolution, 1);
    const auto specularBytes = cubeBytes(data.header.specularResolution, data.header.specularMipCount);
    if (!sourceBytes || !irradianceBytes || !specularBytes) {
        return std::unexpected("environment cache layout could not be calculated");
    }
    data.header.irradianceOffset = data.header.sourceOffset + *sourceBytes;
    data.header.specularOffset = data.header.irradianceOffset + *irradianceBytes;
    data.header.brdfOffset = data.header.specularOffset + *specularBytes;
    std::vector<std::byte> bytes(sizeof(EnvironmentCacheHeader) + data.payload.size());
    std::memcpy(bytes.data(), &data.header, sizeof(data.header));
    std::memcpy(bytes.data() + sizeof(data.header), data.payload.data(), data.payload.size());
    return writeSingleChunk(path, ChunkType::Environment, bytes, data.header.sourceHash);
}

} // namespace arsenal::assets
