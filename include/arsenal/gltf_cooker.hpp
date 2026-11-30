#pragma once

#include "arsenal/asset_cache.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>

namespace arsenal::assets {

struct CookOptions {
    bool force{};
    // Zero selects clamp(hardware_concurrency - 2, 2, 8).
    std::uint32_t workerThreads{};
    std::uint32_t maximumMeshletVertices{64};
    std::uint32_t maximumMeshletTriangles{124};
    std::uint32_t maximumLods{6};
};

struct CookResult {
    bool cacheHit{};
    Digest sourceHash{};
    std::uint64_t primitiveCount{};
    std::uint64_t vertexCount{};
    std::uint64_t triangleCount{};
    std::uint64_t meshletCount{};
    std::uint32_t lodCount{};
    double geometryMilliseconds{};
    double textureMilliseconds{};
    double writeMilliseconds{};
    double totalMilliseconds{};
};

[[nodiscard]] std::expected<CookResult, std::string> cookGltf(const std::filesystem::path& input,
                                                              const std::filesystem::path& output,
                                                              const CookOptions& options = {});

} // namespace arsenal::assets
