#include "arsenal/asset_cache.hpp"
#include "arsenal/asset_streaming.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <vector>

TEST_CASE("asset cache round trips deterministic metadata", "[asset-cache]") {
    const std::array payload{std::byte{0x01}, std::byte{0x02}, std::byte{0x03}, std::byte{0x04},
                             std::byte{0x05}};
    const auto sourceHash = arsenal::assets::digest(payload);
    const auto path = std::filesystem::temp_directory_path() / "arsenal_asset_cache_test.arse";

    const auto written =
        arsenal::assets::writeSingleChunk(path, arsenal::assets::ChunkType::SourceGltf, payload, sourceHash);
    REQUIRE(written.has_value());

    const auto inspected = arsenal::assets::inspect(path);
    REQUIRE(inspected.has_value());
    CHECK(inspected->header.magic == arsenal::assets::kCacheMagic);
    CHECK(inspected->header.version == arsenal::assets::kCacheVersion);
    CHECK(inspected->header.sourceHash == sourceHash);
    REQUIRE(inspected->chunks.size() == 1);
    CHECK(inspected->chunks[0].type == arsenal::assets::ChunkType::SourceGltf);
    CHECK(inspected->chunks[0].size == payload.size());

    std::fstream corrupt(path, std::ios::binary | std::ios::in | std::ios::out);
    corrupt.seekp(static_cast<std::streamoff>(inspected->chunks[0].offset + 2));
    const std::byte replacement{0x7f};
    corrupt.write(reinterpret_cast<const char*>(&replacement), 1);
    corrupt.close();
    const auto stillInspectable = arsenal::assets::inspect(path);
    REQUIRE(stillInspectable.has_value());
    const auto rejected = arsenal::assets::readPage(path, stillInspectable->chunks.front());
    CHECK_FALSE(rejected.has_value());

    std::error_code error;
    std::filesystem::remove(path, error);
}

TEST_CASE("digest changes with payload", "[asset-cache]") {
    const std::array first{std::byte{0x01}, std::byte{0x02}};
    const std::array second{std::byte{0x01}, std::byte{0x03}};
    CHECK(arsenal::assets::digest(first) != arsenal::assets::digest(second));
}

TEST_CASE("large assets split into aligned pages and load concurrently", "[asset-cache][streaming]") {
    const std::array manifest{std::byte{0x41}, std::byte{0x52}, std::byte{0x53}, std::byte{0x4e}};
    std::vector<std::byte> geometry(
        static_cast<std::size_t>(arsenal::assets::kMaximumCachePageBytes) + 257U);
    for (std::size_t index = 0; index < geometry.size(); ++index) {
        geometry[index] = static_cast<std::byte>((index * 37U) & 0xffU);
    }
    std::array<arsenal::assets::ChunkPayload, 2> payloads{
        arsenal::assets::ChunkPayload{arsenal::assets::ChunkType::Scene,
                                      static_cast<std::uint32_t>(arsenal::assets::PageFlags::Critical),
                                      manifest},
        arsenal::assets::ChunkPayload{arsenal::assets::ChunkType::Meshes,
                                      static_cast<std::uint32_t>(arsenal::assets::PageFlags::Critical),
                                      geometry},
    };
    payloads[1].assetId = 42;
    const auto path = std::filesystem::temp_directory_path() / "arsenal_paged_asset_test.arse";
    REQUIRE(arsenal::assets::write(path, payloads, arsenal::assets::digest(manifest)).has_value());

    const auto cache = arsenal::assets::inspect(path);
    REQUIRE(cache.has_value());
    REQUIRE(cache->chunks.size() == 3);
    for (const auto& page : cache->chunks) {
        CHECK(page.offset % arsenal::assets::kCachePageAlignment == 0);
        CHECK(page.size <= arsenal::assets::kMaximumCachePageBytes);
    }
    CHECK(cache->chunks[1].assetId == 42);
    CHECK(cache->chunks[1].logicalOffset == 0);
    CHECK(cache->chunks[2].assetId == 42);
    CHECK(cache->chunks[2].logicalOffset == arsenal::assets::kMaximumCachePageBytes);

    const auto loaded = arsenal::assets::readPagedAsset(
        path, *cache, arsenal::assets::ChunkType::Meshes, 42, 4);
    REQUIRE(loaded.has_value());
    CHECK(*loaded == geometry);

    std::error_code error;
    std::filesystem::remove(path, error);
}

TEST_CASE("cache manifests preserve page dependencies", "[asset-cache][streaming]") {
    const std::array first{std::byte{0x01}};
    const std::array second{std::byte{0x02}};
    const std::array<std::uint64_t, 1> dependencies{0};
    std::array<arsenal::assets::ChunkPayload, 2> payloads{
        arsenal::assets::ChunkPayload{arsenal::assets::ChunkType::Scene,
                                      static_cast<std::uint32_t>(arsenal::assets::PageFlags::Critical), first},
        arsenal::assets::ChunkPayload{arsenal::assets::ChunkType::Textures,
                                      static_cast<std::uint32_t>(arsenal::assets::PageFlags::Optional), second},
    };
    payloads[1].dependencies = dependencies;
    const auto path = std::filesystem::temp_directory_path() / "arsenal_page_dependencies_test.arse";
    REQUIRE(arsenal::assets::write(path, payloads, arsenal::assets::digest(first)).has_value());

    const auto cache = arsenal::assets::inspect(path);
    REQUIRE(cache.has_value());
    REQUIRE(cache->dependencies == std::vector<std::uint64_t>{0});
    REQUIRE(cache->chunks[1].dependencyCount == 1);
    CHECK(cache->dependencies[cache->chunks[1].dependencyOffset] == cache->chunks[0].pageId);

    std::error_code error;
    std::filesystem::remove(path, error);
}

TEST_CASE("truncated cache pages fail without unchecked reads", "[asset-cache][streaming]") {
    std::vector<std::byte> payload(4096, std::byte{0x5a});
    const auto path = std::filesystem::temp_directory_path() / "arsenal_truncated_page_test.arse";
    REQUIRE(arsenal::assets::writeSingleChunk(path, arsenal::assets::ChunkType::Textures,
                                               payload, arsenal::assets::digest(payload))
                .has_value());
    const auto cache = arsenal::assets::inspect(path);
    REQUIRE(cache.has_value());
    REQUIRE(cache->chunks.size() == 1);
    std::filesystem::resize_file(path, cache->chunks[0].offset + cache->chunks[0].size - 1U);
    CHECK_FALSE(arsenal::assets::inspect(path).has_value());
    CHECK_FALSE(arsenal::assets::readPage(path, cache->chunks[0]).has_value());

    std::error_code error;
    std::filesystem::remove(path, error);
}

TEST_CASE("page workers reject unknown codecs", "[asset-cache][streaming]") {
    const std::array payload{std::byte{0x10}, std::byte{0x20}, std::byte{0x30}};
    const auto path = std::filesystem::temp_directory_path() / "arsenal_unknown_codec_test.arse";
    REQUIRE(arsenal::assets::writeSingleChunk(path, arsenal::assets::ChunkType::Meshes,
                                               payload, arsenal::assets::digest(payload))
                .has_value());
    auto cache = arsenal::assets::inspect(path);
    REQUIRE(cache.has_value());
    cache->chunks[0].codec = static_cast<arsenal::assets::PageCodec>(0xffffffffU);
    auto reader = arsenal::assets::PageReader::open(path, *cache, 2);
    REQUIRE(reader.has_value());
    auto loaded = reader->request(cache->chunks[0].pageId).get();
    REQUIRE_FALSE(loaded.has_value());
    CHECK(loaded.error().find("unknown codec") != std::string::npos);

    std::error_code error;
    std::filesystem::remove(path, error);
}

TEST_CASE("cancelling a page reader resolves every queued request", "[asset-cache][streaming]") {
    std::vector<std::byte> payload(2U * 1024U * 1024U, std::byte{0x3c});
    std::vector<arsenal::assets::ChunkPayload> payloads;
    payloads.reserve(16);
    for (std::uint64_t index = 0; index < 16; ++index) {
        payloads.emplace_back(arsenal::assets::ChunkType::Textures,
                              static_cast<std::uint32_t>(arsenal::assets::PageFlags::Optional),
                              payload);
        payloads.back().assetId = index + 1U;
    }
    const auto path = std::filesystem::temp_directory_path() / "arsenal_cancel_page_test.arse";
    REQUIRE(arsenal::assets::write(path, payloads, arsenal::assets::digest(payload)).has_value());
    const auto cache = arsenal::assets::inspect(path);
    REQUIRE(cache.has_value());
    auto reader = arsenal::assets::PageReader::open(path, *cache, 2);
    REQUIRE(reader.has_value());
    std::vector<std::future<std::expected<arsenal::assets::PageReadResult, std::string>>> futures;
    for (const auto& page : cache->chunks) {
        futures.push_back(reader->request(page.pageId));
    }
    reader->cancel();
    for (auto& future : futures) {
        CHECK(future.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    }

    std::error_code error;
    std::filesystem::remove(path, error);
}
