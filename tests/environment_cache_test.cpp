#include "arsenal/environment_cache.hpp"

#include <catch2/catch_test_macros.hpp>

#include <filesystem>

TEST_CASE("environment cache validates its portable FP16 payload", "[environment-cache]") {
    arsenal::assets::EnvironmentCacheData data;
    data.header.sourceResolution = 2;
    data.header.irradianceResolution = 1;
    data.header.specularResolution = 2;
    data.header.specularMipCount = 2;
    data.header.brdfResolution = 2;
    const std::array source{std::byte{0x21}, std::byte{0x42}};
    data.header.sourceHash = arsenal::assets::digest(source);
    const auto payloadBytes = arsenal::assets::environmentPayloadSize(data.header);
    REQUIRE(payloadBytes.has_value());
    data.payload.resize(static_cast<std::size_t>(*payloadBytes), std::byte{0x5a});

    const auto path = std::filesystem::temp_directory_path() / "arsenal_environment_cache_test.aenv";
    REQUIRE(arsenal::assets::writeEnvironmentCache(path, data).has_value());
    const auto loaded = arsenal::assets::loadEnvironmentCache(path, data.header.sourceHash);
    REQUIRE(loaded.has_value());
    CHECK(loaded->payload == data.payload);
    CHECK(loaded->header.sourceResolution == 2);
    CHECK(loaded->header.brdfOffset > loaded->header.specularOffset);

    auto wrongHash = data.header.sourceHash;
    wrongHash[0] ^= std::byte{0xff};
    CHECK_FALSE(arsenal::assets::loadEnvironmentCache(path, wrongHash).has_value());
    std::error_code error;
    std::filesystem::remove(path, error);
}
