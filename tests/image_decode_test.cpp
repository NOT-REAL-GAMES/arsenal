#include "arsenal/image_decode.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstddef>
#include <cstring>
#include <string_view>
#include <vector>

TEST_CASE("Radiance HDR decoder returns finite linear pixels", "[image-decode][hdr]") {
    constexpr std::string_view header = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n";
    std::vector<std::byte> encoded(header.size() + 4);
    std::memcpy(encoded.data(), header.data(), header.size());
    encoded[header.size() + 0] = std::byte{128};
    encoded[header.size() + 1] = std::byte{64};
    encoded[header.size() + 2] = std::byte{32};
    encoded[header.size() + 3] = std::byte{129};
    const auto decoded = arsenal::assets::decodeRadianceHdr(encoded);
    REQUIRE(decoded.has_value());
    CHECK(decoded->width == 1);
    CHECK(decoded->height == 1);
    REQUIRE(decoded->rgba32f.size() == 4);
    CHECK(decoded->rgba32f[0] > decoded->rgba32f[1]);
    CHECK(decoded->rgba32f[1] > decoded->rgba32f[2]);
    CHECK(decoded->rgba32f[3] == 1.0F);
}
