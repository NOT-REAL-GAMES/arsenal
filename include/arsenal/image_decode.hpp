#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace arsenal::assets {

struct DecodedImage {
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<std::byte> rgba8;
};

struct DecodedHdrImage {
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<float> rgba32f;
};

[[nodiscard]] std::expected<DecodedImage, std::string> decodeImageRgba8(std::span<const std::byte> encoded);
[[nodiscard]] std::expected<DecodedHdrImage, std::string>
decodeRadianceHdr(std::span<const std::byte> encoded);

// Writes tightly packed, top-to-bottom RGBA8 pixels as a PNG file.
[[nodiscard]] std::expected<void, std::string> writePngRgba8(const std::filesystem::path& path,
                                                             std::uint32_t width, std::uint32_t height,
                                                             std::span<const std::byte> rgba8);

} // namespace arsenal::assets
