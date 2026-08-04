#pragma once

#include "arsenal/cooked_scene.hpp"
#include "arsenal/image_decode.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace arsenal::assets {

struct GpuTextureMipPayload {
    std::uint32_t level{};
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<std::byte> bytes;
};

struct GpuTexturePayload {
    CookedGpuFormat format{CookedGpuFormat::Bc7Unorm};
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<GpuTextureMipPayload> mips;
};

[[nodiscard]] std::expected<GpuTexturePayload, std::string> cookGpuTexture(std::span<const std::byte> encoded,
                                                                           CookedTextureSemantic semantic);

[[nodiscard]] std::expected<GpuTexturePayload, std::string> cookGpuTexture(const DecodedImage& decoded,
                                                                           CookedTextureSemantic semantic);

} // namespace arsenal::assets
