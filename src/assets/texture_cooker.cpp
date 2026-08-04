#include "assets/texture_cooker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>

#include <bc7enc.h>
#include <rgbcx.h>

namespace arsenal::assets {
namespace {

struct RgbaMip {
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<std::byte> rgba;
};

[[nodiscard]] bool isScalar(CookedTextureSemantic semantic) {
    return semantic >= CookedTextureSemantic::ScalarR && semantic <= CookedTextureSemantic::ScalarA;
}

[[nodiscard]] std::size_t scalarChannel(CookedTextureSemantic semantic) {
    return static_cast<std::size_t>(semantic) - static_cast<std::size_t>(CookedTextureSemantic::ScalarR);
}

[[nodiscard]] const std::array<float, 256>& srgbDecodeTable() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> result{};
        for (std::size_t index = 0; index < result.size(); ++index) {
            const float value = static_cast<float>(index) / 255.0F;
            result[index] = value <= 0.04045F ? value / 12.92F : std::pow((value + 0.055F) / 1.055F, 2.4F);
        }
        return result;
    }();
    return table;
}

[[nodiscard]] const std::array<std::uint8_t, 65536>& srgbEncodeTable() {
    static const std::array<std::uint8_t, 65536> table = [] {
        std::array<std::uint8_t, 65536> result{};
        for (std::size_t index = 0; index < result.size(); ++index) {
            const float linear = static_cast<float>(index) / 65535.0F;
            const float value =
                linear <= 0.0031308F ? linear * 12.92F : 1.055F * std::pow(linear, 1.0F / 2.4F) - 0.055F;
            result[index] = static_cast<std::uint8_t>(std::clamp(value * 255.0F + 0.5F, 0.0F, 255.0F));
        }
        return result;
    }();
    return table;
}

[[nodiscard]] std::byte packUnorm(float value) {
    return static_cast<std::byte>(static_cast<std::uint8_t>(std::clamp(value * 255.0F + 0.5F, 0.0F, 255.0F)));
}

[[nodiscard]] std::byte packSrgb(float linear) {
    const std::size_t index = static_cast<std::size_t>(std::clamp(linear * 65535.0F + 0.5F, 0.0F, 65535.0F));
    return static_cast<std::byte>(srgbEncodeTable()[index]);
}

[[nodiscard]] std::vector<RgbaMip> buildMips(const DecodedImage& image, CookedTextureSemantic semantic) {
    std::vector<RgbaMip> result;
    result.push_back(RgbaMip{image.width, image.height, image.rgba8});
    const bool scalar = isScalar(semantic);
    const std::size_t selectedChannel = scalar ? scalarChannel(semantic) : 0U;
    while (result.back().width != 1 || result.back().height != 1) {
        const RgbaMip& source = result.back();
        RgbaMip next;
        next.width = std::max(1U, source.width / 2U);
        next.height = std::max(1U, source.height / 2U);
        next.rgba.resize(static_cast<std::size_t>(next.width) * next.height * 4U);
        for (std::uint32_t y = 0; y < next.height; ++y) {
            for (std::uint32_t x = 0; x < next.width; ++x) {
                std::array<float, 4> sum{};
                for (std::uint32_t sampleY = 0; sampleY < 2; ++sampleY) {
                    for (std::uint32_t sampleX = 0; sampleX < 2; ++sampleX) {
                        const std::uint32_t sourceX = std::min(source.width - 1, x * 2 + sampleX);
                        const std::uint32_t sourceY = std::min(source.height - 1, y * 2 + sampleY);
                        const std::size_t offset =
                            (static_cast<std::size_t>(sourceY) * source.width + sourceX) * 4U;
                        if (scalar) {
                            sum[selectedChannel] += static_cast<float>(
                                std::to_integer<std::uint8_t>(source.rgba[offset + selectedChannel]));
                            continue;
                        }
                        for (std::size_t channel = 0; channel < 4; ++channel) {
                            const std::uint8_t packed =
                                std::to_integer<std::uint8_t>(source.rgba[offset + channel]);
                            float value = static_cast<float>(packed) / 255.0F;
                            if (semantic == CookedTextureSemantic::Srgb && channel < 3) {
                                value = srgbDecodeTable()[packed];
                            } else if (semantic == CookedTextureSemantic::Normal && channel < 3) {
                                value = value * 2.0F - 1.0F;
                            }
                            sum[channel] += value;
                        }
                    }
                }
                const std::size_t destination = (static_cast<std::size_t>(y) * next.width + x) * 4U;
                if (scalar) {
                    next.rgba[destination + selectedChannel] = static_cast<std::byte>(
                        static_cast<std::uint8_t>(sum[selectedChannel] * 0.25F + 0.5F));
                    continue;
                }
                for (float& value : sum) {
                    value *= 0.25F;
                }
                if (semantic == CookedTextureSemantic::Normal) {
                    const float lengthSquared = sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2];
                    const float inverseLength =
                        lengthSquared > 1.0e-12F ? 1.0F / std::sqrt(lengthSquared) : 1.0F;
                    sum[0] = sum[0] * inverseLength * 0.5F + 0.5F;
                    sum[1] = sum[1] * inverseLength * 0.5F + 0.5F;
                    sum[2] = sum[2] * inverseLength * 0.5F + 0.5F;
                }
                for (std::size_t channel = 0; channel < 4; ++channel) {
                    next.rgba[destination + channel] = semantic == CookedTextureSemantic::Srgb && channel < 3
                                                           ? packSrgb(sum[channel])
                                                           : packUnorm(sum[channel]);
                }
            }
        }
        result.push_back(std::move(next));
    }
    return result;
}

void initializeEncoders() {
    static std::once_flag once;
    std::call_once(once, [] {
        bc7enc_compress_block_init();
        rgbcx::init();
    });
}

[[nodiscard]] std::array<std::uint8_t, 64> gatherBlock(const RgbaMip& mip, std::uint32_t blockX,
                                                       std::uint32_t blockY, CookedTextureSemantic semantic) {
    std::array<std::uint8_t, 64> block{};
    const bool scalar = isScalar(semantic);
    const std::size_t selectedChannel = scalar ? scalarChannel(semantic) : 0U;
    for (std::uint32_t y = 0; y < 4; ++y) {
        for (std::uint32_t x = 0; x < 4; ++x) {
            const std::uint32_t sourceX = std::min(mip.width - 1, blockX * 4U + x);
            const std::uint32_t sourceY = std::min(mip.height - 1, blockY * 4U + y);
            const std::size_t source = (static_cast<std::size_t>(sourceY) * mip.width + sourceX) * 4U;
            const std::size_t destination = (static_cast<std::size_t>(y) * 4U + x) * 4U;
            if (scalar) {
                block[destination] = std::to_integer<std::uint8_t>(mip.rgba[source + selectedChannel]);
                block[destination + 3U] = 255U;
            } else {
                for (std::size_t channel = 0; channel < 4; ++channel) {
                    block[destination + channel] = std::to_integer<std::uint8_t>(mip.rgba[source + channel]);
                }
            }
        }
    }
    return block;
}

[[nodiscard]] GpuTextureMipPayload compressMip(const RgbaMip& source, std::uint32_t level,
                                               CookedTextureSemantic semantic) {
    const bool scalar = isScalar(semantic);
    const bool normal = semantic == CookedTextureSemantic::Normal;
    const std::uint32_t blocksWide = std::max(1U, (source.width + 3U) / 4U);
    const std::uint32_t blocksHigh = std::max(1U, (source.height + 3U) / 4U);
    const std::size_t blockBytes = scalar ? 8U : 16U;
    GpuTextureMipPayload result;
    result.level = level;
    result.width = source.width;
    result.height = source.height;
    result.bytes.resize(static_cast<std::size_t>(blocksWide) * blocksHigh * blockBytes);

    bc7enc_compress_block_params bc7Params{};
    bc7enc_compress_block_params_init(&bc7Params);
    bc7Params.m_max_partitions = 16;
    bc7Params.m_uber_level = 0;
    if (semantic != CookedTextureSemantic::Srgb) {
        bc7enc_compress_block_params_init_linear_weights(&bc7Params);
    }
    for (std::uint32_t blockY = 0; blockY < blocksHigh; ++blockY) {
        for (std::uint32_t blockX = 0; blockX < blocksWide; ++blockX) {
            const auto pixels = gatherBlock(source, blockX, blockY, semantic);
            std::byte* destination =
                result.bytes.data() + (static_cast<std::size_t>(blockY) * blocksWide + blockX) * blockBytes;
            if (scalar) {
                rgbcx::encode_bc4(destination, pixels.data(), 4);
            } else if (normal) {
                rgbcx::encode_bc5(destination, pixels.data(), 0, 1, 4);
            } else {
                bc7enc_compress_block(destination, pixels.data(), &bc7Params);
            }
        }
    }
    return result;
}

} // namespace

std::expected<GpuTexturePayload, std::string> cookGpuTexture(const DecodedImage& decoded,
                                                             CookedTextureSemantic semantic) {
    if (decoded.width == 0 || decoded.height == 0 ||
        decoded.rgba8.size() != static_cast<std::size_t>(decoded.width) * decoded.height * 4U) {
        return std::unexpected("decoded texture dimensions do not match its RGBA payload");
    }
    initializeEncoders();
    const std::vector<RgbaMip> mips = buildMips(decoded, semantic);
    if (mips.size() > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected("texture has too many mip levels");
    }

    const bool scalar = isScalar(semantic);
    const bool normal = semantic == CookedTextureSemantic::Normal;
    GpuTexturePayload result;
    result.format = scalar ? CookedGpuFormat::Bc4Unorm
                           : (normal ? CookedGpuFormat::Bc5Unorm
                                     : (semantic == CookedTextureSemantic::Srgb ? CookedGpuFormat::Bc7Srgb
                                                                                : CookedGpuFormat::Bc7Unorm));
    result.width = decoded.width;
    result.height = decoded.height;
    result.mips.reserve(mips.size());
    for (std::size_t level = 0; level < mips.size(); ++level) {
        result.mips.push_back(compressMip(mips[level], static_cast<std::uint32_t>(level), semantic));
    }
    return result;
}

std::expected<GpuTexturePayload, std::string> cookGpuTexture(std::span<const std::byte> encoded,
                                                             CookedTextureSemantic semantic) {
    auto decoded = decodeImageRgba8(encoded);
    if (!decoded) {
        return std::unexpected(std::move(decoded.error()));
    }
    return cookGpuTexture(*decoded, semantic);
}

} // namespace arsenal::assets
