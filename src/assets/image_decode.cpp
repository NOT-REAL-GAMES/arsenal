#include "arsenal/image_decode.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <fstream>
#include <limits>

#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_HDR
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STBI_WRITE_NO_STDIO
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace arsenal::assets {

std::expected<DecodedImage, std::string> decodeImageRgba8(std::span<const std::byte> encoded) {
    if (encoded.empty() || encoded.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return std::unexpected("encoded image is empty or exceeds the decoder input limit");
    }
    int width{};
    int height{};
    int sourceChannels{};
    stbi_uc* pixels = stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(encoded.data()),
                                            static_cast<int>(encoded.size()), &width, &height,
                                            &sourceChannels, STBI_rgb_alpha);
    if (pixels == nullptr || width <= 0 || height <= 0) {
        return std::unexpected("PNG/JPEG decode failed: " + std::string{stbi_failure_reason()});
    }
    const std::uint64_t byteCount =
        static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) * STBI_rgb_alpha;
    if (byteCount > std::numeric_limits<std::size_t>::max()) {
        stbi_image_free(pixels);
        return std::unexpected("decoded image exceeds addressable memory");
    }
    DecodedImage result;
    result.width = static_cast<std::uint32_t>(width);
    result.height = static_cast<std::uint32_t>(height);
    result.rgba8.resize(static_cast<std::size_t>(byteCount));
    std::memcpy(result.rgba8.data(), pixels, result.rgba8.size());
    stbi_image_free(pixels);
    return result;
}

std::expected<DecodedHdrImage, std::string> decodeRadianceHdr(std::span<const std::byte> encoded) {
    if (encoded.empty() || encoded.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return std::unexpected("encoded HDR image is empty or exceeds the decoder input limit");
    }
    int width{};
    int height{};
    int sourceChannels{};
    float* pixels = stbi_loadf_from_memory(reinterpret_cast<const stbi_uc*>(encoded.data()),
                                           static_cast<int>(encoded.size()), &width, &height,
                                           &sourceChannels, STBI_rgb_alpha);
    if (pixels == nullptr || width <= 0 || height <= 0) {
        return std::unexpected("Radiance HDR decode failed: " + std::string{stbi_failure_reason()});
    }
    const std::uint64_t valueCount =
        static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) * STBI_rgb_alpha;
    if (valueCount > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        stbi_image_free(pixels);
        return std::unexpected("decoded HDR image exceeds addressable memory");
    }
    const auto values = std::span{pixels, static_cast<std::size_t>(valueCount)};
    if (!std::ranges::all_of(values, [](float value) { return std::isfinite(value) && value >= 0.0F; })) {
        stbi_image_free(pixels);
        return std::unexpected("decoded HDR image contains negative or non-finite radiance");
    }
    DecodedHdrImage result;
    result.width = static_cast<std::uint32_t>(width);
    result.height = static_cast<std::uint32_t>(height);
    result.rgba32f.assign(values.begin(), values.end());
    stbi_image_free(pixels);
    return result;
}

std::expected<void, std::string> writePngRgba8(const std::filesystem::path& path, std::uint32_t width,
                                               std::uint32_t height, std::span<const std::byte> rgba8) {
    constexpr std::uint32_t kMaximumDimension = 1U << 15U;
    if (width == 0 || height == 0 || width > kMaximumDimension || height > kMaximumDimension) {
        return std::unexpected("PNG dimensions are empty or too large");
    }
    if (rgba8.size() != static_cast<std::size_t>(width) * height * 4U) {
        return std::unexpected("PNG pixel buffer does not match its dimensions");
    }
    std::vector<unsigned char> encoded;
    const auto append = [](void* context, void* data, int size) {
        auto& output = *static_cast<std::vector<unsigned char>*>(context);
        const auto* bytes = static_cast<const unsigned char*>(data);
        output.insert(output.end(), bytes, bytes + size);
    };
    if (stbi_write_png_to_func(append, &encoded, static_cast<int>(width), static_cast<int>(height), 4,
                               rgba8.data(), static_cast<int>(width * 4U)) == 0) {
        return std::unexpected("PNG encode failed");
    }
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()));
    if (!stream) {
        return std::unexpected("unable to write PNG " + path.string());
    }
    return {};
}

} // namespace arsenal::assets
