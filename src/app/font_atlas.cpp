#include "app/font_atlas.hpp"

#include <stb_truetype.h>

#include <algorithm>
#include <cmath>
#include <fstream>

namespace arsenal::app {
namespace {

constexpr char32_t kFirstCodePoint = 32;
constexpr char32_t kLastCodePoint = 255;
constexpr char32_t kFallbackCodePoint = '?';
constexpr std::uint32_t kHorizontalOversample = 2;

} // namespace

char32_t nextCodePoint(std::string_view utf8, std::size_t& offset) {
    const auto byte = [&](std::size_t index) { return static_cast<std::uint8_t>(utf8[index]); };
    const std::uint8_t lead = byte(offset);
    std::size_t length = 1;
    char32_t codePoint = lead;
    if (lead >= 0xF0U) {
        length = 4;
        codePoint = lead & 0x07U;
    } else if (lead >= 0xE0U) {
        length = 3;
        codePoint = lead & 0x0FU;
    } else if (lead >= 0xC0U) {
        length = 2;
        codePoint = lead & 0x1FU;
    } else if (lead >= 0x80U) {
        ++offset;
        return 0xFFFD;
    }
    if (offset + length > utf8.size()) {
        ++offset;
        return 0xFFFD;
    }
    for (std::size_t index = 1; index < length; ++index) {
        const std::uint8_t continuation = byte(offset + index);
        if ((continuation & 0xC0U) != 0x80U) {
            ++offset;
            return 0xFFFD;
        }
        codePoint = (codePoint << 6U) | (continuation & 0x3FU);
    }
    offset += length;
    return codePoint;
}

std::expected<FontAtlas, std::string> FontAtlas::fromTrueType(std::span<const std::byte> font, float pixelHeight) {
    if (font.empty() || !std::isfinite(pixelHeight) || pixelHeight < 6.0F || pixelHeight > 128.0F) {
        return std::unexpected("the font must be non-empty and its size between 6 and 128 pixels");
    }
    const auto* data = reinterpret_cast<const unsigned char*>(font.data());
    stbtt_fontinfo info;
    if (stbtt_InitFont(&info, data, stbtt_GetFontOffsetForIndex(data, 0)) == 0) {
        return std::unexpected("not a TrueType font");
    }

    constexpr int kGlyphCount = static_cast<int>(kLastCodePoint - kFirstCodePoint + 1);
    std::vector<stbtt_packedchar> packed(kGlyphCount);
    FontAtlas result;
    // Grow the atlas until every glyph fits.
    for (std::uint32_t size = 256; size <= 4096; size *= 2) {
        result.atlas_ = {size, size, std::vector<std::uint8_t>(static_cast<std::size_t>(size) * size)};
        stbtt_pack_context context;
        if (stbtt_PackBegin(&context, result.atlas_.coverage.data(), static_cast<int>(size), static_cast<int>(size), 0,
                            1, nullptr) == 0) {
            return std::unexpected("unable to start packing the font atlas");
        }
        stbtt_PackSetOversampling(&context, kHorizontalOversample, 1);
        const int fitted = stbtt_PackFontRange(&context, data, 0, pixelHeight, static_cast<int>(kFirstCodePoint),
                                               kGlyphCount, packed.data());
        stbtt_PackEnd(&context);
        if (fitted != 0) {
            break;
        }
        if (size == 4096) {
            return std::unexpected("the font does not fit a 4096x4096 atlas at this size");
        }
    }

    const float scale = stbtt_ScaleForPixelHeight(&info, pixelHeight);
    int ascent = 0;
    int descent = 0;
    int lineGap = 0;
    stbtt_GetFontVMetrics(&info, &ascent, &descent, &lineGap);
    result.ascent_ = static_cast<float>(ascent) * scale;
    result.lineHeight_ = static_cast<float>(ascent - descent + lineGap) * scale;

    result.glyphs_.resize(packed.size());
    for (int index = 0; index < kGlyphCount; ++index) {
        float x = 0.0F;
        float y = 0.0F;
        stbtt_aligned_quad quad;
        stbtt_GetPackedQuad(packed.data(), static_cast<int>(result.atlas_.width),
                            static_cast<int>(result.atlas_.height), index, &x, &y, &quad, 0);
        result.glyphs_[static_cast<std::size_t>(index)] = {
            {quad.x0, quad.y0, quad.x1, quad.y1}, {quad.s0, quad.t0, quad.s1, quad.t1}, x};
    }
    return result;
}

std::expected<FontAtlas, std::string> FontAtlas::fromFile(const std::filesystem::path& path, float pixelHeight) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return std::unexpected("unable to open " + path.string());
    }
    const std::streamsize size = stream.tellg();
    if (size <= 0) {
        return std::unexpected(path.string() + " is empty");
    }
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), size)) {
        return std::unexpected("unable to read " + path.string());
    }
    return fromTrueType(bytes, pixelHeight);
}

const FontAtlas::Glyph& FontAtlas::glyph(char32_t codePoint) const {
    if (codePoint < kFirstCodePoint || codePoint > kLastCodePoint) {
        codePoint = kFallbackCodePoint;
    }
    return glyphs_[static_cast<std::size_t>(codePoint - kFirstCodePoint)];
}

float FontAtlas::measure(std::string_view utf8) const {
    float width = 0.0F;
    for (std::size_t offset = 0; offset < utf8.size();) {
        width += glyph(nextCodePoint(utf8, offset)).advance;
    }
    return width;
}

} // namespace arsenal::app
