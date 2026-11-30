#pragma once

#include "arsenal/renderer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace arsenal::app {

// A rasterized font for the overlay: printable ASCII and Latin-1 baked by stb_truetype into a
// single-channel coverage atlas, with 2x horizontal oversampling so text placed at fractional
// positions stays smooth under linear filtering.
class FontAtlas {
  public:
    struct Glyph {
        // Quad corners relative to the pen position on the baseline, in pixels.
        std::array<float, 4> bounds{};
        // Atlas texture coordinates of those corners.
        std::array<float, 4> uv{};
        float advance{};
    };

    [[nodiscard]] static std::expected<FontAtlas, std::string> fromTrueType(std::span<const std::byte> font,
                                                                            float pixelHeight);
    [[nodiscard]] static std::expected<FontAtlas, std::string> fromFile(const std::filesystem::path& path,
                                                                        float pixelHeight);

    [[nodiscard]] const OverlayAtlas& atlas() const {
        return atlas_;
    }
    // Glyph for a code point, falling back to '?' outside the baked ranges.
    [[nodiscard]] const Glyph& glyph(char32_t codePoint) const;
    [[nodiscard]] float measure(std::string_view utf8) const;
    [[nodiscard]] float ascent() const {
        return ascent_;
    }
    [[nodiscard]] float lineHeight() const {
        return lineHeight_;
    }

  private:
    OverlayAtlas atlas_;
    std::vector<Glyph> glyphs_; // code points kFirstCodePoint .. kLastCodePoint
    float ascent_{};
    float lineHeight_{};
};

// Decodes the next code point of a UTF-8 string, advancing `offset`; malformed input yields
// U+FFFD and skips one byte.
[[nodiscard]] char32_t nextCodePoint(std::string_view utf8, std::size_t& offset);

} // namespace arsenal::app
