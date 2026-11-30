#include "app/font_atlas.hpp"
#include "app/overlay_ui.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <string_view>

namespace {

const arsenal::app::FontAtlas& testFont() {
    static const auto font = arsenal::app::FontAtlas::fromFile(ARSENAL_TEST_FONT, 18.0F);
    REQUIRE(font.has_value());
    return *font;
}

// Lays out one panel holding a single 0-1 slider (step 0.05) and returns whether it changed.
bool runSlider(arsenal::app::OverlayUi& ui, const arsenal::app::UiInput& input, float& value) {
    ui.beginFrame(input);
    ui.beginPanel("Settings", {10.0F, 10.0F}, 300.0F);
    const bool changed = ui.slider("Scale", value, 0.0F, 1.0F, 0.05F, "value");
    ui.endPanel();
    return changed;
}

} // namespace

TEST_CASE("font atlas bakes printable ASCII and Latin-1", "[ui]") {
    const auto& font = testFont();
    const arsenal::OverlayAtlas& atlas = font.atlas();
    REQUIRE(atlas.width >= 256);
    REQUIRE(atlas.coverage.size() == static_cast<std::size_t>(atlas.width) * atlas.height);
    CHECK(std::ranges::any_of(atlas.coverage, [](std::uint8_t value) { return value == 255; }));
    CHECK(font.lineHeight() == Catch::Approx(18.0F).margin(1.0F));
    CHECK(font.ascent() > 0.0F);
    CHECK(font.ascent() < font.lineHeight());
    CHECK(font.glyph('A').advance > 0.0F);
    CHECK(font.glyph(U'×').advance > 0.0F);
    // Outside the baked ranges falls back to '?'.
    CHECK(font.glyph(U'一').advance == font.glyph('?').advance);
    CHECK(font.measure("ab") == Catch::Approx(font.measure("a") + font.measure("b")));
    CHECK(font.measure("") == 0.0F);
}

TEST_CASE("UTF-8 decoding handles multibyte and malformed input", "[ui]") {
    std::size_t offset = 0;
    constexpr std::string_view text = "a\xc3\x97\xe2\x80\x93\x80";
    CHECK(arsenal::app::nextCodePoint(text, offset) == U'a');
    CHECK(arsenal::app::nextCodePoint(text, offset) == U'×');
    CHECK(arsenal::app::nextCodePoint(text, offset) == U'–');
    CHECK(arsenal::app::nextCodePoint(text, offset) == U'�');
    CHECK(offset == text.size());
    offset = 0;
    CHECK(arsenal::app::nextCodePoint("\xc3", offset) == U'�');
    CHECK(offset == 1);
}

TEST_CASE("overlay slider drags, snaps, and steps with the wheel", "[ui]") {
    arsenal::app::OverlayUi ui(testFont());
    float value = 0.5F;

    // Find the slider row from the emitted quads: the track is the widest solid quad below the
    // title bar, and pressing on its row starts a drag.
    REQUIRE_FALSE(runSlider(ui, {}, value));
    float trackX0 = 0.0F;
    float trackX1 = 0.0F;
    float trackY = 0.0F;
    for (const arsenal::OverlayQuad& quad : ui.quads()) {
        const float height = quad.rect[3] - quad.rect[1];
        if (quad.uv[0] < 0.0F && height > 0.0F && height < 6.0F &&
            quad.rect[2] - quad.rect[0] > trackX1 - trackX0) {
            trackX0 = quad.rect[0];
            trackX1 = quad.rect[2];
            trackY = (quad.rect[1] + quad.rect[3]) * 0.5F;
        }
    }
    REQUIRE(trackX1 - trackX0 > 200.0F);

    arsenal::app::UiInput press{{trackX0 + (trackX1 - trackX0) * 0.26F, trackY}, true, true, 0.0F};
    CHECK(runSlider(ui, press, value));
    CHECK(value == Catch::Approx(0.25F));
    CHECK(ui.capturesMouse());

    // Dragging keeps control even after leaving the row, and clamps to the range.
    arsenal::app::UiInput drag{{trackX1 + 500.0F, trackY + 300.0F}, true, false, 0.0F};
    CHECK(runSlider(ui, drag, value));
    CHECK(value == Catch::Approx(1.0F));
    CHECK(ui.capturesMouse());

    // Releasing ends the drag; hovering then steps with the wheel.
    arsenal::app::UiInput release{{trackX0 + 10.0F, trackY}, false, false, 0.0F};
    CHECK_FALSE(runSlider(ui, release, value));
    arsenal::app::UiInput wheel{{trackX0 + 10.0F, trackY}, false, false, -2.0F};
    CHECK(runSlider(ui, wheel, value));
    CHECK(value == Catch::Approx(0.9F));

    // Away from the panel nothing changes and the pointer is not captured.
    arsenal::app::UiInput away{{900.0F, 900.0F}, true, true, 1.0F};
    CHECK_FALSE(runSlider(ui, away, value));
    CHECK_FALSE(ui.capturesMouse());
    CHECK(value == Catch::Approx(0.9F));
}

TEST_CASE("overlay button reports presses inside it only", "[ui]") {
    arsenal::app::OverlayUi ui(testFont());
    const auto frame = [&](const arsenal::app::UiInput& input) {
        ui.beginFrame(input);
        ui.beginPanel("Settings", {0.0F, 0.0F}, 200.0F);
        const bool pressed = ui.button("Reset");
        ui.endPanel();
        return pressed;
    };
    REQUIRE_FALSE(frame({}));
    // The button is the last solid quad emitted before its label's glyphs.
    const auto quads = ui.quads();
    const auto button = std::ranges::find_if(quads.rbegin(), quads.rend(),
                                             [](const arsenal::OverlayQuad& quad) { return quad.uv[0] < 0.0F; });
    REQUIRE(button != quads.rend());
    const std::array<float, 2> centre{(button->rect[0] + button->rect[2]) * 0.5F,
                                      (button->rect[1] + button->rect[3]) * 0.5F};
    CHECK(frame({centre, true, true, 0.0F}));
    CHECK_FALSE(frame({centre, true, false, 0.0F}));
    CHECK_FALSE(frame({{centre[0], centre[1] + 200.0F}, true, true, 0.0F}));
}
