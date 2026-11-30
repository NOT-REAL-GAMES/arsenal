#pragma once

#include "app/font_atlas.hpp"
#include "arsenal/renderer.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace arsenal::app {

// Pointer state for one overlay frame, in output pixels.
struct UiInput {
    std::array<float, 2> mouse{-1.0F, -1.0F};
    bool mouseDown{};
    bool mousePressed{};  // went down since the last frame
    float wheelSteps{};   // positive away from the user
};

[[nodiscard]] constexpr std::uint32_t rgba(std::uint8_t red, std::uint8_t green, std::uint8_t blue,
                                           std::uint8_t alpha = 255) {
    return red | (static_cast<std::uint32_t>(green) << 8U) | (static_cast<std::uint32_t>(blue) << 16U) |
           (static_cast<std::uint32_t>(alpha) << 24U);
}

// Minimal immediate-mode UI that emits OverlayQuads: one vertical panel of headings, text,
// sliders and buttons. Widgets are identified by label within the panel, so labels in a panel
// must be unique. A slider is dragged with the left button anywhere on its row, steps with the
// mouse wheel while hovered, and snaps to its step.
class OverlayUi {
  public:
    static constexpr std::uint32_t kTextColor = rgba(232, 234, 240);
    static constexpr std::uint32_t kDimTextColor = rgba(150, 156, 170);

    // `scale` multiplies every metric (padding, track sizes); the font is assumed to be baked at
    // the matching size.
    explicit OverlayUi(const FontAtlas& font, float scale = 1.0F);

    void beginFrame(const UiInput& input);
    void beginPanel(std::string_view title, std::array<float, 2> topLeft, float width);
    void endPanel();
    void heading(std::string_view text);
    void text(std::string_view text, std::uint32_t color = kTextColor);
    // Returns true when the value changed this frame.
    bool slider(std::string_view label, float& value, float minimum, float maximum, float step,
                std::string_view valueText);
    bool button(std::string_view label);

    // True while the pointer is over a panel or a slider is being dragged, so the caller can
    // keep pointer input from reaching the camera.
    [[nodiscard]] bool capturesMouse() const {
        return capturesMouse_;
    }
    [[nodiscard]] std::span<const OverlayQuad> quads() const {
        return quads_;
    }

  private:
    struct Rect {
        float x0, y0, x1, y1;
        [[nodiscard]] bool contains(std::array<float, 2> point) const {
            return point[0] >= x0 && point[0] < x1 && point[1] >= y0 && point[1] < y1;
        }
    };
    [[nodiscard]] std::uint64_t widgetId(std::string_view label) const;
    void fill(Rect rect, std::uint32_t color);
    void drawText(std::string_view text, float x, float baseline, std::uint32_t color);
    [[nodiscard]] Rect row(float height);

    const FontAtlas* font_;
    float scale_;
    UiInput input_;
    std::vector<OverlayQuad> quads_;
    // Panel being laid out: its background quad is emitted first and sized in endPanel.
    std::optional<std::size_t> panelBackground_;
    std::uint64_t panelId_{};
    Rect panel_{};
    float cursorY_{};
    std::uint64_t activeId_{};
    bool capturesMouse_{};
};

} // namespace arsenal::app
