#include "app/overlay_ui.hpp"

#include <algorithm>
#include <cmath>

namespace arsenal::app {
namespace {

constexpr std::uint32_t kPanelColor = rgba(18, 20, 26, 238);
constexpr std::uint32_t kTitleBarColor = rgba(34, 38, 48, 240);
constexpr std::uint32_t kTrackColor = rgba(58, 63, 76);
constexpr std::uint32_t kFillColor = rgba(92, 156, 255);
constexpr std::uint32_t kKnobColor = rgba(236, 240, 248);
constexpr std::uint32_t kButtonColor = rgba(52, 58, 72);
constexpr std::uint32_t kButtonHoverColor = rgba(70, 78, 96);
constexpr std::uint32_t kHoverRowColor = rgba(255, 255, 255, 14);

// FNV-1a over the label, seeded with the panel's id.
std::uint64_t hashLabel(std::uint64_t seed, std::string_view label) {
    std::uint64_t hash = seed ^ 14695981039346656037ULL;
    for (const char character : label) {
        hash = (hash ^ static_cast<unsigned char>(character)) * 1099511628211ULL;
    }
    return hash == 0 ? 1 : hash;
}

} // namespace

OverlayUi::OverlayUi(const FontAtlas& font, float scale) : font_(&font), scale_(scale) {}

void OverlayUi::beginFrame(const UiInput& input) {
    input_ = input;
    quads_.clear();
    if (!input_.mouseDown) {
        activeId_ = 0;
    }
    capturesMouse_ = activeId_ != 0;
}

std::uint64_t OverlayUi::widgetId(std::string_view label) const {
    return hashLabel(panelId_, label);
}

void OverlayUi::fill(Rect rect, std::uint32_t color) {
    quads_.push_back({{rect.x0, rect.y0, rect.x1, rect.y1}, {-1.0F, 0.0F, 0.0F, 0.0F}, color});
}

void OverlayUi::drawText(std::string_view text, float x, float baseline, std::uint32_t color) {
    // Snap the pen to whole pixels vertically; the atlas is oversampled horizontally.
    float pen = x;
    const float snappedBaseline = std::round(baseline);
    for (std::size_t offset = 0; offset < text.size();) {
        const FontAtlas::Glyph& glyph = font_->glyph(nextCodePoint(text, offset));
        if (glyph.bounds[2] > glyph.bounds[0]) {
            quads_.push_back({{pen + glyph.bounds[0], snappedBaseline + glyph.bounds[1], pen + glyph.bounds[2],
                               snappedBaseline + glyph.bounds[3]},
                              glyph.uv,
                              color});
        }
        pen += glyph.advance;
    }
}

OverlayUi::Rect OverlayUi::row(float height) {
    const float padding = 14.0F * scale_;
    const Rect rect{panel_.x0 + padding, cursorY_, panel_.x1 - padding, cursorY_ + height};
    cursorY_ += height;
    return rect;
}

void OverlayUi::beginPanel(std::string_view title, std::array<float, 2> topLeft, float width) {
    panelId_ = hashLabel(0, title);
    panel_ = {topLeft[0], topLeft[1], topLeft[0] + width, topLeft[1]};
    panelBackground_ = quads_.size();
    fill(panel_, kPanelColor);
    const float titleHeight = font_->lineHeight() + 14.0F * scale_;
    fill({panel_.x0, panel_.y0, panel_.x1, panel_.y0 + titleHeight}, kTitleBarColor);
    drawText(title, panel_.x0 + 14.0F * scale_, panel_.y0 + 7.0F * scale_ + font_->ascent(), kTextColor);
    cursorY_ = panel_.y0 + titleHeight + 6.0F * scale_;
}

void OverlayUi::endPanel() {
    panel_.y1 = cursorY_ + 10.0F * scale_;
    if (panelBackground_) {
        quads_[*panelBackground_].rect[3] = panel_.y1;
    }
    if (panel_.contains(input_.mouse)) {
        capturesMouse_ = true;
    }
    panelBackground_.reset();
}

void OverlayUi::heading(std::string_view text) {
    cursorY_ += 6.0F * scale_;
    const Rect rect = row(font_->lineHeight() + 4.0F * scale_);
    drawText(text, rect.x0, rect.y0 + font_->ascent(), kDimTextColor);
}

void OverlayUi::text(std::string_view text, std::uint32_t color) {
    const Rect rect = row(font_->lineHeight() + 4.0F * scale_);
    drawText(text, rect.x0, rect.y0 + font_->ascent(), color);
}

bool OverlayUi::slider(std::string_view label, float& value, float minimum, float maximum, float step,
                       std::string_view valueText) {
    const std::uint64_t id = widgetId(label);
    const float trackHeight = 4.0F * scale_;
    const float knobRadius = 7.0F * scale_;
    const Rect area = row(font_->lineHeight() + 2.0F * knobRadius + 10.0F * scale_);
    const float baseline = area.y0 + font_->ascent();
    const float trackY = area.y0 + font_->lineHeight() + 4.0F * scale_ + knobRadius;
    const Rect track{area.x0 + knobRadius, trackY - trackHeight * 0.5F, area.x1 - knobRadius,
                     trackY + trackHeight * 0.5F};

    const bool hovered = area.contains(input_.mouse);
    if (hovered && input_.mousePressed) {
        activeId_ = id;
        capturesMouse_ = true;
    }
    const float previous = value;
    const auto snap = [&](float candidate) {
        const float snapped = step > 0.0F ? minimum + std::round((candidate - minimum) / step) * step : candidate;
        return std::clamp(snapped, minimum, maximum);
    };
    if (activeId_ == id && input_.mouseDown && track.x1 > track.x0) {
        const float t = std::clamp((input_.mouse[0] - track.x0) / (track.x1 - track.x0), 0.0F, 1.0F);
        value = snap(minimum + t * (maximum - minimum));
    } else if (hovered && input_.wheelSteps != 0.0F && step > 0.0F) {
        value = snap(value + input_.wheelSteps * step);
    }

    if (hovered || activeId_ == id) {
        fill({area.x0 - 6.0F * scale_, area.y0, area.x1 + 6.0F * scale_, area.y1 - 2.0F * scale_},
             kHoverRowColor);
    }
    drawText(label, area.x0, baseline, kTextColor);
    drawText(valueText, area.x1 - font_->measure(valueText), baseline, kDimTextColor);
    const float t = maximum > minimum ? std::clamp((value - minimum) / (maximum - minimum), 0.0F, 1.0F) : 0.0F;
    const float knobX = track.x0 + t * (track.x1 - track.x0);
    fill(track, kTrackColor);
    fill({track.x0, track.y0, knobX, track.y1}, kFillColor);
    fill({knobX - knobRadius * 0.5F, trackY - knobRadius, knobX + knobRadius * 0.5F, trackY + knobRadius},
         kKnobColor);
    return value != previous;
}

bool OverlayUi::button(std::string_view label) {
    cursorY_ += 4.0F * scale_;
    const Rect rect = row(font_->lineHeight() + 12.0F * scale_);
    const bool hovered = rect.contains(input_.mouse);
    fill(rect, hovered ? kButtonHoverColor : kButtonColor);
    drawText(label, (rect.x0 + rect.x1 - font_->measure(label)) * 0.5F, rect.y0 + 6.0F * scale_ + font_->ascent(),
             kTextColor);
    return hovered && input_.mousePressed;
}

} // namespace arsenal::app
