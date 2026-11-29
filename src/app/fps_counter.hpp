#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace arsenal::app {

// Averages frame rate over fixed wall-clock windows so a displayed value is
// stable enough to read rather than flickering every frame.
class FpsCounter {
public:
    using Clock = std::chrono::steady_clock;

    struct Sample {
        double framesPerSecond{};
        double averageFrameMilliseconds{};
    };

    explicit FpsCounter(Clock::duration window = std::chrono::milliseconds{500}) : window_(window) {}

    // Records a frame boundary at `now`. Returns a new average once at least
    // one full window has elapsed since the window began.
    [[nodiscard]] std::optional<Sample> tick(Clock::time_point now) {
        if (!windowStart_) {
            windowStart_ = now;
            return std::nullopt;
        }
        ++frames_;
        const auto elapsed = now - *windowStart_;
        if (elapsed < window_) {
            return std::nullopt;
        }
        const double seconds = std::chrono::duration<double>(elapsed).count();
        const Sample sample{.framesPerSecond = static_cast<double>(frames_) / seconds,
                            .averageFrameMilliseconds = seconds * 1000.0 / static_cast<double>(frames_)};
        windowStart_ = now;
        frames_ = 0;
        return sample;
    }

private:
    Clock::duration window_;
    std::optional<Clock::time_point> windowStart_;
    std::uint32_t frames_{};
};

} // namespace arsenal::app
