#include "app/fps_counter.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>

using arsenal::app::FpsCounter;
using namespace std::chrono_literals;

TEST_CASE("fps counter reports nothing until a full window elapses", "[fps-counter]") {
    FpsCounter counter{500ms};
    const FpsCounter::Clock::time_point start{};
    CHECK_FALSE(counter.tick(start).has_value());
    CHECK_FALSE(counter.tick(start + 100ms).has_value());
    CHECK_FALSE(counter.tick(start + 499ms).has_value());
}

TEST_CASE("fps counter averages frames over the window", "[fps-counter]") {
    FpsCounter counter{500ms};
    const FpsCounter::Clock::time_point start{};
    CHECK_FALSE(counter.tick(start).has_value());
    std::optional<FpsCounter::Sample> sample;
    for (int frame = 1; frame <= 30; ++frame) {
        sample = counter.tick(start + frame * 20ms);
        if (frame < 25) {
            CHECK_FALSE(sample.has_value());
        }
        if (frame == 25) {
            REQUIRE(sample.has_value());
            CHECK(sample->framesPerSecond == Catch::Approx(50.0));
            CHECK(sample->averageFrameMilliseconds == Catch::Approx(20.0));
        }
    }
    CHECK_FALSE(sample.has_value());
}

TEST_CASE("fps counter starts a fresh window after reporting", "[fps-counter]") {
    FpsCounter counter{1s};
    const FpsCounter::Clock::time_point start{};
    CHECK_FALSE(counter.tick(start).has_value());
    REQUIRE(counter.tick(start + 1s).has_value());
    const auto next = counter.tick(start + 1s + 250ms);
    CHECK_FALSE(next.has_value());
    const auto later = counter.tick(start + 2s);
    REQUIRE(later.has_value());
    CHECK(later->framesPerSecond == Catch::Approx(2.0));
    CHECK(later->averageFrameMilliseconds == Catch::Approx(500.0));
}
