#include "arsenal/dynamic_resolution.hpp"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("dynamic resolution reacts within configured bounds", "[dynamic-resolution]") {
    arsenal::DynamicResolutionController controller({.targetMilliseconds = 8.0F,
                                                     .minimumScale = 0.67F,
                                                     .maximumScale = 1.0F,
                                                     .hysteresisMilliseconds = 0.1F,
                                                     .maximumStep = 0.05F,
                                                     .historyResetThreshold = 0.04F,
                                                     .averagingWindow = 4});

    const auto slow = controller.update(16.0F);
    CHECK(slow.scale == 0.95F);
    CHECK(slow.historyInvalidated);

    for (int index = 0; index < 20; ++index) {
        (void)controller.update(30.0F);
    }
    CHECK(controller.scale() == 0.67F);

    for (int index = 0; index < 40; ++index) {
        (void)controller.update(2.0F);
    }
    CHECK(controller.scale() == 1.0F);
}

TEST_CASE("invalid timing samples do not perturb scale", "[dynamic-resolution]") {
    arsenal::DynamicResolutionController controller;
    CHECK(controller.update(0.0F).scale == 1.0F);
    CHECK(controller.update(-1.0F).scale == 1.0F);
}
