#include "arsenal/frame_pipeline.hpp"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("complete frame pipeline contains modern rendering stages", "[frame-pipeline]") {
    const auto plan = arsenal::buildFramePipelinePlan({.outputExtent = {2560, 1440},
                                                       .renderScale = 0.75F,
                                                       .animation = true,
                                                       .rayTracing = true,
                                                       .hdrPresentation = false});
    REQUIRE(plan.has_value());
    CHECK(plan->internalExtent.width == 1920);
    CHECK(plan->internalExtent.height == 1080);
    REQUIRE(plan->passNames.size() == 15);
    CHECK(plan->passNames.front() == "animation-skin-morph");
    CHECK(plan->passNames[3] == "visibility-raster");
    CHECK(plan->passNames[6] == "ray-effects-denoise");
    CHECK(plan->passNames[7] == "transparent-radix-sort");
    CHECK(plan->passNames[10] == "display-tone-map");
    CHECK(plan->passNames[11] == "smaa-edge-detection");
    CHECK(plan->passNames[12] == "smaa-blend-weights");
    CHECK(plan->passNames[13] == "smaa-neighborhood-resolve");
    CHECK(plan->passNames.back() == "debug-ui-present-sdr");
    CHECK(plan->graph.orderedPasses.size() == plan->passNames.size());
    CHECK(plan->graph.transientBytes > 0);
}

TEST_CASE("frame pipeline validates dynamic resolution range", "[frame-pipeline]") {
    const auto plan = arsenal::buildFramePipelinePlan({.outputExtent = {2560, 1440}, .renderScale = 0.5F});
    CHECK_FALSE(plan.has_value());
}
