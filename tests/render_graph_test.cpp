#include "arsenal/render_graph.hpp"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("render graph orders hazards and emits transitions", "[render-graph]") {
    arsenal::RenderGraph graph;
    const auto visibility =
        graph.addResource({"visibility", arsenal::GraphResourceKind::Image, 1024, 256, true});
    const auto hdr = graph.addResource({"hdr", arsenal::GraphResourceKind::Image, 2048, 256, true});

    const auto raster = graph.addPass(
        {"visibility", arsenal::QueueClass::Graphics, {{visibility, arsenal::GraphAccess::Write, 1, 2, 10}}});
    const auto shade = graph.addPass({"shade",
                                      arsenal::QueueClass::Compute,
                                      {{visibility, arsenal::GraphAccess::Read, 4, 8, 11},
                                       {hdr, arsenal::GraphAccess::Write, 4, 16, 12}}});
    const auto post = graph.addPass(
        {"post", arsenal::QueueClass::Compute, {{hdr, arsenal::GraphAccess::ReadWrite, 4, 24, 12}}});

    const auto compiled = graph.compile();
    REQUIRE(compiled.has_value());
    REQUIRE(compiled->orderedPasses.size() == 3);
    CHECK(compiled->orderedPasses[0] == raster);
    CHECK(compiled->orderedPasses[1] == shade);
    CHECK(compiled->orderedPasses[2] == post);
    CHECK(compiled->barriers.size() == 2);
    CHECK(compiled->transientBytes >= 2048);
}

TEST_CASE("non-overlapping resources alias transient storage", "[render-graph]") {
    arsenal::RenderGraph graph;
    const auto early = graph.addResource({"early", arsenal::GraphResourceKind::Buffer, 1024, 256, true});
    const auto late = graph.addResource({"late", arsenal::GraphResourceKind::Buffer, 1024, 256, true});
    [[maybe_unused]] const auto writeEarly = graph.addPass(
        {"write early", arsenal::QueueClass::Compute, {{early, arsenal::GraphAccess::Write, 1, 1, 0}}});
    [[maybe_unused]] const auto readEarly = graph.addPass(
        {"read early", arsenal::QueueClass::Compute, {{early, arsenal::GraphAccess::Read, 1, 1, 0}}});
    [[maybe_unused]] const auto writeLate = graph.addPass(
        {"write late", arsenal::QueueClass::Compute, {{late, arsenal::GraphAccess::Write, 1, 1, 0}}});

    const auto compiled = graph.compile();
    REQUIRE(compiled.has_value());
    REQUIRE(compiled->transientAllocations.size() == 2);
    CHECK(compiled->transientAllocations[0].offset == compiled->transientAllocations[1].offset);
    CHECK(compiled->transientBytes == 1024);
}

TEST_CASE("invalid resource references fail compilation", "[render-graph]") {
    arsenal::RenderGraph graph;
    [[maybe_unused]] const auto broken =
        graph.addPass({"broken",
                       arsenal::QueueClass::Graphics,
                       {{arsenal::GraphResourceId{42}, arsenal::GraphAccess::Read, 0, 0, 0}}});
    const auto result = graph.compile();
    CHECK_FALSE(result.has_value());
}
