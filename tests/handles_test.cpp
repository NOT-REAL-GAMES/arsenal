#include "arsenal/handles.hpp"

#include <catch2/catch_test_macros.hpp>

#include <string>

namespace {
struct TestTag;
}

TEST_CASE("generational handles reject stale values", "[handles]") {
    arsenal::HandlePool<std::string, TestTag> pool;
    const auto first = pool.emplace("first");

    REQUIRE(first.index() != 0);
    REQUIRE(pool.get(first) != nullptr);
    CHECK(*pool.get(first) == "first");
    CHECK(pool.liveCount() == 1);

    REQUIRE(pool.destroy(first));
    CHECK(pool.get(first) == nullptr);
    CHECK_FALSE(pool.destroy(first));

    const auto second = pool.emplace("second");
    CHECK(second.index() == first.index());
    CHECK(second.generation() != first.generation());
    CHECK(*pool.get(second) == "second");
}

TEST_CASE("slot zero is always null", "[handles]") {
    arsenal::SceneHandle handle;
    CHECK(handle.isNull());
    CHECK_FALSE(static_cast<bool>(handle));
}
