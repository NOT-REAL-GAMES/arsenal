#include "arsenal/descriptor_heap_allocator.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>

TEST_CASE("descriptor heap respects reserved and transient ranges", "[descriptor-heap]") {
    const auto created = arsenal::DescriptorHeapArena::create({.capacity = 4096,
                                                               .reservedOffset = 0,
                                                               .reservedSize = 256,
                                                               .minimumAlignment = 32,
                                                               .transientBytesPerFrame = 512,
                                                               .framesInFlight = 2});
    REQUIRE(created.has_value());
    auto arena = *created;

    const auto persistent = arena.allocatePersistent(64, 64);
    REQUIRE(persistent.has_value());
    CHECK(persistent->offset >= 256);
    CHECK(persistent->offset % 64 == 0);

    const auto transient0 = arena.allocateTransient(0, 96, 64);
    const auto transient1 = arena.allocateTransient(1, 96, 64);
    REQUIRE(transient0.has_value());
    REQUIRE(transient1.has_value());
    CHECK(transient0->offset != transient1->offset);
    CHECK(transient0->offset >= 3072);
    CHECK(transient1->offset >= 3584);
}

TEST_CASE("descriptor slots recycle only after timeline completion", "[descriptor-heap]") {
    auto arena = *arsenal::DescriptorHeapArena::create({.capacity = 1024,
                                                        .reservedOffset = 0,
                                                        .reservedSize = 64,
                                                        .minimumAlignment = 16,
                                                        .transientBytesPerFrame = 0,
                                                        .framesInFlight = 2});

    const auto first = *arena.allocatePersistent(128, 16);
    REQUIRE(arena.retire(first, 7));
    arena.collect(6);
    CHECK(arena.persistentBytesUsed() == 128);
    arena.collect(7);
    CHECK(arena.persistentBytesUsed() == 0);

    const auto second = *arena.allocatePersistent(128, 16);
    CHECK(second.id == first.id);
    CHECK(second.generation != first.generation);
    CHECK(second.offset == first.offset);
}

TEST_CASE("persistent descriptor allocations are safe across asset workers", "[descriptor-heap]") {
    auto arena = *arsenal::DescriptorHeapArena::create({.capacity = 1U << 20U,
                                                        .reservedOffset = 0,
                                                        .reservedSize = 256,
                                                        .minimumAlignment = 16,
                                                        .transientBytesPerFrame = 0,
                                                        .framesInFlight = 2});
    std::mutex resultsMutex;
    std::atomic_bool allocationFailed{};
    std::vector<arsenal::HeapAllocation> allocations;
    std::vector<std::jthread> workers;
    for (std::uint32_t worker = 0; worker < 8; ++worker) {
        workers.emplace_back([&] {
            for (std::uint32_t allocation = 0; allocation < 64; ++allocation) {
                const auto result = arena.allocatePersistent(64, 64);
                if (!result) {
                    allocationFailed.store(true, std::memory_order_relaxed);
                    return;
                }
                std::lock_guard resultLock(resultsMutex);
                allocations.push_back(*result);
            }
        });
    }
    workers.clear();

    REQUIRE_FALSE(allocationFailed.load(std::memory_order_relaxed));
    REQUIRE(allocations.size() == 512);
    std::ranges::sort(allocations, {}, &arsenal::HeapAllocation::offset);
    for (std::size_t index = 1; index < allocations.size(); ++index) {
        CHECK(allocations[index - 1].offset + allocations[index - 1].size <=
              allocations[index].offset);
    }
    for (const arsenal::HeapAllocation allocation : allocations) {
        REQUIRE(arena.retire(allocation, 3));
    }
    arena.collect(3);
    CHECK(arena.persistentBytesUsed() == 0);
}
