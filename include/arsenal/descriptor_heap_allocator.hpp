#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace arsenal {

struct DescriptorHeapArenaConfig {
    std::uint64_t capacity{};
    std::uint64_t reservedOffset{};
    std::uint64_t reservedSize{};
    std::uint64_t minimumAlignment{1};
    std::uint64_t transientBytesPerFrame{};
    std::uint32_t framesInFlight{2};
};

struct HeapAllocation {
    std::uint32_t id{};
    std::uint32_t generation{};
    std::uint64_t offset{};
    std::uint64_t size{};

    [[nodiscard]] explicit operator bool() const {
        return id != 0;
    }
    friend bool operator==(HeapAllocation, HeapAllocation) = default;
};

class DescriptorHeapArena {
  public:
    [[nodiscard]] static std::expected<DescriptorHeapArena, std::string>
    create(DescriptorHeapArenaConfig config);

    [[nodiscard]] std::expected<HeapAllocation, std::string> allocatePersistent(std::uint64_t size,
                                                                                std::uint64_t alignment);
    [[nodiscard]] std::expected<HeapAllocation, std::string>
    allocateTransient(std::uint32_t frameIndex, std::uint64_t size, std::uint64_t alignment);
    [[nodiscard]] bool retire(HeapAllocation allocation, std::uint64_t timelineValue);
    void collect(std::uint64_t completedTimelineValue);
    void resetTransient(std::uint32_t frameIndex);

    [[nodiscard]] std::uint64_t persistentBytesUsed() const;
    [[nodiscard]] std::uint64_t transientBytesUsed(std::uint32_t frameIndex) const;
    [[nodiscard]] const DescriptorHeapArenaConfig& config() const {
        return config_;
    }

  private:
    struct Range {
        std::uint64_t offset{};
        std::uint64_t size{};
    };
    struct Record {
        HeapAllocation allocation;
        bool live{};
    };
    struct Retired {
        HeapAllocation allocation;
        std::uint64_t timeline{};
    };

    DescriptorHeapArenaConfig config_;
    std::uint64_t persistentLimit_{};
    std::vector<Range> freeRanges_;
    std::vector<Record> records_;
    std::vector<std::uint32_t> freeIds_;
    std::vector<Retired> retired_;
    std::vector<std::uint64_t> transientHeads_;
    std::uint64_t persistentUsed_{};
    mutable std::shared_ptr<std::mutex> mutex_{std::make_shared<std::mutex>()};

    void insertFreeRange(Range range);
};

} // namespace arsenal
