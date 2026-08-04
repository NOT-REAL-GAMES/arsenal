#include "arsenal/descriptor_heap_allocator.hpp"

#include <algorithm>
#include <limits>

namespace arsenal {
namespace {

[[nodiscard]] std::uint64_t alignUp(std::uint64_t value, std::uint64_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const std::uint64_t remainder = value % alignment;
    return remainder == 0 ? value : value + alignment - remainder;
}

} // namespace

std::expected<DescriptorHeapArena, std::string>
DescriptorHeapArena::create(DescriptorHeapArenaConfig config) {
    if (config.capacity == 0 || config.minimumAlignment == 0 || config.framesInFlight == 0) {
        return std::unexpected("descriptor heap capacity, alignment, and frame count must be non-zero");
    }
    if (config.transientBytesPerFrame > config.capacity / config.framesInFlight) {
        return std::unexpected("transient descriptor regions exceed heap capacity");
    }
    const std::uint64_t transientBytes = config.transientBytesPerFrame * config.framesInFlight;
    const std::uint64_t persistentLimit = config.capacity - transientBytes;
    if (config.reservedOffset > persistentLimit ||
        config.reservedSize > persistentLimit - config.reservedOffset) {
        return std::unexpected("implementation-reserved descriptor range is outside the persistent region");
    }

    DescriptorHeapArena arena;
    arena.config_ = config;
    arena.persistentLimit_ = persistentLimit;
    arena.records_.resize(1);
    arena.transientHeads_.resize(config.framesInFlight);

    if (config.reservedOffset > 0) {
        arena.freeRanges_.push_back({0, config.reservedOffset});
    }
    const std::uint64_t reservedEnd = config.reservedOffset + config.reservedSize;
    if (reservedEnd < persistentLimit) {
        arena.freeRanges_.push_back({reservedEnd, persistentLimit - reservedEnd});
    }
    return arena;
}

std::expected<HeapAllocation, std::string> DescriptorHeapArena::allocatePersistent(std::uint64_t size,
                                                                                   std::uint64_t alignment) {
    std::lock_guard lock(*mutex_);
    if (size == 0) {
        return std::unexpected("descriptor allocation size must be non-zero");
    }
    alignment = std::max(alignment, config_.minimumAlignment);

    for (std::size_t index = 0; index < freeRanges_.size(); ++index) {
        const Range range = freeRanges_[index];
        const std::uint64_t offset = alignUp(range.offset, alignment);
        if (offset < range.offset || offset - range.offset > range.size ||
            size > range.size - (offset - range.offset)) {
            continue;
        }

        freeRanges_.erase(freeRanges_.begin() + static_cast<std::ptrdiff_t>(index));
        if (offset > range.offset) {
            insertFreeRange({range.offset, offset - range.offset});
        }
        const std::uint64_t end = offset + size;
        const std::uint64_t rangeEnd = range.offset + range.size;
        if (end < rangeEnd) {
            insertFreeRange({end, rangeEnd - end});
        }

        std::uint32_t id{};
        if (freeIds_.empty()) {
            if (records_.size() >= std::numeric_limits<std::uint32_t>::max()) {
                insertFreeRange({offset, size});
                return std::unexpected("descriptor allocation id space exhausted");
            }
            id = static_cast<std::uint32_t>(records_.size());
            records_.push_back({HeapAllocation{id, 1, offset, size}, true});
        } else {
            id = freeIds_.back();
            freeIds_.pop_back();
            Record& record = records_[id];
            record.allocation = {id, record.allocation.generation, offset, size};
            record.live = true;
        }
        persistentUsed_ += size;
        return records_[id].allocation;
    }
    return std::unexpected("descriptor heap persistent arena exhausted");
}

std::expected<HeapAllocation, std::string> DescriptorHeapArena::allocateTransient(std::uint32_t frameIndex,
                                                                                  std::uint64_t size,
                                                                                  std::uint64_t alignment) {
    std::lock_guard lock(*mutex_);
    if (frameIndex >= config_.framesInFlight || size == 0) {
        return std::unexpected("invalid transient descriptor allocation request");
    }
    alignment = std::max(alignment, config_.minimumAlignment);
    const std::uint64_t base = persistentLimit_ + config_.transientBytesPerFrame * frameIndex;
    const std::uint64_t offset = alignUp(base + transientHeads_[frameIndex], alignment);
    const std::uint64_t consumed = offset - base + size;
    if (consumed > config_.transientBytesPerFrame) {
        return std::unexpected("descriptor heap transient frame arena exhausted");
    }
    transientHeads_[frameIndex] = consumed;
    return HeapAllocation{std::numeric_limits<std::uint32_t>::max(), frameIndex + 1, offset, size};
}

bool DescriptorHeapArena::retire(HeapAllocation allocation, std::uint64_t timelineValue) {
    std::lock_guard lock(*mutex_);
    if (allocation.id == 0 || allocation.id >= records_.size()) {
        return false;
    }
    Record& record = records_[allocation.id];
    if (!record.live || record.allocation != allocation) {
        return false;
    }
    record.live = false;
    retired_.push_back({allocation, timelineValue});
    return true;
}

void DescriptorHeapArena::collect(std::uint64_t completedTimelineValue) {
    std::lock_guard lock(*mutex_);
    auto iterator = retired_.begin();
    while (iterator != retired_.end()) {
        if (iterator->timeline > completedTimelineValue) {
            ++iterator;
            continue;
        }
        Record& record = records_[iterator->allocation.id];
        insertFreeRange({iterator->allocation.offset, iterator->allocation.size});
        persistentUsed_ -= iterator->allocation.size;
        ++record.allocation.generation;
        if (record.allocation.generation == 0) {
            ++record.allocation.generation;
        }
        freeIds_.push_back(iterator->allocation.id);
        iterator = retired_.erase(iterator);
    }
}

void DescriptorHeapArena::resetTransient(std::uint32_t frameIndex) {
    std::lock_guard lock(*mutex_);
    if (frameIndex < transientHeads_.size()) {
        transientHeads_[frameIndex] = 0;
    }
}

std::uint64_t DescriptorHeapArena::persistentBytesUsed() const {
    std::lock_guard lock(*mutex_);
    return persistentUsed_;
}

std::uint64_t DescriptorHeapArena::transientBytesUsed(std::uint32_t frameIndex) const {
    std::lock_guard lock(*mutex_);
    return frameIndex < transientHeads_.size() ? transientHeads_[frameIndex] : 0;
}

void DescriptorHeapArena::insertFreeRange(Range range) {
    if (range.size == 0) {
        return;
    }
    freeRanges_.push_back(range);
    std::sort(freeRanges_.begin(), freeRanges_.end(),
              [](const Range& left, const Range& right) { return left.offset < right.offset; });
    std::vector<Range> merged;
    for (const Range current : freeRanges_) {
        if (!merged.empty() && merged.back().offset + merged.back().size >= current.offset) {
            const std::uint64_t end =
                std::max(merged.back().offset + merged.back().size, current.offset + current.size);
            merged.back().size = end - merged.back().offset;
        } else {
            merged.push_back(current);
        }
    }
    freeRanges_ = std::move(merged);
}

} // namespace arsenal
