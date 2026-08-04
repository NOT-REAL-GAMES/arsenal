#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace arsenal {

template <typename Tag> class Handle {
  public:
    constexpr Handle() = default;

    [[nodiscard]] static constexpr Handle fromParts(std::uint32_t index, std::uint32_t generation) {
        return Handle{(static_cast<std::uint64_t>(generation) << 32U) | index};
    }

    [[nodiscard]] constexpr std::uint32_t index() const {
        return static_cast<std::uint32_t>(value_);
    }

    [[nodiscard]] constexpr std::uint32_t generation() const {
        return static_cast<std::uint32_t>(value_ >> 32U);
    }

    [[nodiscard]] constexpr std::uint64_t value() const {
        return value_;
    }
    [[nodiscard]] constexpr bool isNull() const {
        return index() == 0;
    }
    [[nodiscard]] explicit constexpr operator bool() const {
        return !isNull();
    }

    friend constexpr bool operator==(Handle, Handle) = default;

  private:
    explicit constexpr Handle(std::uint64_t value) : value_(value) {}
    std::uint64_t value_{};
};

struct BufferTag;
struct ImageTag;
struct SamplerTag;
struct MeshTag;
struct MaterialTag;
struct SceneTag;
struct SceneLoadTag;

using BufferHandle = Handle<BufferTag>;
using ImageHandle = Handle<ImageTag>;
using SamplerHandle = Handle<SamplerTag>;
using MeshHandle = Handle<MeshTag>;
using MaterialHandle = Handle<MaterialTag>;
using SceneHandle = Handle<SceneTag>;
using SceneLoadHandle = Handle<SceneLoadTag>;

template <typename T, typename Tag> class HandlePool {
  public:
    using HandleType = Handle<Tag>;

    HandlePool() {
        slots_.emplace_back();
    }

    template <typename... Args> [[nodiscard]] HandleType emplace(Args&&... args) {
        std::uint32_t index{};
        if (!freeList_.empty()) {
            index = freeList_.back();
            freeList_.pop_back();
        } else {
            if (slots_.size() >= std::numeric_limits<std::uint32_t>::max()) {
                return {};
            }
            index = static_cast<std::uint32_t>(slots_.size());
            slots_.emplace_back();
        }

        Slot& slot = slots_[index];
        slot.value.emplace(std::forward<Args>(args)...);
        ++liveCount_;
        return HandleType::fromParts(index, slot.generation);
    }

    [[nodiscard]] T* get(HandleType handle) {
        if (!isValid(handle)) {
            return nullptr;
        }
        return &*slots_[handle.index()].value;
    }

    [[nodiscard]] const T* get(HandleType handle) const {
        if (!isValid(handle)) {
            return nullptr;
        }
        return &*slots_[handle.index()].value;
    }

    [[nodiscard]] bool destroy(HandleType handle) {
        if (!isValid(handle)) {
            return false;
        }
        Slot& slot = slots_[handle.index()];
        slot.value.reset();
        ++slot.generation;
        if (slot.generation == 0) {
            ++slot.generation;
        }
        freeList_.push_back(handle.index());
        --liveCount_;
        return true;
    }

    [[nodiscard]] bool isValid(HandleType handle) const {
        return handle.index() != 0 && handle.index() < slots_.size() &&
               slots_[handle.index()].generation == handle.generation() &&
               slots_[handle.index()].value.has_value();
    }

    [[nodiscard]] std::size_t liveCount() const {
        return liveCount_;
    }

  private:
    struct Slot {
        std::optional<T> value;
        std::uint32_t generation{1};
    };

    std::vector<Slot> slots_;
    std::vector<std::uint32_t> freeList_;
    std::size_t liveCount_{};
};

} // namespace arsenal
