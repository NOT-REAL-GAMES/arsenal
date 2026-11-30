#pragma once

#include <array>
#include <cstdint>

namespace arsenal {

// Sizing and indexing rules for sparse split radiance cascades (arXiv:2607.20384), shared by the
// Vulkan backend and its CPU tests. The shader side lives in assets/shaders/gi_common.slang.

inline constexpr std::uint32_t kRadianceCascadeCount = 4;
inline constexpr std::uint32_t kRadianceCascadeBaseDirectionsU = 8;
inline constexpr std::uint32_t kRadianceCascadeBaseDirectionsV = 4;

struct RadianceCascadeLayout {
    // Probe-pool capacity per cascade; probes beyond it are dropped and counted as overflow.
    std::array<std::uint32_t, kRadianceCascadeCount> probeCapacity{};
    // Power-of-two hashmap size per cascade, at least twice the probe capacity.
    std::array<std::uint32_t, kRadianceCascadeCount> hashEntries{};
    std::array<std::uint32_t, kRadianceCascadeCount> directions{};
    std::uint64_t accumulatorBytes{};
    std::uint64_t mergedBytes{};
    std::uint64_t hashBytes{};
    std::uint64_t probeBytes{};
    std::uint64_t irradianceBytes{};
    std::uint64_t pixelRecordBytes{};
    [[nodiscard]] std::uint64_t totalBytes() const {
        return accumulatorBytes + mergedBytes + hashBytes + probeBytes + irradianceBytes + pixelRecordBytes;
    }
};

// Capacities for a width x height output with cascade-0 probes about probeSpacingPixels apart
// on screen. LOD rounding puts the real spacing between half and all of that, and blend bands
// and grazing surfaces add more, so cascade 0 reserves 6 / spacing^2 probes per pixel (Sponza's
// interior peaks near 4.4) and each higher cascade 0.3 of the one below. The renderer widens the
// spacing at runtime if a view still fills a pool.
[[nodiscard]] RadianceCascadeLayout radianceCascadeLayout(std::uint32_t width, std::uint32_t height,
                                                          float probeSpacingPixels);

[[nodiscard]] constexpr std::uint32_t radianceCascadeDirectionCount(std::uint32_t cascade) {
    return kRadianceCascadeBaseDirectionsU * kRadianceCascadeBaseDirectionsV << (2U * cascade);
}

// Hierarchical direction index of equal-area grid cell (u, v) in a cascade: the four children of
// cascade-n direction d in cascade n + 1 are 4d .. 4d + 3.
[[nodiscard]] constexpr std::uint32_t radianceCascadeDirectionIndex(std::uint32_t u, std::uint32_t v,
                                                                    std::uint32_t cascade) {
    std::uint32_t index = (v >> cascade) * kRadianceCascadeBaseDirectionsU + (u >> cascade);
    for (std::uint32_t level = 1; level <= cascade; ++level) {
        const std::uint32_t shift = cascade - level;
        index = index * 4U + ((u >> shift) & 1U) + (((v >> shift) & 1U) << 1U);
    }
    return index;
}

} // namespace arsenal
