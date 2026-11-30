#include "arsenal/radiance_cascades.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace arsenal {

namespace {
// Probes live near surfaces, so each cascade has roughly a quarter of the probes of the one
// below (the paper's 1.5 / 4^n); 0.3 leaves headroom for silhouettes and thin geometry.
constexpr double kParentProbeRatio = 0.3;
} // namespace

RadianceCascadeLayout radianceCascadeLayout(std::uint32_t width, std::uint32_t height, float probeSpacingPixels) {
    RadianceCascadeLayout layout;
    const double pixels = static_cast<double>(width) * static_cast<double>(height);
    const double spacing = std::max(static_cast<double>(probeSpacingPixels), 1.0);
    double capacity = std::max(pixels * 6.0 / (spacing * spacing), 1024.0);
    for (std::uint32_t cascade = 0; cascade < kRadianceCascadeCount; ++cascade) {
        const auto probes = static_cast<std::uint32_t>(std::min(std::ceil(capacity), 16.0 * 1024.0 * 1024.0));
        layout.probeCapacity[cascade] = probes;
        layout.hashEntries[cascade] = std::bit_ceil(probes * 2U);
        layout.directions[cascade] = radianceCascadeDirectionCount(cascade);
        layout.accumulatorBytes += std::uint64_t{probes} * layout.directions[cascade] * 16U;
        if (cascade > 0) {
            layout.mergedBytes += std::uint64_t{probes} * radianceCascadeDirectionCount(cascade - 1) * 8U;
        }
        layout.hashBytes += std::uint64_t{layout.hashEntries[cascade]} * 12U;
        layout.probeBytes += std::uint64_t{probes} * 32U;
        capacity = std::max(capacity * kParentProbeRatio, 256.0);
    }
    // Cascade 0 keeps last frame's irradiance and hashmap for world-space history.
    layout.irradianceBytes = 2U * std::uint64_t{layout.probeCapacity[0]} * 9U * 8U;
    layout.hashBytes += std::uint64_t{layout.hashEntries[0]} * 12U;
    layout.pixelRecordBytes = std::uint64_t{width} * height * 8U;
    return layout;
}

} // namespace arsenal
