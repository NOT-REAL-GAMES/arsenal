#include "arsenal/radiance_cascades.hpp"

#include <catch2/catch_test_macros.hpp>

#include <bit>
#include <set>

TEST_CASE("radiance cascade capacities shrink per cascade and hashmaps stay half full",
          "[radiance-cascades]") {
    const arsenal::RadianceCascadeLayout layout = arsenal::radianceCascadeLayout(2560, 1440, 16.0F);
    CHECK(layout.probeCapacity[0] == 86400U);
    for (std::uint32_t cascade = 0; cascade < arsenal::kRadianceCascadeCount; ++cascade) {
        CHECK(std::has_single_bit(layout.hashEntries[cascade]));
        CHECK(layout.hashEntries[cascade] >= 2U * layout.probeCapacity[cascade]);
        CHECK(layout.directions[cascade] == 32U << (2U * cascade));
        if (cascade > 0) {
            CHECK(layout.probeCapacity[cascade] < layout.probeCapacity[cascade - 1] / 2U);
            CHECK(layout.probeCapacity[cascade] > layout.probeCapacity[cascade - 1] / 4U);
        }
    }
    CHECK(layout.pixelRecordBytes == 2560ULL * 1440ULL * 8ULL);
    CHECK(layout.totalBytes() < 384ULL * 1024ULL * 1024ULL);
}

TEST_CASE("radiance cascade direction indices nest children contiguously", "[radiance-cascades]") {
    for (std::uint32_t cascade = 0; cascade + 1 < arsenal::kRadianceCascadeCount; ++cascade) {
        const std::uint32_t resolutionU = arsenal::kRadianceCascadeBaseDirectionsU << cascade;
        const std::uint32_t resolutionV = arsenal::kRadianceCascadeBaseDirectionsV << cascade;
        std::set<std::uint32_t> seen;
        for (std::uint32_t v = 0; v < resolutionV; ++v) {
            for (std::uint32_t u = 0; u < resolutionU; ++u) {
                const std::uint32_t parent = arsenal::radianceCascadeDirectionIndex(u, v, cascade);
                CHECK(parent < arsenal::radianceCascadeDirectionCount(cascade));
                seen.insert(parent);
                for (std::uint32_t child = 0; child < 4; ++child) {
                    const std::uint32_t index =
                        arsenal::radianceCascadeDirectionIndex(2 * u + (child & 1U), 2 * v + (child >> 1U), cascade + 1);
                    CHECK(index / 4U == parent);
                    CHECK(index % 4U == child);
                }
            }
        }
        CHECK(seen.size() == arsenal::radianceCascadeDirectionCount(cascade));
    }
}
