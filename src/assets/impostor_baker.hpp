#pragma once

#include "arsenal/cooked_scene.hpp"
#include "arsenal/image_decode.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace arsenal::assets {

// One primitive of the mesh an impostor stands for: its full-detail triangles in mesh space and
// the parts of its material that show at a distance.
struct ImpostorSource {
    std::span<const PackedVertex> vertices;
    std::span<const std::uint32_t> indices;
    std::array<float, 3> positionMinimum{};
    std::array<float, 3> positionExtent{};
    std::array<float, 4> baseColor{1.0F, 1.0F, 1.0F, 1.0F};
    // Base colour texture (sRGB RGBA8), already reduced to a size the bake can sample directly.
    const DecodedImage* texture{};
    bool alphaTest{};
    float alphaCutoff{0.5F};
    float roughness{1.0F};
    bool doubleSided{};
};

struct ImpostorBake {
    std::array<float, 3> center{};
    float radius{};
    std::uint32_t grid{};
    std::uint32_t tile{};
    // grid x grid views, each tile x tile texels. albedo: sRGB base colour and coverage.
    // data: octahedral mesh-space normal (rg), depth along the view (b), roughness (a).
    DecodedImage albedo;
    DecodedImage data;
};

// Renders the mesh from grid x grid directions spread over the sphere by an octahedral map,
// each orthographically over the mesh's bounding sphere. The direction of view (cx, cy) and its
// tile basis are octahedralDirection / impostorBasis in impostor_common.slang, which must match.
[[nodiscard]] ImpostorBake bakeImpostor(std::span<const ImpostorSource> sources, std::uint32_t grid,
                                        std::uint32_t tile);

// Box-filters an image down until neither side exceeds maximumSize.
[[nodiscard]] DecodedImage reduceImage(const DecodedImage& image, std::uint32_t maximumSize);

} // namespace arsenal::assets
