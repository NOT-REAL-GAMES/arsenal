#include "assets/impostor_baker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace arsenal::assets {
namespace {

struct Float3 {
    float x{};
    float y{};
    float z{};
};

[[nodiscard]] Float3 operator+(Float3 a, Float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] Float3 operator-(Float3 a, Float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] Float3 operator*(Float3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] float dot(Float3 a, Float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] Float3 cross(Float3 a, Float3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] Float3 normalize(Float3 a) {
    const float length = std::sqrt(dot(a, a));
    return length > 1e-20F ? a * (1.0F / length) : Float3{0.0F, 1.0F, 0.0F};
}

[[nodiscard]] float halfToFloat(std::uint16_t bits) {
    const std::uint32_t sign = (bits & 0x8000U) << 16U;
    const std::uint32_t exponent = (bits >> 10U) & 0x1FU;
    const std::uint32_t mantissa = bits & 0x3FFU;
    if (exponent == 0U) {
        const float value = static_cast<float>(mantissa) * (1.0F / 16777216.0F);
        return sign != 0U ? -value : value;
    }
    std::uint32_t result = sign;
    if (exponent == 31U) {
        result |= 0x7F800000U | (mantissa << 13U);
    } else {
        result |= ((exponent + 112U) << 23U) | (mantissa << 13U);
    }
    float value{};
    std::memcpy(&value, &result, sizeof(value));
    return value;
}

[[nodiscard]] float srgbToLinear(float value) {
    return value <= 0.04045F ? value / 12.92F : std::pow((value + 0.055F) / 1.055F, 2.4F);
}

[[nodiscard]] float linearToSrgb(float value) {
    value = std::clamp(value, 0.0F, 1.0F);
    return value <= 0.0031308F ? value * 12.92F : 1.055F * std::pow(value, 1.0F / 2.4F) - 0.055F;
}

[[nodiscard]] std::byte toByte(float value) {
    return static_cast<std::byte>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
}

// Mesh space is glTF's, Y up. The octahedral map's pole is +Y, so upright meshes seen from the
// side or above fill its centre and views from below fold into its corners.
[[nodiscard]] Float3 octahedralDirection(float u, float v) {
    float x = u * 2.0F - 1.0F;
    float z = v * 2.0F - 1.0F;
    const float y = 1.0F - std::abs(x) - std::abs(z);
    if (y < 0.0F) {
        const float foldedX = (1.0F - std::abs(z)) * (x >= 0.0F ? 1.0F : -1.0F);
        const float foldedZ = (1.0F - std::abs(x)) * (z >= 0.0F ? 1.0F : -1.0F);
        x = foldedX;
        z = foldedZ;
    }
    return normalize({x, y, z});
}

[[nodiscard]] std::array<float, 2> octahedralEncode(Float3 n) {
    const float sum = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    float x = n.x / sum;
    float z = n.z / sum;
    if (n.y < 0.0F) {
        const float foldedX = (1.0F - std::abs(z)) * (x >= 0.0F ? 1.0F : -1.0F);
        const float foldedZ = (1.0F - std::abs(x)) * (z >= 0.0F ? 1.0F : -1.0F);
        x = foldedX;
        z = foldedZ;
    }
    return {x * 0.5F + 0.5F, z * 0.5F + 0.5F};
}

struct Basis {
    Float3 right;
    Float3 up;
};

// Looking along -direction: right to the right, up upwards in the tile.
[[nodiscard]] Basis impostorBasis(Float3 direction) {
    const Float3 reference = std::abs(direction.y) < 0.999F ? Float3{0.0F, 1.0F, 0.0F} : Float3{0.0F, 0.0F, 1.0F};
    const Float3 right = normalize(cross(reference, direction));
    return {right, cross(direction, right)};
}

struct Vertex {
    Float3 position;
    Float3 normal;
    float u{};
    float v{};
};

[[nodiscard]] Vertex decodeVertex(const ImpostorSource& source, const PackedVertex& packed) {
    Vertex vertex;
    vertex.position = {source.positionMinimum[0] + static_cast<float>(packed.position[0]) / 65535.0F * source.positionExtent[0],
                       source.positionMinimum[1] + static_cast<float>(packed.position[1]) / 65535.0F * source.positionExtent[1],
                       source.positionMinimum[2] + static_cast<float>(packed.position[2]) / 65535.0F * source.positionExtent[2]};
    vertex.normal = normalize({static_cast<float>(packed.normal[0]) / 32767.0F, static_cast<float>(packed.normal[1]) / 32767.0F,
                               static_cast<float>(packed.normal[2]) / 32767.0F});
    vertex.u = halfToFloat(packed.texcoord[0]);
    vertex.v = halfToFloat(packed.texcoord[1]);
    return vertex;
}

struct Sample {
    float depth{-std::numeric_limits<float>::infinity()};
    float red{};
    float green{};
    float blue{};
    Float3 normal;
    float roughness{};
};

[[nodiscard]] std::array<float, 4> sampleTexture(const DecodedImage& image, float u, float v) {
    u -= std::floor(u);
    v -= std::floor(v);
    const auto x = std::min(static_cast<std::uint32_t>(u * static_cast<float>(image.width)), image.width - 1U);
    const auto y = std::min(static_cast<std::uint32_t>(v * static_cast<float>(image.height)), image.height - 1U);
    const std::size_t offset = (static_cast<std::size_t>(y) * image.width + x) * 4U;
    return {std::to_integer<std::uint8_t>(image.rgba8[offset]) / 255.0F,
            std::to_integer<std::uint8_t>(image.rgba8[offset + 1U]) / 255.0F,
            std::to_integer<std::uint8_t>(image.rgba8[offset + 2U]) / 255.0F,
            std::to_integer<std::uint8_t>(image.rgba8[offset + 3U]) / 255.0F};
}

constexpr std::uint32_t kSupersample = 2U;

} // namespace

DecodedImage reduceImage(const DecodedImage& image, std::uint32_t maximumSize) {
    DecodedImage current = image;
    while (current.width > maximumSize || current.height > maximumSize) {
        DecodedImage next;
        next.width = std::max(1U, current.width / 2U);
        next.height = std::max(1U, current.height / 2U);
        next.rgba8.resize(static_cast<std::size_t>(next.width) * next.height * 4U);
        for (std::uint32_t y = 0; y < next.height; ++y) {
            for (std::uint32_t x = 0; x < next.width; ++x) {
                for (std::uint32_t channel = 0; channel < 4U; ++channel) {
                    std::uint32_t sum = 0;
                    for (std::uint32_t dy = 0; dy < 2U; ++dy) {
                        for (std::uint32_t dx = 0; dx < 2U; ++dx) {
                            const std::uint32_t sx = std::min(x * 2U + dx, current.width - 1U);
                            const std::uint32_t sy = std::min(y * 2U + dy, current.height - 1U);
                            sum += std::to_integer<std::uint32_t>(
                                current.rgba8[(static_cast<std::size_t>(sy) * current.width + sx) * 4U + channel]);
                        }
                    }
                    next.rgba8[(static_cast<std::size_t>(y) * next.width + x) * 4U + channel] =
                        static_cast<std::byte>((sum + 2U) / 4U);
                }
            }
        }
        current = std::move(next);
    }
    return current;
}

ImpostorBake bakeImpostor(std::span<const ImpostorSource> sources, std::uint32_t grid, std::uint32_t tile) {
    ImpostorBake bake;
    bake.grid = grid;
    bake.tile = tile;
    Float3 minimum{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                   std::numeric_limits<float>::max()};
    Float3 maximum{-minimum.x, -minimum.y, -minimum.z};
    std::vector<std::vector<Vertex>> decoded(sources.size());
    for (std::size_t index = 0; index < sources.size(); ++index) {
        decoded[index].reserve(sources[index].vertices.size());
        for (const PackedVertex& packed : sources[index].vertices) {
            const Vertex vertex = decodeVertex(sources[index], packed);
            minimum = {std::min(minimum.x, vertex.position.x), std::min(minimum.y, vertex.position.y),
                       std::min(minimum.z, vertex.position.z)};
            maximum = {std::max(maximum.x, vertex.position.x), std::max(maximum.y, vertex.position.y),
                       std::max(maximum.z, vertex.position.z)};
            decoded[index].push_back(vertex);
        }
    }
    const Float3 center = (minimum + maximum) * 0.5F;
    const float radius = std::max(std::sqrt(dot(maximum - minimum, maximum - minimum)) * 0.5F, 1e-4F);
    bake.center = {center.x, center.y, center.z};
    bake.radius = radius;

    const std::uint32_t atlas = grid * tile;
    bake.albedo.width = bake.albedo.height = atlas;
    bake.data.width = bake.data.height = atlas;
    bake.albedo.rgba8.assign(static_cast<std::size_t>(atlas) * atlas * 4U, std::byte{0});
    bake.data.rgba8.assign(static_cast<std::size_t>(atlas) * atlas * 4U, std::byte{0});

    const std::uint32_t size = tile * kSupersample;
    std::vector<Sample> samples(static_cast<std::size_t>(size) * size);
    for (std::uint32_t cellY = 0; cellY < grid; ++cellY) {
        for (std::uint32_t cellX = 0; cellX < grid; ++cellX) {
            const Float3 direction = octahedralDirection((static_cast<float>(cellX) + 0.5F) / static_cast<float>(grid),
                                                         (static_cast<float>(cellY) + 0.5F) / static_cast<float>(grid));
            const Basis basis = impostorBasis(direction);
            std::fill(samples.begin(), samples.end(), Sample{});
            const float scale = static_cast<float>(size) * 0.5F;
            for (std::size_t sourceIndex = 0; sourceIndex < sources.size(); ++sourceIndex) {
                const ImpostorSource& source = sources[sourceIndex];
                const std::vector<Vertex>& vertices = decoded[sourceIndex];
                for (std::size_t corner = 0; corner + 2U < source.indices.size(); corner += 3U) {
                    std::array<const Vertex*, 3> triangle{};
                    std::array<float, 3> sx{};
                    std::array<float, 3> sy{};
                    std::array<float, 3> sz{};
                    bool valid = true;
                    for (std::size_t k = 0; k < 3U; ++k) {
                        const std::uint32_t vertexIndex = source.indices[corner + k];
                        if (vertexIndex >= vertices.size()) {
                            valid = false;
                            break;
                        }
                        triangle[k] = &vertices[vertexIndex];
                        const Float3 offset = triangle[k]->position - center;
                        sx[k] = (dot(offset, basis.right) / radius + 1.0F) * scale;
                        sy[k] = (1.0F - dot(offset, basis.up) / radius) * scale;
                        sz[k] = dot(offset, direction) / radius;
                    }
                    if (!valid) {
                        continue;
                    }
                    const float area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0]);
                    if (std::abs(area) < 1e-12F) {
                        continue;
                    }
                    const auto x0 = static_cast<std::int32_t>(std::max(0.0F, std::floor(std::min({sx[0], sx[1], sx[2]}))));
                    const auto x1 = static_cast<std::int32_t>(
                        std::min(static_cast<float>(size - 1U), std::ceil(std::max({sx[0], sx[1], sx[2]}))));
                    const auto y0 = static_cast<std::int32_t>(std::max(0.0F, std::floor(std::min({sy[0], sy[1], sy[2]}))));
                    const auto y1 = static_cast<std::int32_t>(
                        std::min(static_cast<float>(size - 1U), std::ceil(std::max({sy[0], sy[1], sy[2]}))));
                    const float inverseArea = 1.0F / area;
                    for (std::int32_t y = y0; y <= y1; ++y) {
                        const float py = static_cast<float>(y) + 0.5F;
                        for (std::int32_t x = x0; x <= x1; ++x) {
                            const float px = static_cast<float>(x) + 0.5F;
                            const float w0 = ((sx[1] - px) * (sy[2] - py) - (sx[2] - px) * (sy[1] - py)) * inverseArea;
                            const float w1 = ((sx[2] - px) * (sy[0] - py) - (sx[0] - px) * (sy[2] - py)) * inverseArea;
                            const float w2 = 1.0F - w0 - w1;
                            if (w0 < 0.0F || w1 < 0.0F || w2 < 0.0F) {
                                continue;
                            }
                            const float depth = w0 * sz[0] + w1 * sz[1] + w2 * sz[2];
                            Sample& sample = samples[static_cast<std::size_t>(y) * size + static_cast<std::size_t>(x)];
                            if (depth <= sample.depth) {
                                continue;
                            }
                            std::array<float, 4> color = source.baseColor;
                            if (source.texture != nullptr && !source.texture->rgba8.empty()) {
                                const float u = w0 * triangle[0]->u + w1 * triangle[1]->u + w2 * triangle[2]->u;
                                const float v = w0 * triangle[0]->v + w1 * triangle[1]->v + w2 * triangle[2]->v;
                                const std::array<float, 4> texel = sampleTexture(*source.texture, u, v);
                                color = {color[0] * srgbToLinear(texel[0]), color[1] * srgbToLinear(texel[1]),
                                         color[2] * srgbToLinear(texel[2]), color[3] * texel[3]};
                            }
                            if (source.alphaTest && color[3] < source.alphaCutoff) {
                                continue;
                            }
                            Float3 normal = normalize(triangle[0]->normal * w0 + triangle[1]->normal * w1 +
                                                      triangle[2]->normal * w2);
                            if (dot(normal, direction) < 0.0F && source.doubleSided) {
                                normal = normal * -1.0F;
                            }
                            sample = Sample{depth, color[0], color[1], color[2], normal, source.roughness};
                        }
                    }
                }
            }

            // Resolve the supersamples into the tile: coverage in alpha, the covered samples'
            // average elsewhere.
            const std::size_t texels = static_cast<std::size_t>(tile) * tile;
            std::vector<std::byte> albedo(texels * 4U, std::byte{0});
            std::vector<std::byte> data(texels * 4U, std::byte{0});
            std::vector<bool> filled(texels);
            for (std::uint32_t y = 0; y < tile; ++y) {
                for (std::uint32_t x = 0; x < tile; ++x) {
                    float covered = 0.0F;
                    float red = 0.0F;
                    float green = 0.0F;
                    float blue = 0.0F;
                    float depth = 0.0F;
                    float roughness = 0.0F;
                    Float3 normal;
                    for (std::uint32_t dy = 0; dy < kSupersample; ++dy) {
                        for (std::uint32_t dx = 0; dx < kSupersample; ++dx) {
                            const Sample& sample =
                                samples[static_cast<std::size_t>(y * kSupersample + dy) * size + x * kSupersample + dx];
                            if (!std::isfinite(sample.depth)) {
                                continue;
                            }
                            covered += 1.0F;
                            red += sample.red;
                            green += sample.green;
                            blue += sample.blue;
                            depth += sample.depth;
                            roughness += sample.roughness;
                            normal = normal + sample.normal;
                        }
                    }
                    if (covered == 0.0F) {
                        continue;
                    }
                    const std::size_t texel = (static_cast<std::size_t>(y) * tile + x) * 4U;
                    const float inverse = 1.0F / covered;
                    albedo[texel + 0U] = toByte(linearToSrgb(red * inverse));
                    albedo[texel + 1U] = toByte(linearToSrgb(green * inverse));
                    albedo[texel + 2U] = toByte(linearToSrgb(blue * inverse));
                    albedo[texel + 3U] = toByte(covered / static_cast<float>(kSupersample * kSupersample));
                    const std::array<float, 2> encoded = octahedralEncode(normalize(normal));
                    data[texel + 0U] = toByte(encoded[0]);
                    data[texel + 1U] = toByte(encoded[1]);
                    data[texel + 2U] = toByte(depth * inverse * 0.5F + 0.5F);
                    data[texel + 3U] = toByte(roughness * inverse);
                    filled[static_cast<std::size_t>(y) * tile + x] = true;
                }
            }

            // Spread colour and data into the empty texels around the silhouette (alpha stays
            // zero), so bilinear filtering and mips do not pull in black.
            for (std::uint32_t pass = 0; pass < 4U; ++pass) {
                std::vector<bool> next = filled;
                std::vector<std::byte> nextAlbedo = albedo;
                std::vector<std::byte> nextData = data;
                for (std::uint32_t y = 0; y < tile; ++y) {
                    for (std::uint32_t x = 0; x < tile; ++x) {
                        if (filled[static_cast<std::size_t>(y) * tile + x]) {
                            continue;
                        }
                        std::array<std::uint32_t, 8> sum{};
                        std::uint32_t count = 0;
                        for (std::int32_t dy = -1; dy <= 1; ++dy) {
                            for (std::int32_t dx = -1; dx <= 1; ++dx) {
                                const std::int32_t nx = static_cast<std::int32_t>(x) + dx;
                                const std::int32_t ny = static_cast<std::int32_t>(y) + dy;
                                if (nx < 0 || ny < 0 || nx >= static_cast<std::int32_t>(tile) ||
                                    ny >= static_cast<std::int32_t>(tile) ||
                                    !filled[static_cast<std::size_t>(ny) * tile + static_cast<std::size_t>(nx)]) {
                                    continue;
                                }
                                const std::size_t texel =
                                    (static_cast<std::size_t>(ny) * tile + static_cast<std::size_t>(nx)) * 4U;
                                for (std::uint32_t channel = 0; channel < 4U; ++channel) {
                                    sum[channel] += std::to_integer<std::uint32_t>(albedo[texel + channel]);
                                    sum[4U + channel] += std::to_integer<std::uint32_t>(data[texel + channel]);
                                }
                                ++count;
                            }
                        }
                        if (count == 0U) {
                            continue;
                        }
                        const std::size_t texel = (static_cast<std::size_t>(y) * tile + x) * 4U;
                        for (std::uint32_t channel = 0; channel < 3U; ++channel) {
                            nextAlbedo[texel + channel] = static_cast<std::byte>(sum[channel] / count);
                        }
                        for (std::uint32_t channel = 0; channel < 4U; ++channel) {
                            nextData[texel + channel] = static_cast<std::byte>(sum[4U + channel] / count);
                        }
                        next[static_cast<std::size_t>(y) * tile + x] = true;
                    }
                }
                filled = std::move(next);
                albedo = std::move(nextAlbedo);
                data = std::move(nextData);
            }
            for (std::uint32_t y = 0; y < tile; ++y) {
                const std::size_t destination = (static_cast<std::size_t>(cellY * tile + y) * atlas + cellX * tile) * 4U;
                std::memcpy(bake.albedo.rgba8.data() + destination, albedo.data() + static_cast<std::size_t>(y) * tile * 4U,
                            static_cast<std::size_t>(tile) * 4U);
                std::memcpy(bake.data.rgba8.data() + destination, data.data() + static_cast<std::size_t>(y) * tile * 4U,
                            static_cast<std::size_t>(tile) * 4U);
            }
        }
    }
    return bake;
}

} // namespace arsenal::assets
