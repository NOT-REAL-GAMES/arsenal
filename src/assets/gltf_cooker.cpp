#include "arsenal/gltf_cooker.hpp"

#include "arsenal/cooked_scene.hpp"
#include "assets/impostor_baker.hpp"
#include "assets/texture_cooker.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wshadow"
#endif
#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include <meshoptimizer.h>
#include <mikktspace.h>

namespace arsenal::assets {
namespace {

constexpr std::string_view kCookerIdentity =
    "arsenal-cooker-v10-impostors|fastgltf-0d1b67a|meshoptimizer-1.1|mikktspace-3e895b4|"
    "bc7enc-b943862-direct-p16|texture-bc-pages-v2|rt-pages-v1|gltf-y-up-to-z-up-v2";

[[nodiscard]] std::uint32_t resolveWorkerCount(std::uint32_t requested) {
    if (requested != 0) {
        return requested;
    }
    const std::uint32_t hardware = std::thread::hardware_concurrency();
    const std::uint32_t available = hardware > 2U ? hardware - 2U : 2U;
    return std::clamp(available, 2U, 8U);
}

struct Vec2 {
    float x{};
    float y{};
};

struct Vec3 {
    float x{};
    float y{};
    float z{};
};

struct Vec4 {
    float x{};
    float y{};
    float z{};
    float w{1.0F};
};

struct GeometryData {
    std::vector<CookedPrimitive> primitives;
    std::vector<CookedLod> lods;
    std::vector<PackedVertex> vertices;
    std::vector<std::uint32_t> indices;
    std::vector<CookedMeshlet> meshlets;
    std::vector<std::uint32_t> meshletVertices;
    std::vector<std::uint8_t> meshletTriangles;
    std::uint64_t triangleCount{};
};

struct MikkData {
    std::span<const Vec3> positions;
    std::span<const Vec3> normals;
    std::span<const Vec2> texcoords;
    std::span<const std::uint32_t> indices;
    std::span<Vec4> cornerTangents;
};

[[nodiscard]] MikkData& mikkData(const SMikkTSpaceContext* context) {
    return *static_cast<MikkData*>(context->m_pUserData);
}

[[nodiscard]] std::size_t mikkCorner(int face, int vertex) {
    return static_cast<std::size_t>(face) * 3 + static_cast<std::size_t>(vertex);
}

int mikkFaceCount(const SMikkTSpaceContext* context) {
    return static_cast<int>(mikkData(context).indices.size() / 3);
}

int mikkVerticesPerFace(const SMikkTSpaceContext*, int) {
    return 3;
}

void mikkPosition(const SMikkTSpaceContext* context, float output[], int face, int vertex) {
    const MikkData& data = mikkData(context);
    const Vec3& value = data.positions[data.indices[mikkCorner(face, vertex)]];
    output[0] = value.x;
    output[1] = value.y;
    output[2] = value.z;
}

void mikkNormal(const SMikkTSpaceContext* context, float output[], int face, int vertex) {
    const MikkData& data = mikkData(context);
    const Vec3& value = data.normals[data.indices[mikkCorner(face, vertex)]];
    output[0] = value.x;
    output[1] = value.y;
    output[2] = value.z;
}

void mikkTexcoord(const SMikkTSpaceContext* context, float output[], int face, int vertex) {
    const MikkData& data = mikkData(context);
    const Vec2& value = data.texcoords[data.indices[mikkCorner(face, vertex)]];
    output[0] = value.x;
    output[1] = value.y;
}

void mikkSetTangent(const SMikkTSpaceContext* context, const float tangent[], float sign, int face,
                    int vertex) {
    mikkData(context).cornerTangents[mikkCorner(face, vertex)] = {tangent[0], tangent[1], tangent[2], sign};
}

[[nodiscard]] std::expected<std::vector<Vec4>, std::string>
generateMikkTangents(std::span<const Vec3> positions, std::span<const Vec3> normals,
                     std::span<const Vec2> texcoords, std::span<const std::uint32_t> indices) {
    if (indices.size() / 3 > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return std::unexpected("primitive has too many faces for MikkTSpace");
    }
    std::vector<Vec4> tangents(indices.size());
    MikkData data{positions, normals, texcoords, indices, tangents};
    SMikkTSpaceInterface interface{};
    interface.m_getNumFaces = mikkFaceCount;
    interface.m_getNumVerticesOfFace = mikkVerticesPerFace;
    interface.m_getPosition = mikkPosition;
    interface.m_getNormal = mikkNormal;
    interface.m_getTexCoord = mikkTexcoord;
    interface.m_setTSpaceBasic = mikkSetTangent;
    SMikkTSpaceContext context{&interface, &data};
    if (genTangSpaceDefault(&context) == 0) {
        return std::unexpected("MikkTSpace tangent generation failed");
    }
    return tangents;
}

[[nodiscard]] Vec3 operator+(Vec3 left, const Vec3& right) {
    left.x += right.x;
    left.y += right.y;
    left.z += right.z;
    return left;
}

Vec3& operator+=(Vec3& left, const Vec3& right) {
    left = left + right;
    return left;
}

[[nodiscard]] Vec3 operator-(const Vec3& left, const Vec3& right) {
    return {left.x - right.x, left.y - right.y, left.z - right.z};
}

[[nodiscard]] Vec3 operator*(const Vec3& value, float scale) {
    return {value.x * scale, value.y * scale, value.z * scale};
}

[[nodiscard]] float dot(const Vec3& left, const Vec3& right) {
    return left.x * right.x + left.y * right.y + left.z * right.z;
}

[[nodiscard]] Vec3 cross(const Vec3& left, const Vec3& right) {
    return {left.y * right.z - left.z * right.y, left.z * right.x - left.x * right.z,
            left.x * right.y - left.y * right.x};
}

[[nodiscard]] Vec3 normalized(const Vec3& value, const Vec3& fallback = {0.0F, 1.0F, 0.0F}) {
    const float lengthSquared = dot(value, value);
    if (!(lengthSquared > 1.0e-20F) || !std::isfinite(lengthSquared)) {
        return fallback;
    }
    return value * (1.0F / std::sqrt(lengthSquared));
}

[[nodiscard]] Vec3 fallbackTangent(const Vec3& normal) {
    const Vec3 axis = std::abs(normal.z) < 0.999F ? Vec3{0.0F, 0.0F, 1.0F} : Vec3{0.0F, 1.0F, 0.0F};
    return normalized(cross(axis, normal), {1.0F, 0.0F, 0.0F});
}

[[nodiscard]] std::expected<std::vector<std::byte>, std::string> readFile(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return std::unexpected("unable to open " + path.string());
    }
    const std::streampos end = stream.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) > std::numeric_limits<std::size_t>::max()) {
        return std::unexpected("input file is too large: " + path.string());
    }
    std::vector<std::byte> bytes(static_cast<std::size_t>(end));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!stream) {
        return std::unexpected("unable to read " + path.string());
    }
    return bytes;
}

template <typename Range> void appendBytes(std::vector<std::byte>& destination, const Range& bytes) {
    const auto source = std::as_bytes(std::span{bytes.data(), bytes.size()});
    destination.insert(destination.end(), source.begin(), source.end());
}

void appendDataSource(std::vector<std::byte>& destination, const fastgltf::DataSource& source) {
    std::visit(
        [&](const auto& value) {
            using Source = std::remove_cvref_t<decltype(value)>;
            if constexpr (std::is_same_v<Source, fastgltf::sources::Array> ||
                          std::is_same_v<Source, fastgltf::sources::Vector>) {
                appendBytes(destination, value.bytes);
            } else if constexpr (std::is_same_v<Source, fastgltf::sources::ByteView>) {
                destination.insert(destination.end(), value.bytes.begin(), value.bytes.end());
            }
        },
        source);
}

[[nodiscard]] Digest buildSourceHash(std::span<const std::byte> source, const fastgltf::Asset& asset,
                                     const CookOptions& options) {
    std::vector<std::byte> bytes(source.begin(), source.end());
    for (const fastgltf::Buffer& buffer : asset.buffers) {
        appendDataSource(bytes, buffer.data);
    }
    for (const fastgltf::Image& image : asset.images) {
        appendDataSource(bytes, image.data);
    }
    const auto identity = std::as_bytes(std::span{kCookerIdentity.data(), kCookerIdentity.size()});
    bytes.insert(bytes.end(), identity.begin(), identity.end());
    const std::array<std::uint32_t, 4> settings{options.maximumMeshletVertices, options.maximumMeshletTriangles,
                                                options.maximumLods, options.strictAlpha ? 1U : 0U};
    appendBytes(bytes, settings);
    return digest(bytes);
}

void generateNormals(std::span<const Vec3> positions, std::span<const std::uint32_t> indices,
                     std::span<Vec3> normals) {
    std::ranges::fill(normals, Vec3{});
    for (std::size_t index = 0; index < indices.size(); index += 3) {
        const std::uint32_t i0 = indices[index];
        const std::uint32_t i1 = indices[index + 1];
        const std::uint32_t i2 = indices[index + 2];
        const Vec3 face = cross(positions[i1] - positions[i0], positions[i2] - positions[i0]);
        normals[i0] += face;
        normals[i1] += face;
        normals[i2] += face;
    }
    for (Vec3& normal : normals) {
        normal = normalized(normal);
    }
}

void generateTangents(std::span<const Vec3> positions, std::span<const Vec3> normals,
                      std::span<const Vec2> texcoords, std::span<const std::uint32_t> indices,
                      std::span<Vec4> tangents) {
    std::vector<Vec3> tangentSums(positions.size());
    std::vector<Vec3> bitangentSums(positions.size());
    if (!texcoords.empty()) {
        for (std::size_t index = 0; index < indices.size(); index += 3) {
            const std::uint32_t i0 = indices[index];
            const std::uint32_t i1 = indices[index + 1];
            const std::uint32_t i2 = indices[index + 2];
            const Vec3 edge1 = positions[i1] - positions[i0];
            const Vec3 edge2 = positions[i2] - positions[i0];
            const Vec2 uv1{texcoords[i1].x - texcoords[i0].x, texcoords[i1].y - texcoords[i0].y};
            const Vec2 uv2{texcoords[i2].x - texcoords[i0].x, texcoords[i2].y - texcoords[i0].y};
            const float determinant = uv1.x * uv2.y - uv1.y * uv2.x;
            if (std::abs(determinant) <= 1.0e-20F) {
                continue;
            }
            const float reciprocal = 1.0F / determinant;
            const Vec3 tangent = (edge1 * uv2.y - edge2 * uv1.y) * reciprocal;
            const Vec3 bitangent = (edge2 * uv1.x - edge1 * uv2.x) * reciprocal;
            tangentSums[i0] += tangent;
            tangentSums[i1] += tangent;
            tangentSums[i2] += tangent;
            bitangentSums[i0] += bitangent;
            bitangentSums[i1] += bitangent;
            bitangentSums[i2] += bitangent;
        }
    }
    for (std::size_t index = 0; index < positions.size(); ++index) {
        const Vec3 normal = normalized(normals[index]);
        const Vec3 tangent = normalized(tangentSums[index] - normal * dot(normal, tangentSums[index]),
                                        fallbackTangent(normal));
        const float handedness = dot(cross(normal, tangent), bitangentSums[index]) < 0.0F ? -1.0F : 1.0F;
        tangents[index] = {tangent.x, tangent.y, tangent.z, handedness};
    }
}

[[nodiscard]] std::int16_t packSnorm(float value) {
    return static_cast<std::int16_t>(
        std::lround(std::clamp(value, -1.0F, 1.0F) * static_cast<float>(std::int16_t{32767})));
}

[[nodiscard]] std::uint16_t packPosition(float value, float minimum, float extent) {
    if (!(extent > 0.0F)) {
        return 0;
    }
    const float normalizedValue = std::clamp((value - minimum) / extent, 0.0F, 1.0F);
    return static_cast<std::uint16_t>(std::lround(normalizedValue * 65535.0F));
}

void addFlag(CookedPrimitiveFlags& flags, CookedPrimitiveFlags flag) {
    flags = static_cast<CookedPrimitiveFlags>(static_cast<std::uint32_t>(flags) |
                                              static_cast<std::uint32_t>(flag));
}

void addFlag(CookedMaterialFlags& flags, CookedMaterialFlags flag) {
    flags = static_cast<CookedMaterialFlags>(static_cast<std::uint32_t>(flags) |
                                             static_cast<std::uint32_t>(flag));
}

[[nodiscard]] std::expected<void, std::string>
appendMeshlets(GeometryData& geometry, std::span<const Vec3> positions,
               std::span<const std::uint32_t> indices, CookedLod& lod, std::uint32_t primitiveIndex,
               std::uint32_t lodLevel, const CookOptions& options) {
    const std::size_t maximumMeshlets = meshopt_buildMeshletsBound(
        indices.size(), options.maximumMeshletVertices, options.maximumMeshletTriangles);
    std::vector<meshopt_Meshlet> meshlets(maximumMeshlets);
    std::vector<std::uint32_t> vertices(indices.size());
    std::vector<std::uint8_t> triangles(indices.size());
    const std::size_t meshletCount =
        meshopt_buildMeshlets(meshlets.data(), vertices.data(), triangles.data(), indices.data(),
                              indices.size(), &positions.front().x, positions.size(), sizeof(Vec3),
                              options.maximumMeshletVertices, options.maximumMeshletTriangles, 0.5F);
    meshlets.resize(meshletCount);

    if (meshletCount > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected("primitive produces too many meshlets");
    }
    lod.meshletOffset = geometry.meshlets.size();
    lod.meshletCount = static_cast<std::uint32_t>(meshletCount);
    if (meshlets.empty()) {
        return {};
    }

    const meshopt_Meshlet& last = meshlets.back();
    vertices.resize(static_cast<std::size_t>(last.vertex_offset) + last.vertex_count);
    const std::size_t usedTriangleBytes =
        static_cast<std::size_t>(last.triangle_offset) + ((last.triangle_count * 3U + 3U) & ~3U);
    triangles.resize(usedTriangleBytes);
    const std::uint64_t globalVertexBase = geometry.meshletVertices.size();
    const std::uint64_t globalTriangleBase = geometry.meshletTriangles.size();

    for (const meshopt_Meshlet& meshlet : meshlets) {
        meshopt_optimizeMeshlet(vertices.data() + meshlet.vertex_offset,
                                triangles.data() + meshlet.triangle_offset, meshlet.triangle_count,
                                meshlet.vertex_count);
        const meshopt_Bounds bounds = meshopt_computeMeshletBounds(
            vertices.data() + meshlet.vertex_offset, triangles.data() + meshlet.triangle_offset,
            meshlet.triangle_count, &positions.front().x, positions.size(), sizeof(Vec3));

        CookedMeshlet cooked;
        cooked.vertexOffset = globalVertexBase + meshlet.vertex_offset;
        cooked.triangleOffset = globalTriangleBase + meshlet.triangle_offset;
        cooked.vertexCount = meshlet.vertex_count;
        cooked.triangleCount = meshlet.triangle_count;
        cooked.primitiveIndex = primitiveIndex;
        cooked.lodLevel = lodLevel;
        std::ranges::copy(bounds.center, cooked.center.begin());
        cooked.radius = bounds.radius;
        std::ranges::copy(bounds.cone_apex, cooked.coneApex.begin());
        std::ranges::copy(bounds.cone_axis, cooked.coneAxis.begin());
        cooked.coneCutoff = bounds.cone_cutoff;
        std::ranges::copy(bounds.cone_axis_s8, cooked.packedConeAxis.begin());
        cooked.packedConeCutoff = bounds.cone_cutoff_s8;
        geometry.meshlets.push_back(cooked);
    }
    geometry.meshletVertices.insert(geometry.meshletVertices.end(), vertices.begin(), vertices.end());
    geometry.meshletTriangles.insert(geometry.meshletTriangles.end(), triangles.begin(), triangles.end());
    return {};
}

[[nodiscard]] std::expected<void, std::string> appendLod(GeometryData& geometry,
                                                         std::span<const Vec3> positions,
                                                         std::vector<std::uint32_t> indices,
                                                         float geometricError, std::uint32_t primitiveIndex,
                                                         std::uint32_t lodLevel, const CookOptions& options) {
    meshopt_optimizeVertexCache(indices.data(), indices.data(), indices.size(), positions.size());
    meshopt_optimizeOverdraw(indices.data(), indices.data(), indices.size(), &positions.front().x,
                             positions.size(), sizeof(Vec3), 1.05F);

    CookedLod lod;
    lod.indexOffset = geometry.indices.size();
    lod.indexCount = indices.size();
    lod.geometricError = geometricError;
    if (auto result = appendMeshlets(geometry, positions, indices, lod, primitiveIndex, lodLevel, options);
        !result) {
        return result;
    }
    geometry.indices.insert(geometry.indices.end(), indices.begin(), indices.end());
    geometry.lods.push_back(lod);
    return {};
}

[[nodiscard]] std::expected<void, std::string>
appendPrimitive(GeometryData& geometry, const fastgltf::Asset& asset, const fastgltf::Primitive& source,
                const CookOptions& options, std::size_t meshIndex, std::size_t primitiveIndex) {
    const std::string label =
        "mesh " + std::to_string(meshIndex) + " primitive " + std::to_string(primitiveIndex);
    if (source.type != fastgltf::PrimitiveType::Triangles) {
        return std::unexpected(label + " is not a triangle-list primitive");
    }
    const auto positionAttribute = source.findAttribute("POSITION");
    if (positionAttribute == source.attributes.end()) {
        return std::unexpected(label + " has no POSITION attribute");
    }
    if (!source.indicesAccessor) {
        return std::unexpected(label + " has no generated index accessor");
    }

    const fastgltf::Accessor& positionAccessor = asset.accessors[positionAttribute->accessorIndex];
    if (positionAccessor.count == 0 || positionAccessor.count > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected(label + " has an unsupported vertex count");
    }
    std::vector<Vec3> positions(positionAccessor.count);
    fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
        asset, positionAccessor, [&](const fastgltf::math::fvec3 value, std::size_t index) {
            positions[index] = {value.x(), value.y(), value.z()};
        });
    if (!std::ranges::all_of(positions, [](const Vec3& value) {
            return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
        })) {
        return std::unexpected(label + " contains non-finite positions");
    }

    const fastgltf::Accessor& indexAccessor = asset.accessors[*source.indicesAccessor];
    if (indexAccessor.count == 0 || indexAccessor.count % 3 != 0) {
        return std::unexpected(label + " has an invalid triangle index count");
    }
    std::vector<std::uint32_t> indices(indexAccessor.count);
    fastgltf::copyFromAccessor<std::uint32_t>(asset, indexAccessor, indices.data());
    if (!std::ranges::all_of(indices, [&](std::uint32_t index) { return index < positions.size(); })) {
        return std::unexpected(label + " contains an out-of-range index");
    }

    if (geometry.primitives.size() > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected("scene produces too many primitives");
    }
    const std::uint32_t cookedPrimitiveIndex = static_cast<std::uint32_t>(geometry.primitives.size());
    CookedPrimitive primitive;
    primitive.meshIndex = static_cast<std::uint32_t>(meshIndex);
    primitive.vertexOffset = geometry.vertices.size();
    primitive.vertexCount = positions.size();
    primitive.lodOffset = geometry.lods.size();
    if (source.materialIndex) {
        if (*source.materialIndex > std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected(label + " material index is too large");
        }
        primitive.materialIndex = static_cast<std::uint32_t>(*source.materialIndex);
    }
    if (!source.targets.empty()) {
        addFlag(primitive.flags, CookedPrimitiveFlags::HasMorphTargets);
    }

    std::vector<Vec3> normals(positions.size());
    if (const auto attribute = source.findAttribute("NORMAL"); attribute != source.attributes.end()) {
        const fastgltf::Accessor& accessor = asset.accessors[attribute->accessorIndex];
        if (accessor.count != positions.size()) {
            return std::unexpected(label + " NORMAL count does not match POSITION count");
        }
        fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
            asset, accessor, [&](const fastgltf::math::fvec3 value, std::size_t index) {
                normals[index] = normalized({value.x(), value.y(), value.z()});
            });
    } else {
        generateNormals(positions, indices, normals);
        addFlag(primitive.flags, CookedPrimitiveFlags::GeneratedNormals);
    }

    std::vector<Vec2> texcoords;
    if (const auto attribute = source.findAttribute("TEXCOORD_0"); attribute != source.attributes.end()) {
        const fastgltf::Accessor& accessor = asset.accessors[attribute->accessorIndex];
        if (accessor.count != positions.size()) {
            return std::unexpected(label + " TEXCOORD_0 count does not match POSITION count");
        }
        texcoords.resize(positions.size());
        fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec2>(
            asset, accessor, [&](const fastgltf::math::fvec2 value, std::size_t index) {
                texcoords[index] = {value.x(), value.y()};
            });
        addFlag(primitive.flags, CookedPrimitiveFlags::HasTexcoords);
    }

    std::vector<Vec2> texcoords1;
    if (const auto attribute = source.findAttribute("TEXCOORD_1"); attribute != source.attributes.end()) {
        const fastgltf::Accessor& accessor = asset.accessors[attribute->accessorIndex];
        if (accessor.count != positions.size()) {
            return std::unexpected(label + " TEXCOORD_1 count does not match POSITION count");
        }
        texcoords1.resize(positions.size());
        fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec2>(
            asset, accessor, [&](const fastgltf::math::fvec2 value, std::size_t index) {
                texcoords1[index] = {value.x(), value.y()};
            });
        addFlag(primitive.flags, CookedPrimitiveFlags::HasTexcoords1);
    }

    std::vector<Vec4> tangents(positions.size());
    if (const auto attribute = source.findAttribute("TANGENT"); attribute != source.attributes.end()) {
        const fastgltf::Accessor& accessor = asset.accessors[attribute->accessorIndex];
        if (accessor.count != positions.size()) {
            return std::unexpected(label + " TANGENT count does not match POSITION count");
        }
        fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec4>(
            asset, accessor, [&](const fastgltf::math::fvec4 value, std::size_t index) {
                const Vec3 tangent =
                    normalized({value.x(), value.y(), value.z()}, fallbackTangent(normals[index]));
                tangents[index] = {tangent.x, tangent.y, tangent.z, value.w() < 0.0F ? -1.0F : 1.0F};
            });
    } else if (!texcoords.empty()) {
        auto cornerTangents = generateMikkTangents(positions, normals, texcoords, indices);
        if (!cornerTangents) {
            return std::unexpected(label + ": " + cornerTangents.error());
        }
        std::vector<Vec3> expandedPositions;
        std::vector<Vec3> expandedNormals;
        std::vector<Vec2> expandedTexcoords;
        std::vector<Vec2> expandedTexcoords1;
        expandedPositions.reserve(indices.size());
        expandedNormals.reserve(indices.size());
        expandedTexcoords.reserve(indices.size());
        if (!texcoords1.empty()) {
            expandedTexcoords1.reserve(indices.size());
        }
        for (const std::uint32_t sourceIndex : indices) {
            expandedPositions.push_back(positions[sourceIndex]);
            expandedNormals.push_back(normals[sourceIndex]);
            expandedTexcoords.push_back(texcoords[sourceIndex]);
            if (!texcoords1.empty()) {
                expandedTexcoords1.push_back(texcoords1[sourceIndex]);
            }
        }
        positions = std::move(expandedPositions);
        normals = std::move(expandedNormals);
        texcoords = std::move(expandedTexcoords);
        texcoords1 = std::move(expandedTexcoords1);
        tangents = std::move(*cornerTangents);
        indices.resize(positions.size());
        std::iota(indices.begin(), indices.end(), 0U);
        addFlag(primitive.flags, CookedPrimitiveFlags::GeneratedTangents);
    } else {
        generateTangents(positions, normals, texcoords, indices, tangents);
        addFlag(primitive.flags, CookedPrimitiveFlags::GeneratedTangents);
    }

    primitive.vertexCount = positions.size();

    Vec3 minimum = positions.front();
    Vec3 maximum = positions.front();
    for (const Vec3& position : positions) {
        minimum.x = std::min(minimum.x, position.x);
        minimum.y = std::min(minimum.y, position.y);
        minimum.z = std::min(minimum.z, position.z);
        maximum.x = std::max(maximum.x, position.x);
        maximum.y = std::max(maximum.y, position.y);
        maximum.z = std::max(maximum.z, position.z);
    }
    const Vec3 extent = maximum - minimum;
    primitive.positionMinimum = {minimum.x, minimum.y, minimum.z};
    primitive.positionExtent = {extent.x, extent.y, extent.z};

    for (std::size_t index = 0; index < positions.size(); ++index) {
        PackedVertex vertex;
        vertex.position = {packPosition(positions[index].x, minimum.x, extent.x),
                           packPosition(positions[index].y, minimum.y, extent.y),
                           packPosition(positions[index].z, minimum.z, extent.z), 0};
        vertex.normal = {packSnorm(normals[index].x), packSnorm(normals[index].y),
                         packSnorm(normals[index].z), 0};
        vertex.tangent = {packSnorm(tangents[index].x), packSnorm(tangents[index].y),
                          packSnorm(tangents[index].z), packSnorm(tangents[index].w)};
        if (!texcoords.empty()) {
            vertex.texcoord = {meshopt_quantizeHalf(texcoords[index].x),
                               meshopt_quantizeHalf(texcoords[index].y)};
        }
        if (!texcoords1.empty()) {
            vertex.texcoord1 = {meshopt_quantizeHalf(texcoords1[index].x),
                                meshopt_quantizeHalf(texcoords1[index].y)};
        }
        geometry.vertices.push_back(vertex);
    }

    if (auto result = appendLod(geometry, positions, indices, 0.0F, cookedPrimitiveIndex, 0, options);
        !result) {
        return result;
    }
    const std::size_t baseIndexCount = indices.size();
    std::size_t previousIndexCount = baseIndexCount;
    // LOD errors are stored in the primitive's own units, so the renderer can project them.
    const float errorScale = meshopt_simplifyScale(&positions.front().x, positions.size(), sizeof(Vec3));
    for (std::uint32_t level = 1; level < options.maximumLods && previousIndexCount > 3; ++level) {
        // Each level aims for a quarter of the previous one's triangles.
        const std::size_t target = std::max<std::size_t>(3, ((baseIndexCount >> (2U * level)) / 3) * 3);
        std::vector<std::uint32_t> simplified(baseIndexCount);
        float error{};
        std::size_t count = meshopt_simplify(simplified.data(), indices.data(), indices.size(),
                                             &positions.front().x, positions.size(), sizeof(Vec3), target,
                                             0.05F, meshopt_SimplifyLockBorder, &error);
        // Foliage cards and other open, disconnected surfaces are all border, which the
        // topology-preserving simplifier must keep; drop whole triangles for them instead.
        if (count < 3 || count > previousIndexCount * 3 / 4) {
            count = meshopt_simplifySloppy(simplified.data(), indices.data(), indices.size(),
                                           &positions.front().x, positions.size(), sizeof(Vec3), target,
                                           0.05F, &error);
        }
        if (count < 3 || count >= previousIndexCount) {
            break;
        }
        simplified.resize(count);
        if (auto result = appendLod(geometry, positions, std::move(simplified), error * errorScale,
                                    cookedPrimitiveIndex, level, options);
            !result) {
            return result;
        }
        previousIndexCount = count;
    }

    const std::size_t lodCount = geometry.lods.size() - primitive.lodOffset;
    if (lodCount > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected(label + " produces too many LODs");
    }
    primitive.lodCount = static_cast<std::uint32_t>(lodCount);
    geometry.triangleCount += baseIndexCount / 3;
    geometry.primitives.push_back(primitive);
    return {};
}

[[nodiscard]] std::expected<GeometryData, std::string> buildGeometry(const fastgltf::Asset& asset,
                                                                     const CookOptions& options) {
    GeometryData geometry;
    for (std::size_t meshIndex = 0; meshIndex < asset.meshes.size(); ++meshIndex) {
        const fastgltf::Mesh& mesh = asset.meshes[meshIndex];
        for (std::size_t primitiveIndex = 0; primitiveIndex < mesh.primitives.size(); ++primitiveIndex) {
            if (auto result = appendPrimitive(geometry, asset, mesh.primitives[primitiveIndex], options,
                                              meshIndex, primitiveIndex);
                !result) {
                return std::unexpected(std::move(result.error()));
            }
        }
    }
    return geometry;
}

void alignBuffer(std::vector<std::byte>& bytes, std::size_t alignment) {
    bytes.resize((bytes.size() + alignment - 1) / alignment * alignment);
}

template <typename Value>
[[nodiscard]] std::uint64_t appendArray(std::vector<std::byte>& bytes, std::span<const Value> values) {
    alignBuffer(bytes, std::max<std::size_t>(8, alignof(Value)));
    const std::uint64_t offset = bytes.size();
    const auto source = std::as_bytes(values);
    bytes.insert(bytes.end(), source.begin(), source.end());
    return offset;
}

[[nodiscard]] CookedMaterial makeMaterial(const fastgltf::Material& source);

using Matrix4 = std::array<float, 16>;

[[nodiscard]] Matrix4 multiplyMatrix(const Matrix4& left, const Matrix4& right) {
    Matrix4 output{};
    for (std::size_t row = 0; row < 4; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            for (std::size_t inner = 0; inner < 4; ++inner) {
                output[row * 4 + column] += left[row * 4 + inner] * right[inner * 4 + column];
            }
        }
    }
    return output;
}

// rotation is a unit quaternion (x, y, z, w).
[[nodiscard]] Matrix4 trsMatrix(const fastgltf::math::fvec3& translation,
                                const fastgltf::math::fvec4& rotation, const fastgltf::math::fvec3& scale) {
    const float x = rotation[0];
    const float y = rotation[1];
    const float z = rotation[2];
    const float w = rotation[3];
    const float sx = scale[0];
    const float sy = scale[1];
    const float sz = scale[2];
    return {
        (1.0F - 2.0F * (y * y + z * z)) * sx,
        (2.0F * (x * y - z * w)) * sy,
        (2.0F * (x * z + y * w)) * sz,
        translation[0],
        (2.0F * (x * y + z * w)) * sx,
        (1.0F - 2.0F * (x * x + z * z)) * sy,
        (2.0F * (y * z - x * w)) * sz,
        translation[1],
        (2.0F * (x * z - y * w)) * sx,
        (2.0F * (y * z + x * w)) * sy,
        (1.0F - 2.0F * (x * x + y * y)) * sz,
        translation[2],
        0.0F,
        0.0F,
        0.0F,
        1.0F,
    };
}

[[nodiscard]] Matrix4 nodeMatrix(const fastgltf::Node& node) {
    const auto& transform = std::get<fastgltf::TRS>(node.transform);
    const fastgltf::math::fvec4 rotation(transform.rotation[0], transform.rotation[1], transform.rotation[2],
                                         transform.rotation[3]);
    return trsMatrix(transform.translation, rotation, transform.scale);
}

// EXT_mesh_gpu_instancing: one local transform per instance, applied after the node's own.
// Empty when the node is not instanced.
[[nodiscard]] std::vector<Matrix4> nodeInstanceMatrices(const fastgltf::Asset& asset,
                                                        const fastgltf::Node& node) {
    std::vector<Matrix4> matrices;
    if (node.instancingAttributes.empty()) {
        return matrices;
    }
    std::size_t count = std::numeric_limits<std::size_t>::max();
    for (const fastgltf::Attribute& attribute : node.instancingAttributes) {
        if (attribute.accessorIndex < asset.accessors.size()) {
            count = std::min(count, asset.accessors[attribute.accessorIndex].count);
        }
    }
    if (count == std::numeric_limits<std::size_t>::max()) {
        return matrices;
    }
    std::vector<fastgltf::math::fvec3> translations(count, fastgltf::math::fvec3(0.0F));
    std::vector<fastgltf::math::fvec4> rotations(count, fastgltf::math::fvec4(0.0F, 0.0F, 0.0F, 1.0F));
    std::vector<fastgltf::math::fvec3> scales(count, fastgltf::math::fvec3(1.0F));
    const auto read = [&]<typename T>(std::string_view name, std::vector<T>& output) {
        const auto found = node.findInstancingAttribute(name);
        if (found == node.instancingAttributes.cend() || found->accessorIndex >= asset.accessors.size()) {
            return;
        }
        fastgltf::iterateAccessorWithIndex<T>(asset, asset.accessors[found->accessorIndex],
                                              [&](const T& value, std::size_t index) {
                                                  if (index < output.size()) {
                                                      output[index] = value;
                                                  }
                                              });
    };
    read("TRANSLATION", translations);
    read("ROTATION", rotations);
    read("SCALE", scales);
    matrices.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        matrices.push_back(trsMatrix(translations[index], rotations[index], scales[index]));
    }
    return matrices;
}

struct InstanceData {
    std::vector<CookedInstance> instances;
    std::vector<CookedDraw> draws;
};

[[nodiscard]] InstanceData buildInstances(const fastgltf::Asset& asset, const GeometryData& geometry,
                                          std::span<const std::uint32_t> meshImpostors) {
    InstanceData result;
    std::vector<std::uint32_t> roots;
    if (!asset.scenes.empty()) {
        const std::size_t sceneIndex = asset.defaultScene.value_or(0);
        if (sceneIndex < asset.scenes.size()) {
            for (const std::size_t root : asset.scenes[sceneIndex].nodeIndices) {
                roots.push_back(static_cast<std::uint32_t>(root));
            }
        }
    } else {
        std::vector<bool> isChild(asset.nodes.size());
        for (const fastgltf::Node& node : asset.nodes) {
            for (const std::size_t child : node.children) {
                if (child < isChild.size()) {
                    isChild[child] = true;
                }
            }
        }
        for (std::size_t index = 0; index < isChild.size(); ++index) {
            if (!isChild[index]) {
                roots.push_back(static_cast<std::uint32_t>(index));
            }
        }
    }
    // glTF is right-handed and Y-up; Arsenal's camera and world are right-handed
    // and Z-up. Rotate every scene root +90 degrees around X exactly once. Keeping
    // this in the instance transform also gives rasterization, camera fitting, and
    // acceleration-structure instances the same coordinate system.
    constexpr Matrix4 kGltfToWorld{1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, -1.0F, 0.0F,
                                   0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F,  1.0F};
    std::function<void(std::uint32_t, const Matrix4&)> visit = [&](std::uint32_t nodeIndex,
                                                                   const Matrix4& parent) {
        if (nodeIndex >= asset.nodes.size()) {
            return;
        }
        const fastgltf::Node& node = asset.nodes[nodeIndex];
        const Matrix4 world = multiplyMatrix(parent, nodeMatrix(node));
        if (node.meshIndex) {
            std::vector<std::uint32_t> primitives;
            for (std::size_t primitiveIndex = 0; primitiveIndex < geometry.primitives.size();
                 ++primitiveIndex) {
                const CookedPrimitive& primitive = geometry.primitives[primitiveIndex];
                if (primitive.meshIndex == *node.meshIndex && primitive.lodCount != 0) {
                    primitives.push_back(static_cast<std::uint32_t>(primitiveIndex));
                }
            }
            const std::uint32_t impostor =
                *node.meshIndex < meshImpostors.size() ? meshImpostors[*node.meshIndex] : kInvalidIndex;
            const auto addInstance = [&](const Matrix4& transform, bool instanced) {
                bool primary = true;
                for (const std::uint32_t primitiveIndex : primitives) {
                    const CookedLod& lod = geometry.lods[geometry.primitives[primitiveIndex].lodOffset];
                    CookedInstance instance;
                    std::copy_n(transform.begin(), 4, instance.worldRow0.begin());
                    std::copy_n(transform.begin() + 4, 4, instance.worldRow1.begin());
                    std::copy_n(transform.begin() + 8, 4, instance.worldRow2.begin());
                    instance.primitiveIndex = primitiveIndex;
                    instance.meshletOffset = static_cast<std::uint32_t>(lod.meshletOffset);
                    instance.meshletCount = lod.meshletCount;
                    instance.flags = instanced ? kCookedInstanceGpuInstanced : 0U;
                    if (instanced && impostor != kInvalidIndex) {
                        instance.flags |= (impostor + 1U) << kCookedInstanceImpostorShift;
                        instance.flags |= primary ? kCookedInstanceImpostorPrimary : 0U;
                        primary = false;
                    }
                    const std::uint32_t instanceIndex = static_cast<std::uint32_t>(result.instances.size());
                    result.instances.push_back(instance);
                    // The renderer builds its per-frame draw list from the instances on the GPU;
                    // this static list only serves the CPU-side transparent-draw scan, so GPU
                    // instances (millions of them) stay out of it.
                    if (!instanced) {
                        for (std::uint32_t meshlet = 0; meshlet < lod.meshletCount; ++meshlet) {
                            result.draws.push_back({instanceIndex, instance.meshletOffset + meshlet});
                        }
                    }
                }
            };
            const std::vector<Matrix4> instances = nodeInstanceMatrices(asset, node);
            if (instances.empty()) {
                addInstance(world, false);
            } else {
                result.instances.reserve(result.instances.size() + instances.size() * primitives.size());
                for (const Matrix4& local : instances) {
                    addInstance(multiplyMatrix(world, local), true);
                }
            }
        }
        for (const std::size_t child : node.children) {
            visit(static_cast<std::uint32_t>(child), world);
        }
    };
    for (const std::uint32_t root : roots) {
        visit(root, kGltfToWorld);
    }
    return result;
}

struct ImpostorSet {
    // Per glTF mesh: its impostor, or kInvalidIndex.
    std::vector<std::uint32_t> meshImpostors;
    std::vector<ImpostorBake> bakes;
};

[[nodiscard]] std::vector<std::byte> buildMeshChunk(const GeometryData& geometry,
                                                    const fastgltf::Asset& asset, const ImpostorSet& impostors) {
    std::vector<std::byte> bytes(sizeof(CookedMeshHeader));
    CookedMeshHeader header;
    header.vertexStride = sizeof(PackedVertex);
    header.primitiveCount = geometry.primitives.size();
    header.lodCount = geometry.lods.size();
    header.vertexCount = geometry.vertices.size();
    header.indexCount = geometry.indices.size();
    header.meshletCount = geometry.meshlets.size();
    header.meshletVertexCount = geometry.meshletVertices.size();
    header.meshletTriangleByteCount = geometry.meshletTriangles.size();
    std::vector<CookedMaterial> materials;
    materials.reserve(asset.materials.size());
    for (const fastgltf::Material& material : asset.materials) {
        materials.push_back(makeMaterial(material));
    }
    // Impostor k: material asset.materials.size() + k, its two atlases the glTF textures after
    // the asset's own (buildTextureChunk appends them in the same order).
    std::vector<CookedImpostor> impostorTable;
    impostorTable.reserve(impostors.bakes.size());
    for (std::size_t index = 0; index < impostors.bakes.size(); ++index) {
        const ImpostorBake& bake = impostors.bakes[index];
        CookedMaterial material;
        material.surface = {0.0F, 1.0F, 1.0F, 1.0F};
        material.optical[0] = 0.5F;
        addFlag(material.flags, CookedMaterialFlags::AlphaMask);
        material.textures[static_cast<std::size_t>(CookedTextureSlot::BaseColor)].textureIndex =
            static_cast<std::uint32_t>(asset.textures.size() + index * 2U);
        material.textures[static_cast<std::size_t>(CookedTextureSlot::MetallicRoughness)].textureIndex =
            static_cast<std::uint32_t>(asset.textures.size() + index * 2U + 1U);
        CookedImpostor impostor;
        impostor.center = bake.center;
        impostor.radius = bake.radius;
        impostor.materialIndex = static_cast<std::uint32_t>(materials.size());
        impostor.grid = bake.grid;
        impostor.tile = bake.tile;
        materials.push_back(material);
        impostorTable.push_back(impostor);
    }
    const InstanceData instanceData = buildInstances(asset, geometry, impostors.meshImpostors);
    header.primitiveOffset = appendArray(bytes, std::span{geometry.primitives});
    header.lodOffset = appendArray(bytes, std::span{geometry.lods});
    header.vertexOffset = appendArray(bytes, std::span{geometry.vertices});
    header.indexOffset = appendArray(bytes, std::span{geometry.indices});
    header.meshletOffset = appendArray(bytes, std::span{geometry.meshlets});
    header.meshletVertexOffset = appendArray(bytes, std::span{geometry.meshletVertices});
    header.meshletTriangleOffset = appendArray(bytes, std::span{geometry.meshletTriangles});
    header.materialCount = materials.size();
    header.materialOffset = appendArray(bytes, std::span<const CookedMaterial>{materials});
    header.instanceCount = instanceData.instances.size();
    header.instanceOffset = appendArray(bytes, std::span<const CookedInstance>{instanceData.instances});
    header.drawCount = instanceData.draws.size();
    header.drawOffset = appendArray(bytes, std::span<const CookedDraw>{instanceData.draws});
    header.impostorCount = impostorTable.size();
    header.impostorOffset = appendArray(bytes, std::span<const CookedImpostor>{impostorTable});
    std::memcpy(bytes.data(), &header, sizeof(header));
    return bytes;
}

[[nodiscard]] std::vector<std::byte> buildRayTracingChunk(const GeometryData& geometry) {
    std::vector<CookedRayTracingPrimitive> primitives;
    std::vector<float> positions;
    std::vector<std::uint32_t> indices;
    primitives.reserve(geometry.primitives.size());
    positions.reserve(geometry.vertices.size() * 3U);
    indices.reserve(geometry.indices.size());
    for (const CookedPrimitive& primitive : geometry.primitives) {
        CookedRayTracingPrimitive output;
        output.positionOffset = positions.size() / 3U;
        output.vertexCount = primitive.vertexCount;
        for (std::uint64_t vertexIndex = 0; vertexIndex < primitive.vertexCount; ++vertexIndex) {
            const PackedVertex& vertex =
                geometry.vertices[static_cast<std::size_t>(primitive.vertexOffset + vertexIndex)];
            for (std::size_t component = 0; component < 3; ++component) {
                const float normalized = static_cast<float>(vertex.position[component]) / 65535.0F;
                positions.push_back(primitive.positionMinimum[component] +
                                    normalized * primitive.positionExtent[component]);
            }
        }
        if (primitive.lodCount != 0 && primitive.lodOffset < geometry.lods.size()) {
            const CookedLod& lod = geometry.lods[static_cast<std::size_t>(primitive.lodOffset)];
            output.indexOffset = indices.size();
            output.indexCount = lod.indexCount;
            const auto first = geometry.indices.begin() + static_cast<std::ptrdiff_t>(lod.indexOffset);
            indices.insert(indices.end(), first, first + static_cast<std::ptrdiff_t>(lod.indexCount));
        }
        primitives.push_back(output);
    }

    CookedRayTracingHeader header;
    header.primitiveCount = primitives.size();
    header.positionCount = positions.size() / 3U;
    header.indexCount = indices.size();
    std::vector<std::byte> bytes(sizeof(header));
    header.primitiveOffset = appendArray(bytes, std::span<const CookedRayTracingPrimitive>{primitives});
    header.positionOffset = appendArray(bytes, std::span<const float>{positions});
    header.indexOffset = appendArray(bytes, std::span<const std::uint32_t>{indices});
    std::memcpy(bytes.data(), &header, sizeof(header));
    return bytes;
}

[[nodiscard]] CookedTextureBinding makeTextureBinding(const fastgltf::TextureInfo& info) {
    CookedTextureBinding binding;
    binding.textureIndex = static_cast<std::uint32_t>(info.textureIndex);
    binding.texCoordIndex = static_cast<std::uint32_t>(info.texCoordIndex);
    if (info.transform) {
        binding.offset = {info.transform->uvOffset[0], info.transform->uvOffset[1]};
        binding.scale = {info.transform->uvScale[0], info.transform->uvScale[1]};
        binding.rotation = info.transform->rotation;
        if (info.transform->texCoordIndex) {
            binding.texCoordIndex = static_cast<std::uint32_t>(*info.transform->texCoordIndex);
        }
    }
    return binding;
}

[[nodiscard]] CookedAddressMode cookedAddressMode(fastgltf::Wrap mode) {
    switch (mode) {
    case fastgltf::Wrap::ClampToEdge:
        return CookedAddressMode::ClampToEdge;
    case fastgltf::Wrap::MirroredRepeat:
        return CookedAddressMode::MirroredRepeat;
    case fastgltf::Wrap::Repeat:
        return CookedAddressMode::Repeat;
    }
    return CookedAddressMode::Repeat;
}

[[nodiscard]] CookedSampler makeSampler(const fastgltf::Sampler& source) {
    CookedSampler sampler;
    const fastgltf::Filter mag = source.magFilter.value_or(fastgltf::Filter::Linear);
    const fastgltf::Filter min = source.minFilter.value_or(fastgltf::Filter::LinearMipMapLinear);
    sampler.magFilter = mag == fastgltf::Filter::Nearest ? CookedFilter::Nearest : CookedFilter::Linear;
    sampler.minFilter = min == fastgltf::Filter::Nearest || min == fastgltf::Filter::NearestMipMapNearest ||
                                min == fastgltf::Filter::NearestMipMapLinear
                            ? CookedFilter::Nearest
                            : CookedFilter::Linear;
    sampler.mipmapMode =
        min == fastgltf::Filter::NearestMipMapNearest || min == fastgltf::Filter::LinearMipMapNearest
            ? CookedMipmapMode::Nearest
            : CookedMipmapMode::Linear;
    sampler.addressU = cookedAddressMode(source.wrapS);
    sampler.addressV = cookedAddressMode(source.wrapT);
    return sampler;
}

template <typename TextureInfo>
void setTexture(CookedMaterial& material, CookedTextureSlot slot, const TextureInfo* info) {
    if (info != nullptr) {
        material.textures[static_cast<std::size_t>(slot)] = makeTextureBinding(*info);
    }
}

[[nodiscard]] CookedMaterial makeMaterial(const fastgltf::Material& source) {
    CookedMaterial material;
    material.baseColor = {source.pbrData.baseColorFactor[0], source.pbrData.baseColorFactor[1],
                          source.pbrData.baseColorFactor[2], source.pbrData.baseColorFactor[3]};
    material.emissiveAndStrength = {source.emissiveFactor[0], source.emissiveFactor[1],
                                    source.emissiveFactor[2], source.emissiveStrength};
    material.surface[0] = source.pbrData.metallicFactor;
    material.surface[1] = source.pbrData.roughnessFactor;
    material.surface[2] = source.normalTexture ? source.normalTexture->scale : 1.0F;
    material.surface[3] = source.occlusionTexture ? source.occlusionTexture->strength : 1.0F;
    material.optical[0] = source.alphaCutoff;
    material.optical[1] = source.ior;
    if (source.transmission) {
        material.optical[2] = source.transmission->transmissionFactor;
    }
    if (source.volume) {
        material.optical[3] = source.volume->thicknessFactor;
        material.attenuation = {source.volume->attenuationColor[0], source.volume->attenuationColor[1],
                                source.volume->attenuationColor[2], source.volume->attenuationDistance};
    }
    if (source.specular) {
        material.specular = {source.specular->specularColorFactor[0], source.specular->specularColorFactor[1],
                             source.specular->specularColorFactor[2], source.specular->specularFactor};
    }
    if (source.clearcoat) {
        material.clearcoat[0] = source.clearcoat->clearcoatFactor;
        material.clearcoat[1] = source.clearcoat->clearcoatRoughnessFactor;
        material.clearcoat[2] =
            source.clearcoat->clearcoatNormalTexture ? source.clearcoat->clearcoatNormalTexture->scale : 1.0F;
    }
    if (source.alphaMode == fastgltf::AlphaMode::Mask) {
        addFlag(material.flags, CookedMaterialFlags::AlphaMask);
    } else if (source.alphaMode == fastgltf::AlphaMode::Blend) {
        addFlag(material.flags, CookedMaterialFlags::AlphaBlend);
    }
    if (source.doubleSided) {
        addFlag(material.flags, CookedMaterialFlags::DoubleSided);
    }
    if (source.unlit) {
        addFlag(material.flags, CookedMaterialFlags::Unlit);
    }

    setTexture(material, CookedTextureSlot::BaseColor,
               source.pbrData.baseColorTexture ? &*source.pbrData.baseColorTexture : nullptr);
    setTexture(material, CookedTextureSlot::MetallicRoughness,
               source.pbrData.metallicRoughnessTexture ? &*source.pbrData.metallicRoughnessTexture : nullptr);
    setTexture(material, CookedTextureSlot::Normal, source.normalTexture ? &*source.normalTexture : nullptr);
    setTexture(material, CookedTextureSlot::Occlusion,
               source.occlusionTexture ? &*source.occlusionTexture : nullptr);
    setTexture(material, CookedTextureSlot::Emissive,
               source.emissiveTexture ? &*source.emissiveTexture : nullptr);
    if (source.clearcoat) {
        setTexture(material, CookedTextureSlot::Clearcoat,
                   source.clearcoat->clearcoatTexture ? &*source.clearcoat->clearcoatTexture : nullptr);
        setTexture(material, CookedTextureSlot::ClearcoatRoughness,
                   source.clearcoat->clearcoatRoughnessTexture ? &*source.clearcoat->clearcoatRoughnessTexture
                                                               : nullptr);
        setTexture(material, CookedTextureSlot::ClearcoatNormal,
                   source.clearcoat->clearcoatNormalTexture ? &*source.clearcoat->clearcoatNormalTexture
                                                            : nullptr);
    }
    if (source.transmission) {
        setTexture(material, CookedTextureSlot::Transmission,
                   source.transmission->transmissionTexture ? &*source.transmission->transmissionTexture
                                                            : nullptr);
    }
    if (source.volume) {
        setTexture(material, CookedTextureSlot::Thickness,
                   source.volume->thicknessTexture ? &*source.volume->thicknessTexture : nullptr);
    }
    if (source.specular) {
        setTexture(material, CookedTextureSlot::Specular,
                   source.specular->specularTexture ? &*source.specular->specularTexture : nullptr);
        setTexture(material, CookedTextureSlot::SpecularColor,
                   source.specular->specularColorTexture ? &*source.specular->specularColorTexture : nullptr);
    }
    return material;
}

[[nodiscard]] std::expected<std::vector<std::byte>, std::string>
copyBufferRange(const fastgltf::DataSource& source, std::size_t offset, std::size_t size) {
    return std::visit(
        [&](const auto& value) -> std::expected<std::vector<std::byte>, std::string> {
            using Source = std::remove_cvref_t<decltype(value)>;
            if constexpr (std::is_same_v<Source, fastgltf::sources::Array> ||
                          std::is_same_v<Source, fastgltf::sources::Vector>) {
                if (offset > value.bytes.size() || size > value.bytes.size() - offset) {
                    return std::unexpected("embedded image buffer view lies outside its buffer");
                }
                return std::vector<std::byte>{value.bytes.begin() + static_cast<std::ptrdiff_t>(offset),
                                              value.bytes.begin() +
                                                  static_cast<std::ptrdiff_t>(offset + size)};
            } else if constexpr (std::is_same_v<Source, fastgltf::sources::ByteView>) {
                if (offset > value.bytes.size() || size > value.bytes.size() - offset) {
                    return std::unexpected("embedded image byte view lies outside its buffer");
                }
                return std::vector<std::byte>{value.bytes.begin() + static_cast<std::ptrdiff_t>(offset),
                                              value.bytes.begin() +
                                                  static_cast<std::ptrdiff_t>(offset + size)};
            } else {
                return std::unexpected("image buffer source was not loaded into memory");
            }
        },
        source);
}

[[nodiscard]] std::expected<std::pair<std::vector<std::byte>, fastgltf::MimeType>, std::string>
copyImage(const fastgltf::Asset& asset, const fastgltf::Image& image) {
    return std::visit(
        [&](const auto& value)
            -> std::expected<std::pair<std::vector<std::byte>, fastgltf::MimeType>, std::string> {
            using Source = std::remove_cvref_t<decltype(value)>;
            if constexpr (std::is_same_v<Source, fastgltf::sources::Array> ||
                          std::is_same_v<Source, fastgltf::sources::Vector>) {
                return std::pair{std::vector<std::byte>{value.bytes.begin(), value.bytes.end()},
                                 value.mimeType};
            } else if constexpr (std::is_same_v<Source, fastgltf::sources::ByteView>) {
                return std::pair{std::vector<std::byte>{value.bytes.begin(), value.bytes.end()},
                                 value.mimeType};
            } else if constexpr (std::is_same_v<Source, fastgltf::sources::BufferView>) {
                if (value.bufferViewIndex >= asset.bufferViews.size()) {
                    return std::unexpected("embedded image references an invalid buffer view");
                }
                const fastgltf::BufferView& view = asset.bufferViews[value.bufferViewIndex];
                if (view.bufferIndex >= asset.buffers.size()) {
                    return std::unexpected("embedded image references an invalid buffer");
                }
                auto bytes =
                    copyBufferRange(asset.buffers[view.bufferIndex].data, view.byteOffset, view.byteLength);
                if (!bytes) {
                    return std::unexpected(std::move(bytes.error()));
                }
                return std::pair{std::move(*bytes), value.mimeType};
            } else {
                return std::unexpected("image source was not embedded or loaded into memory");
            }
        },
        image.data);
}

struct TexturePagePayload {
    std::uint64_t assetId{};
    std::uint32_t flags{};
    std::uint32_t priority{};
    std::vector<std::byte> bytes;
};

struct TextureChunkBuild {
    std::vector<std::byte> metadata;
    std::vector<TexturePagePayload> pages;
};

[[nodiscard]] CookedTextureSemantic semanticForSlot(std::size_t slot) {
    if (slot == static_cast<std::size_t>(CookedTextureSlot::BaseColor) ||
        slot == static_cast<std::size_t>(CookedTextureSlot::Emissive) ||
        slot == static_cast<std::size_t>(CookedTextureSlot::SpecularColor)) {
        return CookedTextureSemantic::Srgb;
    }
    if (slot == static_cast<std::size_t>(CookedTextureSlot::Normal) ||
        slot == static_cast<std::size_t>(CookedTextureSlot::ClearcoatNormal)) {
        return CookedTextureSemantic::Normal;
    }
    if (slot == static_cast<std::size_t>(CookedTextureSlot::Occlusion) ||
        slot == static_cast<std::size_t>(CookedTextureSlot::Clearcoat) ||
        slot == static_cast<std::size_t>(CookedTextureSlot::Transmission)) {
        return CookedTextureSemantic::ScalarR;
    }
    if (slot == static_cast<std::size_t>(CookedTextureSlot::ClearcoatRoughness) ||
        slot == static_cast<std::size_t>(CookedTextureSlot::Thickness)) {
        return CookedTextureSemantic::ScalarG;
    }
    if (slot == static_cast<std::size_t>(CookedTextureSlot::Specular)) {
        return CookedTextureSemantic::ScalarA;
    }
    return CookedTextureSemantic::Linear;
}

// Images the cooker made rather than read (impostor atlases), cooked after the asset's own:
// image asset.images.size() + k, texture asset.textures.size() + k, sampled clamped.
struct GeneratedImage {
    const DecodedImage* image{};
    CookedTextureSemantic semantic{CookedTextureSemantic::Linear};
};

[[nodiscard]] std::expected<TextureChunkBuild, std::string>
buildTextureChunk(const fastgltf::Asset& asset, std::uint32_t requestedWorkerCount,
                  std::span<const GeneratedImage> generated) {
    std::vector<std::vector<std::byte>> sourceImages;
    sourceImages.reserve(asset.images.size() + generated.size());
    for (std::size_t index = 0; index < asset.images.size(); ++index) {
        auto copied = copyImage(asset, asset.images[index]);
        if (!copied) {
            return std::unexpected("image " + std::to_string(index) + ": " + copied.error());
        }
        sourceImages.push_back(std::move(copied->first));
    }
    sourceImages.resize(asset.images.size() + generated.size());

    std::vector<CookedTexture> textures;
    textures.reserve(asset.textures.size());
    for (const fastgltf::Texture& source : asset.textures) {
        CookedTexture texture;
        const auto imageIndex = source.basisuImageIndex ? source.basisuImageIndex : source.imageIndex;
        if (imageIndex) {
            texture.imageIndex = static_cast<std::uint32_t>(*imageIndex);
        }
        if (source.samplerIndex) {
            texture.samplerIndex = static_cast<std::uint32_t>(*source.samplerIndex);
        }
        textures.push_back(texture);
    }

    std::vector<CookedSampler> samplers;
    samplers.reserve(asset.samplers.size() + 1U);
    for (const fastgltf::Sampler& source : asset.samplers) {
        samplers.push_back(makeSampler(source));
    }
    if (!generated.empty()) {
        CookedSampler clamped;
        clamped.addressU = CookedAddressMode::ClampToEdge;
        clamped.addressV = CookedAddressMode::ClampToEdge;
        const auto samplerIndex = static_cast<std::uint32_t>(samplers.size());
        samplers.push_back(clamped);
        for (std::size_t index = 0; index < generated.size(); ++index) {
            CookedTexture texture;
            texture.imageIndex = static_cast<std::uint32_t>(asset.images.size() + index);
            texture.samplerIndex = samplerIndex;
            textures.push_back(texture);
        }
    }
    constexpr std::size_t kSemanticCount = static_cast<std::size_t>(CookedTextureSemantic::ScalarA) + 1U;
    std::vector<std::array<bool, kSemanticCount>> imageUsage(asset.images.size() + generated.size());
    for (std::size_t index = 0; index < generated.size(); ++index) {
        imageUsage[asset.images.size() + index][static_cast<std::size_t>(generated[index].semantic)] = true;
    }
    for (const fastgltf::Material& sourceMaterial : asset.materials) {
        const CookedMaterial material = makeMaterial(sourceMaterial);
        for (std::size_t slot = 0; slot < material.textures.size(); ++slot) {
            const std::uint32_t textureIndex = material.textures[slot].textureIndex;
            if (textureIndex >= textures.size()) {
                continue;
            }
            const std::uint32_t imageIndex = textures[textureIndex].imageIndex;
            if (imageIndex < imageUsage.size()) {
                imageUsage[imageIndex][static_cast<std::size_t>(semanticForSlot(slot))] = true;
            }
        }
    }

    struct VariantRequest {
        std::size_t imageIndex{};
        CookedTextureSemantic semantic{};
    };
    std::vector<VariantRequest> requests;
    std::vector<std::vector<std::size_t>> requestsByImage(imageUsage.size());
    for (std::size_t imageIndex = 0; imageIndex < imageUsage.size(); ++imageIndex) {
        for (std::size_t semanticIndex = 0; semanticIndex < kSemanticCount; ++semanticIndex) {
            if (!imageUsage[imageIndex][semanticIndex]) {
                continue;
            }
            requestsByImage[imageIndex].push_back(requests.size());
            requests.push_back(VariantRequest{imageIndex, static_cast<CookedTextureSemantic>(semanticIndex)});
        }
    }

    using VariantResult = std::expected<GpuTexturePayload, std::string>;
    std::vector<std::optional<VariantResult>> cookedVariants(requests.size());
    std::atomic_size_t nextImage{};
    const std::uint32_t workerCount =
        std::min<std::uint32_t>(resolveWorkerCount(requestedWorkerCount),
                                std::max(1U, static_cast<std::uint32_t>(sourceImages.size())));
    std::vector<std::jthread> workers;
    workers.reserve(workerCount);
    for (std::uint32_t worker = 0; worker < workerCount; ++worker) {
        workers.emplace_back([&] {
            while (true) {
                const std::size_t imageIndex = nextImage.fetch_add(1, std::memory_order_relaxed);
                if (imageIndex >= sourceImages.size()) {
                    return;
                }
                if (requestsByImage[imageIndex].empty()) {
                    continue;
                }
                if (imageIndex >= asset.images.size()) {
                    const DecodedImage& image = *generated[imageIndex - asset.images.size()].image;
                    for (const std::size_t requestIndex : requestsByImage[imageIndex]) {
                        cookedVariants[requestIndex].emplace(cookGpuTexture(image, requests[requestIndex].semantic));
                    }
                    continue;
                }
                auto decoded = decodeImageRgba8(sourceImages[imageIndex]);
                if (!decoded) {
                    for (const std::size_t requestIndex : requestsByImage[imageIndex]) {
                        cookedVariants[requestIndex].emplace(std::unexpected(std::string{decoded.error()}));
                    }
                    continue;
                }
                for (const std::size_t requestIndex : requestsByImage[imageIndex]) {
                    cookedVariants[requestIndex].emplace(
                        cookGpuTexture(*decoded, requests[requestIndex].semantic));
                }
            }
        });
    }
    workers.clear(); // jthread destruction joins every image worker.

    TextureChunkBuild result;
    std::vector<CookedTextureVariant> variants;
    std::vector<CookedTextureMip> mips;
    std::uint64_t nextAssetId = 1;
    for (std::size_t requestIndex = 0; requestIndex < requests.size(); ++requestIndex) {
        const std::size_t imageIndex = requests[requestIndex].imageIndex;
        const auto semantic = requests[requestIndex].semantic;
        if (!cookedVariants[requestIndex]) {
            return std::unexpected("texture worker did not produce a result");
        }
        auto& cooked = *cookedVariants[requestIndex];
        if (!cooked) {
            return std::unexpected("image " + std::to_string(imageIndex) + " semantic " +
                                   std::to_string(static_cast<std::size_t>(semantic)) + ": " +
                                   cooked.error());
        }
        CookedTextureVariant variant;
        variant.sourceImageIndex = static_cast<std::uint32_t>(imageIndex);
        variant.semantic = semantic;
        variant.format = cooked->format;
        variant.width = cooked->width;
        variant.height = cooked->height;
        variant.firstMip = static_cast<std::uint32_t>(mips.size());
        variant.mipCount = static_cast<std::uint32_t>(cooked->mips.size());
        for (GpuTextureMipPayload& sourceMip : cooked->mips) {
            // Mips over kMaximumCachePageBytes (BC7 above 2048 x 2048) are split into
            // consecutive pages by write() and reassembled by asset id when loaded.
            if (sourceMip.bytes.size() > std::numeric_limits<std::uint32_t>::max()) {
                return std::unexpected("block-compressed texture mip exceeds 4 GiB");
            }
            const bool critical = std::max(sourceMip.width, sourceMip.height) <= 128U;
            CookedTextureMip mip;
            mip.assetId = nextAssetId++;
            mip.level = sourceMip.level;
            mip.width = sourceMip.width;
            mip.height = sourceMip.height;
            mip.bytes = static_cast<std::uint32_t>(sourceMip.bytes.size());
            mip.flags = critical ? static_cast<std::uint32_t>(PageFlags::Critical) |
                                       static_cast<std::uint32_t>(PageFlags::TextureMipTail)
                                 : static_cast<std::uint32_t>(PageFlags::Optional);
            mips.push_back(mip);
            result.pages.push_back(TexturePagePayload{
                .assetId = mip.assetId,
                .flags = mip.flags,
                .priority = critical ? 1000U + sourceMip.level : sourceMip.level,
                .bytes = std::move(sourceMip.bytes),
            });
        }
        variants.push_back(variant);
    }

    CookedTextureHeader header;
    header.samplerCount = static_cast<std::uint32_t>(samplers.size());
    header.variantCount = variants.size();
    header.textureCount = textures.size();
    header.mipCount = mips.size();
    result.metadata.resize(sizeof(header));
    header.variantOffset = appendArray(result.metadata, std::span<const CookedTextureVariant>{variants});
    header.textureOffset = appendArray(result.metadata, std::span<const CookedTexture>{textures});
    header.samplerOffset = appendArray(result.metadata, std::span<const CookedSampler>{samplers});
    header.mipOffset = appendArray(result.metadata, std::span<const CookedTextureMip>{mips});
    std::memcpy(result.metadata.data(), &header, sizeof(header));
    return result;
}

[[nodiscard]] std::expected<std::vector<std::byte>, std::string>
buildSceneChunk(const fastgltf::Asset& asset, const GeometryData& geometry) {
    if (asset.nodes.size() > std::numeric_limits<std::uint32_t>::max() ||
        asset.meshes.size() > std::numeric_limits<std::uint32_t>::max() ||
        asset.materials.size() > std::numeric_limits<std::uint32_t>::max() ||
        asset.textures.size() > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected("scene table exceeds the 32-bit cooked index space");
    }
    std::size_t totalChildren{};
    for (const fastgltf::Node& node : asset.nodes) {
        if (node.children.size() > std::numeric_limits<std::size_t>::max() - totalChildren) {
            return std::unexpected("scene child table size overflow");
        }
        totalChildren += node.children.size();
    }
    if (totalChildren > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected("scene child table exceeds the 32-bit cooked index space");
    }

    std::vector<CookedNode> nodes;
    std::vector<std::uint32_t> childIndices;
    nodes.reserve(asset.nodes.size());
    childIndices.reserve(totalChildren);
    for (const fastgltf::Node& source : asset.nodes) {
        const auto* transform = std::get_if<fastgltf::TRS>(&source.transform);
        if (transform == nullptr) {
            return std::unexpected("node matrix was not decomposed into a cookable TRS");
        }
        CookedNode node;
        node.translation = {transform->translation[0], transform->translation[1], transform->translation[2],
                            0.0F};
        node.rotation = {transform->rotation[0], transform->rotation[1], transform->rotation[2],
                         transform->rotation[3]};
        node.scale = {transform->scale[0], transform->scale[1], transform->scale[2], 0.0F};
        node.meshIndex = source.meshIndex ? static_cast<std::uint32_t>(*source.meshIndex) : kInvalidIndex;
        node.skinIndex = source.skinIndex ? static_cast<std::uint32_t>(*source.skinIndex) : kInvalidIndex;
        node.lightIndex = source.lightIndex ? static_cast<std::uint32_t>(*source.lightIndex) : kInvalidIndex;
        node.childOffset = static_cast<std::uint32_t>(childIndices.size());
        node.childCount = static_cast<std::uint32_t>(source.children.size());
        for (const std::size_t child : source.children) {
            if (child >= asset.nodes.size()) {
                return std::unexpected("node child index lies outside the node table");
            }
            childIndices.push_back(static_cast<std::uint32_t>(child));
        }
        nodes.push_back(node);
    }

    std::vector<std::uint32_t> roots;
    if (!asset.scenes.empty()) {
        const std::size_t sceneIndex = asset.defaultScene.value_or(0);
        if (sceneIndex >= asset.scenes.size()) {
            return std::unexpected("default scene index lies outside the scene table");
        }
        for (const std::size_t root : asset.scenes[sceneIndex].nodeIndices) {
            if (root >= asset.nodes.size()) {
                return std::unexpected("scene root index lies outside the node table");
            }
            roots.push_back(static_cast<std::uint32_t>(root));
        }
    } else {
        std::vector<bool> isChild(asset.nodes.size());
        for (const std::uint32_t child : childIndices) {
            if (child >= isChild.size()) {
                return std::unexpected("node child index lies outside the node table");
            }
            isChild[child] = true;
        }
        for (std::size_t index = 0; index < isChild.size(); ++index) {
            if (!isChild[index]) {
                roots.push_back(static_cast<std::uint32_t>(index));
            }
        }
    }

    std::vector<CookedMaterial> materials;
    materials.reserve(asset.materials.size());
    for (const fastgltf::Material& material : asset.materials) {
        materials.push_back(makeMaterial(material));
    }

    CookedSceneHeader header;
    header.nodeCount = asset.nodes.size();
    header.meshCount = asset.meshes.size();
    header.primitiveCount = geometry.primitives.size();
    header.materialCount = asset.materials.size();
    header.textureCount = asset.textures.size();
    header.imageCount = asset.images.size();
    header.samplerCount = asset.samplers.size();
    header.lightCount = asset.lights.size();
    header.animationCount = asset.animations.size();
    header.skinCount = asset.skins.size();
    std::vector<std::byte> bytes(sizeof(header));
    header.nodeOffset = appendArray(bytes, std::span<const CookedNode>{nodes});
    header.materialOffset = appendArray(bytes, std::span<const CookedMaterial>{materials});
    header.childIndexOffset = appendArray(bytes, std::span<const std::uint32_t>{childIndices});
    header.childIndexCount = childIndices.size();
    header.rootNodeOffset = appendArray(bytes, std::span<const std::uint32_t>{roots});
    header.rootNodeCount = roots.size();
    std::memcpy(bytes.data(), &header, sizeof(header));
    return bytes;
}

// Exporters often write foliage cards as OPAQUE with a cut-out base colour texture; glTF then says
// to ignore alpha, which draws every card as a dark square. A base colour texture with at least a
// quarter of its texels under half alpha only makes sense alpha-tested, so such materials become
// MASK at 0.5 (Sunshaft applies the same rule). Returns the names of the materials changed.
[[nodiscard]] std::expected<std::vector<std::string>, std::string>
promoteCutoutMaterials(fastgltf::Asset& asset, std::uint32_t requestedWorkerCount) {
    std::vector<std::size_t> imageOf(asset.materials.size(), std::numeric_limits<std::size_t>::max());
    std::vector<bool> wanted(asset.images.size());
    for (std::size_t index = 0; index < asset.materials.size(); ++index) {
        const fastgltf::Material& material = asset.materials[index];
        if (material.alphaMode != fastgltf::AlphaMode::Opaque || !material.pbrData.baseColorTexture ||
            material.pbrData.baseColorFactor[3] <= 0.0F) {
            continue;
        }
        const std::size_t textureIndex = material.pbrData.baseColorTexture->textureIndex;
        if (textureIndex >= asset.textures.size()) {
            continue;
        }
        const fastgltf::Texture& texture = asset.textures[textureIndex];
        const auto imageIndex = texture.basisuImageIndex ? texture.basisuImageIndex : texture.imageIndex;
        if (!imageIndex || *imageIndex >= asset.images.size()) {
            continue;
        }
        imageOf[index] = *imageIndex;
        wanted[*imageIndex] = true;
    }

    std::vector<double> clearFraction(asset.images.size());
    std::vector<std::string> errors(asset.images.size());
    std::atomic_size_t nextImage{};
    const std::uint32_t workerCount = std::min<std::uint32_t>(
        resolveWorkerCount(requestedWorkerCount), std::max(1U, static_cast<std::uint32_t>(asset.images.size())));
    {
        std::vector<std::jthread> workers;
        workers.reserve(workerCount);
        for (std::uint32_t worker = 0; worker < workerCount; ++worker) {
            workers.emplace_back([&] {
                for (std::size_t imageIndex; (imageIndex = nextImage.fetch_add(1, std::memory_order_relaxed)) <
                                             asset.images.size();) {
                    if (!wanted[imageIndex]) {
                        continue;
                    }
                    auto copied = copyImage(asset, asset.images[imageIndex]);
                    if (!copied) {
                        errors[imageIndex] = copied.error();
                        continue;
                    }
                    auto decoded = decodeImageRgba8(copied->first);
                    if (!decoded) {
                        errors[imageIndex] = std::string{decoded.error()};
                        continue;
                    }
                    const std::size_t texels = decoded->rgba8.size() / 4U;
                    std::size_t clear = 0;
                    for (std::size_t texel = 0; texel < texels; ++texel) {
                        clear += std::to_integer<std::uint8_t>(decoded->rgba8[texel * 4U + 3U]) < 128U;
                    }
                    clearFraction[imageIndex] = texels == 0 ? 0.0 : static_cast<double>(clear) / static_cast<double>(texels);
                }
            });
        }
    }
    for (std::size_t imageIndex = 0; imageIndex < errors.size(); ++imageIndex) {
        if (!errors[imageIndex].empty()) {
            return std::unexpected("image " + std::to_string(imageIndex) + ": " + errors[imageIndex]);
        }
    }

    std::vector<std::string> promoted;
    for (std::size_t index = 0; index < asset.materials.size(); ++index) {
        if (imageOf[index] == std::numeric_limits<std::size_t>::max() || clearFraction[imageOf[index]] < 0.25) {
            continue;
        }
        fastgltf::Material& material = asset.materials[index];
        material.alphaMode = fastgltf::AlphaMode::Mask;
        material.alphaCutoff = 0.5F;
        promoted.push_back(material.name.empty() ? "material " + std::to_string(index)
                                                 : std::string{material.name});
    }
    return promoted;
}

// Octahedral impostors for every glTF mesh placed by EXT_mesh_gpu_instancing at least
// kImpostorMinimumInstances times: distant copies draw as one quad instead of their meshlets.
constexpr std::size_t kImpostorMinimumInstances = 8;
constexpr std::uint32_t kImpostorGrid = 8;
constexpr std::uint32_t kImpostorTextureSize = 512;

[[nodiscard]] std::uint32_t impostorTile(float radius) {
    if (radius < 0.3F) {
        return 32U;
    }
    return radius < 3.0F ? 64U : 128U;
}

[[nodiscard]] std::expected<ImpostorSet, std::string>
buildImpostors(const fastgltf::Asset& asset, const GeometryData& geometry, std::uint32_t requestedWorkerCount) {
    ImpostorSet result;
    result.meshImpostors.assign(asset.meshes.size(), kInvalidIndex);
    std::vector<std::size_t> placements(asset.meshes.size());
    for (const fastgltf::Node& node : asset.nodes) {
        if (!node.meshIndex || *node.meshIndex >= asset.meshes.size() || node.instancingAttributes.empty()) {
            continue;
        }
        std::size_t count = std::numeric_limits<std::size_t>::max();
        for (const fastgltf::Attribute& attribute : node.instancingAttributes) {
            if (attribute.accessorIndex < asset.accessors.size()) {
                count = std::min(count, asset.accessors[attribute.accessorIndex].count);
            }
        }
        if (count != std::numeric_limits<std::size_t>::max()) {
            placements[*node.meshIndex] += count;
        }
    }
    std::vector<std::vector<std::uint32_t>> meshPrimitives(asset.meshes.size());
    for (std::size_t index = 0; index < geometry.primitives.size(); ++index) {
        const CookedPrimitive& primitive = geometry.primitives[index];
        if (primitive.meshIndex < asset.meshes.size() && primitive.lodCount != 0) {
            meshPrimitives[primitive.meshIndex].push_back(static_cast<std::uint32_t>(index));
        }
    }

    const auto baseColorImage = [&](std::uint32_t materialIndex) -> std::size_t {
        if (materialIndex >= asset.materials.size()) {
            return std::numeric_limits<std::size_t>::max();
        }
        const fastgltf::Material& material = asset.materials[materialIndex];
        if (!material.pbrData.baseColorTexture ||
            material.pbrData.baseColorTexture->textureIndex >= asset.textures.size()) {
            return std::numeric_limits<std::size_t>::max();
        }
        const fastgltf::Texture& texture = asset.textures[material.pbrData.baseColorTexture->textureIndex];
        const auto image = texture.imageIndex ? texture.imageIndex : texture.basisuImageIndex;
        return image && *image < asset.images.size() ? *image : std::numeric_limits<std::size_t>::max();
    };
    const auto drawable = [&](std::uint32_t materialIndex) {
        if (materialIndex >= asset.materials.size()) {
            return true;
        }
        const fastgltf::Material& material = asset.materials[materialIndex];
        return material.alphaMode != fastgltf::AlphaMode::Blend && !material.transmission;
    };

    std::vector<std::size_t> meshes;
    std::vector<bool> wantedImages(asset.images.size());
    for (std::size_t meshIndex = 0; meshIndex < asset.meshes.size(); ++meshIndex) {
        if (placements[meshIndex] < kImpostorMinimumInstances || meshPrimitives[meshIndex].empty()) {
            continue;
        }
        bool any = false;
        for (const std::uint32_t primitiveIndex : meshPrimitives[meshIndex]) {
            const std::uint32_t materialIndex = geometry.primitives[primitiveIndex].materialIndex;
            if (!drawable(materialIndex)) {
                continue;
            }
            any = true;
            if (const std::size_t image = baseColorImage(materialIndex); image < wantedImages.size()) {
                wantedImages[image] = true;
            }
        }
        if (any) {
            meshes.push_back(meshIndex);
        }
    }
    if (meshes.empty()) {
        return result;
    }

    const std::uint32_t workerCount = resolveWorkerCount(requestedWorkerCount);
    std::vector<DecodedImage> images(asset.images.size());
    std::vector<std::string> errors(asset.images.size());
    {
        std::atomic_size_t next{};
        std::vector<std::jthread> workers;
        for (std::uint32_t worker = 0; worker < workerCount; ++worker) {
            workers.emplace_back([&] {
                for (std::size_t index; (index = next.fetch_add(1, std::memory_order_relaxed)) < images.size();) {
                    if (!wantedImages[index]) {
                        continue;
                    }
                    auto copied = copyImage(asset, asset.images[index]);
                    if (!copied) {
                        errors[index] = copied.error();
                        continue;
                    }
                    auto decoded = decodeImageRgba8(copied->first);
                    if (!decoded) {
                        errors[index] = std::string{decoded.error()};
                        continue;
                    }
                    images[index] = reduceImage(*decoded, kImpostorTextureSize);
                }
            });
        }
    }
    for (std::size_t index = 0; index < errors.size(); ++index) {
        if (!errors[index].empty()) {
            return std::unexpected("impostor image " + std::to_string(index) + ": " + errors[index]);
        }
    }

    result.bakes.resize(meshes.size());
    {
        std::atomic_size_t next{};
        std::vector<std::jthread> workers;
        for (std::uint32_t worker = 0; worker < workerCount; ++worker) {
            workers.emplace_back([&] {
                for (std::size_t slot; (slot = next.fetch_add(1, std::memory_order_relaxed)) < meshes.size();) {
                    std::vector<ImpostorSource> sources;
                    float radius = 0.0F;
                    for (const std::uint32_t primitiveIndex : meshPrimitives[meshes[slot]]) {
                        const CookedPrimitive& primitive = geometry.primitives[primitiveIndex];
                        if (!drawable(primitive.materialIndex)) {
                            continue;
                        }
                        const CookedLod& lod = geometry.lods[primitive.lodOffset];
                        ImpostorSource source;
                        source.vertices = std::span{geometry.vertices}.subspan(primitive.vertexOffset,
                                                                               primitive.vertexCount);
                        source.indices = std::span{geometry.indices}.subspan(lod.indexOffset, lod.indexCount);
                        source.positionMinimum = primitive.positionMinimum;
                        source.positionExtent = primitive.positionExtent;
                        if (primitive.materialIndex < asset.materials.size()) {
                            const fastgltf::Material& material = asset.materials[primitive.materialIndex];
                            for (std::size_t channel = 0; channel < 4U; ++channel) {
                                source.baseColor[channel] = material.pbrData.baseColorFactor[channel];
                            }
                            const std::size_t image = baseColorImage(primitive.materialIndex);
                            source.texture = image < images.size() ? &images[image] : nullptr;
                            source.alphaTest = material.alphaMode == fastgltf::AlphaMode::Mask;
                            source.alphaCutoff = material.alphaCutoff;
                            source.roughness = material.pbrData.roughnessFactor;
                            source.doubleSided = material.doubleSided;
                        }
                        const float extent = std::sqrt(primitive.positionExtent[0] * primitive.positionExtent[0] +
                                                       primitive.positionExtent[1] * primitive.positionExtent[1] +
                                                       primitive.positionExtent[2] * primitive.positionExtent[2]);
                        radius = std::max(radius, extent * 0.5F);
                        sources.push_back(source);
                    }
                    result.bakes[slot] = bakeImpostor(sources, kImpostorGrid, impostorTile(radius));
                }
            });
        }
    }
    for (std::size_t slot = 0; slot < meshes.size(); ++slot) {
        result.meshImpostors[meshes[slot]] = static_cast<std::uint32_t>(slot);
    }
    return result;
}

} // namespace

std::expected<CookResult, std::string> cookGltf(const std::filesystem::path& input,
                                                const std::filesystem::path& output,
                                                const CookOptions& options) {
    const auto totalStarted = std::chrono::steady_clock::now();
    const auto elapsedMilliseconds = [](const auto started) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    };
    if (!std::filesystem::is_regular_file(input)) {
        return std::unexpected("input scene does not exist: " + input.string());
    }
    if (output.empty()) {
        return std::unexpected("output cache path is empty");
    }
    const std::string extension = input.extension().string();
    if (extension != ".gltf" && extension != ".glb") {
        return std::unexpected("input must be a .gltf or .glb file");
    }
    if (options.maximumMeshletVertices < 3 || options.maximumMeshletVertices > 256 ||
        options.maximumMeshletTriangles == 0 || options.maximumMeshletTriangles > 512 ||
        options.maximumLods == 0 || options.maximumLods > 8 || options.workerThreads > 64) {
        return std::unexpected("invalid meshlet or LOD cooker settings");
    }

    auto sourceBytes = readFile(input);
    if (!sourceBytes) {
        return std::unexpected(std::move(sourceBytes.error()));
    }
    auto gltfFile = fastgltf::MappedGltfFile::FromPath(input);
    if (!gltfFile) {
        return std::unexpected("unable to map glTF: " +
                               std::string{fastgltf::getErrorMessage(gltfFile.error())});
    }

    constexpr fastgltf::Extensions extensions =
        fastgltf::Extensions::KHR_texture_transform | fastgltf::Extensions::KHR_texture_basisu |
        fastgltf::Extensions::KHR_mesh_quantization | fastgltf::Extensions::EXT_meshopt_compression |
        fastgltf::Extensions::KHR_lights_punctual | fastgltf::Extensions::KHR_materials_specular |
        fastgltf::Extensions::KHR_materials_ior | fastgltf::Extensions::KHR_materials_volume |
        fastgltf::Extensions::KHR_materials_transmission | fastgltf::Extensions::KHR_materials_clearcoat |
        fastgltf::Extensions::KHR_materials_emissive_strength | fastgltf::Extensions::KHR_materials_unlit |
        fastgltf::Extensions::EXT_mesh_gpu_instancing;
    fastgltf::Parser parser(extensions);
    constexpr fastgltf::Options parseOptions =
        fastgltf::Options::LoadExternalBuffers | fastgltf::Options::LoadExternalImages |
        fastgltf::Options::GenerateMeshIndices | fastgltf::Options::DecomposeNodeMatrices;
    auto loaded = parser.loadGltf(gltfFile.get(), input.parent_path(), parseOptions);
    if (loaded.error() != fastgltf::Error::None) {
        return std::unexpected("unable to parse glTF: " +
                               std::string{fastgltf::getErrorMessage(loaded.error())});
    }
    fastgltf::Asset asset = std::move(loaded.get());
    for (std::size_t materialIndex = 0; materialIndex < asset.materials.size(); ++materialIndex) {
        const CookedMaterial material = makeMaterial(asset.materials[materialIndex]);
        for (std::size_t slot = 0; slot < material.textures.size(); ++slot) {
            const CookedTextureBinding& binding = material.textures[slot];
            if (binding.textureIndex != std::numeric_limits<std::uint32_t>::max() &&
                binding.texCoordIndex > 1) {
                return std::unexpected("material " + std::to_string(materialIndex) + " texture slot " +
                                       std::to_string(slot) + " requests TEXCOORD_" +
                                       std::to_string(binding.texCoordIndex) +
                                       "; Arsenal supports only TEXCOORD_0 and TEXCOORD_1");
            }
        }
    }
    const Digest sourceHash = buildSourceHash(*sourceBytes, asset, options);

    if (!options.force && std::filesystem::exists(output)) {
        const auto current = inspect(output);
        if (current && current->header.sourceHash == sourceHash) {
            return CookResult{.cacheHit = true,
                              .sourceHash = sourceHash,
                              .totalMilliseconds = elapsedMilliseconds(totalStarted),
                              .alphaTestedMaterials = {}};
        }
    }

    std::vector<std::string> alphaTestedMaterials;
    if (!options.strictAlpha) {
        auto promoted = promoteCutoutMaterials(asset, options.workerThreads);
        if (!promoted) {
            return std::unexpected(std::move(promoted.error()));
        }
        alphaTestedMaterials = std::move(*promoted);
    }

    const auto geometryStarted = std::chrono::steady_clock::now();
    auto geometry = buildGeometry(asset, options);
    if (!geometry) {
        return std::unexpected(std::move(geometry.error()));
    }
    auto sceneChunk = buildSceneChunk(asset, *geometry);
    if (!sceneChunk) {
        return std::unexpected(std::move(sceneChunk.error()));
    }
    auto impostors = buildImpostors(asset, *geometry, options.workerThreads);
    if (!impostors) {
        return std::unexpected(std::move(impostors.error()));
    }
    std::vector<std::byte> meshChunk = buildMeshChunk(*geometry, asset, *impostors);
    std::vector<std::byte> rayTracingChunk = buildRayTracingChunk(*geometry);
    const double geometryMilliseconds = elapsedMilliseconds(geometryStarted);
    TextureChunkBuild textureChunk;
    bool hasTextureChunk{};
    const auto textureStarted = std::chrono::steady_clock::now();
    if (!asset.images.empty() || !asset.textures.empty() || !impostors->bakes.empty()) {
        std::vector<GeneratedImage> generated;
        generated.reserve(impostors->bakes.size() * 2U);
        for (const ImpostorBake& bake : impostors->bakes) {
            generated.push_back({&bake.albedo, CookedTextureSemantic::Srgb});
            generated.push_back({&bake.data, CookedTextureSemantic::Linear});
        }
        auto textures = buildTextureChunk(asset, options.workerThreads, generated);
        if (!textures) {
            return std::unexpected(std::move(textures.error()));
        }
        textureChunk = std::move(*textures);
        hasTextureChunk = true;
    }
    const double textureMilliseconds = elapsedMilliseconds(textureStarted);
    std::vector<ChunkPayload> payloads;
    payloads.push_back(
        ChunkPayload{ChunkType::Scene, static_cast<std::uint32_t>(PageFlags::Critical), *sceneChunk});
    payloads.push_back(
        ChunkPayload{ChunkType::Meshes, static_cast<std::uint32_t>(PageFlags::Critical), meshChunk});
    payloads.push_back(ChunkPayload{ChunkType::RayTracing, static_cast<std::uint32_t>(PageFlags::Critical),
                                    rayTracingChunk});
    if (hasTextureChunk) {
        ChunkPayload metadata{ChunkType::Textures, static_cast<std::uint32_t>(PageFlags::Critical),
                              textureChunk.metadata};
        metadata.priority = 2000;
        payloads.push_back(metadata);
        for (const TexturePagePayload& page : textureChunk.pages) {
            ChunkPayload payload{ChunkType::Textures, page.flags, page.bytes};
            payload.assetId = page.assetId;
            payload.priority = page.priority;
            payloads.push_back(payload);
        }
    }
    const auto writeStarted = std::chrono::steady_clock::now();
    if (auto result = write(output, payloads, sourceHash); !result) {
        return std::unexpected(std::move(result.error()));
    }
    const double writeMilliseconds = elapsedMilliseconds(writeStarted);

    return CookResult{.cacheHit = false,
                      .sourceHash = sourceHash,
                      .primitiveCount = geometry->primitives.size(),
                      .vertexCount = geometry->vertices.size(),
                      .triangleCount = geometry->triangleCount,
                      .meshletCount = geometry->meshlets.size(),
                      .lodCount = static_cast<std::uint32_t>(geometry->lods.size()),
                      .geometryMilliseconds = geometryMilliseconds,
                      .textureMilliseconds = textureMilliseconds,
                      .writeMilliseconds = writeMilliseconds,
                      .totalMilliseconds = elapsedMilliseconds(totalStarted),
                      .alphaTestedMaterials = std::move(alphaTestedMaterials)};
}

} // namespace arsenal::assets
