#include "arsenal/cooked_scene.hpp"
#include "arsenal/asset_streaming.hpp"
#include "arsenal/gltf_cooker.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

constexpr std::array<std::uint8_t, 68> kPng{
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00, 0x00, 0xb5, 0x1c, 0x0c, 0x02, 0x00,
    0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xfc, 0xff, 0x1f, 0x00, 0x02, 0xeb, 0x01,
    0xf5, 0x69, 0x76, 0x55, 0xff, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};

// A 1 x 1 grey-alpha PNG whose single texel is fully transparent.
constexpr std::array<std::uint8_t, 68> kTransparentPng{
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00, 0x00, 0xb5, 0x1c, 0x0c, 0x02, 0x00,
    0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0x00, 0x00, 0x02, 0x01, 0x01,
    0x00, 0x32, 0xba, 0x2b, 0x92, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};

void writeTriangleScene(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::array<float, 9> positions{-1.0F, -1.0F, 0.0F, 1.0F, -1.0F, 0.0F, 0.0F, 1.0F, 0.0F};
    const std::array<float, 6> texcoords{0.0F, 1.0F, 1.0F, 1.0F, 0.5F, 0.0F};
    const std::array<std::uint16_t, 3> indices{0, 1, 2};
    std::ofstream binary(directory / "scene.bin", std::ios::binary | std::ios::trunc);
    binary.write(reinterpret_cast<const char*>(positions.data()),
                 static_cast<std::streamsize>(sizeof(positions)));
    binary.write(reinterpret_cast<const char*>(texcoords.data()),
                 static_cast<std::streamsize>(sizeof(texcoords)));
    binary.write(reinterpret_cast<const char*>(indices.data()),
                 static_cast<std::streamsize>(sizeof(indices)));
    REQUIRE(binary.good());

    std::ofstream image(directory / "scene.png", std::ios::binary | std::ios::trunc);
    image.write(reinterpret_cast<const char*>(kPng.data()), static_cast<std::streamsize>(kPng.size()));
    REQUIRE(image.good());

    std::ofstream gltf(directory / "scene.gltf", std::ios::binary | std::ios::trunc);
    gltf << R"({
  "asset": {"version": "2.0"},
  "buffers": [{"uri": "scene.bin", "byteLength": 66}],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
    {"buffer": 0, "byteOffset": 36, "byteLength": 24, "target": 34962},
    {"buffer": 0, "byteOffset": 60, "byteLength": 6, "target": 34963}
  ],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
     "min": [-1, -1, 0], "max": [1, 1, 0]},
    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
    {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}
  ],
  "materials": [{
    "pbrMetallicRoughness": {
      "baseColorFactor": [0.25, 0.5, 0.75, 1.0],
      "metallicFactor": 0.25,
      "roughnessFactor": 0.75,
      "baseColorTexture": {"index": 0, "texCoord": 1}
    },
    "emissiveFactor": [0.25, 0.5, 0.75],
    "alphaMode": "MASK",
    "alphaCutoff": 0.25,
    "doubleSided": true
  }],
  "images": [{"uri": "scene.png"}],
  "samplers": [{"magFilter": 9728, "minFilter": 9984, "wrapS": 33071, "wrapT": 33648}],
  "textures": [{"sampler": 0, "source": 0}],
  "meshes": [{"primitives": [{
    "attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 1}, "indices": 2, "material": 0
  }]}],
  "nodes": [{"mesh": 0, "translation": [2.0, 3.0, 4.0]}],
  "scenes": [{"nodes": [0]}],
  "scene": 0
})";
    REQUIRE(gltf.good());
}

void writeTexturedGlb(const std::filesystem::path& path) {
    const std::array<float, 9> positions{-1.0F, -1.0F, 0.0F, 1.0F, -1.0F, 0.0F, 0.0F, 1.0F, 0.0F};
    const std::array<float, 6> texcoords{0.0F, 1.0F, 1.0F, 1.0F, 0.5F, 0.0F};
    const std::array<std::uint16_t, 3> indices{0, 1, 2};
    std::vector<std::byte> binary(136);
    std::memcpy(binary.data(), positions.data(), sizeof(positions));
    std::memcpy(binary.data() + 36, texcoords.data(), sizeof(texcoords));
    std::memcpy(binary.data() + 60, indices.data(), sizeof(indices));
    std::memcpy(binary.data() + 68, kPng.data(), kPng.size());

    std::string json = R"({
  "asset":{"version":"2.0"},
  "buffers":[{"byteLength":136}],
  "bufferViews":[
    {"buffer":0,"byteOffset":0,"byteLength":36,"target":34962},
    {"buffer":0,"byteOffset":36,"byteLength":24,"target":34962},
    {"buffer":0,"byteOffset":60,"byteLength":6,"target":34963},
    {"buffer":0,"byteOffset":68,"byteLength":68}
  ],
  "accessors":[
    {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},
    {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
    {"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}
  ],
  "images":[{"bufferView":3,"mimeType":"image/png"}],
  "samplers":[{}],
  "textures":[{"sampler":0,"source":0}],
  "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
  "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]}],
  "nodes":[{"mesh":0}],
  "scenes":[{"nodes":[0]}],
  "scene":0
})";
    while (json.size() % 4 != 0) {
        json.push_back(' ');
    }

    const auto writeU32 = [](std::ofstream& stream, std::uint32_t value) {
        const std::array<char, 4> bytes{
            static_cast<char>(value & 0xffU), static_cast<char>((value >> 8U) & 0xffU),
            static_cast<char>((value >> 16U) & 0xffU), static_cast<char>((value >> 24U) & 0xffU)};
        stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    };
    const std::uint32_t totalLength = static_cast<std::uint32_t>(12 + 8 + json.size() + 8 + binary.size());
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    writeU32(stream, 0x46546c67U);
    writeU32(stream, 2);
    writeU32(stream, totalLength);
    writeU32(stream, static_cast<std::uint32_t>(json.size()));
    writeU32(stream, 0x4e4f534aU);
    stream.write(json.data(), static_cast<std::streamsize>(json.size()));
    writeU32(stream, static_cast<std::uint32_t>(binary.size()));
    writeU32(stream, 0x004e4942U);
    stream.write(reinterpret_cast<const char*>(binary.data()), static_cast<std::streamsize>(binary.size()));
    REQUIRE(stream.good());
}

} // namespace

TEST_CASE("glTF cooker emits quantized meshlet cache", "[gltf-cooker]") {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "arsenal_gltf_cooker_test";
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    writeTriangleScene(directory);
    const std::filesystem::path output = directory / "scene.arse";

    const auto result = arsenal::assets::cookGltf(directory / "scene.gltf", output, {.force = true});
    REQUIRE(result.has_value());
    CHECK_FALSE(result->cacheHit);
    CHECK(result->primitiveCount == 1);
    CHECK(result->vertexCount == 3);
    CHECK(result->triangleCount == 1);
    CHECK(result->meshletCount == 1);
    CHECK(result->lodCount == 1);

    const auto cache = arsenal::assets::inspect(output);
    REQUIRE(cache.has_value());
    REQUIRE(cache->chunks.size() == 5);
    CHECK(cache->chunks[0].type == arsenal::assets::ChunkType::Scene);
    CHECK(cache->chunks[1].type == arsenal::assets::ChunkType::Meshes);
    CHECK(cache->chunks[2].type == arsenal::assets::ChunkType::RayTracing);
    CHECK(cache->chunks[3].type == arsenal::assets::ChunkType::Textures);
    CHECK(cache->chunks[3].assetId == 0);
    CHECK(cache->chunks[4].type == arsenal::assets::ChunkType::Textures);
    CHECK(cache->chunks[4].assetId != 0);
    for (const auto& page : cache->chunks) {
        CHECK(page.offset % arsenal::assets::kCachePageAlignment == 0);
        CHECK(page.size <= arsenal::assets::kMaximumCachePageBytes);
    }

    std::ifstream stream(output, std::ios::binary);
    stream.seekg(static_cast<std::streamoff>(cache->chunks[0].offset));
    arsenal::assets::CookedSceneHeader sceneHeader;
    stream.read(reinterpret_cast<char*>(&sceneHeader), sizeof(sceneHeader));
    REQUIRE(stream.good());
    CHECK(sceneHeader.magic == arsenal::assets::kSceneChunkMagic);
    CHECK(sceneHeader.version == arsenal::assets::kCookedSceneVersion);
    CHECK(sceneHeader.nodeCount == 1);
    CHECK(sceneHeader.materialCount == 1);
    CHECK(sceneHeader.rootNodeCount == 1);

    stream.seekg(static_cast<std::streamoff>(cache->chunks[0].offset + sceneHeader.nodeOffset));
    arsenal::assets::CookedNode node;
    stream.read(reinterpret_cast<char*>(&node), sizeof(node));
    REQUIRE(stream.good());
    CHECK(node.translation[0] == 2.0F);
    CHECK(node.translation[1] == 3.0F);
    CHECK(node.translation[2] == 4.0F);
    CHECK(node.meshIndex == 0);

    stream.seekg(static_cast<std::streamoff>(cache->chunks[0].offset + sceneHeader.materialOffset));
    arsenal::assets::CookedMaterial material;
    stream.read(reinterpret_cast<char*>(&material), sizeof(material));
    REQUIRE(stream.good());
    CHECK(material.baseColor[0] == 0.25F);
    CHECK(material.baseColor[1] == 0.5F);
    CHECK(material.baseColor[2] == 0.75F);
    CHECK(material.surface[0] == 0.25F);
    CHECK(material.surface[1] == 0.75F);
    CHECK(material.textures[static_cast<std::size_t>(arsenal::assets::CookedTextureSlot::BaseColor)]
              .textureIndex == 0);
    CHECK(material.textures[static_cast<std::size_t>(arsenal::assets::CookedTextureSlot::BaseColor)]
              .texCoordIndex == 1);
    const auto materialFlags = static_cast<std::uint32_t>(material.flags);
    CHECK((materialFlags & static_cast<std::uint32_t>(arsenal::assets::CookedMaterialFlags::AlphaMask)) != 0);
    CHECK((materialFlags & static_cast<std::uint32_t>(arsenal::assets::CookedMaterialFlags::DoubleSided)) !=
          0);

    stream.seekg(static_cast<std::streamoff>(cache->chunks[1].offset));
    arsenal::assets::CookedMeshHeader header;
    stream.read(reinterpret_cast<char*>(&header), sizeof(header));
    REQUIRE(stream.good());
    CHECK(header.magic == arsenal::assets::kMeshChunkMagic);
    CHECK(header.vertexStride == sizeof(arsenal::assets::PackedVertex));
    CHECK(header.primitiveCount == 1);
    CHECK(header.vertexCount == 3);
    CHECK(header.indexCount == 3);
    CHECK(header.meshletCount == 1);
    CHECK(header.materialCount == 1);
    REQUIRE(header.instanceCount == 1);

    stream.seekg(static_cast<std::streamoff>(cache->chunks[1].offset + header.instanceOffset));
    arsenal::assets::CookedInstance instance;
    stream.read(reinterpret_cast<char*>(&instance), sizeof(instance));
    REQUIRE(stream.good());
    CHECK(instance.worldRow0 == std::array{1.0F, 0.0F, 0.0F, 2.0F});
    CHECK(instance.worldRow1 == std::array{0.0F, 0.0F, -1.0F, -4.0F});
    CHECK(instance.worldRow2 == std::array{0.0F, 1.0F, 0.0F, 3.0F});

    stream.seekg(static_cast<std::streamoff>(cache->chunks[2].offset));
    arsenal::assets::CookedRayTracingHeader rayTracingHeader;
    stream.read(reinterpret_cast<char*>(&rayTracingHeader), sizeof(rayTracingHeader));
    REQUIRE(stream.good());
    CHECK(rayTracingHeader.magic == arsenal::assets::kRayTracingChunkMagic);
    CHECK(rayTracingHeader.version == arsenal::assets::kCookedRayTracingVersion);
    CHECK(rayTracingHeader.primitiveCount == 1);
    CHECK(rayTracingHeader.positionCount == 3);
    CHECK(rayTracingHeader.indexCount == 3);
    stream.seekg(static_cast<std::streamoff>(cache->chunks[2].offset +
                                             rayTracingHeader.primitiveOffset));
    arsenal::assets::CookedRayTracingPrimitive rayTracingPrimitive;
    stream.read(reinterpret_cast<char*>(&rayTracingPrimitive), sizeof(rayTracingPrimitive));
    REQUIRE(stream.good());
    CHECK(rayTracingPrimitive.vertexCount == 3);
    CHECK(rayTracingPrimitive.indexCount == 3);

    stream.seekg(static_cast<std::streamoff>(cache->chunks[3].offset));
    arsenal::assets::CookedTextureHeader textureHeader;
    stream.read(reinterpret_cast<char*>(&textureHeader), sizeof(textureHeader));
    REQUIRE(stream.good());
    CHECK(textureHeader.magic == arsenal::assets::kTextureChunkMagic);
    CHECK(textureHeader.version == arsenal::assets::kCookedTextureVersion);
    CHECK(textureHeader.variantCount == 1);
    CHECK(textureHeader.textureCount == 1);
    CHECK(textureHeader.samplerCount == 1);
    CHECK(textureHeader.mipCount == 1);

    stream.seekg(static_cast<std::streamoff>(cache->chunks[3].offset + textureHeader.samplerOffset));
    arsenal::assets::CookedSampler sampler;
    stream.read(reinterpret_cast<char*>(&sampler), sizeof(sampler));
    REQUIRE(stream.good());
    CHECK(sampler.magFilter == arsenal::assets::CookedFilter::Nearest);
    CHECK(sampler.minFilter == arsenal::assets::CookedFilter::Nearest);
    CHECK(sampler.mipmapMode == arsenal::assets::CookedMipmapMode::Nearest);
    CHECK(sampler.addressU == arsenal::assets::CookedAddressMode::ClampToEdge);
    CHECK(sampler.addressV == arsenal::assets::CookedAddressMode::MirroredRepeat);

    stream.seekg(static_cast<std::streamoff>(cache->chunks[3].offset + textureHeader.variantOffset));
    arsenal::assets::CookedTextureVariant variant;
    stream.read(reinterpret_cast<char*>(&variant), sizeof(variant));
    REQUIRE(stream.good());
    CHECK(variant.sourceImageIndex == 0);
    CHECK(variant.semantic == arsenal::assets::CookedTextureSemantic::Srgb);
    CHECK(variant.format == arsenal::assets::CookedGpuFormat::Bc7Srgb);
    CHECK(variant.width == 1);
    CHECK(variant.height == 1);
    CHECK(variant.mipCount == 1);

    stream.seekg(static_cast<std::streamoff>(cache->chunks[3].offset + textureHeader.mipOffset));
    arsenal::assets::CookedTextureMip mip;
    stream.read(reinterpret_cast<char*>(&mip), sizeof(mip));
    REQUIRE(stream.good());
    CHECK(mip.assetId == cache->chunks[4].assetId);
    CHECK(mip.level == 0);
    CHECK(mip.width == 1);
    CHECK(mip.height == 1);
    const auto mipPayload = arsenal::assets::readPage(output, cache->chunks[4]);
    REQUIRE(mipPayload.has_value());
    CHECK(mipPayload->size() == mip.bytes);
    CHECK(mipPayload->size() == 16);

    stream.seekg(static_cast<std::streamoff>(cache->chunks[1].offset + header.primitiveOffset));
    arsenal::assets::CookedPrimitive primitive;
    stream.read(reinterpret_cast<char*>(&primitive), sizeof(primitive));
    REQUIRE(stream.good());
    CHECK(primitive.materialIndex == 0);
    CHECK(primitive.meshIndex == 0);
    CHECK(primitive.positionMinimum[1] == -1.0F);
    CHECK(primitive.positionExtent[1] == 2.0F);
    CHECK(primitive.positionMinimum[2] == 0.0F);
    CHECK(primitive.positionExtent[2] == 0.0F);
    const auto flags = static_cast<std::uint32_t>(primitive.flags);
    CHECK((flags & static_cast<std::uint32_t>(arsenal::assets::CookedPrimitiveFlags::GeneratedNormals)) != 0);
    CHECK((flags & static_cast<std::uint32_t>(arsenal::assets::CookedPrimitiveFlags::GeneratedTangents)) !=
          0);
    CHECK((flags & static_cast<std::uint32_t>(arsenal::assets::CookedPrimitiveFlags::HasTexcoords)) != 0);
    CHECK((flags & static_cast<std::uint32_t>(arsenal::assets::CookedPrimitiveFlags::HasTexcoords1)) != 0);
    stream.close();

    const auto firstSize = std::filesystem::file_size(output);
    std::vector<std::byte> firstBytes(firstSize);
    std::ifstream firstStream(output, std::ios::binary);
    firstStream.read(reinterpret_cast<char*>(firstBytes.data()),
                     static_cast<std::streamsize>(firstBytes.size()));
    REQUIRE(firstStream.good());
    firstStream.close();

    const auto repeated = arsenal::assets::cookGltf(directory / "scene.gltf", output, {.force = true});
    REQUIRE(repeated.has_value());
    std::vector<std::byte> repeatedBytes(std::filesystem::file_size(output));
    std::ifstream repeatedStream(output, std::ios::binary);
    repeatedStream.read(reinterpret_cast<char*>(repeatedBytes.data()),
                        static_cast<std::streamsize>(repeatedBytes.size()));
    REQUIRE(repeatedStream.good());
    CHECK(repeatedBytes == firstBytes);

    const auto cached = arsenal::assets::cookGltf(directory / "scene.gltf", output);
    REQUIRE(cached.has_value());
    CHECK(cached->cacheHit);
    CHECK(cached->sourceHash == result->sourceHash);

    std::filesystem::remove_all(directory, error);
}

TEST_CASE("GLB cooker embeds buffer-view images", "[gltf-cooker][glb]") {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "arsenal_glb_texture_test";
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    std::filesystem::create_directories(directory);
    const std::filesystem::path input = directory / "embedded.glb";
    const std::filesystem::path output = directory / "embedded.arse";
    writeTexturedGlb(input);

    const auto cooked = arsenal::assets::cookGltf(input, output, {.force = true});
    REQUIRE(cooked.has_value());
    const auto cache = arsenal::assets::inspect(output);
    REQUIRE(cache.has_value());
    const auto textureChunk = std::ranges::find_if(cache->chunks, [](const auto& chunk) {
        return chunk.type == arsenal::assets::ChunkType::Textures && chunk.assetId == 0;
    });
    REQUIRE(textureChunk != cache->chunks.end());

    std::ifstream stream(output, std::ios::binary);
    stream.seekg(static_cast<std::streamoff>(textureChunk->offset));
    arsenal::assets::CookedTextureHeader header;
    stream.read(reinterpret_cast<char*>(&header), sizeof(header));
    REQUIRE(stream.good());
    REQUIRE(header.variantCount == 1);
    REQUIRE(header.textureCount == 1);
    REQUIRE(header.mipCount == 1);
    stream.seekg(static_cast<std::streamoff>(textureChunk->offset + header.variantOffset));
    arsenal::assets::CookedTextureVariant variant;
    stream.read(reinterpret_cast<char*>(&variant), sizeof(variant));
    REQUIRE(stream.good());
    CHECK(variant.sourceImageIndex == 0);
    CHECK(variant.semantic == arsenal::assets::CookedTextureSemantic::Srgb);
    CHECK(variant.format == arsenal::assets::CookedGpuFormat::Bc7Srgb);
    stream.seekg(static_cast<std::streamoff>(textureChunk->offset + header.mipOffset));
    arsenal::assets::CookedTextureMip mip;
    stream.read(reinterpret_cast<char*>(&mip), sizeof(mip));
    REQUIRE(stream.good());
    const auto mipPage = std::ranges::find_if(cache->chunks, [&](const auto& page) {
        return page.type == arsenal::assets::ChunkType::Textures && page.assetId == mip.assetId;
    });
    REQUIRE(mipPage != cache->chunks.end());
    const auto payload = arsenal::assets::readPage(output, *mipPage);
    REQUIRE(payload.has_value());
    CHECK(payload->size() == mip.bytes);
    CHECK(payload->size() == 16);

    std::filesystem::remove_all(directory, error);
}

TEST_CASE("glTF cooker rejects material UV sets above one", "[gltf-cooker][materials]") {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "arsenal_gltf_uv_rejection_test";
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    writeTriangleScene(directory);
    const std::filesystem::path input = directory / "scene.gltf";
    std::ifstream source(input);
    std::string json{std::istreambuf_iterator<char>{source}, std::istreambuf_iterator<char>{}};
    const std::size_t uv = json.find("\"texCoord\": 1");
    REQUIRE(uv != std::string::npos);
    json.replace(uv, std::string{"\"texCoord\": 1"}.size(), "\"texCoord\": 2");
    std::ofstream rewritten(input, std::ios::trunc);
    rewritten << json;
    rewritten.close();

    const auto cooked = arsenal::assets::cookGltf(input, directory / "scene.arse", {.force = true});
    REQUIRE_FALSE(cooked.has_value());
    CHECK(cooked.error().find("TEXCOORD_2") != std::string::npos);
    std::filesystem::remove_all(directory, error);
}

TEST_CASE("glTF cooker expands EXT_mesh_gpu_instancing", "[gltf-cooker][instancing]") {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "arsenal_gltf_instancing_test";
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    std::filesystem::create_directories(directory);
    const std::array<float, 9> positions{-1.0F, -1.0F, 0.0F, 1.0F, -1.0F, 0.0F, 0.0F, 1.0F, 0.0F};
    const std::array<std::uint16_t, 4> indices{0, 1, 2, 0};
    const std::array<float, 9> translations{0.0F, 0.0F, 0.0F, 5.0F, 0.0F, 0.0F, 0.0F, 2.0F, 7.0F};
    {
        std::ofstream binary(directory / "instanced.bin", std::ios::binary | std::ios::trunc);
        binary.write(reinterpret_cast<const char*>(positions.data()), sizeof(positions));
        binary.write(reinterpret_cast<const char*>(indices.data()), sizeof(indices));
        binary.write(reinterpret_cast<const char*>(translations.data()), sizeof(translations));
        REQUIRE(binary.good());
        std::ofstream gltf(directory / "instanced.gltf", std::ios::binary | std::ios::trunc);
        gltf << R"({
  "asset": {"version": "2.0"},
  "extensionsUsed": ["EXT_mesh_gpu_instancing"],
  "buffers": [{"uri": "instanced.bin", "byteLength": 80}],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
    {"buffer": 0, "byteOffset": 36, "byteLength": 6},
    {"buffer": 0, "byteOffset": 44, "byteLength": 36}
  ],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
    {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
    {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3"}
  ],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
  "nodes": [
    {"mesh": 0},
    {"mesh": 0, "extensions": {"EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": 2}}}}
  ],
  "scenes": [{"nodes": [0, 1]}],
  "scene": 0
})";
        REQUIRE(gltf.good());
    }

    const std::filesystem::path output = directory / "instanced.arse";
    const auto result = arsenal::assets::cookGltf(directory / "instanced.gltf", output, {.force = true});
    REQUIRE(result.has_value());
    const auto cache = arsenal::assets::inspect(output);
    REQUIRE(cache.has_value());
    const auto meshes = std::ranges::find(cache->chunks, arsenal::assets::ChunkType::Meshes,
                                          &arsenal::assets::CacheChunk::type);
    REQUIRE(meshes != cache->chunks.end());
    std::ifstream stream(output, std::ios::binary);
    stream.seekg(static_cast<std::streamoff>(meshes->offset));
    arsenal::assets::CookedMeshHeader header;
    stream.read(reinterpret_cast<char*>(&header), sizeof(header));
    REQUIRE(stream.good());
    // One plain node and three GPU instances; only the plain node keeps static draws.
    REQUIRE(header.instanceCount == 4);
    CHECK(header.drawCount == 1);

    std::vector<arsenal::assets::CookedInstance> instances(4);
    stream.seekg(static_cast<std::streamoff>(meshes->offset + header.instanceOffset));
    stream.read(reinterpret_cast<char*>(instances.data()),
                static_cast<std::streamsize>(instances.size() * sizeof(arsenal::assets::CookedInstance)));
    REQUIRE(stream.good());
    CHECK(instances[0].flags == 0);
    for (std::size_t index = 1; index < instances.size(); ++index) {
        CHECK(instances[index].flags == arsenal::assets::kCookedInstanceGpuInstanced);
    }
    // glTF (x, y, z) lands at Arsenal's Z-up (x, -z, y).
    CHECK(instances[2].worldRow0[3] == 5.0F);
    CHECK(instances[3].worldRow1[3] == -7.0F);
    CHECK(instances[3].worldRow2[3] == 2.0F);
}

TEST_CASE("glTF cooker alpha-tests OPAQUE materials with cut-out textures", "[gltf-cooker][materials]") {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "arsenal_gltf_cooker_cutout_test";
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    writeTriangleScene(directory);
    {
        std::ifstream source(directory / "scene.gltf");
        std::string json{std::istreambuf_iterator<char>{source}, std::istreambuf_iterator<char>{}};
        const std::string mask = R"("alphaMode": "MASK",)";
        const std::size_t at = json.find(mask);
        REQUIRE(at != std::string::npos);
        json.replace(at, mask.size(), R"("alphaMode": "OPAQUE",)");
        std::ofstream gltf(directory / "scene.gltf", std::ios::binary | std::ios::trunc);
        gltf << json;
        std::ofstream image(directory / "scene.png", std::ios::binary | std::ios::trunc);
        image.write(reinterpret_cast<const char*>(kTransparentPng.data()),
                    static_cast<std::streamsize>(kTransparentPng.size()));
        REQUIRE(image.good());
    }

    const auto readMaterial = [](const std::filesystem::path& output) {
        const auto cache = arsenal::assets::inspect(output);
        REQUIRE(cache.has_value());
        std::ifstream stream(output, std::ios::binary);
        stream.seekg(static_cast<std::streamoff>(cache->chunks[0].offset));
        arsenal::assets::CookedSceneHeader sceneHeader;
        stream.read(reinterpret_cast<char*>(&sceneHeader), sizeof(sceneHeader));
        stream.seekg(static_cast<std::streamoff>(cache->chunks[0].offset + sceneHeader.materialOffset));
        arsenal::assets::CookedMaterial material;
        stream.read(reinterpret_cast<char*>(&material), sizeof(material));
        REQUIRE(stream.good());
        return material;
    };
    const auto mask = static_cast<std::uint32_t>(arsenal::assets::CookedMaterialFlags::AlphaMask);

    const std::filesystem::path promotedPath = directory / "promoted.arse";
    const auto promoted = arsenal::assets::cookGltf(directory / "scene.gltf", promotedPath, {.force = true});
    REQUIRE(promoted.has_value());
    REQUIRE(promoted->alphaTestedMaterials.size() == 1);
    const auto promotedMaterial = readMaterial(promotedPath);
    CHECK((static_cast<std::uint32_t>(promotedMaterial.flags) & mask) != 0);
    CHECK(promotedMaterial.optical[0] == 0.5F);

    const std::filesystem::path strictPath = directory / "strict.arse";
    const auto strict =
        arsenal::assets::cookGltf(directory / "scene.gltf", strictPath, {.force = true, .strictAlpha = true});
    REQUIRE(strict.has_value());
    CHECK(strict->alphaTestedMaterials.empty());
    CHECK((static_cast<std::uint32_t>(readMaterial(strictPath).flags) & mask) == 0);
}
