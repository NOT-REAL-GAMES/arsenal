#include "arsenal/gltf_cooker.hpp"

#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>

namespace {

void printHelp() {
    std::cout << "Usage: arsenal_cook <scene.gltf|scene.glb> --output <cache.arse> "
                 "[--force] [--workers N] [--strict-alpha]\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view{argv[1]} == "--help") {
        printHelp();
        return 0;
    }
    if (argc < 4) {
        printHelp();
        return 64;
    }

    const std::filesystem::path input{argv[1]};
    std::filesystem::path output;
    bool force{};
    bool strictAlpha{};
    std::uint32_t workerThreads{};
    for (int index = 2; index < argc; ++index) {
        const std::string_view argument{argv[index]};
        if (argument == "--output" && index + 1 < argc) {
            output = argv[++index];
        } else if (argument == "--strict-alpha") {
            strictAlpha = true;
        } else if (argument == "--force") {
            force = true;
        } else if (argument == "--workers" && index + 1 < argc) {
            try {
                const unsigned long parsed = std::stoul(argv[++index]);
                if (parsed == 0 || parsed > 64 || parsed > std::numeric_limits<std::uint32_t>::max()) {
                    throw std::out_of_range{"worker count"};
                }
                workerThreads = static_cast<std::uint32_t>(parsed);
            } catch (const std::exception&) {
                std::cerr << "--workers must be an integer from 1 to 64\n";
                return 64;
            }
        } else {
            std::cerr << "unknown or incomplete argument: " << argument << '\n';
            return 64;
        }
    }
    if (output.empty()) {
        std::cerr << "--output must be specified\n";
        return 64;
    }

    const auto result =
        arsenal::assets::cookGltf(input, output, {.force = force, .workerThreads = workerThreads, .strictAlpha = strictAlpha});
    if (!result) {
        std::cerr << result.error() << '\n';
        return 1;
    }
    if (result->cacheHit) {
        std::cout << "cache is current: " << output << " (checked in " << result->totalMilliseconds
                  << " ms)\n";
        return 0;
    }
    std::cout << "cooked " << input << " -> " << output << " (source "
              << arsenal::assets::digestString(result->sourceHash) << ", " << result->primitiveCount
              << " primitives, " << result->vertexCount << " vertices, " << result->triangleCount
              << " triangles, " << result->meshletCount << " meshlets, " << result->lodCount
              << " LOD records, " << result->totalMilliseconds
              << " ms total: " << result->geometryMilliseconds << " ms geometry, "
              << result->textureMilliseconds << " ms textures, " << result->writeMilliseconds
              << " ms write)\n";
    if (!result->alphaTestedMaterials.empty()) {
        std::cout << "alpha-tested " << result->alphaTestedMaterials.size()
                  << " OPAQUE materials with cut-out base colour textures (--strict-alpha keeps them opaque):";
        for (const std::string& name : result->alphaTestedMaterials) {
            std::cout << ' ' << name;
        }
        std::cout << '\n';
    }
    return 0;
}
