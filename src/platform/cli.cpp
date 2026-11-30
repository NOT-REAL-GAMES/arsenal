#include "platform/cli.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <numbers>
#include <string_view>

namespace arsenal::platform {

std::expected<CommandLineOptions, std::string> parseCommandLine(int argc, char** argv) {
    CommandLineOptions options;
#if defined(ARSENAL_DEFAULT_VALIDATION)
    options.validation = true;
#endif

    for (int index = 1; index < argc; ++index) {
        const std::string_view argument{argv[index]};
        auto requireValue = [&](std::string_view name) -> std::expected<std::string_view, std::string> {
            if (++index >= argc) {
                return std::unexpected("missing value for " + std::string{name});
            }
            return std::string_view{argv[index]};
        };
        auto requireFloat = [&](std::string_view name) -> std::expected<float, std::string> {
            const auto value = requireValue(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            float parsed{};
            const auto result = std::from_chars(value->data(), value->data() + value->size(), parsed);
            if (result.ec != std::errc{} || result.ptr != value->data() + value->size() ||
                !std::isfinite(parsed)) {
                return std::unexpected("invalid value for " + std::string{name} + ": " + std::string{*value});
            }
            return parsed;
        };

        if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else if (argument == "--validation") {
            options.validation = true;
        } else if (argument == "--no-validation") {
            options.validation = false;
        } else if (argument == "--camera") {
            const auto value = requireValue(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            std::array<float, 5> parts{};
            std::string_view rest = *value;
            for (std::size_t component = 0; component < parts.size(); ++component) {
                const std::size_t comma = rest.find(',');
                const std::string_view part = rest.substr(0, comma);
                const auto result = std::from_chars(part.data(), part.data() + part.size(), parts[component]);
                const bool last = component + 1 == parts.size();
                if (result.ec != std::errc{} || result.ptr != part.data() + part.size() ||
                    !std::isfinite(parts[component]) || last != (comma == std::string_view::npos)) {
                    return std::unexpected("--camera expects x,y,z,yawDegrees,pitchDegrees");
                }
                rest = last ? std::string_view{} : rest.substr(comma + 1);
            }
            constexpr float kDegrees = std::numbers::pi_v<float> / 180.0F;
            options.camera = CameraPose{{parts[0], parts[1], parts[2]}, parts[3] * kDegrees, parts[4] * kDegrees};
        } else if (argument == "--reflection-scale" || argument == "--gi-scale" || argument == "--shadow-scale" ||
                   argument == "--refraction-scale") {
            const auto value = requireFloat(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value < kMinimumEffectScale || *value > 1.0F) {
                return std::unexpected(std::string{argument} + " must be between 0.125 and 1");
            }
            float& scale = argument == "--reflection-scale" ? options.scales.reflections
                           : argument == "--gi-scale"       ? options.scales.globalIllumination
                           : argument == "--shadow-scale"   ? options.scales.shadows
                                                            : options.scales.refraction;
            scale = *value;
        } else if (argument == "--raster") {
            const auto value = requireValue(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value == "mesh") {
                options.raster.mode = RasterMode::Mesh;
            } else if (*value == "compute") {
                options.raster.mode = RasterMode::Compute;
            } else if (*value == "hybrid") {
                options.raster.mode = RasterMode::Hybrid;
            } else {
                return std::unexpected("--raster expects mesh, compute, or hybrid");
            }
        } else if (argument == "--lod-error-pixels") {
            const auto value = requireFloat(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value <= 0.0F) {
                return std::unexpected("--lod-error-pixels must be positive");
            }
            options.raster.lodErrorPixels = *value;
        } else if (argument == "--cull-pixels") {
            const auto value = requireFloat(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value < 0.0F) {
                return std::unexpected("--cull-pixels must not be negative");
            }
            options.raster.cullPixels = *value;
        } else if (argument == "--occlusion") {
            options.raster.occlusionCulling = true;
        } else if (argument == "--impostor-pixels") {
            const auto value = requireFloat(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value < 0.0F) {
                return std::unexpected("--impostor-pixels must not be negative");
            }
            options.raster.impostorPixels = *value;
        } else if (argument == "--raster-triangle-pixels") {
            const auto value = requireFloat(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value <= 0.0F) {
                return std::unexpected("--raster-triangle-pixels must be positive");
            }
            options.raster.trianglePixels = *value;
        } else if (argument == "--raster-cluster-pixels") {
            const auto value = requireFloat(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value <= 0.0F) {
                return std::unexpected("--raster-cluster-pixels must be positive");
            }
            options.raster.clusterPixels = *value;
        } else if (argument == "--settings") {
            options.settingsMenu = true;
        } else if (argument == "--no-gi") {
            options.globalIllumination = false;
        } else if (argument == "--headless") {
            options.headless = true;
        } else if (argument == "--scene") {
            const auto value = requireValue(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            options.scene = std::filesystem::path{*value};
        } else if (argument == "--environment") {
            const auto value = requireValue(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            options.environment = std::filesystem::path{*value};
        } else if (argument == "--environment-intensity") {
            const auto value = requireFloat(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value < 0.0F) {
                return std::unexpected("--environment-intensity must be non-negative");
            }
            options.environmentIntensity = *value;
        } else if (argument == "--environment-rotation") {
            const auto value = requireFloat(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            options.environmentRotationRadians = *value * std::numbers::pi_v<float> / 180.0F;
        } else if (argument == "--exposure-bias") {
            const auto value = requireFloat(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            options.exposureBiasEv = *value;
        } else if (argument == "--benchmark") {
            const auto value = requireValue(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            options.benchmarkOutput = std::filesystem::path{*value};
        } else if (argument == "--screenshot") {
            const auto value = requireValue(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            options.screenshot = std::filesystem::path{*value};
        } else if (argument == "--frames") {
            const auto value = requireValue(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            std::uint32_t frames{};
            const auto result = std::from_chars(value->data(), value->data() + value->size(), frames);
            if (result.ec != std::errc{} || result.ptr != value->data() + value->size()) {
                return std::unexpected("invalid frame count: " + std::string{*value});
            }
            options.frames = frames;
        } else if (argument == "--hdr") {
            const auto value = requireValue(argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value == "auto") {
                options.hdr = HdrMode::Auto;
            } else if (*value == "off") {
                options.hdr = HdrMode::Off;
            } else if (*value == "on") {
                options.hdr = HdrMode::On;
            } else {
                return std::unexpected("--hdr expects auto, off, or on");
            }
        } else {
            return std::unexpected("unknown argument: " + std::string{argument});
        }
    }
    if (options.headless && options.frames == 0) {
        options.frames = 1;
    }
    if (options.screenshot && options.frames == 0) {
        return std::unexpected("--screenshot captures the last frame; pass --frames or --headless");
    }
    return options;
}

std::string commandLineHelp() {
    return R"(Arsenal renderer sandbox
Usage: arsenal [options]
  --scene <path>          Load a cooked cache or glTF source
  --environment <file>    Use a Radiance .hdr environment
  --environment-intensity Scale environment lighting (default 1)
  --environment-rotation  Rotate environment in degrees
  --exposure-bias <EV>    Compensate automatic exposure
  --validation            Enable Vulkan validation
  --no-validation         Disable Vulkan validation
  --no-gi                 Use image-based diffuse instead of split radiance cascades
  --reflection-scale S    Reflection ray resolution, 0.125-1 of the output (default 1)
  --gi-scale S            GI ray grid resolution; rays per pixel are S^2 (default 0.5)
  --shadow-scale S        Sun shadow ray resolution (default 1)
  --refraction-scale S    Resolution of the scene refraction samples (default 0.25)
                          All four can also be changed in the settings menu (F3).
  --raster mesh|compute|hybrid
                          Visibility rasterizer: mesh shaders (default), a compute
                          rasterizer for opaque draws, or compute for small clusters only
  --lod-error-pixels E    Draw each instance's coarsest LOD whose error projects under E
                          pixels (default 2)
  --cull-pixels P         Skip instances whose bounds project under P pixels across
                          (default 2; 0 keeps all)
  --impostor-pixels P     Draw instances with a baked impostor as one quad when their bounds
                          project under P pixels across (default 48; 0 never)
  --occlusion             Two-pass HZB occlusion culling of instances (off by default)
  --raster-triangle-pixels A
                          Hybrid: clusters whose triangles average under A pixels of
                          area use compute (default 4)
  --raster-cluster-pixels N
                          Hybrid: only clusters under N pixels across use compute (default 128)
  --settings              Start with the settings menu open
  --camera x,y,z,yaw,pitch Start in free-look at a pose (degrees; printed on exit)
  --hdr auto|off|on       Select presentation color mode
  --benchmark <json>      Write benchmark/capability output
  --frames <count>        Exit after a fixed frame count
  --screenshot <png>      Save the last frame as an sRGB PNG (needs --frames)
  --headless              Create a hidden surface (defaults to one frame)
  --help                  Show this message
)";
}

} // namespace arsenal::platform
