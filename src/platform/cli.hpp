#pragma once

#include "arsenal/renderer.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>

namespace arsenal::platform {

struct CommandLineOptions {
    std::optional<std::filesystem::path> scene;
    std::optional<std::filesystem::path> environment;
    std::optional<std::filesystem::path> benchmarkOutput;
    std::optional<std::filesystem::path> screenshot;
    HdrMode hdr{HdrMode::Auto};
    float environmentIntensity{1.0F};
    float environmentRotationRadians{};
    float exposureBiasEv{};
    bool validation{};
    bool globalIllumination{true};
    RenderScaleConfig scales;
    RasterConfig raster;
    bool settingsMenu{};
    std::optional<CameraPose> camera;
    bool headless{};
    bool help{};
    std::uint32_t frames{};
};

[[nodiscard]] std::expected<CommandLineOptions, std::string> parseCommandLine(int argc, char** argv);
[[nodiscard]] std::string commandLineHelp();

} // namespace arsenal::platform
