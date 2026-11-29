#include "platform/cli.hpp"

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
  --hdr auto|off|on       Select presentation color mode
  --benchmark <json>      Write benchmark/capability output
  --frames <count>        Exit after a fixed frame count
  --screenshot <png>      Save the last frame as an sRGB PNG (needs --frames)
  --headless              Create a hidden surface (defaults to one frame)
  --help                  Show this message
)";
}

} // namespace arsenal::platform
