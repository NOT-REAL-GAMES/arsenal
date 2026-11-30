#include "app/font_atlas.hpp"
#include "app/fps_counter.hpp"
#include "app/overlay_ui.hpp"
#include "arsenal/renderer.hpp"
#include "platform/cli.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/spdlog.h>

namespace {

[[nodiscard]] double percentile(std::vector<double> samples, double fraction) {
    if (samples.empty()) {
        return 0.0;
    }
    std::ranges::sort(samples);
    const auto rank = static_cast<std::size_t>(std::ceil(fraction * static_cast<double>(samples.size())));
    return samples[std::clamp<std::size_t>(rank, 1, samples.size()) - 1];
}

void writeJsonString(std::ostream& stream, std::string_view value) {
    stream << '"';
    for (const char character : value) {
        switch (character) {
        case '\\':
            stream << "\\\\";
            break;
        case '"':
            stream << "\\\"";
            break;
        case '\n':
            stream << "\\n";
            break;
        case '\r':
            stream << "\\r";
            break;
        case '\t':
            stream << "\\t";
            break;
        default:
            stream << character;
            break;
        }
    }
    stream << '"';
}

// "50% · 1280×683": a scale and the grid it gives at the current output size.
std::string scaleText(float scale, int width, int height) {
    const auto axis = [scale](int size) {
        return std::max(1, static_cast<int>(std::ceil(static_cast<float>(size) * scale - 1.0e-3F)));
    };
    return std::format("{:g}% \u00b7 {}\u00d7{}", std::round(scale * 1000.0F) / 10.0F, axis(width), axis(height));
}

// The settings panel. Returns the scales after this frame's interaction.
arsenal::RenderScaleConfig buildSettingsPanel(arsenal::app::OverlayUi& ui, float uiScale,
                                              arsenal::RenderScaleConfig scales, int width, int height,
                                              const std::optional<arsenal::app::FpsCounter::Sample>& fps) {
    constexpr float kStep = 0.025F;
    ui.beginPanel("Render settings", {16.0F * uiScale, 16.0F * uiScale}, 400.0F * uiScale);
    ui.text(fps ? std::format("{:.0f} FPS \u00b7 {:.2f} ms", fps->framesPerSecond, fps->averageFrameMilliseconds)
                : std::string{"Measuring frame rate\u2026"},
            arsenal::app::OverlayUi::kDimTextColor);
    ui.heading("Effect resolution scale");
    ui.slider("Reflections", scales.reflections, arsenal::kMinimumEffectScale, 1.0F, kStep,
              scaleText(scales.reflections, width, height));
    ui.slider("Global illumination", scales.globalIllumination, arsenal::kMinimumEffectScale, 1.0F, kStep,
              std::format("{:g}% \u00b7 {:.3g} rays/px", std::round(scales.globalIllumination * 1000.0F) / 10.0F,
                          scales.globalIllumination * scales.globalIllumination));
    ui.slider("Sun shadows", scales.shadows, arsenal::kMinimumEffectScale, 1.0F, kStep,
              scales.shadows >= 1.0F ? std::string{"100% \u00b7 inline"} : scaleText(scales.shadows, width, height));
    ui.slider("Refraction", scales.refraction, arsenal::kMinimumEffectScale, 1.0F, kStep,
              scaleText(scales.refraction, width, height));
    if (ui.button("Reset to defaults")) {
        scales = {};
    }
    ui.text("F3 closes \u00b7 drag or scroll a slider", arsenal::app::OverlayUi::kDimTextColor);
    ui.endPanel();
    return scales;
}

void writeJsonArray(std::ostream& stream, std::span<const std::string> values) {
    stream << '[';
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0) {
            stream << ", ";
        }
        writeJsonString(stream, values[index]);
    }
    stream << ']';
}

} // namespace

int main(int argc, char** argv) {
    const auto options = arsenal::platform::parseCommandLine(argc, argv);
    if (!options) {
        std::cerr << options.error() << "\n\n" << arsenal::platform::commandLineHelp();
        return 64;
    }
    if (options->help) {
        std::cout << arsenal::platform::commandLineHelp();
        return 0;
    }

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << '\n';
        return 1;
    }

    SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (options->headless) {
        flags |= SDL_WINDOW_HIDDEN;
    }
    SDL_Window* window = SDL_CreateWindow("Arsenal", 2560, 1440, flags);
    if (window == nullptr) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << '\n';
        SDL_Quit();
        return 1;
    }

    arsenal::Renderer renderer;
    arsenal::RendererConfig config;
    config.validation = options->validation;
    config.globalIllumination.splitRadianceCascades = options->globalIllumination;
    config.initialCamera = options->camera;
    config.scales = options->scales;
    config.raster = options->raster;
    config.hdr = options->hdr;
    config.environment.path = options->environment;
    config.environment.intensity = options->environmentIntensity;
    config.environment.rotationRadians = options->environmentRotationRadians;
    config.exposure.compensationEv = options->exposureBiasEv;
    if (auto result = renderer.initialize(window, config); !result) {
        std::cerr << result.error().toJson() << '\n';
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 2;
    }

    // Settings overlay (F3). The font ships next to the executable; without it the menu is
    // unavailable but rendering is unaffected.
    const float uiScale = std::clamp(SDL_GetWindowDisplayScale(window), 1.0F, 4.0F);
    std::optional<arsenal::app::FontAtlas> overlayFont;
    std::optional<arsenal::app::OverlayUi> overlayUi;
    if (const char* basePath = SDL_GetBasePath(); basePath != nullptr) {
        auto font = arsenal::app::FontAtlas::fromFile(std::filesystem::path{basePath} / "fonts" / "DejaVuSans.ttf",
                                                      17.0F * uiScale);
        if (!font) {
            spdlog::warn("Settings menu unavailable: {}", font.error());
        } else if (auto uploaded = renderer.setOverlayAtlas(font->atlas()); !uploaded) {
            spdlog::warn("Settings menu unavailable: {}", uploaded.error().message);
        } else {
            overlayFont = std::move(*font);
            overlayUi.emplace(*overlayFont, uiScale);
        }
    }
    bool menuOpen = options->settingsMenu && overlayUi.has_value();
    arsenal::app::UiInput uiInput;

    const auto& capabilities = renderer.capabilities();
    spdlog::info("Selected {} (Vulkan API value {})", capabilities.deviceName, capabilities.apiVersion);

    arsenal::SceneHandle scene;
    arsenal::SceneLoadHandle sceneLoad;
    bool sceneReady = !options->scene.has_value();
    bool sceneLoadComplete = sceneReady;
    if (options->scene) {
        arsenal::SceneLoadOptions loadOptions;
        loadOptions.requireFullResidency = options->benchmarkOutput.has_value();
        auto loading = renderer.loadSceneAsync(*options->scene, loadOptions);
        if (!loading) {
            std::cerr << loading.error().toJson() << '\n';
            renderer.shutdown();
            SDL_DestroyWindow(window);
            SDL_Quit();
            return 3;
        }
        sceneLoad = *loading;
    }

    bool running = true;
    bool renderFailed = false;
    bool assetLoadFailed = false;
    bool wireframe = false;
    bool showEnvironment = true;
    bool freeLookActive = options->camera.has_value();
    bool mouseCaptured = false;
    const auto setMouseCaptured = [&](bool enabled) {
        if (mouseCaptured == enabled) {
            return true;
        }
        if (!SDL_SetWindowRelativeMouseMode(window, enabled)) {
            spdlog::warn("Unable to {} relative mouse mode: {}", enabled ? "enable" : "disable",
                         SDL_GetError());
            return false;
        }
        mouseCaptured = enabled;
        return true;
    };
    std::uint32_t renderedFrames{};
    std::optional<arsenal::SceneLoadStage> reportedLoadStage;
    std::vector<double> framePacingMilliseconds;
    arsenal::app::FpsCounter fpsCounter;
    std::optional<arsenal::app::FpsCounter::Sample> displayedFps;
    std::string titleStatus;
    const auto refreshTitle = [&] {
        if (options->headless) {
            return;
        }
        std::string title = "Arsenal";
        if (!titleStatus.empty()) {
            title += " - " + titleStatus;
        }
        if (displayedFps) {
            title += std::format(" - {:.0f} FPS ({:.2f} ms)", displayedFps->framesPerSecond,
                                 displayedFps->averageFrameMilliseconds);
        }
        SDL_SetWindowTitle(window, title.c_str());
    };
    auto previousFrameStart = std::chrono::steady_clock::now();
    while (running && (options->frames == 0 || renderedFrames < options->frames)) {
        const auto frameStart = std::chrono::steady_clock::now();
        const float deltaSeconds =
            renderedFrames == 0 ? 0.0F
                                : std::chrono::duration<float>(frameStart - previousFrameStart).count();
        if (renderedFrames != 0) {
            framePacingMilliseconds.push_back(
                std::chrono::duration<double, std::milli>(frameStart - previousFrameStart).count());
        }
        previousFrameStart = frameStart;
        if (const auto fps = fpsCounter.tick(frameStart)) {
            displayedFps = fps;
            refreshTitle();
        }
        bool cameraCut = false;
        float yawDeltaRadians = 0.0F;
        float pitchDeltaRadians = 0.0F;
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (event.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) {
                renderer.resize({static_cast<std::uint32_t>(event.window.data1),
                                 static_cast<std::uint32_t>(event.window.data2)});
            } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
                       event.key.scancode == SDL_SCANCODE_F1) {
                wireframe = !wireframe;
                spdlog::info("Wireframe overlay {}", wireframe ? "enabled" : "disabled");
            } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
                       event.key.scancode == SDL_SCANCODE_F2) {
                showEnvironment = !showEnvironment;
                spdlog::info("Environment background {}", showEnvironment ? "visible" : "hidden");
            } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
                       event.key.scancode == SDL_SCANCODE_ESCAPE && mouseCaptured) {
                if (setMouseCaptured(false)) {
                    spdlog::info("Freelook mouse released");
                }
            } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
                       event.key.scancode == SDL_SCANCODE_HOME) {
                freeLookActive = false;
                cameraCut = true;
                setMouseCaptured(false);
                spdlog::info("Camera reset to orbit mode");
            } else if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN && event.button.button == SDL_BUTTON_RIGHT) {
                const bool capture = !mouseCaptured;
                if (setMouseCaptured(capture)) {
                    freeLookActive = true;
                    spdlog::info("Freelook mouse {}", capture ? "captured" : "released");
                }
            } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
                       event.key.scancode == SDL_SCANCODE_F3 && overlayUi) {
                menuOpen = !menuOpen;
                if (menuOpen) {
                    setMouseCaptured(false);
                }
            } else if (event.type == SDL_EVENT_MOUSE_MOTION && !mouseCaptured) {
                const float density = SDL_GetWindowPixelDensity(window);
                uiInput.mouse = {event.motion.x * density, event.motion.y * density};
            } else if ((event.type == SDL_EVENT_MOUSE_BUTTON_DOWN || event.type == SDL_EVENT_MOUSE_BUTTON_UP) &&
                       event.button.button == SDL_BUTTON_LEFT) {
                const float density = SDL_GetWindowPixelDensity(window);
                uiInput.mouse = {event.button.x * density, event.button.y * density};
                uiInput.mouseDown = event.type == SDL_EVENT_MOUSE_BUTTON_DOWN;
                uiInput.mousePressed |= uiInput.mouseDown;
            } else if (event.type == SDL_EVENT_MOUSE_WHEEL && !mouseCaptured) {
                uiInput.wheelSteps += event.wheel.y;
            } else if (event.type == SDL_EVENT_MOUSE_MOTION && mouseCaptured) {
                constexpr float kMouseSensitivityRadians = 0.0025F;
                yawDeltaRadians -= event.motion.xrel * kMouseSensitivityRadians;
                pitchDeltaRadians -= event.motion.yrel * kMouseSensitivityRadians;
            } else if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
                setMouseCaptured(false);
            }
        }

        if (sceneLoad && !sceneLoadComplete) {
            auto status = renderer.sceneLoadStatus(sceneLoad);
            if (!status) {
                std::cerr << status.error().toJson() << '\n';
                assetLoadFailed = true;
                break;
            }
            if (!reportedLoadStage || *reportedLoadStage != status->stage) {
                reportedLoadStage = status->stage;
                spdlog::info("Scene load: {} ({:.0f}%)", status->message, status->progress * 100.0F);
                if (!status->isComplete()) {
                    titleStatus = status->message;
                    refreshTitle();
                }
            }
            if (status->isPlayable() && !sceneReady) {
                scene = status->scene;
                sceneReady = true;
                cameraCut = true;
                spdlog::info("Scene is playable; detailed pages continue streaming");
            }
            if (status->stage == arsenal::SceneLoadStage::Ready) {
                sceneLoadComplete = true;
                titleStatus.clear();
                refreshTitle();
                if (status->residentPages == status->totalPages) {
                    spdlog::info("Scene is fully resident");
                } else {
                    spdlog::warn("Scene is playable with {}/{} pages resident; optional detail pages "
                                 "were unavailable",
                                 status->residentPages, status->totalPages);
                }
            } else if (status->stage == arsenal::SceneLoadStage::Failed) {
                if (status->error) {
                    std::cerr << status->error->toJson() << '\n';
                } else {
                    std::cerr << "Scene loading failed without a diagnostic\n";
                }
                assetLoadFailed = true;
                break;
            } else if (status->stage == arsenal::SceneLoadStage::Cancelled) {
                spdlog::info("Scene loading cancelled");
                assetLoadFailed = true;
                break;
            }
        }

        float moveForward = 0.0F;
        float moveRight = 0.0F;
        float moveUp = 0.0F;
        float speedMultiplier = 1.0F;
        if ((SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS) != 0) {
            const bool* keyboard = SDL_GetKeyboardState(nullptr);
            moveForward = (keyboard[SDL_SCANCODE_W] ? 1.0F : 0.0F) - (keyboard[SDL_SCANCODE_S] ? 1.0F : 0.0F);
            moveRight = (keyboard[SDL_SCANCODE_D] ? 1.0F : 0.0F) - (keyboard[SDL_SCANCODE_A] ? 1.0F : 0.0F);
            moveUp = (keyboard[SDL_SCANCODE_SPACE] ? 1.0F : 0.0F) -
                     ((keyboard[SDL_SCANCODE_LCTRL] || keyboard[SDL_SCANCODE_RCTRL]) ? 1.0F : 0.0F);
            speedMultiplier = (keyboard[SDL_SCANCODE_LSHIFT] || keyboard[SDL_SCANCODE_RSHIFT]) ? 4.0F : 1.0F;
            if (moveForward != 0.0F || moveRight != 0.0F || moveUp != 0.0F) {
                freeLookActive = true;
            }
        }
        std::span<const arsenal::OverlayQuad> overlay;
        if (menuOpen && overlayUi) {
            int width = 0;
            int height = 0;
            SDL_GetWindowSizeInPixels(window, &width, &height);
            overlayUi->beginFrame(mouseCaptured ? arsenal::app::UiInput{} : uiInput);
            const arsenal::RenderScaleConfig current = renderer.renderScales();
            const arsenal::RenderScaleConfig requested =
                buildSettingsPanel(*overlayUi, uiScale, current, width, height, displayedFps);
            if (requested != current) {
                if (auto applied = renderer.setRenderScales(requested); !applied) {
                    spdlog::warn("Unable to apply render scales: {}", applied.error().message);
                }
            }
            overlay = overlayUi->quads();
        }
        uiInput.mousePressed = false;
        uiInput.wheelSteps = 0.0F;
        // renderedFrames only advances once the scene is ready, so the capture
        // lands on the same frame the loop is about to exit after.
        const bool captureThisFrame = options->screenshot && sceneReady &&
                                      (!options->benchmarkOutput || sceneLoadComplete) &&
                                      renderedFrames + 1 == options->frames;
        if (auto result = renderer.render({.scene = scene,
                                           .deltaSeconds = deltaSeconds,
                                           .camera = {.enabled = freeLookActive,
                                                      .moveForward = moveForward,
                                                      .moveRight = moveRight,
                                                      .moveUp = moveUp,
                                                      .yawDeltaRadians = yawDeltaRadians,
                                                      .pitchDeltaRadians = pitchDeltaRadians,
                                                      .speedMultiplier = speedMultiplier},
                                           .cameraCut = cameraCut,
                                           .wireframe = wireframe,
                                           .showEnvironment = showEnvironment,
                                           .overlay = overlay,
                                           .screenshotPath = captureThisFrame
                                                                 ? options->screenshot
                                                                 : std::nullopt});
            !result) {
            std::cerr << result.error().toJson() << '\n';
            renderFailed = true;
            break;
        }
        if (sceneReady && (!options->benchmarkOutput || sceneLoadComplete)) {
            ++renderedFrames;
        }
        SDL_Delay(1);
    }

    if (options->benchmarkOutput) {
        const arsenal::RendererMetrics metrics = renderer.metrics();
        const double memoryPercent = metrics.gpuMemoryBudgetBytes == 0
                                         ? 0.0
                                         : 100.0 * static_cast<double>(metrics.gpuMemoryUsageBytes) /
                                               static_cast<double>(metrics.gpuMemoryBudgetBytes);
        std::error_code directoryError;
        if (const auto parent = options->benchmarkOutput->parent_path(); !parent.empty()) {
            std::filesystem::create_directories(parent, directoryError);
        }
        std::ofstream stream(*options->benchmarkOutput);
        if (directoryError || !stream) {
            std::cerr << "Unable to create benchmark output: "
                      << (directoryError ? directoryError.message() : options->benchmarkOutput->string())
                      << '\n';
            renderFailed = true;
        }
        stream << std::fixed << std::setprecision(4);
        stream << "{\n"
               << "  \"status\": \"" << (renderFailed ? "runtime-error" : "modern-vulkan-vertical-slice")
               << "\",\n"
               << "  \"device\": {\n"
               << "    \"name\": ";
        writeJsonString(stream, capabilities.deviceName);
        stream << ",\n    \"uuid\": ";
        writeJsonString(stream, capabilities.deviceUuid);
        stream << ",\n"
               << "    \"apiVersion\": " << capabilities.apiVersion << ",\n"
               << "    \"driverVersion\": " << capabilities.driverVersion << ",\n"
               << "    \"queues\": {\"graphics\": " << capabilities.graphicsQueueFamily
               << ", \"compute\": " << capabilities.computeQueueFamily
               << ", \"transfer\": " << capabilities.transferQueueFamily << "},\n"
               << "    \"enabledExtensions\": ";
        writeJsonArray(stream, capabilities.enabledExtensions);
        stream << ",\n    \"enabledFeatures\": ";
        writeJsonArray(stream, capabilities.enabledFeatures);
        stream << "\n  },\n"
               << "  \"frames\": " << renderedFrames << ",\n"
               << "  \"targetFrameMilliseconds\": " << config.targetFrameMilliseconds << ",\n"
               << "  \"renderScale\": " << metrics.renderScale << ",\n"
               << "  \"raster\": {\"mode\": \""
               << (config.raster.mode == arsenal::RasterMode::Mesh      ? "mesh"
                   : config.raster.mode == arsenal::RasterMode::Compute ? "compute"
                                                                        : "hybrid")
               << "\", \"trianglePixels\": " << config.raster.trianglePixels
               << ", \"clusterPixels\": " << config.raster.clusterPixels << "},\n"
               << "  \"drawList\": {\"visibleInstances\": " << metrics.drawListVisibleInstances
               << ", \"batches\": " << metrics.drawListBatches << ", \"draws\": " << metrics.drawListDraws
               << "},\n"
               << "  \"exposureEv\": " << metrics.exposureEv << ",\n"
               << "  \"environmentCacheHit\": " << (metrics.environmentCacheHit ? "true" : "false") << ",\n"
               << "  \"shadowRayCount\": " << metrics.shadowRayCount << ",\n"
               << "  \"accelerationStructures\": {\"blasBytes\": " << metrics.blasMemoryBytes
               << ", \"tlasBytes\": " << metrics.tlasMemoryBytes
               << ", \"buildMilliseconds\": " << metrics.accelerationStructureBuildMilliseconds << "},\n"
               << "  \"assetStreaming\": {\n"
               << "    \"residentPages\": " << metrics.streamingPagesResident << ",\n"
               << "    \"totalPages\": " << metrics.streamingPagesTotal << ",\n"
               << "    \"bytesRead\": " << metrics.streamingBytesRead << ",\n"
               << "    \"bytesUploaded\": " << metrics.streamingBytesUploaded << ",\n"
               << "    \"queueDepth\": " << metrics.streamingQueueDepth << ",\n"
               << "    \"stagingBytesUsed\": " << metrics.stagingBytesUsed << ",\n"
               << "    \"ioMilliseconds\": " << metrics.streamingIoMilliseconds << ",\n"
               << "    \"decodeMilliseconds\": " << metrics.streamingDecodeMilliseconds << ",\n"
               << "    \"uploadMilliseconds\": " << metrics.streamingUploadMilliseconds << ",\n"
               << "    \"timeToPlayableMilliseconds\": " << metrics.timeToPlayableMilliseconds << ",\n"
               << "    \"timeToResidentMilliseconds\": " << metrics.timeToResidentMilliseconds << "\n"
               << "  },\n"
               << "  \"gpuPassMilliseconds\": {\n"
               << "    \"visibilityP50\": " << percentile(metrics.visibilityMilliseconds, 0.50) << ",\n"
               << "    \"visibilityP95\": " << percentile(metrics.visibilityMilliseconds, 0.95) << ",\n"
               << "    \"pbrAndRayShadowP95\": " << percentile(metrics.pbrShadowMilliseconds, 0.95) << ",\n"
               << "    \"rayTracedReflectionsP95\": " << percentile(metrics.reflectionMilliseconds, 0.95) << ",\n"
               << "    \"splitRadianceCascadesP95\": "
               << percentile(metrics.globalIlluminationMilliseconds, 0.95) << ",\n"
               << "    \"splitRadianceCascadesMiB\": "
               << static_cast<double>(metrics.globalIlluminationBytes) / (1024.0 * 1024.0) << ",\n"
               << "    \"splitRadianceCascadesPeakProbes\": [" << metrics.globalIlluminationPeakProbes[0] << ", "
               << metrics.globalIlluminationPeakProbes[1] << ", " << metrics.globalIlluminationPeakProbes[2] << ", "
               << metrics.globalIlluminationPeakProbes[3] << "],\n"
               << "    \"splitRadianceCascadesOverflowFrames\": " << metrics.globalIlluminationOverflowFrames
               << ",\n"
               << "    \"transparentP95\": " << percentile(metrics.transparentMilliseconds, 0.95) << ",\n"
               << "    \"exposureP95\": " << percentile(metrics.exposureMilliseconds, 0.95) << ",\n"
               << "    \"smaaP95\": " << percentile(metrics.smaaMilliseconds, 0.95) << ",\n"
               << "    \"presentationP95\": " << percentile(metrics.presentationMilliseconds, 0.95) << "\n"
               << "  },\n"
               << "  \"cpuSubmissionMilliseconds\": {\n"
               << "    \"samples\": " << metrics.cpuSubmissionMilliseconds.size() << ",\n"
               << "    \"p50\": " << percentile(metrics.cpuSubmissionMilliseconds, 0.50) << ",\n"
               << "    \"p95\": " << percentile(metrics.cpuSubmissionMilliseconds, 0.95) << ",\n"
               << "    \"p99\": " << percentile(metrics.cpuSubmissionMilliseconds, 0.99) << "\n"
               << "  },\n"
               << "  \"gpuFrameMilliseconds\": {\n"
               << "    \"samples\": " << metrics.gpuFrameMilliseconds.size() << ",\n"
               << "    \"p50\": " << percentile(metrics.gpuFrameMilliseconds, 0.50) << ",\n"
               << "    \"p95\": " << percentile(metrics.gpuFrameMilliseconds, 0.95) << ",\n"
               << "    \"p99\": " << percentile(metrics.gpuFrameMilliseconds, 0.99) << "\n"
               << "  },\n"
               << "  \"framePacingMilliseconds\": {\n"
               << "    \"samples\": " << framePacingMilliseconds.size() << ",\n"
               << "    \"p50\": " << percentile(framePacingMilliseconds, 0.50) << ",\n"
               << "    \"p95\": " << percentile(framePacingMilliseconds, 0.95) << ",\n"
               << "    \"p99\": " << percentile(framePacingMilliseconds, 0.99) << "\n"
               << "  },\n"
               << "  \"gpuMemory\": {\n"
               << "    \"usageBytes\": " << metrics.gpuMemoryUsageBytes << ",\n"
               << "    \"budgetBytes\": " << metrics.gpuMemoryBudgetBytes << ",\n"
               << "    \"budgetPercent\": " << memoryPercent << "\n"
               << "  }\n"
               << "}\n";
        if (!stream) {
            std::cerr << "Failed while writing benchmark output: " << options->benchmarkOutput->string()
                      << '\n';
            renderFailed = true;
        }
    }

    setMouseCaptured(false);
    renderer.shutdown();
    SDL_DestroyWindow(window);
    SDL_Quit();
    return assetLoadFailed ? 3 : (renderFailed ? 4 : 0);
}
