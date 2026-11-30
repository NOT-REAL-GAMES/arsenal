#include "arsenal/renderer.hpp"
#include "arsenal/asset_cache.hpp"
#include "arsenal/frame_pipeline.hpp"
#include "arsenal/gltf_cooker.hpp"

#include "renderer/vulkan/vulkan_context.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <exception>
#include <mutex>
#include <optional>
#include <sstream>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

#include <spdlog/spdlog.h>

namespace arsenal {
namespace {

[[nodiscard]] std::string escapeJson(std::string_view text) {
    std::string output;
    output.reserve(text.size());
    for (const char character : text) {
        switch (character) {
        case '\\':
            output += "\\\\";
            break;
        case '"':
            output += "\\\"";
            break;
        case '\n':
            output += "\\n";
            break;
        case '\r':
            output += "\\r";
            break;
        case '\t':
            output += "\\t";
            break;
        default:
            output += character;
            break;
        }
    }
    return output;
}

struct PreparedScenePath {
    std::filesystem::path path;
    bool cacheHit{};
};

[[nodiscard]] std::expected<PreparedScenePath, RendererError>
prepareScenePath(const std::filesystem::path& path) {
    std::error_code fileError;
    if (!std::filesystem::is_regular_file(path, fileError)) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             fileError ? "unable to inspect scene: " + fileError.message()
                                                       : "scene does not exist: " + path.string()});
    }

    std::error_code pathError;
    const std::filesystem::path source = std::filesystem::canonical(path, pathError);
    if (pathError) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "unable to resolve scene path: " + pathError.message()});
    }
    std::string extension = source.extension().string();
    std::ranges::transform(extension, extension.begin(),
                           [](unsigned char value) { return static_cast<char>(std::tolower(value)); });

    PreparedScenePath result{source, true};
    if (extension == ".gltf" || extension == ".glb") {
        const std::filesystem::path cache =
            source.parent_path() / ".arsenal-cache" / (source.filename().string() + ".arse");
        auto cooked = assets::cookGltf(source, cache);
        if (!cooked) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "unable to cook scene: " + cooked.error()});
        }
        result.path = cache;
        result.cacheHit = cooked->cacheHit;
        spdlog::info("{} scene cache {}", cooked->cacheHit ? "Using" : "Built", cache.string());
    } else if (extension == ".arsn") {
        // The old extension: every .arsn predates the instanced mesh format, so it cannot load.
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             ".arsn packages are from an older Arsenal; cook the source "
                                             "glTF again to a .arse package"});
    } else if (extension == ".arse") {
        auto cache = assets::inspect(source);
        if (!cache) {
            return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                 "unable to inspect scene cache: " + cache.error()});
        }
        const bool hasScene = std::ranges::any_of(cache->chunks, [](const assets::CacheChunk& chunk) {
            return chunk.type == assets::ChunkType::Scene;
        });
        const bool hasMeshes = std::ranges::any_of(cache->chunks, [](const assets::CacheChunk& chunk) {
            return chunk.type == assets::ChunkType::Meshes;
        });
        const bool hasRayTracing = std::ranges::any_of(cache->chunks, [](const assets::CacheChunk& chunk) {
            return chunk.type == assets::ChunkType::RayTracing;
        });
        if (!hasScene || !hasMeshes || !hasRayTracing) {
            return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                 "scene cache does not contain scene, mesh, and RT pages"});
        }
    } else {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "scene must be .gltf, .glb, or .arse"});
    }
    return result;
}

[[nodiscard]] std::string_view sceneLoadMessage(SceneLoadStage stage) {
    switch (stage) {
    case SceneLoadStage::Queued:
        return "Queued";
    case SceneLoadStage::Cooking:
        return "Cooking and validating scene cache";
    case SceneLoadStage::Opening:
        return "Opening scene manifest";
    case SceneLoadStage::ReadingCritical:
        return "Reading critical scene pages";
    case SceneLoadStage::UploadingCritical:
        return "Uploading critical textures and geometry";
    case SceneLoadStage::BuildingAccelerationStructures:
        return "Building acceleration structures";
    case SceneLoadStage::Playable:
        return "Playable";
    case SceneLoadStage::Streaming:
        return "Streaming detailed texture mips";
    case SceneLoadStage::Ready:
        return "Ready";
    case SceneLoadStage::Failed:
        return "Failed";
    case SceneLoadStage::Cancelled:
        return "Cancelled";
    }
    return "Unknown";
}

} // namespace

class Renderer::Impl {
  public:
    struct LoadedScene {
        std::filesystem::path path;
        vulkan::SceneBinding binding;
    };

    struct AsyncScenePayload {
        std::filesystem::path path;
        vulkan::SceneBinding binding;
    };

    struct SceneLoadJob {
        std::filesystem::path source;
        std::atomic<SceneLoadStage> stage{SceneLoadStage::Queued};
        std::atomic<float> progress{};
        std::atomic<SceneLoadPriority> priority{SceneLoadPriority::Foreground};
        SceneLoadOptions options;
        mutable std::mutex resultMutex;
        std::optional<AsyncScenePayload> payload;
        std::optional<RendererError> error;
        std::uint64_t residentPages{};
        std::uint64_t totalPages{};
        std::uint64_t residentBytes{};
        std::uint64_t totalBytes{};
        std::uint64_t pagesRead{};
        std::uint64_t storedBytesRead{};
        double ioMilliseconds{};
        double decodeMilliseconds{};
        double uploadMilliseconds{};
        double blasMilliseconds{};
        double tlasMilliseconds{};
        std::chrono::steady_clock::time_point started{std::chrono::steady_clock::now()};
        double timeToPlayableMilliseconds{};
        double timeToResidentMilliseconds{};
        std::jthread worker;
        SceneHandle publishedScene;
    };

    vulkan::VulkanContext context;
    mutable std::mutex contextMutex;
    RendererCapabilities capabilities;
    RendererConfig config;
    HandlePool<LoadedScene, SceneTag> scenes;
    HandlePool<std::unique_ptr<SceneLoadJob>, SceneLoadTag> sceneLoads;
    std::vector<SceneLoadHandle> activeSceneLoads;
    std::optional<FramePipelinePlan> framePlan;
    std::atomic_uint64_t pendingResize{};
    std::atomic_uint64_t submittedFrameSerial{};
    float orbitRadians{0.78539816339F};
    bool initialized{};

    void stopSceneLoads() {
        for (const SceneLoadHandle handle : activeSceneLoads) {
            if (auto* slot = sceneLoads.get(handle); slot != nullptr && *slot != nullptr) {
                (*slot)->worker.request_stop();
            }
        }
        for (const SceneLoadHandle handle : activeSceneLoads) {
            if (auto* slot = sceneLoads.get(handle);
                slot != nullptr && *slot != nullptr && (*slot)->worker.joinable()) {
                (*slot)->worker.join();
            }
        }
    }
};

std::string RendererError::toJson() const {
    std::ostringstream stream;
    stream << "{\n  \"code\": " << static_cast<unsigned>(code) << ",\n"
           << "  \"message\": \"" << escapeJson(message) << "\",\n"
           << "  \"device\": \"" << escapeJson(deviceName) << "\",\n"
           << "  \"driverVersion\": " << driverVersion << ",\n"
           << "  \"missingRequirements\": [";
    for (std::size_t index = 0; index < missingRequirements.size(); ++index) {
        const RequirementIssue& issue = missingRequirements[index];
        stream << (index == 0 ? "\n" : ",\n") << "    {\"category\": \"" << escapeJson(issue.category)
               << "\", "
               << "\"name\": \"" << escapeJson(issue.name) << "\", "
               << "\"detail\": \"" << escapeJson(issue.detail) << "\"}";
    }
    if (!missingRequirements.empty()) {
        stream << '\n';
    }
    stream << "  ]\n}";
    return stream.str();
}

bool isValidRenderScales(const RenderScaleConfig& scales) {
    return std::ranges::all_of(std::array{scales.reflections, scales.globalIllumination, scales.shadows,
                                          scales.refraction},
                               [](float scale) {
                                   return std::isfinite(scale) && scale >= kMinimumEffectScale && scale <= 1.0F;
                               });
}

Renderer::Renderer() : impl_(std::make_unique<Impl>()) {}
Renderer::~Renderer() = default;
Renderer::Renderer(Renderer&&) noexcept = default;
Renderer& Renderer::operator=(Renderer&&) noexcept = default;

std::expected<void, RendererError> Renderer::initialize(SDL_Window* window, const RendererConfig& config) {
    if (impl_->initialized) {
        return std::unexpected(
            RendererError{RendererErrorCode::InvalidConfiguration, "renderer is already initialized"});
    }
    if (config.framesInFlight != 2 || config.minimumRenderScale <= 0.0F ||
        config.minimumRenderScale > config.maximumRenderScale || config.maximumRenderScale > 1.0F ||
        config.targetFrameMilliseconds <= 0.0F || !std::isfinite(config.environment.intensity) ||
        config.environment.intensity < 0.0F || !std::isfinite(config.environment.rotationRadians) ||
        !std::isfinite(config.exposure.compensationEv) || !std::isfinite(config.exposure.minimumEv) ||
        !std::isfinite(config.exposure.maximumEv) || config.exposure.minimumEv > config.exposure.maximumEv ||
        !std::isfinite(config.exposure.brightenSpeed) || config.exposure.brightenSpeed <= 0.0F ||
        !std::isfinite(config.exposure.darkenSpeed) || config.exposure.darkenSpeed <= 0.0F ||
        !std::isfinite(config.sun.intensity) || config.sun.intensity < 0.0F ||
        config.streaming.workerThreads > 8 ||
        (config.streaming.workerThreads != 0 && config.streaming.workerThreads < 2) ||
        config.streaming.stagingBytes < 4ULL * 1024ULL * 1024ULL ||
        config.streaming.foregroundUploadBytesPerFrame == 0 ||
        config.streaming.backgroundUploadBytesPerFrame == 0 ||
        config.streaming.initialMipTailDimension == 0 ||
        !std::ranges::all_of(
            config.sun.directionToLight, [](float value) { return std::isfinite(value); }) ||
        !std::ranges::all_of(
            config.sun.color, [](float value) { return std::isfinite(value) && value >= 0.0F; })) {
        return std::unexpected(
            RendererError{RendererErrorCode::InvalidConfiguration,
                          "invalid renderer, environment, exposure, or sun configuration"});
    }
    const float sunLengthSquared = config.sun.directionToLight[0] * config.sun.directionToLight[0] +
                                   config.sun.directionToLight[1] * config.sun.directionToLight[1] +
                                   config.sun.directionToLight[2] * config.sun.directionToLight[2];
    if (sunLengthSquared < 1.0e-8F) {
        return std::unexpected(
            RendererError{RendererErrorCode::InvalidConfiguration, "sun direction must be non-zero"});
    }
    if (config.reflections.maximumHistoryFrames == 0 || config.reflections.maximumHistoryFrames > 256 ||
        !std::isfinite(config.reflections.fireflyLuminance) || config.reflections.fireflyLuminance <= 0.0F ||
        !std::isfinite(config.reflections.historyClampSigma) || config.reflections.historyClampSigma <= 0.0F) {
        return std::unexpected(RendererError{
            RendererErrorCode::InvalidConfiguration,
            "reflection history must be 1-256 frames and the firefly and clamp limits must be positive"});
    }
    if (!std::isfinite(config.globalIllumination.probeSpacingPixels) ||
        config.globalIllumination.probeSpacingPixels < 4.0F || config.globalIllumination.probeSpacingPixels > 128.0F ||
        !std::isfinite(config.globalIllumination.baseIntervalSpacings) ||
        config.globalIllumination.baseIntervalSpacings <= 0.0F ||
        !std::isfinite(config.globalIllumination.fireflyLuminance) ||
        config.globalIllumination.fireflyLuminance <= 0.0F || config.globalIllumination.maximumHistoryFrames == 0 ||
        !std::isfinite(config.globalIllumination.maximumSpecularScale) ||
        config.globalIllumination.maximumSpecularScale < 1.0F) {
        return std::unexpected(RendererError{
            RendererErrorCode::InvalidConfiguration,
            "GI probe spacing must be 4-128 pixels, the interval, firefly and history limits positive, and the "
            "specular scale at least 1"});
    }
    if (!isValidRenderScales(config.scales)) {
        return std::unexpected(RendererError{RendererErrorCode::InvalidConfiguration,
                                             "every effect resolution scale must be between 0.125 and 1"});
    }
    if (config.environment.path) {
        std::string extension = config.environment.path->extension().string();
        std::ranges::transform(extension, extension.begin(),
                               [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
        if (extension != ".hdr" || !std::filesystem::is_regular_file(*config.environment.path)) {
            return std::unexpected(
                RendererError{RendererErrorCode::InvalidConfiguration,
                              "environment must reference an existing Radiance .hdr file"});
        }
    }
    auto capabilities = impl_->context.initialize(window, config);
    if (!capabilities) {
        return std::unexpected(std::move(capabilities.error()));
    }
    impl_->capabilities = std::move(*capabilities);
    impl_->config = config;
    auto framePlan = buildFramePipelinePlan(
        {.outputExtent = config.outputExtent,
         .renderScale = config.maximumRenderScale,
         .animation = true,
         .rayTracing = true,
         .hdrPresentation = config.hdr == HdrMode::On && impl_->capabilities.hdrSurface});
    if (!framePlan) {
        impl_->context.shutdown();
        return std::unexpected(RendererError{RendererErrorCode::InvalidConfiguration,
                                             "unable to compile the frame graph: " + framePlan.error()});
    }
    impl_->framePlan = std::move(*framePlan);
    impl_->initialized = true;
    return {};
}

std::expected<SceneHandle, RendererError> Renderer::loadScene(const std::filesystem::path& path) {
    auto load = loadSceneAsync(path, {.priority = SceneLoadPriority::Foreground,
                                      .requireFullResidency = true});
    if (!load) {
        return std::unexpected(std::move(load.error()));
    }
    for (;;) {
        auto status = sceneLoadStatus(*load);
        if (!status) {
            return std::unexpected(std::move(status.error()));
        }
        if (status->stage == SceneLoadStage::Ready && status->scene) {
            return status->scene;
        }
        if (status->stage == SceneLoadStage::Failed) {
            return std::unexpected(status->error.value_or(RendererError{
                RendererErrorCode::AssetFailure, "scene load failed without an error report"}));
        }
        if (status->stage == SceneLoadStage::Cancelled) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "scene load was cancelled"});
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

std::expected<SceneLoadHandle, RendererError>
Renderer::loadSceneAsync(const std::filesystem::path& path, const SceneLoadOptions& options) {
    if (!impl_->initialized) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "renderer is not initialized"});
    }

    auto job = std::make_unique<Impl::SceneLoadJob>();
    job->source = path;
    job->options = options;
    job->priority.store(options.priority, std::memory_order_relaxed);
    const SceneLoadHandle handle = impl_->sceneLoads.emplace(std::move(job));
    if (!handle) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "scene load handle pool is exhausted"});
    }
    Impl::SceneLoadJob* const load = impl_->sceneLoads.get(handle)->get();
    Impl* const implementation = impl_.get();
    try {
        load->worker = std::jthread([implementation, load](std::stop_token stop) {
            const auto cancel = [&] {
                load->progress.store(1.0F, std::memory_order_relaxed);
                load->stage.store(SceneLoadStage::Cancelled, std::memory_order_release);
            };
            // Scene errors are raised deep in the asset and upload paths; name the device here.
            const auto withDevice = [&](RendererError error) {
                if (error.deviceName.empty()) {
                    error.deviceName = implementation->capabilities.deviceName;
                    error.driverVersion = implementation->capabilities.driverVersion;
                }
                return error;
            };
            const auto fail = [&](RendererError error) {
                {
                    std::lock_guard resultLock(load->resultMutex);
                    load->error = withDevice(std::move(error));
                }
                load->progress.store(1.0F, std::memory_order_relaxed);
                load->stage.store(SceneLoadStage::Failed, std::memory_order_release);
            };

            try {
                if (stop.stop_requested()) {
                    cancel();
                    return;
                }
                load->stage.store(SceneLoadStage::Cooking, std::memory_order_release);
                load->progress.store(0.05F, std::memory_order_relaxed);
                auto prepared = prepareScenePath(load->source);
                if (!prepared) {
                    fail(std::move(prepared.error()));
                    return;
                }
                if (stop.stop_requested()) {
                    cancel();
                    return;
                }

                load->stage.store(SceneLoadStage::Opening, std::memory_order_release);
                load->progress.store(0.10F, std::memory_order_relaxed);
                auto manifest = assets::inspect(prepared->path);
                if (!manifest) {
                    fail(RendererError{RendererErrorCode::AssetFailure,
                                       "unable to open scene manifest: " + manifest.error()});
                    return;
                }
                {
                    std::lock_guard resultLock(load->resultMutex);
                    for (const assets::CacheChunk& page : manifest->chunks) {
                        if (page.type == assets::ChunkType::Meshes ||
                            page.type == assets::ChunkType::RayTracing ||
                            page.type == assets::ChunkType::Textures) {
                            load->totalPages += 1;
                            load->totalBytes += page.uncompressedSize;
                        }
                    }
                }
                load->stage.store(SceneLoadStage::ReadingCritical, std::memory_order_release);
                load->progress.store(0.20F, std::memory_order_relaxed);
                auto preparedUpload =
                    implementation->context.prepareSceneCache(prepared->path, stop, false);
                if (!preparedUpload) {
                    if (stop.stop_requested()) {
                        cancel();
                        return;
                    }
                    fail(std::move(preparedUpload.error()));
                    return;
                }
                {
                    std::lock_guard resultLock(load->resultMutex);
                    load->ioMilliseconds = preparedUpload->ioMilliseconds;
                    load->decodeMilliseconds = preparedUpload->decodeMilliseconds;
                    load->pagesRead = preparedUpload->pagesRead;
                    load->storedBytesRead = preparedUpload->storedBytesRead;
                    load->residentPages = preparedUpload->pagesRead;
                    load->residentBytes = preparedUpload->meshBytes.size() +
                                          preparedUpload->rayTracingBytes.size() +
                                          preparedUpload->textureMetadata.size();
                    for (const auto& [assetId, bytes] : preparedUpload->texturePages) {
                        static_cast<void>(assetId);
                        load->residentBytes += bytes.size();
                    }
                }
                load->stage.store(SceneLoadStage::UploadingCritical, std::memory_order_release);
                load->progress.store(0.40F, std::memory_order_relaxed);
                const auto uploadStart = std::chrono::steady_clock::now();
                if (stop.stop_requested()) {
                    cancel();
                    return;
                }
                auto uploaded =
                    implementation->context.uploadSceneCache(std::move(*preparedUpload), stop);
                const auto uploadEnd = std::chrono::steady_clock::now();
                if (!uploaded) {
                    if (stop.stop_requested()) {
                        cancel();
                        return;
                    }
                    fail(std::move(uploaded.error()));
                    return;
                }
                load->stage.store(SceneLoadStage::BuildingAccelerationStructures,
                                  std::memory_order_release);
                load->progress.store(0.85F, std::memory_order_relaxed);
                const std::filesystem::path cachePath = prepared->path;
                {
                    std::lock_guard resultLock(load->resultMutex);
                    load->payload.emplace(Impl::AsyncScenePayload{cachePath, *uploaded});
                    load->uploadMilliseconds =
                        std::chrono::duration<double, std::milli>(uploadEnd - uploadStart).count();
                    load->timeToPlayableMilliseconds =
                        std::chrono::duration<double, std::milli>(uploadEnd - load->started).count();
                }
                load->stage.store(SceneLoadStage::Playable, std::memory_order_release);
                load->progress.store(0.90F, std::memory_order_relaxed);
                if (!load->options.requireFullResidency) {
                    load->priority.store(SceneLoadPriority::Background, std::memory_order_relaxed);
                }

                if (stop.stop_requested()) {
                    std::lock_guard resultLock(load->resultMutex);
                    load->timeToResidentMilliseconds = load->timeToPlayableMilliseconds;
                    load->stage.store(SceneLoadStage::Ready, std::memory_order_release);
                    load->progress.store(1.0F, std::memory_order_relaxed);
                    return;
                }
                load->stage.store(SceneLoadStage::Streaming, std::memory_order_release);
                load->progress.store(0.95F, std::memory_order_relaxed);
                const vulkan::SceneBinding streamedScene = *uploaded;
                auto textureDetails =
                    implementation->context.prepareSceneTextureDetails(cachePath, stop);
                if (textureDetails) {
                    const std::uint64_t detailPages = textureDetails->pagesRead;
                    const std::uint64_t detailStoredBytes = textureDetails->storedBytesRead;
                    const double detailIo = textureDetails->ioMilliseconds;
                    const double detailDecode = textureDetails->decodeMilliseconds;
                    {
                        std::lock_guard resultLock(load->resultMutex);
                        load->ioMilliseconds += detailIo;
                        load->decodeMilliseconds += detailDecode;
                        load->pagesRead += detailPages;
                        load->storedBytesRead += detailStoredBytes;
                    }
                    bool detailComplete = textureDetails->texturePages.empty();
                    while (!detailComplete && !stop.stop_requested()) {
                        const SceneLoadPriority priority =
                            load->priority.load(std::memory_order_relaxed);
                        const std::uint64_t uploadBudget =
                            priority == SceneLoadPriority::Foreground
                                ? implementation->config.streaming.foregroundUploadBytesPerFrame
                                : implementation->config.streaming.backgroundUploadBytesPerFrame;
                        const std::uint64_t uploadFrame =
                            implementation->submittedFrameSerial.load(std::memory_order_acquire);
                        const auto detailUploadStart = std::chrono::steady_clock::now();
                        auto detailUpload = implementation->context.uploadSceneTextureDetails(
                            streamedScene, *textureDetails, uploadBudget, stop);
                        const auto detailUploadEnd = std::chrono::steady_clock::now();
                        if (!detailUpload) {
                            if (!stop.stop_requested()) {
                                std::lock_guard resultLock(load->resultMutex);
                                load->error = withDevice(std::move(detailUpload.error()));
                            }
                            break;
                        }
                        {
                            std::lock_guard resultLock(load->resultMutex);
                            load->residentPages =
                                std::min(load->totalPages,
                                         load->residentPages + detailUpload->pages);
                            load->residentBytes =
                                std::min(load->totalBytes,
                                         load->residentBytes + detailUpload->bytes);
                            load->uploadMilliseconds +=
                                std::chrono::duration<double, std::milli>(detailUploadEnd -
                                                                          detailUploadStart)
                                    .count();
                        }
                        detailComplete = detailUpload->fullyResident;
                        if (detailUpload->bytes == 0) {
                            break;
                        }
                        if (!detailComplete) {
                            // Admit at most one batch per presented frame. The short timeout keeps
                            // the blocking loadScene convenience wrapper progressing when no frame
                            // loop is active.
                            const auto deadline = std::chrono::steady_clock::now() +
                                                  std::chrono::milliseconds(16);
                            while (!stop.stop_requested() &&
                                   implementation->submittedFrameSerial.load(
                                       std::memory_order_acquire) <= uploadFrame &&
                                   std::chrono::steady_clock::now() < deadline) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            }
                        }
                    }
                } else if (!stop.stop_requested()) {
                    std::lock_guard resultLock(load->resultMutex);
                    load->error = withDevice(std::move(textureDetails.error()));
                }
                {
                    std::lock_guard resultLock(load->resultMutex);
                    load->timeToResidentMilliseconds =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - load->started)
                            .count();
                    if (!load->error && load->residentPages == load->totalPages) {
                        load->residentBytes = load->totalBytes;
                    }
                }
                load->progress.store(1.0F, std::memory_order_relaxed);
                load->stage.store(SceneLoadStage::Ready, std::memory_order_release);
            } catch (const std::exception& error) {
                fail(RendererError{RendererErrorCode::AssetFailure,
                                   "scene load worker failed: " + std::string(error.what())});
            } catch (...) {
                fail(RendererError{RendererErrorCode::AssetFailure,
                                   "scene load worker failed with an unknown exception"});
            }
        });
    } catch (const std::system_error& error) {
        [[maybe_unused]] const bool destroyed = impl_->sceneLoads.destroy(handle);
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          "unable to start the scene load worker: " + std::string(error.what())});
    }
    impl_->activeSceneLoads.push_back(handle);
    return handle;
}

std::expected<SceneLoadStatus, RendererError> Renderer::sceneLoadStatus(SceneLoadHandle handle) {
    if (!impl_->initialized) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "renderer is not initialized"});
    }
    auto* slot = impl_->sceneLoads.get(handle);
    if (slot == nullptr || *slot == nullptr) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure, "invalid scene load handle"});
    }
    Impl::SceneLoadJob& load = **slot;
    SceneLoadStatus status;
    status.stage = load.stage.load(std::memory_order_acquire);
    status.progress = load.progress.load(std::memory_order_relaxed);
    status.message = sceneLoadMessage(status.stage);
    std::lock_guard resultLock(load.resultMutex);
    const bool publishable = status.stage == SceneLoadStage::Playable ||
                             status.stage == SceneLoadStage::Streaming ||
                             status.stage == SceneLoadStage::Ready;
    if (publishable && !load.publishedScene) {
        if (!load.payload) {
            load.error.emplace(RendererError{RendererErrorCode::RuntimeFailure,
                                             "scene load completed without a GPU scene payload"});
            load.stage.store(SceneLoadStage::Failed, std::memory_order_release);
            status.stage = SceneLoadStage::Failed;
            status.message = sceneLoadMessage(status.stage);
        } else {
            load.publishedScene = impl_->scenes.emplace(
                Impl::LoadedScene{std::move(load.payload->path), load.payload->binding});
            if (!load.publishedScene) {
                load.error.emplace(
                    RendererError{RendererErrorCode::RuntimeFailure, "scene handle pool is exhausted"});
                load.stage.store(SceneLoadStage::Failed, std::memory_order_release);
                status.stage = SceneLoadStage::Failed;
                status.message = sceneLoadMessage(status.stage);
            }
        }
    }
    status.scene = load.publishedScene;
    status.error = load.error;
    status.residentPages = load.residentPages;
    status.totalPages = load.totalPages;
    status.residentBytes = load.residentBytes;
    status.totalBytes = load.totalBytes;
    status.ioMilliseconds = load.ioMilliseconds;
    status.decodeMilliseconds = load.decodeMilliseconds;
    status.uploadMilliseconds = load.uploadMilliseconds;
    status.blasMilliseconds = load.blasMilliseconds;
    status.tlasMilliseconds = load.tlasMilliseconds;
    return status;
}

std::expected<void, RendererError> Renderer::setSceneLoadPriority(SceneLoadHandle handle,
                                                                   SceneLoadPriority priority) {
    if (!impl_->initialized) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "renderer is not initialized"});
    }
    auto* slot = impl_->sceneLoads.get(handle);
    if (slot == nullptr || *slot == nullptr) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "invalid scene load handle"});
    }
    (*slot)->priority.store(priority, std::memory_order_release);
    return {};
}

std::expected<void, RendererError> Renderer::cancelSceneLoad(SceneLoadHandle handle) {
    if (!impl_->initialized) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "renderer is not initialized"});
    }
    auto* slot = impl_->sceneLoads.get(handle);
    if (slot == nullptr || *slot == nullptr) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "invalid scene load handle"});
    }
    Impl::SceneLoadJob& load = **slot;
    const SceneLoadStage stage = load.stage.load(std::memory_order_acquire);
    if (stage != SceneLoadStage::Ready && stage != SceneLoadStage::Failed &&
        stage != SceneLoadStage::Cancelled) {
        load.worker.request_stop();
    }
    return {};
}

std::expected<void, RendererError> Renderer::render(const FrameInput& input) {
    if (!impl_->initialized) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "renderer is not initialized"});
    }
    vulkan::SceneBinding binding;
    if (input.scene) {
        const Impl::LoadedScene* scene = impl_->scenes.get(input.scene);
        if (scene == nullptr) {
            return std::unexpected(
                RendererError{RendererErrorCode::RuntimeFailure, "frame references an invalid scene handle"});
        }
        binding = scene->binding;
    }
    std::unique_lock contextLock(impl_->contextMutex, std::try_to_lock);
    if (!contextLock.owns_lock()) {
        return {};
    }
    const std::uint64_t resize = impl_->pendingResize.exchange(0, std::memory_order_acq_rel);
    if (resize != 0) {
        const std::uint64_t packedExtent = resize - 1U;
        impl_->context.requestResize(
            {static_cast<std::uint32_t>(packedExtent >> 32U), static_cast<std::uint32_t>(packedExtent)});
    }
    if (!input.camera.enabled && std::isfinite(input.deltaSeconds) && input.deltaSeconds > 0.0F) {
        constexpr float kOrbitSpeedRadiansPerSecond = 0.25F;
        constexpr float kFullTurnRadians = 6.28318530718F;
        impl_->orbitRadians = std::fmod(impl_->orbitRadians + std::clamp(input.deltaSeconds, 0.0F, 0.1F) *
                                                                  kOrbitSpeedRadiansPerSecond,
                                        kFullTurnRadians);
    }
    auto rendered = impl_->context.renderFrame(binding, impl_->orbitRadians, input.camera, input.wireframe,
                                               input.showEnvironment, input.cameraCut,
                                               input.deltaSeconds, input.screenshotPath, input.overlay);
    if (rendered) {
        impl_->submittedFrameSerial.fetch_add(1, std::memory_order_release);
    }
    return rendered;
}

void Renderer::resize(Extent2D extent) {
    impl_->config.outputExtent = extent;
    if (extent.width != 0 && extent.height != 0) {
        auto framePlan = buildFramePipelinePlan(
            {.outputExtent = extent,
             .renderScale = impl_->config.maximumRenderScale,
             .animation = true,
             .rayTracing = true,
             .hdrPresentation = impl_->config.hdr == HdrMode::On && impl_->capabilities.hdrSurface});
        if (framePlan) {
            impl_->framePlan = std::move(*framePlan);
        }
    }
    const std::uint64_t packedExtent = (static_cast<std::uint64_t>(extent.width) << 32U) | extent.height;
    impl_->pendingResize.store(packedExtent + 1U, std::memory_order_release);
}

std::expected<void, RendererError> Renderer::setRenderScales(const RenderScaleConfig& scales) {
    if (!isValidRenderScales(scales)) {
        return std::unexpected(RendererError{RendererErrorCode::InvalidConfiguration,
                                             "every effect resolution scale must be between 0.125 and 1"});
    }
    impl_->config.scales = scales;
    if (impl_->initialized) {
        std::unique_lock contextLock(impl_->contextMutex);
        impl_->context.setRenderScales(scales);
    }
    return {};
}

RenderScaleConfig Renderer::renderScales() const {
    return impl_->config.scales;
}

std::expected<void, RendererError> Renderer::setOverlayAtlas(const OverlayAtlas& atlas) {
    if (!impl_->initialized) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure, "renderer is not initialized"});
    }
    if (atlas.width == 0 || atlas.height == 0 || atlas.width > 4096 || atlas.height > 4096 ||
        atlas.coverage.size() != static_cast<std::size_t>(atlas.width) * atlas.height) {
        return std::unexpected(RendererError{RendererErrorCode::InvalidConfiguration,
                                             "overlay atlas must be 1-4096 texels per side with one byte per texel"});
    }
    std::unique_lock contextLock(impl_->contextMutex);
    return impl_->context.setOverlayAtlas(atlas);
}

void Renderer::shutdown() {
    if (impl_) {
        impl_->stopSceneLoads();
        std::unique_lock contextLock(impl_->contextMutex);
        impl_->context.shutdown();
        impl_->initialized = false;
    }
}

bool Renderer::isInitialized() const {
    return impl_ && impl_->initialized;
}

const RendererCapabilities& Renderer::capabilities() const {
    return impl_->capabilities;
}

RendererMetrics Renderer::metrics() const {
    std::unique_lock contextLock(impl_->contextMutex, std::try_to_lock);
    RendererMetrics result = contextLock.owns_lock() ? impl_->context.metrics() : RendererMetrics{};
    if (!impl_->activeSceneLoads.empty()) {
        const SceneLoadHandle handle = impl_->activeSceneLoads.back();
        if (const auto* slot = impl_->sceneLoads.get(handle); slot != nullptr && *slot != nullptr) {
            const Impl::SceneLoadJob& load = **slot;
            std::lock_guard resultLock(load.resultMutex);
            result.streamingPagesResident = load.residentPages;
            result.streamingPagesTotal = load.totalPages;
            result.streamingQueueDepth =
                load.totalPages > load.residentPages ? load.totalPages - load.residentPages : 0;
            result.streamingBytesRead = load.storedBytesRead;
            result.streamingBytesUploaded = load.residentBytes;
            result.streamingIoMilliseconds = load.ioMilliseconds;
            result.streamingDecodeMilliseconds = load.decodeMilliseconds;
            result.streamingUploadMilliseconds = load.uploadMilliseconds;
            result.timeToPlayableMilliseconds = load.timeToPlayableMilliseconds;
            result.timeToResidentMilliseconds = load.timeToResidentMilliseconds;
        }
    }
    return result;
}

} // namespace arsenal
