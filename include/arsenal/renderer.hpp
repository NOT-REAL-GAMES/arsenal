#pragma once

#include "arsenal/handles.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct SDL_Window;

namespace arsenal {

struct Extent2D {
    std::uint32_t width{2560};
    std::uint32_t height{1440};
};

enum class HdrMode : std::uint8_t { Auto, Off, On };
enum class PresentPolicy : std::uint8_t { LowLatency, VSync, Uncapped };

struct EnvironmentConfig {
    std::optional<std::filesystem::path> path;
    float intensity{1.0F};
    float rotationRadians{};
};

struct ExposureConfig {
    bool automatic{true};
    float compensationEv{};
    float minimumEv{-8.0F};
    float maximumEv{16.0F};
    float brightenSpeed{3.0F};
    float darkenSpeed{1.0F};
};

struct DirectionalLightConfig {
    std::array<float, 3> directionToLight{0.35F, -0.45F, 0.82F};
    std::array<float, 3> color{1.0F, 0.956F, 0.916F};
    float intensity{3.0F};
    bool rayTracedShadows{true};
};

// Stochastic glossy reflections: one GGX-sampled ray per pixel against the scene TLAS, denoised
// temporally and spatially. When disabled, specular IBL comes from the prefiltered cubemap.
struct ReflectionConfig {
    bool rayTraced{true};
    // Upper bound on accumulated frames for fully rough surfaces; smoother surfaces use fewer
    // so reflections follow camera motion with less lag.
    std::uint32_t maximumHistoryFrames{32};
    // Luminance above which a single reflection sample is scaled down, suppressing fireflies.
    float fireflyLuminance{64.0F};
    // History is clamped to this many standard deviations around the local sample mean.
    float historyClampSigma{1.5F};
};

struct AssetStreamingConfig {
    std::uint32_t workerThreads{};
    std::uint64_t stagingBytes{256ULL * 1024ULL * 1024ULL};
    std::uint64_t foregroundUploadBytesPerFrame{64ULL * 1024ULL * 1024ULL};
    std::uint64_t backgroundUploadBytesPerFrame{8ULL * 1024ULL * 1024ULL};
    std::uint32_t initialMipTailDimension{128};
};

struct RendererConfig {
    Extent2D outputExtent{};
    bool validation{true};
    HdrMode hdr{HdrMode::Auto};
    PresentPolicy presentPolicy{PresentPolicy::LowLatency};
    float targetFrameMilliseconds{8.333F};
    float minimumRenderScale{0.67F};
    float maximumRenderScale{1.0F};
    std::uint32_t framesInFlight{2};
    EnvironmentConfig environment;
    ExposureConfig exposure;
    DirectionalLightConfig sun;
    ReflectionConfig reflections;
    AssetStreamingConfig streaming;
};

struct RequirementIssue {
    std::string category;
    std::string name;
    std::string detail;
};

enum class RendererErrorCode : std::uint8_t {
    InvalidConfiguration,
    LoaderUnavailable,
    InstanceCreationFailed,
    SurfaceCreationFailed,
    UnsupportedDevice,
    DeviceCreationFailed,
    AssetFailure,
    RuntimeFailure
};

struct RendererError {
    RendererErrorCode code{RendererErrorCode::RuntimeFailure};
    std::string message;
    std::string deviceName;
    std::uint32_t driverVersion{};
    std::vector<RequirementIssue> missingRequirements;

    [[nodiscard]] std::string toJson() const;
};

enum class SceneLoadStage : std::uint8_t {
    Queued,
    Cooking,
    Opening,
    ReadingCritical,
    UploadingCritical,
    BuildingAccelerationStructures,
    Playable,
    Streaming,
    Ready,
    Failed,
    Cancelled,
};

enum class SceneLoadPriority : std::uint8_t { Foreground, Background };

struct SceneLoadOptions {
    SceneLoadPriority priority{SceneLoadPriority::Foreground};
    bool requireFullResidency{};
};

struct SceneLoadStatus {
    SceneLoadStage stage{SceneLoadStage::Queued};
    float progress{};
    std::string message;
    SceneHandle scene;
    std::optional<RendererError> error;
    std::uint64_t residentPages{};
    std::uint64_t totalPages{};
    std::uint64_t residentBytes{};
    std::uint64_t totalBytes{};
    double ioMilliseconds{};
    double decodeMilliseconds{};
    double uploadMilliseconds{};
    double blasMilliseconds{};
    double tlasMilliseconds{};

    [[nodiscard]] bool isComplete() const {
        return stage == SceneLoadStage::Ready || stage == SceneLoadStage::Failed ||
               stage == SceneLoadStage::Cancelled;
    }

    [[nodiscard]] bool isPlayable() const {
        return scene && (stage == SceneLoadStage::Playable || stage == SceneLoadStage::Streaming ||
                         stage == SceneLoadStage::Ready);
    }
};

struct RendererCapabilities {
    std::string deviceName;
    std::string deviceUuid;
    std::vector<std::string> enabledExtensions;
    std::vector<std::string> enabledFeatures;
    std::uint32_t apiVersion{};
    std::uint32_t driverVersion{};
    std::uint32_t graphicsQueueFamily{};
    std::uint32_t computeQueueFamily{};
    std::uint32_t transferQueueFamily{};
    std::uint64_t resourceHeapMaximumBytes{};
    std::uint64_t samplerHeapMaximumBytes{};
    std::uint64_t resourceHeapAlignment{};
    std::uint64_t samplerHeapAlignment{};
    std::uint64_t resourceDescriptorStride{};
    std::uint64_t samplerDescriptorSize{};
    std::uint64_t resourceHeapReservedBytes{};
    std::uint64_t samplerHeapReservedBytes{};
    std::uint64_t maximumPushDataBytes{};
    std::uint64_t memoryBudgetBytes{};
    bool dedicatedCompute{};
    bool dedicatedTransfer{};
    bool hdrSurface{};
    bool presentWait{};
    bool memoryBudget{};
    bool deviceFault{};
};

struct FreeLookCameraInput {
    bool enabled{};
    float moveForward{};
    float moveRight{};
    float moveUp{};
    float yawDeltaRadians{};
    float pitchDeltaRadians{};
    float speedMultiplier{1.0F};
};

struct FrameInput {
    SceneHandle scene;
    float deltaSeconds{};
    FreeLookCameraInput camera;
    bool cameraCut{};
    bool wireframe{};
    bool showEnvironment{true};
    // Writes this frame's final display image as an sRGB PNG. The frame waits
    // for GPU completion, so this is a debugging/regression tool, not a hot path.
    std::optional<std::filesystem::path> screenshotPath;
};

struct RendererMetrics {
    std::vector<double> cpuSubmissionMilliseconds;
    std::vector<double> gpuFrameMilliseconds;
    std::vector<double> visibilityMilliseconds;
    std::vector<double> pbrShadowMilliseconds;
    std::vector<double> reflectionMilliseconds;
    std::vector<double> transparentMilliseconds;
    std::vector<double> exposureMilliseconds;
    std::vector<double> smaaMilliseconds;
    std::vector<double> presentationMilliseconds;
    double accelerationStructureBuildMilliseconds{};
    std::uint64_t gpuMemoryUsageBytes{};
    std::uint64_t gpuMemoryBudgetBytes{};
    std::uint64_t shadowRayCount{};
    std::uint64_t blasMemoryBytes{};
    std::uint64_t tlasMemoryBytes{};
    float renderScale{1.0F};
    float exposureEv{};
    bool environmentCacheHit{};
    std::uint64_t streamingPagesResident{};
    std::uint64_t streamingPagesTotal{};
    std::uint64_t streamingBytesRead{};
    std::uint64_t streamingBytesUploaded{};
    std::uint64_t streamingQueueDepth{};
    std::uint64_t stagingBytesUsed{};
    double streamingIoMilliseconds{};
    double streamingDecodeMilliseconds{};
    double streamingUploadMilliseconds{};
    double timeToPlayableMilliseconds{};
    double timeToResidentMilliseconds{};
};

class Renderer {
  public:
    Renderer();
    ~Renderer();
    Renderer(Renderer&&) noexcept;
    Renderer& operator=(Renderer&&) noexcept;
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    [[nodiscard]] std::expected<void, RendererError> initialize(SDL_Window* window,
                                                                const RendererConfig& config);
    [[nodiscard]] std::expected<SceneHandle, RendererError> loadScene(const std::filesystem::path& path);
    [[nodiscard]] std::expected<SceneLoadHandle, RendererError>
    loadSceneAsync(const std::filesystem::path& path, const SceneLoadOptions& options = {});
    [[nodiscard]] std::expected<SceneLoadStatus, RendererError> sceneLoadStatus(SceneLoadHandle load);
    [[nodiscard]] std::expected<void, RendererError> setSceneLoadPriority(SceneLoadHandle load,
                                                                          SceneLoadPriority priority);
    [[nodiscard]] std::expected<void, RendererError> cancelSceneLoad(SceneLoadHandle load);
    [[nodiscard]] std::expected<void, RendererError> render(const FrameInput& input);
    void resize(Extent2D extent);
    void shutdown();

    [[nodiscard]] bool isInitialized() const;
    [[nodiscard]] const RendererCapabilities& capabilities() const;
    [[nodiscard]] RendererMetrics metrics() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace arsenal
