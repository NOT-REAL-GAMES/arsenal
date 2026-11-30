#pragma once

#include "arsenal/handles.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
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
    // Surfaces rougher than this skip the reflection ray and read the split radiance cascades
    // (the prefiltered environment without GI): one ray cannot resolve so wide a lobe.
    float maximumTracedRoughness{0.5F};
};

// Split Radiance Cascades (Freeman, Sannikov, Pitt-Francis 2026): one diffuse bounce from sparse
// world-space radiance cascades filled by one ray per pixel. Replaces unoccluded IBL diffuse.
struct GlobalIlluminationConfig {
    bool splitRadianceCascades{true};
    // Target on-screen spacing of cascade-0 probes. GPU memory scales with 1 / spacing^2.
    float probeSpacingPixels{16.0F};
    // Cascade-0 interval length in probe spacings (the paper uses about 1.6).
    float baseIntervalSpacings{1.6F};
    // Luminance above which a single GI ray's radiance is scaled down.
    float fireflyLuminance{64.0F};
    // Frames of world-space history each cascade-0 probe blends over.
    std::uint32_t maximumHistoryFrames{24};
    // Cubemap specular is scaled by GI / environment irradiance, up to this factor.
    float maximumSpecularScale{2.0F};
};

// Per-axis fraction of the output resolution each ray-traced effect runs at, in
// [kMinimumEffectScale, 1]. All of them can be changed between frames with
// Renderer::setRenderScales; targets are allocated at full size and the scaled passes use
// their top-left region, so a change never reallocates.
inline constexpr float kMinimumEffectScale = 0.125F;

struct RenderScaleConfig {
    // Glossy reflection rays and their temporal and first spatial filter; the composite
    // upsamples against full-resolution normals and depth.
    float reflections{1.0F};
    // GI rays per pixel are globalIllumination^2: one jittered pixel per cell of a grid this
    // fraction of the output resolution traces each frame.
    float globalIllumination{0.5F};
    // Sun shadow rays. Below 1 they are traced in a separate pass and upsampled against
    // full-resolution depth and normals; at 1 the PBR pass traces one per pixel inline.
    float shadows{1.0F};
    // The opaque-scene copy transmissive surfaces refract is read from a box-filtered mip at
    // this resolution; rough glass blurs further down the chain.
    float refraction{0.25F};

    [[nodiscard]] bool operator==(const RenderScaleConfig&) const = default;
};

[[nodiscard]] bool isValidRenderScales(const RenderScaleConfig& scales);

// A screen-space rectangle of the 2D overlay, in output pixels with the origin at the top
// left. Text quads sample the overlay atlas; solid quads (u0 < 0) are flat colour.
struct OverlayQuad {
    std::array<float, 4> rect{};          // x0, y0, x1, y1
    std::array<float, 4> uv{-1.0F, 0.0F, 0.0F, 0.0F}; // u0, v0, u1, v1
    std::uint32_t color{0xffffffffU};     // sRGB RGBA8, R in the low byte, straight alpha
};

// Single-channel coverage image the overlay's text quads sample.
struct OverlayAtlas {
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<std::uint8_t> coverage;
};

struct AssetStreamingConfig {
    std::uint32_t workerThreads{};
    std::uint64_t stagingBytes{256ULL * 1024ULL * 1024ULL};
    std::uint64_t foregroundUploadBytesPerFrame{64ULL * 1024ULL * 1024ULL};
    std::uint64_t backgroundUploadBytesPerFrame{8ULL * 1024ULL * 1024ULL};
    std::uint32_t initialMipTailDimension{128};
};

// World-space free-look pose (Z up); yaw is measured from +X towards +Y.
struct CameraPose {
    std::array<float, 3> position{};
    float yawRadians{};
    float pitchRadians{};
};

// Which rasterizer builds the visibility buffer. Mesh: task/mesh shaders for every draw. Compute:
// a compute rasterizer (64-bit atomics) for every opaque draw, mesh shaders only for alpha-tested
// ones. Hybrid: compute only for draws whose bounds project below clusterPixels, as Nanite splits
// small triangles to software rasterization.
enum class RasterMode : std::uint8_t { Mesh, Compute, Hybrid };

struct RasterConfig {
    RasterMode mode{RasterMode::Mesh};
    // Hybrid sends a cluster to compute when its triangles average under trianglePixels of screen
    // area and its bounds span under clusterPixels.
    float trianglePixels{4.0F};
    float clusterPixels{128.0F};
    // Every frame each instance draws its coarsest LOD whose simplification error projects to at
    // most lodErrorPixels; instances whose bounds project under cullPixels across are skipped.
    float lodErrorPixels{2.0F};
    float cullPixels{2.0F};
    // Instances with a baked impostor draw it instead of their meshlets when their bounds project
    // under this many pixels across (0 disables impostors).
    float impostorPixels{48.0F};
    // Two-pass HZB occlusion culling of instances (mesh-shader rasterizer only). Off by default:
    // on the island it costs more (HZB build and a second cull) than the instances it hides save.
    bool occlusionCulling{false};
};

struct RendererConfig {
    Extent2D outputExtent{};
    // Starts in free-look at this pose instead of orbiting the scene.
    std::optional<CameraPose> initialCamera;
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
    GlobalIlluminationConfig globalIllumination;
    RenderScaleConfig scales;
    RasterConfig raster;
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
    // Drawn over the presented image after any screenshot is taken; the quads must stay
    // valid until render() returns.
    std::span<const OverlayQuad> overlay;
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
    std::vector<double> globalIlluminationMilliseconds;
    std::uint64_t globalIlluminationBytes{};
    // Peak probes per cascade seen in any frame, and frames that dropped probes for lack of room.
    std::array<std::uint32_t, 4> globalIlluminationPeakProbes{};
    std::uint64_t globalIlluminationOverflowFrames{};
    // Last frame's draw list: instances that passed culling, cluster batches and meshlet draws.
    std::uint32_t drawListVisibleInstances{};
    std::uint32_t drawListBatches{};
    std::uint32_t drawListDraws{};
    std::uint32_t drawListImpostors{};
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
    // Takes effect from the next frame. Reflection history restarts when its scale changes.
    [[nodiscard]] std::expected<void, RendererError> setRenderScales(const RenderScaleConfig& scales);
    [[nodiscard]] RenderScaleConfig renderScales() const;
    // Replaces the image overlay text samples; overlay quads are skipped until one is set.
    [[nodiscard]] std::expected<void, RendererError> setOverlayAtlas(const OverlayAtlas& atlas);
    void shutdown();

    [[nodiscard]] bool isInitialized() const;
    [[nodiscard]] const RendererCapabilities& capabilities() const;
    [[nodiscard]] RendererMetrics metrics() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace arsenal
