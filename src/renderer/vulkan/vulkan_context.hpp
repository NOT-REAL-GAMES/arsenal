#pragma once

#include "arsenal/asset_cache.hpp"
#include "arsenal/descriptor_heap_allocator.hpp"
#include "arsenal/radiance_cascades.hpp"
#include "arsenal/renderer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <atomic>
#include <cstddef>
#include <deque>
#include <expected>
#include <filesystem>
#include <optional>
#include <mutex>
#include <span>
#include <stop_token>
#include <string_view>
#include <utility>
#include <unordered_map>
#include <vector>

#include <vk_mem_alloc.h>
#include <volk.h>

namespace arsenal::assets {
struct CookedSampler;
struct CookedMeshHeader;
struct CookedRayTracingHeader;
struct EnvironmentCacheData;
} // namespace arsenal::assets

namespace arsenal::vulkan {

enum class TextureSemantic : std::uint8_t { Linear, Srgb, Normal };

// Mirrors FrameConstants in assets/shaders/ray_tracing.slang. One host-written copy exists per
// frame in flight because push data is already at the 256-byte device limit. Shaders reach the
// TLAS through its address here rather than an acceleration-structure heap descriptor.
struct FrameConstants {
    std::uint64_t tlasAddress{};
    std::uint32_t instanceCount{};
    std::uint32_t flags{};
    std::array<float, 16> previousViewProjection{};
    // xyz: previous camera position. w: angle subtended by one pixel, in radians.
    std::array<float, 4> previousCameraPositionPixelSpread{};
    std::uint32_t frameIndex{};
    std::uint32_t reflectionGuide{};
    std::uint32_t previousReflectionGuide{};
    std::uint32_t specularAlbedo{};
    std::uint32_t reflectionRadiance{};
    std::uint32_t reflectionHistory{};
    std::uint32_t previousReflectionHistory{};
    std::uint32_t reflectionFiltered{};
    // x: maximum history frames, y: firefly luminance clamp, z: history clamp sigma.
    std::array<float, 4> reflectionParameters{};
    std::uint32_t giConstants{};
    std::uint32_t diffuseAlbedo{};
    std::uint32_t environmentSpecular{};
    // This frame's traced-pixel offset within each GI ray-grid cell, 0.16 fixed point x | y << 16.
    std::uint32_t giRaySelection{};
    // x: LOD scale, y: c0 interval in probe spacings, z: firefly clamp, w: miss roughness.
    std::array<float, 4> giParameters{};
    std::array<float, 4> giJitter{};
    // x: refraction base mip of the opaque copy, y: its last mip level.
    std::array<float, 4> refractionParameters{};
    // Packed width | height << 16 of the reflection, GI ray and sun shadow grids.
    std::array<std::uint32_t, 4> scaledExtents{};
    // Storage images of the unshadowed sun light and the scaled shadow mask.
    std::array<std::uint32_t, 4> shadowTargets{};
    // Visibility rasterizer: mode, hybrid cluster size in pixels (float bits), the compute
    // rasterizer's 64-bit buffer descriptor, unused. compute_raster_common.slang reads byte 240.
    std::array<std::uint32_t, 4> rasterParameters{};
    // Hybrid triangle-size threshold in pixels (float bits), the occlusion buffer's descriptor
    // (0: occlusion culling off), the visibility depth's sampled descriptor, and the words of
    // per-instance visibility bits in front of the HZB (instance_cull.slang reads byte 256).
    std::array<std::uint32_t, 4> rasterParameters2{};
    // Per-frame draw list (draw_list_common.slang reads byte 272): its descriptor, batch
    // capacity, draw capacity, LOD error in pixels (float bits).
    std::array<std::uint32_t, 4> drawParameters{};
    // Instance count, minimum projected instance size in pixels (float bits), unused, unused.
    std::array<std::uint32_t, 4> drawParameters2{};
};
static_assert(sizeof(FrameConstants) == 304);
static_assert(offsetof(FrameConstants, drawParameters) == 272);
static_assert(offsetof(FrameConstants, rasterParameters) == 240);
static_assert(offsetof(FrameConstants, giConstants) == 144);
static_assert(offsetof(FrameConstants, giParameters) == 160);
static_assert(offsetof(FrameConstants, previousViewProjection) == 16);
static_assert(offsetof(FrameConstants, previousCameraPositionPixelSpread) == 80);
static_assert(offsetof(FrameConstants, frameIndex) == 96);
static_assert(offsetof(FrameConstants, reflectionParameters) == 128);

inline constexpr std::uint32_t kFrameFlagRayTracedReflections = 1U;
inline constexpr std::uint32_t kFrameFlagReflectionHistoryValid = 2U;
inline constexpr std::uint32_t kFrameFlagGlobalIllumination = 4U;
inline constexpr std::uint32_t kFrameFlagGiHistoryValid = 8U;
inline constexpr std::uint32_t kFrameFlagScaledShadows = 16U;

// Width and height of a grid covering the output at the given per-axis scale.
[[nodiscard]] inline VkExtent2D scaledGridExtent(VkExtent2D output, float scale) {
    const auto axis = [scale](std::uint32_t size) {
        return std::clamp(static_cast<std::uint32_t>(std::ceil(static_cast<float>(size) * scale - 1.0e-3F)), 1U,
                          size);
    };
    return {axis(output.width), axis(output.height)};
}
[[nodiscard]] inline std::uint32_t packExtent(VkExtent2D extent) {
    return extent.width | (extent.height << 16U);
}

// Mirrors GiConstants in assets/shaders/gi_common.slang: storage-buffer descriptors and sizes
// of the split-radiance-cascade structures, rebuilt whenever the swapchain is.
using arsenal::kRadianceCascadeCount;
inline constexpr std::uint32_t kGiCascadeCount = kRadianceCascadeCount;
struct GiConstants {
    std::array<std::uint32_t, kGiCascadeCount> hashKeys{};
    std::array<std::uint32_t, kGiCascadeCount> hashSlots{};
    std::array<std::uint32_t, kGiCascadeCount> probes{};
    std::array<std::uint32_t, kGiCascadeCount> accumulators{};
    std::array<std::uint32_t, kGiCascadeCount> merged{};
    std::array<std::uint32_t, kGiCascadeCount> hashMask{};
    std::array<std::uint32_t, kGiCascadeCount> probeCapacity{};
    std::uint32_t irradiance{};
    std::uint32_t counters{};
    std::uint32_t pixelRecords{};
    std::uint32_t reserved{};
    // Last frame's cascade 0.
    std::uint32_t previousHashKeys{};
    std::uint32_t previousHashSlots{};
    std::uint32_t previousIrradiance{};
    std::uint32_t previousReserved{};
};
static_assert(sizeof(GiConstants) == 144);



struct SceneBinding {
    std::uint32_t descriptorIndex{};
    // Device address of the scene TLAS; 0 when the scene has none.
    std::uint64_t tlasAddress{};
    std::uint32_t tlasInstanceCount{};
    std::uint32_t transparentSortDescriptorIndex{};
    std::uint32_t meshletCount{};
    // Cooked instances, each a candidate for the per-frame draw list.
    std::uint32_t instanceCount{};
    // Baked octahedral impostors (CookedImpostor) the instances may draw instead.
    std::uint32_t impostorCount{};
    // LOD-0 meshlets with alpha-blended or transmissive materials, found at upload.
    std::uint32_t transparentDrawCount{};
    VkBuffer transparentSortBuffer{VK_NULL_HANDLE};
    std::array<float, 3> center{};
    std::array<float, 3> halfExtent{0.5F, 0.5F, 0.5F};
};

struct PreparedSceneUpload {
    std::filesystem::path path;
    assets::CacheFile cache;
    std::vector<std::byte> meshBytes;
    std::vector<std::byte> rayTracingBytes;
    std::vector<std::byte> textureMetadata;
    std::unordered_map<std::uint64_t, std::vector<std::byte>> texturePages;
    std::uint64_t pagesRead{};
    std::uint64_t storedBytesRead{};
    double ioMilliseconds{};
    double decodeMilliseconds{};
};

struct PreparedTextureDetails {
    std::filesystem::path path;
    std::vector<std::byte> textureMetadata;
    std::unordered_map<std::uint64_t, std::vector<std::byte>> texturePages;
    std::uint64_t pagesRead{};
    std::uint64_t storedBytesRead{};
    double ioMilliseconds{};
    double decodeMilliseconds{};
};

struct TextureDetailUploadResult {
    std::uint64_t bytes{};
    std::uint64_t pages{};
    bool fullyResident{};
};

class VulkanContext {
  public:
    VulkanContext() = default;
    ~VulkanContext();
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    [[nodiscard]] std::expected<RendererCapabilities, RendererError> initialize(SDL_Window* window,
                                                                                const RendererConfig& config);
    [[nodiscard]] std::expected<PreparedSceneUpload, RendererError>
    prepareSceneCache(const std::filesystem::path& path, std::stop_token stop = {},
                      bool includeOptionalTexturePages = true) const;
    [[nodiscard]] std::expected<PreparedTextureDetails, RendererError>
    prepareSceneTextureDetails(const std::filesystem::path& path, std::stop_token stop = {}) const;
    [[nodiscard]] std::expected<SceneBinding, RendererError>
    uploadSceneCache(const std::filesystem::path& path, std::stop_token stop = {});
    [[nodiscard]] std::expected<SceneBinding, RendererError>
    uploadSceneCache(PreparedSceneUpload prepared, std::stop_token stop = {});
    [[nodiscard]] std::expected<TextureDetailUploadResult, RendererError>
    uploadSceneTextureDetails(SceneBinding scene, const PreparedTextureDetails& details,
                              std::uint64_t uploadBudgetBytes, std::stop_token stop = {});
    [[nodiscard]] std::expected<void, RendererError>
    renderFrame(SceneBinding scene = {}, float orbitRadians = 0.0F,
                const FreeLookCameraInput& cameraInput = {}, bool wireframe = false,
                bool showEnvironment = true, bool cameraCut = false, float deltaSeconds = 0.0F,
                const std::optional<std::filesystem::path>& screenshotPath = std::nullopt,
                std::span<const OverlayQuad> overlay = {});
    void setRenderScales(const RenderScaleConfig& scales);
    [[nodiscard]] std::expected<void, RendererError> setOverlayAtlas(const OverlayAtlas& atlas);
    [[nodiscard]] RendererMetrics metrics() const;
    void requestResize(Extent2D extent);
    void shutdown();

    [[nodiscard]] bool isInitialized() const {
        return device_ != VK_NULL_HANDLE;
    }

  private:
    [[nodiscard]] std::expected<void, RendererError>
    writeScreenshot(VmaAllocation allocation, const void* mapped, std::uint64_t timelineValue,
                    std::uint32_t outputMode, const std::filesystem::path& path);
    struct GpuHeap {
        VkBuffer buffer{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        VkBindHeapInfoEXT binding{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
    };
    struct FrameState {
        VkCommandPool commandPool{VK_NULL_HANDLE};
        VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
        VkSemaphore imageAvailable{VK_NULL_HANDLE};
        VkBuffer exposureReadback{VK_NULL_HANDLE};
        VmaAllocation exposureReadbackAllocation{VK_NULL_HANDLE};
        void* exposureReadbackMapped{};
        VkBuffer frameConstants{VK_NULL_HANDLE};
        VmaAllocation frameConstantsAllocation{VK_NULL_HANDLE};
        void* frameConstantsMapped{};
        HeapAllocation frameConstantsDescriptor;
        std::uint32_t frameConstantsDescriptorIndex{};
        // Host-written overlay quads for this frame slot (GpuOverlayQuad, kOverlayQuadCapacity).
        VkBuffer overlayQuads{VK_NULL_HANDLE};
        VmaAllocation overlayQuadsAllocation{VK_NULL_HANDLE};
        void* overlayQuadsMapped{};
        HeapAllocation overlayQuadsDescriptor;
        std::uint32_t overlayQuadsDescriptorIndex{};
        std::uint64_t completionValue{};
        bool timestampsPending{};
        bool exposurePending{};
    };
    struct TargetImage {
        VkImage image{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        VkImageView view{VK_NULL_HANDLE};
        VkFormat format{VK_FORMAT_UNDEFINED};
        std::uint32_t mipLevels{1};
        HeapAllocation sampledDescriptor;
        HeapAllocation storageDescriptor;
        std::uint32_t sampledDescriptorIndex{};
        std::uint32_t storageDescriptorIndex{};
    };
    struct FrameTargets {
        TargetImage visibility;
        TargetImage barycentrics;
        TargetImage depth;
        TargetImage hdr;
        // Mip-mapped copy of the opaque HDR image that transmissive surfaces sample.
        TargetImage opaqueHdr;
        TargetImage smaaEdgesResolved;
        TargetImage smaaWeights;
        // Ray-traced reflection inputs and denoiser state; always in VK_IMAGE_LAYOUT_GENERAL.
        TargetImage reflectionGuide;
        TargetImage specularAlbedo;
        TargetImage reflectionRadiance;
        TargetImage reflectionHistory;
        TargetImage reflectionFiltered;
        // Diffuse weight that split-radiance-cascade irradiance is multiplied by.
        TargetImage diffuseAlbedo;
        // Cubemap specular deferred by the PBR pass so the GI composite can occlude it.
        TargetImage environmentSpecular;
        // Scaled sun shadows: the PBR pass leaves the unshadowed sun term here, a reduced-resolution
        // pass traces the visibility mask, and a resolve upsamples it and adds the shadowed term.
        TargetImage sunDirect;
        TargetImage shadowMask;
        bool initialized{};
    };
    struct DescriptorBootstrap {
        VkBuffer stagingBuffer{VK_NULL_HANDLE};
        VmaAllocation stagingAllocation{VK_NULL_HANDLE};
        VkBuffer nullBuffer{VK_NULL_HANDLE};
        VmaAllocation nullBufferAllocation{VK_NULL_HANDLE};
        HeapAllocation resourceAllocation;
        HeapAllocation samplerAllocation;
        VkDeviceSize resourceStagingOffset{};
        VkDeviceSize samplerStagingOffset{};
        VkDeviceSize resourceSize{};
        VkDeviceSize samplerSize{};
        bool pending{};
    };
    struct GpuTexture {
        VkImage image{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        VkImageView view{VK_NULL_HANDLE};
        HeapAllocation descriptor;
        std::uint32_t descriptorIndex{};
        std::uint32_t mipLevels{1};
        std::uint32_t residentBaseMip{};
    };
    struct GpuSampler {
        HeapAllocation descriptor;
        std::uint32_t descriptorIndex{};
    };
    struct ExposureResources {
        VkBuffer buffer{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        HeapAllocation descriptor;
        std::uint32_t descriptorIndex{};
    };
    struct EnvironmentImage {
        VkImage image{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        VkImageView view{VK_NULL_HANDLE};
    };
    struct EnvironmentResources {
        std::array<EnvironmentImage, 4> images;
        std::array<HeapAllocation, 4> descriptors;
        std::uint32_t descriptorBaseIndex{};
        bool cacheHit{};
    };
    struct GpuScene {
        struct AccelerationStructure {
            VkAccelerationStructureKHR handle{VK_NULL_HANDLE};
            VkBuffer buffer{VK_NULL_HANDLE};
            VmaAllocation allocation{VK_NULL_HANDLE};
            VkDeviceSize bytes{};
        };
        VkBuffer buffer{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        HeapAllocation descriptor;
        std::uint32_t descriptorIndex{};
        std::uint32_t meshletCount{};
        std::uint32_t instanceCount{};
        std::uint32_t impostorCount{};
        std::array<float, 3> center{};
        std::array<float, 3> halfExtent{};
        std::vector<GpuTexture> textures;
        std::vector<GpuSampler> samplers;
        VkBuffer rtGeometryBuffer{VK_NULL_HANDLE};
        VmaAllocation rtGeometryAllocation{VK_NULL_HANDLE};
        VkBuffer rtInstanceBuffer{VK_NULL_HANDLE};
        VmaAllocation rtInstanceAllocation{VK_NULL_HANDLE};
        VkBuffer transparentSortBuffer{VK_NULL_HANDLE};
        VmaAllocation transparentSortAllocation{VK_NULL_HANDLE};
        HeapAllocation transparentSortDescriptor;
        std::uint32_t transparentSortDescriptorIndex{};
        std::uint32_t transparentDrawCount{};
        std::vector<AccelerationStructure> blas;
        AccelerationStructure tlas;
        std::uint64_t tlasAddress{};
        std::uint32_t tlasInstanceCount{};
    };
    struct GiBuffer {
        VkBuffer buffer{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        void* mapped{};
        HeapAllocation descriptor;
        std::uint32_t descriptorIndex{};
        VkDeviceSize size{};
    };
    // Split-radiance-cascade structures. Rebuilt every frame from scratch, so one set is shared
    // by all frames in flight; queue order plus compute barriers serialize their use.
    struct GiResources {
        // Cascade 0's keys, slots and irradiance have a second copy so last frame's probes stay
        // readable (index kGiCascadeCount); `parity` picks which copy this frame writes.
        std::array<GiBuffer, kGiCascadeCount + 1> hashKeys;
        std::array<GiBuffer, kGiCascadeCount + 1> hashSlots;
        std::array<GiBuffer, kGiCascadeCount> probes;
        std::array<GiBuffer, kGiCascadeCount> accumulators;
        std::array<GiBuffer, kGiCascadeCount> merged;
        std::array<GiBuffer, 2> irradiance;
        GiBuffer counters;
        GiBuffer pixelRecords;
        // One per parity: they differ only in which cascade-0 copy is current.
        std::array<GiBuffer, 2> constants;
        std::uint32_t parity{};
        bool historyValid{};
        std::uint32_t historySceneIndex{};
        std::uint32_t frameIndex{};
        // Multiplies the configured probe spacing; raised while probe pools run full.
        float spacingScale{1.0F};
        // Per-frame-slot copies of the counters, read once that frame's fence has signalled.
        std::array<GiBuffer, 2> readback;
        std::array<bool, 2> readbackPending{};
        std::array<std::uint32_t, kGiCascadeCount> peakProbes{};
        std::uint64_t overflowFrames{};
        RadianceCascadeLayout layout;
        // Accumulators must start zeroed; merging clears them as it consumes them afterwards.
        bool needsInitialClear{};
    };
    struct FreeLookCameraState {
        std::array<float, 3> position{};
        float yawRadians{};
        float pitchRadians{};
        std::uint32_t sceneDescriptorIndex{};
        bool initialized{};
    };
    struct TextureUploadMip {
        std::uint32_t level{};
        VkExtent3D extent{};
        std::span<const std::byte> bytes;
    };
    struct RetiredImageView {
        VkImageView view{VK_NULL_HANDLE};
        std::uint64_t timelineValue{};
    };

    [[nodiscard]] std::expected<void, RendererError>
    createInfrastructure(const VkPhysicalDeviceDescriptorHeapPropertiesEXT& properties,
                         const RendererCapabilities& capabilities, std::uint32_t graphicsFamily,
                         std::uint32_t computeFamily, std::uint32_t transferFamily);
    [[nodiscard]] std::expected<void, RendererError> createUploadInfrastructure();
    [[nodiscard]] std::expected<VkDeviceSize, RendererError>
    reserveUploadStaging(VkDeviceSize bytes, VkDeviceSize alignment);
    [[nodiscard]] std::expected<void, RendererError>
    createSmokeShader(const RendererCapabilities& capabilities);
    [[nodiscard]] std::expected<void, RendererError> createExposureResources();
    [[nodiscard]] std::expected<void, RendererError> createEnvironmentResources();
    [[nodiscard]] std::expected<void, RendererError>
    buildSceneAccelerationStructures(GpuScene& scene, std::span<const std::byte> meshBytes,
                                     const assets::CookedMeshHeader& header,
                                     std::span<const std::byte> rayTracingBytes,
                                     const assets::CookedRayTracingHeader& rayTracingHeader,
                                     std::stop_token stop);
    [[nodiscard]] std::expected<void, RendererError> createSwapchain();
    [[nodiscard]] std::expected<void, RendererError> createGiResources();
    void destroyGiResources();
    [[nodiscard]] std::expected<void, RendererError> createRasterResources();
    void destroyRasterResources();
    void destroyOverlayAtlas();
    void recordSplitRadianceCascades(VkCommandBuffer commandBuffer, std::uint32_t frameSlot);
    [[nodiscard]] std::expected<GpuTexture, RendererError>
    uploadTexture(std::uint32_t width, std::uint32_t height, std::uint32_t mipLevels, VkFormat format,
                  VkComponentMapping components, std::span<const TextureUploadMip> mips,
                  std::string_view name);
    [[nodiscard]] std::expected<GpuSampler, RendererError> uploadSampler(const assets::CookedSampler& sampler,
                                                                         std::string_view name);
    [[nodiscard]] std::expected<std::pair<HeapAllocation, std::uint32_t>, RendererError>
    uploadImageDescriptor(const VkImageViewCreateInfo& viewInfo, VkDescriptorType type, VkImageLayout layout,
                          std::string_view name);
    [[nodiscard]] std::expected<std::pair<HeapAllocation, std::uint32_t>, RendererError>
    uploadBufferDescriptor(VkBuffer buffer, VkDeviceSize size, std::string_view name);
    [[nodiscard]] VkResult submitGraphicsTimeline(VkCommandBuffer commandBuffer,
                                                  std::uint64_t& timelineValue);
    [[nodiscard]] std::string resultMessage(std::string_view operation, VkResult result) const;
    [[nodiscard]] std::string deviceFaultReport() const;
    void destroySwapchain();

    VkInstance instance_{VK_NULL_HANDLE};
    VkDebugUtilsMessengerEXT debugMessenger_{VK_NULL_HANDLE};
    VkSurfaceKHR surface_{VK_NULL_HANDLE};
    VkPhysicalDevice physicalDevice_{VK_NULL_HANDLE};
    VkDevice device_{VK_NULL_HANDLE};
    VkQueue graphicsQueue_{VK_NULL_HANDLE};
    VkQueue computeQueue_{VK_NULL_HANDLE};
    VkQueue transferQueue_{VK_NULL_HANDLE};
    VmaAllocator allocator_{VK_NULL_HANDLE};
    GpuHeap resourceHeap_;
    GpuHeap samplerHeap_;
    std::optional<DescriptorHeapArena> resourceArena_;
    std::optional<DescriptorHeapArena> samplerArena_;
    VkSemaphore graphicsTimeline_{VK_NULL_HANDLE};
    VkSemaphore computeTimeline_{VK_NULL_HANDLE};
    VkSemaphore transferTimeline_{VK_NULL_HANDLE};
    VkBuffer uploadStagingBuffer_{VK_NULL_HANDLE};
    VmaAllocation uploadStagingAllocation_{VK_NULL_HANDLE};
    void* uploadStagingMapped_{};
    VkDeviceSize uploadStagingCapacity_{};
    VkDeviceSize uploadStagingHead_{};
    VkCommandPool uploadCommandPool_{VK_NULL_HANDLE};
    VkCommandPool streamingCommandPool_{VK_NULL_HANDLE};
    std::uint64_t pendingUploadTimelineValue_{};
    VkSemaphore pendingUploadTimeline_{VK_NULL_HANDLE};
    std::uint64_t nextTransferTimelineValue_{1};
    std::uint64_t pendingTransferTimelineValue_{};
    std::uint64_t lastSubmittedGraphicsTimelineValue_{};
    mutable std::mutex queueOrderMutex_;
    mutable std::recursive_mutex streamingUploadMutex_;
    mutable std::mutex sceneMutex_;
    mutable std::mutex retiredImageViewMutex_;
    VkQueryPool timestampQueryPool_{VK_NULL_HANDLE};
    // Per-pass GI timestamps (kGiPassTimestampCapacity per frame slot), averaged and logged at
    // shutdown so the split-radiance-cascade passes can be tuned individually.
    static constexpr std::uint32_t kGiPassTimestampCapacity = 32;
    VkQueryPool giPassQueryPool_{VK_NULL_HANDLE};
    std::array<std::uint32_t, 2> giPassTimestampCount_{};
    std::vector<std::string> giPassNames_;
    std::vector<double> giPassMillisecondSums_;
    std::uint64_t giPassSampleFrames_{};
    VkShaderEXT smokeShader_{VK_NULL_HANDLE};
    VkShaderEXT visibilityTaskShader_{VK_NULL_HANDLE};
    VkShaderEXT visibilityMeshShader_{VK_NULL_HANDLE};
    VkShaderEXT visibilityFragmentShader_{VK_NULL_HANDLE};
    VkShaderEXT computeRasterShader_{VK_NULL_HANDLE};
    VkShaderEXT rasterResolveFragmentShader_{VK_NULL_HANDLE};
    // The compute rasterizer's per-pixel 64-bit depth | payload buffer, sized to the swapchain and
    // shared by both frames in flight (queue order plus barriers serialize its use).
    GiBuffer rasterVisibility_;
    // Per-frame hardware and compute draw lists (raster_classify.slang), sized for
    // kRasterListCapacity draws, the draw list's capacity.
    GiBuffer rasterDrawLists_;
    // This frame's culled, LOD-selected draws (instance_cull.slang), shared by both frames in
    // flight like the buffers above. Allocated whatever the raster mode.
    GiBuffer drawList_;
    // Host copies of each frame slot's draw-list header, for the benchmark statistics.
    GiBuffer drawStats_;
    // Last read: instances that passed culling, cluster batches, meshlet draws, impostors (before
    // clamping).
    std::array<std::uint32_t, 4> drawListStats_{};
    VkShaderEXT instanceCullShader_{VK_NULL_HANDLE};
    // Two-pass occlusion culling (instance_cull.slang): one visibility bit per instance from
    // last frame, then this frame's HZB, in one buffer shared by both frames in flight.
    GiBuffer occlusion_;
    // Scene whose instances the visibility bits describe; they are cleared when it changes.
    std::uint32_t occlusionSceneIndex_{};
    VkShaderEXT instanceOcclusionShader_{VK_NULL_HANDLE};
    VkShaderEXT hzbBuildShader_{VK_NULL_HANDLE};
    VkShaderEXT impostorMeshShader_{VK_NULL_HANDLE};
    VkShaderEXT impostorFragmentShader_{VK_NULL_HANDLE};
    VkShaderEXT drawExpandShader_{VK_NULL_HANDLE};
    VkShaderEXT drawFinalizeShader_{VK_NULL_HANDLE};
    VkShaderEXT rasterClassifyShader_{VK_NULL_HANDLE};
    VkShaderEXT rasterResolveMeshShader_{VK_NULL_HANDLE};
    // False until the freshly created 64-bit buffer has been zeroed once.
    bool rasterVisibilityCleared_{};
    VkShaderEXT pbrComputeShader_{VK_NULL_HANDLE};
    VkShaderEXT transparentSortShader_{VK_NULL_HANDLE};
    VkShaderEXT forwardTaskShader_{VK_NULL_HANDLE};
    VkShaderEXT forwardMeshShader_{VK_NULL_HANDLE};
    VkShaderEXT forwardFragmentShader_{VK_NULL_HANDLE};
    VkShaderEXT exposureHistogramShader_{VK_NULL_HANDLE};
    VkShaderEXT exposureReduceShader_{VK_NULL_HANDLE};
    VkShaderEXT toneMapComputeShader_{VK_NULL_HANDLE};
    VkShaderEXT smaaEdgesShader_{VK_NULL_HANDLE};
    VkShaderEXT smaaWeightsShader_{VK_NULL_HANDLE};
    VkShaderEXT smaaNeighborhoodShader_{VK_NULL_HANDLE};
    VkShaderEXT presentMeshShader_{VK_NULL_HANDLE};
    VkShaderEXT presentFragmentShader_{VK_NULL_HANDLE};
    VkShaderEXT reflectionTraceShader_{VK_NULL_HANDLE};
    VkShaderEXT reflectionTemporalShader_{VK_NULL_HANDLE};
    VkShaderEXT reflectionFilterShader_{VK_NULL_HANDLE};
    VkShaderEXT reflectionSecondFilterShader_{VK_NULL_HANDLE};
    VkShaderEXT reflectionCompositeShader_{VK_NULL_HANDLE};
    VkShaderEXT sunShadowShader_{VK_NULL_HANDLE};
    VkShaderEXT sunShadowResolveShader_{VK_NULL_HANDLE};
    VkShaderEXT overlayMeshShader_{VK_NULL_HANDLE};
    // Font atlas the overlay's text quads sample; empty until setOverlayAtlas.
    GpuTexture overlayAtlas_;
    VkShaderEXT overlayFragmentShader_{VK_NULL_HANDLE};
    VkShaderEXT giInsertPixelsShader_{VK_NULL_HANDLE};
    VkShaderEXT giCountPixelsShader_{VK_NULL_HANDLE};
    VkShaderEXT giTraceShader_{VK_NULL_HANDLE};
    VkShaderEXT giCompositeShader_{VK_NULL_HANDLE};
    // Specialized per cascade; entries that a pass never uses stay null.
    std::array<VkShaderEXT, kGiCascadeCount> giAssignShaders_{};
    std::array<VkShaderEXT, kGiCascadeCount> giInsertParentsShaders_{};
    std::array<VkShaderEXT, kGiCascadeCount> giLinkShaders_{};
    std::array<VkShaderEXT, kGiCascadeCount> giOffsetsShaders_{};
    std::array<VkShaderEXT, kGiCascadeCount> giMergeShaders_{};
    GiResources gi_;
    ExposureResources exposure_;
    EnvironmentResources environment_;
    RendererConfig config_;
    VkSwapchainKHR swapchain_{VK_NULL_HANDLE};
    VkFormat swapchainFormat_{VK_FORMAT_UNDEFINED};
    VkColorSpaceKHR swapchainColorSpace_{VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    VkExtent2D swapchainExtent_{};
    std::vector<VkImage> swapchainImages_;
    std::vector<VkImageView> swapchainViews_;
    std::vector<VkSemaphore> presentReady_;
    std::vector<bool> swapchainImageInitialized_;
    std::array<FrameState, 2> frames_{};
    std::array<FrameTargets, 2> frameTargets_{};
    FreeLookCameraState freeLookCamera_;
    DescriptorBootstrap descriptorBootstrap_;
    std::deque<GpuScene> scenes_;
    std::vector<RetiredImageView> retiredImageViews_;
    std::uint32_t graphicsFamily_{};
    std::uint32_t computeFamily_{};
    std::uint32_t transferFamily_{};
    std::uint32_t currentFrame_{};
    std::uint64_t nextGraphicsTimelineValue_{1};
    float timestampPeriodNanoseconds_{1.0F};
    std::uint32_t timestampValidBits_{64};
    VkPhysicalDeviceMemoryProperties memoryProperties_{};
    VkDeviceSize resourceDescriptorStride_{};
    VkDeviceSize bufferDescriptorSize_{};
    VkDeviceSize bufferDescriptorAlignment_{};
    VkDeviceSize imageDescriptorSize_{};
    VkDeviceSize imageDescriptorAlignment_{};
    VkDeviceSize samplerDescriptorSize_{};
    VkDeviceSize samplerDescriptorAlignment_{};
    VkDeviceSize accelerationStructureDescriptorSize_{};
    VkDeviceSize accelerationStructureScratchAlignment_{256};
    std::uint64_t maximumAccelerationStructurePrimitiveCount_{};
    std::uint64_t maximumAccelerationStructureInstanceCount_{};
    std::vector<double> cpuSubmissionSamples_;
    std::vector<double> gpuFrameSamples_;
    std::vector<double> visibilitySamples_;
    std::vector<double> pbrShadowSamples_;
    std::vector<double> reflectionSamples_;
    std::vector<double> globalIlluminationSamples_;
    std::vector<double> transparentSamples_;
    std::vector<double> exposureSamples_;
    std::vector<double> smaaSamples_;
    std::vector<double> presentationSamples_;
    double accelerationStructureBuildMilliseconds_{};
    std::atomic_uint32_t validationErrorCount_{};
    bool deviceFaultEnabled_{};
    bool hdrMetadataEnabled_{};
    bool swapchainDirty_{};
    bool smokeDispatched_{};
    bool exposureStateInitialized_{};
    float exposureEv_{};
    // Camera and history state carried between frames for reflection reprojection.
    std::array<float, 16> previousViewProjection_{};
    std::array<float, 3> previousCameraPosition_{};
    std::uint32_t reflectionHistorySceneIndex_{};
    std::uint32_t reflectionFrameIndex_{};
    bool reflectionHistoryValid_{};
};

} // namespace arsenal::vulkan
