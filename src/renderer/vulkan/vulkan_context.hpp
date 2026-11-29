#pragma once

#include "arsenal/asset_cache.hpp"
#include "arsenal/descriptor_heap_allocator.hpp"
#include "arsenal/renderer.hpp"

#include <array>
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

// Mirrors RayTracingConstants in assets/shaders/ray_tracing.slang. Shaders reach the
// TLAS through this buffer rather than an acceleration-structure heap descriptor.
struct RayTracingConstants {
    std::uint64_t tlasAddress{};
    std::uint32_t instanceCount{};
    std::uint32_t reserved{};
};
static_assert(sizeof(RayTracingConstants) == 16);

struct SceneBinding {
    std::uint32_t descriptorIndex{};
    // Storage-buffer descriptor for the scene's RayTracingConstants; 0 when the scene has no TLAS.
    std::uint32_t rayTracingDescriptorIndex{};
    std::uint32_t transparentSortDescriptorIndex{};
    std::uint32_t meshletCount{};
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
                const std::optional<std::filesystem::path>& screenshotPath = std::nullopt);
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
        std::uint64_t completionValue{};
        bool timestampsPending{};
        bool exposurePending{};
    };
    struct TargetImage {
        VkImage image{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        VkImageView view{VK_NULL_HANDLE};
        VkFormat format{VK_FORMAT_UNDEFINED};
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
        TargetImage opaqueHdr;
        TargetImage smaaEdgesResolved;
        TargetImage smaaWeights;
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
        std::vector<AccelerationStructure> blas;
        AccelerationStructure tlas;
        VkBuffer rayTracingBuffer{VK_NULL_HANDLE};
        VmaAllocation rayTracingAllocation{VK_NULL_HANDLE};
        HeapAllocation rayTracingDescriptor;
        std::uint32_t rayTracingDescriptorIndex{};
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
    VkShaderEXT smokeShader_{VK_NULL_HANDLE};
    VkShaderEXT visibilityTaskShader_{VK_NULL_HANDLE};
    VkShaderEXT visibilityMeshShader_{VK_NULL_HANDLE};
    VkShaderEXT visibilityFragmentShader_{VK_NULL_HANDLE};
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
};

} // namespace arsenal::vulkan
