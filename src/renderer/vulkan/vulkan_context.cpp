#include "renderer/vulkan/vulkan_context.hpp"

#include "arsenal/asset_cache.hpp"
#include "arsenal/asset_streaming.hpp"
#include "arsenal/cooked_scene.hpp"
#include "arsenal/environment_cache.hpp"
#include "arsenal/image_decode.hpp"

#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <stdfloat>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include <spdlog/spdlog.h>

#include <format>

namespace arsenal::vulkan {
namespace {

constexpr std::array<const char*, 14> kRequiredDeviceExtensions{
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,
    VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
    VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME,
    VK_EXT_MESH_SHADER_EXTENSION_NAME,
    VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
    VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
    VK_EXT_SHADER_OBJECT_EXTENSION_NAME,
    VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
    VK_KHR_RAY_QUERY_EXTENSION_NAME,
    VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME,
    VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME,
    VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
    VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME};

constexpr std::size_t kMaximumMetricSamples = 16'384;
constexpr std::uint32_t kFrameTimestampCount = 9;
// Draws the compute/hybrid rasterizer's lists can hold (2 x 4 bytes each, plus a 32-byte header).
constexpr std::uint32_t kRasterListCapacity = 1U << 24U;
// The per-frame draw list (draw_list_common.slang): draws, and the instance pass's batches of up
// to 64 meshlets. The visibility task shader launches 2^22 mesh groups per task group.
constexpr std::uint32_t kDrawListCapacity = kRasterListCapacity;
constexpr std::uint32_t kDrawBatchCapacity = 1U << 23U;
// Impostor quads the draw list holds (impostor.slang, 32 per mesh-shader group).
constexpr std::uint32_t kImpostorCapacity = 1U << 22U;
// Occlusion culling covers scenes up to this many instances and outputs up to this many pixels
// on a side; the HZB starts at half that.
constexpr std::uint32_t kOcclusionInstanceCapacity = 1U << 24U;
constexpr std::uint32_t kOcclusionBitWords = kOcclusionInstanceCapacity / 32U;
constexpr std::uint32_t kOcclusionMaximumExtent = 4096U;
// TLAS instance masks: alpha-masked instances (foliage cards) are kept apart so GI rays can
// treat them as opaque with a per-ray probability instead of running the alpha test
// (gi_trace.slang). Must match kRayMaskOpaque / kRayMaskAlphaMasked in scene_common.slang.
constexpr std::uint8_t kRayMaskOpaque = 0x01U;
constexpr std::uint8_t kRayMaskAlphaMasked = 0x02U;
constexpr std::uint32_t kDrawListHeaderWords = 16U;
constexpr std::uint32_t kVisibilityTaskGroups = kDrawListCapacity >> 22U;
constexpr std::uint32_t kOpaqueCopyMipLevels = 7;
constexpr std::uint32_t kOverlayQuadCapacity = 16384;

// Mirrors OverlayQuad in assets/shaders/overlay.slang.
struct GpuOverlayQuad {
    std::array<float, 4> rect;
    std::array<float, 4> uv;
    std::uint32_t color;
    std::array<std::uint32_t, 3> padding;
};
static_assert(sizeof(GpuOverlayQuad) == 48);

void recordMetricSample(std::vector<double>& samples, double value) {
    if (samples.size() == kMaximumMetricSamples) {
        samples.erase(samples.begin(), samples.begin() + kMaximumMetricSamples / 2);
    }
    samples.push_back(value);
}

struct QueueSelection {
    std::uint32_t graphics{std::numeric_limits<std::uint32_t>::max()};
    std::uint32_t compute{std::numeric_limits<std::uint32_t>::max()};
    std::uint32_t transfer{std::numeric_limits<std::uint32_t>::max()};
};

struct Candidate {
    VkPhysicalDevice device{VK_NULL_HANDLE};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceDescriptorHeapPropertiesEXT heapProperties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT};
    QueueSelection queues;
    std::unordered_set<std::string> extensions;
    std::vector<RequirementIssue> issues;
    std::uint64_t memoryBudget{};
    std::uint32_t timestampValidBits{};
    bool deviceFault{};
};

template <typename Handle> [[nodiscard]] std::uint64_t handleValue(Handle handle) {
    if constexpr (std::is_pointer_v<Handle>) {
        return reinterpret_cast<std::uint64_t>(handle);
    } else {
        return static_cast<std::uint64_t>(handle);
    }
}

template <typename Handle>
void nameObject(VkDevice device, VkObjectType type, Handle handle, std::string_view name) {
    if (device == VK_NULL_HANDLE || handle == VK_NULL_HANDLE || vkSetDebugUtilsObjectNameEXT == nullptr) {
        return;
    }
    const std::string terminatedName{name};
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = type;
    info.objectHandle = handleValue(handle);
    info.pObjectName = terminatedName.c_str();
    vkSetDebugUtilsObjectNameEXT(device, &info);
}

void beginLabel(VkCommandBuffer commandBuffer, std::string_view name,
                std::array<float, 4> color = {0.25F, 0.45F, 0.80F, 1.0F}) {
    if (vkCmdBeginDebugUtilsLabelEXT == nullptr) {
        return;
    }
    const std::string terminatedName{name};
    VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    label.pLabelName = terminatedName.c_str();
    std::ranges::copy(color, label.color);
    vkCmdBeginDebugUtilsLabelEXT(commandBuffer, &label);
}

void endLabel(VkCommandBuffer commandBuffer) {
    if (vkCmdEndDebugUtilsLabelEXT != nullptr) {
        vkCmdEndDebugUtilsLabelEXT(commandBuffer);
    }
}

void prepareValidationEnvironment(bool validationRequested) {
    if (!validationRequested) {
        return;
    }
    if (const char* configured = SDL_getenv_unsafe("VK_LAYER_PATH");
        configured != nullptr && configured[0] != '\0') {
        const std::string_view paths{configured};
#if defined(_WIN32)
        constexpr char kSeparator = ';';
#else
        constexpr char kSeparator = ':';
#endif
        bool hasExistingDirectory{};
        std::size_t start{};
        while (start <= paths.size()) {
            const std::size_t end = paths.find(kSeparator, start);
            std::string_view item =
                paths.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start);
            if (item.size() >= 2 && item.front() == '"' && item.back() == '"') {
                item.remove_prefix(1);
                item.remove_suffix(1);
            }
            std::error_code error;
            if (!item.empty() && std::filesystem::is_directory(std::filesystem::path{item}, error)) {
                hasExistingDirectory = true;
                break;
            }
            if (end == std::string_view::npos) {
                break;
            }
            start = end + 1;
        }
        if (!hasExistingDirectory) {
            spdlog::warn("Ignoring stale VK_LAYER_PATH='{}'; no listed directory exists", configured);
            SDL_unsetenv_unsafe("VK_LAYER_PATH");
        }
    }

    // Vulkan Configurator's global override can redirect layer discovery to an
    // obsolete SDK. Arsenal requests validation directly and owns its settings.
    if (SDL_getenv_unsafe("DISABLE_VK_LAYER_LUNARG_override") == nullptr) {
        SDL_setenv_unsafe("DISABLE_VK_LAYER_LUNARG_override", "1", true);
    }
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT type,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data,
                                             void* userData) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT &&
        (type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) != 0 && userData != nullptr) {
        static_cast<std::atomic_uint32_t*>(userData)->fetch_add(1, std::memory_order_relaxed);
    }
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        spdlog::error("Vulkan: {}", data->pMessage);
    } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        spdlog::warn("Vulkan: {}", data->pMessage);
    } else {
        spdlog::debug("Vulkan: {}", data->pMessage);
    }
    return VK_FALSE;
}

[[nodiscard]] std::string versionString(std::uint32_t version) {
    return std::to_string(VK_API_VERSION_MAJOR(version)) + "." +
           std::to_string(VK_API_VERSION_MINOR(version)) + "." +
           std::to_string(VK_API_VERSION_PATCH(version));
}

[[nodiscard]] std::uint64_t alignUp(std::uint64_t value, std::uint64_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const std::uint64_t remainder = value % alignment;
    return remainder == 0 ? value : value + alignment - remainder;
}

[[nodiscard]] std::uint16_t floatToHalf(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    std::uint32_t mantissa = bits & 0x7fffffU;
    if (exponent == 0xffU) {
        return static_cast<std::uint16_t>(sign | (mantissa == 0 ? 0x7c00U : 0x7e00U));
    }
    const int halfExponent = static_cast<int>(exponent) - 127 + 15;
    if (halfExponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    if (halfExponent <= 0) {
        if (halfExponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mantissa |= 0x800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - halfExponent);
        const std::uint32_t rounded = (mantissa + (1U << (shift - 1U))) >> shift;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const std::uint32_t rounded = mantissa + 0x1000U;
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(halfExponent) << 10U) |
                                      ((rounded >> 13U) & 0x3ffU));
}

[[nodiscard]] std::array<float, 3> normalizeVector(std::array<float, 3> value) {
    const float lengthSquared = value[0] * value[0] + value[1] * value[1] + value[2] * value[2];
    if (lengthSquared <= 1.0e-20F) {
        return {0.0F, 0.0F, 1.0F};
    }
    const float inverseLength = 1.0F / std::sqrt(lengthSquared);
    return {value[0] * inverseLength, value[1] * inverseLength, value[2] * inverseLength};
}

[[nodiscard]] std::array<float, 3> cubeDirection(std::uint32_t face, std::uint32_t x, std::uint32_t y,
                                                 std::uint32_t extent) {
    const float u = (2.0F * (static_cast<float>(x) + 0.5F) / static_cast<float>(extent)) - 1.0F;
    const float v = (2.0F * (static_cast<float>(y) + 0.5F) / static_cast<float>(extent)) - 1.0F;
    switch (face) {
    case 0:
        return normalizeVector({1.0F, -v, -u});
    case 1:
        return normalizeVector({-1.0F, -v, u});
    case 2:
        return normalizeVector({u, 1.0F, v});
    case 3:
        return normalizeVector({u, -1.0F, -v});
    case 4:
        return normalizeVector({u, -v, 1.0F});
    default:
        return normalizeVector({-u, -v, -1.0F});
    }
}

[[nodiscard]] std::array<float, 4> sampleEquirectangular(const assets::DecodedHdrImage& image,
                                                         std::array<float, 3> direction) {
    constexpr float kPi = 3.14159265358979323846F;
    const float u = std::atan2(direction[1], direction[0]) / (2.0F * kPi) + 0.5F;
    const float v = std::acos(std::clamp(direction[2], -1.0F, 1.0F)) / kPi;
    const float px = u * static_cast<float>(image.width) - 0.5F;
    const float py = v * static_cast<float>(image.height) - 0.5F;
    const int x0 = static_cast<int>(std::floor(px));
    const int y0 = static_cast<int>(std::floor(py));
    const float tx = px - std::floor(px);
    const float ty = py - std::floor(py);
    std::array<float, 4> result{};
    for (int sampleY = 0; sampleY < 2; ++sampleY) {
        const int wrappedY = std::clamp(y0 + sampleY, 0, static_cast<int>(image.height) - 1);
        for (int sampleX = 0; sampleX < 2; ++sampleX) {
            const int wrappedX =
                ((x0 + sampleX) % static_cast<int>(image.width) + static_cast<int>(image.width)) %
                static_cast<int>(image.width);
            const float weight = (sampleX == 0 ? 1.0F - tx : tx) * (sampleY == 0 ? 1.0F - ty : ty);
            const std::size_t source = (static_cast<std::size_t>(wrappedY) * image.width + wrappedX) * 4U;
            for (std::size_t channel = 0; channel < 4; ++channel) {
                result[channel] += image.rgba32f[source + channel] * weight;
            }
        }
    }
    return result;
}

void storeHalf4(std::vector<std::byte>& payload, std::size_t& offset, const std::array<float, 4>& value) {
    for (float channel : value) {
        const std::uint16_t half = floatToHalf(channel);
        std::memcpy(payload.data() + offset, &half, sizeof(half));
        offset += sizeof(half);
    }
}

[[nodiscard]] std::expected<assets::EnvironmentCacheData, std::string>
preprocessEnvironment(const assets::DecodedHdrImage& source, const assets::Digest& sourceHash) {
    assets::EnvironmentCacheData result;
    result.header.sourceHash = sourceHash;
    auto payloadSize = assets::environmentPayloadSize(result.header);
    if (!payloadSize || *payloadSize > std::numeric_limits<std::size_t>::max()) {
        return std::unexpected(payloadSize ? "environment cache is too large" : payloadSize.error());
    }
    result.payload.resize(static_cast<std::size_t>(*payloadSize));

    std::array<float, 4> average{};
    double totalWeight{};
    constexpr float kPi = 3.14159265358979323846F;
    for (std::uint32_t y = 0; y < source.height; ++y) {
        const float theta = (static_cast<float>(y) + 0.5F) * kPi / static_cast<float>(source.height);
        const double weight = std::sin(theta);
        for (std::uint32_t x = 0; x < source.width; ++x) {
            const std::size_t pixel = (static_cast<std::size_t>(y) * source.width + x) * 4U;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                average[channel] += static_cast<float>(source.rgba32f[pixel + channel] * weight);
            }
            totalWeight += weight;
        }
    }
    if (totalWeight > 0.0) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            average[channel] /= static_cast<float>(totalWeight);
        }
    }
    average[3] = 1.0F;

    std::size_t offset = static_cast<std::size_t>(result.header.sourceOffset);
    if (offset == 0) {
        offset = sizeof(assets::EnvironmentCacheHeader);
    }
    offset -= sizeof(assets::EnvironmentCacheHeader);
    for (std::uint32_t face = 0; face < 6; ++face) {
        for (std::uint32_t y = 0; y < result.header.sourceResolution; ++y) {
            for (std::uint32_t x = 0; x < result.header.sourceResolution; ++x) {
                storeHalf4(
                    result.payload, offset,
                    sampleEquirectangular(source, cubeDirection(face, x, y, result.header.sourceResolution)));
            }
        }
    }

    for (std::uint32_t face = 0; face < 6; ++face) {
        for (std::uint32_t y = 0; y < result.header.irradianceResolution; ++y) {
            for (std::uint32_t x = 0; x < result.header.irradianceResolution; ++x) {
                const auto direction = cubeDirection(face, x, y, result.header.irradianceResolution);
                const auto directional = sampleEquirectangular(source, direction);
                std::array<float, 4> irradiance{};
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    irradiance[channel] = (average[channel] * 0.75F + directional[channel] * 0.25F) * kPi;
                }
                irradiance[3] = 1.0F;
                storeHalf4(result.payload, offset, irradiance);
            }
        }
    }

    std::uint32_t extent = result.header.specularResolution;
    for (std::uint32_t mip = 0; mip < result.header.specularMipCount; ++mip) {
        const float roughness =
            result.header.specularMipCount > 1
                ? static_cast<float>(mip) / static_cast<float>(result.header.specularMipCount - 1)
                : 0.0F;
        const float blend = roughness * roughness;
        for (std::uint32_t face = 0; face < 6; ++face) {
            for (std::uint32_t y = 0; y < extent; ++y) {
                for (std::uint32_t x = 0; x < extent; ++x) {
                    auto filtered = sampleEquirectangular(source, cubeDirection(face, x, y, extent));
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        filtered[channel] = std::lerp(filtered[channel], average[channel], blend);
                    }
                    storeHalf4(result.payload, offset, filtered);
                }
            }
        }
        extent = std::max(1U, extent / 2U);
    }

    for (std::uint32_t y = 0; y < result.header.brdfResolution; ++y) {
        const float roughness =
            (static_cast<float>(y) + 0.5F) / static_cast<float>(result.header.brdfResolution);
        for (std::uint32_t x = 0; x < result.header.brdfResolution; ++x) {
            const float noV =
                (static_cast<float>(x) + 0.5F) / static_cast<float>(result.header.brdfResolution);
            const std::array<float, 4> c0{-1.0F, -0.0275F, -0.572F, 0.022F};
            const std::array<float, 4> c1{1.0F, 0.0425F, 1.04F, -0.04F};
            std::array<float, 4> r{};
            for (std::size_t channel = 0; channel < 4; ++channel) {
                r[channel] = roughness * c0[channel] + c1[channel];
            }
            const float a004 = std::min(r[0] * r[0], std::exp2(-9.28F * noV)) * r[0] + r[1];
            const std::array<std::uint16_t, 2> brdf{floatToHalf(-1.04F * a004 + r[2]),
                                                    floatToHalf(1.04F * a004 + r[3])};
            std::memcpy(result.payload.data() + offset, brdf.data(), sizeof(brdf));
            offset += sizeof(brdf);
        }
    }
    if (offset != result.payload.size()) {
        return std::unexpected("environment preprocessing produced an invalid payload size");
    }
    return result;
}

struct SceneCameraFit {
    std::array<float, 3> center{};
    std::array<float, 3> halfExtent{0.5F, 0.5F, 0.5F};
};

[[nodiscard]] SceneCameraFit measureScene(std::span<const std::byte> bytes,
                                          const assets::CookedMeshHeader& header) {
    std::array<float, 3> minimum{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                                 std::numeric_limits<float>::max()};
    std::array<float, 3> maximum{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                                 std::numeric_limits<float>::lowest()};
    const auto includePrimitive = [&](const assets::CookedPrimitive& primitive,
                                      const assets::CookedInstance* instance) {
        for (std::uint32_t corner = 0; corner < 8; ++corner) {
            std::array<float, 3> position{};
            for (std::size_t axis = 0; axis < 3; ++axis) {
                position[axis] = primitive.positionMinimum[axis] +
                                 (((corner >> axis) & 1U) != 0 ? primitive.positionExtent[axis] : 0.0F);
            }
            if (instance != nullptr) {
                const std::array<float, 4> local{position[0], position[1], position[2], 1.0F};
                position = {
                    std::inner_product(instance->worldRow0.begin(), instance->worldRow0.end(), local.begin(),
                                       0.0F),
                    std::inner_product(instance->worldRow1.begin(), instance->worldRow1.end(), local.begin(),
                                       0.0F),
                    std::inner_product(instance->worldRow2.begin(), instance->worldRow2.end(), local.begin(),
                                       0.0F),
                };
            }
            for (std::size_t axis = 0; axis < 3; ++axis) {
                minimum[axis] = std::min(minimum[axis], position[axis]);
                maximum[axis] = std::max(maximum[axis], position[axis]);
            }
        }
    };
    for (std::uint64_t index = 0; index < header.instanceCount; ++index) {
        assets::CookedInstance instance;
        const std::size_t instanceOffset = static_cast<std::size_t>(header.instanceOffset) +
                                           static_cast<std::size_t>(index) * sizeof(instance);
        std::memcpy(&instance, bytes.data() + instanceOffset, sizeof(instance));
        if (instance.primitiveIndex >= header.primitiveCount) {
            continue;
        }
        assets::CookedPrimitive primitive;
        const std::size_t offset =
            static_cast<std::size_t>(header.primitiveOffset) + instance.primitiveIndex * sizeof(primitive);
        std::memcpy(&primitive, bytes.data() + offset, sizeof(primitive));
        includePrimitive(primitive, &instance);
    }
    if (header.instanceCount == 0) {
        for (std::uint64_t index = 0; index < header.primitiveCount; ++index) {
            assets::CookedPrimitive primitive;
            const std::size_t offset = static_cast<std::size_t>(header.primitiveOffset) +
                                       static_cast<std::size_t>(index) * sizeof(primitive);
            std::memcpy(&primitive, bytes.data() + offset, sizeof(primitive));
            includePrimitive(primitive, nullptr);
        }
    }
    if (header.primitiveCount == 0 ||
        (header.instanceCount != 0 && minimum[0] == std::numeric_limits<float>::max())) {
        minimum = {-0.5F, -0.5F, -0.5F};
        maximum = {0.5F, 0.5F, 0.5F};
    }
    std::array<float, 3> center{};
    std::array<float, 3> halfExtent{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        center[axis] = (minimum[axis] + maximum[axis]) * 0.5F;
        halfExtent[axis] = std::max((maximum[axis] - minimum[axis]) * 0.5F, 0.001F);
    }
    return {center, halfExtent};
}

[[nodiscard]] float dot3(const std::array<float, 3>& left, const std::array<float, 3>& right) {
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
}

[[nodiscard]] std::array<float, 3> cross3(const std::array<float, 3>& left,
                                          const std::array<float, 3>& right) {
    return {left[1] * right[2] - left[2] * right[1], left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0]};
}

[[nodiscard]] std::array<float, 3> normalized3(const std::array<float, 3>& value,
                                               const std::array<float, 3>& fallback) {
    const float lengthSquared = dot3(value, value);
    if (!(lengthSquared > 1.0e-12F) || !std::isfinite(lengthSquared)) {
        return fallback;
    }
    const float inverseLength = 1.0F / std::sqrt(lengthSquared);
    return {value[0] * inverseLength, value[1] * inverseLength, value[2] * inverseLength};
}

struct OrbitCamera {
    std::array<float, 16> mvp{};
    std::array<float, 3> eye{};
    std::array<float, 3> right{};
    std::array<float, 3> up{};
    std::array<float, 3> forward{};
    float tanHalfFov{};
    float tanHalfFovAspect{};
};

[[nodiscard]] OrbitCamera perspectiveCamera(const std::array<float, 3>& eye,
                                            const std::array<float, 3>& forward, float aspect,
                                            float nearPlane) {
    aspect = std::max(aspect, 0.01F);
    constexpr float kVerticalFovRadians = 60.0F * 3.14159265358979323846F / 180.0F;
    const float tangent = std::tan(kVerticalFovRadians * 0.5F);
    const std::array<float, 3> normalizedForward = normalized3(forward, {1.0F, 0.0F, 0.0F});
    const std::array<float, 3> backward{-normalizedForward[0], -normalizedForward[1], -normalizedForward[2]};
    const std::array<float, 3> right = normalized3(cross3({0.0F, 0.0F, 1.0F}, backward), {0.0F, 1.0F, 0.0F});
    const std::array<float, 3> cameraUp = cross3(backward, right);
    const float focalLength = 1.0F / tangent;
    const float horizontalScale = focalLength / aspect;
    nearPlane = std::max(nearPlane, 0.0001F);

    // With a positive-height Vulkan viewport, NDC +Y maps toward increasing
    // framebuffer Y. Keeping camera-up positive avoids a second Y conversion.
    OrbitCamera result;
    result.mvp = {
        right[0] * horizontalScale,
        right[1] * horizontalScale,
        right[2] * horizontalScale,
        -dot3(right, eye) * horizontalScale,
        cameraUp[0] * focalLength,
        cameraUp[1] * focalLength,
        cameraUp[2] * focalLength,
        -dot3(cameraUp, eye) * focalLength,
        0.0F,
        0.0F,
        0.0F,
        nearPlane,
        normalizedForward[0],
        normalizedForward[1],
        normalizedForward[2],
        -dot3(normalizedForward, eye),
    };
    result.eye = eye;
    result.right = right;
    result.up = cameraUp;
    result.forward = normalizedForward;
    result.tanHalfFov = tangent;
    result.tanHalfFovAspect = tangent * aspect;
    return result;
}

[[nodiscard]] OrbitCamera orbitCamera(const SceneCameraFit& fit, float aspect, float orbitRadians) {
    aspect = std::max(aspect, 0.01F);
    constexpr float kVerticalFovRadians = 60.0F * 3.14159265358979323846F / 180.0F;
    constexpr float kElevationRadians = 20.0F * 3.14159265358979323846F / 180.0F;
    const float verticalHalfFov = kVerticalFovRadians * 0.5F;
    const float tangent = std::tan(verticalHalfFov);
    const float horizontalHalfFov = std::atan(tangent * aspect);
    const float limitingHalfFov = std::max(std::min(verticalHalfFov, horizontalHalfFov), 0.01F);
    const float radius = std::max(std::sqrt(dot3(fit.halfExtent, fit.halfExtent)), 0.001F);
    const float distance = radius / std::sin(limitingHalfFov) * 1.12F;
    const float horizontalDistance = distance * std::cos(kElevationRadians);
    const std::array<float, 3> eye{fit.center[0] + std::cos(orbitRadians) * horizontalDistance,
                                   fit.center[1] + std::sin(orbitRadians) * horizontalDistance,
                                   fit.center[2] + std::sin(kElevationRadians) * distance};
    const float nearPlane = std::max(distance * 0.0001F, 0.0001F);
    return perspectiveCamera(eye, {fit.center[0] - eye[0], fit.center[1] - eye[1], fit.center[2] - eye[2]},
                             aspect, nearPlane);
}

void requireFeature(std::vector<RequirementIssue>& issues, bool available, std::string name) {
    if (!available) {
        issues.push_back({"feature", std::move(name), "required modern renderer feature is false"});
    }
}

void requireProperty(std::vector<RequirementIssue>& issues, bool available, std::string name,
                     std::string detail) {
    if (!available) {
        issues.push_back({"property", std::move(name), std::move(detail)});
    }
}

void requireFormat(std::vector<RequirementIssue>& issues, VkPhysicalDevice device, VkFormat format,
                   VkFormatFeatureFlags2 required, std::string name, std::string usage) {
    VkFormatProperties3 properties3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 properties2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    properties2.pNext = &properties3;
    vkGetPhysicalDeviceFormatProperties2(device, format, &properties2);
    if ((properties3.optimalTilingFeatures & required) != required) {
        issues.push_back({"format", std::move(name), std::move(usage)});
    }
}

void requireBufferFormat(std::vector<RequirementIssue>& issues, VkPhysicalDevice device, VkFormat format,
                         VkFormatFeatureFlags2 required, std::string name, std::string usage) {
    VkFormatProperties3 properties3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 properties2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    properties2.pNext = &properties3;
    vkGetPhysicalDeviceFormatProperties2(device, format, &properties2);
    if ((properties3.bufferFeatures & required) != required) {
        issues.push_back({"format", std::move(name), std::move(usage)});
    }
}

[[nodiscard]] QueueSelection selectQueues(VkPhysicalDevice device, VkSurfaceKHR surface) {
    std::uint32_t count{};
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());

    QueueSelection selection;
    std::uint32_t anyCompute = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t anyTransfer = std::numeric_limits<std::uint32_t>::max();
    for (std::uint32_t index = 0; index < count; ++index) {
        VkBool32 present = VK_FALSE;
        if (surface != VK_NULL_HANDLE) {
            vkGetPhysicalDeviceSurfaceSupportKHR(device, index, surface, &present);
        } else {
            present = VK_TRUE;
        }
        if (selection.graphics == std::numeric_limits<std::uint32_t>::max() &&
            (families[index].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 && present == VK_TRUE) {
            selection.graphics = index;
        }
        if (anyCompute == std::numeric_limits<std::uint32_t>::max() &&
            (families[index].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            anyCompute = index;
        }
        if (anyTransfer == std::numeric_limits<std::uint32_t>::max() &&
            (families[index].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0) {
            anyTransfer = index;
        }
        if ((families[index].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 &&
            (families[index].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
            selection.compute = index;
        }
        if ((families[index].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 &&
            (families[index].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0) {
            selection.transfer = index;
        }
    }
    if (selection.compute == std::numeric_limits<std::uint32_t>::max()) {
        selection.compute = anyCompute;
    }
    if (selection.transfer == std::numeric_limits<std::uint32_t>::max()) {
        selection.transfer = anyTransfer;
    }
    return selection;
}

[[nodiscard]] Candidate evaluateCandidate(VkPhysicalDevice device, VkSurfaceKHR surface) {
    Candidate candidate;
    candidate.device = device;

    std::uint32_t extensionCount{};
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> extensionProperties(extensionCount);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, extensionProperties.data());
    for (const auto& extension : extensionProperties) {
        candidate.extensions.emplace(extension.extensionName);
    }

    VkPhysicalDeviceIDProperties idProperties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    candidate.heapProperties.pNext = nullptr;
    idProperties.pNext = candidate.extensions.contains(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME)
                             ? &candidate.heapProperties
                             : nullptr;
    VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties2.pNext = &idProperties;
    vkGetPhysicalDeviceProperties2(device, &properties2);
    candidate.properties = properties2.properties;

    if (candidate.properties.apiVersion < VK_API_VERSION_1_4) {
        candidate.issues.push_back(
            {"api", "Vulkan 1.4", "device reports " + versionString(candidate.properties.apiVersion)});
    }
    for (const char* extension : kRequiredDeviceExtensions) {
        if (!candidate.extensions.contains(extension)) {
            candidate.issues.push_back({"extension", extension, "not advertised by the physical device"});
        }
    }

    VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceDescriptorHeapFeaturesEXT descriptorHeap{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untypedPointers{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR};
    VkPhysicalDeviceMeshShaderFeaturesEXT meshShader{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR computeDerivatives{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
    VkPhysicalDeviceShaderObjectFeaturesEXT shaderObject{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructure{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT dynamicState{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT dynamicState2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT dynamicState3{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vertexInput{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceFaultFeaturesEXT deviceFault{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};

    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &features12;
    features12.pNext = &features13;
    features13.pNext = &descriptorHeap;
    descriptorHeap.pNext = &untypedPointers;
    untypedPointers.pNext = &meshShader;
    meshShader.pNext = &barycentric;
    barycentric.pNext = &computeDerivatives;
    computeDerivatives.pNext = &shaderObject;
    shaderObject.pNext = &accelerationStructure;
    accelerationStructure.pNext = &rayQuery;
    rayQuery.pNext = &dynamicState;
    dynamicState.pNext = &dynamicState2;
    dynamicState2.pNext = &dynamicState3;
    dynamicState3.pNext = &vertexInput;
    vertexInput.pNext = candidate.extensions.contains(VK_EXT_DEVICE_FAULT_EXTENSION_NAME)
                            ? static_cast<void*>(&deviceFault)
                            : nullptr;
    vkGetPhysicalDeviceFeatures2(device, &features);
    candidate.deviceFault = deviceFault.deviceFault == VK_TRUE;

    requireFeature(candidate.issues, features.features.samplerAnisotropy == VK_TRUE, "samplerAnisotropy");
    requireFeature(candidate.issues, features.features.shaderInt64 == VK_TRUE, "shaderInt64");
    requireFeature(candidate.issues, features12.timelineSemaphore == VK_TRUE, "timelineSemaphore");
    requireFeature(candidate.issues, features12.bufferDeviceAddress == VK_TRUE, "bufferDeviceAddress");
    // Split radiance cascades insert probes into lockless 64-bit-keyed hashmaps.
    requireFeature(candidate.issues, features12.shaderBufferInt64Atomics == VK_TRUE, "shaderBufferInt64Atomics");
    requireFeature(candidate.issues, features13.dynamicRendering == VK_TRUE, "dynamicRendering");
    requireFeature(candidate.issues, features13.synchronization2 == VK_TRUE, "synchronization2");
    requireFeature(candidate.issues, features13.shaderDemoteToHelperInvocation == VK_TRUE,
                   "shaderDemoteToHelperInvocation");
    requireFeature(candidate.issues, descriptorHeap.descriptorHeap == VK_TRUE, "descriptorHeap");
    requireFeature(candidate.issues, untypedPointers.shaderUntypedPointers == VK_TRUE,
                   "shaderUntypedPointers");
    requireFeature(candidate.issues, meshShader.meshShader == VK_TRUE, "meshShader");
    requireFeature(candidate.issues, meshShader.taskShader == VK_TRUE, "taskShader");
    requireFeature(candidate.issues, barycentric.fragmentShaderBarycentric == VK_TRUE,
                   "fragmentShaderBarycentric");
    requireFeature(candidate.issues, computeDerivatives.computeDerivativeGroupQuads == VK_TRUE,
                   "computeDerivativeGroupQuads");
    requireFeature(candidate.issues, shaderObject.shaderObject == VK_TRUE, "shaderObject");
    requireFeature(candidate.issues, accelerationStructure.accelerationStructure == VK_TRUE,
                   "accelerationStructure");
    requireFeature(candidate.issues, rayQuery.rayQuery == VK_TRUE, "rayQuery");
    requireFeature(candidate.issues, dynamicState.extendedDynamicState == VK_TRUE, "extendedDynamicState");
    requireFeature(candidate.issues, dynamicState2.extendedDynamicState2 == VK_TRUE, "extendedDynamicState2");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3DepthClampEnable == VK_TRUE,
                   "extendedDynamicState3DepthClampEnable");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3PolygonMode == VK_TRUE,
                   "extendedDynamicState3PolygonMode");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3RasterizationSamples == VK_TRUE,
                   "extendedDynamicState3RasterizationSamples");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3SampleMask == VK_TRUE,
                   "extendedDynamicState3SampleMask");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3AlphaToCoverageEnable == VK_TRUE,
                   "extendedDynamicState3AlphaToCoverageEnable");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3AlphaToOneEnable == VK_TRUE,
                   "extendedDynamicState3AlphaToOneEnable");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3LogicOpEnable == VK_TRUE,
                   "extendedDynamicState3LogicOpEnable");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3ColorBlendEnable == VK_TRUE,
                   "extendedDynamicState3ColorBlendEnable");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3ColorBlendEquation == VK_TRUE,
                   "extendedDynamicState3ColorBlendEquation");
    requireFeature(candidate.issues, dynamicState3.extendedDynamicState3ColorWriteMask == VK_TRUE,
                   "extendedDynamicState3ColorWriteMask");
    requireFeature(candidate.issues, vertexInput.vertexInputDynamicState == VK_TRUE,
                   "vertexInputDynamicState");

    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    const bool resourceAlignmentValid = candidate.heapProperties.resourceHeapAlignment != 0;
    const bool samplerAlignmentValid = candidate.heapProperties.samplerHeapAlignment != 0;
    requireProperty(candidate.issues, resourceAlignmentValid, "resourceHeapAlignment",
                    "descriptor-heap resource alignment is zero or unavailable");
    requireProperty(candidate.issues, samplerAlignmentValid, "samplerHeapAlignment",
                    "descriptor-heap sampler alignment is zero or unavailable");
    requireProperty(candidate.issues,
                    candidate.heapProperties.imageDescriptorSize != 0 &&
                        candidate.heapProperties.bufferDescriptorSize != 0 &&
                        candidate.heapProperties.samplerDescriptorSize != 0,
                    "descriptor sizes", "image, buffer, and sampler descriptor sizes must all be non-zero");
    requireProperty(candidate.issues,
                    candidate.heapProperties.imageDescriptorAlignment != 0 &&
                        candidate.heapProperties.bufferDescriptorAlignment != 0 &&
                        candidate.heapProperties.samplerDescriptorAlignment != 0,
                    "descriptor alignments",
                    "image, buffer, and sampler descriptor alignments must all be non-zero");
    const std::uint64_t unifiedResourceStride =
        std::max(candidate.heapProperties.imageDescriptorSize, candidate.heapProperties.bufferDescriptorSize);
    requireProperty(candidate.issues,
                    unifiedResourceStride != 0 &&
                        unifiedResourceStride % candidate.heapProperties.imageDescriptorAlignment == 0 &&
                        unifiedResourceStride % candidate.heapProperties.bufferDescriptorAlignment == 0,
                    "unified resource descriptor stride",
                    "the maximum resource descriptor size must satisfy image and buffer alignment");
    const std::uint64_t requiredResourceHeap =
        resourceAlignmentValid ? alignUp(candidate.heapProperties.minResourceHeapReservedRange + 8 * kMiB,
                                         candidate.heapProperties.resourceHeapAlignment)
                               : std::numeric_limits<std::uint64_t>::max();
    constexpr std::uint64_t kRequiredSamplerDescriptors = 4'000;
    const std::uint64_t requiredSamplerHeap =
        samplerAlignmentValid
            ? alignUp(candidate.heapProperties.minSamplerHeapReservedRange +
                          kRequiredSamplerDescriptors * candidate.heapProperties.samplerDescriptorSize,
                      candidate.heapProperties.samplerHeapAlignment)
            : std::numeric_limits<std::uint64_t>::max();
    requireProperty(candidate.issues, candidate.heapProperties.maxResourceHeapSize >= requiredResourceHeap,
                    "maxResourceHeapSize",
                    "reported " + std::to_string(candidate.heapProperties.maxResourceHeapSize) +
                        " bytes; requires " + std::to_string(requiredResourceHeap));
    requireProperty(candidate.issues, candidate.heapProperties.maxSamplerHeapSize >= requiredSamplerHeap,
                    "maxSamplerHeapSize",
                    "reported " + std::to_string(candidate.heapProperties.maxSamplerHeapSize) +
                        " bytes; requires " + std::to_string(requiredSamplerHeap) +
                        " for 4,000 application samplers");
    requireProperty(candidate.issues, candidate.heapProperties.maxPushDataSize >= 256, "maxPushDataSize",
                    "at least 256 bytes of descriptor-heap push data are required");

    requireFormat(candidate.issues, device, VK_FORMAT_R32G32_UINT,
                  VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT,
                  "VK_FORMAT_R32G32_UINT",
                  "visibility IDs require optimal-tiled color-attachment and sampled-image support");
    requireFormat(candidate.issues, device, VK_FORMAT_R16G16_UNORM,
                  VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT,
                  "VK_FORMAT_R16G16_UNORM",
                  "visibility barycentrics require optimal-tiled color-attachment and sampled-image support");
    requireFormat(candidate.issues, device, VK_FORMAT_D32_SFLOAT,
                  VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT,
                  "VK_FORMAT_D32_SFLOAT",
                  "reverse-Z depth requires optimal-tiled depth-attachment and sampled-image support");
    requireFormat(candidate.issues, device, VK_FORMAT_R8G8B8A8_SRGB,
                  VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT,
                  "VK_FORMAT_R8G8B8A8_SRGB",
                  "embedded base-color textures require sampled-image and transfer-destination support");
    requireFormat(candidate.issues, device, VK_FORMAT_R8G8B8A8_UNORM,
                  VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT,
                  "VK_FORMAT_R8G8B8A8_UNORM",
                  "embedded material-data textures require sampled-image and transfer-destination support");
    constexpr VkFormatFeatureFlags2 kCookedTextureFeatures =
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
    requireFormat(candidate.issues, device, VK_FORMAT_BC4_UNORM_BLOCK, kCookedTextureFeatures,
                  "VK_FORMAT_BC4_UNORM_BLOCK",
                  "single-channel cooked textures require BC4 sampling and transfer upload support");
    requireFormat(candidate.issues, device, VK_FORMAT_BC5_UNORM_BLOCK, kCookedTextureFeatures,
                  "VK_FORMAT_BC5_UNORM_BLOCK",
                  "cooked normal maps require BC5 sampling and transfer upload support");
    requireFormat(candidate.issues, device, VK_FORMAT_BC7_UNORM_BLOCK, kCookedTextureFeatures,
                  "VK_FORMAT_BC7_UNORM_BLOCK",
                  "linear cooked textures require BC7 sampling and transfer upload support");
    requireFormat(candidate.issues, device, VK_FORMAT_BC7_SRGB_BLOCK, kCookedTextureFeatures,
                  "VK_FORMAT_BC7_SRGB_BLOCK",
                  "sRGB cooked textures require BC7 sampling and transfer upload support");
    requireFormat(candidate.issues, device, VK_FORMAT_R16G16B16A16_SFLOAT,
                  VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT,
                  "VK_FORMAT_R16G16B16A16_SFLOAT",
                  "HDR lighting requires color-attachment, storage-image, and sampled-image support");
    requireFormat(candidate.issues, device, VK_FORMAT_R8_UNORM,
                  VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                      VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT,
                  "VK_FORMAT_R8_UNORM", "the overlay font atlas is a filtered single-channel texture");
    requireFormat(candidate.issues, device, VK_FORMAT_R16G16B16A16_SFLOAT,
                  VK_FORMAT_FEATURE_2_BLIT_SRC_BIT | VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
                      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
                  "VK_FORMAT_R16G16B16A16_SFLOAT",
                  "the refraction copy of the opaque HDR image is downsampled with linear blits");
    constexpr VkFormatFeatureFlags2 kUntypedStorageFeatures = VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                                                              VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                                                              VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
    requireFormat(candidate.issues, device, VK_FORMAT_R16G16B16A16_SFLOAT, kUntypedStorageFeatures,
                  "VK_FORMAT_R16G16B16A16_SFLOAT",
                  "ray-traced reflection denoising reads and writes storage images without a declared format");
    requireFormat(candidate.issues, device, VK_FORMAT_R32G32B32A32_UINT, kUntypedStorageFeatures,
                  "VK_FORMAT_R32G32B32A32_UINT",
                  "the ray-traced reflection guide requires format-less storage-image reads and writes");
    requireFormat(candidate.issues, device, VK_FORMAT_R16G16_SFLOAT,
                  VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT,
                  "VK_FORMAT_R16G16_SFLOAT",
                  "motion vectors require optimal-tiled storage-image and sampled-image support");
    requireFormat(candidate.issues, device, VK_FORMAT_R32_SFLOAT,
                  VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT,
                  "VK_FORMAT_R32_SFLOAT",
                  "the hierarchical depth buffer requires storage-image and sampled-image support");
    requireBufferFormat(candidate.issues, device, VK_FORMAT_R32G32B32_SFLOAT,
                        VK_FORMAT_FEATURE_2_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR,
                        "VK_FORMAT_R32G32B32_SFLOAT",
                        "ray tracing requires acceleration-structure vertex-buffer support");

    candidate.queues = selectQueues(device, surface);
    if (candidate.queues.graphics == std::numeric_limits<std::uint32_t>::max()) {
        candidate.issues.push_back(
            {"queue", "graphics+present", "no queue family supports both requirements"});
    }
    if (candidate.queues.compute == std::numeric_limits<std::uint32_t>::max()) {
        candidate.issues.push_back({"queue", "compute", "no queue family supports compute workloads"});
    }
    if (candidate.queues.transfer == std::numeric_limits<std::uint32_t>::max()) {
        candidate.issues.push_back({"queue", "transfer", "no queue family supports transfer workloads"});
    }
    if (candidate.queues.graphics != std::numeric_limits<std::uint32_t>::max()) {
        std::uint32_t familyCount{};
        vkGetPhysicalDeviceQueueFamilyProperties(device, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &familyCount, families.data());
        if (candidate.queues.graphics >= families.size() ||
            families[candidate.queues.graphics].timestampValidBits == 0) {
            candidate.issues.push_back(
                {"queue", "graphics timestamps", "selected graphics queue cannot report GPU timestamps"});
        } else {
            candidate.timestampValidBits = families[candidate.queues.graphics].timestampValidBits;
        }
    }
    VkSurfaceCapabilitiesKHR surfaceCapabilities{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface, &surfaceCapabilities) != VK_SUCCESS ||
        (surfaceCapabilities.supportedUsageFlags &
         (VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) !=
            (VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
        candidate.issues.push_back({"surface", "swapchain image usage",
                                    "transfer-destination and color-attachment usage are both required"});
    }
    std::uint32_t surfaceFormatCount{};
    vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &surfaceFormatCount, nullptr);
    if (surfaceFormatCount == 0) {
        candidate.issues.push_back({"surface", "format", "surface exposes no usable formats"});
    } else {
        std::vector<VkSurfaceFormatKHR> surfaceFormats(surfaceFormatCount);
        vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &surfaceFormatCount, surfaceFormats.data());
        const bool hasSrgb = std::ranges::any_of(surfaceFormats, [](const VkSurfaceFormatKHR& format) {
            return format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR &&
                   (format.format == VK_FORMAT_B8G8R8A8_SRGB || format.format == VK_FORMAT_R8G8B8A8_SRGB);
        });
        if (!hasSrgb) {
            candidate.issues.push_back(
                {"format", "SDR sRGB swapchain", "B8G8R8A8_SRGB or R8G8B8A8_SRGB is required"});
        }
    }
    std::uint32_t presentModeCount{};
    vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &presentModeCount, nullptr);
    if (presentModeCount == 0) {
        candidate.issues.push_back({"surface", "present mode", "surface exposes no present modes"});
    }

    VkPhysicalDeviceMemoryProperties2 memoryProperties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    if (candidate.extensions.contains(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
        memoryProperties.pNext = &budget;
    }
    vkGetPhysicalDeviceMemoryProperties2(device, &memoryProperties);
    for (std::uint32_t heap = 0; heap < memoryProperties.memoryProperties.memoryHeapCount; ++heap) {
        if ((memoryProperties.memoryProperties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) !=
            0) {
            candidate.memoryBudget += candidate.extensions.contains(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)
                                          ? budget.heapBudget[heap]
                                          : memoryProperties.memoryProperties.memoryHeaps[heap].size;
        }
    }
    return candidate;
}

[[nodiscard]] std::string uuidString(const std::uint8_t* bytes) {
    std::ostringstream stream;
    stream << std::hex << std::setfill('0');
    for (std::size_t index = 0; index < VK_UUID_SIZE; ++index) {
        stream << std::setw(2) << static_cast<unsigned>(bytes[index]);
    }
    return stream.str();
}

} // namespace

VulkanContext::~VulkanContext() {
    shutdown();
}

std::string VulkanContext::deviceFaultReport() const {
    if (!deviceFaultEnabled_ || device_ == VK_NULL_HANDLE || vkGetDeviceFaultInfoEXT == nullptr) {
        return "device-fault diagnostics are unavailable";
    }
    VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    const VkResult countResult = vkGetDeviceFaultInfoEXT(device_, &counts, nullptr);
    if (countResult != VK_SUCCESS) {
        return "vkGetDeviceFaultInfoEXT count query failed with VkResult " + std::to_string(countResult);
    }
    std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendorInfos(counts.vendorInfoCount);
    std::vector<std::byte> vendorBinary(static_cast<std::size_t>(counts.vendorBinarySize));
    VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
    info.pAddressInfos = addresses.data();
    info.pVendorInfos = vendorInfos.data();
    info.pVendorBinaryData = vendorBinary.data();
    const VkResult reportResult = vkGetDeviceFaultInfoEXT(device_, &counts, &info);
    if (reportResult != VK_SUCCESS) {
        return "vkGetDeviceFaultInfoEXT report query failed with VkResult " + std::to_string(reportResult);
    }
    std::ostringstream report;
    report << "device fault: " << info.description << "; address records=" << counts.addressInfoCount
           << ", vendor records=" << counts.vendorInfoCount
           << ", vendor binary bytes=" << counts.vendorBinarySize;
    for (std::size_t index = 0; index < addresses.size(); ++index) {
        report << "; address[" << index << "] type=" << addresses[index].addressType << " reported=0x"
               << std::hex << addresses[index].reportedAddress << " precision=0x"
               << addresses[index].addressPrecision << std::dec;
    }
    return report.str();
}

std::string VulkanContext::resultMessage(std::string_view operation, VkResult result) const {
    std::string message{operation};
    message += " failed with VkResult " + std::to_string(result);
    if (result == VK_ERROR_DEVICE_LOST) {
        message += "; " + deviceFaultReport();
    }
    return message;
}

std::expected<RendererCapabilities, RendererError> VulkanContext::initialize(SDL_Window* window,
                                                                             const RendererConfig& config) {
    if (window == nullptr) {
        return std::unexpected(RendererError{RendererErrorCode::InvalidConfiguration, "SDL window is null"});
    }
    prepareValidationEnvironment(config.validation);
    if (const VkResult result = volkInitialize(); result != VK_SUCCESS) {
        return std::unexpected(
            RendererError{RendererErrorCode::LoaderUnavailable,
                          "unable to load the Vulkan loader (VkResult " + std::to_string(result) + ")"});
    }

    std::uint32_t sdlExtensionCount{};
    const char* const* sdlExtensions = SDL_Vulkan_GetInstanceExtensions(&sdlExtensionCount);
    if (sdlExtensions == nullptr) {
        return std::unexpected(
            RendererError{RendererErrorCode::InstanceCreationFailed,
                          "SDL failed to report Vulkan instance extensions: " + std::string{SDL_GetError()}});
    }
    std::vector<const char*> instanceExtensions(sdlExtensions, sdlExtensions + sdlExtensionCount);
    std::vector<const char*> layers;
    std::uint32_t availableInstanceExtensionCount{};
    vkEnumerateInstanceExtensionProperties(nullptr, &availableInstanceExtensionCount, nullptr);
    std::vector<VkExtensionProperties> availableInstanceExtensions(availableInstanceExtensionCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &availableInstanceExtensionCount,
                                           availableInstanceExtensions.data());
    const auto hasInstanceExtension = [&](std::string_view name) {
        return std::ranges::any_of(availableInstanceExtensions, [&](const VkExtensionProperties& extension) {
            return name == extension.extensionName;
        });
    };
    const bool swapchainColorspaceEnabled = hasInstanceExtension(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    if (swapchainColorspaceEnabled) {
        instanceExtensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    }
    const bool debugUtilsEnabled = hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (debugUtilsEnabled) {
        instanceExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    if (config.validation) {
        std::uint32_t availableLayerCount{};
        vkEnumerateInstanceLayerProperties(&availableLayerCount, nullptr);
        std::vector<VkLayerProperties> availableLayers(availableLayerCount);
        vkEnumerateInstanceLayerProperties(&availableLayerCount, availableLayers.data());
        const bool hasValidationLayer =
            std::ranges::any_of(availableLayers, [](const VkLayerProperties& layer) {
                return std::string_view{layer.layerName} == "VK_LAYER_KHRONOS_validation";
            });
        std::vector<RequirementIssue> instanceIssues;
        if (!hasValidationLayer) {
            instanceIssues.push_back({"instance-layer", "VK_LAYER_KHRONOS_validation",
                                      "validation was requested but the layer is absent; install the Vulkan "
                                      "1.4.357 SDK or launch with --no-validation"});
        }
        if (!debugUtilsEnabled) {
            instanceIssues.push_back({"instance-extension", VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
                                      "validation was requested but extension is absent"});
        }
        if (!instanceIssues.empty()) {
            return std::unexpected(RendererError{RendererErrorCode::InstanceCreationFailed,
                                                 "requested Vulkan instance diagnostics are unavailable",
                                                 {},
                                                 0,
                                                 std::move(instanceIssues)});
        }
        layers.push_back("VK_LAYER_KHRONOS_validation");
    }

    VkApplicationInfo applicationInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    applicationInfo.pApplicationName = "Arsenal";
    applicationInfo.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    applicationInfo.pEngineName = "Arsenal";
    applicationInfo.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    applicationInfo.apiVersion = VK_API_VERSION_1_4;

    VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    debugCreateInfo.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    debugCreateInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    debugCreateInfo.pfnUserCallback = debugCallback;
    debugCreateInfo.pUserData = &validationErrorCount_;

    VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    createInfo.pNext = config.validation ? &debugCreateInfo : nullptr;
    createInfo.pApplicationInfo = &applicationInfo;
    createInfo.enabledExtensionCount = static_cast<std::uint32_t>(instanceExtensions.size());
    createInfo.ppEnabledExtensionNames = instanceExtensions.data();
    createInfo.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
    createInfo.ppEnabledLayerNames = layers.data();
    if (const VkResult result = vkCreateInstance(&createInfo, nullptr, &instance_); result != VK_SUCCESS) {
        return std::unexpected(
            RendererError{RendererErrorCode::InstanceCreationFailed,
                          "vkCreateInstance failed with VkResult " + std::to_string(result)});
    }
    volkLoadInstance(instance_);

    if (config.validation) {
        vkCreateDebugUtilsMessengerEXT(instance_, &debugCreateInfo, nullptr, &debugMessenger_);
    }
    if (!SDL_Vulkan_CreateSurface(window, instance_, nullptr, &surface_)) {
        RendererError error{RendererErrorCode::SurfaceCreationFailed,
                            "SDL_Vulkan_CreateSurface failed: " + std::string{SDL_GetError()}};
        shutdown();
        return std::unexpected(std::move(error));
    }

    std::uint32_t deviceCount{};
    vkEnumeratePhysicalDevices(instance_, &deviceCount, nullptr);
    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance_, &deviceCount, devices.data());
    if (devices.empty()) {
        RendererError error{RendererErrorCode::UnsupportedDevice, "no Vulkan physical devices were found"};
        shutdown();
        return std::unexpected(std::move(error));
    }

    std::vector<Candidate> candidates;
    candidates.reserve(devices.size());
    for (const VkPhysicalDevice device : devices) {
        candidates.push_back(evaluateCandidate(device, surface_));
    }
    std::ranges::sort(candidates, [](const Candidate& left, const Candidate& right) {
        if (left.issues.size() != right.issues.size()) {
            return left.issues.size() < right.issues.size();
        }
        return left.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
               right.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    });
    Candidate& selected = candidates.front();
    if (!selected.issues.empty()) {
        RendererError error{RendererErrorCode::UnsupportedDevice,
                            "no physical device satisfies Arsenal's hard Vulkan contract",
                            selected.properties.deviceName, selected.properties.driverVersion,
                            selected.issues};
        shutdown();
        return std::unexpected(std::move(error));
    }
    physicalDevice_ = selected.device;

    const float priority = 1.0F;
    std::set<std::uint32_t> uniqueFamilies{selected.queues.graphics, selected.queues.compute,
                                           selected.queues.transfer};
    std::vector<VkDeviceQueueCreateInfo> queueInfos;
    for (const std::uint32_t family : uniqueFamilies) {
        VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueInfo.queueFamilyIndex = family;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;
        queueInfos.push_back(queueInfo);
    }

    VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    features12.timelineSemaphore = VK_TRUE;
    features12.bufferDeviceAddress = VK_TRUE;
    features12.shaderBufferInt64Atomics = VK_TRUE;
    VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features13.dynamicRendering = VK_TRUE;
    features13.synchronization2 = VK_TRUE;
    features13.shaderDemoteToHelperInvocation = VK_TRUE;
    VkPhysicalDeviceDescriptorHeapFeaturesEXT descriptorHeap{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    descriptorHeap.descriptorHeap = VK_TRUE;
    VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untypedPointers{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR};
    untypedPointers.shaderUntypedPointers = VK_TRUE;
    VkPhysicalDeviceMeshShaderFeaturesEXT meshShader{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    meshShader.taskShader = VK_TRUE;
    meshShader.meshShader = VK_TRUE;
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    barycentric.fragmentShaderBarycentric = VK_TRUE;
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR computeDerivatives{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
    computeDerivatives.computeDerivativeGroupQuads = VK_TRUE;
    VkPhysicalDeviceShaderObjectFeaturesEXT shaderObject{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT};
    shaderObject.shaderObject = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructure{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    accelerationStructure.accelerationStructure = VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    rayQuery.rayQuery = VK_TRUE;
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT dynamicState{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
    dynamicState.extendedDynamicState = VK_TRUE;
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT dynamicState2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
    dynamicState2.extendedDynamicState2 = VK_TRUE;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT dynamicState3{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    dynamicState3.extendedDynamicState3DepthClampEnable = VK_TRUE;
    dynamicState3.extendedDynamicState3PolygonMode = VK_TRUE;
    dynamicState3.extendedDynamicState3RasterizationSamples = VK_TRUE;
    dynamicState3.extendedDynamicState3SampleMask = VK_TRUE;
    dynamicState3.extendedDynamicState3AlphaToCoverageEnable = VK_TRUE;
    dynamicState3.extendedDynamicState3AlphaToOneEnable = VK_TRUE;
    dynamicState3.extendedDynamicState3LogicOpEnable = VK_TRUE;
    dynamicState3.extendedDynamicState3ColorBlendEnable = VK_TRUE;
    dynamicState3.extendedDynamicState3ColorBlendEquation = VK_TRUE;
    dynamicState3.extendedDynamicState3ColorWriteMask = VK_TRUE;
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vertexInput{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT};
    vertexInput.vertexInputDynamicState = VK_TRUE;
    VkPhysicalDeviceFaultFeaturesEXT deviceFault{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    deviceFault.deviceFault = selected.deviceFault ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceFeatures2 enabledFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    enabledFeatures.features.samplerAnisotropy = VK_TRUE;
    enabledFeatures.features.shaderInt64 = VK_TRUE;
    enabledFeatures.pNext = &features12;
    features12.pNext = &features13;
    features13.pNext = &descriptorHeap;
    descriptorHeap.pNext = &untypedPointers;
    untypedPointers.pNext = &meshShader;
    meshShader.pNext = &barycentric;
    barycentric.pNext = &computeDerivatives;
    computeDerivatives.pNext = &shaderObject;
    shaderObject.pNext = &accelerationStructure;
    accelerationStructure.pNext = &rayQuery;
    rayQuery.pNext = &dynamicState;
    dynamicState.pNext = &dynamicState2;
    dynamicState2.pNext = &dynamicState3;
    dynamicState3.pNext = &vertexInput;
    vertexInput.pNext = selected.deviceFault ? static_cast<void*>(&deviceFault) : nullptr;

    std::vector<const char*> deviceExtensions(kRequiredDeviceExtensions.begin(),
                                              kRequiredDeviceExtensions.end());
    if (selected.extensions.contains(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
        deviceExtensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    }
    if (selected.deviceFault) {
        deviceExtensions.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    }
    if (selected.extensions.contains(VK_EXT_HDR_METADATA_EXTENSION_NAME)) {
        deviceExtensions.push_back(VK_EXT_HDR_METADATA_EXTENSION_NAME);
    }
    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &enabledFeatures;
    deviceInfo.queueCreateInfoCount = static_cast<std::uint32_t>(queueInfos.size());
    deviceInfo.pQueueCreateInfos = queueInfos.data();
    deviceInfo.enabledExtensionCount = static_cast<std::uint32_t>(deviceExtensions.size());
    deviceInfo.ppEnabledExtensionNames = deviceExtensions.data();
    if (const VkResult result = vkCreateDevice(physicalDevice_, &deviceInfo, nullptr, &device_);
        result != VK_SUCCESS) {
        RendererError error{RendererErrorCode::DeviceCreationFailed,
                            "vkCreateDevice failed with VkResult " + std::to_string(result),
                            selected.properties.deviceName, selected.properties.driverVersion};
        shutdown();
        return std::unexpected(std::move(error));
    }
    volkLoadDevice(device_);
    deviceFaultEnabled_ = selected.deviceFault;
    hdrMetadataEnabled_ = selected.extensions.contains(VK_EXT_HDR_METADATA_EXTENSION_NAME);
    vkGetDeviceQueue(device_, selected.queues.graphics, 0, &graphicsQueue_);
    vkGetDeviceQueue(device_, selected.queues.compute, 0, &computeQueue_);
    vkGetDeviceQueue(device_, selected.queues.transfer, 0, &transferQueue_);
    nameObject(device_, VK_OBJECT_TYPE_DEVICE, device_, "Arsenal device");
    nameObject(device_, VK_OBJECT_TYPE_QUEUE, graphicsQueue_, "Graphics/present queue");
    nameObject(device_, VK_OBJECT_TYPE_QUEUE, computeQueue_, "Compute queue");
    nameObject(device_, VK_OBJECT_TYPE_QUEUE, transferQueue_, "Transfer queue");

    VkPhysicalDeviceAccelerationStructurePropertiesKHR accelerationProperties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceIDProperties idProperties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    idProperties.pNext = &accelerationProperties;
    VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties2.pNext = &idProperties;
    vkGetPhysicalDeviceProperties2(physicalDevice_, &properties2);
    accelerationStructureScratchAlignment_ =
        std::max<VkDeviceSize>(accelerationProperties.minAccelerationStructureScratchOffsetAlignment, 1U);
    maximumAccelerationStructurePrimitiveCount_ = accelerationProperties.maxPrimitiveCount;
    maximumAccelerationStructureInstanceCount_ = accelerationProperties.maxInstanceCount;

    RendererCapabilities capabilities;
    capabilities.deviceName = selected.properties.deviceName;
    capabilities.deviceUuid = uuidString(idProperties.deviceUUID);
    capabilities.enabledExtensions.reserve(deviceExtensions.size());
    for (const char* extension : deviceExtensions) {
        capabilities.enabledExtensions.emplace_back(extension);
    }
    capabilities.enabledFeatures = {
        "samplerAnisotropy",
        "shaderInt64",
        "timelineSemaphore",
        "bufferDeviceAddress",
        "shaderBufferInt64Atomics",
        "dynamicRendering",
        "synchronization2",
        "shaderDemoteToHelperInvocation",
        "descriptorHeap",
        "shaderUntypedPointers",
        "taskShader",
        "meshShader",
        "fragmentShaderBarycentric",
        "computeDerivativeGroupQuads",
        "shaderObject",
        "accelerationStructure",
        "rayQuery",
        "extendedDynamicState",
        "extendedDynamicState2",
        "extendedDynamicState3",
        "vertexInputDynamicState",
    };
    if (selected.deviceFault) {
        capabilities.enabledFeatures.emplace_back("deviceFault");
    }
    capabilities.apiVersion = selected.properties.apiVersion;
    capabilities.driverVersion = selected.properties.driverVersion;
    capabilities.graphicsQueueFamily = selected.queues.graphics;
    capabilities.computeQueueFamily = selected.queues.compute;
    capabilities.transferQueueFamily = selected.queues.transfer;
    capabilities.dedicatedCompute = selected.queues.compute != selected.queues.graphics;
    capabilities.dedicatedTransfer = selected.queues.transfer != selected.queues.graphics &&
                                     selected.queues.transfer != selected.queues.compute;
    capabilities.resourceHeapMaximumBytes = selected.heapProperties.maxResourceHeapSize;
    capabilities.samplerHeapMaximumBytes = selected.heapProperties.maxSamplerHeapSize;
    capabilities.resourceHeapAlignment = selected.heapProperties.resourceHeapAlignment;
    capabilities.samplerHeapAlignment = selected.heapProperties.samplerHeapAlignment;
    const VkDeviceSize accelerationStructureDescriptorSize =
        vkGetPhysicalDeviceDescriptorSizeEXT(physicalDevice_, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
    capabilities.resourceDescriptorStride =
        std::max({selected.heapProperties.imageDescriptorSize, selected.heapProperties.bufferDescriptorSize,
                  accelerationStructureDescriptorSize});
    capabilities.samplerDescriptorSize = selected.heapProperties.samplerDescriptorSize;
    capabilities.resourceHeapReservedBytes = selected.heapProperties.minResourceHeapReservedRange;
    capabilities.samplerHeapReservedBytes = selected.heapProperties.minSamplerHeapReservedRange;
    capabilities.maximumPushDataBytes = selected.heapProperties.maxPushDataSize;
    capabilities.memoryBudgetBytes = selected.memoryBudget;
    capabilities.memoryBudget = selected.extensions.contains(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    capabilities.presentWait = selected.extensions.contains(VK_KHR_PRESENT_WAIT_EXTENSION_NAME);
    capabilities.deviceFault = selected.deviceFault;
    if (swapchainColorspaceEnabled) {
        std::uint32_t formatCount{};
        vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &formatCount, nullptr);
        std::vector<VkSurfaceFormatKHR> formats(formatCount);
        vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &formatCount, formats.data());
        capabilities.hdrSurface = std::ranges::any_of(formats, [](const VkSurfaceFormatKHR& format) {
            return format.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT ||
                   format.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
        });
    }
    timestampPeriodNanoseconds_ = selected.properties.limits.timestampPeriod;
    timestampValidBits_ = selected.timestampValidBits;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memoryProperties_);
    if (auto infrastructure =
            createInfrastructure(selected.heapProperties, capabilities, selected.queues.graphics,
                                 selected.queues.compute, selected.queues.transfer);
        !infrastructure) {
        RendererError error = std::move(infrastructure.error());
        shutdown();
        return std::unexpected(std::move(error));
    }
    if (auto shader = createSmokeShader(capabilities); !shader) {
        RendererError error = std::move(shader.error());
        shutdown();
        return std::unexpected(std::move(error));
    }
    config_ = config;
    graphicsFamily_ = selected.queues.graphics;
    computeFamily_ = selected.queues.compute;
    transferFamily_ = selected.queues.transfer;
    if (auto upload = createUploadInfrastructure(); !upload) {
        RendererError error = std::move(upload.error());
        shutdown();
        return std::unexpected(std::move(error));
    }
    if (auto exposure = createExposureResources(); !exposure) {
        RendererError error = std::move(exposure.error());
        shutdown();
        return std::unexpected(std::move(error));
    }
    if (auto environment = createEnvironmentResources(); !environment) {
        RendererError error = std::move(environment.error());
        shutdown();
        return std::unexpected(std::move(error));
    }
    if (auto swapchain = createSwapchain(); !swapchain) {
        RendererError error = std::move(swapchain.error());
        shutdown();
        return std::unexpected(std::move(error));
    }
    if (validationErrorCount_.load(std::memory_order_relaxed) != 0) {
        RendererError error{RendererErrorCode::RuntimeFailure,
                            "Vulkan validation reported errors during renderer initialization",
                            capabilities.deviceName, capabilities.driverVersion};
        shutdown();
        return std::unexpected(std::move(error));
    }
    return capabilities;
}

std::expected<void, RendererError>
VulkanContext::createSmokeShader(const RendererCapabilities& capabilities) {
    const char* basePath = SDL_GetBasePath();
    if (basePath == nullptr) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "SDL_GetBasePath failed while locating cooked shaders",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    const std::filesystem::path shaderDirectory = std::filesystem::path{basePath} / "shaders";
    const auto createShader = [&](std::string_view filename, std::string_view entryPoint,
                                  VkShaderStageFlagBits stage, VkShaderStageFlags nextStage,
                                  VkShaderCreateFlagsEXT flags, VkShaderEXT& shader,
                                  const VkSpecializationInfo* specialization =
                                      nullptr) -> std::expected<void, RendererError> {
        const std::filesystem::path shaderPath = shaderDirectory / filename;
        std::ifstream stream(shaderPath, std::ios::binary | std::ios::ate);
        if (!stream) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 "cooked shader is missing: " + shaderPath.string(),
                                                 capabilities.deviceName, capabilities.driverVersion});
        }
        const std::streamoff byteCount = stream.tellg();
        if (byteCount <= 0 || byteCount % static_cast<std::streamoff>(sizeof(std::uint32_t)) != 0) {
            return std::unexpected(
                RendererError{RendererErrorCode::RuntimeFailure,
                              "cooked shader has an invalid SPIR-V byte count: " + shaderPath.string(),
                              capabilities.deviceName, capabilities.driverVersion});
        }
        std::vector<std::uint32_t> spirv(static_cast<std::size_t>(byteCount) / sizeof(std::uint32_t));
        stream.seekg(0);
        stream.read(reinterpret_cast<char*>(spirv.data()), byteCount);
        if (!stream) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 "failed to read cooked shader: " + shaderPath.string(),
                                                 capabilities.deviceName, capabilities.driverVersion});
        }

        const std::string entryName{entryPoint};
        VkShaderCreateInfoEXT shaderInfo{VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
        shaderInfo.flags = flags;
        shaderInfo.stage = stage;
        shaderInfo.nextStage = nextStage;
        shaderInfo.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        shaderInfo.codeSize = static_cast<std::size_t>(byteCount);
        shaderInfo.pCode = spirv.data();
        shaderInfo.pName = entryName.c_str();
        shaderInfo.pSpecializationInfo = specialization;
        if (const VkResult result = vkCreateShadersEXT(device_, 1, &shaderInfo, nullptr, &shader);
            result != VK_SUCCESS) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 "vkCreateShadersEXT failed for " + shaderPath.string() +
                                                     " (VkResult " + std::to_string(result) + ")",
                                                 capabilities.deviceName, capabilities.driverVersion});
        }
        nameObject(device_, VK_OBJECT_TYPE_SHADER_EXT, shader, filename);
        return {};
    };

    constexpr VkShaderCreateFlagsEXT kHeapShader = VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT;
    if (auto result = createShader("smoke.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0, kHeapShader,
                                   smokeShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("visibility.amplification.spv", "main", VK_SHADER_STAGE_TASK_BIT_EXT,
                                   VK_SHADER_STAGE_MESH_BIT_EXT, kHeapShader, visibilityTaskShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("visibility.mesh.spv", "main", VK_SHADER_STAGE_MESH_BIT_EXT,
                                   VK_SHADER_STAGE_FRAGMENT_BIT, kHeapShader, visibilityMeshShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("visibility.fragment.spv", "main", VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   kHeapShader, visibilityFragmentShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("compute_raster.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, computeRasterShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("raster_classify.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, rasterClassifyShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("instance_cull.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, instanceCullShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("impostor.mesh.spv", "main", VK_SHADER_STAGE_MESH_BIT_EXT,
                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                                   kHeapShader | VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT, impostorMeshShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("impostor.fragment.spv", "main", VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   kHeapShader, impostorFragmentShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("instance_occlusion.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, instanceOcclusionShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("hzb_build.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0, kHeapShader,
                                   hzbBuildShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("draw_expand.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, drawExpandShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("draw_finalize.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, drawFinalizeShader_);
        !result) {
        return result;
    }
    if (auto result = createShader(
            "raster_resolve.mesh.spv", "main", VK_SHADER_STAGE_MESH_BIT_EXT, VK_SHADER_STAGE_FRAGMENT_BIT,
            kHeapShader | VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT, rasterResolveMeshShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("raster_resolve.fragment.spv", "main", VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   kHeapShader, rasterResolveFragmentShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("pbr.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0, kHeapShader,
                                   pbrComputeShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("transparent_sort.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, transparentSortShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("forward.amplification.spv", "main", VK_SHADER_STAGE_TASK_BIT_EXT,
                                   VK_SHADER_STAGE_MESH_BIT_EXT, kHeapShader, forwardTaskShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("forward.mesh.spv", "main", VK_SHADER_STAGE_MESH_BIT_EXT,
                                   VK_SHADER_STAGE_FRAGMENT_BIT, kHeapShader, forwardMeshShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("forward.fragment.spv", "main", VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   kHeapShader, forwardFragmentShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("exposure_histogram.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, exposureHistogramShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("exposure_reduce.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, exposureReduceShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("tone_map.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, toneMapComputeShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("smaa_edges.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, smaaEdgesShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("smaa_weights.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, smaaWeightsShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("smaa_neighborhood.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, smaaNeighborhoodShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("present.mesh.spv", "main", VK_SHADER_STAGE_MESH_BIT_EXT,
                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                                   kHeapShader | VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT, presentMeshShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("present.fragment.spv", "main", VK_SHADER_STAGE_FRAGMENT_BIT, 0, kHeapShader,
                                   presentFragmentShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("overlay.mesh.spv", "main", VK_SHADER_STAGE_MESH_BIT_EXT,
                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                                   kHeapShader | VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT, overlayMeshShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("overlay.fragment.spv", "main", VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   kHeapShader, overlayFragmentShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("reflection_trace.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, reflectionTraceShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("reflection_temporal.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, reflectionTemporalShader_);
        !result) {
        return result;
    }
    for (std::uint32_t iteration = 0; iteration < 2; ++iteration) {
        // kIteration (constant_id 0): 0 is the first a-trous iteration, 1 the second one, run on
        // the reflection grid when it is below full resolution.
        const VkSpecializationMapEntry iterationEntry{0, 0, sizeof(std::uint32_t)};
        const VkSpecializationInfo specialization{1, &iterationEntry, sizeof(iteration), &iteration};
        if (auto result = createShader("reflection_filter.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                       kHeapShader,
                                       iteration == 0 ? reflectionFilterShader_ : reflectionSecondFilterShader_,
                                       &specialization);
            !result) {
            return result;
        }
    }
    if (auto result = createShader("reflection_composite.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, reflectionCompositeShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("sun_shadow.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0, kHeapShader,
                                   sunShadowShader_);
        !result) {
        return result;
    }
    if (auto result = createShader("sun_shadow_resolve.compute.spv", "main", VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kHeapShader, sunShadowResolveShader_);
        !result) {
        return result;
    }

    // Split radiance cascades. Per-cascade passes are one SPIR-V module specialized on the
    // cascade index (constant_id 0) so loops and buffer selection fold at compile time.
    for (const auto& [filename, shader] :
         {std::pair{"gi_insert_pixels.compute.spv", &giInsertPixelsShader_},
          std::pair{"gi_count_pixels.compute.spv", &giCountPixelsShader_},
          std::pair{"gi_trace.compute.spv", &giTraceShader_},
          std::pair{"gi_composite.compute.spv", &giCompositeShader_}}) {
        if (auto result = createShader(filename, "main", VK_SHADER_STAGE_COMPUTE_BIT, 0, kHeapShader, *shader);
            !result) {
            return result;
        }
    }
    const VkSpecializationMapEntry cascadeEntry{0, 0, sizeof(std::uint32_t)};
    for (std::uint32_t cascade = 0; cascade < kGiCascadeCount; ++cascade) {
        const VkSpecializationInfo specialization{1, &cascadeEntry, sizeof(cascade), &cascade};
        struct CascadePass {
            const char* filename;
            std::array<VkShaderEXT, kGiCascadeCount>* shaders;
            bool includesCascadeZero;
        };
        for (const CascadePass& pass : {CascadePass{"gi_assign.compute.spv", &giAssignShaders_, true},
                                        CascadePass{"gi_insert_parents.compute.spv", &giInsertParentsShaders_, false},
                                        CascadePass{"gi_link.compute.spv", &giLinkShaders_, false},
                                        CascadePass{"gi_offsets.compute.spv", &giOffsetsShaders_, true},
                                        CascadePass{"gi_merge.compute.spv", &giMergeShaders_, true}}) {
            if (cascade == 0 && !pass.includesCascadeZero) {
                continue;
            }
            if (auto result = createShader(pass.filename, "main", VK_SHADER_STAGE_COMPUTE_BIT, 0, kHeapShader,
                                           (*pass.shaders)[cascade], &specialization);
                !result) {
                return result;
            }
        }
    }
    return {};
}

std::expected<void, RendererError> VulkanContext::createExposureResources() {
    constexpr VkDeviceSize kExposureBufferSize = 1040;
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = kExposureBufferSize;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (const VkResult result = vmaCreateBuffer(allocator_, &bufferInfo, &allocationInfo, &exposure_.buffer,
                                                &exposure_.allocation, nullptr);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("creating the exposure state buffer", result)});
    }
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, exposure_.buffer, "Exposure histogram and state");
    auto descriptor =
        uploadBufferDescriptor(exposure_.buffer, kExposureBufferSize, "Upload exposure descriptor");
    if (!descriptor) {
        vmaDestroyBuffer(allocator_, exposure_.buffer, exposure_.allocation);
        exposure_ = {};
        return std::unexpected(std::move(descriptor.error()));
    }
    exposure_.descriptor = descriptor->first;
    exposure_.descriptorIndex = descriptor->second;
    exposureEv_ = config_.exposure.compensationEv;
    return {};
}

std::expected<void, RendererError> VulkanContext::createEnvironmentResources() {
    if (!config_.environment.path) {
        return {};
    }

    std::ifstream stream(*config_.environment.path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure,
                          "unable to open HDR environment: " + config_.environment.path->string()});
    }
    const std::streamoff sourceSize = stream.tellg();
    if (sourceSize <= 0 || static_cast<std::uint64_t>(sourceSize) > std::numeric_limits<std::size_t>::max()) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "HDR environment is empty or too large"});
    }
    std::vector<std::byte> sourceBytes(static_cast<std::size_t>(sourceSize));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(sourceBytes.data()), sourceSize);
    if (!stream) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "failed to read the HDR environment"});
    }
    const assets::Digest sourceHash = assets::digest(sourceBytes);
    const std::filesystem::path cacheDirectory = config_.environment.path->parent_path() / ".arsenal-cache";
    const std::filesystem::path cachePath =
        cacheDirectory / (config_.environment.path->filename().string() + ".aenv");

    auto cache = assets::loadEnvironmentCache(cachePath, sourceHash);
    if (cache) {
        environment_.cacheHit = true;
        spdlog::info("Using environment cache {}", cachePath.string());
    } else {
        auto decoded = assets::decodeRadianceHdr(sourceBytes);
        if (!decoded) {
            return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                 "unable to decode HDR environment: " + decoded.error()});
        }
        cache = preprocessEnvironment(*decoded, sourceHash);
        if (!cache) {
            return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                 "unable to preprocess HDR environment: " + cache.error()});
        }
        std::error_code directoryError;
        std::filesystem::create_directories(cacheDirectory, directoryError);
        if (directoryError) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure,
                              "unable to create environment cache directory: " + directoryError.message()});
        }
        if (auto written = assets::writeEnvironmentCache(cachePath, *cache); !written) {
            return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                 "unable to write environment cache: " + written.error()});
        }
        spdlog::info("Built environment cache {}", cachePath.string());
    }

    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(allocator_, budgets.data());
    std::uint64_t deviceUsage{};
    std::uint64_t deviceBudget{};
    for (std::uint32_t heap = 0; heap < memoryProperties_.memoryHeapCount; ++heap) {
        if ((memoryProperties_.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            deviceUsage += budgets[heap].usage;
            deviceBudget += budgets[heap].budget;
        }
    }
    const std::uint64_t budgetLimit = deviceBudget - deviceBudget / 4U;
    if (deviceBudget != 0 && deviceUsage + cache->payload.size() > budgetLimit) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "IBL resources would exceed 75% of the GPU memory budget"});
    }

    const auto cleanup = [&] {
        for (HeapAllocation& descriptor : environment_.descriptors) {
            if (descriptor.size != 0 && resourceArena_) {
                [[maybe_unused]] const bool retired = resourceArena_->retire(descriptor, 0);
            }
        }
        for (EnvironmentImage& image : environment_.images) {
            if (image.view != VK_NULL_HANDLE) {
                vkDestroyImageView(device_, image.view, nullptr);
            }
            if (image.image != VK_NULL_HANDLE) {
                vmaDestroyImage(allocator_, image.image, image.allocation);
            }
        }
        environment_ = {};
        if (resourceArena_) {
            resourceArena_->collect(0);
        }
    };

    const std::array<VkFormat, 4> formats{VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                                          VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16_SFLOAT};
    const std::array<std::uint32_t, 4> resolutions{
        cache->header.sourceResolution, cache->header.irradianceResolution, cache->header.specularResolution,
        cache->header.brdfResolution};
    const std::array<std::uint32_t, 4> mipCounts{1U, 1U, cache->header.specularMipCount, 1U};
    for (std::size_t index = 0; index < environment_.images.size(); ++index) {
        const bool cube = index != 3;
        VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imageInfo.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.format = formats[index];
        imageInfo.extent = {resolutions[index], resolutions[index], 1};
        imageInfo.mipLevels = mipCounts[index];
        imageInfo.arrayLayers = cube ? 6U : 1U;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo allocationInfo{};
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (const VkResult result =
                vmaCreateImage(allocator_, &imageInfo, &allocationInfo, &environment_.images[index].image,
                               &environment_.images[index].allocation, nullptr);
            result != VK_SUCCESS) {
            cleanup();
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("allocating IBL images", result)});
        }
        VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        viewInfo.image = environment_.images[index].image;
        viewInfo.viewType = cube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = formats[index];
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCounts[index], 0, cube ? 6U : 1U};
        if (const VkResult result =
                vkCreateImageView(device_, &viewInfo, nullptr, &environment_.images[index].view);
            result != VK_SUCCESS) {
            cleanup();
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("creating IBL image views", result)});
        }
        nameObject(device_, VK_OBJECT_TYPE_IMAGE, environment_.images[index].image,
                   "IBL image " + std::to_string(index));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, environment_.images[index].view,
                   "IBL view " + std::to_string(index));
        auto descriptor =
            uploadImageDescriptor(viewInfo, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, "Upload IBL descriptor");
        if (!descriptor) {
            cleanup();
            return std::unexpected(std::move(descriptor.error()));
        }
        environment_.descriptors[index] = descriptor->first;
        if (index == 0) {
            environment_.descriptorBaseIndex = descriptor->second;
        } else if (descriptor->second != environment_.descriptorBaseIndex + index) {
            cleanup();
            return std::unexpected(
                RendererError{RendererErrorCode::RuntimeFailure,
                              "IBL descriptors were not allocated as one directly indexable heap range"});
        }
    }

    VkBuffer staging{VK_NULL_HANDLE};
    VmaAllocation stagingAllocation{VK_NULL_HANDLE};
    VmaAllocationInfo mapped{};
    VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    stagingInfo.size = cache->payload.size();
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo stagingAllocationInfo{};
    stagingAllocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    stagingAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    VkResult operation = vmaCreateBuffer(allocator_, &stagingInfo, &stagingAllocationInfo, &staging,
                                         &stagingAllocation, &mapped);
    if (operation == VK_SUCCESS) {
        std::memcpy(mapped.pMappedData, cache->payload.data(), cache->payload.size());
        operation = vmaFlushAllocation(allocator_, stagingAllocation, 0, VK_WHOLE_SIZE);
    }
    VkCommandPool pool{VK_NULL_HANDLE};
    VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
    if (operation == VK_SUCCESS) {
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        poolInfo.queueFamilyIndex = graphicsFamily_;
        operation = vkCreateCommandPool(device_, &poolInfo, nullptr, &pool);
    }
    if (operation == VK_SUCCESS) {
        VkCommandBufferAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocateInfo.commandPool = pool;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = 1;
        operation = vkAllocateCommandBuffers(device_, &allocateInfo, &commandBuffer);
    }
    if (operation == VK_SUCCESS) {
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        operation = vkBeginCommandBuffer(commandBuffer, &beginInfo);
    }
    if (operation == VK_SUCCESS) {
        beginLabel(commandBuffer, "Upload prefiltered IBL", {0.20F, 0.70F, 0.85F, 1.0F});
        std::array<VkImageMemoryBarrier2, 4> toTransfer{};
        for (std::size_t index = 0; index < toTransfer.size(); ++index) {
            toTransfer[index].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            toTransfer[index].srcStageMask = VK_PIPELINE_STAGE_2_NONE;
            toTransfer[index].srcAccessMask = VK_ACCESS_2_NONE;
            toTransfer[index].dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            toTransfer[index].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            toTransfer[index].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            toTransfer[index].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toTransfer[index].image = environment_.images[index].image;
            toTransfer[index].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipCounts[index], 0,
                                                  index == 3 ? 1U : 6U};
        }
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(toTransfer.size());
        dependency.pImageMemoryBarriers = toTransfer.data();
        vkCmdPipelineBarrier2(commandBuffer, &dependency);

        VkDeviceSize payloadOffset{};
        const auto copyCube = [&](std::size_t imageIndex, std::uint32_t baseResolution,
                                  std::uint32_t mipCount, std::uint32_t bytesPerPixel) {
            std::vector<VkBufferImageCopy2> regions;
            regions.reserve(mipCount);
            std::uint32_t mipExtent = baseResolution;
            for (std::uint32_t mip = 0; mip < mipCount; ++mip) {
                VkBufferImageCopy2 region{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
                region.bufferOffset = payloadOffset;
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 6};
                region.imageExtent = {mipExtent, mipExtent, 1};
                regions.push_back(region);
                payloadOffset += static_cast<VkDeviceSize>(mipExtent) * mipExtent * 6U * bytesPerPixel;
                mipExtent = std::max(1U, mipExtent / 2U);
            }
            VkCopyBufferToImageInfo2 copy{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
            copy.srcBuffer = staging;
            copy.dstImage = environment_.images[imageIndex].image;
            copy.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            copy.regionCount = static_cast<std::uint32_t>(regions.size());
            copy.pRegions = regions.data();
            vkCmdCopyBufferToImage2(commandBuffer, &copy);
        };
        copyCube(0, cache->header.sourceResolution, 1, 8);
        copyCube(1, cache->header.irradianceResolution, 1, 8);
        copyCube(2, cache->header.specularResolution, cache->header.specularMipCount, 8);
        VkBufferImageCopy2 brdfRegion{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        brdfRegion.bufferOffset = payloadOffset;
        brdfRegion.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        brdfRegion.imageExtent = {cache->header.brdfResolution, cache->header.brdfResolution, 1};
        VkCopyBufferToImageInfo2 brdfCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
        brdfCopy.srcBuffer = staging;
        brdfCopy.dstImage = environment_.images[3].image;
        brdfCopy.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        brdfCopy.regionCount = 1;
        brdfCopy.pRegions = &brdfRegion;
        vkCmdCopyBufferToImage2(commandBuffer, &brdfCopy);

        std::array<VkImageMemoryBarrier2, 4> toShader = toTransfer;
        for (VkImageMemoryBarrier2& barrier : toShader) {
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        dependency.pImageMemoryBarriers = toShader.data();
        vkCmdPipelineBarrier2(commandBuffer, &dependency);
        endLabel(commandBuffer);
        operation = vkEndCommandBuffer(commandBuffer);
    }
    std::uint64_t timelineValue{};
    if (operation == VK_SUCCESS) {
        operation = submitGraphicsTimeline(commandBuffer, timelineValue);
    }
    if (operation == VK_SUCCESS) {
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &graphicsTimeline_;
        wait.pValues = &timelineValue;
        operation = vkWaitSemaphores(device_, &wait, UINT64_MAX);
    }
    if (pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, pool, nullptr);
    }
    if (staging != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator_, staging, stagingAllocation);
    }
    if (operation != VK_SUCCESS) {
        cleanup();
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("uploading prefiltered IBL", operation)});
    }
    return {};
}

std::expected<void, RendererError> VulkanContext::createSwapchain() {
    VkSurfaceCapabilitiesKHR surfaceCapabilities{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice_, surface_, &surfaceCapabilities) !=
        VK_SUCCESS) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "failed to query surface capabilities"});
    }

    std::uint32_t formatCount{};
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &formatCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &formatCount, formats.data());
    std::uint32_t presentModeCount{};
    vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice_, surface_, &presentModeCount, nullptr);
    std::vector<VkPresentModeKHR> presentModes(presentModeCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice_, surface_, &presentModeCount,
                                              presentModes.data());
    if (formats.empty() || presentModes.empty()) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "surface has no format or present mode"});
    }

    auto findFormat = [&](VkFormat format, VkColorSpaceKHR colorSpace) -> std::optional<VkSurfaceFormatKHR> {
        const auto iterator = std::ranges::find_if(formats, [&](const VkSurfaceFormatKHR& candidate) {
            return candidate.format == format && candidate.colorSpace == colorSpace;
        });
        return iterator == formats.end() ? std::nullopt : std::optional{*iterator};
    };
    std::optional<VkSurfaceFormatKHR> selectedFormat;
    // A surface format alone does not prove that the compositor/display is in
    // HDR mode. Keep Auto on SDR until platform-specific OS HDR verification is
    // available; an explicit On request still selects the verified HDR format.
    if (config_.hdr == HdrMode::On) {
        selectedFormat = findFormat(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT);
        if (!selectedFormat) {
            selectedFormat =
                findFormat(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT);
        }
    }
    if (config_.hdr == HdrMode::On && !selectedFormat) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "HDR was required but the surface has no verified HDR format"});
    }
    if (!selectedFormat) {
        selectedFormat = findFormat(VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
    }
    if (!selectedFormat) {
        selectedFormat = findFormat(VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
    }
    if (!selectedFormat) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "surface has no supported SDR sRGB swapchain format"});
    }

    auto hasPresentMode = [&](VkPresentModeKHR mode) {
        return std::ranges::find(presentModes, mode) != presentModes.end();
    };
    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    if (config_.presentPolicy == PresentPolicy::LowLatency && hasPresentMode(VK_PRESENT_MODE_MAILBOX_KHR)) {
        presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
    } else if (config_.presentPolicy == PresentPolicy::Uncapped &&
               hasPresentMode(VK_PRESENT_MODE_IMMEDIATE_KHR)) {
        presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    }

    VkExtent2D extent = surfaceCapabilities.currentExtent;
    if (extent.width == std::numeric_limits<std::uint32_t>::max()) {
        extent.width = std::clamp(config_.outputExtent.width, surfaceCapabilities.minImageExtent.width,
                                  surfaceCapabilities.maxImageExtent.width);
        extent.height = std::clamp(config_.outputExtent.height, surfaceCapabilities.minImageExtent.height,
                                   surfaceCapabilities.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) {
        swapchainExtent_ = extent;
        return {};
    }

    std::uint32_t imageCount = std::max(surfaceCapabilities.minImageCount + 1, 3U);
    if (surfaceCapabilities.maxImageCount != 0) {
        imageCount = std::min(imageCount, surfaceCapabilities.maxImageCount);
    }
    VkSwapchainCreateInfoKHR swapchainInfo{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    swapchainInfo.surface = surface_;
    swapchainInfo.minImageCount = imageCount;
    swapchainInfo.imageFormat = selectedFormat->format;
    swapchainInfo.imageColorSpace = selectedFormat->colorSpace;
    swapchainInfo.imageExtent = extent;
    swapchainInfo.imageArrayLayers = 1;
    swapchainInfo.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    swapchainInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    swapchainInfo.preTransform = surfaceCapabilities.currentTransform;
    constexpr std::array<VkCompositeAlphaFlagBitsKHR, 4> kCompositeAlphaPreference{
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR};
    const auto compositeAlpha = std::ranges::find_if(kCompositeAlphaPreference, [&](const auto mode) {
        return (surfaceCapabilities.supportedCompositeAlpha & mode) != 0;
    });
    if (compositeAlpha == kCompositeAlphaPreference.end()) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "surface exposes no composite alpha mode"});
    }
    swapchainInfo.compositeAlpha = *compositeAlpha;
    swapchainInfo.presentMode = presentMode;
    swapchainInfo.clipped = VK_TRUE;
    if (const VkResult result = vkCreateSwapchainKHR(device_, &swapchainInfo, nullptr, &swapchain_);
        result != VK_SUCCESS) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          "vkCreateSwapchainKHR failed with VkResult " + std::to_string(result)});
    }
    nameObject(device_, VK_OBJECT_TYPE_SWAPCHAIN_KHR, swapchain_, "Main swapchain");

    swapchainFormat_ = selectedFormat->format;
    swapchainColorSpace_ = selectedFormat->colorSpace;
    swapchainExtent_ = extent;
    if (hdrMetadataEnabled_ && swapchainColorSpace_ == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
        vkSetHdrMetadataEXT != nullptr) {
        VkHdrMetadataEXT metadata{VK_STRUCTURE_TYPE_HDR_METADATA_EXT};
        metadata.displayPrimaryRed = {0.708F, 0.292F};
        metadata.displayPrimaryGreen = {0.170F, 0.797F};
        metadata.displayPrimaryBlue = {0.131F, 0.046F};
        metadata.whitePoint = {0.3127F, 0.3290F};
        metadata.maxLuminance = 1000.0F;
        metadata.minLuminance = 0.001F;
        metadata.maxContentLightLevel = 1000.0F;
        metadata.maxFrameAverageLightLevel = 400.0F;
        vkSetHdrMetadataEXT(device_, 1, &swapchain_, &metadata);
    }
    vkGetSwapchainImagesKHR(device_, swapchain_, &imageCount, nullptr);
    swapchainImages_.resize(imageCount);
    vkGetSwapchainImagesKHR(device_, swapchain_, &imageCount, swapchainImages_.data());
    swapchainViews_.resize(imageCount);
    for (std::uint32_t index = 0; index < imageCount; ++index) {
        VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        viewInfo.image = swapchainImages_[index];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = swapchainFormat_;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(device_, &viewInfo, nullptr, &swapchainViews_[index]) != VK_SUCCESS) {
            return std::unexpected(
                RendererError{RendererErrorCode::RuntimeFailure, "failed to create swapchain image views"});
        }
        nameObject(device_, VK_OBJECT_TYPE_IMAGE, swapchainImages_[index],
                   "Swapchain image " + std::to_string(index));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, swapchainViews_[index],
                   "Swapchain image view " + std::to_string(index));
    }
    swapchainImageInitialized_.assign(imageCount, false);
    presentReady_.resize(imageCount);
    VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (std::size_t index = 0; index < presentReady_.size(); ++index) {
        VkSemaphore& semaphore = presentReady_[index];
        if (vkCreateSemaphore(device_, &semaphoreInfo, nullptr, &semaphore) != VK_SUCCESS) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 "failed to create per-swapchain-image present semaphore"});
        }
        nameObject(device_, VK_OBJECT_TYPE_SEMAPHORE, semaphore,
                   "Present-ready semaphore " + std::to_string(index));
    }

    const auto createTarget = [&](TargetImage& target, VkFormat format, VkImageUsageFlags usage,
                                  VkImageAspectFlags aspect, std::uint32_t mipLevels = 1) -> VkResult {
        VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.format = format;
        imageInfo.extent = {extent.width, extent.height, 1};
        imageInfo.mipLevels = mipLevels;
        imageInfo.arrayLayers = 1;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.usage = usage;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo allocationInfo{};
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VkResult result = vmaCreateImage(allocator_, &imageInfo, &allocationInfo, &target.image,
                                         &target.allocation, nullptr);
        if (result != VK_SUCCESS) {
            return result;
        }
        VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        viewInfo.image = target.image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format;
        viewInfo.subresourceRange = {aspect, 0, 1, 0, 1};
        result = vkCreateImageView(device_, &viewInfo, nullptr, &target.view);
        if (result != VK_SUCCESS) {
            vmaDestroyImage(allocator_, target.image, target.allocation);
            target = {};
        } else {
            target.format = format;
            target.mipLevels = mipLevels;
        }
        return result;
    };
    // Refraction samples the opaque copy at up to an eighth of the resolution and rough
    // transmission blurs a few levels further.
    const std::uint32_t opaqueMipLevels =
        std::min(kOpaqueCopyMipLevels, static_cast<std::uint32_t>(std::bit_width(std::max(extent.width, extent.height))));
    constexpr VkImageUsageFlags kVisibilityUsage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    constexpr VkImageUsageFlags kDepthUsage =
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    for (std::size_t frameIndex = 0; frameIndex < frameTargets_.size(); ++frameIndex) {
        FrameTargets& targets = frameTargets_[frameIndex];
        if (createTarget(targets.visibility, VK_FORMAT_R32G32_UINT, kVisibilityUsage,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.barycentrics, VK_FORMAT_R16G16_UNORM, kVisibilityUsage,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.depth, VK_FORMAT_D32_SFLOAT, kDepthUsage, VK_IMAGE_ASPECT_DEPTH_BIT) !=
                VK_SUCCESS ||
            createTarget(targets.hdr, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.opaqueHdr, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT, opaqueMipLevels) != VK_SUCCESS ||
            createTarget(targets.smaaEdgesResolved, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.smaaWeights, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.reflectionGuide, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_USAGE_STORAGE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.specularAlbedo, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.reflectionRadiance, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.reflectionHistory, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.reflectionFiltered, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.diffuseAlbedo, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.environmentSpecular, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.sunDirect, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS ||
            createTarget(targets.shadowMask, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT) != VK_SUCCESS) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 "failed to create visibility, HDR, SMAA, or reflection targets"});
        }
        for (const auto& [target, name] :
             {std::pair{&targets.reflectionGuide, "Reflection guide"},
              std::pair{&targets.specularAlbedo, "Specular albedo"},
              std::pair{&targets.reflectionRadiance, "Reflection radiance"},
              std::pair{&targets.reflectionHistory, "Reflection history"},
              std::pair{&targets.reflectionFiltered, "Reflection filtered"},
              std::pair{&targets.diffuseAlbedo, "GI diffuse albedo"},
              std::pair{&targets.environmentSpecular, "GI deferred environment specular"},
              std::pair{&targets.sunDirect, "Unshadowed sun light"},
              std::pair{&targets.shadowMask, "Scaled sun shadow mask"}}) {
            nameObject(device_, VK_OBJECT_TYPE_IMAGE, target->image,
                       std::string{name} + " frame " + std::to_string(frameIndex));
            nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, target->view,
                       std::string{name} + " view frame " + std::to_string(frameIndex));
        }
        nameObject(device_, VK_OBJECT_TYPE_IMAGE, targets.visibility.image,
                   "Visibility IDs frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, targets.visibility.view,
                   "Visibility IDs view frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE, targets.barycentrics.image,
                   "Barycentrics frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, targets.barycentrics.view,
                   "Barycentrics view frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE, targets.depth.image,
                   "Reverse-Z depth frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, targets.depth.view,
                   "Reverse-Z depth view frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE, targets.hdr.image,
                   "PBR HDR color frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, targets.hdr.view,
                   "PBR HDR color view frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE, targets.opaqueHdr.image,
                   "Opaque HDR copy frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, targets.opaqueHdr.view,
                   "Opaque HDR copy view frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE, targets.smaaEdgesResolved.image,
                   "SMAA edge and resolved HDR frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, targets.smaaEdgesResolved.view,
                   "SMAA edge and resolved HDR view frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE, targets.smaaWeights.image,
                   "SMAA blend weights frame " + std::to_string(frameIndex));
        nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, targets.smaaWeights.view,
                   "SMAA blend weights view frame " + std::to_string(frameIndex));

        const auto createDescriptor = [&](TargetImage& target, VkImageAspectFlags aspect,
                                          VkDescriptorType type, VkImageLayout layout,
                                          bool storage) -> std::expected<void, RendererError> {
            VkImageViewCreateInfo descriptorView{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            descriptorView.image = target.image;
            descriptorView.viewType = VK_IMAGE_VIEW_TYPE_2D;
            descriptorView.format = target.format;
            descriptorView.subresourceRange = {aspect, 0, storage ? 1U : target.mipLevels, 0, 1};
            auto descriptor = uploadImageDescriptor(descriptorView, type, layout,
                                                    std::string{storage ? "Storage" : "Sampled"} +
                                                        " frame target descriptor");
            if (!descriptor) {
                return std::unexpected(std::move(descriptor.error()));
            }
            if (storage) {
                target.storageDescriptor = descriptor->first;
                target.storageDescriptorIndex = descriptor->second;
            } else {
                target.sampledDescriptor = descriptor->first;
                target.sampledDescriptorIndex = descriptor->second;
            }
            return {};
        };
        if (auto result = createDescriptor(targets.visibility, VK_IMAGE_ASPECT_COLOR_BIT,
                                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
            !result) {
            return result;
        }
        if (auto result = createDescriptor(targets.barycentrics, VK_IMAGE_ASPECT_COLOR_BIT,
                                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
            !result) {
            return result;
        }
        if (auto result =
                createDescriptor(targets.depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
            !result) {
            return result;
        }
        if (auto result = createDescriptor(targets.hdr, VK_IMAGE_ASPECT_COLOR_BIT,
                                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_IMAGE_LAYOUT_GENERAL, true);
            !result) {
            return result;
        }
        if (auto result = createDescriptor(targets.opaqueHdr, VK_IMAGE_ASPECT_COLOR_BIT,
                                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
            !result) {
            return result;
        }
        if (auto result =
                createDescriptor(targets.hdr, VK_IMAGE_ASPECT_COLOR_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
            !result) {
            return result;
        }
        for (TargetImage* target : {&targets.reflectionGuide, &targets.specularAlbedo, &targets.reflectionRadiance,
                                    &targets.reflectionHistory, &targets.reflectionFiltered, &targets.diffuseAlbedo,
                                    &targets.environmentSpecular, &targets.sunDirect, &targets.shadowMask}) {
            if (auto result =
                    createDescriptor(*target, VK_IMAGE_ASPECT_COLOR_BIT, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                     VK_IMAGE_LAYOUT_GENERAL, true);
                !result) {
                return result;
            }
        }
        for (TargetImage* target : {&targets.smaaEdgesResolved, &targets.smaaWeights}) {
            if (auto result =
                    createDescriptor(*target, VK_IMAGE_ASPECT_COLOR_BIT, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                     VK_IMAGE_LAYOUT_GENERAL, true);
                !result) {
                return result;
            }
            if (auto result =
                    createDescriptor(*target, VK_IMAGE_ASPECT_COLOR_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
                !result) {
                return result;
            }
        }
        targets.initialized = false;
    }

    if (frames_[0].commandPool == VK_NULL_HANDLE) {
        for (std::size_t frameIndex = 0; frameIndex < frames_.size(); ++frameIndex) {
            FrameState& frame = frames_[frameIndex];
            VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            poolInfo.flags =
                VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            poolInfo.queueFamilyIndex = graphicsFamily_;
            if (vkCreateCommandPool(device_, &poolInfo, nullptr, &frame.commandPool) != VK_SUCCESS) {
                return std::unexpected(
                    RendererError{RendererErrorCode::RuntimeFailure, "failed to create frame command pool"});
            }
            VkCommandBufferAllocateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            commandInfo.commandPool = frame.commandPool;
            commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            commandInfo.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(device_, &commandInfo, &frame.commandBuffer) != VK_SUCCESS ||
                vkCreateSemaphore(device_, &semaphoreInfo, nullptr, &frame.imageAvailable) != VK_SUCCESS) {
                return std::unexpected(
                    RendererError{RendererErrorCode::RuntimeFailure,
                                  "failed to create frame command buffer or acquire semaphore"});
            }
            VkBufferCreateInfo readbackInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            readbackInfo.size = 8;
            readbackInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            readbackInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VmaAllocationCreateInfo readbackAllocationInfo{};
            readbackAllocationInfo.flags =
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            readbackAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            VmaAllocationInfo readbackAllocation{};
            if (vmaCreateBuffer(allocator_, &readbackInfo, &readbackAllocationInfo, &frame.exposureReadback,
                                &frame.exposureReadbackAllocation, &readbackAllocation) != VK_SUCCESS) {
                return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                     "failed to create exposure readback buffer"});
            }
            frame.exposureReadbackMapped = readbackAllocation.pMappedData;
            VkBufferCreateInfo constantsInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            constantsInfo.size = sizeof(FrameConstants);
            constantsInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            constantsInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VmaAllocationCreateInfo constantsAllocationInfo{};
            constantsAllocationInfo.flags =
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            constantsAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
            VmaAllocationInfo constantsAllocation{};
            if (vmaCreateBuffer(allocator_, &constantsInfo, &constantsAllocationInfo, &frame.frameConstants,
                                &frame.frameConstantsAllocation, &constantsAllocation) != VK_SUCCESS) {
                return std::unexpected(
                    RendererError{RendererErrorCode::RuntimeFailure, "failed to create frame constants buffer"});
            }
            frame.frameConstantsMapped = constantsAllocation.pMappedData;
            nameObject(device_, VK_OBJECT_TYPE_BUFFER, frame.frameConstants,
                       "Frame constants " + std::to_string(frameIndex));
            auto constantsDescriptor = uploadBufferDescriptor(frame.frameConstants, sizeof(FrameConstants),
                                                              "Upload frame constants descriptor");
            if (!constantsDescriptor) {
                return std::unexpected(std::move(constantsDescriptor.error()));
            }
            frame.frameConstantsDescriptor = constantsDescriptor->first;
            frame.frameConstantsDescriptorIndex = constantsDescriptor->second;
            VkBufferCreateInfo overlayInfo = constantsInfo;
            overlayInfo.size = sizeof(GpuOverlayQuad) * kOverlayQuadCapacity;
            VmaAllocationInfo overlayAllocation{};
            if (vmaCreateBuffer(allocator_, &overlayInfo, &constantsAllocationInfo, &frame.overlayQuads,
                                &frame.overlayQuadsAllocation, &overlayAllocation) != VK_SUCCESS ||
                overlayAllocation.pMappedData == nullptr) {
                return std::unexpected(
                    RendererError{RendererErrorCode::RuntimeFailure, "failed to create overlay quad buffer"});
            }
            frame.overlayQuadsMapped = overlayAllocation.pMappedData;
            nameObject(device_, VK_OBJECT_TYPE_BUFFER, frame.overlayQuads, "Overlay quads " + std::to_string(frameIndex));
            auto overlayDescriptor =
                uploadBufferDescriptor(frame.overlayQuads, overlayInfo.size, "Upload overlay quad descriptor");
            if (!overlayDescriptor) {
                return std::unexpected(std::move(overlayDescriptor.error()));
            }
            frame.overlayQuadsDescriptor = overlayDescriptor->first;
            frame.overlayQuadsDescriptorIndex = overlayDescriptor->second;
            nameObject(device_, VK_OBJECT_TYPE_COMMAND_POOL, frame.commandPool,
                       "Frame command pool " + std::to_string(frameIndex));
            nameObject(device_, VK_OBJECT_TYPE_COMMAND_BUFFER, frame.commandBuffer,
                       "Frame primary command buffer " + std::to_string(frameIndex));
            nameObject(device_, VK_OBJECT_TYPE_SEMAPHORE, frame.imageAvailable,
                       "Image-available semaphore " + std::to_string(frameIndex));
            nameObject(device_, VK_OBJECT_TYPE_BUFFER, frame.exposureReadback,
                       "Exposure readback " + std::to_string(frameIndex));
        }
    }
    if (config_.globalIllumination.splitRadianceCascades) {
        if (auto result = createGiResources(); !result) {
            return result;
        }
    }
    if (auto result = createRasterResources(); !result) {
        return result;
    }
    swapchainDirty_ = false;
    return {};
}

std::expected<void, RendererError> VulkanContext::createGiResources() {
    gi_.layout = radianceCascadeLayout(swapchainExtent_.width, swapchainExtent_.height,
                                       config_.globalIllumination.probeSpacingPixels);
    const RadianceCascadeLayout& layout = gi_.layout;
    enum class Access { Device, HostWrite, HostRead };
    const auto createBuffer = [&](GiBuffer& target, VkDeviceSize size, std::string name,
                                  Access access = Access::Device) -> std::expected<void, RendererError> {
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = size;
        bufferInfo.usage = access == Access::HostRead
                               ? VK_BUFFER_USAGE_TRANSFER_DST_BIT
                               : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo allocationInfo{};
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (access == Access::HostWrite) {
            allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
            allocationInfo.flags =
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        } else if (access == Access::HostRead) {
            allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        }
        VmaAllocationInfo allocation{};
        if (const VkResult result =
                vmaCreateBuffer(allocator_, &bufferInfo, &allocationInfo, &target.buffer, &target.allocation,
                                &allocation);
            result != VK_SUCCESS) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("split radiance cascade buffer " + name, result)});
        }
        target.mapped = allocation.pMappedData;
        target.size = size;
        nameObject(device_, VK_OBJECT_TYPE_BUFFER, target.buffer, name);
        if (access == Access::HostRead) {
            return {};
        }
        auto descriptor = uploadBufferDescriptor(target.buffer, size, "Upload " + name + " descriptor");
        if (!descriptor) {
            return std::unexpected(std::move(descriptor.error()));
        }
        target.descriptor = descriptor->first;
        target.descriptorIndex = descriptor->second;
        return {};
    };

    // Index kGiCascadeCount holds the second copy of cascade 0's hashmap.
    for (std::uint32_t index = 0; index <= kGiCascadeCount; ++index) {
        const std::uint32_t cascade = index == kGiCascadeCount ? 0 : index;
        const std::string suffix = " c" + std::to_string(cascade) + (index == kGiCascadeCount ? " (copy B)" : "");
        const VkDeviceSize entries = layout.hashEntries[cascade];
        if (auto result = createBuffer(gi_.hashKeys[index], entries * 8, "GI hash keys" + suffix); !result) {
            return result;
        }
        if (auto result = createBuffer(gi_.hashSlots[index], entries * 4, "GI hash slots" + suffix); !result) {
            return result;
        }
        if (index == kGiCascadeCount) {
            continue;
        }
        const VkDeviceSize probes = layout.probeCapacity[cascade];
        const VkDeviceSize mergedEntries =
            cascade == 0 ? 1 : probes * radianceCascadeDirectionCount(cascade - 1);
        if (auto result = createBuffer(gi_.probes[cascade], probes * 32, "GI probes" + suffix); !result) {
            return result;
        }
        if (auto result = createBuffer(gi_.accumulators[cascade], probes * layout.directions[cascade] * 16,
                                       "GI ray accumulators" + suffix);
            !result) {
            return result;
        }
        if (auto result = createBuffer(gi_.merged[cascade], mergedEntries * 8, "GI merged radiance" + suffix);
            !result) {
            return result;
        }
    }
    for (std::size_t copy = 0; copy < gi_.irradiance.size(); ++copy) {
        if (auto result = createBuffer(gi_.irradiance[copy], layout.irradianceBytes / gi_.irradiance.size(),
                                       "GI c0 irradiance SH copy " + std::to_string(copy));
            !result) {
            return result;
        }
    }
    if (auto result = createBuffer(gi_.counters, 64, "GI counters"); !result) {
        return result;
    }
    if (auto result = createBuffer(gi_.pixelRecords, layout.pixelRecordBytes, "GI pixel ray records");
        !result) {
        return result;
    }
    for (std::size_t slot = 0; slot < gi_.readback.size(); ++slot) {
        if (auto result = createBuffer(gi_.readback[slot], 64, "GI counter readback " + std::to_string(slot),
                                       Access::HostRead);
            !result) {
            return result;
        }
    }
    for (std::uint32_t parity = 0; parity < 2; ++parity) {
        if (auto result = createBuffer(gi_.constants[parity], sizeof(GiConstants),
                                       "GI constants parity " + std::to_string(parity), Access::HostWrite);
            !result) {
            return result;
        }
        // Parity 0 writes cascade 0 into copy A and reads last frame from copy B; parity 1 swaps.
        const std::uint32_t current = parity == 0 ? 0 : kGiCascadeCount;
        const std::uint32_t previous = parity == 0 ? kGiCascadeCount : 0;
        GiConstants constants{};
        for (std::uint32_t cascade = 0; cascade < kGiCascadeCount; ++cascade) {
            const std::uint32_t index = cascade == 0 ? current : cascade;
            constants.hashKeys[cascade] = gi_.hashKeys[index].descriptorIndex;
            constants.hashSlots[cascade] = gi_.hashSlots[index].descriptorIndex;
            constants.probes[cascade] = gi_.probes[cascade].descriptorIndex;
            constants.accumulators[cascade] = gi_.accumulators[cascade].descriptorIndex;
            constants.merged[cascade] = gi_.merged[cascade].descriptorIndex;
            constants.hashMask[cascade] = layout.hashEntries[cascade] - 1;
            constants.probeCapacity[cascade] = layout.probeCapacity[cascade];
        }
        constants.irradiance = gi_.irradiance[parity].descriptorIndex;
        constants.counters = gi_.counters.descriptorIndex;
        constants.pixelRecords = gi_.pixelRecords.descriptorIndex;
        constants.previousHashKeys = gi_.hashKeys[previous].descriptorIndex;
        constants.previousHashSlots = gi_.hashSlots[previous].descriptorIndex;
        constants.previousIrradiance = gi_.irradiance[1 - parity].descriptorIndex;
        std::memcpy(gi_.constants[parity].mapped, &constants, sizeof(constants));
        if (const VkResult result =
                vmaFlushAllocation(allocator_, gi_.constants[parity].allocation, 0, VK_WHOLE_SIZE);
            result != VK_SUCCESS) {
            return std::unexpected(
                RendererError{RendererErrorCode::RuntimeFailure, resultMessage("GI constants flush", result)});
        }
    }
    gi_.parity = 0;
    gi_.historyValid = false;
    gi_.needsInitialClear = true;
    spdlog::info("Split radiance cascades: {}x{} output, probe capacity {}/{}/{}/{}, {:.1f} MiB",
                 swapchainExtent_.width, swapchainExtent_.height, layout.probeCapacity[0], layout.probeCapacity[1],
                 layout.probeCapacity[2], layout.probeCapacity[3],
                 static_cast<double>(layout.totalBytes()) / (1024.0 * 1024.0));
    return {};
}

std::expected<void, RendererError> VulkanContext::createRasterResources() {
    {
        const VkDeviceSize drawListSize =
            (kDrawListHeaderWords + 2ULL * kDrawBatchCapacity + 2ULL * kDrawListCapacity + kImpostorCapacity) *
            sizeof(std::uint32_t);
        VkBufferCreateInfo drawListInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        drawListInfo.size = drawListSize;
        drawListInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        drawListInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo drawListAllocation{};
        drawListAllocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (const VkResult result = vmaCreateBuffer(allocator_, &drawListInfo, &drawListAllocation,
                                                    &drawList_.buffer, &drawList_.allocation, nullptr);
            result != VK_SUCCESS) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("per-frame draw list", result)});
        }
        drawList_.size = drawListSize;
        nameObject(device_, VK_OBJECT_TYPE_BUFFER, drawList_.buffer, "Per-frame draw list");
        auto drawListDescriptor =
            uploadBufferDescriptor(drawList_.buffer, drawListSize, "Upload per-frame draw list descriptor");
        if (!drawListDescriptor) {
            return std::unexpected(std::move(drawListDescriptor.error()));
        }
        drawList_.descriptor = drawListDescriptor->first;
        drawList_.descriptorIndex = drawListDescriptor->second;

        VkBufferCreateInfo statsInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        statsInfo.size = frames_.size() * kDrawListHeaderWords * sizeof(std::uint32_t);
        statsInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        statsInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo statsAllocation{};
        statsAllocation.usage = VMA_MEMORY_USAGE_AUTO;
        statsAllocation.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo statsMapping{};
        if (const VkResult result =
                vmaCreateBuffer(allocator_, &statsInfo, &statsAllocation, &drawStats_.buffer,
                                &drawStats_.allocation, &statsMapping);
            result != VK_SUCCESS || statsMapping.pMappedData == nullptr) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("draw list statistics readback", result)});
        }
        drawStats_.size = statsInfo.size;
        drawStats_.mapped = statsMapping.pMappedData;
        std::memset(drawStats_.mapped, 0, static_cast<std::size_t>(statsInfo.size));

        std::uint64_t hzbTexels{};
        for (std::uint32_t width = kOcclusionMaximumExtent, height = kOcclusionMaximumExtent;
             width > 1U || height > 1U;) {
            width = (width + 1U) / 2U;
            height = (height + 1U) / 2U;
            hzbTexels += static_cast<std::uint64_t>(width) * height;
        }
        const VkDeviceSize occlusionSize = (kOcclusionBitWords + hzbTexels) * sizeof(std::uint32_t);
        VkBufferCreateInfo occlusionInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        occlusionInfo.size = occlusionSize;
        occlusionInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        occlusionInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo occlusionAllocation{};
        occlusionAllocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (const VkResult result = vmaCreateBuffer(allocator_, &occlusionInfo, &occlusionAllocation,
                                                    &occlusion_.buffer, &occlusion_.allocation, nullptr);
            result != VK_SUCCESS) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("occlusion culling buffer", result)});
        }
        occlusion_.size = occlusionSize;
        occlusionSceneIndex_ = 0;
        nameObject(device_, VK_OBJECT_TYPE_BUFFER, occlusion_.buffer, "Occlusion bits and HZB");
        auto occlusionDescriptor =
            uploadBufferDescriptor(occlusion_.buffer, occlusionSize, "Upload occlusion buffer descriptor");
        if (!occlusionDescriptor) {
            return std::unexpected(std::move(occlusionDescriptor.error()));
        }
        occlusion_.descriptor = occlusionDescriptor->first;
        occlusion_.descriptorIndex = occlusionDescriptor->second;
    }
    if (config_.raster.mode == RasterMode::Mesh) {
        return {};
    }
    const VkDeviceSize size =
        static_cast<VkDeviceSize>(swapchainExtent_.width) * swapchainExtent_.height * sizeof(std::uint64_t);
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (const VkResult result =
            vmaCreateBuffer(allocator_, &bufferInfo, &allocationInfo, &rasterVisibility_.buffer,
                            &rasterVisibility_.allocation, nullptr);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("compute rasterizer visibility buffer", result)});
    }
    rasterVisibility_.size = size;
    rasterVisibilityCleared_ = false;
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, rasterVisibility_.buffer, "Compute raster 64-bit visibility");
    auto descriptor =
        uploadBufferDescriptor(rasterVisibility_.buffer, size, "Upload compute raster visibility descriptor");
    if (!descriptor) {
        return std::unexpected(std::move(descriptor.error()));
    }
    rasterVisibility_.descriptor = descriptor->first;
    rasterVisibility_.descriptorIndex = descriptor->second;

    const VkDeviceSize listSize = (8ULL + 2ULL * kRasterListCapacity) * sizeof(std::uint32_t);
    bufferInfo.size = listSize;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (const VkResult result =
            vmaCreateBuffer(allocator_, &bufferInfo, &allocationInfo, &rasterDrawLists_.buffer,
                            &rasterDrawLists_.allocation, nullptr);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("compute rasterizer draw lists", result)});
    }
    rasterDrawLists_.size = listSize;
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, rasterDrawLists_.buffer, "Compute raster draw lists");
    auto listDescriptor = uploadBufferDescriptor(rasterDrawLists_.buffer, listSize,
                                                 "Upload compute raster draw list descriptor");
    if (!listDescriptor) {
        return std::unexpected(std::move(listDescriptor.error()));
    }
    rasterDrawLists_.descriptor = listDescriptor->first;
    rasterDrawLists_.descriptorIndex = listDescriptor->second;
    return {};
}

void VulkanContext::destroyRasterResources() {
    for (GiBuffer* target : {&rasterVisibility_, &rasterDrawLists_, &drawList_, &drawStats_, &occlusion_}) {
        if (target->descriptor.size != 0 && resourceArena_) {
            [[maybe_unused]] const bool retired = resourceArena_->retire(target->descriptor, 0);
        }
        if (target->buffer != VK_NULL_HANDLE && allocator_ != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, target->buffer, target->allocation);
        }
        *target = {};
    }
}

void VulkanContext::destroyGiResources() {
    const auto destroy = [&](GiBuffer& target) {
        if (target.descriptor.size != 0 && resourceArena_) {
            [[maybe_unused]] const bool retired = resourceArena_->retire(target.descriptor, 0);
        }
        if (target.buffer != VK_NULL_HANDLE && allocator_ != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, target.buffer, target.allocation);
        }
        target = {};
    };
    for (GiBuffer& buffer : gi_.hashKeys) {
        destroy(buffer);
    }
    for (GiBuffer& buffer : gi_.hashSlots) {
        destroy(buffer);
    }
    for (std::uint32_t cascade = 0; cascade < kGiCascadeCount; ++cascade) {
        destroy(gi_.probes[cascade]);
        destroy(gi_.accumulators[cascade]);
        destroy(gi_.merged[cascade]);
    }
    for (GiBuffer& buffer : gi_.irradiance) {
        destroy(buffer);
    }
    for (GiBuffer& buffer : gi_.constants) {
        destroy(buffer);
    }
    destroy(gi_.counters);
    destroy(gi_.pixelRecords);
    for (GiBuffer& readback : gi_.readback) {
        destroy(readback);
    }
    gi_.readbackPending = {};
    gi_.needsInitialClear = false;
    gi_.historyValid = false;
}

void VulkanContext::destroySwapchain() {
    if (device_ == VK_NULL_HANDLE) {
        return;
    }
    for (FrameTargets& targets : frameTargets_) {
        const auto destroyTarget = [&](TargetImage& target) {
            if (target.sampledDescriptor.size != 0 && resourceArena_) {
                [[maybe_unused]] const bool retired = resourceArena_->retire(target.sampledDescriptor, 0);
            }
            if (target.storageDescriptor.size != 0 && resourceArena_) {
                [[maybe_unused]] const bool retired = resourceArena_->retire(target.storageDescriptor, 0);
            }
            if (target.view != VK_NULL_HANDLE) {
                vkDestroyImageView(device_, target.view, nullptr);
            }
            if (target.image != VK_NULL_HANDLE && allocator_ != VK_NULL_HANDLE) {
                vmaDestroyImage(allocator_, target.image, target.allocation);
            }
            target = {};
        };
        destroyTarget(targets.visibility);
        destroyTarget(targets.barycentrics);
        destroyTarget(targets.depth);
        destroyTarget(targets.hdr);
        destroyTarget(targets.opaqueHdr);
        destroyTarget(targets.smaaEdgesResolved);
        destroyTarget(targets.smaaWeights);
        destroyTarget(targets.reflectionGuide);
        destroyTarget(targets.specularAlbedo);
        destroyTarget(targets.reflectionRadiance);
        destroyTarget(targets.reflectionHistory);
        destroyTarget(targets.reflectionFiltered);
        destroyTarget(targets.diffuseAlbedo);
        destroyTarget(targets.environmentSpecular);
        destroyTarget(targets.sunDirect);
        destroyTarget(targets.shadowMask);
        targets.initialized = false;
    }
    reflectionHistoryValid_ = false;
    destroyGiResources();
    destroyRasterResources();
    for (VkSemaphore semaphore : presentReady_) {
        if (semaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, semaphore, nullptr);
        }
    }
    presentReady_.clear();
    for (VkImageView view : swapchainViews_) {
        if (view != VK_NULL_HANDLE) {
            vkDestroyImageView(device_, view, nullptr);
        }
    }
    swapchainViews_.clear();
    swapchainImages_.clear();
    swapchainImageInitialized_.clear();
    if (swapchain_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
    if (resourceArena_) {
        resourceArena_->collect(0);
    }
}

void VulkanContext::recordSplitRadianceCascades(VkCommandBuffer commandBuffer, std::uint32_t frameSlot) {
    const RadianceCascadeLayout& layout = gi_.layout;
    constexpr VkShaderStageFlagBits kComputeStage = VK_SHADER_STAGE_COMPUTE_BIT;
    beginLabel(commandBuffer, "Split radiance cascades", {0.95F, 0.75F, 0.35F, 1.0F});

    // The structures are shared by all frames in flight and rebuilt from scratch: wait for the
    // previous frame's GI passes before clearing the hashmaps and counters.
    VkMemoryBarrier2 toClear{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    toClear.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toClear.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toClear.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    toClear.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo clearDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    clearDependency.memoryBarrierCount = 1;
    clearDependency.pMemoryBarriers = &toClear;
    vkCmdPipelineBarrier2(commandBuffer, &clearDependency);
    beginLabel(commandBuffer, "Clear GI hashmaps", {0.95F, 0.75F, 0.35F, 1.0F});
    for (std::uint32_t cascade = 0; cascade < kGiCascadeCount; ++cascade) {
        // Only this frame's copy of cascade 0; the other holds last frame's probes for history.
        const std::uint32_t keys = cascade == 0 && gi_.parity == 1 ? kGiCascadeCount : cascade;
        vkCmdFillBuffer(commandBuffer, gi_.hashKeys[keys].buffer, 0, VK_WHOLE_SIZE, 0xffffffffU);
        if (gi_.needsInitialClear) {
            // Later frames rely on the merge pass zeroing every accumulator it consumed.
            vkCmdFillBuffer(commandBuffer, gi_.accumulators[cascade].buffer, 0, VK_WHOLE_SIZE, 0);
        }
    }
    vkCmdFillBuffer(commandBuffer, gi_.counters.buffer, 0, VK_WHOLE_SIZE, 0);
    gi_.needsInitialClear = false;
    endLabel(commandBuffer);

    VkMemoryBarrier2 fromClear{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    fromClear.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    fromClear.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    fromClear.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    fromClear.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    // Every GI pass also depends on the previous one's buffer writes (and the first ones on the
    // PBR pass's guide and albedo images, which the reflection step barrier already covers).
    std::array<VkMemoryBarrier2, 2> stepBarriers{};
    stepBarriers[0] = fromClear;
    stepBarriers[1] = VkMemoryBarrier2{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    stepBarriers[1].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    stepBarriers[1].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    stepBarriers[1].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    stepBarriers[1].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bool first = true;
    const std::uint32_t firstPassQuery = frameSlot * kGiPassTimestampCapacity;
    vkCmdResetQueryPool(commandBuffer, giPassQueryPool_, firstPassQuery, kGiPassTimestampCapacity);
    vkCmdWriteTimestamp2(commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, giPassQueryPool_, firstPassQuery);
    std::uint32_t passIndex = 0;
    std::vector<std::string> passNames;
    const auto dispatch = [&](VkShaderEXT shader, const std::string& name, std::uint32_t groupsX,
                              std::uint32_t groupsY) {
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = first ? 2U : 1U;
        dependency.pMemoryBarriers = first ? stepBarriers.data() : &stepBarriers[1];
        vkCmdPipelineBarrier2(commandBuffer, &dependency);
        first = false;
        beginLabel(commandBuffer, name, {0.95F, 0.75F, 0.35F, 1.0F});
        vkCmdBindShadersEXT(commandBuffer, 1, &kComputeStage, &shader);
        vkCmdDispatch(commandBuffer, std::max(groupsX, 1U), std::max(groupsY, 1U), 1);
        endLabel(commandBuffer);
        if (passIndex + 2 < kGiPassTimestampCapacity) {
            vkCmdWriteTimestamp2(commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, giPassQueryPool_,
                                 firstPassQuery + ++passIndex);
            passNames.push_back(name);
        }
    };
    const auto linearGroups = [](std::uint32_t items) { return (items + 63U) / 64U; };
    const std::uint32_t pixelGroupsX = (swapchainExtent_.width + 7U) / 8U;
    const std::uint32_t pixelGroupsY = (swapchainExtent_.height + 7U) / 8U;
    // The ray passes run one thread per cell of the scaled GI ray grid.
    const VkExtent2D rayGrid = scaledGridExtent(swapchainExtent_, config_.scales.globalIllumination);
    const std::uint32_t rayGroupsX = (rayGrid.width + 7U) / 8U;
    const std::uint32_t rayGroupsY = (rayGrid.height + 7U) / 8U;

    dispatch(giInsertPixelsShader_, "Insert c0 probes", pixelGroupsX, pixelGroupsY);
    dispatch(giAssignShaders_[0], "Assign c0 probe slots", linearGroups(layout.hashEntries[0]), 1);
    dispatch(giCountPixelsShader_, "Count c0 rays", rayGroupsX, rayGroupsY);
    for (std::uint32_t cascade = 1; cascade < kGiCascadeCount; ++cascade) {
        const std::string suffix = " c" + std::to_string(cascade);
        dispatch(giInsertParentsShaders_[cascade], "Insert probes" + suffix,
                 linearGroups(layout.probeCapacity[cascade - 1]), 1);
        dispatch(giAssignShaders_[cascade], "Assign probe slots" + suffix,
                 linearGroups(layout.hashEntries[cascade]), 1);
        dispatch(giLinkShaders_[cascade], "Link parents and count rays" + suffix,
                 linearGroups(layout.probeCapacity[cascade - 1]), 1);
    }
    for (std::uint32_t cascade = kGiCascadeCount; cascade-- > 0;) {
        dispatch(giOffsetsShaders_[cascade], "Ray sequence offsets c" + std::to_string(cascade),
                 linearGroups(layout.probeCapacity[cascade]), 1);
    }
    dispatch(giTraceShader_, "Trace and split GI rays", rayGroupsX, rayGroupsY);
    for (std::uint32_t cascade = kGiCascadeCount; cascade-- > 0;) {
        // One workgroup per probe, laid out in rows of 1024 groups (see gi_merge.slang).
        const std::uint32_t probes = layout.probeCapacity[cascade];
        dispatch(giMergeShaders_[cascade], "Merge cascade c" + std::to_string(cascade), std::min(probes, 1024U),
                 (probes + 1023U) / 1024U);
    }
    dispatch(giCompositeShader_, "Gather GI irradiance and composite", pixelGroupsX, pixelGroupsY);

    // Probe and overflow counts for diagnostics; the counters are final once offsets ran.
    VkMemoryBarrier2 toCopy{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    toCopy.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toCopy.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toCopy.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    toCopy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo copyDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    copyDependency.memoryBarrierCount = 1;
    copyDependency.pMemoryBarriers = &toCopy;
    vkCmdPipelineBarrier2(commandBuffer, &copyDependency);
    const VkBufferCopy counterCopy{0, 0, 64};
    vkCmdCopyBuffer(commandBuffer, gi_.counters.buffer, gi_.readback[frameSlot].buffer, 1, &counterCopy);
    if (giPassNames_ != passNames) {
        giPassNames_ = std::move(passNames);
        giPassMillisecondSums_.assign(giPassNames_.size(), 0.0);
        giPassSampleFrames_ = 0;
    }
    // The first timestamp also brackets the hashmap clear, so pass 0 includes it.
    giPassTimestampCount_[frameSlot] = passIndex + 1;
    gi_.readbackPending[frameSlot] = true;
    endLabel(commandBuffer);
}

std::expected<void, RendererError> VulkanContext::setOverlayAtlas(const OverlayAtlas& atlas) {
    // Uploads share the staging ring and upload command pool with scene streaming.
    std::unique_lock streamingUploadLock(streamingUploadMutex_);
    if (device_ == VK_NULL_HANDLE) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure, "renderer is not initialized"});
    }
    const TextureUploadMip mip{0, {atlas.width, atlas.height, 1}, std::as_bytes(std::span{atlas.coverage})};
    auto texture = uploadTexture(atlas.width, atlas.height, 1, VK_FORMAT_R8_UNORM, {}, std::span{&mip, 1},
                                 "Overlay font atlas");
    if (!texture) {
        return std::unexpected(std::move(texture.error()));
    }
    // Replacing an atlas is rare (start-up); waiting for the GPU keeps the old one's lifetime simple.
    if (overlayAtlas_.image != VK_NULL_HANDLE) {
        {
            std::lock_guard queueOrderLock(queueOrderMutex_);
            vkDeviceWaitIdle(device_);
        }
        destroyOverlayAtlas();
    }
    overlayAtlas_ = *texture;
    return {};
}

void VulkanContext::destroyOverlayAtlas() {
    if (overlayAtlas_.view != VK_NULL_HANDLE) {
        vkDestroyImageView(device_, overlayAtlas_.view, nullptr);
    }
    if (overlayAtlas_.image != VK_NULL_HANDLE) {
        vmaDestroyImage(allocator_, overlayAtlas_.image, overlayAtlas_.allocation);
    }
    if (overlayAtlas_.descriptor.size != 0 && resourceArena_) {
        [[maybe_unused]] const bool retired = resourceArena_->retire(overlayAtlas_.descriptor, 0);
        resourceArena_->collect(0);
    }
    overlayAtlas_ = {};
}

void VulkanContext::setRenderScales(const RenderScaleConfig& scales) {
    // Reflection history is stored on the reflection grid, so it cannot carry across a change
    // of its resolution. The other effects keep no screen-space history.
    if (scales.reflections != config_.scales.reflections) {
        reflectionHistoryValid_ = false;
    }
    config_.scales = scales;
}

std::expected<void, RendererError> VulkanContext::renderFrame(SceneBinding scene, float orbitRadians,
                                                              const FreeLookCameraInput& cameraInput,
                                                              bool wireframe, bool showEnvironment,
                                                              bool cameraCut, float deltaSeconds,
                                                              const std::optional<std::filesystem::path>&
                                                                  screenshotPath,
                                                              std::span<const OverlayQuad> overlay) {
    if (validationErrorCount_.load(std::memory_order_relaxed) != 0) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "Vulkan validation reported an earlier renderer error"});
    }
    if (swapchainDirty_) {
        if (graphicsQueue_ != VK_NULL_HANDLE) {
            // Scene loads submit to this queue from worker threads; Vulkan requires
            // every queue operation to be externally synchronized.
            std::lock_guard queueOrderLock(queueOrderMutex_);
            vkQueueWaitIdle(graphicsQueue_);
        }
        destroySwapchain();
        exposureStateInitialized_ = false;
        if (auto recreated = createSwapchain(); !recreated) {
            return recreated;
        }
    }
    if (swapchain_ == VK_NULL_HANDLE || swapchainExtent_.width == 0 || swapchainExtent_.height == 0) {
        return {};
    }

    FrameState& frame = frames_[currentFrame_];
    if (frame.completionValue != 0) {
        VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        waitInfo.semaphoreCount = 1;
        waitInfo.pSemaphores = &graphicsTimeline_;
        waitInfo.pValues = &frame.completionValue;
        if (const VkResult result = vkWaitSemaphores(device_, &waitInfo, UINT64_MAX); result != VK_SUCCESS) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("waiting for the frame timeline", result)});
        }
    }
    {
        std::lock_guard retiredViewLock(retiredImageViewMutex_);
        if (!retiredImageViews_.empty()) {
            std::uint64_t completedValue{};
            if (const VkResult result =
                    vkGetSemaphoreCounterValue(device_, transferTimeline_, &completedValue);
                result != VK_SUCCESS) {
                return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                     resultMessage("querying upload retirement", result)});
            }
            std::erase_if(retiredImageViews_, [&](const RetiredImageView& retired) {
                if (retired.timelineValue > completedValue) {
                    return false;
                }
                vkDestroyImageView(device_, retired.view, nullptr);
                return true;
            });
        }
    }
    if (frame.timestampsPending) {
        std::array<std::uint64_t, kFrameTimestampCount> timestamps{};
        const std::uint32_t firstQuery = currentFrame_ * kFrameTimestampCount;
        const VkResult queryResult = vkGetQueryPoolResults(
            device_, timestampQueryPool_, firstQuery, static_cast<std::uint32_t>(timestamps.size()),
            sizeof(timestamps), timestamps.data(), sizeof(std::uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (queryResult != VK_SUCCESS) {
            return std::unexpected(
                RendererError{RendererErrorCode::RuntimeFailure,
                              resultMessage("reading GPU timestamp queries", queryResult)});
        }
        const std::uint64_t mask = timestampValidBits_ >= 64 ? std::numeric_limits<std::uint64_t>::max()
                                                             : (std::uint64_t{1} << timestampValidBits_) - 1;
        const std::uint64_t elapsedTicks = (timestamps.back() - timestamps.front()) & mask;
        const double milliseconds = static_cast<double>(elapsedTicks) *
                                    static_cast<double>(timestampPeriodNanoseconds_) / 1'000'000.0;
        recordMetricSample(gpuFrameSamples_, milliseconds);
        const auto recordInterval = [&](std::vector<double>& samples, std::size_t begin, std::size_t end) {
            const std::uint64_t ticks = (timestamps[end] - timestamps[begin]) & mask;
            recordMetricSample(samples, static_cast<double>(ticks) *
                                            static_cast<double>(timestampPeriodNanoseconds_) / 1'000'000.0);
        };
        if (drawStats_.mapped != nullptr &&
            vmaInvalidateAllocation(allocator_, drawStats_.allocation, 0, VK_WHOLE_SIZE) == VK_SUCCESS) {
            const auto* header =
                static_cast<const std::uint32_t*>(drawStats_.mapped) + currentFrame_ * kDrawListHeaderWords;
            drawListStats_ = {header[8], header[0] + header[15], header[3] + header[14], header[9]};
        }
        recordInterval(visibilitySamples_, 0, 1);
        recordInterval(pbrShadowSamples_, 1, 2);
        recordInterval(globalIlluminationSamples_, 2, 3);
        recordInterval(reflectionSamples_, 3, 4);
        recordInterval(transparentSamples_, 4, 5);
        recordInterval(exposureSamples_, 5, 6);
        recordInterval(smaaSamples_, 6, 7);
        recordInterval(presentationSamples_, 7, 8);
        frame.timestampsPending = false;
        if (const std::uint32_t count = giPassTimestampCount_[currentFrame_];
            count > 1 && count == giPassNames_.size() + 1) {
            std::array<std::uint64_t, kGiPassTimestampCapacity> passTimestamps{};
            if (vkGetQueryPoolResults(device_, giPassQueryPool_, currentFrame_ * kGiPassTimestampCapacity, count,
                                      sizeof(passTimestamps), passTimestamps.data(), sizeof(std::uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                for (std::uint32_t pass = 0; pass + 1 < count; ++pass) {
                    giPassMillisecondSums_[pass] += static_cast<double>((passTimestamps[pass + 1] - passTimestamps[pass]) & mask) *
                                                    static_cast<double>(timestampPeriodNanoseconds_) / 1'000'000.0;
                }
                ++giPassSampleFrames_;
            }
        }
        giPassTimestampCount_[currentFrame_] = 0;
    }
    if (gi_.readbackPending[currentFrame_] && gi_.readback[currentFrame_].mapped != nullptr &&
        vmaInvalidateAllocation(allocator_, gi_.readback[currentFrame_].allocation, 0, VK_WHOLE_SIZE) ==
            VK_SUCCESS) {
        std::array<std::uint32_t, 7> counters{};
        std::memcpy(counters.data(), gi_.readback[currentFrame_].mapped, sizeof(counters));
        bool overflowed = counters[5] != 0 || counters[6] != 0;
        for (std::uint32_t cascade = 0; cascade < kGiCascadeCount; ++cascade) {
            gi_.peakProbes[cascade] = std::max(gi_.peakProbes[cascade], counters[cascade]);
            overflowed = overflowed || counters[cascade] > gi_.layout.probeCapacity[cascade];
        }
        // Keep the pools from overflowing by widening the probe spacing while any cascade runs
        // over 85% full, and return towards the configured spacing once below 55%. Spacing
        // only moves LOD boundaries, so most world-space probe history survives a change.
        float occupancy = 0.0F;
        for (std::uint32_t cascade = 0; cascade < kGiCascadeCount; ++cascade) {
            occupancy = std::max(occupancy, static_cast<float>(counters[cascade]) /
                                                static_cast<float>(gi_.layout.probeCapacity[cascade]));
        }
        if (overflowed || occupancy > 0.85F) {
            gi_.spacingScale = std::min(gi_.spacingScale * (overflowed ? 1.15F : 1.03F), 4.0F);
        } else if (occupancy < 0.55F) {
            gi_.spacingScale = std::max(gi_.spacingScale * 0.99F, 1.0F);
        }
        if (overflowed && gi_.overflowFrames++ == 0) {
            spdlog::warn("Split radiance cascades dropped probes (probes {}/{}/{}/{}, hash overflows {}, pool "
                         "overflows {}); lower-detail GI near the affected surfaces",
                         counters[0], counters[1], counters[2], counters[3], counters[5], counters[6]);
        }
        gi_.readbackPending[currentFrame_] = false;
    }
    if (frame.exposurePending && frame.exposureReadbackMapped != nullptr) {
        if (vmaInvalidateAllocation(allocator_, frame.exposureReadbackAllocation, 0, VK_WHOLE_SIZE) ==
            VK_SUCCESS) {
            float measuredEv{};
            std::memcpy(&measuredEv,
                        static_cast<const std::byte*>(frame.exposureReadbackMapped) + sizeof(float),
                        sizeof(measuredEv));
            if (std::isfinite(measuredEv)) {
                exposureEv_ = measuredEv;
            }
        }
        frame.exposurePending = false;
    }
    resourceArena_->collect(frame.completionValue);
    samplerArena_->collect(frame.completionValue);
    resourceArena_->resetTransient(currentFrame_);
    samplerArena_->resetTransient(currentFrame_);

    std::uint32_t imageIndex{};
    VkResult result = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, frame.imageAvailable,
                                            VK_NULL_HANDLE, &imageIndex);
    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        swapchainDirty_ = true;
        return {};
    }
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, resultMessage("vkAcquireNextImageKHR", result)});
    }
    swapchainDirty_ = result == VK_SUBOPTIMAL_KHR;

    // Screenshot readback is created before recording so an allocation failure
    // never leaves a partially recorded frame behind.
    struct CaptureBuffer {
        VmaAllocator allocator{VK_NULL_HANDLE};
        VkBuffer buffer{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        void* mapped{};
        CaptureBuffer() = default;
        CaptureBuffer(const CaptureBuffer&) = delete;
        CaptureBuffer& operator=(const CaptureBuffer&) = delete;
        ~CaptureBuffer() {
            if (buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator, buffer, allocation);
            }
        }
    } capture;
    if (screenshotPath) {
        VkBufferCreateInfo captureInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        captureInfo.size = static_cast<VkDeviceSize>(swapchainExtent_.width) * swapchainExtent_.height *
                           4U * sizeof(std::uint16_t);
        captureInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        captureInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo captureAllocationInfo{};
        captureAllocationInfo.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        captureAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        VmaAllocationInfo mappedInfo{};
        capture.allocator = allocator_;
        if (const VkResult captureResult = vmaCreateBuffer(allocator_, &captureInfo, &captureAllocationInfo,
                                                           &capture.buffer, &capture.allocation, &mappedInfo);
            captureResult != VK_SUCCESS) {
            capture.buffer = VK_NULL_HANDLE;
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("allocating screenshot readback", captureResult)});
        }
        capture.mapped = mappedInfo.pMappedData;
        nameObject(device_, VK_OBJECT_TYPE_BUFFER, capture.buffer, "Screenshot readback");
    }

    const auto submissionStart = std::chrono::steady_clock::now();
    vkResetCommandPool(device_, frame.commandPool, 0);
    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(frame.commandBuffer, &beginInfo);
    beginLabel(frame.commandBuffer, "Arsenal frame");
    const std::uint32_t firstTimestampQuery = currentFrame_ * kFrameTimestampCount;
    vkCmdResetQueryPool(frame.commandBuffer, timestampQueryPool_, firstTimestampQuery, kFrameTimestampCount);
    vkCmdWriteTimestamp2(frame.commandBuffer, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, timestampQueryPool_,
                         firstTimestampQuery);
    vkCmdBindResourceHeapEXT(frame.commandBuffer, &resourceHeap_.binding);
    vkCmdBindSamplerHeapEXT(frame.commandBuffer, &samplerHeap_.binding);
    FrameTargets& targets = frameTargets_[currentFrame_];
    const float aspect =
        static_cast<float>(swapchainExtent_.width) / static_cast<float>(swapchainExtent_.height);
    OrbitCamera camera;
    camera.mvp = {1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F,
                  0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F};
    camera.eye = {0.0F, -2.0F, 1.0F};
    camera.right = {1.0F, 0.0F, 0.0F};
    camera.up = {0.0F, 0.0F, 1.0F};
    camera.forward = {0.0F, 1.0F, 0.0F};
    camera.tanHalfFov = std::tan(30.0F * 3.14159265358979323846F / 180.0F);
    camera.tanHalfFovAspect = camera.tanHalfFov;
    if (scene.descriptorIndex != 0) {
        camera = orbitCamera({scene.center, scene.halfExtent}, aspect, orbitRadians);
    }
    bool cameraStateReset = false;
    if (cameraInput.enabled) {
        if (!freeLookCamera_.initialized || freeLookCamera_.sceneDescriptorIndex != scene.descriptorIndex) {
            if (config_.initialCamera) {
                freeLookCamera_.position = config_.initialCamera->position;
                freeLookCamera_.yawRadians = config_.initialCamera->yawRadians;
                freeLookCamera_.pitchRadians = config_.initialCamera->pitchRadians;
            } else {
                freeLookCamera_.position = camera.eye;
                freeLookCamera_.yawRadians = std::atan2(camera.forward[1], camera.forward[0]);
                freeLookCamera_.pitchRadians = std::asin(std::clamp(camera.forward[2], -1.0F, 1.0F));
            }
            freeLookCamera_.sceneDescriptorIndex = scene.descriptorIndex;
            freeLookCamera_.initialized = true;
            cameraStateReset = true;
        }

        const float yawDelta =
            std::isfinite(cameraInput.yawDeltaRadians) ? cameraInput.yawDeltaRadians : 0.0F;
        const float pitchDelta =
            std::isfinite(cameraInput.pitchDeltaRadians) ? cameraInput.pitchDeltaRadians : 0.0F;
        constexpr float kFullTurnRadians = 6.28318530718F;
        constexpr float kMaximumPitchRadians = 1.55334303427F;
        freeLookCamera_.yawRadians = std::remainder(freeLookCamera_.yawRadians + yawDelta, kFullTurnRadians);
        freeLookCamera_.pitchRadians = std::clamp(freeLookCamera_.pitchRadians + pitchDelta,
                                                  -kMaximumPitchRadians, kMaximumPitchRadians);

        const float cosPitch = std::cos(freeLookCamera_.pitchRadians);
        const std::array<float, 3> forward{cosPitch * std::cos(freeLookCamera_.yawRadians),
                                           cosPitch * std::sin(freeLookCamera_.yawRadians),
                                           std::sin(freeLookCamera_.pitchRadians)};
        const float sceneRadius = scene.descriptorIndex == 0
                                      ? 1.0F
                                      : std::max(std::sqrt(dot3(scene.halfExtent, scene.halfExtent)), 0.001F);
        const float nearPlane = std::max(sceneRadius * 0.0001F, 0.0001F);
        camera = perspectiveCamera(freeLookCamera_.position, forward, aspect, nearPlane);

        const auto finiteAxis = [](float value) {
            return std::isfinite(value) ? std::clamp(value, -1.0F, 1.0F) : 0.0F;
        };
        const float moveForward = finiteAxis(cameraInput.moveForward);
        const float moveRight = finiteAxis(cameraInput.moveRight);
        const float moveUp = finiteAxis(cameraInput.moveUp);
        std::array<float, 3> movement{camera.forward[0] * moveForward + camera.right[0] * moveRight,
                                      camera.forward[1] * moveForward + camera.right[1] * moveRight,
                                      camera.forward[2] * moveForward + moveUp};
        const float movementLengthSquared = dot3(movement, movement);
        if (movementLengthSquared > 1.0F) {
            const float inverseLength = 1.0F / std::sqrt(movementLengthSquared);
            movement = {movement[0] * inverseLength, movement[1] * inverseLength,
                        movement[2] * inverseLength};
        }
        const float frameSeconds = std::isfinite(deltaSeconds) ? std::clamp(deltaSeconds, 0.0F, 0.1F) : 0.0F;
        const float speedMultiplier = std::isfinite(cameraInput.speedMultiplier)
                                          ? std::clamp(cameraInput.speedMultiplier, 0.1F, 20.0F)
                                          : 1.0F;
        const float distance = sceneRadius * 1.5F * speedMultiplier * frameSeconds;
        for (std::size_t axis = 0; axis < freeLookCamera_.position.size(); ++axis) {
            freeLookCamera_.position[axis] += movement[axis] * distance;
        }
        camera = perspectiveCamera(freeLookCamera_.position, forward, aspect, nearPlane);
    } else {
        freeLookCamera_.initialized = false;
    }
    const bool effectiveCameraCut = cameraCut || cameraStateReset;
    const std::array<float, 3> sunDirection =
        normalized3(config_.sun.directionToLight, {0.35F, -0.45F, 0.82F});
    const std::uint32_t outputMode = swapchainColorSpace_ == VK_COLOR_SPACE_HDR10_ST2084_EXT           ? 2U
                                     : swapchainColorSpace_ == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT ? 1U
                                                                                                       : 0U;
    struct FramePushData {
        std::uint32_t sceneDescriptorIndex;
        std::uint32_t renderScene;
        std::uint32_t meshletCount;
        std::uint32_t wireframe;
        std::array<float, 16> mvp;
        std::uint32_t visibilityDescriptorIndex;
        std::uint32_t barycentricDescriptorIndex;
        std::uint32_t hdrStorageDescriptorIndex;
        std::uint32_t hdrSampledDescriptorIndex;
        std::uint32_t outputWidth;
        std::uint32_t outputHeight;
        std::uint32_t showEnvironment;
        std::uint32_t outputMode;
        std::array<float, 4> cameraPosition;
        std::array<float, 4> cameraRightTanAspect;
        std::array<float, 4> cameraUpTan;
        std::array<float, 4> cameraForwardExposure;
        std::array<float, 4> sunDirectionIntensity;
        std::array<float, 4> sunColorEnvironment;
        std::uint32_t exposureDescriptorIndex;
        std::uint32_t environmentDescriptorIndex;
        std::uint32_t frameConstantsDescriptorIndex;
        std::uint32_t cameraCut;
        std::array<float, 4> exposureParameters;
        std::array<float, 4> exposureAdaptation;
    } pushData{
        scene.descriptorIndex,
        scene.descriptorIndex == 0 ? 0U : 1U,
        scene.meshletCount,
        wireframe ? 1U : 0U,
        camera.mvp,
        targets.visibility.sampledDescriptorIndex,
        targets.barycentrics.sampledDescriptorIndex,
        targets.hdr.storageDescriptorIndex,
        targets.hdr.sampledDescriptorIndex,
        swapchainExtent_.width,
        swapchainExtent_.height,
        showEnvironment ? 1U : 0U,
        outputMode,
        {camera.eye[0], camera.eye[1], camera.eye[2], config_.sun.rayTracedShadows ? 1.0F : 0.0F},
        {camera.right[0], camera.right[1], camera.right[2], camera.tanHalfFovAspect},
        {camera.up[0], camera.up[1], camera.up[2], camera.tanHalfFov},
        {camera.forward[0], camera.forward[1], camera.forward[2], std::exp2(config_.exposure.compensationEv)},
        {sunDirection[0], sunDirection[1], sunDirection[2], config_.sun.intensity},
        {config_.sun.color[0], config_.sun.color[1], config_.sun.color[2], config_.environment.intensity},
        exposure_.descriptorIndex,
        environment_.descriptorBaseIndex,
        frame.frameConstantsDescriptorIndex,
        (effectiveCameraCut || !exposureStateInitialized_) ? 1U : 0U,
        {config_.exposure.compensationEv, config_.exposure.minimumEv, config_.exposure.maximumEv,
         std::max(deltaSeconds, 0.0F)},
        {config_.exposure.brightenSpeed, config_.exposure.darkenSpeed,
         config_.exposure.automatic ? 1.0F : 0.0F, config_.environment.rotationRadians}};
    static_assert(sizeof(FramePushData) == 256);

    // Reflection history is only meaningful when the previous frame rendered the same scene
    // into the other frame slot's targets with reflections enabled and no camera cut.
    const bool tracedReflections =
        config_.reflections.rayTraced && scene.descriptorIndex != 0 && scene.tlasAddress != 0;
    const std::uint32_t previousFrame =
        (currentFrame_ + static_cast<std::uint32_t>(frames_.size()) - 1U) % static_cast<std::uint32_t>(frames_.size());
    const FrameTargets& previousTargets = frameTargets_[previousFrame];
    const bool globalIllumination = config_.globalIllumination.splitRadianceCascades && scene.descriptorIndex != 0 &&
                                    scene.tlasAddress != 0 && gi_.constants[0].buffer != VK_NULL_HANDLE;
    // Cascade-0 history is keyed by world position, so it survives camera motion and cuts; it
    // only restarts with a new scene or rebuilt GI resources.
    const bool giHistoryValid =
        globalIllumination && gi_.historyValid && gi_.historySceneIndex == scene.descriptorIndex;
    // Below full resolution the sun shadows are traced in their own pass from the guide.
    const bool scaledShadows = config_.sun.rayTracedShadows && scene.descriptorIndex != 0 && scene.tlasAddress != 0 &&
                               config_.scales.shadows < 1.0F;
    const bool reflectionHistoryValid = tracedReflections && reflectionHistoryValid_ && !effectiveCameraCut &&
                                        previousTargets.initialized &&
                                        reflectionHistorySceneIndex_ == scene.descriptorIndex;
    // The compute rasterizer runs for compute and hybrid modes once a scene is resident.
    const bool computeRaster = config_.raster.mode != RasterMode::Mesh && scene.descriptorIndex != 0 &&
                               rasterVisibility_.buffer != VK_NULL_HANDLE;
    // Two-pass occlusion culling: the mesh-shader rasterizer only, within the buffer's limits.
    const bool occlusionCulling = config_.raster.occlusionCulling && !computeRaster &&
                                  scene.descriptorIndex != 0 && occlusion_.buffer != VK_NULL_HANDLE &&
                                  scene.instanceCount <= kOcclusionInstanceCapacity &&
                                  swapchainExtent_.width <= kOcclusionMaximumExtent &&
                                  swapchainExtent_.height <= kOcclusionMaximumExtent;
    {
        FrameConstants constants{};
        constants.tlasAddress = scene.tlasAddress;
        constants.instanceCount = scene.tlasInstanceCount;
        constants.flags = (tracedReflections ? kFrameFlagRayTracedReflections : 0U) |
                          (reflectionHistoryValid ? kFrameFlagReflectionHistoryValid : 0U) |
                          (globalIllumination ? kFrameFlagGlobalIllumination : 0U) |
                          (giHistoryValid ? kFrameFlagGiHistoryValid : 0U) |
                          (scaledShadows ? kFrameFlagScaledShadows : 0U);
        constants.previousViewProjection = reflectionHistoryValid ? previousViewProjection_ : camera.mvp;
        const std::array<float, 3> previousEye = reflectionHistoryValid ? previousCameraPosition_ : camera.eye;
        constants.previousCameraPositionPixelSpread = {
            previousEye[0], previousEye[1], previousEye[2],
            2.0F * camera.tanHalfFov / static_cast<float>(swapchainExtent_.height)};
        constants.frameIndex = reflectionFrameIndex_;
        constants.reflectionGuide = targets.reflectionGuide.storageDescriptorIndex;
        constants.previousReflectionGuide = previousTargets.reflectionGuide.storageDescriptorIndex;
        constants.specularAlbedo = targets.specularAlbedo.storageDescriptorIndex;
        constants.reflectionRadiance = targets.reflectionRadiance.storageDescriptorIndex;
        constants.reflectionHistory = targets.reflectionHistory.storageDescriptorIndex;
        constants.previousReflectionHistory = previousTargets.reflectionHistory.storageDescriptorIndex;
        constants.reflectionFiltered = targets.reflectionFiltered.storageDescriptorIndex;
        constants.reflectionParameters = {static_cast<float>(config_.reflections.maximumHistoryFrames),
                                          config_.reflections.fireflyLuminance,
                                          config_.reflections.historyClampSigma,
                                          config_.reflections.maximumTracedRoughness};
        // Reduced-resolution reflection cells trace from a different pixel each frame: a Halton
        // (2, 3) point in the cell, cycling every 16 frames. Full-resolution cells use their centre.
        std::uint32_t reflectionSampleOffset = 0x80008000U;
        if (config_.scales.reflections < 1.0F) {
            const auto halton = [](std::uint32_t index, std::uint32_t base) {
                float fraction = 1.0F;
                float value = 0.0F;
                for (std::uint32_t remaining = index + 1U; remaining != 0U; remaining /= base) {
                    fraction /= static_cast<float>(base);
                    value += fraction * static_cast<float>(remaining % base);
                }
                return std::min(static_cast<std::uint32_t>(value * 65536.0F), 65535U);
            };
            reflectionSampleOffset =
                halton(reflectionFrameIndex_ % 16U, 2) | (halton(reflectionFrameIndex_ % 16U, 3) << 16U);
        }
        const auto lastOpaqueMip = static_cast<float>(targets.opaqueHdr.mipLevels - 1);
        constants.refractionParameters = {std::min(-std::log2(config_.scales.refraction), lastOpaqueMip),
                                          lastOpaqueMip, 0.0F, 0.0F};
        constants.scaledExtents = {packExtent(scaledGridExtent(swapchainExtent_, config_.scales.reflections)),
                                   packExtent(scaledGridExtent(swapchainExtent_, config_.scales.globalIllumination)),
                                   packExtent(scaledGridExtent(swapchainExtent_, config_.scales.shadows)),
                                   reflectionSampleOffset};
        constants.shadowTargets = {targets.sunDirect.storageDescriptorIndex,
                                   targets.shadowMask.storageDescriptorIndex, 0U, 0U};
        constants.drawParameters = {drawList_.descriptorIndex, kDrawBatchCapacity, kDrawListCapacity,
                                    std::bit_cast<std::uint32_t>(config_.raster.lodErrorPixels)};
        constants.drawParameters2 = {scene.instanceCount, std::bit_cast<std::uint32_t>(config_.raster.cullPixels),
                                     std::bit_cast<std::uint32_t>(config_.raster.impostorPixels), kImpostorCapacity};
        constants.rasterParameters2 = {std::bit_cast<std::uint32_t>(config_.raster.trianglePixels),
                                       occlusionCulling ? occlusion_.descriptorIndex : 0U,
                                       targets.depth.sampledDescriptorIndex, kOcclusionBitWords};
        constants.rasterParameters = {computeRaster ? static_cast<std::uint32_t>(config_.raster.mode) : 0U,
                                      std::bit_cast<std::uint32_t>(config_.raster.clusterPixels),
                                      rasterVisibility_.descriptorIndex, rasterDrawLists_.descriptorIndex};
        constants.giConstants = gi_.constants[gi_.parity].descriptorIndex;
        constants.diffuseAlbedo = targets.diffuseAlbedo.storageDescriptorIndex;
        constants.environmentSpecular = targets.environmentSpecular.storageDescriptorIndex;
        const float pixelSpread = 2.0F * camera.tanHalfFov / static_cast<float>(swapchainExtent_.height);
        constants.giParameters = {pixelSpread * config_.globalIllumination.probeSpacingPixels * gi_.spacingScale,
                                  config_.globalIllumination.baseIntervalSpacings,
                                  config_.globalIllumination.fireflyLuminance, 0.35F};
        // An R2 offset per frame rotates every probe's ray directions so the per-probe history
        // integrates the whole sphere rather than the same 1-ray-per-pixel pattern.
        const auto r2 = [](std::uint32_t index, double alpha) {
            const double value = 0.5 + alpha * static_cast<double>(index);
            return static_cast<float>(value - std::floor(value));
        };
        // Each GI ray-grid cell traces one pixel per frame at a Halton (2, 3) offset, so over
        // consecutive frames the traced pixels spread evenly through the cell.
        const auto halton = [](std::uint32_t index, std::uint32_t base) {
            float fraction = 1.0F;
            float value = 0.0F;
            for (std::uint32_t remaining = index + 1U; remaining != 0U; remaining /= base) {
                fraction /= static_cast<float>(base);
                value += fraction * static_cast<float>(remaining % base);
            }
            return value;
        };
        const auto fixedPoint = [](float value) {
            return std::min(static_cast<std::uint32_t>(value * 65536.0F), 65535U);
        };
        constants.giRaySelection =
            fixedPoint(halton(gi_.frameIndex % 64U, 2)) | (fixedPoint(halton(gi_.frameIndex % 64U, 3)) << 16U);
        constants.giJitter = {r2(gi_.frameIndex, 0.7548776662466927), r2(gi_.frameIndex, 0.5698402909980532),
                              static_cast<float>(config_.globalIllumination.maximumHistoryFrames),
                              config_.globalIllumination.maximumSpecularScale};
        std::memcpy(frame.frameConstantsMapped, &constants, sizeof(constants));
        if (const VkResult flushed =
                vmaFlushAllocation(allocator_, frame.frameConstantsAllocation, 0, VK_WHOLE_SIZE);
            flushed != VK_SUCCESS) {
            vkEndCommandBuffer(frame.commandBuffer);
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("flushing frame constants", flushed)});
        }
    }
    VkPushDataInfoEXT pushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    pushInfo.offset = 0;
    pushInfo.data = {&pushData, sizeof(pushData)};
    vkCmdPushDataEXT(frame.commandBuffer, &pushInfo);

    const bool uploadingBootstrapDescriptors = descriptorBootstrap_.pending;
    if (uploadingBootstrapDescriptors) {
        beginLabel(frame.commandBuffer, "Upload descriptor heap null slots", {0.20F, 0.70F, 0.45F, 1.0F});
        VkBufferCopy2 resourceRegion{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
        resourceRegion.srcOffset = descriptorBootstrap_.resourceStagingOffset;
        resourceRegion.dstOffset = descriptorBootstrap_.resourceAllocation.offset;
        resourceRegion.size = descriptorBootstrap_.resourceSize;
        VkCopyBufferInfo2 resourceCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
        resourceCopy.srcBuffer = descriptorBootstrap_.stagingBuffer;
        resourceCopy.dstBuffer = resourceHeap_.buffer;
        resourceCopy.regionCount = 1;
        resourceCopy.pRegions = &resourceRegion;
        vkCmdCopyBuffer2(frame.commandBuffer, &resourceCopy);

        VkBufferCopy2 samplerRegion{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
        samplerRegion.srcOffset = descriptorBootstrap_.samplerStagingOffset;
        samplerRegion.dstOffset = descriptorBootstrap_.samplerAllocation.offset;
        samplerRegion.size = descriptorBootstrap_.samplerSize;
        VkCopyBufferInfo2 samplerCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
        samplerCopy.srcBuffer = descriptorBootstrap_.stagingBuffer;
        samplerCopy.dstBuffer = samplerHeap_.buffer;
        samplerCopy.regionCount = 1;
        samplerCopy.pRegions = &samplerRegion;
        vkCmdCopyBuffer2(frame.commandBuffer, &samplerCopy);

        constexpr VkPipelineStageFlags2 kDescriptorConsumerStages =
            VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        std::array<VkBufferMemoryBarrier2, 2> heapBarriers{};
        heapBarriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        heapBarriers[0].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        heapBarriers[0].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        heapBarriers[0].dstStageMask = kDescriptorConsumerStages;
        heapBarriers[0].dstAccessMask = VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT;
        heapBarriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        heapBarriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        heapBarriers[0].buffer = resourceHeap_.buffer;
        heapBarriers[0].offset = descriptorBootstrap_.resourceAllocation.offset;
        heapBarriers[0].size = descriptorBootstrap_.resourceSize;
        heapBarriers[1] = heapBarriers[0];
        heapBarriers[1].dstAccessMask = VK_ACCESS_2_SAMPLER_HEAP_READ_BIT_EXT;
        heapBarriers[1].buffer = samplerHeap_.buffer;
        heapBarriers[1].offset = descriptorBootstrap_.samplerAllocation.offset;
        heapBarriers[1].size = descriptorBootstrap_.samplerSize;
        VkDependencyInfo descriptorDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        descriptorDependency.bufferMemoryBarrierCount = static_cast<std::uint32_t>(heapBarriers.size());
        descriptorDependency.pBufferMemoryBarriers = heapBarriers.data();
        vkCmdPipelineBarrier2(frame.commandBuffer, &descriptorDependency);
        endLabel(frame.commandBuffer);
    }

    const bool dispatchingSmokeShader = !smokeDispatched_;
    if (dispatchingSmokeShader) {
        beginLabel(frame.commandBuffer, "Descriptor heap smoke dispatch", {0.65F, 0.35F, 0.85F, 1.0F});
        constexpr VkShaderStageFlagBits kComputeStage = VK_SHADER_STAGE_COMPUTE_BIT;
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &smokeShader_);
        vkCmdDispatch(frame.commandBuffer, 1, 1, 1);

        VkBufferMemoryBarrier2 bootstrapBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        bootstrapBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bootstrapBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bootstrapBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT;
        bootstrapBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        bootstrapBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bootstrapBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bootstrapBarrier.buffer = descriptorBootstrap_.nullBuffer;
        bootstrapBarrier.offset = 0;
        bootstrapBarrier.size = VK_WHOLE_SIZE;
        VkDependencyInfo bootstrapDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        bootstrapDependency.bufferMemoryBarrierCount = 1;
        bootstrapDependency.pBufferMemoryBarriers = &bootstrapBarrier;
        vkCmdPipelineBarrier2(frame.commandBuffer, &bootstrapDependency);
        endLabel(frame.commandBuffer);
    }

    const bool buildDrawList = scene.descriptorIndex != 0 && drawList_.buffer != VK_NULL_HANDLE;
    if (buildDrawList) {
        // Build this frame's draws from the instances (instance_cull.slang): cull and pick a LOD
        // per instance, then cull each chosen meshlet. Every visibility rasterizer reads them.
        beginLabel(frame.commandBuffer, "Cull instances and build draws", {0.85F, 0.55F, 0.15F, 1.0F});
        constexpr VkAccessFlags2 kReadWrite =
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        constexpr VkPipelineStageFlags2 kDrawReaders =
            VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
        const auto barrier = [&](VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                 VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
            VkBufferMemoryBarrier2 buffer{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            buffer.srcStageMask = srcStage;
            buffer.srcAccessMask = srcAccess;
            buffer.dstStageMask = dstStage;
            buffer.dstAccessMask = dstAccess;
            buffer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            buffer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            buffer.buffer = drawList_.buffer;
            buffer.offset = 0;
            buffer.size = VK_WHOLE_SIZE;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.bufferMemoryBarrierCount = 1;
            dependency.pBufferMemoryBarriers = &buffer;
            vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);
        };
        // Last frame's readers are done before the header is reset.
        barrier(kDrawReaders, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        // Words 14 and 15 hold the occlusion pass's first-pass draws and batches for the statistics.
        constexpr std::array<std::uint32_t, kDrawListHeaderWords> kHeader{0U, 1U, 1U, 0U, 0U, 1U, 1U, 0U,
                                                                          0U, 0U, 0U, 1U, 1U, 0U, 0U, 0U};
        vkCmdUpdateBuffer(frame.commandBuffer, drawList_.buffer, 0, sizeof(kHeader), kHeader.data());
        barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite);
        if (occlusionCulling && occlusionSceneIndex_ != scene.descriptorIndex) {
            // New scene: no instance was visible last frame, so the first frame tests them all.
            VkBufferMemoryBarrier2 clear{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            clear.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            clear.srcAccessMask = kReadWrite;
            clear.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            clear.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            clear.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            clear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            clear.buffer = occlusion_.buffer;
            clear.offset = 0;
            clear.size = kOcclusionBitWords * sizeof(std::uint32_t);
            VkDependencyInfo clearDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            clearDependency.bufferMemoryBarrierCount = 1;
            clearDependency.pBufferMemoryBarriers = &clear;
            vkCmdPipelineBarrier2(frame.commandBuffer, &clearDependency);
            vkCmdFillBuffer(frame.commandBuffer, occlusion_.buffer, 0, clear.size, 0);
            clear.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            clear.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            clear.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            clear.dstAccessMask = kReadWrite;
            vkCmdPipelineBarrier2(frame.commandBuffer, &clearDependency);
            occlusionSceneIndex_ = scene.descriptorIndex;
        }
        constexpr VkShaderStageFlagBits kComputeStage = VK_SHADER_STAGE_COMPUTE_BIT;
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &instanceCullShader_);
        vkCmdDispatch(frame.commandBuffer, std::max((scene.instanceCount + 63U) / 64U, 1U), 1, 1);
        barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                kReadWrite | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &drawExpandShader_);
        vkCmdDispatchIndirect(frame.commandBuffer, drawList_.buffer, 0);
        barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                kReadWrite);
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &drawFinalizeShader_);
        vkCmdDispatch(frame.commandBuffer, 1, 1, 1);
        barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite, kDrawReaders,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                    VK_ACCESS_2_TRANSFER_READ_BIT);
        if (drawStats_.buffer != VK_NULL_HANDLE && !occlusionCulling) {
            // Read back when this frame slot's timestamps are (benchmark statistics).
            const VkBufferCopy copy{0, currentFrame_ * kDrawListHeaderWords * sizeof(std::uint32_t),
                                    kDrawListHeaderWords * sizeof(std::uint32_t)};
            vkCmdCopyBuffer(frame.commandBuffer, drawList_.buffer, drawStats_.buffer, 1, &copy);
        }
        endLabel(frame.commandBuffer);
    }

    if (computeRaster) {
        beginLabel(frame.commandBuffer, "Compute rasterizer", {0.20F, 0.35F, 0.95F, 1.0F});
        // The 64-bit buffer starts cleared and the resolve pass clears what it consumes, so only
        // the list header needs resetting each frame. Then bin this frame's draws and rasterize
        // the compute list with 64-bit atomic max.
        constexpr VkPipelineStageFlags2 kListReaders =
            VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        const auto bufferBarrier = [](VkBuffer buffer, VkPipelineStageFlags2 srcStage,
                                      VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                                      VkAccessFlags2 dstAccess) {
            VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            barrier.srcStageMask = srcStage;
            barrier.srcAccessMask = srcAccess;
            barrier.dstStageMask = dstStage;
            barrier.dstAccessMask = dstAccess;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = buffer;
            barrier.offset = 0;
            barrier.size = VK_WHOLE_SIZE;
            return barrier;
        };
        const auto submitBarriers = [&](std::span<const VkBufferMemoryBarrier2> barriers) {
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.bufferMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size());
            dependency.pBufferMemoryBarriers = barriers.data();
            vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);
        };
        constexpr VkAccessFlags2 kStorageReadWrite =
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        if (!rasterVisibilityCleared_) {
            submitBarriers(
                std::array{bufferBarrier(rasterVisibility_.buffer, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                         VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT)});
            vkCmdFillBuffer(frame.commandBuffer, rasterVisibility_.buffer, 0, VK_WHOLE_SIZE, 0);
            submitBarriers(std::array{bufferBarrier(
                rasterVisibility_.buffer, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, kStorageReadWrite)});
            rasterVisibilityCleared_ = true;
        }
        submitBarriers(std::array{
            bufferBarrier(rasterDrawLists_.buffer, kListReaders,
                          VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                              VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                          VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT)});
        // Compute dispatch (x, y, z), hardware count, resolve draw (x, y, z), padding.
        constexpr std::array<std::uint32_t, 8> kListHeader{0U, 1U, 1U, 0U, 0U, 1U, 1U, 0U};
        vkCmdUpdateBuffer(frame.commandBuffer, rasterDrawLists_.buffer, 0, sizeof(kListHeader),
                          kListHeader.data());
        submitBarriers(std::array{bufferBarrier(rasterDrawLists_.buffer, VK_PIPELINE_STAGE_2_COPY_BIT,
                                                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kStorageReadWrite)});
        constexpr VkShaderStageFlagBits kComputeStage = VK_SHADER_STAGE_COMPUTE_BIT;
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &rasterClassifyShader_);
        vkCmdDispatchIndirect(frame.commandBuffer, drawList_.buffer, 4U * sizeof(std::uint32_t));

        // Last frame's resolve read and cleared the 64-bit buffer in its fragment shader.
        submitBarriers(std::array{
            bufferBarrier(rasterDrawLists_.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kStorageReadWrite,
                          kListReaders, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | kStorageReadWrite),
            bufferBarrier(rasterVisibility_.buffer, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                          kStorageReadWrite, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kStorageReadWrite)});
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &computeRasterShader_);
        vkCmdDispatchIndirect(frame.commandBuffer, rasterDrawLists_.buffer, 0);

        submitBarriers(std::array{
            bufferBarrier(rasterVisibility_.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kStorageReadWrite,
                          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, kStorageReadWrite),
            bufferBarrier(rasterDrawLists_.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kStorageReadWrite,
                          VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
                          VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT)});
        endLabel(frame.commandBuffer);
    }

    beginLabel(frame.commandBuffer, "Reverse-Z visibility pass", {0.20F, 0.50F, 0.95F, 1.0F});
    std::array<VkImageMemoryBarrier2, 3> toAttachments{};
    for (VkImageMemoryBarrier2& barrier : toAttachments) {
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        barrier.srcStageMask =
            targets.initialized ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
        barrier.srcAccessMask = targets.initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.oldLayout =
            targets.initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    toAttachments[0].image = targets.visibility.image;
    toAttachments[1].image = targets.barycentrics.image;
    toAttachments[2].image = targets.depth.image;
    toAttachments[2].dstStageMask =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    toAttachments[2].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toAttachments[2].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(toAttachments.size());
    dependency.pImageMemoryBarriers = toAttachments.data();
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);

    std::array<VkRenderingAttachmentInfo, 2> colorAttachments{};
    for (VkRenderingAttachmentInfo& attachment : colorAttachments) {
        attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        attachment.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
        attachment.resolveMode = VK_RESOLVE_MODE_NONE;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    colorAttachments[0].imageView = targets.visibility.view;
    colorAttachments[0].clearValue.color.uint32[0] = std::numeric_limits<std::uint32_t>::max();
    colorAttachments[0].clearValue.color.uint32[1] = std::numeric_limits<std::uint32_t>::max();
    colorAttachments[1].imageView = targets.barycentrics.view;
    VkRenderingAttachmentInfo depthAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depthAttachment.imageView = targets.depth.view;
    depthAttachment.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
    depthAttachment.resolveMode = VK_RESOLVE_MODE_NONE;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depthAttachment.clearValue.depthStencil = {0.0F, 0};
    VkRenderingInfo renderingInfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
    renderingInfo.renderArea.extent = swapchainExtent_;
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount = static_cast<std::uint32_t>(colorAttachments.size());
    renderingInfo.pColorAttachments = colorAttachments.data();
    renderingInfo.pDepthAttachment = &depthAttachment;
    vkCmdBeginRendering(frame.commandBuffer, &renderingInfo);

    const VkViewport viewport{
        0.0F, 0.0F, static_cast<float>(swapchainExtent_.width), static_cast<float>(swapchainExtent_.height),
        0.0F, 1.0F};
    const VkRect2D scissor{{0, 0}, swapchainExtent_};
    vkCmdSetViewportWithCount(frame.commandBuffer, 1, &viewport);
    vkCmdSetScissorWithCount(frame.commandBuffer, 1, &scissor);
    vkCmdSetRasterizerDiscardEnable(frame.commandBuffer, VK_FALSE);
    vkCmdSetRasterizationSamplesEXT(frame.commandBuffer, VK_SAMPLE_COUNT_1_BIT);
    constexpr VkSampleMask kSampleMask = 0xFFFFFFFFU;
    vkCmdSetSampleMaskEXT(frame.commandBuffer, VK_SAMPLE_COUNT_1_BIT, &kSampleMask);
    vkCmdSetAlphaToCoverageEnableEXT(frame.commandBuffer, VK_FALSE);
    vkCmdSetPolygonModeEXT(frame.commandBuffer, VK_POLYGON_MODE_FILL);
    vkCmdSetCullMode(frame.commandBuffer, VK_CULL_MODE_NONE);
    vkCmdSetFrontFace(frame.commandBuffer, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    vkCmdSetDepthTestEnable(frame.commandBuffer, VK_TRUE);
    vkCmdSetDepthWriteEnable(frame.commandBuffer, VK_TRUE);
    vkCmdSetDepthCompareOp(frame.commandBuffer, VK_COMPARE_OP_GREATER);
    vkCmdSetDepthBiasEnable(frame.commandBuffer, VK_FALSE);
    vkCmdSetStencilTestEnable(frame.commandBuffer, VK_FALSE);
    constexpr std::array<VkBool32, 2> kBlendDisabled{VK_FALSE, VK_FALSE};
    vkCmdSetColorBlendEnableEXT(frame.commandBuffer, 0, static_cast<std::uint32_t>(kBlendDisabled.size()),
                                kBlendDisabled.data());
    constexpr VkColorComponentFlags kColorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                                      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    constexpr std::array<VkColorComponentFlags, 2> kColorWriteMasks{
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT,
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT};
    vkCmdSetColorWriteMaskEXT(frame.commandBuffer, 0, static_cast<std::uint32_t>(kColorWriteMasks.size()),
                              kColorWriteMasks.data());
    constexpr std::array<VkShaderStageFlagBits, 4> kGraphicsStages{
        VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TASK_BIT_EXT, VK_SHADER_STAGE_MESH_BIT_EXT,
        VK_SHADER_STAGE_FRAGMENT_BIT};
    const std::array<VkShaderEXT, 4> graphicsShaders{VK_NULL_HANDLE, visibilityTaskShader_,
                                                     visibilityMeshShader_, visibilityFragmentShader_};
    vkCmdBindShadersEXT(frame.commandBuffer, static_cast<std::uint32_t>(kGraphicsStages.size()),
                        kGraphicsStages.data(), graphicsShaders.data());
    // Each task group launches up to 2^22 of the draw list's mesh groups (visibility.slang).
    vkCmdDrawMeshTasksEXT(frame.commandBuffer, buildDrawList ? kVisibilityTaskGroups : 1U, 1, 1);
    if (buildDrawList && scene.impostorCount != 0U) {
        // This frame's impostor quads, 32 per mesh group, counted by the finalize pass.
        const std::array<VkShaderEXT, 4> impostorShaders{VK_NULL_HANDLE, VK_NULL_HANDLE, impostorMeshShader_,
                                                         impostorFragmentShader_};
        vkCmdBindShadersEXT(frame.commandBuffer, static_cast<std::uint32_t>(kGraphicsStages.size()),
                            kGraphicsStages.data(), impostorShaders.data());
        vkCmdDrawMeshTasksIndirectEXT(frame.commandBuffer, drawList_.buffer, 10U * sizeof(std::uint32_t), 1,
                                      3U * sizeof(std::uint32_t));
    }
    if (computeRaster) {
        // Merge the compute rasterizer's winners (raster_resolve.slang); drawn indirectly so it is
        // skipped when the compute list is empty. SV_Depth with the GREATER test
        // keeps the nearer of the two rasterizers per pixel.
        const std::array<VkShaderEXT, 4> resolveShaders{
            VK_NULL_HANDLE, VK_NULL_HANDLE, rasterResolveMeshShader_, rasterResolveFragmentShader_};
        vkCmdBindShadersEXT(frame.commandBuffer, static_cast<std::uint32_t>(kGraphicsStages.size()),
                            kGraphicsStages.data(), resolveShaders.data());
        vkCmdDrawMeshTasksIndirectEXT(frame.commandBuffer, rasterDrawLists_.buffer,
                                      4U * sizeof(std::uint32_t), 1, 3U * sizeof(std::uint32_t));
    }
    vkCmdEndRendering(frame.commandBuffer);
    if (occlusionCulling && buildDrawList) {
        // Second pass (instance_cull.slang occlusionMain): build a min-depth pyramid from what the
        // instances visible last frame drew, test every other candidate against it, and draw the
        // ones it does not hide on top of the first pass.
        beginLabel(frame.commandBuffer, "HZB occlusion pass", {0.30F, 0.65F, 0.95F, 1.0F});
        constexpr VkAccessFlags2 kReadWrite =
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        constexpr VkShaderStageFlagBits kComputeStage = VK_SHADER_STAGE_COMPUTE_BIT;
        const auto bufferBarrier = [&](VkBuffer buffer, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                       VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
            VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            barrier.srcStageMask = srcStage;
            barrier.srcAccessMask = srcAccess;
            barrier.dstStageMask = dstStage;
            barrier.dstAccessMask = dstAccess;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = buffer;
            barrier.offset = 0;
            barrier.size = VK_WHOLE_SIZE;
            VkDependencyInfo bufferDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            bufferDependency.bufferMemoryBarrierCount = 1;
            bufferDependency.pBufferMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(frame.commandBuffer, &bufferDependency);
        };
        const auto depthBarrier = [&](bool toSampled) {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            constexpr VkPipelineStageFlags2 kDepthStages =
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            constexpr VkAccessFlags2 kDepthAccess = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            barrier.srcStageMask = toSampled ? kDepthStages : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.srcAccessMask = toSampled ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : VK_ACCESS_2_NONE;
            barrier.dstStageMask = toSampled ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : kDepthStages;
            barrier.dstAccessMask = toSampled ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : kDepthAccess;
            barrier.oldLayout =
                toSampled ? VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.newLayout =
                toSampled ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = targets.depth.image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            VkDependencyInfo imageDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            imageDependency.imageMemoryBarrierCount = 1;
            imageDependency.pImageMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(frame.commandBuffer, &imageDependency);
        };

        depthBarrier(true);
        // Earlier frames' occlusion tests are done reading the pyramid before it is rebuilt.
        bufferBarrier(occlusion_.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite);
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &hzbBuildShader_);
        auto levelPush = pushData;
        VkPushDataInfoEXT levelPushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
        levelPushInfo.offset = 0;
        levelPushInfo.data = {&levelPush, sizeof(levelPush)};
        std::uint32_t levelWidth = swapchainExtent_.width;
        std::uint32_t levelHeight = swapchainExtent_.height;
        for (std::uint32_t level = 0; levelWidth > 1U || levelHeight > 1U; ++level) {
            levelWidth = (levelWidth + 1U) / 2U;
            levelHeight = (levelHeight + 1U) / 2U;
            levelPush.meshletCount = level;
            vkCmdPushDataEXT(frame.commandBuffer, &levelPushInfo);
            vkCmdDispatch(frame.commandBuffer, (levelWidth + 7U) / 8U, (levelHeight + 7U) / 8U, 1);
            bufferBarrier(occlusion_.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite);
        }
        vkCmdPushDataEXT(frame.commandBuffer, &pushInfo);
        depthBarrier(false);

        // Keep the first pass's batches and draws for the statistics, then reset the lists the
        // second pass appends to. The visible-instance count (word 8) carries on.
        constexpr VkPipelineStageFlags2 kDrawReaders =
            VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        bufferBarrier(drawList_.buffer, kDrawReaders,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                      VK_PIPELINE_STAGE_2_COPY_BIT,
                      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const std::array<VkBufferCopy, 2> keep{
            VkBufferCopy{0U, 15U * sizeof(std::uint32_t), sizeof(std::uint32_t)},
            VkBufferCopy{3U * sizeof(std::uint32_t), 14U * sizeof(std::uint32_t), sizeof(std::uint32_t)}};
        vkCmdCopyBuffer(frame.commandBuffer, drawList_.buffer, drawList_.buffer,
                        static_cast<std::uint32_t>(keep.size()), keep.data());
        bufferBarrier(drawList_.buffer, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        constexpr std::array<std::uint32_t, 8> kListReset{0U, 1U, 1U, 0U, 0U, 1U, 1U, 0U};
        constexpr std::array<std::uint32_t, 5> kImpostorReset{0U, 0U, 1U, 1U, 0U};
        vkCmdUpdateBuffer(frame.commandBuffer, drawList_.buffer, 0, sizeof(kListReset), kListReset.data());
        vkCmdUpdateBuffer(frame.commandBuffer, drawList_.buffer, 9U * sizeof(std::uint32_t),
                          sizeof(kImpostorReset), kImpostorReset.data());
        bufferBarrier(drawList_.buffer, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite);

        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &instanceOcclusionShader_);
        vkCmdDispatch(frame.commandBuffer, std::max((scene.instanceCount + 63U) / 64U, 1U), 1, 1);
        bufferBarrier(drawList_.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                      kReadWrite | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &drawExpandShader_);
        vkCmdDispatchIndirect(frame.commandBuffer, drawList_.buffer, 0);
        bufferBarrier(drawList_.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite);
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &drawFinalizeShader_);
        vkCmdDispatch(frame.commandBuffer, 1, 1, 1);
        bufferBarrier(drawList_.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReadWrite,
                      kDrawReaders | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                          VK_ACCESS_2_TRANSFER_READ_BIT);
        if (drawStats_.buffer != VK_NULL_HANDLE) {
            const VkBufferCopy copy{0, currentFrame_ * kDrawListHeaderWords * sizeof(std::uint32_t),
                                    kDrawListHeaderWords * sizeof(std::uint32_t)};
            vkCmdCopyBuffer(frame.commandBuffer, drawList_.buffer, drawStats_.buffer, 1, &copy);
        }

        for (VkRenderingAttachmentInfo& attachment : colorAttachments) {
            attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        }
        depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        vkCmdBeginRendering(frame.commandBuffer, &renderingInfo);
        vkCmdBindShadersEXT(frame.commandBuffer, static_cast<std::uint32_t>(kGraphicsStages.size()),
                            kGraphicsStages.data(), graphicsShaders.data());
        vkCmdDrawMeshTasksEXT(frame.commandBuffer, kVisibilityTaskGroups, 1, 1);
        if (scene.impostorCount != 0U) {
            const std::array<VkShaderEXT, 4> impostorShaders{VK_NULL_HANDLE, VK_NULL_HANDLE, impostorMeshShader_,
                                                             impostorFragmentShader_};
            vkCmdBindShadersEXT(frame.commandBuffer, static_cast<std::uint32_t>(kGraphicsStages.size()),
                                kGraphicsStages.data(), impostorShaders.data());
            vkCmdDrawMeshTasksIndirectEXT(frame.commandBuffer, drawList_.buffer, 10U * sizeof(std::uint32_t), 1,
                                          3U * sizeof(std::uint32_t));
        }
        vkCmdEndRendering(frame.commandBuffer);
        endLabel(frame.commandBuffer);
    }
    endLabel(frame.commandBuffer);
    vkCmdWriteTimestamp2(frame.commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampQueryPool_,
                         firstTimestampQuery + 1);

    beginLabel(frame.commandBuffer, "Compute PBR and IBL", {0.85F, 0.55F, 0.15F, 1.0F});
    std::array<VkImageMemoryBarrier2, 4> toCompute{};
    for (VkImageMemoryBarrier2& barrier : toCompute) {
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    toCompute[0].image = targets.visibility.image;
    toCompute[1].image = targets.barycentrics.image;
    toCompute[2].image = targets.depth.image;
    toCompute[2].srcStageMask =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    toCompute[2].srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toCompute[2].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    toCompute[3].srcStageMask =
        targets.initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
    toCompute[3].srcAccessMask = targets.initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE;
    toCompute[3].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toCompute[3].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toCompute[3].oldLayout =
        targets.initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    toCompute[3].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    toCompute[3].image = targets.hdr.image;
    dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(toCompute.size());
    dependency.pImageMemoryBarriers = toCompute.data();
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);
    // Reflection targets live in GENERAL. They are first written by this frame's PBR pass; the
    // barrier also orders those writes after the frame two submissions ago read this slot's
    // history, and after the previous frame's reflection passes wrote the other slot.
    std::array<VkImageMemoryBarrier2, 9> reflectionTargets{};
    for (VkImageMemoryBarrier2& barrier : reflectionTargets) {
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        barrier.srcStageMask = targets.initialized ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
        barrier.srcAccessMask = targets.initialized
                                    ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                                    : VK_ACCESS_2_NONE;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barrier.oldLayout = targets.initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    reflectionTargets[0].image = targets.reflectionGuide.image;
    reflectionTargets[1].image = targets.specularAlbedo.image;
    reflectionTargets[2].image = targets.reflectionRadiance.image;
    reflectionTargets[3].image = targets.reflectionHistory.image;
    reflectionTargets[4].image = targets.reflectionFiltered.image;
    reflectionTargets[5].image = targets.diffuseAlbedo.image;
    reflectionTargets[6].image = targets.environmentSpecular.image;
    reflectionTargets[7].image = targets.sunDirect.image;
    reflectionTargets[8].image = targets.shadowMask.image;
    VkMemoryBarrier2 previousReflections{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    previousReflections.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    previousReflections.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    previousReflections.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    previousReflections.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo reflectionDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    reflectionDependency.memoryBarrierCount = 1;
    reflectionDependency.pMemoryBarriers = &previousReflections;
    reflectionDependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(reflectionTargets.size());
    reflectionDependency.pImageMemoryBarriers = reflectionTargets.data();
    vkCmdPipelineBarrier2(frame.commandBuffer, &reflectionDependency);
    constexpr VkShaderStageFlagBits kComputeStage = VK_SHADER_STAGE_COMPUTE_BIT;
    vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &pbrComputeShader_);
    vkCmdDispatch(frame.commandBuffer, (swapchainExtent_.width + 7U) / 8U,
                  (swapchainExtent_.height + 7U) / 8U, 1);
    endLabel(frame.commandBuffer);
    if (scaledShadows) {
        // Both passes read what the previous one wrote (guide and sun term from PBR, then the
        // mask), and the resolve read-modify-writes the HDR target PBR produced.
        VkMemoryBarrier2 shadowStep{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        shadowStep.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        shadowStep.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        shadowStep.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        shadowStep.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo shadowDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        shadowDependency.memoryBarrierCount = 1;
        shadowDependency.pMemoryBarriers = &shadowStep;
        const VkExtent2D shadowGrid = scaledGridExtent(swapchainExtent_, config_.scales.shadows);
        beginLabel(frame.commandBuffer, "Scaled sun shadows", {0.85F, 0.55F, 0.15F, 1.0F});
        vkCmdPipelineBarrier2(frame.commandBuffer, &shadowDependency);
        beginLabel(frame.commandBuffer, "Trace sun shadow rays", {0.85F, 0.55F, 0.15F, 1.0F});
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &sunShadowShader_);
        vkCmdDispatch(frame.commandBuffer, (shadowGrid.width + 7U) / 8U, (shadowGrid.height + 7U) / 8U, 1);
        endLabel(frame.commandBuffer);
        vkCmdPipelineBarrier2(frame.commandBuffer, &shadowDependency);
        beginLabel(frame.commandBuffer, "Upsample and apply sun shadows", {0.85F, 0.55F, 0.15F, 1.0F});
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &sunShadowResolveShader_);
        vkCmdDispatch(frame.commandBuffer, (swapchainExtent_.width + 7U) / 8U,
                      (swapchainExtent_.height + 7U) / 8U, 1);
        endLabel(frame.commandBuffer);
        endLabel(frame.commandBuffer);
    }
    vkCmdWriteTimestamp2(frame.commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampQueryPool_,
                         firstTimestampQuery + 2);

    // GI runs before the reflections: its composite writes the occlusion ratio the reflection
    // tracer applies to image-based lighting at its hits.
    if (globalIllumination) {
        recordSplitRadianceCascades(frame.commandBuffer, currentFrame_);
        gi_.parity ^= 1U;
        gi_.historyValid = true;
        gi_.historySceneIndex = scene.descriptorIndex;
        ++gi_.frameIndex;
    } else {
        gi_.historyValid = false;
    }
    vkCmdWriteTimestamp2(frame.commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampQueryPool_,
                         firstTimestampQuery + 3);

    if (tracedReflections) {
        beginLabel(frame.commandBuffer, "Ray-traced glossy reflections", {0.55F, 0.80F, 0.95F, 1.0F});
        // Every reflection pass reads the previous pass's storage-image output in GENERAL; the
        // composite also read-modify-writes the HDR target the PBR pass produced.
        VkMemoryBarrier2 reflectionStep{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        reflectionStep.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        reflectionStep.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        reflectionStep.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        reflectionStep.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo stepDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        stepDependency.memoryBarrierCount = 1;
        stepDependency.pMemoryBarriers = &reflectionStep;
        // Every pass but the composite runs on the scaled reflection grid. At full resolution the
        // composite runs the second a-trous iteration; below it, that iteration runs on the grid
        // and the composite only upsamples.
        const VkExtent2D reflectionGrid = scaledGridExtent(swapchainExtent_, config_.scales.reflections);
        const bool reducedReflections =
            reflectionGrid.width != swapchainExtent_.width || reflectionGrid.height != swapchainExtent_.height;
        std::vector<std::pair<VkShaderEXT, const char*>> reflectionPasses{
            {reflectionTraceShader_, "Trace GGX reflection rays"},
            {reflectionTemporalShader_, "Reflection temporal accumulation"},
            {reflectionFilterShader_, "Reflection spatial filter"}};
        if (reducedReflections) {
            reflectionPasses.emplace_back(reflectionSecondFilterShader_, "Reflection second spatial filter");
            reflectionPasses.emplace_back(reflectionCompositeShader_, "Reflection upsample and composite");
        } else {
            reflectionPasses.emplace_back(reflectionCompositeShader_, "Reflection filter and composite");
        }
        for (const auto& [shader, name] : reflectionPasses) {
            const VkExtent2D passExtent = shader == reflectionCompositeShader_ ? swapchainExtent_ : reflectionGrid;
            vkCmdPipelineBarrier2(frame.commandBuffer, &stepDependency);
            beginLabel(frame.commandBuffer, name, {0.55F, 0.80F, 0.95F, 1.0F});
            vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &shader);
            vkCmdDispatch(frame.commandBuffer, (passExtent.width + 7U) / 8U, (passExtent.height + 7U) / 8U, 1);
            endLabel(frame.commandBuffer);
        }
        endLabel(frame.commandBuffer);
    }
    vkCmdWriteTimestamp2(frame.commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampQueryPool_,
                         firstTimestampQuery + 4);

    beginLabel(frame.commandBuffer, "Forward transparency and transmission", {0.25F, 0.70F, 0.90F, 1.0F});
    FramePushData forwardPushData = pushData;
    forwardPushData.visibilityDescriptorIndex = targets.opaqueHdr.sampledDescriptorIndex;
    forwardPushData.barycentricDescriptorIndex = scene.transparentSortDescriptorIndex;
    VkPushDataInfoEXT forwardPushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    forwardPushInfo.offset = 0;
    forwardPushInfo.data = {&forwardPushData, sizeof(forwardPushData)};
    // The forward pass draws only the scene's transparent meshlets, in sorted order.
    forwardPushData.meshletCount = scene.transparentDrawCount;

    if (scene.descriptorIndex != 0 && scene.transparentSortDescriptorIndex != 0 &&
        scene.transparentSortBuffer != VK_NULL_HANDLE && scene.transparentDrawCount != 0) {
        beginLabel(frame.commandBuffer, "Sort transparent meshlets", {0.25F, 0.70F, 0.90F, 1.0F});
        VkBufferMemoryBarrier2 sortForCompute{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        sortForCompute.srcStageMask =
            VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
        sortForCompute.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        sortForCompute.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        sortForCompute.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        sortForCompute.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sortForCompute.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sortForCompute.buffer = scene.transparentSortBuffer;
        sortForCompute.size = VK_WHOLE_SIZE;
        VkDependencyInfo sortDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        sortDependency.bufferMemoryBarrierCount = 1;
        sortDependency.pBufferMemoryBarriers = &sortForCompute;
        vkCmdPipelineBarrier2(frame.commandBuffer, &sortDependency);
        vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &transparentSortShader_);

        // Mirrors SortPushData in transparent_sort.slang.
        struct SortPushData {
            std::uint32_t sceneDescriptorIndex;
            std::uint32_t sortDescriptorIndex;
            std::uint32_t count;
            std::uint32_t paddedCount;
            std::uint32_t mode;
            std::uint32_t stageSize;
            std::uint32_t stageStride;
            std::uint32_t unused;
            std::array<float, 4> cameraPosition;
            std::array<float, 4> cameraForward;
        };
        static_assert(sizeof(SortPushData) == 64);
        constexpr std::uint32_t kSharedSortCapacity = 4096;
        SortPushData sortPush{scene.descriptorIndex,
                              scene.transparentSortDescriptorIndex,
                              scene.transparentDrawCount,
                              std::bit_ceil(scene.transparentDrawCount),
                              0,
                              0,
                              0,
                              0,
                              {camera.eye[0], camera.eye[1], camera.eye[2], 0.0F},
                              {camera.forward[0], camera.forward[1], camera.forward[2], 0.0F}};
        const auto pushSort = [&] {
            VkPushDataInfoEXT sortPushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            sortPushInfo.data = {&sortPush, sizeof(sortPush)};
            vkCmdPushDataEXT(frame.commandBuffer, &sortPushInfo);
        };
        if (sortPush.paddedCount <= kSharedSortCapacity) {
            pushSort();
            vkCmdDispatch(frame.commandBuffer, 1, 1, 1);
        } else {
            // Global bitonic sort: one dispatch per compare-exchange stage.
            VkMemoryBarrier2 stageBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            stageBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            stageBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            stageBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            stageBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo stageDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            stageDependency.memoryBarrierCount = 1;
            stageDependency.pMemoryBarriers = &stageBarrier;
            const std::uint32_t groups = (sortPush.paddedCount + 1023U) / 1024U;
            const auto stage = [&](std::uint32_t mode, std::uint32_t size, std::uint32_t stride) {
                sortPush.mode = mode;
                sortPush.stageSize = size;
                sortPush.stageStride = stride;
                pushSort();
                vkCmdDispatch(frame.commandBuffer, groups, 1, 1);
                vkCmdPipelineBarrier2(frame.commandBuffer, &stageDependency);
            };
            stage(1, 0, 0);
            for (std::uint32_t size = 2; size <= sortPush.paddedCount; size <<= 1U) {
                for (std::uint32_t stride = size >> 1U; stride > 0; stride >>= 1U) {
                    stage(2, size, stride);
                }
            }
            stage(3, 0, 0);
        }
        VkBufferMemoryBarrier2 sortForForward = sortForCompute;
        sortForForward.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        sortForForward.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        sortForForward.dstStageMask =
            VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
        sortForForward.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        sortDependency.pBufferMemoryBarriers = &sortForForward;
        vkCmdPipelineBarrier2(frame.commandBuffer, &sortDependency);
        endLabel(frame.commandBuffer);
    }
    vkCmdPushDataEXT(frame.commandBuffer, &forwardPushInfo);

    std::array<VkImageMemoryBarrier2, 3> toForwardCopy{};
    toForwardCopy[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    toForwardCopy[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toForwardCopy[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toForwardCopy[0].dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    toForwardCopy[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    toForwardCopy[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    toForwardCopy[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toForwardCopy[0].image = targets.hdr.image;
    toForwardCopy[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    toForwardCopy[1] = toForwardCopy[0];
    toForwardCopy[1].srcStageMask =
        targets.initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
    toForwardCopy[1].srcAccessMask =
        targets.initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE;
    toForwardCopy[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    toForwardCopy[1].oldLayout =
        targets.initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    toForwardCopy[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toForwardCopy[1].image = targets.opaqueHdr.image;
    toForwardCopy[1].subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
    toForwardCopy[2] = toForwardCopy[0];
    toForwardCopy[2].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toForwardCopy[2].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    toForwardCopy[2].dstStageMask =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    toForwardCopy[2].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    toForwardCopy[2].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toForwardCopy[2].newLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
    toForwardCopy[2].image = targets.depth.image;
    toForwardCopy[2].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(toForwardCopy.size());
    dependency.pImageMemoryBarriers = toForwardCopy.data();
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);

    VkImageCopy2 opaqueCopyRegion{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
    opaqueCopyRegion.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    opaqueCopyRegion.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    opaqueCopyRegion.extent = {swapchainExtent_.width, swapchainExtent_.height, 1};
    VkCopyImageInfo2 opaqueCopy{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
    opaqueCopy.srcImage = targets.hdr.image;
    opaqueCopy.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    opaqueCopy.dstImage = targets.opaqueHdr.image;
    opaqueCopy.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    opaqueCopy.regionCount = 1;
    opaqueCopy.pRegions = &opaqueCopyRegion;
    vkCmdCopyImage2(frame.commandBuffer, &opaqueCopy);

    // Box-filter the copy down its mip chain; refraction reads the configured level and rough
    // transmission blurs further down it.
    const std::uint32_t opaqueMips = targets.opaqueHdr.mipLevels;
    beginLabel(frame.commandBuffer, "Downsample refraction copy", {0.25F, 0.70F, 0.90F, 1.0F});
    for (std::uint32_t level = 1; level < opaqueMips; ++level) {
        VkImageMemoryBarrier2 toSource{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        toSource.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT;
        toSource.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        toSource.dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
        toSource.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        toSource.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toSource.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        toSource.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toSource.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toSource.image = targets.opaqueHdr.image;
        toSource.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 1, 0, 1};
        VkDependencyInfo mipDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        mipDependency.imageMemoryBarrierCount = 1;
        mipDependency.pImageMemoryBarriers = &toSource;
        vkCmdPipelineBarrier2(frame.commandBuffer, &mipDependency);
        const auto mipExtent = [&](std::uint32_t mip) {
            return VkOffset3D{static_cast<std::int32_t>(std::max(swapchainExtent_.width >> mip, 1U)),
                              static_cast<std::int32_t>(std::max(swapchainExtent_.height >> mip, 1U)), 1};
        };
        VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1};
        blit.srcOffsets[1] = mipExtent(level - 1);
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
        blit.dstOffsets[1] = mipExtent(level);
        VkBlitImageInfo2 blitInfo{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
        blitInfo.srcImage = targets.opaqueHdr.image;
        blitInfo.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        blitInfo.dstImage = targets.opaqueHdr.image;
        blitInfo.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        blitInfo.regionCount = 1;
        blitInfo.pRegions = &blit;
        blitInfo.filter = VK_FILTER_LINEAR;
        vkCmdBlitImage2(frame.commandBuffer, &blitInfo);
    }
    endLabel(frame.commandBuffer);

    std::array<VkImageMemoryBarrier2, 3> toForward{};
    toForward[0] = toForwardCopy[0];
    toForward[0].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    toForward[0].srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    toForward[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    toForward[0].dstAccessMask =
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    toForward[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toForward[0].newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
    toForward[1] = toForwardCopy[1];
    toForward[1].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    toForward[1].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    toForward[1].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    toForward[1].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    toForward[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toForward[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    // The last mip was only written; every level above it was also read by the next blit.
    toForward[1].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT;
    toForward[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, opaqueMips - 1, 1, 0, 1};
    toForward[2] = toForward[1];
    toForward[2].srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
    toForward[2].srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    toForward[2].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toForward[2].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, opaqueMips - 1, 0, 1};
    dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(opaqueMips > 1 ? 3 : 2);
    dependency.pImageMemoryBarriers = toForward.data();
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);

    VkRenderingAttachmentInfo forwardColor{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    forwardColor.imageView = targets.hdr.view;
    forwardColor.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
    forwardColor.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    forwardColor.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingAttachmentInfo forwardDepth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    forwardDepth.imageView = targets.depth.view;
    forwardDepth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
    forwardDepth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    forwardDepth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo forwardRendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    forwardRendering.renderArea.extent = swapchainExtent_;
    forwardRendering.layerCount = 1;
    forwardRendering.colorAttachmentCount = 1;
    forwardRendering.pColorAttachments = &forwardColor;
    forwardRendering.pDepthAttachment = &forwardDepth;
    vkCmdBeginRendering(frame.commandBuffer, &forwardRendering);
    vkCmdSetDepthTestEnable(frame.commandBuffer, VK_TRUE);
    vkCmdSetDepthWriteEnable(frame.commandBuffer, VK_FALSE);
    vkCmdSetDepthCompareOp(frame.commandBuffer, VK_COMPARE_OP_GREATER);
    constexpr VkBool32 kForwardBlend = VK_TRUE;
    vkCmdSetColorBlendEnableEXT(frame.commandBuffer, 0, 1, &kForwardBlend);
    const VkColorBlendEquationEXT forwardBlendEquation{
        VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD,
        VK_BLEND_FACTOR_ONE,       VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD};
    vkCmdSetColorBlendEquationEXT(frame.commandBuffer, 0, 1, &forwardBlendEquation);
    vkCmdSetColorWriteMaskEXT(frame.commandBuffer, 0, 1, &kColorWriteMask);
    const std::array<VkShaderEXT, 4> forwardShaders{VK_NULL_HANDLE, forwardTaskShader_, forwardMeshShader_,
                                                    forwardFragmentShader_};
    vkCmdBindShadersEXT(frame.commandBuffer, static_cast<std::uint32_t>(kGraphicsStages.size()),
                        kGraphicsStages.data(), forwardShaders.data());
    vkCmdDrawMeshTasksEXT(frame.commandBuffer, 1, 1, 1);
    vkCmdEndRendering(frame.commandBuffer);

    VkImageMemoryBarrier2 depthToSample = toForwardCopy[2];
    depthToSample.srcStageMask =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    depthToSample.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    depthToSample.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    depthToSample.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    depthToSample.oldLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
    depthToSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &depthToSample;
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);
    endLabel(frame.commandBuffer);
    vkCmdWriteTimestamp2(frame.commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampQueryPool_,
                         firstTimestampQuery + 5);

    beginLabel(frame.commandBuffer, "Histogram exposure", {0.70F, 0.35F, 0.85F, 1.0F});
    VkBufferMemoryBarrier2 exposureToClear{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    exposureToClear.srcStageMask =
        exposureStateInitialized_ ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
    exposureToClear.srcAccessMask =
        exposureStateInitialized_ ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : VK_ACCESS_2_NONE;
    exposureToClear.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    exposureToClear.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    exposureToClear.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    exposureToClear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    exposureToClear.buffer = exposure_.buffer;
    exposureToClear.offset = 0;
    exposureToClear.size = VK_WHOLE_SIZE;
    VkDependencyInfo exposureDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    exposureDependency.bufferMemoryBarrierCount = 1;
    exposureDependency.pBufferMemoryBarriers = &exposureToClear;
    vkCmdPipelineBarrier2(frame.commandBuffer, &exposureDependency);

    const bool resetExposure = effectiveCameraCut || !exposureStateInitialized_;
    vkCmdFillBuffer(frame.commandBuffer, exposure_.buffer, 0, resetExposure ? VK_WHOLE_SIZE : 1024, 0);

    VkImageMemoryBarrier2 hdrToSample{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    hdrToSample.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    hdrToSample.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    hdrToSample.dstStageMask =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    hdrToSample.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    hdrToSample.oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
    hdrToSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    hdrToSample.image = targets.hdr.image;
    hdrToSample.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkBufferMemoryBarrier2 exposureToHistogram{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    exposureToHistogram.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    exposureToHistogram.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    exposureToHistogram.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    exposureToHistogram.dstAccessMask =
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    exposureToHistogram.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    exposureToHistogram.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    exposureToHistogram.buffer = exposure_.buffer;
    exposureToHistogram.offset = 0;
    exposureToHistogram.size = VK_WHOLE_SIZE;
    exposureDependency.imageMemoryBarrierCount = 1;
    exposureDependency.pImageMemoryBarriers = &hdrToSample;
    exposureDependency.bufferMemoryBarrierCount = 1;
    exposureDependency.pBufferMemoryBarriers = &exposureToHistogram;
    vkCmdPipelineBarrier2(frame.commandBuffer, &exposureDependency);

    // The forward pass temporarily repurposes two push-data descriptor slots.
    // Restore the canonical frame block before exposure reads visibility.
    vkCmdPushDataEXT(frame.commandBuffer, &pushInfo);
    vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &exposureHistogramShader_);
    vkCmdDispatch(frame.commandBuffer, (swapchainExtent_.width + 15U) / 16U,
                  (swapchainExtent_.height + 15U) / 16U, 1);

    VkBufferMemoryBarrier2 histogramToReduce{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    histogramToReduce.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    histogramToReduce.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    histogramToReduce.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    histogramToReduce.dstAccessMask =
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    histogramToReduce.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    histogramToReduce.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    histogramToReduce.buffer = exposure_.buffer;
    histogramToReduce.offset = 0;
    histogramToReduce.size = VK_WHOLE_SIZE;
    exposureDependency.imageMemoryBarrierCount = 0;
    exposureDependency.pImageMemoryBarriers = nullptr;
    exposureDependency.pBufferMemoryBarriers = &histogramToReduce;
    vkCmdPipelineBarrier2(frame.commandBuffer, &exposureDependency);
    vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &exposureReduceShader_);
    vkCmdDispatch(frame.commandBuffer, 1, 1, 1);

    VkBufferMemoryBarrier2 exposureToToneMap = histogramToReduce;
    exposureToToneMap.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    exposureToToneMap.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    exposureToToneMap.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
    exposureDependency.pBufferMemoryBarriers = &exposureToToneMap;
    vkCmdPipelineBarrier2(frame.commandBuffer, &exposureDependency);
    VkBufferCopy2 exposureReadbackRegion{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
    exposureReadbackRegion.srcOffset = 1024;
    exposureReadbackRegion.size = 8;
    VkCopyBufferInfo2 exposureReadbackCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
    exposureReadbackCopy.srcBuffer = exposure_.buffer;
    exposureReadbackCopy.dstBuffer = frame.exposureReadback;
    exposureReadbackCopy.regionCount = 1;
    exposureReadbackCopy.pRegions = &exposureReadbackRegion;
    vkCmdCopyBuffer2(frame.commandBuffer, &exposureReadbackCopy);
    VkBufferMemoryBarrier2 exposureToHost{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    exposureToHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    exposureToHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    exposureToHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    exposureToHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    exposureToHost.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    exposureToHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    exposureToHost.buffer = frame.exposureReadback;
    exposureToHost.size = VK_WHOLE_SIZE;
    exposureDependency.pBufferMemoryBarriers = &exposureToHost;
    vkCmdPipelineBarrier2(frame.commandBuffer, &exposureDependency);
    endLabel(frame.commandBuffer);
    vkCmdWriteTimestamp2(frame.commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampQueryPool_,
                         firstTimestampQuery + 6);

    beginLabel(frame.commandBuffer, "Display transform and SMAA resolve", {0.20F, 0.65F, 0.95F, 1.0F});
    VkImageMemoryBarrier2 toneMappedToWrite{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    toneMappedToWrite.srcStageMask =
        targets.initialized ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
    toneMappedToWrite.srcAccessMask =
        targets.initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE;
    toneMappedToWrite.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toneMappedToWrite.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toneMappedToWrite.oldLayout =
        targets.initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    toneMappedToWrite.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    toneMappedToWrite.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toneMappedToWrite.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toneMappedToWrite.image = targets.smaaEdgesResolved.image;
    toneMappedToWrite.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &toneMappedToWrite;
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);

    FramePushData toneMapPushData = pushData;
    toneMapPushData.hdrSampledDescriptorIndex = targets.hdr.sampledDescriptorIndex;
    toneMapPushData.hdrStorageDescriptorIndex = targets.smaaEdgesResolved.storageDescriptorIndex;
    VkPushDataInfoEXT toneMapPushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    toneMapPushInfo.offset = 0;
    toneMapPushInfo.data = {&toneMapPushData, sizeof(toneMapPushData)};
    vkCmdPushDataEXT(frame.commandBuffer, &toneMapPushInfo);
    vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &toneMapComputeShader_);
    vkCmdDispatch(frame.commandBuffer, (swapchainExtent_.width + 7U) / 8U,
                  (swapchainExtent_.height + 7U) / 8U, 1);

    std::array<VkImageMemoryBarrier2, 2> toSmaaEdges{};
    toSmaaEdges[0] = toneMappedToWrite;
    toSmaaEdges[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toSmaaEdges[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toSmaaEdges[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    toSmaaEdges[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    toSmaaEdges[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toSmaaEdges[1] = toneMappedToWrite;
    toSmaaEdges[1].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toSmaaEdges[1].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    toSmaaEdges[1].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toSmaaEdges[1].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toSmaaEdges[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    toSmaaEdges[1].image = targets.hdr.image;
    dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(toSmaaEdges.size());
    dependency.pImageMemoryBarriers = toSmaaEdges.data();
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);

    FramePushData smaaEdgesPushData = pushData;
    smaaEdgesPushData.hdrSampledDescriptorIndex = targets.smaaEdgesResolved.sampledDescriptorIndex;
    smaaEdgesPushData.hdrStorageDescriptorIndex = targets.hdr.storageDescriptorIndex;
    VkPushDataInfoEXT smaaEdgesPushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    smaaEdgesPushInfo.offset = 0;
    smaaEdgesPushInfo.data = {&smaaEdgesPushData, sizeof(smaaEdgesPushData)};
    vkCmdPushDataEXT(frame.commandBuffer, &smaaEdgesPushInfo);
    vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &smaaEdgesShader_);
    vkCmdDispatch(frame.commandBuffer, (swapchainExtent_.width + 7U) / 8U,
                  (swapchainExtent_.height + 7U) / 8U, 1);

    std::array<VkImageMemoryBarrier2, 2> toSmaaWeights{};
    toSmaaWeights[0] = toSmaaEdges[1];
    toSmaaWeights[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toSmaaWeights[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toSmaaWeights[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    toSmaaWeights[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    toSmaaWeights[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toSmaaWeights[1] = toneMappedToWrite;
    toSmaaWeights[1].srcStageMask =
        targets.initialized ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
    toSmaaWeights[1].srcAccessMask =
        targets.initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE;
    toSmaaWeights[1].oldLayout =
        targets.initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    toSmaaWeights[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    toSmaaWeights[1].image = targets.smaaWeights.image;
    dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(toSmaaWeights.size());
    dependency.pImageMemoryBarriers = toSmaaWeights.data();
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);

    FramePushData smaaWeightsPushData = pushData;
    smaaWeightsPushData.hdrSampledDescriptorIndex = targets.hdr.sampledDescriptorIndex;
    smaaWeightsPushData.hdrStorageDescriptorIndex = targets.smaaWeights.storageDescriptorIndex;
    VkPushDataInfoEXT smaaWeightsPushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    smaaWeightsPushInfo.offset = 0;
    smaaWeightsPushInfo.data = {&smaaWeightsPushData, sizeof(smaaWeightsPushData)};
    vkCmdPushDataEXT(frame.commandBuffer, &smaaWeightsPushInfo);
    vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &smaaWeightsShader_);
    vkCmdDispatch(frame.commandBuffer, (swapchainExtent_.width + 7U) / 8U,
                  (swapchainExtent_.height + 7U) / 8U, 1);

    std::array<VkImageMemoryBarrier2, 2> toSmaaResolve{};
    toSmaaResolve[0] = toSmaaWeights[0];
    toSmaaResolve[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toSmaaResolve[0].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    toSmaaResolve[0].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toSmaaResolve[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toSmaaResolve[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    toSmaaResolve[1] = toSmaaWeights[1];
    toSmaaResolve[1].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toSmaaResolve[1].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    toSmaaResolve[1].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    toSmaaResolve[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    toSmaaResolve[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dependency.pImageMemoryBarriers = toSmaaResolve.data();
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);

    FramePushData smaaResolvePushData = pushData;
    smaaResolvePushData.visibilityDescriptorIndex = targets.smaaWeights.sampledDescriptorIndex;
    smaaResolvePushData.hdrSampledDescriptorIndex = targets.smaaEdgesResolved.sampledDescriptorIndex;
    smaaResolvePushData.hdrStorageDescriptorIndex = targets.hdr.storageDescriptorIndex;
    VkPushDataInfoEXT smaaResolvePushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    smaaResolvePushInfo.offset = 0;
    smaaResolvePushInfo.data = {&smaaResolvePushData, sizeof(smaaResolvePushData)};
    vkCmdPushDataEXT(frame.commandBuffer, &smaaResolvePushInfo);
    vkCmdBindShadersEXT(frame.commandBuffer, 1, &kComputeStage, &smaaNeighborhoodShader_);
    vkCmdDispatch(frame.commandBuffer, (swapchainExtent_.width + 7U) / 8U,
                  (swapchainExtent_.height + 7U) / 8U, 1);

    VkImageMemoryBarrier2 smaaResolvedToRead = toSmaaResolve[0];
    smaaResolvedToRead.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    smaaResolvedToRead.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    smaaResolvedToRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    smaaResolvedToRead.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    smaaResolvedToRead.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    smaaResolvedToRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    smaaResolvedToRead.image = targets.hdr.image;
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &smaaResolvedToRead;
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);
    if (capture.buffer != VK_NULL_HANDLE) {
        beginLabel(frame.commandBuffer, "Screenshot readback", {0.90F, 0.90F, 0.30F, 1.0F});
        VkImageMemoryBarrier2 toCaptureCopy = smaaResolvedToRead;
        toCaptureCopy.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        toCaptureCopy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        toCaptureCopy.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toCaptureCopy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        dependency.pImageMemoryBarriers = &toCaptureCopy;
        vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);
        VkBufferImageCopy2 captureRegion{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        captureRegion.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        captureRegion.imageExtent = {swapchainExtent_.width, swapchainExtent_.height, 1};
        VkCopyImageToBufferInfo2 captureCopy{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
        captureCopy.srcImage = targets.hdr.image;
        captureCopy.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        captureCopy.dstBuffer = capture.buffer;
        captureCopy.regionCount = 1;
        captureCopy.pRegions = &captureRegion;
        vkCmdCopyImageToBuffer2(frame.commandBuffer, &captureCopy);
        VkImageMemoryBarrier2 captureToPresent = toCaptureCopy;
        captureToPresent.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        captureToPresent.srcAccessMask = VK_ACCESS_2_NONE;
        captureToPresent.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        captureToPresent.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        captureToPresent.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        captureToPresent.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkBufferMemoryBarrier2 captureToHost{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        captureToHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        captureToHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        captureToHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        captureToHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        captureToHost.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        captureToHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        captureToHost.buffer = capture.buffer;
        captureToHost.size = VK_WHOLE_SIZE;
        VkDependencyInfo captureDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        captureDependency.imageMemoryBarrierCount = 1;
        captureDependency.pImageMemoryBarriers = &captureToPresent;
        captureDependency.bufferMemoryBarrierCount = 1;
        captureDependency.pBufferMemoryBarriers = &captureToHost;
        vkCmdPipelineBarrier2(frame.commandBuffer, &captureDependency);
        endLabel(frame.commandBuffer);
    }
    endLabel(frame.commandBuffer);
    vkCmdWriteTimestamp2(frame.commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampQueryPool_,
                         firstTimestampQuery + 7);

    beginLabel(frame.commandBuffer, "Present display-linear image", {0.25F, 0.75F, 0.45F, 1.0F});
    VkImageMemoryBarrier2 toPresentPass{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    toPresentPass.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
    toPresentPass.srcAccessMask = VK_ACCESS_2_NONE;
    toPresentPass.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    toPresentPass.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    toPresentPass.oldLayout =
        swapchainImageInitialized_[imageIndex] ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_UNDEFINED;
    toPresentPass.newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
    toPresentPass.image = swapchainImages_[imageIndex];
    toPresentPass.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &toPresentPass;
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);

    VkRenderingAttachmentInfo presentAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    presentAttachment.imageView = swapchainViews_[imageIndex];
    presentAttachment.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
    presentAttachment.resolveMode = VK_RESOLVE_MODE_NONE;
    presentAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    presentAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo presentRendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    presentRendering.renderArea.extent = swapchainExtent_;
    presentRendering.layerCount = 1;
    presentRendering.colorAttachmentCount = 1;
    presentRendering.pColorAttachments = &presentAttachment;
    vkCmdBeginRendering(frame.commandBuffer, &presentRendering);
    vkCmdSetDepthTestEnable(frame.commandBuffer, VK_FALSE);
    vkCmdSetDepthWriteEnable(frame.commandBuffer, VK_FALSE);
    constexpr VkBool32 kPresentBlend = VK_FALSE;
    vkCmdSetColorBlendEnableEXT(frame.commandBuffer, 0, 1, &kPresentBlend);
    vkCmdSetColorWriteMaskEXT(frame.commandBuffer, 0, 1, &kColorWriteMask);
    FramePushData presentPushData = pushData;
    presentPushData.hdrSampledDescriptorIndex = targets.hdr.sampledDescriptorIndex;
    VkPushDataInfoEXT presentPushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    presentPushInfo.offset = 0;
    presentPushInfo.data = {&presentPushData, sizeof(presentPushData)};
    vkCmdPushDataEXT(frame.commandBuffer, &presentPushInfo);
    const std::array<VkShaderEXT, 4> presentShaders{VK_NULL_HANDLE, VK_NULL_HANDLE, presentMeshShader_,
                                                    presentFragmentShader_};
    vkCmdBindShadersEXT(frame.commandBuffer, static_cast<std::uint32_t>(kGraphicsStages.size()),
                        kGraphicsStages.data(), presentShaders.data());
    vkCmdDrawMeshTasksEXT(frame.commandBuffer, 1, 1, 1);
    // The overlay is composited after the screenshot copy, so captures never include it.
    if (!overlay.empty() && overlayAtlas_.image != VK_NULL_HANDLE && frame.overlayQuadsMapped != nullptr) {
        const auto quadCount = static_cast<std::uint32_t>(std::min<std::size_t>(overlay.size(), kOverlayQuadCapacity));
        auto* quads = static_cast<GpuOverlayQuad*>(frame.overlayQuadsMapped);
        for (std::uint32_t index = 0; index < quadCount; ++index) {
            quads[index] = {overlay[index].rect, overlay[index].uv, overlay[index].color, {}};
        }
        if (vmaFlushAllocation(allocator_, frame.overlayQuadsAllocation, 0, sizeof(GpuOverlayQuad) * quadCount) ==
            VK_SUCCESS) {
            beginLabel(frame.commandBuffer, "Settings overlay", {0.95F, 0.95F, 0.95F, 1.0F});
            // Premultiplied alpha.
            constexpr VkBool32 kOverlayBlend = VK_TRUE;
            vkCmdSetColorBlendEnableEXT(frame.commandBuffer, 0, 1, &kOverlayBlend);
            const VkColorBlendEquationEXT overlayBlendEquation{
                VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD};
            vkCmdSetColorBlendEquationEXT(frame.commandBuffer, 0, 1, &overlayBlendEquation);
            // Mirrors OverlayPushData in overlay.slang.
            struct OverlayPushData {
                std::uint32_t quadDescriptorIndex;
                std::uint32_t atlasDescriptorIndex;
                std::uint32_t quadCount;
                std::uint32_t outputMode;
                std::array<float, 2> inverseOutputSize;
                std::array<float, 2> unused;
            };
            const OverlayPushData overlayPush{frame.overlayQuadsDescriptorIndex,
                                              overlayAtlas_.descriptorIndex,
                                              quadCount,
                                              outputMode,
                                              {1.0F / static_cast<float>(swapchainExtent_.width),
                                               1.0F / static_cast<float>(swapchainExtent_.height)},
                                              {}};
            VkPushDataInfoEXT overlayPushInfo{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            overlayPushInfo.data = {&overlayPush, sizeof(overlayPush)};
            vkCmdPushDataEXT(frame.commandBuffer, &overlayPushInfo);
            const std::array<VkShaderEXT, 4> overlayShaders{VK_NULL_HANDLE, VK_NULL_HANDLE, overlayMeshShader_,
                                                            overlayFragmentShader_};
            vkCmdBindShadersEXT(frame.commandBuffer, static_cast<std::uint32_t>(kGraphicsStages.size()),
                                kGraphicsStages.data(), overlayShaders.data());
            vkCmdDrawMeshTasksEXT(frame.commandBuffer, (quadCount + 31U) / 32U, 1, 1);
            endLabel(frame.commandBuffer);
        }
    }
    vkCmdEndRendering(frame.commandBuffer);
    endLabel(frame.commandBuffer);

    VkImageMemoryBarrier2 toPresent{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    toPresent.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    toPresent.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    toPresent.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
    toPresent.dstAccessMask = VK_ACCESS_2_NONE;
    toPresent.oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
    toPresent.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    toPresent.image = swapchainImages_[imageIndex];
    toPresent.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &toPresent;
    vkCmdPipelineBarrier2(frame.commandBuffer, &dependency);
    vkCmdWriteTimestamp2(frame.commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampQueryPool_,
                         firstTimestampQuery + 8);
    endLabel(frame.commandBuffer);
    vkEndCommandBuffer(frame.commandBuffer);

    std::unique_lock queueOrderLock(queueOrderMutex_);
    const std::uint64_t timelineValue = nextGraphicsTimelineValue_++;
    std::array<VkSemaphoreSubmitInfo, 2> waits{};
    waits[0].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    waits[0].semaphore = frame.imageAvailable;
    waits[0].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    std::uint32_t waitCount = 1;
    if (pendingTransferTimelineValue_ != 0) {
        waits[1].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        waits[1].semaphore = transferTimeline_;
        waits[1].value = pendingTransferTimelineValue_;
        waits[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        waitCount = 2;
    }
    VkCommandBufferSubmitInfo commandBuffer{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    commandBuffer.commandBuffer = frame.commandBuffer;
    std::array<VkSemaphoreSubmitInfo, 2> signals{};
    signals[0].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    signals[0].semaphore = presentReady_[imageIndex];
    signals[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    signals[1].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    signals[1].semaphore = graphicsTimeline_;
    signals[1].value = timelineValue;
    signals[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = waitCount;
    submit.pWaitSemaphoreInfos = waits.data();
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commandBuffer;
    submit.signalSemaphoreInfoCount = static_cast<std::uint32_t>(signals.size());
    submit.pSignalSemaphoreInfos = signals.data();
    if ((result = vkQueueSubmit2(graphicsQueue_, 1, &submit, VK_NULL_HANDLE)) != VK_SUCCESS) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, resultMessage("vkQueueSubmit2", result)});
    }
    lastSubmittedGraphicsTimelineValue_ = timelineValue;
    const auto submissionEnd = std::chrono::steady_clock::now();
    recordMetricSample(cpuSubmissionSamples_,
                       std::chrono::duration<double, std::milli>(submissionEnd - submissionStart).count());
    if (uploadingBootstrapDescriptors) {
        descriptorBootstrap_.pending = false;
    }
    if (dispatchingSmokeShader) {
        smokeDispatched_ = true;
    }
    exposureStateInitialized_ = true;
    // Frames drawn before a scene is resident (the placeholder while loading) would drag every
    // pass timing towards zero, so only scene frames feed the GPU timing histories.
    frame.timestampsPending = scene.descriptorIndex != 0;
    frame.exposurePending = true;
    frame.completionValue = timelineValue;
    swapchainImageInitialized_[imageIndex] = true;
    targets.initialized = true;
    previousViewProjection_ = camera.mvp;
    previousCameraPosition_ = camera.eye;
    reflectionHistoryValid_ = tracedReflections;
    reflectionHistorySceneIndex_ = scene.descriptorIndex;
    ++reflectionFrameIndex_;

    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &presentReady_[imageIndex];
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain_;
    present.pImageIndices = &imageIndex;
    result = vkQueuePresentKHR(graphicsQueue_, &present);
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) {
        swapchainDirty_ = true;
    } else if (result != VK_SUCCESS) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, resultMessage("vkQueuePresentKHR", result)});
    }

    currentFrame_ = (currentFrame_ + 1) % static_cast<std::uint32_t>(frames_.size());
    if (capture.buffer != VK_NULL_HANDLE) {
        if (auto written = writeScreenshot(capture.allocation, capture.mapped, timelineValue, outputMode,
                                           *screenshotPath);
            !written) {
            return written;
        }
    }
    if (validationErrorCount_.load(std::memory_order_relaxed) != 0) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "Vulkan validation reported an error while rendering"});
    }
    return {};
}

std::expected<void, RendererError> VulkanContext::writeScreenshot(VmaAllocation allocation, const void* mapped,
                                                                  std::uint64_t timelineValue,
                                                                  std::uint32_t outputMode,
                                                                  const std::filesystem::path& path) {
    VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    waitInfo.semaphoreCount = 1;
    waitInfo.pSemaphores = &graphicsTimeline_;
    waitInfo.pValues = &timelineValue;
    if (const VkResult result = vkWaitSemaphores(device_, &waitInfo, UINT64_MAX); result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("waiting for screenshot readback", result)});
    }
    if (const VkResult result = vmaInvalidateAllocation(allocator_, allocation, 0, VK_WHOLE_SIZE);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("invalidating screenshot readback", result)});
    }
    if (outputMode != 0U) {
        spdlog::warn("Screenshot taken while presenting HDR; values are sRGB-encoded with clipping");
    }
    const std::uint32_t width = swapchainExtent_.width;
    const std::uint32_t height = swapchainExtent_.height;
    const auto* source = static_cast<const std::float16_t*>(mapped);
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * height * 4U);
    const auto encode = [](float linear) {
        const float clamped = std::isfinite(linear) ? std::clamp(linear, 0.0F, 1.0F) : 0.0F;
        const float encoded = clamped <= 0.0031308F ? clamped * 12.92F
                                                    : 1.055F * std::pow(clamped, 1.0F / 2.4F) - 0.055F;
        return static_cast<std::byte>(std::lround(encoded * 255.0F));
    };
    for (std::uint32_t row = 0; row < height; ++row) {
        // The HDR intermediate is stored with Vulkan's positive-height viewport
        // orientation; the presentation pass flips it, so flip here as well.
        const std::size_t sourceRow = static_cast<std::size_t>(height - 1U - row) * width * 4U;
        const std::size_t destinationRow = static_cast<std::size_t>(row) * width * 4U;
        for (std::size_t texel = 0; texel < static_cast<std::size_t>(width) * 4U; texel += 4U) {
            for (std::size_t channel = 0; channel < 3U; ++channel) {
                pixels[destinationRow + texel + channel] =
                    encode(static_cast<float>(source[sourceRow + texel + channel]));
            }
            pixels[destinationRow + texel + 3U] = std::byte{0xff};
        }
    }
    if (auto written = assets::writePngRgba8(path, width, height, pixels); !written) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure, written.error()});
    }
    spdlog::info("Wrote screenshot {}", path.string());
    return {};
}

void VulkanContext::requestResize(Extent2D extent) {
    config_.outputExtent = extent;
    swapchainDirty_ = true;
}

RendererMetrics VulkanContext::metrics() const {
    RendererMetrics result;
    result.cpuSubmissionMilliseconds = cpuSubmissionSamples_;
    result.gpuFrameMilliseconds = gpuFrameSamples_;
    result.visibilityMilliseconds = visibilitySamples_;
    result.pbrShadowMilliseconds = pbrShadowSamples_;
    result.reflectionMilliseconds = reflectionSamples_;
    result.globalIlluminationMilliseconds = globalIlluminationSamples_;
    result.globalIlluminationBytes = gi_.layout.totalBytes();
    result.globalIlluminationPeakProbes = gi_.peakProbes;
    result.globalIlluminationOverflowFrames = gi_.overflowFrames;
    result.drawListVisibleInstances = drawListStats_[0];
    result.drawListBatches = drawListStats_[1];
    result.drawListDraws = drawListStats_[2];
    result.drawListImpostors = drawListStats_[3];
    result.transparentMilliseconds = transparentSamples_;
    result.exposureMilliseconds = exposureSamples_;
    result.smaaMilliseconds = smaaSamples_;
    result.presentationMilliseconds = presentationSamples_;
    result.renderScale = config_.maximumRenderScale;
    result.exposureEv = exposureEv_;
    result.environmentCacheHit = environment_.cacheHit;
    {
        std::lock_guard lock(streamingUploadMutex_);
        result.stagingBytesUsed = uploadStagingHead_;
    }
    {
        std::lock_guard sceneLock(sceneMutex_);
        result.accelerationStructureBuildMilliseconds = accelerationStructureBuildMilliseconds_;
        for (const GpuScene& scene : scenes_) {
            for (const GpuScene::AccelerationStructure& blas : scene.blas) {
                result.blasMemoryBytes += blas.bytes;
            }
            result.tlasMemoryBytes += scene.tlas.bytes;
            if (config_.sun.rayTracedShadows && scene.tlas.handle != VK_NULL_HANDLE) {
                result.shadowRayCount =
                    static_cast<std::uint64_t>(swapchainExtent_.width) * swapchainExtent_.height;
            }
        }
    }
    if (allocator_ != VK_NULL_HANDLE) {
        std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
        vmaGetHeapBudgets(allocator_, budgets.data());
        for (std::uint32_t heap = 0; heap < memoryProperties_.memoryHeapCount; ++heap) {
            if ((memoryProperties_.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                result.gpuMemoryUsageBytes += budgets[heap].usage;
                result.gpuMemoryBudgetBytes += budgets[heap].budget;
            }
        }
    }
    return result;
}

VkResult VulkanContext::submitGraphicsTimeline(VkCommandBuffer commandBuffer, std::uint64_t& timelineValue) {
    std::lock_guard queueOrderLock(queueOrderMutex_);
    timelineValue = nextGraphicsTimelineValue_++;
    VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    command.commandBuffer = commandBuffer;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = graphicsTimeline_;
    signal.value = timelineValue;
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &command;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signal;
    const VkResult result = vkQueueSubmit2(graphicsQueue_, 1, &submit, VK_NULL_HANDLE);
    if (result == VK_SUCCESS) {
        lastSubmittedGraphicsTimelineValue_ = timelineValue;
    }
    return result;
}

std::expected<std::pair<HeapAllocation, std::uint32_t>, RendererError>
VulkanContext::uploadImageDescriptor(const VkImageViewCreateInfo& viewInfo, VkDescriptorType type,
                                     VkImageLayout layout, std::string_view name) {
    auto descriptor =
        resourceArena_->allocatePersistent(resourceDescriptorStride_, imageDescriptorAlignment_);
    if (!descriptor || descriptor->offset % resourceDescriptorStride_ != 0 ||
        descriptor->offset / resourceDescriptorStride_ > std::numeric_limits<std::uint32_t>::max()) {
        if (descriptor) {
            [[maybe_unused]] const bool retired = resourceArena_->retire(*descriptor, 0);
            resourceArena_->collect(0);
        }
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          descriptor ? "image descriptor cannot be heap-indexed"
                                     : "resource descriptor heap is exhausted: " + descriptor.error()});
    }
    VkBuffer staging{VK_NULL_HANDLE};
    VmaAllocation stagingAllocation{VK_NULL_HANDLE};
    VmaAllocationInfo mapped{};
    VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    stagingInfo.size = imageDescriptorSize_;
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    VkResult operation =
        vmaCreateBuffer(allocator_, &stagingInfo, &allocationInfo, &staging, &stagingAllocation, &mapped);
    if (operation == VK_SUCCESS) {
        VkImageDescriptorInfoEXT image{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
        image.pView = &viewInfo;
        image.layout = layout;
        VkResourceDescriptorInfoEXT resource{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
        resource.type = type;
        resource.data.pImage = &image;
        VkHostAddressRangeEXT output{mapped.pMappedData, static_cast<std::size_t>(imageDescriptorSize_)};
        operation = vkWriteResourceDescriptorsEXT(device_, 1, &resource, &output);
    }
    if (operation == VK_SUCCESS) {
        operation = vmaFlushAllocation(allocator_, stagingAllocation, 0, VK_WHOLE_SIZE);
    }
    VkCommandPool pool{VK_NULL_HANDLE};
    VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
    if (operation == VK_SUCCESS) {
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        poolInfo.queueFamilyIndex = graphicsFamily_;
        operation = vkCreateCommandPool(device_, &poolInfo, nullptr, &pool);
    }
    if (operation == VK_SUCCESS) {
        VkCommandBufferAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocateInfo.commandPool = pool;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = 1;
        operation = vkAllocateCommandBuffers(device_, &allocateInfo, &commandBuffer);
    }
    if (operation == VK_SUCCESS) {
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        operation = vkBeginCommandBuffer(commandBuffer, &beginInfo);
    }
    if (operation == VK_SUCCESS) {
        beginLabel(commandBuffer, name, {0.45F, 0.55F, 0.95F, 1.0F});
        VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
        region.dstOffset = descriptor->offset;
        region.size = imageDescriptorSize_;
        VkCopyBufferInfo2 copy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
        copy.srcBuffer = staging;
        copy.dstBuffer = resourceHeap_.buffer;
        copy.regionCount = 1;
        copy.pRegions = &region;
        vkCmdCopyBuffer2(commandBuffer, &copy);
        VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = resourceHeap_.buffer;
        barrier.offset = descriptor->offset;
        barrier.size = imageDescriptorSize_;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.bufferMemoryBarrierCount = 1;
        dependency.pBufferMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(commandBuffer, &dependency);
        endLabel(commandBuffer);
        operation = vkEndCommandBuffer(commandBuffer);
    }
    std::uint64_t timelineValue{};
    if (operation == VK_SUCCESS) {
        operation = submitGraphicsTimeline(commandBuffer, timelineValue);
    }
    if (operation == VK_SUCCESS) {
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &graphicsTimeline_;
        wait.pValues = &timelineValue;
        operation = vkWaitSemaphores(device_, &wait, UINT64_MAX);
    }
    if (pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, pool, nullptr);
    }
    if (staging != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator_, staging, stagingAllocation);
    }
    if (operation != VK_SUCCESS) {
        [[maybe_unused]] const bool retired = resourceArena_->retire(*descriptor, 0);
        resourceArena_->collect(0);
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("image descriptor upload", operation)});
    }
    return std::pair{*descriptor, static_cast<std::uint32_t>(descriptor->offset / resourceDescriptorStride_)};
}

std::expected<std::pair<HeapAllocation, std::uint32_t>, RendererError>
VulkanContext::uploadBufferDescriptor(VkBuffer buffer, VkDeviceSize size, std::string_view name) {
    auto descriptor =
        resourceArena_->allocatePersistent(resourceDescriptorStride_, bufferDescriptorAlignment_);
    if (!descriptor || descriptor->offset % resourceDescriptorStride_ != 0 ||
        descriptor->offset / resourceDescriptorStride_ > std::numeric_limits<std::uint32_t>::max()) {
        if (descriptor) {
            [[maybe_unused]] const bool retired = resourceArena_->retire(*descriptor, 0);
            resourceArena_->collect(0);
        }
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          descriptor ? "buffer descriptor cannot be heap-indexed"
                                     : "resource descriptor heap is exhausted: " + descriptor.error()});
    }

    VkBuffer staging{VK_NULL_HANDLE};
    VmaAllocation stagingAllocation{VK_NULL_HANDLE};
    VmaAllocationInfo mapped{};
    VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    stagingInfo.size = bufferDescriptorSize_;
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    VkResult operation =
        vmaCreateBuffer(allocator_, &stagingInfo, &allocationInfo, &staging, &stagingAllocation, &mapped);
    if (operation == VK_SUCCESS) {
        VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        addressInfo.buffer = buffer;
        VkDeviceAddressRangeEXT addressRange{vkGetBufferDeviceAddress(device_, &addressInfo), size};
        if (addressRange.address == 0) {
            operation = VK_ERROR_INITIALIZATION_FAILED;
        } else {
            VkResourceDescriptorInfoEXT resource{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
            resource.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            resource.data.pAddressRange = &addressRange;
            VkHostAddressRangeEXT output{mapped.pMappedData, static_cast<std::size_t>(bufferDescriptorSize_)};
            operation = vkWriteResourceDescriptorsEXT(device_, 1, &resource, &output);
        }
    }
    if (operation == VK_SUCCESS) {
        operation = vmaFlushAllocation(allocator_, stagingAllocation, 0, VK_WHOLE_SIZE);
    }

    VkCommandPool pool{VK_NULL_HANDLE};
    VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
    if (operation == VK_SUCCESS) {
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        poolInfo.queueFamilyIndex = graphicsFamily_;
        operation = vkCreateCommandPool(device_, &poolInfo, nullptr, &pool);
    }
    if (operation == VK_SUCCESS) {
        VkCommandBufferAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocateInfo.commandPool = pool;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = 1;
        operation = vkAllocateCommandBuffers(device_, &allocateInfo, &commandBuffer);
    }
    if (operation == VK_SUCCESS) {
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        operation = vkBeginCommandBuffer(commandBuffer, &beginInfo);
    }
    if (operation == VK_SUCCESS) {
        beginLabel(commandBuffer, name, {0.45F, 0.55F, 0.95F, 1.0F});
        VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
        region.dstOffset = descriptor->offset;
        region.size = bufferDescriptorSize_;
        VkCopyBufferInfo2 copy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
        copy.srcBuffer = staging;
        copy.dstBuffer = resourceHeap_.buffer;
        copy.regionCount = 1;
        copy.pRegions = &region;
        vkCmdCopyBuffer2(commandBuffer, &copy);
        VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = resourceHeap_.buffer;
        barrier.offset = descriptor->offset;
        barrier.size = bufferDescriptorSize_;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.bufferMemoryBarrierCount = 1;
        dependency.pBufferMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(commandBuffer, &dependency);
        endLabel(commandBuffer);
        operation = vkEndCommandBuffer(commandBuffer);
    }

    std::uint64_t timelineValue{};
    if (operation == VK_SUCCESS) {
        operation = submitGraphicsTimeline(commandBuffer, timelineValue);
    }
    if (operation == VK_SUCCESS) {
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &graphicsTimeline_;
        wait.pValues = &timelineValue;
        operation = vkWaitSemaphores(device_, &wait, UINT64_MAX);
    }
    if (pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, pool, nullptr);
    }
    if (staging != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator_, staging, stagingAllocation);
    }
    if (operation != VK_SUCCESS) {
        [[maybe_unused]] const bool retired = resourceArena_->retire(*descriptor, 0);
        resourceArena_->collect(0);
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("buffer descriptor upload", operation)});
    }
    return std::pair{*descriptor, static_cast<std::uint32_t>(descriptor->offset / resourceDescriptorStride_)};
}

std::expected<VulkanContext::GpuTexture, RendererError>
VulkanContext::uploadTexture(std::uint32_t width, std::uint32_t height, std::uint32_t mipLevels,
                             VkFormat format, VkComponentMapping components,
                             std::span<const TextureUploadMip> mips, std::string_view name) {
    if (width == 0 || height == 0 || mipLevels == 0 || mips.empty()) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "cooked texture has invalid dimensions or no resident mips"});
    }
    std::vector<bool> residentLevels(mipLevels, false);
    std::uint32_t residentBaseMip = mipLevels;
    for (const TextureUploadMip& mip : mips) {
        if (mip.level >= mipLevels || mip.extent.width == 0 || mip.extent.height == 0 || mip.bytes.empty() ||
            residentLevels[mip.level]) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "cooked texture mip metadata is invalid"});
        }
        residentLevels[mip.level] = true;
        residentBaseMip = std::min(residentBaseMip, mip.level);
    }
    if (!std::ranges::all_of(residentLevels.begin() + residentBaseMip, residentLevels.end(),
                             std::identity{})) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "initial texture residency must contain a contiguous mip tail"});
    }
    auto descriptor =
        resourceArena_->allocatePersistent(resourceDescriptorStride_, imageDescriptorAlignment_);
    if (!descriptor) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure,
                          "resource descriptor heap is exhausted by textures: " + descriptor.error()});
    }
    const auto releaseDescriptor = [&] {
        [[maybe_unused]] const bool retired = resourceArena_->retire(*descriptor, 0);
        resourceArena_->collect(0);
    };
    if (descriptor->offset % resourceDescriptorStride_ != 0 ||
        descriptor->offset / resourceDescriptorStride_ > std::numeric_limits<std::uint32_t>::max()) {
        releaseDescriptor();
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "texture descriptor allocation cannot be heap-indexed"});
    }

    GpuTexture texture;
    texture.descriptor = *descriptor;
    texture.descriptorIndex = static_cast<std::uint32_t>(descriptor->offset / resourceDescriptorStride_);
    texture.mipLevels = mipLevels;
    texture.residentBaseMip = residentBaseMip;
    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format;
    imageInfo.extent = {width, height, 1};
    imageInfo.mipLevels = texture.mipLevels;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const std::array textureQueueFamilies{graphicsFamily_, transferFamily_};
    if (graphicsFamily_ != transferFamily_) {
        imageInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
        imageInfo.queueFamilyIndexCount = static_cast<std::uint32_t>(textureQueueFamilies.size());
        imageInfo.pQueueFamilyIndices = textureQueueFamilies.data();
    } else {
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo imageAllocationInfo{};
    imageAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (const VkResult result = vmaCreateImage(allocator_, &imageInfo, &imageAllocationInfo, &texture.image,
                                               &texture.allocation, nullptr);
        result != VK_SUCCESS) {
        releaseDescriptor();
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             resultMessage("allocating embedded texture", result)});
    }
    const auto destroyTexture = [&] {
        if (texture.view != VK_NULL_HANDLE) {
            vkDestroyImageView(device_, texture.view, nullptr);
        }
        if (texture.image != VK_NULL_HANDLE) {
            vmaDestroyImage(allocator_, texture.image, texture.allocation);
        }
        releaseDescriptor();
    };

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = texture.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = imageInfo.format;
    viewInfo.components = components;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, residentBaseMip,
                                 texture.mipLevels - residentBaseMip, 0, 1};
    if (const VkResult result = vkCreateImageView(device_, &viewInfo, nullptr, &texture.view);
        result != VK_SUCCESS) {
        destroyTexture();
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             resultMessage("creating embedded texture view", result)});
    }
    nameObject(device_, VK_OBJECT_TYPE_IMAGE, texture.image, name);
    nameObject(device_, VK_OBJECT_TYPE_IMAGE_VIEW, texture.view, std::string{name} + " view");

    std::vector<std::byte> uploadBytes;
    std::vector<VkDeviceSize> uploadOffsets;
    uploadOffsets.reserve(mips.size());
    for (const TextureUploadMip& mip : mips) {
        if (mip.level >= mipLevels || mip.extent.width == 0 || mip.extent.height == 0 || mip.bytes.empty()) {
            destroyTexture();
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "cooked texture mip metadata is invalid"});
        }
        const VkDeviceSize offset = alignUp(uploadBytes.size(), 16);
        uploadBytes.resize(static_cast<std::size_t>(offset), std::byte{});
        uploadOffsets.push_back(offset);
        uploadBytes.insert(uploadBytes.end(), mip.bytes.begin(), mip.bytes.end());
    }
    const VkDeviceSize descriptorOffset = alignUp(uploadBytes.size(), imageDescriptorAlignment_);
    const VkDeviceSize uploadSize = descriptorOffset + imageDescriptorSize_;
    auto stagingReservation =
        reserveUploadStaging(uploadSize, std::max<VkDeviceSize>(16, imageDescriptorAlignment_));
    if (!stagingReservation) {
        destroyTexture();
        return std::unexpected(stagingReservation.error());
    }
    const VkDeviceSize stagingOffset = *stagingReservation;
    auto* stagingBytes = static_cast<std::byte*>(uploadStagingMapped_);
    std::memcpy(stagingBytes + stagingOffset, uploadBytes.data(), uploadBytes.size());
    VkImageDescriptorInfoEXT imageDescriptor{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    imageDescriptor.pView = &viewInfo;
    imageDescriptor.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkResourceDescriptorInfoEXT descriptorInfo{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    descriptorInfo.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    descriptorInfo.data.pImage = &imageDescriptor;
    VkHostAddressRangeEXT output{stagingBytes + stagingOffset + descriptorOffset,
                                 static_cast<std::size_t>(imageDescriptorSize_)};
    VkResult uploadResult = vkWriteResourceDescriptorsEXT(device_, 1, &descriptorInfo, &output);
    if (uploadResult == VK_SUCCESS) {
        uploadResult = vmaFlushAllocation(allocator_, uploadStagingAllocation_, stagingOffset, uploadSize);
    }

    VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
    if (uploadResult == VK_SUCCESS) {
        VkCommandBufferAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocateInfo.commandPool = uploadCommandPool_;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = 1;
        uploadResult = vkAllocateCommandBuffers(device_, &allocateInfo, &commandBuffer);
    }
    if (uploadResult == VK_SUCCESS) {
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        uploadResult = vkBeginCommandBuffer(commandBuffer, &beginInfo);
    }
    if (uploadResult == VK_SUCCESS) {
        beginLabel(commandBuffer, "Upload embedded texture", {0.75F, 0.45F, 0.15F, 1.0F});
        VkImageMemoryBarrier2 toTransfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        toTransfer.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        toTransfer.srcAccessMask = VK_ACCESS_2_NONE;
        toTransfer.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        toTransfer.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toTransfer.image = texture.image;
        toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, residentBaseMip,
                                       texture.mipLevels - residentBaseMip, 0, 1};
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &toTransfer;
        vkCmdPipelineBarrier2(commandBuffer, &dependency);

        std::vector<VkBufferImageCopy2> imageRegions(mips.size());
        for (std::size_t index = 0; index < mips.size(); ++index) {
            imageRegions[index].sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
            imageRegions[index].bufferOffset = stagingOffset + uploadOffsets[index];
            imageRegions[index].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mips[index].level, 0, 1};
            imageRegions[index].imageExtent = mips[index].extent;
        }
        VkCopyBufferToImageInfo2 imageCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
        imageCopy.srcBuffer = uploadStagingBuffer_;
        imageCopy.dstImage = texture.image;
        imageCopy.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        imageCopy.regionCount = static_cast<std::uint32_t>(imageRegions.size());
        imageCopy.pRegions = imageRegions.data();
        vkCmdCopyBufferToImage2(commandBuffer, &imageCopy);

        VkBufferCopy2 descriptorRegion{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
        descriptorRegion.srcOffset = stagingOffset + descriptorOffset;
        descriptorRegion.dstOffset = descriptor->offset;
        descriptorRegion.size = imageDescriptorSize_;
        VkCopyBufferInfo2 descriptorCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
        descriptorCopy.srcBuffer = uploadStagingBuffer_;
        descriptorCopy.dstBuffer = resourceHeap_.buffer;
        descriptorCopy.regionCount = 1;
        descriptorCopy.pRegions = &descriptorRegion;
        vkCmdCopyBuffer2(commandBuffer, &descriptorCopy);

        VkImageMemoryBarrier2 toSample = toTransfer;
        toSample.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        toSample.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        toSample.dstStageMask =
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        toSample.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        toSample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkBufferMemoryBarrier2 heapBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        heapBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        heapBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        heapBarrier.dstStageMask =
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        heapBarrier.dstAccessMask = VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT;
        heapBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        heapBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        heapBarrier.buffer = resourceHeap_.buffer;
        heapBarrier.offset = descriptor->offset;
        heapBarrier.size = imageDescriptorSize_;
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &toSample;
        dependency.bufferMemoryBarrierCount = 1;
        dependency.pBufferMemoryBarriers = &heapBarrier;
        vkCmdPipelineBarrier2(commandBuffer, &dependency);
        endLabel(commandBuffer);
        uploadResult = vkEndCommandBuffer(commandBuffer);
    }

    std::uint64_t timelineValue{};
    if (uploadResult == VK_SUCCESS) {
        uploadResult = submitGraphicsTimeline(commandBuffer, timelineValue);
    }
    if (uploadResult == VK_SUCCESS) {
        pendingUploadTimelineValue_ = timelineValue;
        pendingUploadTimeline_ = graphicsTimeline_;
    }
    if (uploadResult != VK_SUCCESS) {
        destroyTexture();
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("embedded texture upload", uploadResult)});
    }
    return texture;
}

std::expected<VulkanContext::GpuSampler, RendererError>
VulkanContext::uploadSampler(const assets::CookedSampler& sampler, std::string_view name) {
    auto descriptor = samplerArena_->allocatePersistent(samplerDescriptorSize_, samplerDescriptorAlignment_);
    if (!descriptor || descriptor->offset % samplerDescriptorSize_ != 0 ||
        descriptor->offset / samplerDescriptorSize_ > std::numeric_limits<std::uint32_t>::max()) {
        if (descriptor) {
            [[maybe_unused]] const bool retired = samplerArena_->retire(*descriptor, 0);
            samplerArena_->collect(0);
        }
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure,
                          descriptor ? "sampler descriptor cannot be heap-indexed"
                                     : "sampler descriptor heap is exhausted: " + descriptor.error()});
    }
    GpuSampler result{*descriptor, static_cast<std::uint32_t>(descriptor->offset / samplerDescriptorSize_)};
    VkSamplerCreateInfo createInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    createInfo.magFilter =
        sampler.magFilter == assets::CookedFilter::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    createInfo.minFilter =
        sampler.minFilter == assets::CookedFilter::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    createInfo.mipmapMode = sampler.mipmapMode == assets::CookedMipmapMode::Nearest
                                ? VK_SAMPLER_MIPMAP_MODE_NEAREST
                                : VK_SAMPLER_MIPMAP_MODE_LINEAR;
    const auto addressMode = [](assets::CookedAddressMode mode) {
        switch (mode) {
        case assets::CookedAddressMode::MirroredRepeat:
            return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case assets::CookedAddressMode::ClampToEdge:
            return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case assets::CookedAddressMode::Repeat:
            return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        }
        return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    };
    createInfo.addressModeU = addressMode(sampler.addressU);
    createInfo.addressModeV = addressMode(sampler.addressV);
    createInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physicalDevice_, &properties);
    createInfo.anisotropyEnable = VK_TRUE;
    createInfo.maxAnisotropy = std::min(8.0F, properties.limits.maxSamplerAnisotropy);
    createInfo.maxLod = VK_LOD_CLAMP_NONE;

    auto stagingReservation = reserveUploadStaging(samplerDescriptorSize_, samplerDescriptorAlignment_);
    if (!stagingReservation) {
        [[maybe_unused]] const bool retired = samplerArena_->retire(*descriptor, 0);
        samplerArena_->collect(0);
        return std::unexpected(stagingReservation.error());
    }
    const VkDeviceSize stagingOffset = *stagingReservation;
    VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
    VkResult operation = VK_SUCCESS;
    if (operation == VK_SUCCESS) {
        auto* stagingBytes = static_cast<std::byte*>(uploadStagingMapped_);
        VkHostAddressRangeEXT output{stagingBytes + stagingOffset,
                                     static_cast<std::size_t>(samplerDescriptorSize_)};
        operation = vkWriteSamplerDescriptorsEXT(device_, 1, &createInfo, &output);
    }
    if (operation == VK_SUCCESS) {
        operation =
            vmaFlushAllocation(allocator_, uploadStagingAllocation_, stagingOffset, samplerDescriptorSize_);
    }
    if (operation == VK_SUCCESS) {
        VkCommandBufferAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocateInfo.commandPool = uploadCommandPool_;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = 1;
        operation = vkAllocateCommandBuffers(device_, &allocateInfo, &commandBuffer);
    }
    if (operation == VK_SUCCESS) {
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        operation = vkBeginCommandBuffer(commandBuffer, &beginInfo);
    }
    if (operation == VK_SUCCESS) {
        beginLabel(commandBuffer, name, {0.35F, 0.75F, 0.45F, 1.0F});
        VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
        region.srcOffset = stagingOffset;
        region.dstOffset = descriptor->offset;
        region.size = samplerDescriptorSize_;
        VkCopyBufferInfo2 copy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
        copy.srcBuffer = uploadStagingBuffer_;
        copy.dstBuffer = samplerHeap_.buffer;
        copy.regionCount = 1;
        copy.pRegions = &region;
        vkCmdCopyBuffer2(commandBuffer, &copy);
        VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask =
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SAMPLER_HEAP_READ_BIT_EXT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = samplerHeap_.buffer;
        barrier.offset = descriptor->offset;
        barrier.size = samplerDescriptorSize_;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.bufferMemoryBarrierCount = 1;
        dependency.pBufferMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(commandBuffer, &dependency);
        endLabel(commandBuffer);
        operation = vkEndCommandBuffer(commandBuffer);
    }
    std::uint64_t timelineValue{};
    if (operation == VK_SUCCESS) {
        operation = submitGraphicsTimeline(commandBuffer, timelineValue);
    }
    if (operation == VK_SUCCESS) {
        pendingUploadTimelineValue_ = timelineValue;
        pendingUploadTimeline_ = graphicsTimeline_;
    }
    if (operation != VK_SUCCESS) {
        [[maybe_unused]] const bool retired = samplerArena_->retire(*descriptor, 0);
        samplerArena_->collect(0);
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("sampler heap upload", operation)});
    }
    return result;
}

std::expected<PreparedSceneUpload, RendererError>
VulkanContext::prepareSceneCache(const std::filesystem::path& path, std::stop_token stop,
                                 bool includeOptionalTexturePages) const {
    auto cache = assets::inspect(path);
    if (!cache) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "unable to inspect scene cache: " + cache.error()});
    }
    PreparedSceneUpload prepared;
    prepared.path = path;
    prepared.cache = std::move(*cache);
    std::vector<const assets::CacheChunk*> pages;
    for (const assets::CacheChunk& page : prepared.cache.chunks) {
        if (page.type == assets::ChunkType::Meshes || page.type == assets::ChunkType::RayTracing ||
            page.type == assets::ChunkType::Textures) {
            const bool optionalTexturePage =
                page.type == assets::ChunkType::Textures &&
                (page.flags & static_cast<std::uint32_t>(assets::PageFlags::Optional)) != 0;
            if (!includeOptionalTexturePages && optionalTexturePage) {
                continue;
            }
            pages.push_back(&page);
        }
    }
    auto reader = assets::PageReader::open(path, prepared.cache, config_.streaming.workerThreads);
    if (!reader) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "unable to open scene page reader: " + reader.error()});
    }
    std::vector<std::future<std::expected<assets::PageReadResult, std::string>>> futures;
    futures.reserve(pages.size());
    for (const assets::CacheChunk* page : pages) {
        futures.push_back(reader->request(page->pageId));
    }
    std::vector<assets::PageReadResult> loadedPages;
    loadedPages.reserve(pages.size());
    for (std::size_t pageIndex = 0; pageIndex < pages.size(); ++pageIndex) {
        if (stop.stop_requested()) {
            reader->cancel();
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "scene preparation was cancelled"});
        }
        auto loaded = futures[pageIndex].get();
        if (!loaded) {
            reader->cancel();
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "unable to read scene page " +
                                                                   std::to_string(pages[pageIndex]->pageId) +
                                                                   ": " + loaded.error()});
        }
        prepared.pagesRead += 1;
        prepared.storedBytesRead += loaded->page.size;
        prepared.ioMilliseconds += loaded->ioMilliseconds;
        prepared.decodeMilliseconds += loaded->decodeMilliseconds;
        loadedPages.push_back(std::move(*loaded));
    }
    const auto assemble =
        [&](assets::ChunkType type, std::uint64_t assetId,
            std::string_view label) -> std::expected<std::vector<std::byte>, RendererError> {
        std::vector<const assets::PageReadResult*> matching;
        for (const assets::PageReadResult& page : loadedPages) {
            if (page.page.type == type && page.page.assetId == assetId) {
                matching.push_back(&page);
            }
        }
        std::ranges::sort(matching, [](const auto* left, const auto* right) {
            return left->page.logicalOffset < right->page.logicalOffset;
        });
        std::uint64_t size{};
        for (const assets::PageReadResult* page : matching) {
            if (page->page.logicalOffset != size ||
                page->bytes.size() > std::numeric_limits<std::uint64_t>::max() - size) {
                return std::unexpected(
                    RendererError{RendererErrorCode::AssetFailure,
                                  std::string{label} + " contain a gap, overlap, or size overflow"});
            }
            size += page->bytes.size();
        }
        if (matching.empty() || size > std::numeric_limits<std::size_t>::max()) {
            return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                 std::string{label} + " are missing or too large"});
        }
        std::vector<std::byte> bytes(static_cast<std::size_t>(size));
        for (const assets::PageReadResult* page : matching) {
            std::memcpy(bytes.data() + page->page.logicalOffset, page->bytes.data(), page->bytes.size());
        }
        return bytes;
    };
    auto meshes = assemble(assets::ChunkType::Meshes, 0, "scene geometry pages");
    if (!meshes) {
        return std::unexpected(std::move(meshes.error()));
    }
    prepared.meshBytes = std::move(*meshes);
    auto rayTracing = assemble(assets::ChunkType::RayTracing, 0, "ray-tracing geometry pages");
    if (!rayTracing) {
        return std::unexpected(std::move(rayTracing.error()));
    }
    prepared.rayTracingBytes = std::move(*rayTracing);

    const bool hasTextureMetadata = std::ranges::any_of(loadedPages, [](const assets::PageReadResult& page) {
        return page.page.type == assets::ChunkType::Textures && page.page.assetId == 0;
    });
    if (!hasTextureMetadata) {
        return prepared;
    }
    auto metadata = assemble(assets::ChunkType::Textures, 0, "texture metadata pages");
    if (!metadata) {
        return std::unexpected(std::move(metadata.error()));
    }
    prepared.textureMetadata = std::move(*metadata);
    if (prepared.textureMetadata.size() < sizeof(assets::CookedTextureHeader)) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "texture metadata is truncated"});
    }
    assets::CookedTextureHeader textureHeader;
    std::memcpy(&textureHeader, prepared.textureMetadata.data(), sizeof(textureHeader));
    if (textureHeader.magic != assets::kTextureChunkMagic ||
        textureHeader.version != assets::kCookedTextureVersion ||
        textureHeader.mipOffset > prepared.textureMetadata.size() ||
        textureHeader.mipCount >
            (prepared.textureMetadata.size() - textureHeader.mipOffset) / sizeof(assets::CookedTextureMip)) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "texture metadata has an invalid mip table"});
    }
    std::vector<assets::CookedTextureMip> mips(static_cast<std::size_t>(textureHeader.mipCount));
    std::memcpy(mips.data(), prepared.textureMetadata.data() + textureHeader.mipOffset,
                mips.size() * sizeof(assets::CookedTextureMip));
    for (const assets::CookedTextureMip& mip : mips) {
        const bool pageWasLoaded = std::ranges::any_of(loadedPages, [&](const assets::PageReadResult& page) {
            return page.page.type == assets::ChunkType::Textures && page.page.assetId == mip.assetId;
        });
        if (!pageWasLoaded) {
            continue;
        }
        auto loaded = assemble(assets::ChunkType::Textures, mip.assetId, "texture mip pages");
        if (!loaded || loaded->size() != mip.bytes) {
            return std::unexpected(RendererError{
                RendererErrorCode::AssetFailure,
                "unable to assemble texture mip pages: " +
                    (loaded ? std::string{"decoded size does not match metadata"} : loaded.error().message)});
        }
        if (!prepared.texturePages.emplace(mip.assetId, std::move(*loaded)).second) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "texture mip asset IDs are not unique"});
        }
    }
    return prepared;
}

std::expected<PreparedTextureDetails, RendererError>
VulkanContext::prepareSceneTextureDetails(const std::filesystem::path& path, std::stop_token stop) const {
    auto cache = assets::inspect(path);
    if (!cache) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "unable to inspect texture-detail pages: " + cache.error()});
    }
    std::vector<const assets::CacheChunk*> pages;
    for (const assets::CacheChunk& page : cache->chunks) {
        const bool metadata = page.type == assets::ChunkType::Textures && page.assetId == 0;
        const bool optional = page.type == assets::ChunkType::Textures &&
                              (page.flags & static_cast<std::uint32_t>(assets::PageFlags::Optional)) != 0;
        if (metadata || optional) {
            pages.push_back(&page);
        }
    }
    std::ranges::sort(pages, [](const assets::CacheChunk* left, const assets::CacheChunk* right) {
        if ((left->assetId == 0) != (right->assetId == 0)) {
            return left->assetId == 0;
        }
        if (left->priority != right->priority) {
            return left->priority > right->priority;
        }
        return left->pageId < right->pageId;
    });
    PreparedTextureDetails details;
    details.path = path;
    if (pages.empty()) {
        return details;
    }
    auto reader = assets::PageReader::open(path, *cache, config_.streaming.workerThreads);
    if (!reader) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "unable to open texture-detail page reader: " + reader.error()});
    }
    std::vector<std::future<std::expected<assets::PageReadResult, std::string>>> futures;
    futures.reserve(pages.size());
    for (const assets::CacheChunk* page : pages) {
        futures.push_back(reader->request(page->pageId));
    }
    std::vector<assets::PageReadResult> loadedPages;
    loadedPages.reserve(pages.size());
    for (std::size_t index = 0; index < pages.size(); ++index) {
        if (stop.stop_requested()) {
            reader->cancel();
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "texture streaming was cancelled"});
        }
        auto loaded = futures[index].get();
        if (!loaded) {
            if (pages[index]->assetId == 0) {
                return std::unexpected(
                    RendererError{RendererErrorCode::AssetFailure,
                                  "unable to read texture metadata page: " + loaded.error()});
            }
            // Optional detail corruption is isolated to that texture asset. Other
            // detail pages and the already-playable mip tail remain valid.
            continue;
        }
        if (loaded->page.assetId != 0) {
            details.pagesRead += 1;
            details.storedBytesRead += loaded->page.size;
        }
        details.ioMilliseconds += loaded->ioMilliseconds;
        details.decodeMilliseconds += loaded->decodeMilliseconds;
        loadedPages.push_back(std::move(*loaded));
    }
    const auto assemble = [&](std::uint64_t assetId) -> std::optional<std::vector<std::byte>> {
        std::vector<const assets::PageReadResult*> matching;
        for (const assets::PageReadResult& page : loadedPages) {
            if (page.page.type == assets::ChunkType::Textures && page.page.assetId == assetId) {
                matching.push_back(&page);
            }
        }
        std::ranges::sort(matching, [](const auto* left, const auto* right) {
            return left->page.logicalOffset < right->page.logicalOffset;
        });
        if (matching.empty()) {
            return std::nullopt;
        }
        std::uint64_t size{};
        for (const assets::PageReadResult* page : matching) {
            if (page->page.logicalOffset != size ||
                page->bytes.size() > std::numeric_limits<std::uint64_t>::max() - size) {
                return std::nullopt;
            }
            size += page->bytes.size();
        }
        if (size > std::numeric_limits<std::size_t>::max()) {
            return std::nullopt;
        }
        std::vector<std::byte> bytes(static_cast<std::size_t>(size));
        for (const assets::PageReadResult* page : matching) {
            std::memcpy(bytes.data() + page->page.logicalOffset, page->bytes.data(), page->bytes.size());
        }
        return bytes;
    };
    auto metadata = assemble(0);
    if (!metadata || metadata->size() < sizeof(assets::CookedTextureHeader)) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "texture-detail metadata is missing or truncated"});
    }
    details.textureMetadata = std::move(*metadata);
    assets::CookedTextureHeader header;
    std::memcpy(&header, details.textureMetadata.data(), sizeof(header));
    if (header.magic != assets::kTextureChunkMagic || header.version != assets::kCookedTextureVersion ||
        header.mipOffset > details.textureMetadata.size() ||
        header.mipCount >
            (details.textureMetadata.size() - header.mipOffset) / sizeof(assets::CookedTextureMip)) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "texture-detail metadata has an invalid mip table"});
    }
    std::vector<assets::CookedTextureMip> mips(static_cast<std::size_t>(header.mipCount));
    std::memcpy(mips.data(), details.textureMetadata.data() + header.mipOffset,
                mips.size() * sizeof(assets::CookedTextureMip));
    for (const assets::CookedTextureMip& mip : mips) {
        if ((mip.flags & static_cast<std::uint32_t>(assets::PageFlags::Optional)) == 0) {
            continue;
        }
        auto payload = assemble(mip.assetId);
        if (payload && payload->size() == mip.bytes) {
            details.texturePages.emplace(mip.assetId, std::move(*payload));
        }
    }
    return details;
}

std::expected<SceneBinding, RendererError> VulkanContext::uploadSceneCache(const std::filesystem::path& path,
                                                                           std::stop_token stop) {
    auto prepared = prepareSceneCache(path, stop);
    if (!prepared) {
        return std::unexpected(std::move(prepared.error()));
    }
    return uploadSceneCache(std::move(*prepared), stop);
}

std::expected<SceneBinding, RendererError> VulkanContext::uploadSceneCache(PreparedSceneUpload prepared,
                                                                           std::stop_token stop) {
    std::unique_lock streamingUploadLock(streamingUploadMutex_);
    const std::filesystem::path& path = prepared.path;
    const assets::CacheFile* cache = &prepared.cache;
    if (device_ == VK_NULL_HANDLE || allocator_ == VK_NULL_HANDLE || !resourceArena_) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "renderer is not ready for scene uploads"});
    }
    if (stop.stop_requested()) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure, "scene upload was cancelled"});
    }

    if (prepared.meshBytes.size() < sizeof(assets::CookedMeshHeader) ||
        prepared.meshBytes.size() > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "decoded scene geometry size is invalid"});
    }
    std::vector<std::byte> bytes = std::move(prepared.meshBytes);

    assets::CookedMeshHeader header;
    std::memcpy(&header, bytes.data(), sizeof(header));
    const auto rangeFits = [&](std::uint64_t offset, std::uint64_t count, std::uint64_t stride) {
        return offset <= bytes.size() && stride != 0 && count <= (bytes.size() - offset) / stride;
    };
    if (header.magic != assets::kMeshChunkMagic || header.version != assets::kCookedMeshVersion ||
        header.headerSize != sizeof(header) || header.vertexStride != sizeof(assets::PackedVertex) ||
        !rangeFits(header.primitiveOffset, header.primitiveCount, sizeof(assets::CookedPrimitive)) ||
        !rangeFits(header.lodOffset, header.lodCount, sizeof(assets::CookedLod)) ||
        !rangeFits(header.vertexOffset, header.vertexCount, sizeof(assets::PackedVertex)) ||
        !rangeFits(header.indexOffset, header.indexCount, sizeof(std::uint32_t)) ||
        !rangeFits(header.meshletOffset, header.meshletCount, sizeof(assets::CookedMeshlet)) ||
        !rangeFits(header.meshletVertexOffset, header.meshletVertexCount, sizeof(std::uint32_t)) ||
        !rangeFits(header.meshletTriangleOffset, header.meshletTriangleByteCount, sizeof(std::uint8_t)) ||
        !rangeFits(header.materialOffset, header.materialCount, sizeof(assets::CookedMaterial)) ||
        !rangeFits(header.instanceOffset, header.instanceCount, sizeof(assets::CookedInstance)) ||
        !rangeFits(header.drawOffset, header.drawCount, sizeof(assets::CookedDraw)) ||
        !rangeFits(header.impostorOffset, header.impostorCount, sizeof(assets::CookedImpostor)) ||
        header.drawCount > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "scene mesh chunk has an invalid version or range table"});
    }

    if (prepared.rayTracingBytes.size() < sizeof(assets::CookedRayTracingHeader)) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "ray-tracing geometry metadata is truncated"});
    }
    std::vector<std::byte> rayTracingPages = std::move(prepared.rayTracingBytes);
    assets::CookedRayTracingHeader rayTracingHeader;
    std::memcpy(&rayTracingHeader, rayTracingPages.data(), sizeof(rayTracingHeader));
    const auto rayTracingRangeFits = [&](std::uint64_t offset, std::uint64_t count, std::uint64_t stride) {
        return offset <= rayTracingPages.size() && stride != 0 &&
               count <= (rayTracingPages.size() - offset) / stride;
    };
    if (rayTracingHeader.magic != assets::kRayTracingChunkMagic ||
        rayTracingHeader.version != assets::kCookedRayTracingVersion ||
        rayTracingHeader.headerSize != sizeof(rayTracingHeader) ||
        rayTracingHeader.primitiveCount != header.primitiveCount ||
        !rayTracingRangeFits(rayTracingHeader.primitiveOffset, rayTracingHeader.primitiveCount,
                             sizeof(assets::CookedRayTracingPrimitive)) ||
        !rayTracingRangeFits(rayTracingHeader.positionOffset, rayTracingHeader.positionCount,
                             3U * sizeof(float)) ||
        !rayTracingRangeFits(rayTracingHeader.indexOffset, rayTracingHeader.indexCount,
                             sizeof(std::uint32_t))) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "ray-tracing geometry has an invalid version or range table"});
    }

    GpuScene scene;
    const auto destroySceneTextures = [&] {
        for (GpuTexture& texture : scene.textures) {
            if (texture.view != VK_NULL_HANDLE) {
                vkDestroyImageView(device_, texture.view, nullptr);
            }
            if (texture.image != VK_NULL_HANDLE) {
                vmaDestroyImage(allocator_, texture.image, texture.allocation);
            }
            [[maybe_unused]] const bool retired = resourceArena_->retire(texture.descriptor, 0);
        }
        resourceArena_->collect(0);
        scene.textures.clear();
        for (GpuSampler& sampler : scene.samplers) {
            [[maybe_unused]] const bool retired = samplerArena_->retire(sampler.descriptor, 0);
        }
        samplerArena_->collect(0);
        scene.samplers.clear();
    };

    constexpr std::size_t kTextureSemanticCount =
        static_cast<std::size_t>(assets::CookedTextureSemantic::ScalarA) + 1U;
    const auto semanticForSlot = [](std::size_t slot) {
        if (slot == static_cast<std::size_t>(assets::CookedTextureSlot::BaseColor) ||
            slot == static_cast<std::size_t>(assets::CookedTextureSlot::Emissive) ||
            slot == static_cast<std::size_t>(assets::CookedTextureSlot::SpecularColor)) {
            return assets::CookedTextureSemantic::Srgb;
        }
        if (slot == static_cast<std::size_t>(assets::CookedTextureSlot::Normal) ||
            slot == static_cast<std::size_t>(assets::CookedTextureSlot::ClearcoatNormal)) {
            return assets::CookedTextureSemantic::Normal;
        }
        if (slot == static_cast<std::size_t>(assets::CookedTextureSlot::Occlusion) ||
            slot == static_cast<std::size_t>(assets::CookedTextureSlot::Clearcoat) ||
            slot == static_cast<std::size_t>(assets::CookedTextureSlot::Transmission)) {
            return assets::CookedTextureSemantic::ScalarR;
        }
        if (slot == static_cast<std::size_t>(assets::CookedTextureSlot::ClearcoatRoughness) ||
            slot == static_cast<std::size_t>(assets::CookedTextureSlot::Thickness)) {
            return assets::CookedTextureSemantic::ScalarG;
        }
        if (slot == static_cast<std::size_t>(assets::CookedTextureSlot::Specular)) {
            return assets::CookedTextureSemantic::ScalarA;
        }
        return assets::CookedTextureSemantic::Linear;
    };
    std::vector<std::array<std::uint32_t, kTextureSemanticCount>> textureDescriptorIndices;
    std::vector<std::uint32_t> textureSamplerIndices;
    const bool hasTextureMetadata = std::ranges::any_of(cache->chunks, [](const assets::CacheChunk& page) {
        return page.type == assets::ChunkType::Textures && page.assetId == 0;
    });
    if (hasTextureMetadata) {
        if (prepared.textureMetadata.size() < sizeof(assets::CookedTextureHeader)) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "scene texture metadata is truncated"});
        }
        std::vector<std::byte> textureBytes = std::move(prepared.textureMetadata);
        assets::CookedTextureHeader textureHeader;
        std::memcpy(&textureHeader, textureBytes.data(), sizeof(textureHeader));
        const auto textureRangeFits = [&](std::uint64_t offset, std::uint64_t count, std::uint64_t stride) {
            return offset <= textureBytes.size() && stride != 0 &&
                   count <= (textureBytes.size() - offset) / stride;
        };
        if (textureHeader.magic != assets::kTextureChunkMagic ||
            textureHeader.version != assets::kCookedTextureVersion ||
            textureHeader.headerSize != sizeof(textureHeader) ||
            !textureRangeFits(textureHeader.variantOffset, textureHeader.variantCount,
                              sizeof(assets::CookedTextureVariant)) ||
            !textureRangeFits(textureHeader.textureOffset, textureHeader.textureCount,
                              sizeof(assets::CookedTexture)) ||
            !textureRangeFits(textureHeader.samplerOffset, textureHeader.samplerCount,
                              sizeof(assets::CookedSampler)) ||
            !textureRangeFits(textureHeader.mipOffset, textureHeader.mipCount,
                              sizeof(assets::CookedTextureMip))) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure,
                              "scene texture chunk has an invalid version or range table"});
        }

        std::vector<assets::CookedTextureVariant> variants(
            static_cast<std::size_t>(textureHeader.variantCount));
        std::memcpy(variants.data(), textureBytes.data() + textureHeader.variantOffset,
                    variants.size() * sizeof(assets::CookedTextureVariant));
        std::vector<assets::CookedTextureMip> cookedMips(static_cast<std::size_t>(textureHeader.mipCount));
        std::memcpy(cookedMips.data(), textureBytes.data() + textureHeader.mipOffset,
                    cookedMips.size() * sizeof(assets::CookedTextureMip));
        std::uint32_t imageCount{};
        for (const assets::CookedTextureVariant& variant : variants) {
            if (variant.sourceImageIndex != assets::kInvalidIndex) {
                imageCount = std::max(imageCount, variant.sourceImageIndex + 1U);
            }
        }
        std::array<std::uint32_t, kTextureSemanticCount> missingDescriptors{};
        missingDescriptors.fill(assets::kInvalidIndex);
        std::vector<std::array<std::uint32_t, kTextureSemanticCount>> imageDescriptorIndices(
            imageCount, missingDescriptors);
        textureDescriptorIndices.resize(static_cast<std::size_t>(textureHeader.textureCount),
                                        missingDescriptors);
        textureSamplerIndices.resize(static_cast<std::size_t>(textureHeader.textureCount), 0U);
        std::vector<assets::CookedTexture> cookedTextures(
            static_cast<std::size_t>(textureHeader.textureCount));
        for (std::uint64_t textureIndex = 0; textureIndex < textureHeader.textureCount; ++textureIndex) {
            std::memcpy(&cookedTextures[static_cast<std::size_t>(textureIndex)],
                        textureBytes.data() + textureHeader.textureOffset +
                            textureIndex * sizeof(assets::CookedTexture),
                        sizeof(assets::CookedTexture));
        }

        std::vector<std::uint32_t> samplerIndices(static_cast<std::size_t>(textureHeader.samplerCount), 0U);
        for (std::uint64_t samplerIndex = 0; samplerIndex < textureHeader.samplerCount; ++samplerIndex) {
            if (stop.stop_requested()) {
                destroySceneTextures();
                return std::unexpected(
                    RendererError{RendererErrorCode::AssetFailure, "scene upload was cancelled"});
            }
            assets::CookedSampler sampler;
            std::memcpy(&sampler,
                        textureBytes.data() + textureHeader.samplerOffset +
                            samplerIndex * sizeof(assets::CookedSampler),
                        sizeof(sampler));
            auto uploaded =
                uploadSampler(sampler, path.filename().string() + " sampler " + std::to_string(samplerIndex));
            if (!uploaded) {
                destroySceneTextures();
                return std::unexpected(std::move(uploaded.error()));
            }
            samplerIndices[static_cast<std::size_t>(samplerIndex)] = uploaded->descriptorIndex;
            scene.samplers.push_back(*uploaded);
        }

        for (std::uint64_t materialIndex = 0; materialIndex < header.materialCount; ++materialIndex) {
            assets::CookedMaterial material;
            const std::size_t materialOffset = static_cast<std::size_t>(header.materialOffset) +
                                               static_cast<std::size_t>(materialIndex) * sizeof(material);
            std::memcpy(&material, bytes.data() + materialOffset, sizeof(material));
            for (std::size_t slot = 0; slot < material.textures.size(); ++slot) {
                const assets::CookedTextureBinding& binding = material.textures[slot];
                if (binding.texCoordIndex > 1) {
                    destroySceneTextures();
                    return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                         "material texture requests unsupported TEXCOORD_" +
                                                             std::to_string(binding.texCoordIndex)});
                }
            }
        }

        std::vector<std::span<const std::byte>> mipPayloads(cookedMips.size());
        for (std::size_t mipIndex = 0; mipIndex < cookedMips.size(); ++mipIndex) {
            if (stop.stop_requested()) {
                destroySceneTextures();
                return std::unexpected(
                    RendererError{RendererErrorCode::AssetFailure, "scene upload was cancelled"});
            }
            auto loaded = prepared.texturePages.find(cookedMips[mipIndex].assetId);
            if (loaded == prepared.texturePages.end()) {
                continue;
            }
            if (loaded->second.size() != cookedMips[mipIndex].bytes) {
                destroySceneTextures();
                return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                     "prepared texture mip page has an invalid size"});
            }
            mipPayloads[mipIndex] = loaded->second;
        }

        for (std::size_t variantIndex = 0; variantIndex < variants.size(); ++variantIndex) {
            const assets::CookedTextureVariant& variant = variants[variantIndex];
            if (variant.sourceImageIndex >= imageDescriptorIndices.size() ||
                static_cast<std::size_t>(variant.semantic) >= kTextureSemanticCount ||
                variant.firstMip > cookedMips.size() ||
                variant.mipCount > cookedMips.size() - variant.firstMip || variant.mipCount == 0) {
                destroySceneTextures();
                return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                     "texture variant has an invalid mip range"});
            }
            std::vector<TextureUploadMip> uploadMips;
            uploadMips.reserve(variant.mipCount);
            for (std::uint32_t localMip = 0; localMip < variant.mipCount; ++localMip) {
                const std::size_t mipIndex = static_cast<std::size_t>(variant.firstMip) + localMip;
                if (mipPayloads[mipIndex].empty()) {
                    continue;
                }
                uploadMips.push_back(TextureUploadMip{
                    .level = cookedMips[mipIndex].level,
                    .extent = {cookedMips[mipIndex].width, cookedMips[mipIndex].height, 1},
                    .bytes = mipPayloads[mipIndex],
                });
            }
            VkFormat format = VK_FORMAT_UNDEFINED;
            VkComponentMapping components{};
            switch (variant.format) {
            case assets::CookedGpuFormat::Bc4Unorm:
                format = VK_FORMAT_BC4_UNORM_BLOCK;
                components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                              VK_COMPONENT_SWIZZLE_R};
                break;
            case assets::CookedGpuFormat::Bc5Unorm:
                format = VK_FORMAT_BC5_UNORM_BLOCK;
                break;
            case assets::CookedGpuFormat::Bc7Unorm:
                format = VK_FORMAT_BC7_UNORM_BLOCK;
                break;
            case assets::CookedGpuFormat::Bc7Srgb:
                format = VK_FORMAT_BC7_SRGB_BLOCK;
                break;
            }
            auto uploaded =
                uploadTexture(variant.width, variant.height, variant.mipCount, format, components, uploadMips,
                              path.filename().string() + " texture variant " + std::to_string(variantIndex));
            if (!uploaded) {
                destroySceneTextures();
                return std::unexpected(std::move(uploaded.error()));
            }
            imageDescriptorIndices[variant.sourceImageIndex][static_cast<std::size_t>(variant.semantic)] =
                uploaded->descriptorIndex;
            scene.textures.push_back(std::move(*uploaded));
        }

        for (std::size_t textureIndex = 0; textureIndex < cookedTextures.size(); ++textureIndex) {
            const assets::CookedTexture& texture = cookedTextures[textureIndex];
            if (texture.samplerIndex < samplerIndices.size()) {
                textureSamplerIndices[textureIndex] = samplerIndices[texture.samplerIndex];
            }
            if (texture.imageIndex >= imageDescriptorIndices.size()) {
                continue;
            }
            for (std::size_t semanticIndex = 0; semanticIndex < kTextureSemanticCount; ++semanticIndex) {
                textureDescriptorIndices[textureIndex][semanticIndex] =
                    imageDescriptorIndices[texture.imageIndex][semanticIndex];
            }
        }
    }

    for (std::uint64_t materialIndex = 0; materialIndex < header.materialCount; ++materialIndex) {
        assets::CookedMaterial material;
        const std::size_t materialOffset = static_cast<std::size_t>(header.materialOffset) +
                                           static_cast<std::size_t>(materialIndex) * sizeof(material);
        std::memcpy(&material, bytes.data() + materialOffset, sizeof(material));
        for (std::size_t slot = 0; slot < material.textures.size(); ++slot) {
            assets::CookedTextureBinding& binding = material.textures[slot];
            if (binding.textureIndex != assets::kInvalidIndex) {
                const std::uint32_t sourceTexture = binding.textureIndex;
                const std::size_t semanticIndex = static_cast<std::size_t>(semanticForSlot(slot));
                binding.textureIndex = sourceTexture < textureDescriptorIndices.size()
                                           ? textureDescriptorIndices[sourceTexture][semanticIndex]
                                           : assets::kInvalidIndex;
                binding.samplerIndex =
                    sourceTexture < textureSamplerIndices.size() ? textureSamplerIndices[sourceTexture] : 0U;
            }
        }
        std::memcpy(bytes.data() + materialOffset, &material, sizeof(material));
    }

    std::uint64_t deviceLocalUsage{};
    std::uint64_t deviceLocalBudget{};
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(allocator_, budgets.data());
    for (std::uint32_t heap = 0; heap < memoryProperties_.memoryHeapCount; ++heap) {
        if ((memoryProperties_.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            deviceLocalUsage += budgets[heap].usage;
            deviceLocalBudget += budgets[heap].budget;
        }
    }
    if (deviceLocalBudget != 0) {
        const long double projected = static_cast<long double>(deviceLocalUsage) + bytes.size();
        const long double limit = static_cast<long double>(deviceLocalBudget) * 0.75L;
        if (projected > limit) {
            destroySceneTextures();
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure,
                              "scene upload would exceed 75% of the reported device-local memory budget"});
        }
    }

    auto descriptor =
        resourceArena_->allocatePersistent(resourceDescriptorStride_, bufferDescriptorAlignment_);
    if (!descriptor) {
        destroySceneTextures();
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "resource descriptor heap is exhausted: " + descriptor.error()});
    }
    auto releaseDescriptor = [&] {
        if (descriptor) {
            [[maybe_unused]] const bool retired = resourceArena_->retire(*descriptor, 0);
            resourceArena_->collect(0);
        }
        destroySceneTextures();
    };
    if (resourceDescriptorStride_ == 0 || descriptor->offset % resourceDescriptorStride_ != 0 ||
        descriptor->offset / resourceDescriptorStride_ > std::numeric_limits<std::uint32_t>::max()) {
        releaseDescriptor();
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "resource descriptor allocation cannot be heap-indexed"});
    }

    scene.descriptor = *descriptor;
    scene.descriptorIndex = static_cast<std::uint32_t>(descriptor->offset / resourceDescriptorStride_);
    scene.meshletCount = static_cast<std::uint32_t>(header.drawCount);
    scene.instanceCount = static_cast<std::uint32_t>(header.instanceCount);
    scene.impostorCount = static_cast<std::uint32_t>(header.impostorCount);
    spdlog::info("Scene geometry: {} instances, {} meshlets, {} static draws, {:.1f} MiB",
                 header.instanceCount, header.meshletCount, header.drawCount,
                 static_cast<double>(bytes.size()) / (1024.0 * 1024.0));
    const SceneCameraFit cameraFit = measureScene(bytes, header);
    scene.center = cameraFit.center;
    scene.halfExtent = cameraFit.halfExtent;
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = bytes.size();
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                       VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (const VkResult result = vmaCreateBuffer(allocator_, &bufferInfo, &allocationInfo, &scene.buffer,
                                                &scene.allocation, nullptr);
        result != VK_SUCCESS) {
        releaseDescriptor();
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "unable to allocate the device-local scene buffer (VkResult " +
                                                 std::to_string(result) + ")"});
    }
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, scene.buffer, "Scene cache: " + path.filename().string());

    const VkDeviceSize descriptorStagingOffset = alignUp(bytes.size(), bufferDescriptorAlignment_);
    VkBuffer stagingBuffer{VK_NULL_HANDLE};
    VmaAllocation stagingAllocation{VK_NULL_HANDLE};
    VmaAllocationInfo stagingAllocationDetails{};
    VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    stagingInfo.size = descriptorStagingOffset + bufferDescriptorSize_;
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo stagingAllocationInfo{};
    stagingAllocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    stagingAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    if (const VkResult result =
            vmaCreateBuffer(allocator_, &stagingInfo, &stagingAllocationInfo, &stagingBuffer,
                            &stagingAllocation, &stagingAllocationDetails);
        result != VK_SUCCESS) {
        vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
        releaseDescriptor();
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "unable to allocate scene upload staging memory"});
    }
    std::memcpy(stagingAllocationDetails.pMappedData, bytes.data(), bytes.size());

    VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addressInfo.buffer = scene.buffer;
    VkDeviceAddressRangeEXT addressRange{vkGetBufferDeviceAddress(device_, &addressInfo), bytes.size()};
    VkResourceDescriptorInfoEXT resource{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    resource.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    resource.data.pAddressRange = &addressRange;
    auto* stagingBytes = static_cast<std::byte*>(stagingAllocationDetails.pMappedData);
    VkHostAddressRangeEXT descriptorOutput{stagingBytes + descriptorStagingOffset,
                                           static_cast<std::size_t>(bufferDescriptorSize_)};
    if (addressRange.address == 0 ||
        vkWriteResourceDescriptorsEXT(device_, 1, &resource, &descriptorOutput) != VK_SUCCESS ||
        vmaFlushAllocation(allocator_, stagingAllocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS) {
        vmaDestroyBuffer(allocator_, stagingBuffer, stagingAllocation);
        vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
        releaseDescriptor();
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "unable to encode or flush the scene descriptor"});
    }

    VkCommandPool uploadPool{VK_NULL_HANDLE};
    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = graphicsFamily_;
    VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
    if (vkCreateCommandPool(device_, &poolInfo, nullptr, &uploadPool) != VK_SUCCESS) {
        vmaDestroyBuffer(allocator_, stagingBuffer, stagingAllocation);
        vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
        releaseDescriptor();
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, "unable to create a scene upload command pool"});
    }
    VkCommandBufferAllocateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    commandInfo.commandPool = uploadPool;
    commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device_, &commandInfo, &commandBuffer) != VK_SUCCESS) {
        vkDestroyCommandPool(device_, uploadPool, nullptr);
        vmaDestroyBuffer(allocator_, stagingBuffer, stagingAllocation);
        vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
        releaseDescriptor();
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "unable to allocate a scene upload command buffer"});
    }

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult uploadResult = vkBeginCommandBuffer(commandBuffer, &beginInfo);
    if (uploadResult == VK_SUCCESS) {
        beginLabel(commandBuffer, "Upload scene and resource descriptor", {0.20F, 0.70F, 0.45F, 1.0F});
        std::array<VkBufferCopy2, 2> regions{};
        regions[0].sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
        regions[0].size = bytes.size();
        VkCopyBufferInfo2 sceneCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
        sceneCopy.srcBuffer = stagingBuffer;
        sceneCopy.dstBuffer = scene.buffer;
        sceneCopy.regionCount = 1;
        sceneCopy.pRegions = &regions[0];
        vkCmdCopyBuffer2(commandBuffer, &sceneCopy);

        regions[1].sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
        regions[1].srcOffset = descriptorStagingOffset;
        regions[1].dstOffset = descriptor->offset;
        regions[1].size = bufferDescriptorSize_;
        VkCopyBufferInfo2 descriptorCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
        descriptorCopy.srcBuffer = stagingBuffer;
        descriptorCopy.dstBuffer = resourceHeap_.buffer;
        descriptorCopy.regionCount = 1;
        descriptorCopy.pRegions = &regions[1];
        vkCmdCopyBuffer2(commandBuffer, &descriptorCopy);

        constexpr VkPipelineStageFlags2 kConsumers = VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
                                                     VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                                                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        std::array<VkBufferMemoryBarrier2, 2> barriers{};
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        barriers[0].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        barriers[0].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barriers[0].dstStageMask = kConsumers;
        barriers[0].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = scene.buffer;
        barriers[0].size = VK_WHOLE_SIZE;
        barriers[1] = barriers[0];
        barriers[1].dstAccessMask = VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT;
        barriers[1].buffer = resourceHeap_.buffer;
        barriers[1].offset = descriptor->offset;
        barriers[1].size = bufferDescriptorSize_;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.bufferMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size());
        dependency.pBufferMemoryBarriers = barriers.data();
        vkCmdPipelineBarrier2(commandBuffer, &dependency);
        endLabel(commandBuffer);
        uploadResult = vkEndCommandBuffer(commandBuffer);
    }

    std::uint64_t timelineValue{};
    if (uploadResult == VK_SUCCESS) {
        uploadResult = submitGraphicsTimeline(commandBuffer, timelineValue);
    }
    if (uploadResult == VK_SUCCESS) {
        VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        waitInfo.semaphoreCount = 1;
        waitInfo.pSemaphores = &graphicsTimeline_;
        waitInfo.pValues = &timelineValue;
        uploadResult = vkWaitSemaphores(device_, &waitInfo, UINT64_MAX);
    }
    if (uploadResult == VK_SUCCESS && uploadCommandPool_ != VK_NULL_HANDLE) {
        uploadResult = vkResetCommandPool(device_, uploadCommandPool_, 0);
        if (uploadResult == VK_SUCCESS) {
            uploadStagingHead_ = 0;
            pendingUploadTimelineValue_ = 0;
            pendingUploadTimeline_ = VK_NULL_HANDLE;
        }
    }
    vkDestroyCommandPool(device_, uploadPool, nullptr);
    vmaDestroyBuffer(allocator_, stagingBuffer, stagingAllocation);
    if (uploadResult != VK_SUCCESS) {
        vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
        releaseDescriptor();
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure, resultMessage("scene upload", uploadResult)});
    }
    if (stop.stop_requested()) {
        vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
        releaseDescriptor();
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure, "scene upload was cancelled"});
    }

    // Transparency is a property of the material and meshlet LOD, so the forward pass's draw
    // list is fixed per scene: find it once here and only sort it per frame. This mirrors the
    // forward mesh shader's own test (alpha blend or transmission, LOD 0).
    std::vector<std::uint32_t> transparentDraws;
    for (std::uint64_t drawIndex = 0; drawIndex < header.drawCount; ++drawIndex) {
        assets::CookedDraw draw;
        std::memcpy(&draw, bytes.data() + header.drawOffset + drawIndex * sizeof(draw), sizeof(draw));
        if (draw.meshletIndex >= header.meshletCount) {
            continue;
        }
        assets::CookedMeshlet meshlet;
        std::memcpy(&meshlet, bytes.data() + header.meshletOffset + std::uint64_t{draw.meshletIndex} * sizeof(meshlet),
                    sizeof(meshlet));
        if (meshlet.lodLevel != 0 || meshlet.primitiveIndex >= header.primitiveCount) {
            continue;
        }
        assets::CookedPrimitive primitive;
        std::memcpy(&primitive,
                    bytes.data() + header.primitiveOffset + std::uint64_t{meshlet.primitiveIndex} * sizeof(primitive),
                    sizeof(primitive));
        if (primitive.materialIndex >= header.materialCount) {
            continue;
        }
        assets::CookedMaterial material;
        std::memcpy(&material,
                    bytes.data() + header.materialOffset + std::uint64_t{primitive.materialIndex} * sizeof(material),
                    sizeof(material));
        const bool blended = (static_cast<std::uint32_t>(material.flags) &
                              static_cast<std::uint32_t>(assets::CookedMaterialFlags::AlphaBlend)) != 0;
        if (blended || material.optical[2] > 0.0F) {
            transparentDraws.push_back(static_cast<std::uint32_t>(drawIndex));
        }
    }
    scene.transparentDrawCount = static_cast<std::uint32_t>(transparentDraws.size());
    const VkDeviceSize transparentCount = transparentDraws.size();
    const VkDeviceSize paddedTransparentCount = std::bit_ceil(std::max<VkDeviceSize>(transparentCount, 1));
    VkBufferCreateInfo sortBufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    // Sorted indices, the static list, then (key, draw) pairs; see transparent_sort.slang.
    sortBufferInfo.size = std::max<VkDeviceSize>(16, (transparentCount * 2 + paddedTransparentCount * 2) * 4);
    sortBufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    sortBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo sortAllocationInfo{};
    sortAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    sortAllocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo sortAllocation{};
    VkResult sortResult = vmaCreateBuffer(allocator_, &sortBufferInfo, &sortAllocationInfo,
                                          &scene.transparentSortBuffer, &scene.transparentSortAllocation,
                                          &sortAllocation);
    if (sortResult == VK_SUCCESS && sortAllocation.pMappedData == nullptr) {
        sortResult = VK_ERROR_MEMORY_MAP_FAILED;
    }
    if (sortResult == VK_SUCCESS && !transparentDraws.empty()) {
        std::memcpy(static_cast<std::byte*>(sortAllocation.pMappedData) + transparentCount * 4,
                    transparentDraws.data(), transparentCount * 4);
        sortResult = vmaFlushAllocation(allocator_, scene.transparentSortAllocation, 0, VK_WHOLE_SIZE);
    }
    if (sortResult != VK_SUCCESS) {
        if (scene.transparentSortBuffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, scene.transparentSortBuffer, scene.transparentSortAllocation);
            scene.transparentSortBuffer = VK_NULL_HANDLE;
        }
        const VkResult failure = sortResult;
        vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
        releaseDescriptor();
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          resultMessage("allocating transparent draw sort storage", failure)});
    }
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, scene.transparentSortBuffer, "Transparent draw sort storage");
    auto sortDescriptor = uploadBufferDescriptor(scene.transparentSortBuffer, sortBufferInfo.size,
                                                 "Upload transparent sort descriptor");
    if (!sortDescriptor) {
        vmaDestroyBuffer(allocator_, scene.transparentSortBuffer, scene.transparentSortAllocation);
        vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
        releaseDescriptor();
        return std::unexpected(std::move(sortDescriptor.error()));
    }
    scene.transparentSortDescriptor = sortDescriptor->first;
    scene.transparentSortDescriptorIndex = sortDescriptor->second;

    const auto accelerationBuildStart = std::chrono::steady_clock::now();
    if (auto acceleration =
            buildSceneAccelerationStructures(scene, bytes, header, rayTracingPages, rayTracingHeader, stop);
        !acceleration) {
        vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
        [[maybe_unused]] const bool retired = resourceArena_->retire(scene.descriptor, 0);
        [[maybe_unused]] const bool sortRetired = resourceArena_->retire(scene.transparentSortDescriptor, 0);
        vmaDestroyBuffer(allocator_, scene.transparentSortBuffer, scene.transparentSortAllocation);
        destroySceneTextures();
        resourceArena_->collect(0);
        return std::unexpected(std::move(acceleration.error()));
    }
    {
        std::lock_guard sceneLock(sceneMutex_);
        accelerationStructureBuildMilliseconds_ =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                      accelerationBuildStart)
                .count();
    }

    const SceneBinding binding{.descriptorIndex = scene.descriptorIndex,
                               .tlasAddress = scene.tlasAddress,
                               .tlasInstanceCount = scene.tlasInstanceCount,
                               .transparentSortDescriptorIndex = scene.transparentSortDescriptorIndex,
                               .meshletCount = scene.meshletCount,
                               .instanceCount = scene.instanceCount,
                               .impostorCount = scene.impostorCount,
                               .transparentDrawCount = scene.transparentDrawCount,
                               .transparentSortBuffer = scene.transparentSortBuffer,
                               .center = scene.center,
                               .halfExtent = scene.halfExtent};
    {
        std::lock_guard sceneLock(sceneMutex_);
        scenes_.push_back(std::move(scene));
    }
    return binding;
}

std::expected<TextureDetailUploadResult, RendererError>
VulkanContext::uploadSceneTextureDetails(SceneBinding binding, const PreparedTextureDetails& details,
                                         std::uint64_t uploadBudgetBytes, std::stop_token stop) {
    std::unique_lock streamingUploadLock(streamingUploadMutex_);
    GpuScene* streamedScene{};
    {
        std::lock_guard sceneLock(sceneMutex_);
        const auto sceneIterator = std::ranges::find_if(
            scenes_, [&](const GpuScene& scene) { return scene.descriptorIndex == binding.descriptorIndex; });
        if (sceneIterator != scenes_.end()) {
            streamedScene = &*sceneIterator;
        }
    }
    if (streamedScene == nullptr) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "texture streaming references an unknown GPU scene"});
    }
    if (details.textureMetadata.empty() || details.texturePages.empty()) {
        return TextureDetailUploadResult{.fullyResident = details.texturePages.empty()};
    }
    if (details.textureMetadata.size() < sizeof(assets::CookedTextureHeader)) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "streamed texture metadata is truncated"});
    }
    assets::CookedTextureHeader header;
    std::memcpy(&header, details.textureMetadata.data(), sizeof(header));
    const auto rangeFits = [&](std::uint64_t offset, std::uint64_t count, std::uint64_t stride) {
        return offset <= details.textureMetadata.size() && stride != 0 &&
               count <= (details.textureMetadata.size() - offset) / stride;
    };
    if (header.magic != assets::kTextureChunkMagic || header.version != assets::kCookedTextureVersion ||
        !rangeFits(header.variantOffset, header.variantCount, sizeof(assets::CookedTextureVariant)) ||
        !rangeFits(header.mipOffset, header.mipCount, sizeof(assets::CookedTextureMip)) ||
        header.variantCount != streamedScene->textures.size()) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "streamed texture metadata does not match the GPU scene"});
    }
    std::vector<assets::CookedTextureVariant> variants(static_cast<std::size_t>(header.variantCount));
    std::vector<assets::CookedTextureMip> cookedMips(static_cast<std::size_t>(header.mipCount));
    std::memcpy(variants.data(), details.textureMetadata.data() + header.variantOffset,
                variants.size() * sizeof(assets::CookedTextureVariant));
    std::memcpy(cookedMips.data(), details.textureMetadata.data() + header.mipOffset,
                cookedMips.size() * sizeof(assets::CookedTextureMip));

    struct PendingTextureUpdate {
        GpuTexture* texture{};
        VkImageView oldView{VK_NULL_HANDLE};
        VkImageView newView{VK_NULL_HANDLE};
        std::uint32_t residentBaseMip{};
    };
    std::vector<PendingTextureUpdate> pendingUpdates;
    const auto cleanupPendingViews = [&] {
        for (const PendingTextureUpdate& update : pendingUpdates) {
            if (update.newView != VK_NULL_HANDLE) {
                vkDestroyImageView(device_, update.newView, nullptr);
            }
        }
        pendingUpdates.clear();
    };

    if (uploadBudgetBytes != 0) {
        // The batch's first mip may exceed the budget on its own (a 64 MiB 8K BC7 mip against
        // gameplay's 8 MiB), so the reservation must cover it; every later mip obeys the budget.
        VkDeviceSize firstMipBytes{};
        for (std::size_t variantIndex = 0; variantIndex < variants.size(); ++variantIndex) {
            const GpuTexture& texture = streamedScene->textures[variantIndex];
            const assets::CookedTextureVariant& variant = variants[variantIndex];
            if (texture.residentBaseMip == 0 || variant.firstMip > cookedMips.size() ||
                texture.residentBaseMip > cookedMips.size() - variant.firstMip) {
                continue;
            }
            const assets::CookedTextureMip& mip = cookedMips[variant.firstMip + texture.residentBaseMip - 1U];
            if (details.texturePages.contains(mip.assetId)) {
                firstMipBytes = mip.bytes;
                break;
            }
        }
        constexpr VkDeviceSize kBatchDescriptorHeadroom = 1U * 1024U * 1024U;
        const VkDeviceSize required = std::min<VkDeviceSize>(
            uploadStagingCapacity_,
            std::max<VkDeviceSize>(uploadBudgetBytes, firstMipBytes) + kBatchDescriptorHeadroom);
        auto capacityCheck = reserveUploadStaging(required, 1);
        if (!capacityCheck) {
            return std::unexpected(capacityCheck.error());
        }
        // Capacity is checked up front so the ring can wrap before a command
        // buffer begins recording. Individual resources reserve the same space
        // below without triggering a mid-batch command-pool reset.
        uploadStagingHead_ = *capacityCheck;
    }

    VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
    VkCommandBufferAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocateInfo.commandPool = streamingCommandPool_;
    allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocateInfo.commandBufferCount = 1;
    VkResult operation = vkAllocateCommandBuffers(device_, &allocateInfo, &commandBuffer);
    if (operation == VK_SUCCESS) {
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        operation = vkBeginCommandBuffer(commandBuffer, &beginInfo);
    }
    if (operation != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("starting texture-detail batch", operation)});
    }
    beginLabel(commandBuffer, "Stream texture detail batch", {0.15F, 0.55F, 0.90F, 1.0F});

    VkDeviceSize batchFlushBegin = std::numeric_limits<VkDeviceSize>::max();
    VkDeviceSize batchFlushEnd{};
    TextureDetailUploadResult uploadResult;
    for (std::size_t variantIndex = 0; variantIndex < variants.size(); ++variantIndex) {
        if (stop.stop_requested()) {
            cleanupPendingViews();
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "texture streaming was cancelled"});
        }
        GpuTexture& texture = streamedScene->textures[variantIndex];
        const assets::CookedTextureVariant& variant = variants[variantIndex];
        if (texture.residentBaseMip == 0) {
            continue;
        }
        if (variant.firstMip > cookedMips.size() || variant.mipCount > cookedMips.size() - variant.firstMip ||
            variant.mipCount != texture.mipLevels) {
            cleanupPendingViews();
            return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                 "streamed texture variant has an invalid mip range"});
        }
        const std::uint32_t previousBaseMip = texture.residentBaseMip;
        std::uint32_t newBaseMip = previousBaseMip;
        std::vector<TextureUploadMip> mips;
        mips.reserve(previousBaseMip);
        while (newBaseMip > 0) {
            const std::uint32_t level = newBaseMip - 1U;
            const assets::CookedTextureMip& mip = cookedMips[variant.firstMip + level];
            auto payload = details.texturePages.find(mip.assetId);
            if (mip.level != level || payload == details.texturePages.end() ||
                payload->second.size() != mip.bytes) {
                break;
            }
            if ((uploadResult.bytes != 0 || !mips.empty()) && uploadBudgetBytes != 0 &&
                uploadResult.bytes + payload->second.size() > uploadBudgetBytes) {
                break;
            }
            mips.push_back(TextureUploadMip{
                .level = level,
                .extent = {mip.width, mip.height, 1},
                .bytes = payload->second,
            });
            newBaseMip = level;
        }
        // A corrupt optional page affects only this variant. The existing mip-tail
        // view remains valid and continues to provide a playable fallback.
        if (mips.empty()) {
            continue;
        }

        VkFormat format = VK_FORMAT_UNDEFINED;
        VkComponentMapping components{};
        switch (variant.format) {
        case assets::CookedGpuFormat::Bc4Unorm:
            format = VK_FORMAT_BC4_UNORM_BLOCK;
            components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                          VK_COMPONENT_SWIZZLE_R};
            break;
        case assets::CookedGpuFormat::Bc5Unorm:
            format = VK_FORMAT_BC5_UNORM_BLOCK;
            break;
        case assets::CookedGpuFormat::Bc7Unorm:
            format = VK_FORMAT_BC7_UNORM_BLOCK;
            break;
        case assets::CookedGpuFormat::Bc7Srgb:
            format = VK_FORMAT_BC7_SRGB_BLOCK;
            break;
        }

        std::vector<VkDeviceSize> uploadOffsets;
        uploadOffsets.reserve(mips.size());
        VkDeviceSize textureBytes{};
        for (const TextureUploadMip& mip : mips) {
            const VkDeviceSize offset = alignUp(textureBytes, 16);
            uploadOffsets.push_back(offset);
            textureBytes = offset + mip.bytes.size();
        }
        const VkDeviceSize descriptorOffset = alignUp(textureBytes, imageDescriptorAlignment_);
        const VkDeviceSize uploadSize = descriptorOffset + imageDescriptorSize_;
        // Wrapping the ring here would reset the command pool this batch is recording into, so
        // leave the texture for the next batch instead.
        const VkDeviceSize stagingAlignment = std::max<VkDeviceSize>(16, imageDescriptorAlignment_);
        const VkDeviceSize nextOffset = alignUp(uploadStagingHead_, stagingAlignment);
        if (nextOffset > uploadStagingCapacity_ || uploadSize > uploadStagingCapacity_ - nextOffset) {
            if (!pendingUpdates.empty()) {
                break;
            }
            cleanupPendingViews();
            return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                 "texture detail upload exceeds the staging ring"});
        }
        auto reservation = reserveUploadStaging(uploadSize, stagingAlignment);
        if (!reservation) {
            cleanupPendingViews();
            return std::unexpected(reservation.error());
        }
        const VkDeviceSize stagingOffset = *reservation;
        auto* stagingBytes = static_cast<std::byte*>(uploadStagingMapped_);
        for (std::size_t mipIndex = 0; mipIndex < mips.size(); ++mipIndex) {
            std::memcpy(stagingBytes + stagingOffset + uploadOffsets[mipIndex], mips[mipIndex].bytes.data(),
                        mips[mipIndex].bytes.size());
        }
        batchFlushBegin = std::min(batchFlushBegin, stagingOffset);
        batchFlushEnd = std::max(batchFlushEnd, stagingOffset + uploadSize);
        VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        viewInfo.image = texture.image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format;
        viewInfo.components = components;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, newBaseMip, texture.mipLevels - newBaseMip, 0,
                                     1};
        VkImageView detailView{VK_NULL_HANDLE};
        operation = vkCreateImageView(device_, &viewInfo, nullptr, &detailView);
        if (operation == VK_SUCCESS) {
            VkImageDescriptorInfoEXT imageDescriptor{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
            imageDescriptor.pView = &viewInfo;
            imageDescriptor.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkResourceDescriptorInfoEXT descriptorInfo{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
            descriptorInfo.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            descriptorInfo.data.pImage = &imageDescriptor;
            VkHostAddressRangeEXT output{stagingBytes + stagingOffset + descriptorOffset,
                                         static_cast<std::size_t>(imageDescriptorSize_)};
            operation = vkWriteResourceDescriptorsEXT(device_, 1, &descriptorInfo, &output);
        }
        if (operation == VK_SUCCESS) {
            VkImageMemoryBarrier2 toTransfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            toTransfer.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
            toTransfer.srcAccessMask = VK_ACCESS_2_NONE;
            toTransfer.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            toTransfer.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toTransfer.image = texture.image;
            toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, newBaseMip,
                                           previousBaseMip - newBaseMip, 0, 1};
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.imageMemoryBarrierCount = 1;
            dependency.pImageMemoryBarriers = &toTransfer;
            vkCmdPipelineBarrier2(commandBuffer, &dependency);
            std::vector<VkBufferImageCopy2> regions(mips.size());
            for (std::size_t mipIndex = 0; mipIndex < mips.size(); ++mipIndex) {
                regions[mipIndex].sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
                regions[mipIndex].bufferOffset = stagingOffset + uploadOffsets[mipIndex];
                regions[mipIndex].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mips[mipIndex].level, 0, 1};
                regions[mipIndex].imageExtent = mips[mipIndex].extent;
            }
            VkCopyBufferToImageInfo2 imageCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
            imageCopy.srcBuffer = uploadStagingBuffer_;
            imageCopy.dstImage = texture.image;
            imageCopy.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            imageCopy.regionCount = static_cast<std::uint32_t>(regions.size());
            imageCopy.pRegions = regions.data();
            vkCmdCopyBufferToImage2(commandBuffer, &imageCopy);

            VkBufferCopy2 descriptorRegion{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
            descriptorRegion.srcOffset = stagingOffset + descriptorOffset;
            descriptorRegion.dstOffset = texture.descriptor.offset;
            descriptorRegion.size = imageDescriptorSize_;
            VkCopyBufferInfo2 descriptorCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
            descriptorCopy.srcBuffer = uploadStagingBuffer_;
            descriptorCopy.dstBuffer = resourceHeap_.buffer;
            descriptorCopy.regionCount = 1;
            descriptorCopy.pRegions = &descriptorRegion;
            vkCmdCopyBuffer2(commandBuffer, &descriptorCopy);

            VkImageMemoryBarrier2 toSample = toTransfer;
            toSample.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            toSample.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            toSample.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
            toSample.dstAccessMask = VK_ACCESS_2_NONE;
            toSample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkBufferMemoryBarrier2 heapBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            heapBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            heapBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            heapBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
            heapBarrier.dstAccessMask = VK_ACCESS_2_NONE;
            heapBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            heapBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            heapBarrier.buffer = resourceHeap_.buffer;
            heapBarrier.offset = texture.descriptor.offset;
            heapBarrier.size = imageDescriptorSize_;
            dependency.imageMemoryBarrierCount = 1;
            dependency.pImageMemoryBarriers = &toSample;
            dependency.bufferMemoryBarrierCount = 1;
            dependency.pBufferMemoryBarriers = &heapBarrier;
            vkCmdPipelineBarrier2(commandBuffer, &dependency);
        }
        if (operation != VK_SUCCESS) {
            if (detailView != VK_NULL_HANDLE) {
                vkDestroyImageView(device_, detailView, nullptr);
            }
            cleanupPendingViews();
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("streaming texture detail", operation)});
        }
        pendingUpdates.push_back({&texture, texture.view, detailView, newBaseMip});
        for (const TextureUploadMip& mip : mips) {
            uploadResult.bytes += mip.bytes.size();
            // assets::write() splits a mip larger than a cache page into whole pages.
            uploadResult.pages +=
                std::max<std::uint64_t>(1U, (mip.bytes.size() + assets::kMaximumCachePageBytes - 1U) /
                                                assets::kMaximumCachePageBytes);
        }
        if (uploadBudgetBytes != 0 && uploadResult.bytes >= uploadBudgetBytes) {
            break;
        }
    }

    if (operation == VK_SUCCESS && !pendingUpdates.empty()) {
        operation = vmaFlushAllocation(allocator_, uploadStagingAllocation_, batchFlushBegin,
                                       batchFlushEnd - batchFlushBegin);
    }
    endLabel(commandBuffer);
    operation = vkEndCommandBuffer(commandBuffer);
    std::uint64_t timelineValue{};
    if (operation == VK_SUCCESS && !pendingUpdates.empty()) {
        std::lock_guard queueOrderLock(queueOrderMutex_);
        timelineValue = nextTransferTimelineValue_++;
        VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        command.commandBuffer = commandBuffer;
        VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        wait.semaphore = graphicsTimeline_;
        wait.value = lastSubmittedGraphicsTimelineValue_;
        wait.stageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        signal.semaphore = transferTimeline_;
        signal.value = timelineValue;
        signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        if (lastSubmittedGraphicsTimelineValue_ != 0) {
            submit.waitSemaphoreInfoCount = 1;
            submit.pWaitSemaphoreInfos = &wait;
        }
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &command;
        submit.signalSemaphoreInfoCount = 1;
        submit.pSignalSemaphoreInfos = &signal;
        operation = vkQueueSubmit2(transferQueue_, 1, &submit, VK_NULL_HANDLE);
        if (operation == VK_SUCCESS) {
            pendingTransferTimelineValue_ = timelineValue;
            pendingUploadTimelineValue_ = timelineValue;
            pendingUploadTimeline_ = transferTimeline_;
        }
    }
    if (operation != VK_SUCCESS) {
        cleanupPendingViews();
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("submitting texture-detail batch", operation)});
    }
    if (!pendingUpdates.empty()) {
        std::lock_guard retiredLock(retiredImageViewMutex_);
        for (const PendingTextureUpdate& update : pendingUpdates) {
            retiredImageViews_.push_back({update.oldView, timelineValue});
            update.texture->view = update.newView;
            update.texture->residentBaseMip = update.residentBaseMip;
        }
    }
    uploadResult.fullyResident = std::ranges::all_of(
        streamedScene->textures, [](const GpuTexture& texture) { return texture.residentBaseMip == 0; });
    return uploadResult;
}

std::expected<void, RendererError> VulkanContext::buildSceneAccelerationStructures(
    GpuScene& scene, std::span<const std::byte> meshBytes, const assets::CookedMeshHeader& header,
    std::span<const std::byte> rayTracingBytes, const assets::CookedRayTracingHeader& rayTracingHeader,
    std::stop_token stop) {
    struct PrimitiveRtData {
        std::uint32_t positionOffset{};
        std::uint32_t vertexCount{};
        std::uint32_t indexOffset{};
        std::uint32_t indexCount{};
        bool opaque{true};
    };
    if (header.primitiveCount == 0 || header.instanceCount == 0) {
        return {};
    }
    if (stop.stop_requested()) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "acceleration-structure build was cancelled"});
    }
    if (header.instanceCount > 0x00ffffffU ||
        (maximumAccelerationStructureInstanceCount_ != 0 &&
         header.instanceCount > maximumAccelerationStructureInstanceCount_)) {
        return std::unexpected(
            RendererError{RendererErrorCode::AssetFailure, "scene exceeds the TLAS instance-count limit"});
    }

    std::vector<PrimitiveRtData> primitiveData(static_cast<std::size_t>(header.primitiveCount));
    const auto positions =
        std::span{reinterpret_cast<const float*>(rayTracingBytes.data() + rayTracingHeader.positionOffset),
                  static_cast<std::size_t>(rayTracingHeader.positionCount) * 3U};
    const auto indices = std::span{
        reinterpret_cast<const std::uint32_t*>(rayTracingBytes.data() + rayTracingHeader.indexOffset),
        static_cast<std::size_t>(rayTracingHeader.indexCount)};
    for (std::uint64_t primitiveIndex = 0; primitiveIndex < header.primitiveCount; ++primitiveIndex) {
        if (stop.stop_requested()) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "acceleration-structure build was cancelled"});
        }
        assets::CookedPrimitive primitive;
        std::memcpy(&primitive,
                    meshBytes.data() + header.primitiveOffset +
                        primitiveIndex * sizeof(assets::CookedPrimitive),
                    sizeof(primitive));
        assets::CookedRayTracingPrimitive cookedRt;
        std::memcpy(&cookedRt,
                    rayTracingBytes.data() + rayTracingHeader.primitiveOffset +
                        primitiveIndex * sizeof(cookedRt),
                    sizeof(cookedRt));
        if (cookedRt.vertexCount == 0 || cookedRt.vertexCount != primitive.vertexCount ||
            cookedRt.vertexCount > std::numeric_limits<std::uint32_t>::max() ||
            cookedRt.positionOffset > std::numeric_limits<std::uint32_t>::max() || cookedRt.indexCount == 0 ||
            cookedRt.indexCount % 3U != 0 ||
            cookedRt.indexCount > std::numeric_limits<std::uint32_t>::max() ||
            cookedRt.indexOffset > std::numeric_limits<std::uint32_t>::max() ||
            cookedRt.positionOffset > rayTracingHeader.positionCount ||
            cookedRt.vertexCount > rayTracingHeader.positionCount - cookedRt.positionOffset ||
            cookedRt.indexOffset > rayTracingHeader.indexCount ||
            cookedRt.indexCount > rayTracingHeader.indexCount - cookedRt.indexOffset) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure, "primitive has invalid cooked RT geometry"});
        }
        PrimitiveRtData& rt = primitiveData[static_cast<std::size_t>(primitiveIndex)];
        rt.positionOffset = static_cast<std::uint32_t>(cookedRt.positionOffset);
        rt.vertexCount = static_cast<std::uint32_t>(cookedRt.vertexCount);
        rt.indexOffset = static_cast<std::uint32_t>(cookedRt.indexOffset);
        rt.indexCount = static_cast<std::uint32_t>(cookedRt.indexCount);
        if (maximumAccelerationStructurePrimitiveCount_ != 0 &&
            cookedRt.indexCount / 3U > maximumAccelerationStructurePrimitiveCount_) {
            return std::unexpected(
                RendererError{RendererErrorCode::AssetFailure,
                              "primitive " + std::to_string(primitiveIndex) +
                                  " exceeds the device acceleration-structure geometry limits"});
        }
        if (primitive.materialIndex < header.materialCount) {
            assets::CookedMaterial material;
            std::memcpy(&material,
                        meshBytes.data() + header.materialOffset +
                            static_cast<std::uint64_t>(primitive.materialIndex) * sizeof(material),
                        sizeof(material));
            const auto flags = static_cast<std::uint32_t>(material.flags);
            rt.opaque = (flags & static_cast<std::uint32_t>(assets::CookedMaterialFlags::AlphaMask)) == 0;
        }
        for (std::uint64_t index = 0; index < cookedRt.indexCount; ++index) {
            const std::uint32_t value = indices[static_cast<std::size_t>(cookedRt.indexOffset + index)];
            if (value >= primitive.vertexCount) {
                return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                                     "RT geometry index lies outside its primitive"});
            }
        }
    }

    const VkDeviceSize positionBytes = positions.size() * sizeof(float);
    const VkDeviceSize indexOffset = alignUp(positionBytes, alignof(std::uint32_t));
    const VkDeviceSize geometryBytes = indexOffset + indices.size() * sizeof(std::uint32_t);
    VkBufferCreateInfo geometryBufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    geometryBufferInfo.size = geometryBytes;
    geometryBufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    geometryBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo deviceAllocationInfo{};
    deviceAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (const VkResult result =
            vmaCreateBuffer(allocator_, &geometryBufferInfo, &deviceAllocationInfo, &scene.rtGeometryBuffer,
                            &scene.rtGeometryAllocation, nullptr);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("allocating RT geometry", result)});
    }
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, scene.rtGeometryBuffer, "RT LOD0 geometry");

    VkBuffer geometryStaging{VK_NULL_HANDLE};
    VmaAllocation geometryStagingAllocation{VK_NULL_HANDLE};
    VmaAllocationInfo geometryMapped{};
    VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    stagingInfo.size = geometryBytes;
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo hostAllocationInfo{};
    hostAllocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    hostAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    VkResult operation = vmaCreateBuffer(allocator_, &stagingInfo, &hostAllocationInfo, &geometryStaging,
                                         &geometryStagingAllocation, &geometryMapped);
    if (operation != VK_SUCCESS) {
        vmaDestroyBuffer(allocator_, scene.rtGeometryBuffer, scene.rtGeometryAllocation);
        scene.rtGeometryBuffer = VK_NULL_HANDLE;
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("allocating RT geometry staging", operation)});
    }
    std::memcpy(geometryMapped.pMappedData, positions.data(), static_cast<std::size_t>(positionBytes));
    std::memcpy(static_cast<std::byte*>(geometryMapped.pMappedData) + indexOffset, indices.data(),
                indices.size() * sizeof(std::uint32_t));
    operation = vmaFlushAllocation(allocator_, geometryStagingAllocation, 0, VK_WHOLE_SIZE);

    VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addressInfo.buffer = scene.rtGeometryBuffer;
    const VkDeviceAddress geometryAddress = vkGetBufferDeviceAddress(device_, &addressInfo);
    std::vector<VkAccelerationStructureGeometryKHR> geometries(header.primitiveCount);
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges(header.primitiveCount);
    std::vector<VkAccelerationStructureBuildSizesInfoKHR> sizes(
        header.primitiveCount, VkAccelerationStructureBuildSizesInfoKHR{
                                   VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR});
    scene.blas.resize(static_cast<std::size_t>(header.primitiveCount));
    VkDeviceSize maximumScratchBytes{};
    for (std::size_t index = 0; index < primitiveData.size(); ++index) {
        const PrimitiveRtData& rt = primitiveData[index];
        VkAccelerationStructureGeometryKHR& geometry = geometries[index];
        geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geometry.flags = rt.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
        geometry.geometry.triangles.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        geometry.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        geometry.geometry.triangles.vertexData.deviceAddress =
            geometryAddress + static_cast<VkDeviceSize>(rt.positionOffset) * 3U * sizeof(float);
        geometry.geometry.triangles.vertexStride = 3U * sizeof(float);
        geometry.geometry.triangles.maxVertex = rt.vertexCount - 1U;
        geometry.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
        geometry.geometry.triangles.indexData.deviceAddress =
            geometryAddress + indexOffset + static_cast<VkDeviceSize>(rt.indexOffset) * sizeof(std::uint32_t);
        ranges[index].primitiveCount = rt.indexCount / 3U;
        VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                          VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
        buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        buildInfo.geometryCount = 1;
        buildInfo.pGeometries = &geometry;
        const std::uint32_t primitiveCount = ranges[index].primitiveCount;
        vkGetAccelerationStructureBuildSizesKHR(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &buildInfo, &primitiveCount, &sizes[index]);
        VkBufferCreateInfo asBufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        asBufferInfo.size = sizes[index].accelerationStructureSize;
        asBufferInfo.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        asBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        GpuScene::AccelerationStructure& blas = scene.blas[index];
        if ((operation = vmaCreateBuffer(allocator_, &asBufferInfo, &deviceAllocationInfo, &blas.buffer,
                                         &blas.allocation, nullptr)) != VK_SUCCESS) {
            break;
        }
        VkAccelerationStructureCreateInfoKHR createInfo{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        createInfo.buffer = blas.buffer;
        createInfo.size = sizes[index].accelerationStructureSize;
        createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        operation = vkCreateAccelerationStructureKHR(device_, &createInfo, nullptr, &blas.handle);
        blas.bytes = sizes[index].accelerationStructureSize;
        maximumScratchBytes = std::max(maximumScratchBytes, sizes[index].buildScratchSize);
        if (operation != VK_SUCCESS) {
            break;
        }
    }

    VkBuffer scratch{VK_NULL_HANDLE};
    VmaAllocation scratchAllocation{VK_NULL_HANDLE};
    if (operation == VK_SUCCESS) {
        VkBufferCreateInfo scratchInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        scratchInfo.size =
            std::max<VkDeviceSize>(maximumScratchBytes, 256) + accelerationStructureScratchAlignment_ - 1U;
        scratchInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        scratchInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        operation = vmaCreateBuffer(allocator_, &scratchInfo, &deviceAllocationInfo, &scratch,
                                    &scratchAllocation, nullptr);
    }
    addressInfo.buffer = scratch;
    const VkDeviceAddress scratchBufferAddress =
        scratch != VK_NULL_HANDLE ? vkGetBufferDeviceAddress(device_, &addressInfo) : 0;
    const VkDeviceAddress scratchAddress =
        alignUp(scratchBufferAddress, accelerationStructureScratchAlignment_);
    if (operation == VK_SUCCESS && (geometryAddress == 0 || scratchBufferAddress == 0 ||
                                    scratchAddress % accelerationStructureScratchAlignment_ != 0)) {
        operation = VK_ERROR_VALIDATION_FAILED_EXT;
    }
    VkQueryPool compactQuery{VK_NULL_HANDLE};
    if (operation == VK_SUCCESS) {
        VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        queryInfo.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        queryInfo.queryCount = static_cast<std::uint32_t>(scene.blas.size());
        operation = vkCreateQueryPool(device_, &queryInfo, nullptr, &compactQuery);
    }
    VkCommandPool commandPool{VK_NULL_HANDLE};
    VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
    if (operation == VK_SUCCESS) {
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags =
            VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = graphicsFamily_;
        operation = vkCreateCommandPool(device_, &poolInfo, nullptr, &commandPool);
    }
    if (operation == VK_SUCCESS) {
        VkCommandBufferAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocateInfo.commandPool = commandPool;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = 1;
        operation = vkAllocateCommandBuffers(device_, &allocateInfo, &commandBuffer);
    }
    const auto submitAndWait = [&](VkCommandBuffer command) -> VkResult {
        std::uint64_t value{};
        VkResult result = submitGraphicsTimeline(command, value);
        if (result == VK_SUCCESS) {
            VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wait.semaphoreCount = 1;
            wait.pSemaphores = &graphicsTimeline_;
            wait.pValues = &value;
            result = vkWaitSemaphores(device_, &wait, UINT64_MAX);
        }
        return result;
    };

    constexpr std::size_t kBlasBuildBatchSize = 4;
    for (std::size_t batchBegin = 0; operation == VK_SUCCESS && batchBegin < scene.blas.size();
         batchBegin += kBlasBuildBatchSize) {
        if (stop.stop_requested()) {
            operation = VK_ERROR_UNKNOWN;
            break;
        }
        if (batchBegin != 0) {
            operation = vkResetCommandPool(device_, commandPool, 0);
        }
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (operation == VK_SUCCESS) {
            operation = vkBeginCommandBuffer(commandBuffer, &beginInfo);
        }
        if (operation == VK_SUCCESS && batchBegin == 0) {
            vkCmdResetQueryPool(commandBuffer, compactQuery, 0,
                                static_cast<std::uint32_t>(scene.blas.size()));
            VkBufferCopy2 copyRegion{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
            copyRegion.size = geometryBytes;
            VkCopyBufferInfo2 copy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
            copy.srcBuffer = geometryStaging;
            copy.dstBuffer = scene.rtGeometryBuffer;
            copy.regionCount = 1;
            copy.pRegions = &copyRegion;
            vkCmdCopyBuffer2(commandBuffer, &copy);
            VkBufferMemoryBarrier2 geometryBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            geometryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            geometryBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            geometryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            geometryBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            geometryBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            geometryBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            geometryBarrier.buffer = scene.rtGeometryBuffer;
            geometryBarrier.size = VK_WHOLE_SIZE;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.bufferMemoryBarrierCount = 1;
            dependency.pBufferMemoryBarriers = &geometryBarrier;
            vkCmdPipelineBarrier2(commandBuffer, &dependency);
        }
        const std::size_t batchEnd = std::min(batchBegin + kBlasBuildBatchSize, scene.blas.size());
        for (std::size_t index = batchBegin; operation == VK_SUCCESS && index < batchEnd; ++index) {
            VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                              VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
            buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            buildInfo.dstAccelerationStructure = scene.blas[index].handle;
            buildInfo.geometryCount = 1;
            buildInfo.pGeometries = &geometries[index];
            buildInfo.scratchData.deviceAddress = scratchAddress;
            const VkAccelerationStructureBuildRangeInfoKHR* range = &ranges[index];
            vkCmdBuildAccelerationStructuresKHR(commandBuffer, 1, &buildInfo, &range);

            // The compacted-size query reads the just-built AS in the copy stage. It must be
            // ordered after the build, and the same dependency also makes scratch reuse safe.
            VkMemoryBarrier2 buildComplete{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            buildComplete.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            buildComplete.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            // VK_KHR_acceleration_structure classifies the property query in the baseline AS
            // stage. The dedicated AS-copy stage belongs to ray-tracing-maintenance1.
            buildComplete.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            buildComplete.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                          VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &buildComplete;
            vkCmdPipelineBarrier2(commandBuffer, &dependency);
            vkCmdWriteAccelerationStructuresPropertiesKHR(
                commandBuffer, 1, &scene.blas[index].handle,
                VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, compactQuery,
                static_cast<std::uint32_t>(index));
        }
        if (operation == VK_SUCCESS) {
            operation = vkEndCommandBuffer(commandBuffer);
        }
        if (operation == VK_SUCCESS) {
            operation = submitAndWait(commandBuffer);
        }
    }
    vmaDestroyBuffer(allocator_, geometryStaging, geometryStagingAllocation);
    geometryStaging = VK_NULL_HANDLE;

    std::vector<VkDeviceSize> compactedSizes(scene.blas.size());
    if (operation == VK_SUCCESS) {
        operation =
            vkGetQueryPoolResults(device_, compactQuery, 0, static_cast<std::uint32_t>(compactedSizes.size()),
                                  compactedSizes.size() * sizeof(VkDeviceSize), compactedSizes.data(),
                                  sizeof(VkDeviceSize), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    }
    std::vector<GpuScene::AccelerationStructure> compacted(scene.blas.size());
    if (operation == VK_SUCCESS) {
        for (std::size_t index = 0; index < compacted.size(); ++index) {
            if (stop.stop_requested()) {
                operation = VK_ERROR_UNKNOWN;
                break;
            }
            if (compactedSizes[index] == 0 || compactedSizes[index] > scene.blas[index].bytes) {
                operation = VK_ERROR_VALIDATION_FAILED_EXT;
                break;
            }
            VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bufferInfo.size = compactedSizes[index];
            bufferInfo.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            operation = vmaCreateBuffer(allocator_, &bufferInfo, &deviceAllocationInfo,
                                        &compacted[index].buffer, &compacted[index].allocation, nullptr);
            if (operation != VK_SUCCESS) {
                break;
            }
            VkAccelerationStructureCreateInfoKHR createInfo{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            createInfo.buffer = compacted[index].buffer;
            createInfo.size = compactedSizes[index];
            createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            operation =
                vkCreateAccelerationStructureKHR(device_, &createInfo, nullptr, &compacted[index].handle);
            compacted[index].bytes = compactedSizes[index];
            if (operation != VK_SUCCESS) {
                break;
            }
        }
    }
    if (operation == VK_SUCCESS) {
        vkResetCommandPool(device_, commandPool, 0);
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        operation = vkBeginCommandBuffer(commandBuffer, &beginInfo);
        for (std::size_t index = 0; index < compacted.size(); ++index) {
            VkCopyAccelerationStructureInfoKHR copy{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
            copy.src = scene.blas[index].handle;
            copy.dst = compacted[index].handle;
            copy.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
            vkCmdCopyAccelerationStructureKHR(commandBuffer, &copy);
        }
        operation = vkEndCommandBuffer(commandBuffer);
        if (operation == VK_SUCCESS) {
            operation = submitAndWait(commandBuffer);
        }
    }
    if (operation == VK_SUCCESS) {
        for (GpuScene::AccelerationStructure& blas : scene.blas) {
            vkDestroyAccelerationStructureKHR(device_, blas.handle, nullptr);
            vmaDestroyBuffer(allocator_, blas.buffer, blas.allocation);
        }
        scene.blas = std::move(compacted);
    }

    std::vector<VkAccelerationStructureInstanceKHR> tlasInstances;
    if (operation == VK_SUCCESS) {
        tlasInstances.reserve(static_cast<std::size_t>(header.instanceCount));
        for (std::uint64_t instanceIndex = 0; instanceIndex < header.instanceCount; ++instanceIndex) {
            if (stop.stop_requested()) {
                operation = VK_ERROR_UNKNOWN;
                break;
            }
            assets::CookedInstance instance;
            std::memcpy(&instance,
                        meshBytes.data() + header.instanceOffset + instanceIndex * sizeof(instance),
                        sizeof(instance));
            if (instance.primitiveIndex >= primitiveData.size()) {
                operation = VK_ERROR_VALIDATION_FAILED_EXT;
                break;
            }
            assets::CookedPrimitive primitive;
            std::memcpy(&primitive,
                        meshBytes.data() + header.primitiveOffset +
                            static_cast<std::uint64_t>(instance.primitiveIndex) * sizeof(primitive),
                        sizeof(primitive));
            bool alphaMasked = false;
            if (primitive.materialIndex < header.materialCount) {
                assets::CookedMaterial material;
                std::memcpy(&material,
                            meshBytes.data() + header.materialOffset +
                                static_cast<std::uint64_t>(primitive.materialIndex) * sizeof(material),
                            sizeof(material));
                const auto flags = static_cast<std::uint32_t>(material.flags);
                if ((flags & static_cast<std::uint32_t>(assets::CookedMaterialFlags::AlphaBlend)) != 0 ||
                    material.optical[2] > 0.0F) {
                    continue;
                }
                alphaMasked = (flags & static_cast<std::uint32_t>(assets::CookedMaterialFlags::AlphaMask)) != 0;
            }
            VkAccelerationStructureInstanceKHR rtInstance{};
            for (std::size_t column = 0; column < 4; ++column) {
                rtInstance.transform.matrix[0][column] = instance.worldRow0[column];
                rtInstance.transform.matrix[1][column] = instance.worldRow1[column];
                rtInstance.transform.matrix[2][column] = instance.worldRow2[column];
            }
            rtInstance.instanceCustomIndex = static_cast<std::uint32_t>(instanceIndex) & 0x00ffffffU;
            rtInstance.mask = alphaMasked ? kRayMaskAlphaMasked : kRayMaskOpaque;
            rtInstance.instanceShaderBindingTableRecordOffset = 0;
            rtInstance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            VkAccelerationStructureDeviceAddressInfoKHR asAddressInfo{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            asAddressInfo.accelerationStructure = scene.blas[instance.primitiveIndex].handle;
            rtInstance.accelerationStructureReference =
                vkGetAccelerationStructureDeviceAddressKHR(device_, &asAddressInfo);
            if (rtInstance.accelerationStructureReference == 0) {
                operation = VK_ERROR_VALIDATION_FAILED_EXT;
                break;
            }
            tlasInstances.push_back(rtInstance);
        }
    }
    if (operation == VK_SUCCESS && stop.stop_requested()) {
        operation = VK_ERROR_UNKNOWN;
    }
    if (operation == VK_SUCCESS && !tlasInstances.empty()) {
        const VkDeviceSize instanceBytes = tlasInstances.size() * sizeof(VkAccelerationStructureInstanceKHR);
        VkBufferCreateInfo instanceBufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        instanceBufferInfo.size = instanceBytes;
        instanceBufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        instanceBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        operation = vmaCreateBuffer(allocator_, &instanceBufferInfo, &deviceAllocationInfo,
                                    &scene.rtInstanceBuffer, &scene.rtInstanceAllocation, nullptr);
        addressInfo.buffer = scene.rtInstanceBuffer;
        const VkDeviceAddress instanceAddress =
            operation == VK_SUCCESS ? vkGetBufferDeviceAddress(device_, &addressInfo) : 0;
        if (operation == VK_SUCCESS && instanceAddress == 0) {
            operation = VK_ERROR_VALIDATION_FAILED_EXT;
        }
        VkAccelerationStructureGeometryKHR tlasGeometry{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tlasGeometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tlasGeometry.geometry.instances.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        tlasGeometry.geometry.instances.data.deviceAddress = instanceAddress;
        VkAccelerationStructureBuildGeometryInfoKHR tlasBuild{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        tlasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tlasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        tlasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tlasBuild.geometryCount = 1;
        tlasBuild.pGeometries = &tlasGeometry;
        const std::uint32_t instanceCount = static_cast<std::uint32_t>(tlasInstances.size());
        VkAccelerationStructureBuildSizesInfoKHR tlasSize{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        if (operation == VK_SUCCESS) {
            vkGetAccelerationStructureBuildSizesKHR(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                    &tlasBuild, &instanceCount, &tlasSize);
            VkBufferCreateInfo tlasBufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            tlasBufferInfo.size = tlasSize.accelerationStructureSize;
            tlasBufferInfo.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            tlasBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            operation = vmaCreateBuffer(allocator_, &tlasBufferInfo, &deviceAllocationInfo,
                                        &scene.tlas.buffer, &scene.tlas.allocation, nullptr);
            scene.tlas.bytes = tlasSize.accelerationStructureSize;
        }
        if (operation == VK_SUCCESS) {
            VkAccelerationStructureCreateInfoKHR createInfo{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            createInfo.buffer = scene.tlas.buffer;
            createInfo.size = tlasSize.accelerationStructureSize;
            createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            operation = vkCreateAccelerationStructureKHR(device_, &createInfo, nullptr, &scene.tlas.handle);
        }
        VkBuffer instanceStaging{VK_NULL_HANDLE};
        VmaAllocation instanceStagingAllocation{VK_NULL_HANDLE};
        VmaAllocationInfo instanceMapped{};
        stagingInfo.size = instanceBytes;
        if (operation == VK_SUCCESS) {
            operation = vmaCreateBuffer(allocator_, &stagingInfo, &hostAllocationInfo, &instanceStaging,
                                        &instanceStagingAllocation, &instanceMapped);
        }
        VkBuffer tlasScratch{VK_NULL_HANDLE};
        VmaAllocation tlasScratchAllocation{VK_NULL_HANDLE};
        if (operation == VK_SUCCESS) {
            std::memcpy(instanceMapped.pMappedData, tlasInstances.data(),
                        static_cast<std::size_t>(instanceBytes));
            VkAccelerationStructureDeviceAddressInfoKHR asAddressInfo{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            asAddressInfo.accelerationStructure = scene.tlas.handle;
            // Shaders reach the TLAS through this address in FrameConstants rather than an
            // acceleration-structure heap descriptor (see ray_tracing.slang).
            scene.tlasAddress = vkGetAccelerationStructureDeviceAddressKHR(device_, &asAddressInfo);
            scene.tlasInstanceCount = instanceCount;
            if (scene.tlasAddress == 0) {
                operation = VK_ERROR_VALIDATION_FAILED_EXT;
            }
            if (operation == VK_SUCCESS) {
                operation = vmaFlushAllocation(allocator_, instanceStagingAllocation, 0, VK_WHOLE_SIZE);
            }
            VkBufferCreateInfo scratchInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            scratchInfo.size = std::max<VkDeviceSize>(tlasSize.buildScratchSize, 256) +
                               accelerationStructureScratchAlignment_ - 1U;
            scratchInfo.usage =
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            scratchInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (operation == VK_SUCCESS) {
                operation = vmaCreateBuffer(allocator_, &scratchInfo, &deviceAllocationInfo, &tlasScratch,
                                            &tlasScratchAllocation, nullptr);
            }
        }
        if (operation == VK_SUCCESS) {
            addressInfo.buffer = tlasScratch;
            tlasBuild.dstAccelerationStructure = scene.tlas.handle;
            const VkDeviceAddress tlasScratchBufferAddress = vkGetBufferDeviceAddress(device_, &addressInfo);
            tlasBuild.scratchData.deviceAddress =
                alignUp(tlasScratchBufferAddress, accelerationStructureScratchAlignment_);
            if (tlasScratchBufferAddress == 0 ||
                tlasBuild.scratchData.deviceAddress % accelerationStructureScratchAlignment_ != 0) {
                operation = VK_ERROR_VALIDATION_FAILED_EXT;
            }
        }
        if (operation == VK_SUCCESS) {
            vkResetCommandPool(device_, commandPool, 0);
            VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            operation = vkBeginCommandBuffer(commandBuffer, &beginInfo);
            VkBufferCopy2 copyRegion{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
            copyRegion.size = instanceBytes;
            VkCopyBufferInfo2 instanceCopy{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
            instanceCopy.srcBuffer = instanceStaging;
            instanceCopy.dstBuffer = scene.rtInstanceBuffer;
            instanceCopy.regionCount = 1;
            instanceCopy.pRegions = &copyRegion;
            vkCmdCopyBuffer2(commandBuffer, &instanceCopy);
            std::array<VkBufferMemoryBarrier2, 1> barriers{};
            barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            barriers[0].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            barriers[0].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barriers[0].dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            barriers[0].dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].buffer = scene.rtInstanceBuffer;
            barriers[0].size = VK_WHOLE_SIZE;
            // Compacted BLAS copies completed in an earlier graphics submission.
            // Make those writes available before the TLAS build dereferences the
            // instance addresses. Queue submission order alone is not a memory
            // dependency for acceleration-structure contents.
            VkMemoryBarrier2 blasReady{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            blasReady.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            blasReady.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            blasReady.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            blasReady.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &blasReady;
            dependency.bufferMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size());
            dependency.pBufferMemoryBarriers = barriers.data();
            vkCmdPipelineBarrier2(commandBuffer, &dependency);
            VkAccelerationStructureBuildRangeInfoKHR tlasRange{};
            tlasRange.primitiveCount = instanceCount;
            const VkAccelerationStructureBuildRangeInfoKHR* range = &tlasRange;
            vkCmdBuildAccelerationStructuresKHR(commandBuffer, 1, &tlasBuild, &range);
            VkMemoryBarrier2 traversalReady{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            traversalReady.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            traversalReady.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            traversalReady.dstStageMask =
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            traversalReady.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            VkDependencyInfo traversalDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            traversalDependency.memoryBarrierCount = 1;
            traversalDependency.pMemoryBarriers = &traversalReady;
            vkCmdPipelineBarrier2(commandBuffer, &traversalDependency);
            operation = vkEndCommandBuffer(commandBuffer);
            if (operation == VK_SUCCESS) {
                operation = submitAndWait(commandBuffer);
            }
        }
        if (tlasScratch != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, tlasScratch, tlasScratchAllocation);
        }
        if (instanceStaging != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, instanceStaging, instanceStagingAllocation);
        }
    }

    if (compactQuery != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device_, compactQuery, nullptr);
    }
    if (commandPool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, commandPool, nullptr);
    }
    if (scratch != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator_, scratch, scratchAllocation);
    }
    if (operation != VK_SUCCESS) {
        for (GpuScene::AccelerationStructure& blas : compacted) {
            if (blas.handle != VK_NULL_HANDLE) {
                vkDestroyAccelerationStructureKHR(device_, blas.handle, nullptr);
            }
            if (blas.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, blas.buffer, blas.allocation);
            }
        }
        if (scene.tlas.handle != VK_NULL_HANDLE) {
            vkDestroyAccelerationStructureKHR(device_, scene.tlas.handle, nullptr);
        }
        if (scene.tlas.buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, scene.tlas.buffer, scene.tlas.allocation);
        }
        for (GpuScene::AccelerationStructure& blas : scene.blas) {
            if (blas.handle != VK_NULL_HANDLE) {
                vkDestroyAccelerationStructureKHR(device_, blas.handle, nullptr);
            }
            if (blas.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, blas.buffer, blas.allocation);
            }
        }
        scene.blas.clear();
        if (scene.rtInstanceBuffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, scene.rtInstanceBuffer, scene.rtInstanceAllocation);
            scene.rtInstanceBuffer = VK_NULL_HANDLE;
        }
        scene.tlasAddress = 0;
        scene.tlasInstanceCount = 0;
        if (scene.rtGeometryBuffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, scene.rtGeometryBuffer, scene.rtGeometryAllocation);
            scene.rtGeometryBuffer = VK_NULL_HANDLE;
        }
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          resultMessage("building scene acceleration structures", operation)});
    }
    return {};
}

std::expected<void, RendererError> VulkanContext::createUploadInfrastructure() {
    uploadStagingCapacity_ = static_cast<VkDeviceSize>(config_.streaming.stagingBytes);
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = uploadStagingCapacity_;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    VmaAllocationInfo mapped{};
    VkResult result = vmaCreateBuffer(allocator_, &bufferInfo, &allocationInfo, &uploadStagingBuffer_,
                                      &uploadStagingAllocation_, &mapped);
    if (result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("allocating persistent upload ring", result)});
    }
    uploadStagingMapped_ = mapped.pMappedData;
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, uploadStagingBuffer_, "Persistent 256 MiB upload ring");

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = graphicsFamily_;
    result = vkCreateCommandPool(device_, &poolInfo, nullptr, &uploadCommandPool_);
    if (result != VK_SUCCESS) {
        vmaDestroyBuffer(allocator_, uploadStagingBuffer_, uploadStagingAllocation_);
        uploadStagingBuffer_ = VK_NULL_HANDLE;
        uploadStagingAllocation_ = VK_NULL_HANDLE;
        uploadStagingMapped_ = nullptr;
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             resultMessage("creating reusable upload command pool", result)});
    }
    poolInfo.queueFamilyIndex = transferFamily_;
    result = vkCreateCommandPool(device_, &poolInfo, nullptr, &streamingCommandPool_);
    if (result != VK_SUCCESS) {
        vkDestroyCommandPool(device_, uploadCommandPool_, nullptr);
        uploadCommandPool_ = VK_NULL_HANDLE;
        vmaDestroyBuffer(allocator_, uploadStagingBuffer_, uploadStagingAllocation_);
        uploadStagingBuffer_ = VK_NULL_HANDLE;
        uploadStagingAllocation_ = VK_NULL_HANDLE;
        uploadStagingMapped_ = nullptr;
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          resultMessage("creating transfer streaming command pool", result)});
    }
    return {};
}

std::expected<VkDeviceSize, RendererError> VulkanContext::reserveUploadStaging(VkDeviceSize bytes,
                                                                               VkDeviceSize alignment) {
    if (bytes == 0 || bytes > uploadStagingCapacity_) {
        return std::unexpected(RendererError{RendererErrorCode::AssetFailure,
                                             "upload batch exceeds the persistent staging-ring capacity"});
    }
    VkDeviceSize offset = alignUp(uploadStagingHead_, std::max<VkDeviceSize>(alignment, 1));
    if (offset > uploadStagingCapacity_ || bytes > uploadStagingCapacity_ - offset) {
        if (pendingUploadTimelineValue_ != 0) {
            VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wait.semaphoreCount = 1;
            wait.pSemaphores = &pendingUploadTimeline_;
            wait.pValues = &pendingUploadTimelineValue_;
            const VkResult result = vkWaitSemaphores(device_, &wait, UINT64_MAX);
            if (result != VK_SUCCESS) {
                return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                     resultMessage("waiting for upload-ring wrap", result)});
            }
        }
        if (const VkResult result = vkResetCommandPool(device_, uploadCommandPool_, 0);
            result != VK_SUCCESS) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("resetting upload command pool", result)});
        }
        if (const VkResult result = vkResetCommandPool(device_, streamingCommandPool_, 0);
            result != VK_SUCCESS) {
            return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                                 resultMessage("resetting streaming command pool", result)});
        }
        uploadStagingHead_ = 0;
        pendingUploadTimelineValue_ = 0;
        pendingUploadTimeline_ = VK_NULL_HANDLE;
        offset = 0;
    }
    uploadStagingHead_ = offset + bytes;
    return offset;
}

std::expected<void, RendererError>
VulkanContext::createInfrastructure(const VkPhysicalDeviceDescriptorHeapPropertiesEXT& properties,
                                    const RendererCapabilities& capabilities, std::uint32_t, std::uint32_t,
                                    std::uint32_t) {
    VmaVulkanFunctions vulkanFunctions{};
    vulkanFunctions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vulkanFunctions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (capabilities.memoryBudget) {
        allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    }
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_4;
    allocatorInfo.instance = instance_;
    allocatorInfo.physicalDevice = physicalDevice_;
    allocatorInfo.device = device_;
    allocatorInfo.pVulkanFunctions = &vulkanFunctions;
    if (const VkResult result = vmaCreateAllocator(&allocatorInfo, &allocator_); result != VK_SUCCESS) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          "vmaCreateAllocator failed with VkResult " + std::to_string(result),
                          capabilities.deviceName, capabilities.driverVersion});
    }

    auto createTimeline = [&](VkSemaphore& semaphore) -> VkResult {
        VkSemaphoreTypeCreateInfo timelineInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        timelineInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        timelineInfo.initialValue = 0;
        VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        semaphoreInfo.pNext = &timelineInfo;
        return vkCreateSemaphore(device_, &semaphoreInfo, nullptr, &semaphore);
    };
    if (createTimeline(graphicsTimeline_) != VK_SUCCESS || createTimeline(computeTimeline_) != VK_SUCCESS ||
        createTimeline(transferTimeline_) != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "failed to create queue timeline semaphores",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    nameObject(device_, VK_OBJECT_TYPE_SEMAPHORE, graphicsTimeline_, "Graphics timeline");
    nameObject(device_, VK_OBJECT_TYPE_SEMAPHORE, computeTimeline_, "Compute timeline");
    nameObject(device_, VK_OBJECT_TYPE_SEMAPHORE, transferTimeline_, "Transfer timeline");
    VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryInfo.queryCount = static_cast<std::uint32_t>(frames_.size()) * kFrameTimestampCount;
    if (vkCreateQueryPool(device_, &queryInfo, nullptr, &timestampQueryPool_) != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "failed to create the per-frame timestamp query pool",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    nameObject(device_, VK_OBJECT_TYPE_QUERY_POOL, timestampQueryPool_, "Frame GPU timestamps");
    queryInfo.queryCount = static_cast<std::uint32_t>(frames_.size()) * kGiPassTimestampCapacity;
    if (vkCreateQueryPool(device_, &queryInfo, nullptr, &giPassQueryPool_) != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "failed to create the GI pass timestamp query pool",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    nameObject(device_, VK_OBJECT_TYPE_QUERY_POOL, giPassQueryPool_, "GI pass GPU timestamps");

    auto createHeap = [&](GpuHeap& heap, std::uint64_t size, std::uint64_t alignment,
                          std::uint64_t reservedOffset, std::uint64_t reservedSize) -> VkResult {
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = size;
        bufferInfo.usage = VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT |
                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const std::array queueFamilies{graphicsFamily_, transferFamily_};
        if (graphicsFamily_ != transferFamily_) {
            bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
            bufferInfo.queueFamilyIndexCount = static_cast<std::uint32_t>(queueFamilies.size());
            bufferInfo.pQueueFamilyIndices = queueFamilies.data();
        } else {
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        }
        VmaAllocationCreateInfo allocationInfo{};
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        const VkResult result = vmaCreateBufferWithAlignment(
            allocator_, &bufferInfo, &allocationInfo, alignment, &heap.buffer, &heap.allocation, nullptr);
        if (result != VK_SUCCESS) {
            return result;
        }
        VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        addressInfo.buffer = heap.buffer;
        const VkDeviceAddress address = vkGetBufferDeviceAddress(device_, &addressInfo);
        if (address == 0 || address % alignment != 0) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        heap.binding.heapRange = {address, size};
        heap.binding.reservedRangeOffset = reservedOffset;
        heap.binding.reservedRangeSize = reservedSize;
        return VK_SUCCESS;
    };

    constexpr std::uint64_t kKiB = 1024;
    constexpr std::uint64_t kMiB = 1024 * kKiB;
    const std::uint64_t resourceMinimum =
        alignUp(properties.minResourceHeapReservedRange + 8 * kMiB, properties.resourceHeapAlignment);
    constexpr std::uint64_t kRequiredSamplerDescriptors = 4'000;
    const std::uint64_t samplerMinimum =
        alignUp(properties.minSamplerHeapReservedRange +
                    kRequiredSamplerDescriptors * properties.samplerDescriptorSize,
                properties.samplerHeapAlignment);
    const std::uint64_t resourceSize = std::min<std::uint64_t>(
        properties.maxResourceHeapSize, std::max<std::uint64_t>(resourceMinimum, 64 * kMiB));
    const std::uint64_t samplerSize = std::min<std::uint64_t>(
        properties.maxSamplerHeapSize, std::max<std::uint64_t>(samplerMinimum, 4 * kMiB));
    constexpr std::uint64_t kResourceTransientPerFrame = 2 * kMiB;
    constexpr std::uint64_t kSamplerTransientPerFrame = 128 * kKiB;
    const std::uint64_t resourceTransientPerFrame =
        std::min<std::uint64_t>(kResourceTransientPerFrame, resourceSize / 8);
    const std::uint64_t samplerTransientPerFrame =
        std::min<std::uint64_t>(kSamplerTransientPerFrame, samplerSize / 8);
    if (resourceSize < resourceMinimum || samplerSize < samplerMinimum) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "descriptor heap limits cannot fit the minimum arenas",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    const std::uint64_t resourceReservedOffset =
        resourceSize - resourceTransientPerFrame * 2 - properties.minResourceHeapReservedRange;
    const std::uint64_t samplerReservedOffset =
        samplerSize - samplerTransientPerFrame * 2 - properties.minSamplerHeapReservedRange;

    if (const VkResult result = createHeap(resourceHeap_, resourceSize, properties.resourceHeapAlignment,
                                           resourceReservedOffset, properties.minResourceHeapReservedRange);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "failed to allocate the device-local resource heap",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    if (const VkResult result = createHeap(samplerHeap_, samplerSize, properties.samplerHeapAlignment,
                                           samplerReservedOffset, properties.minSamplerHeapReservedRange);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "failed to allocate the device-local sampler heap",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, resourceHeap_.buffer, "Device-local resource heap");
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, samplerHeap_.buffer, "Device-local sampler heap");

    auto resourceArena =
        DescriptorHeapArena::create({.capacity = resourceSize,
                                     .reservedOffset = resourceReservedOffset,
                                     .reservedSize = properties.minResourceHeapReservedRange,
                                     .minimumAlignment = std::max(properties.imageDescriptorAlignment,
                                                                  properties.bufferDescriptorAlignment),
                                     .transientBytesPerFrame = resourceTransientPerFrame,
                                     .framesInFlight = 2});
    auto samplerArena =
        DescriptorHeapArena::create({.capacity = samplerSize,
                                     .reservedOffset = samplerReservedOffset,
                                     .reservedSize = properties.minSamplerHeapReservedRange,
                                     .minimumAlignment = properties.samplerDescriptorAlignment,
                                     .transientBytesPerFrame = samplerTransientPerFrame,
                                     .framesInFlight = 2});
    if (!resourceArena || !samplerArena) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          "failed to partition descriptor heap arenas: " +
                              (resourceArena ? samplerArena.error() : resourceArena.error()),
                          capabilities.deviceName, capabilities.driverVersion});
    }
    resourceArena_ = std::move(*resourceArena);
    samplerArena_ = std::move(*samplerArena);

    accelerationStructureDescriptorSize_ =
        vkGetPhysicalDeviceDescriptorSizeEXT(physicalDevice_, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
    resourceDescriptorStride_ = std::max({properties.bufferDescriptorSize, properties.imageDescriptorSize,
                                          accelerationStructureDescriptorSize_});
    bufferDescriptorSize_ = properties.bufferDescriptorSize;
    bufferDescriptorAlignment_ = properties.bufferDescriptorAlignment;
    imageDescriptorSize_ = properties.imageDescriptorSize;
    imageDescriptorAlignment_ = properties.imageDescriptorAlignment;
    samplerDescriptorSize_ = properties.samplerDescriptorSize;
    samplerDescriptorAlignment_ = properties.samplerDescriptorAlignment;
    auto resourceAllocation =
        resourceArena_->allocatePersistent(resourceDescriptorStride_, properties.bufferDescriptorAlignment);
    auto samplerAllocation = samplerArena_->allocatePersistent(properties.samplerDescriptorSize,
                                                               properties.samplerDescriptorAlignment);
    if (!resourceAllocation || !samplerAllocation) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          "failed to reserve descriptor-heap null slots: " +
                              (resourceAllocation ? samplerAllocation.error() : resourceAllocation.error()),
                          capabilities.deviceName, capabilities.driverVersion});
    }
    descriptorBootstrap_.resourceAllocation = *resourceAllocation;
    descriptorBootstrap_.samplerAllocation = *samplerAllocation;
    descriptorBootstrap_.resourceSize = properties.bufferDescriptorSize;
    descriptorBootstrap_.samplerSize = properties.samplerDescriptorSize;
    descriptorBootstrap_.resourceStagingOffset = 0;
    descriptorBootstrap_.samplerStagingOffset =
        alignUp(properties.bufferDescriptorSize, properties.samplerDescriptorAlignment);
    const VkDeviceSize stagingSize =
        descriptorBootstrap_.samplerStagingOffset + descriptorBootstrap_.samplerSize;

    VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    stagingInfo.size = stagingSize;
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo stagingAllocationInfo{};
    stagingAllocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    stagingAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    VmaAllocationInfo mappedStaging{};
    if (const VkResult result = vmaCreateBuffer(allocator_, &stagingInfo, &stagingAllocationInfo,
                                                &descriptorBootstrap_.stagingBuffer,
                                                &descriptorBootstrap_.stagingAllocation, &mappedStaging);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "failed to create the descriptor upload staging buffer",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, descriptorBootstrap_.stagingBuffer,
               "Descriptor bootstrap staging ring");

    VkBufferCreateInfo nullBufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    nullBufferInfo.size = 256;
    nullBufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    nullBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo nullAllocationInfo{};
    nullAllocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    nullAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    VmaAllocationInfo mappedNullBuffer{};
    if (const VkResult result = vmaCreateBuffer(
            allocator_, &nullBufferInfo, &nullAllocationInfo, &descriptorBootstrap_.nullBuffer,
            &descriptorBootstrap_.nullBufferAllocation, &mappedNullBuffer);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "failed to create the zero-filled null resource buffer",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    nameObject(device_, VK_OBJECT_TYPE_BUFFER, descriptorBootstrap_.nullBuffer,
               "Descriptor heap null resource");
    std::memset(mappedNullBuffer.pMappedData, 0, static_cast<std::size_t>(nullBufferInfo.size));
    if (vmaFlushAllocation(allocator_, descriptorBootstrap_.nullBufferAllocation, 0, VK_WHOLE_SIZE) !=
        VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "failed to flush the null resource buffer",
                                             capabilities.deviceName, capabilities.driverVersion});
    }

    VkBufferDeviceAddressInfo nullAddressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    nullAddressInfo.buffer = descriptorBootstrap_.nullBuffer;
    VkDeviceAddressRangeEXT nullRange{vkGetBufferDeviceAddress(device_, &nullAddressInfo),
                                      nullBufferInfo.size};
    if (nullRange.address == 0) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "the null resource buffer has no device address",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    VkResourceDescriptorInfoEXT nullResource{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    nullResource.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    nullResource.data.pAddressRange = &nullRange;
    auto* stagingBytes = static_cast<std::byte*>(mappedStaging.pMappedData);
    VkHostAddressRangeEXT resourceOutput{stagingBytes + descriptorBootstrap_.resourceStagingOffset,
                                         static_cast<std::size_t>(descriptorBootstrap_.resourceSize)};
    if (const VkResult result = vkWriteResourceDescriptorsEXT(device_, 1, &nullResource, &resourceOutput);
        result != VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "vkWriteResourceDescriptorsEXT failed for the null slot",
                                             capabilities.deviceName, capabilities.driverVersion});
    }

    VkSamplerCreateInfo defaultSampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    defaultSampler.magFilter = VK_FILTER_LINEAR;
    defaultSampler.minFilter = VK_FILTER_LINEAR;
    defaultSampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    defaultSampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    defaultSampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    defaultSampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    defaultSampler.maxLod = VK_LOD_CLAMP_NONE;
    VkHostAddressRangeEXT samplerOutput{stagingBytes + descriptorBootstrap_.samplerStagingOffset,
                                        static_cast<std::size_t>(descriptorBootstrap_.samplerSize)};
    if (const VkResult result = vkWriteSamplerDescriptorsEXT(device_, 1, &defaultSampler, &samplerOutput);
        result != VK_SUCCESS) {
        return std::unexpected(
            RendererError{RendererErrorCode::RuntimeFailure,
                          "vkWriteSamplerDescriptorsEXT failed for the default sampler slot",
                          capabilities.deviceName, capabilities.driverVersion});
    }
    if (vmaFlushAllocation(allocator_, descriptorBootstrap_.stagingAllocation, 0, VK_WHOLE_SIZE) !=
        VK_SUCCESS) {
        return std::unexpected(RendererError{RendererErrorCode::RuntimeFailure,
                                             "failed to flush descriptor upload staging data",
                                             capabilities.deviceName, capabilities.driverVersion});
    }
    descriptorBootstrap_.pending = true;
    return {};
}

void VulkanContext::shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        if (graphicsQueue_ != VK_NULL_HANDLE) {
            // Scene loads submit to this queue from worker threads; Vulkan requires
            // every queue operation to be externally synchronized.
            std::lock_guard queueOrderLock(queueOrderMutex_);
            vkQueueWaitIdle(graphicsQueue_);
        }
        destroySwapchain();
        destroyOverlayAtlas();
        for (FrameState& frame : frames_) {
            if (frame.frameConstants != VK_NULL_HANDLE && allocator_ != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, frame.frameConstants, frame.frameConstantsAllocation);
                frame.frameConstants = VK_NULL_HANDLE;
            }
            if (frame.frameConstantsDescriptor.size != 0 && resourceArena_) {
                [[maybe_unused]] const bool retired = resourceArena_->retire(frame.frameConstantsDescriptor, 0);
                frame.frameConstantsDescriptor = {};
            }
            if (frame.overlayQuads != VK_NULL_HANDLE && allocator_ != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, frame.overlayQuads, frame.overlayQuadsAllocation);
                frame.overlayQuads = VK_NULL_HANDLE;
            }
            if (frame.overlayQuadsDescriptor.size != 0 && resourceArena_) {
                [[maybe_unused]] const bool retired = resourceArena_->retire(frame.overlayQuadsDescriptor, 0);
                frame.overlayQuadsDescriptor = {};
            }
            if (frame.exposureReadback != VK_NULL_HANDLE && allocator_ != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, frame.exposureReadback, frame.exposureReadbackAllocation);
            }
            if (frame.imageAvailable != VK_NULL_HANDLE) {
                vkDestroySemaphore(device_, frame.imageAvailable, nullptr);
            }
            if (frame.commandPool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device_, frame.commandPool, nullptr);
            }
            frame = {};
        }
        if (graphicsTimeline_ != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, graphicsTimeline_, nullptr);
            graphicsTimeline_ = VK_NULL_HANDLE;
        }
        if (computeTimeline_ != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, computeTimeline_, nullptr);
            computeTimeline_ = VK_NULL_HANDLE;
        }
        if (transferTimeline_ != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, transferTimeline_, nullptr);
            transferTimeline_ = VK_NULL_HANDLE;
        }
        if (timestampQueryPool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_, timestampQueryPool_, nullptr);
            timestampQueryPool_ = VK_NULL_HANDLE;
        }
        if (giPassQueryPool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_, giPassQueryPool_, nullptr);
            giPassQueryPool_ = VK_NULL_HANDLE;
        }
        if (giPassSampleFrames_ != 0) {
            std::string report;
            double total = 0.0;
            for (std::size_t pass = 0; pass < giPassNames_.size(); ++pass) {
                const double average = giPassMillisecondSums_[pass] / static_cast<double>(giPassSampleFrames_);
                total += average;
                report += std::format("\n  {:7.3f} ms  {}", average, giPassNames_[pass]);
            }
            spdlog::info("Split radiance cascade passes, mean over {} frames ({:.3f} ms):{}", giPassSampleFrames_,
                         total, report);
        }
        if (smokeShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, smokeShader_, nullptr);
            smokeShader_ = VK_NULL_HANDLE;
        }
        if (visibilityTaskShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, visibilityTaskShader_, nullptr);
            visibilityTaskShader_ = VK_NULL_HANDLE;
        }
        if (visibilityMeshShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, visibilityMeshShader_, nullptr);
            visibilityMeshShader_ = VK_NULL_HANDLE;
        }
        if (visibilityFragmentShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, visibilityFragmentShader_, nullptr);
            visibilityFragmentShader_ = VK_NULL_HANDLE;
        }
        if (computeRasterShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, computeRasterShader_, nullptr);
            computeRasterShader_ = VK_NULL_HANDLE;
        }
        if (rasterResolveMeshShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, rasterResolveMeshShader_, nullptr);
            rasterResolveMeshShader_ = VK_NULL_HANDLE;
        }
        for (VkShaderEXT* shader : {&instanceCullShader_, &drawExpandShader_, &drawFinalizeShader_,
                                    &impostorMeshShader_, &impostorFragmentShader_, &instanceOcclusionShader_,
                                    &hzbBuildShader_}) {
            if (*shader != VK_NULL_HANDLE) {
                vkDestroyShaderEXT(device_, *shader, nullptr);
                *shader = VK_NULL_HANDLE;
            }
        }
        if (rasterClassifyShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, rasterClassifyShader_, nullptr);
            rasterClassifyShader_ = VK_NULL_HANDLE;
        }
        if (rasterResolveFragmentShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, rasterResolveFragmentShader_, nullptr);
            rasterResolveFragmentShader_ = VK_NULL_HANDLE;
        }
        if (pbrComputeShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, pbrComputeShader_, nullptr);
            pbrComputeShader_ = VK_NULL_HANDLE;
        }
        if (transparentSortShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, transparentSortShader_, nullptr);
            transparentSortShader_ = VK_NULL_HANDLE;
        }
        if (forwardTaskShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, forwardTaskShader_, nullptr);
            forwardTaskShader_ = VK_NULL_HANDLE;
        }
        if (forwardMeshShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, forwardMeshShader_, nullptr);
            forwardMeshShader_ = VK_NULL_HANDLE;
        }
        if (forwardFragmentShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, forwardFragmentShader_, nullptr);
            forwardFragmentShader_ = VK_NULL_HANDLE;
        }
        if (exposureHistogramShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, exposureHistogramShader_, nullptr);
            exposureHistogramShader_ = VK_NULL_HANDLE;
        }
        if (exposureReduceShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, exposureReduceShader_, nullptr);
            exposureReduceShader_ = VK_NULL_HANDLE;
        }
        if (toneMapComputeShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, toneMapComputeShader_, nullptr);
            toneMapComputeShader_ = VK_NULL_HANDLE;
        }
        if (smaaEdgesShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, smaaEdgesShader_, nullptr);
            smaaEdgesShader_ = VK_NULL_HANDLE;
        }
        if (smaaWeightsShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, smaaWeightsShader_, nullptr);
            smaaWeightsShader_ = VK_NULL_HANDLE;
        }
        if (smaaNeighborhoodShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, smaaNeighborhoodShader_, nullptr);
            smaaNeighborhoodShader_ = VK_NULL_HANDLE;
        }
        if (presentMeshShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, presentMeshShader_, nullptr);
            presentMeshShader_ = VK_NULL_HANDLE;
        }
        if (presentFragmentShader_ != VK_NULL_HANDLE) {
            vkDestroyShaderEXT(device_, presentFragmentShader_, nullptr);
            presentFragmentShader_ = VK_NULL_HANDLE;
        }
        for (VkShaderEXT* shader : {&reflectionTraceShader_, &reflectionTemporalShader_, &reflectionFilterShader_,
                                    &reflectionSecondFilterShader_,
                                    &reflectionCompositeShader_, &sunShadowShader_, &sunShadowResolveShader_,
                                    &overlayMeshShader_, &overlayFragmentShader_, &giInsertPixelsShader_,
                                    &giCountPixelsShader_,
                                    &giTraceShader_, &giCompositeShader_}) {
            if (*shader != VK_NULL_HANDLE) {
                vkDestroyShaderEXT(device_, *shader, nullptr);
                *shader = VK_NULL_HANDLE;
            }
        }
        for (auto* shaders : {&giAssignShaders_, &giInsertParentsShaders_, &giLinkShaders_, &giOffsetsShaders_,
                              &giMergeShaders_}) {
            for (VkShaderEXT& shader : *shaders) {
                if (shader != VK_NULL_HANDLE) {
                    vkDestroyShaderEXT(device_, shader, nullptr);
                    shader = VK_NULL_HANDLE;
                }
            }
        }
        if (allocator_ != VK_NULL_HANDLE) {
            for (const RetiredImageView& retired : retiredImageViews_) {
                if (retired.view != VK_NULL_HANDLE) {
                    vkDestroyImageView(device_, retired.view, nullptr);
                }
            }
            retiredImageViews_.clear();
            for (HeapAllocation& descriptor : environment_.descriptors) {
                if (descriptor.size != 0 && resourceArena_) {
                    [[maybe_unused]] const bool retired = resourceArena_->retire(descriptor, 0);
                }
            }
            for (EnvironmentImage& image : environment_.images) {
                if (image.view != VK_NULL_HANDLE) {
                    vkDestroyImageView(device_, image.view, nullptr);
                }
                if (image.image != VK_NULL_HANDLE) {
                    vmaDestroyImage(allocator_, image.image, image.allocation);
                }
            }
            environment_ = {};
            if (exposure_.descriptor.size != 0 && resourceArena_) {
                [[maybe_unused]] const bool retired = resourceArena_->retire(exposure_.descriptor, 0);
            }
            if (exposure_.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, exposure_.buffer, exposure_.allocation);
            }
            exposure_ = {};
            for (GpuScene& scene : scenes_) {
                if (scene.transparentSortDescriptor.size != 0 && resourceArena_) {
                    [[maybe_unused]] const bool retired =
                        resourceArena_->retire(scene.transparentSortDescriptor, 0);
                }
                if (scene.transparentSortBuffer != VK_NULL_HANDLE) {
                    vmaDestroyBuffer(allocator_, scene.transparentSortBuffer,
                                     scene.transparentSortAllocation);
                }
                if (scene.tlas.handle != VK_NULL_HANDLE) {
                    vkDestroyAccelerationStructureKHR(device_, scene.tlas.handle, nullptr);
                }
                if (scene.tlas.buffer != VK_NULL_HANDLE) {
                    vmaDestroyBuffer(allocator_, scene.tlas.buffer, scene.tlas.allocation);
                }
                for (GpuScene::AccelerationStructure& blas : scene.blas) {
                    if (blas.handle != VK_NULL_HANDLE) {
                        vkDestroyAccelerationStructureKHR(device_, blas.handle, nullptr);
                    }
                    if (blas.buffer != VK_NULL_HANDLE) {
                        vmaDestroyBuffer(allocator_, blas.buffer, blas.allocation);
                    }
                }
                if (scene.rtGeometryBuffer != VK_NULL_HANDLE) {
                    vmaDestroyBuffer(allocator_, scene.rtGeometryBuffer, scene.rtGeometryAllocation);
                }
                if (scene.rtInstanceBuffer != VK_NULL_HANDLE) {
                    vmaDestroyBuffer(allocator_, scene.rtInstanceBuffer, scene.rtInstanceAllocation);
                }
                for (GpuTexture& texture : scene.textures) {
                    if (texture.view != VK_NULL_HANDLE) {
                        vkDestroyImageView(device_, texture.view, nullptr);
                    }
                    if (texture.image != VK_NULL_HANDLE) {
                        vmaDestroyImage(allocator_, texture.image, texture.allocation);
                    }
                }
                for (GpuSampler& sampler : scene.samplers) {
                    [[maybe_unused]] const bool retired = samplerArena_->retire(sampler.descriptor, 0);
                }
                if (scene.buffer != VK_NULL_HANDLE) {
                    vmaDestroyBuffer(allocator_, scene.buffer, scene.allocation);
                }
            }
            scenes_.clear();
            if (descriptorBootstrap_.nullBuffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, descriptorBootstrap_.nullBuffer,
                                 descriptorBootstrap_.nullBufferAllocation);
            }
            if (descriptorBootstrap_.stagingBuffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, descriptorBootstrap_.stagingBuffer,
                                 descriptorBootstrap_.stagingAllocation);
            }
            descriptorBootstrap_ = {};
            if (uploadCommandPool_ != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device_, uploadCommandPool_, nullptr);
                uploadCommandPool_ = VK_NULL_HANDLE;
            }
            if (streamingCommandPool_ != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device_, streamingCommandPool_, nullptr);
                streamingCommandPool_ = VK_NULL_HANDLE;
            }
            if (uploadStagingBuffer_ != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, uploadStagingBuffer_, uploadStagingAllocation_);
                uploadStagingBuffer_ = VK_NULL_HANDLE;
                uploadStagingAllocation_ = VK_NULL_HANDLE;
                uploadStagingMapped_ = nullptr;
            }
            if (resourceHeap_.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, resourceHeap_.buffer, resourceHeap_.allocation);
                resourceHeap_ = {};
            }
            if (samplerHeap_.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, samplerHeap_.buffer, samplerHeap_.allocation);
                samplerHeap_ = {};
            }
            vmaDestroyAllocator(allocator_);
            allocator_ = VK_NULL_HANDLE;
        }
        resourceArena_.reset();
        samplerArena_.reset();
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        SDL_Vulkan_DestroySurface(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (debugMessenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        vkDestroyDebugUtilsMessengerEXT(instance_, debugMessenger_, nullptr);
        debugMessenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    physicalDevice_ = VK_NULL_HANDLE;
    graphicsQueue_ = VK_NULL_HANDLE;
    computeQueue_ = VK_NULL_HANDLE;
    transferQueue_ = VK_NULL_HANDLE;
    currentFrame_ = 0;
    if (freeLookCamera_.initialized) {
        constexpr float kDegrees = 180.0F / 3.14159265358979323846F;
        spdlog::info("Free-look camera: --camera {:.3f},{:.3f},{:.3f},{:.2f},{:.2f}", freeLookCamera_.position[0],
                     freeLookCamera_.position[1], freeLookCamera_.position[2],
                     freeLookCamera_.yawRadians * kDegrees, freeLookCamera_.pitchRadians * kDegrees);
    }
    freeLookCamera_ = {};
    nextGraphicsTimelineValue_ = 1;
    uploadStagingCapacity_ = 0;
    uploadStagingHead_ = 0;
    pendingUploadTimelineValue_ = 0;
    pendingUploadTimeline_ = VK_NULL_HANDLE;
    nextTransferTimelineValue_ = 1;
    pendingTransferTimelineValue_ = 0;
    lastSubmittedGraphicsTimelineValue_ = 0;
    timestampPeriodNanoseconds_ = 1.0F;
    timestampValidBits_ = 64;
    memoryProperties_ = {};
    resourceDescriptorStride_ = 0;
    bufferDescriptorSize_ = 0;
    bufferDescriptorAlignment_ = 0;
    imageDescriptorSize_ = 0;
    imageDescriptorAlignment_ = 0;
    samplerDescriptorSize_ = 0;
    samplerDescriptorAlignment_ = 0;
    cpuSubmissionSamples_.clear();
    gpuFrameSamples_.clear();
    visibilitySamples_.clear();
    pbrShadowSamples_.clear();
    reflectionSamples_.clear();
    globalIlluminationSamples_.clear();
    transparentSamples_.clear();
    exposureSamples_.clear();
    smaaSamples_.clear();
    presentationSamples_.clear();
    deviceFaultEnabled_ = false;
    swapchainDirty_ = false;
    smokeDispatched_ = false;
    exposureStateInitialized_ = false;
    exposureEv_ = 0.0F;
    validationErrorCount_.store(0, std::memory_order_relaxed);
}

} // namespace arsenal::vulkan
