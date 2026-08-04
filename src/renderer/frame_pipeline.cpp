#include "arsenal/frame_pipeline.hpp"

#include <algorithm>
#include <cmath>

namespace arsenal {
namespace {

constexpr std::uint64_t kStageCompute = 1ULL << 0U;
constexpr std::uint64_t kStageAcceleration = 1ULL << 1U;
constexpr std::uint64_t kStageMesh = 1ULL << 2U;
constexpr std::uint64_t kStageFragment = 1ULL << 3U;
constexpr std::uint64_t kStageTransfer = 1ULL << 4U;
constexpr std::uint64_t kRead = 1ULL << 0U;
constexpr std::uint64_t kWrite = 1ULL << 1U;
constexpr std::uint32_t kGeneral = 1;
constexpr std::uint32_t kColorAttachment = 2;
constexpr std::uint32_t kDepthAttachment = 3;
constexpr std::uint32_t kPresent = 4;

[[nodiscard]] GraphResourceUse read(GraphResourceId resource, std::uint64_t stage = kStageCompute,
                                    std::uint32_t layout = kGeneral) {
    return {resource, GraphAccess::Read, stage, kRead, layout};
}

[[nodiscard]] GraphResourceUse write(GraphResourceId resource, std::uint64_t stage = kStageCompute,
                                     std::uint32_t layout = kGeneral) {
    return {resource, GraphAccess::Write, stage, kWrite, layout};
}

[[nodiscard]] GraphResourceUse readWrite(GraphResourceId resource, std::uint64_t stage = kStageCompute,
                                         std::uint32_t layout = kGeneral) {
    return {resource, GraphAccess::ReadWrite, stage, kRead | kWrite, layout};
}

} // namespace

std::expected<FramePipelinePlan, std::string> buildFramePipelinePlan(const FramePipelineConfig& config) {
    if (config.outputExtent.width == 0 || config.outputExtent.height == 0 ||
        !std::isfinite(config.renderScale) || config.renderScale < 0.67F || config.renderScale > 1.0F) {
        return std::unexpected("frame-pipeline extent or render scale is invalid");
    }

    FramePipelinePlan plan;
    plan.internalExtent.width =
        std::max(1U, static_cast<std::uint32_t>(std::ceil(static_cast<double>(config.outputExtent.width) *
                                                          static_cast<double>(config.renderScale))));
    plan.internalExtent.height =
        std::max(1U, static_cast<std::uint32_t>(std::ceil(static_cast<double>(config.outputExtent.height) *
                                                          static_cast<double>(config.renderScale))));
    const std::uint64_t pixels =
        static_cast<std::uint64_t>(plan.internalExtent.width) * plan.internalExtent.height;
    const std::uint64_t outputPixels =
        static_cast<std::uint64_t>(config.outputExtent.width) * config.outputExtent.height;

    RenderGraph graph;
    const auto scene = graph.addResource({"gpu-scene", GraphResourceKind::Buffer, 64ULL << 20U, 256, false});
    const auto deformed =
        graph.addResource({"deformed-vertices", GraphResourceKind::Buffer, 64ULL << 20U, 256, true});
    const auto tlas = graph.addResource({"tlas", GraphResourceKind::Buffer, 16ULL << 20U, 256, false});
    const auto previousHiz =
        graph.addResource({"previous-hiz", GraphResourceKind::Image, pixels * 2, 4096, false});
    const auto drawList =
        graph.addResource({"mesh-task-list", GraphResourceKind::Buffer, 16ULL << 20U, 256, true});
    const auto visibility =
        graph.addResource({"visibility", GraphResourceKind::Image, pixels * 8, 4096, true});
    const auto depth =
        graph.addResource({"reverse-z-depth", GraphResourceKind::Image, pixels * 4, 4096, true});
    const auto hiz = graph.addResource({"hiz", GraphResourceKind::Image, pixels * 3, 4096, true});
    const auto clusters =
        graph.addResource({"light-clusters", GraphResourceKind::Buffer, 8ULL << 20U, 256, true});
    const auto hdr = graph.addResource({"hdr-color", GraphResourceKind::Image, pixels * 8, 4096, true});
    const auto surface =
        graph.addResource({"surface-data", GraphResourceKind::Image, pixels * 8, 4096, true});
    const auto motion =
        graph.addResource({"motion-vectors", GraphResourceKind::Image, pixels * 4, 4096, true});
    const auto shadow = graph.addResource({"rt-shadow", GraphResourceKind::Image, pixels, 4096, true});
    const auto reflection =
        graph.addResource({"rt-reflection", GraphResourceKind::Image, (pixels / 2) * 8, 4096, true});
    const auto upscaled =
        graph.addResource({"upscaled-hdr", GraphResourceKind::Image, outputPixels * 8, 4096, true});
    const auto displayLinear =
        graph.addResource({"display-linear", GraphResourceKind::Image, outputPixels * 8, 4096, true});
    const auto smaaEdges =
        graph.addResource({"smaa-edges", GraphResourceKind::Image, outputPixels * 8, 4096, true});
    const auto smaaWeights =
        graph.addResource({"smaa-weights", GraphResourceKind::Image, outputPixels * 8, 4096, true});
    const auto smaaResolved =
        graph.addResource({"smaa-resolved", GraphResourceKind::Image, outputPixels * 8, 4096, true});
    const auto swapchain =
        graph.addResource({"swapchain", GraphResourceKind::Image, outputPixels * 4, 4096, false});

    auto addPass = [&](GraphPassDesc pass) {
        plan.passNames.push_back(pass.name);
        [[maybe_unused]] const GraphPassId id = graph.addPass(std::move(pass));
    };

    if (config.animation) {
        addPass({"animation-skin-morph", QueueClass::Compute, {read(scene), write(deformed)}});
    }
    addPass(
        {"blas-tlas-update",
         QueueClass::Compute,
         {read(config.animation ? deformed : scene, kStageAcceleration), write(tlas, kStageAcceleration)}});
    addPass({"meshlet-cull-lod", QueueClass::Compute, {read(scene), read(previousHiz), write(drawList)}});
    addPass({"visibility-raster",
             QueueClass::Graphics,
             {read(scene, kStageMesh), read(drawList, kStageMesh),
              write(visibility, kStageFragment, kColorAttachment),
              write(depth, kStageFragment, kDepthAttachment)}});
    addPass({"hiz-and-light-clusters", QueueClass::Compute, {read(depth), write(hiz), write(clusters)}});
    addPass({"material-and-lighting",
             QueueClass::Compute,
             {read(scene), read(tlas), read(visibility), read(depth), read(clusters), write(hdr),
              write(surface), write(motion)}});
    if (config.rayTracing) {
        addPass({"ray-effects-denoise",
                 QueueClass::Compute,
                 {read(tlas), read(depth), read(surface), read(motion), write(shadow), write(reflection),
                  readWrite(hdr)}});
    }
    addPass({"transparent-radix-sort", QueueClass::Compute, {read(scene), readWrite(drawList)}});
    addPass({"transparent-forward",
             QueueClass::Graphics,
             {read(scene, kStageMesh), read(depth, kStageFragment, kDepthAttachment),
              readWrite(hdr, kStageFragment, kColorAttachment)}});
    addPass({"exposure-bloom-taau",
             QueueClass::Compute,
             {read(hdr), read(depth), read(motion), write(upscaled)}});
    addPass({"display-tone-map", QueueClass::Compute, {read(upscaled), write(displayLinear)}});
    addPass({"smaa-edge-detection", QueueClass::Compute, {read(displayLinear), write(smaaEdges)}});
    addPass({"smaa-blend-weights", QueueClass::Compute, {read(smaaEdges), write(smaaWeights)}});
    addPass({"smaa-neighborhood-resolve",
             QueueClass::Compute,
             {read(displayLinear), read(smaaWeights), write(smaaResolved)}});
    addPass({config.hdrPresentation ? "debug-ui-present-hdr" : "debug-ui-present-sdr",
             QueueClass::Graphics,
             {read(smaaResolved, kStageTransfer), write(swapchain, kStageTransfer, kPresent)}});

    auto compiled = graph.compile();
    if (!compiled) {
        return std::unexpected(std::move(compiled.error()));
    }
    plan.graph = std::move(*compiled);
    return plan;
}

} // namespace arsenal
