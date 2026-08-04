#pragma once

#include "arsenal/render_graph.hpp"
#include "arsenal/renderer.hpp"

#include <expected>
#include <string>
#include <vector>

namespace arsenal {

struct FramePipelineConfig {
    Extent2D outputExtent{};
    float renderScale{1.0F};
    bool animation{true};
    bool rayTracing{true};
    bool hdrPresentation{};
};

struct FramePipelinePlan {
    Extent2D internalExtent{};
    std::vector<std::string> passNames;
    CompiledRenderGraph graph;
};

[[nodiscard]] std::expected<FramePipelinePlan, std::string>
buildFramePipelinePlan(const FramePipelineConfig& config);

} // namespace arsenal
