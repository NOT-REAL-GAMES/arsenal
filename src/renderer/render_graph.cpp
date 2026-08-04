#include "arsenal/render_graph.hpp"

#include <algorithm>
#include <optional>
#include <set>

namespace arsenal {
namespace {

[[nodiscard]] bool writes(GraphAccess access) {
    return access == GraphAccess::Write || access == GraphAccess::ReadWrite;
}

[[nodiscard]] std::uint64_t alignUp(std::uint64_t value, std::uint64_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

} // namespace

GraphResourceId RenderGraph::addResource(GraphResourceDesc resource) {
    const auto id = GraphResourceId{static_cast<std::uint32_t>(resources_.size())};
    resources_.push_back(std::move(resource));
    return id;
}

GraphPassId RenderGraph::addPass(GraphPassDesc pass) {
    const auto id = GraphPassId{static_cast<std::uint32_t>(passes_.size())};
    passes_.push_back(std::move(pass));
    return id;
}

std::expected<CompiledRenderGraph, std::string> RenderGraph::compile() const {
    if (passes_.empty()) {
        return CompiledRenderGraph{};
    }

    const std::size_t passCount = passes_.size();
    std::vector<std::set<std::uint32_t>> edges(passCount);
    std::vector<std::uint32_t> indegree(passCount);
    std::vector<std::optional<std::uint32_t>> lastWriter(resources_.size());
    std::vector<std::vector<std::uint32_t>> readers(resources_.size());

    auto addEdge = [&](std::uint32_t before, std::uint32_t after) {
        if (before != after && edges[before].insert(after).second) {
            ++indegree[after];
        }
    };

    for (std::uint32_t passIndex = 0; passIndex < passCount; ++passIndex) {
        for (const GraphResourceUse& use : passes_[passIndex].resources) {
            if (use.resource.value >= resources_.size()) {
                return std::unexpected("pass '" + passes_[passIndex].name +
                                       "' references an invalid resource");
            }
            const std::uint32_t resource = use.resource.value;
            if (lastWriter[resource]) {
                addEdge(*lastWriter[resource], passIndex);
            }
            if (writes(use.access)) {
                for (const std::uint32_t reader : readers[resource]) {
                    addEdge(reader, passIndex);
                }
                readers[resource].clear();
                lastWriter[resource] = passIndex;
            } else {
                readers[resource].push_back(passIndex);
            }
        }
    }

    std::set<std::uint32_t> ready;
    for (std::uint32_t index = 0; index < passCount; ++index) {
        if (indegree[index] == 0) {
            ready.insert(index);
        }
    }

    CompiledRenderGraph result;
    while (!ready.empty()) {
        const std::uint32_t pass = *ready.begin();
        ready.erase(ready.begin());
        result.orderedPasses.push_back(GraphPassId{pass});
        for (const std::uint32_t dependent : edges[pass]) {
            if (--indegree[dependent] == 0) {
                ready.insert(dependent);
            }
        }
    }
    if (result.orderedPasses.size() != passCount) {
        return std::unexpected("render graph contains a dependency cycle");
    }

    struct LastUse {
        GraphPassId pass;
        QueueClass queue;
        GraphResourceUse use;
    };
    std::vector<std::optional<LastUse>> lastUse(resources_.size());
    std::vector<std::uint32_t> first(resources_.size(), std::numeric_limits<std::uint32_t>::max());
    std::vector<std::uint32_t> last(resources_.size());

    for (std::uint32_t order = 0; order < result.orderedPasses.size(); ++order) {
        const GraphPassId passId = result.orderedPasses[order];
        const GraphPassDesc& pass = passes_[passId.value];
        for (const GraphResourceUse& use : pass.resources) {
            first[use.resource.value] = std::min(first[use.resource.value], order);
            last[use.resource.value] = std::max(last[use.resource.value], order);
            if (const auto& previous = lastUse[use.resource.value]) {
                const bool hazard = writes(previous->use.access) || writes(use.access);
                const bool transition = previous->use.layout != use.layout || previous->queue != pass.queue;
                if (hazard || transition) {
                    result.barriers.push_back({use.resource, previous->pass, passId, previous->queue,
                                               pass.queue, previous->use.stageMask, use.stageMask,
                                               previous->use.accessMask, use.accessMask, previous->use.layout,
                                               use.layout});
                }
            }
            lastUse[use.resource.value] = LastUse{passId, pass.queue, use};
        }
    }

    struct ArenaBlock {
        std::uint64_t offset{};
        std::uint64_t size{};
        std::uint32_t end{};
    };
    std::vector<ArenaBlock> blocks;
    for (std::uint32_t resource = 0; resource < resources_.size(); ++resource) {
        const GraphResourceDesc& desc = resources_[resource];
        if (!desc.transient || first[resource] == std::numeric_limits<std::uint32_t>::max()) {
            continue;
        }

        std::uint64_t selected = std::numeric_limits<std::uint64_t>::max();
        for (ArenaBlock& block : blocks) {
            const std::uint64_t aligned = alignUp(block.offset, std::max<std::uint64_t>(1, desc.alignment));
            if (block.end < first[resource] && aligned + desc.size <= block.offset + block.size) {
                selected = aligned;
                block.end = last[resource];
                break;
            }
        }
        if (selected == std::numeric_limits<std::uint64_t>::max()) {
            selected = alignUp(result.transientBytes, std::max<std::uint64_t>(1, desc.alignment));
            blocks.push_back({selected, desc.size, last[resource]});
            result.transientBytes = selected + desc.size;
        }
        result.transientAllocations.push_back({GraphResourceId{resource}, selected, desc.size});
    }

    return result;
}

void RenderGraph::clear() {
    resources_.clear();
    passes_.clear();
}

} // namespace arsenal
