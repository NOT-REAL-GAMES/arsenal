#pragma once

#include <cstdint>
#include <expected>
#include <limits>
#include <string>
#include <vector>

namespace arsenal {

enum class QueueClass : std::uint8_t { Graphics, Compute, Transfer };
enum class GraphResourceKind : std::uint8_t { Buffer, Image };
enum class GraphAccess : std::uint8_t { Read, Write, ReadWrite };

struct GraphResourceId {
    std::uint32_t value{std::numeric_limits<std::uint32_t>::max()};
    friend bool operator==(GraphResourceId, GraphResourceId) = default;
};

struct GraphPassId {
    std::uint32_t value{std::numeric_limits<std::uint32_t>::max()};
    friend bool operator==(GraphPassId, GraphPassId) = default;
};

struct GraphResourceDesc {
    std::string name;
    GraphResourceKind kind{GraphResourceKind::Buffer};
    std::uint64_t size{};
    std::uint64_t alignment{1};
    bool transient{true};
};

struct GraphResourceUse {
    GraphResourceId resource;
    GraphAccess access{GraphAccess::Read};
    std::uint64_t stageMask{};
    std::uint64_t accessMask{};
    std::uint32_t layout{};
};

struct GraphPassDesc {
    std::string name;
    QueueClass queue{QueueClass::Graphics};
    std::vector<GraphResourceUse> resources;
};

struct GraphBarrier {
    GraphResourceId resource;
    GraphPassId before;
    GraphPassId after;
    QueueClass sourceQueue{};
    QueueClass destinationQueue{};
    std::uint64_t sourceStageMask{};
    std::uint64_t destinationStageMask{};
    std::uint64_t sourceAccessMask{};
    std::uint64_t destinationAccessMask{};
    std::uint32_t oldLayout{};
    std::uint32_t newLayout{};
};

struct GraphAllocation {
    GraphResourceId resource;
    std::uint64_t offset{};
    std::uint64_t size{};
};

struct CompiledRenderGraph {
    std::vector<GraphPassId> orderedPasses;
    std::vector<GraphBarrier> barriers;
    std::vector<GraphAllocation> transientAllocations;
    std::uint64_t transientBytes{};
};

class RenderGraph {
  public:
    [[nodiscard]] GraphResourceId addResource(GraphResourceDesc resource);
    [[nodiscard]] GraphPassId addPass(GraphPassDesc pass);
    [[nodiscard]] std::expected<CompiledRenderGraph, std::string> compile() const;
    void clear();

  private:
    std::vector<GraphResourceDesc> resources_;
    std::vector<GraphPassDesc> passes_;
};

} // namespace arsenal
