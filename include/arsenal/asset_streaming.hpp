#pragma once

#include "arsenal/asset_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace arsenal::assets {

struct PageReadResult {
    CacheChunk page;
    std::vector<std::byte> bytes;
    double ioMilliseconds{};
    double decodeMilliseconds{};
};

struct PagedAssetReadResult {
    std::vector<std::byte> bytes;
    std::uint64_t pageCount{};
    std::uint64_t storedBytes{};
    double ioMilliseconds{};
    double decodeMilliseconds{};
};

class PageReader {
  public:
    ~PageReader();
    PageReader(PageReader&&) noexcept;
    PageReader& operator=(PageReader&&) noexcept;
    PageReader(const PageReader&) = delete;
    PageReader& operator=(const PageReader&) = delete;

    [[nodiscard]] static std::expected<PageReader, std::string>
    open(const std::filesystem::path& path, CacheFile cache, std::uint32_t workerCount = 0);
    [[nodiscard]] std::future<std::expected<PageReadResult, std::string>> request(std::uint64_t pageId);
    void cancel();
    [[nodiscard]] std::size_t pendingRequests() const;

  private:
    class Impl;
    explicit PageReader(std::unique_ptr<Impl> implementation);
    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::expected<std::vector<std::byte>, std::string>
readPagedAsset(const std::filesystem::path& path, const CacheFile& cache, ChunkType type,
               std::uint64_t assetId = 0, std::uint32_t workerCount = 0);
[[nodiscard]] std::expected<PagedAssetReadResult, std::string>
readPagedAssetDetailed(const std::filesystem::path& path, const CacheFile& cache, ChunkType type,
                       std::uint64_t assetId = 0, std::uint32_t workerCount = 0);

} // namespace arsenal::assets
