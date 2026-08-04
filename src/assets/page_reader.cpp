#include "arsenal/asset_streaming.hpp"

#include "platform/file_range_reader.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <stop_token>
#include <thread>

#include <meshoptimizer.h>

namespace arsenal::assets {
namespace {

[[nodiscard]] std::expected<std::vector<std::byte>, std::string>
decodePage(const CacheChunk& page, std::span<const std::byte> stored) {
    if (page.uncompressedSize > std::numeric_limits<std::size_t>::max()) {
        return std::unexpected("decoded page exceeds the process address space");
    }
    if (page.codec == PageCodec::Raw) {
        if (page.uncompressedSize != stored.size()) {
            return std::unexpected("raw page stored and decoded sizes differ");
        }
        return std::vector<std::byte>(stored.begin(), stored.end());
    }

    std::vector<std::byte> decoded(static_cast<std::size_t>(page.uncompressedSize));
    const auto* source = reinterpret_cast<const unsigned char*>(stored.data());
    int result{-1};
    if (page.codec == PageCodec::MeshoptVertex) {
        result = meshopt_decodeVertexBuffer(decoded.data(), static_cast<std::size_t>(page.codecParameter0),
                                            static_cast<std::size_t>(page.codecParameter1), source,
                                            stored.size());
    } else if (page.codec == PageCodec::MeshoptIndex) {
        result = meshopt_decodeIndexBuffer(decoded.data(), static_cast<std::size_t>(page.codecParameter0),
                                           static_cast<std::size_t>(page.codecParameter1), source,
                                           stored.size());
    } else if (page.codec == PageCodec::MeshoptIndexSequence) {
        result = meshopt_decodeIndexSequence(decoded.data(), static_cast<std::size_t>(page.codecParameter0),
                                             static_cast<std::size_t>(page.codecParameter1), source,
                                             stored.size());
    } else {
        return std::unexpected("cache page uses an unknown codec");
    }
    if (result != 0) {
        return std::unexpected("meshoptimizer rejected a compressed cache page");
    }
    return decoded;
}

} // namespace

class PageReader::Impl {
  public:
    struct Task {
        CacheChunk page;
        std::promise<std::expected<PageReadResult, std::string>> promise;
    };

    std::filesystem::path path;
    CacheFile cache;
    std::unique_ptr<platform::FileRangeReader> file;
    mutable std::mutex mutex;
    std::condition_variable_any condition;
    std::deque<std::shared_ptr<Task>> tasks;
    std::vector<std::jthread> workers;
    bool cancelled{};

    void run(std::stop_token stop) {
        while (!stop.stop_requested()) {
            std::shared_ptr<Task> task;
            {
                std::unique_lock lock(mutex);
                condition.wait(lock, stop, [&] { return cancelled || !tasks.empty(); });
                if (stop.stop_requested() || cancelled) {
                    return;
                }
                task = std::move(tasks.front());
                tasks.pop_front();
            }

            const auto ioStart = std::chrono::steady_clock::now();
            std::vector<std::byte> stored(static_cast<std::size_t>(task->page.size));
            auto read = file->read(task->page.offset, stored);
            const auto ioEnd = std::chrono::steady_clock::now();
            if (!read) {
                task->promise.set_value(std::unexpected(std::move(read.error())));
                continue;
            }
            if (digest(stored) != task->page.hash) {
                task->promise.set_value(std::unexpected("cache page failed its BLAKE3 digest"));
                continue;
            }
            const auto decodeStart = std::chrono::steady_clock::now();
            auto decoded = decodePage(task->page, stored);
            const auto decodeEnd = std::chrono::steady_clock::now();
            if (!decoded) {
                task->promise.set_value(std::unexpected(std::move(decoded.error())));
                continue;
            }
            task->promise.set_value(PageReadResult{
                .page = task->page,
                .bytes = std::move(*decoded),
                .ioMilliseconds = std::chrono::duration<double, std::milli>(ioEnd - ioStart).count(),
                .decodeMilliseconds =
                    std::chrono::duration<double, std::milli>(decodeEnd - decodeStart).count(),
            });
        }
    }
};

PageReader::PageReader(std::unique_ptr<Impl> implementation) : impl_(std::move(implementation)) {}
PageReader::~PageReader() { cancel(); }
PageReader::PageReader(PageReader&&) noexcept = default;
PageReader& PageReader::operator=(PageReader&&) noexcept = default;

std::expected<PageReader, std::string> PageReader::open(const std::filesystem::path& path, CacheFile cache,
                                                       std::uint32_t workerCount) {
    auto file = platform::FileRangeReader::open(path);
    if (!file) {
        return std::unexpected(std::move(file.error()));
    }
    if (workerCount == 0) {
        const std::uint32_t hardware = std::max(1U, std::thread::hardware_concurrency());
        workerCount = std::clamp(hardware > 2 ? hardware - 2 : 2U, 2U, 8U);
    }
    auto implementation = std::make_unique<Impl>();
    implementation->path = path;
    implementation->cache = std::move(cache);
    implementation->file = std::move(*file);
    implementation->workers.reserve(workerCount);
    Impl* const pointer = implementation.get();
    for (std::uint32_t index = 0; index < workerCount; ++index) {
        implementation->workers.emplace_back([pointer](std::stop_token stop) { pointer->run(stop); });
    }
    return PageReader(std::move(implementation));
}

std::future<std::expected<PageReadResult, std::string>> PageReader::request(std::uint64_t pageId) {
    auto task = std::make_shared<Impl::Task>();
    auto future = task->promise.get_future();
    if (!impl_) {
        task->promise.set_value(std::unexpected("page reader is not open"));
        return future;
    }
    const CacheChunk* page = findPage(impl_->cache, pageId);
    if (page == nullptr) {
        task->promise.set_value(std::unexpected("cache page id does not exist"));
        return future;
    }
    task->page = *page;
    {
        std::lock_guard lock(impl_->mutex);
        if (impl_->cancelled) {
            task->promise.set_value(std::unexpected("page read was cancelled"));
            return future;
        }
        impl_->tasks.push_back(std::move(task));
    }
    impl_->condition.notify_one();
    return future;
}

void PageReader::cancel() {
    if (!impl_) {
        return;
    }
    std::deque<std::shared_ptr<Impl::Task>> pending;
    {
        std::lock_guard lock(impl_->mutex);
        if (impl_->cancelled) {
            return;
        }
        impl_->cancelled = true;
        pending.swap(impl_->tasks);
    }
    for (auto& task : pending) {
        task->promise.set_value(std::unexpected("page read was cancelled"));
    }
    for (std::jthread& worker : impl_->workers) {
        worker.request_stop();
    }
    impl_->condition.notify_all();
    impl_->workers.clear();
}

std::size_t PageReader::pendingRequests() const {
    if (!impl_) {
        return 0;
    }
    std::lock_guard lock(impl_->mutex);
    return impl_->tasks.size();
}

std::expected<PagedAssetReadResult, std::string>
readPagedAssetDetailed(const std::filesystem::path& path, const CacheFile& cache, ChunkType type,
                       std::uint64_t assetId, std::uint32_t workerCount) {
    std::vector<CacheChunk> pages;
    for (const CacheChunk& page : cache.chunks) {
        if (page.type == type && page.assetId == assetId) {
            pages.push_back(page);
        }
    }
    if (pages.empty()) {
        return std::unexpected("cache does not contain the requested paged asset");
    }
    std::ranges::sort(pages, {}, &CacheChunk::logicalOffset);
    std::uint64_t decodedSize{};
    for (const CacheChunk& page : pages) {
        if (page.logicalOffset != decodedSize ||
            page.uncompressedSize > std::numeric_limits<std::uint64_t>::max() - decodedSize) {
            return std::unexpected("cache asset pages contain a gap, overlap, or size overflow");
        }
        decodedSize += page.uncompressedSize;
    }
    if (decodedSize > std::numeric_limits<std::size_t>::max()) {
        return std::unexpected("paged asset exceeds the process address space");
    }

    auto reader = PageReader::open(path, cache, workerCount);
    if (!reader) {
        return std::unexpected(std::move(reader.error()));
    }
    std::vector<std::future<std::expected<PageReadResult, std::string>>> futures;
    futures.reserve(pages.size());
    for (const CacheChunk& page : pages) {
        futures.push_back(reader->request(page.pageId));
    }
    PagedAssetReadResult result;
    result.bytes.resize(static_cast<std::size_t>(decodedSize));
    result.pageCount = pages.size();
    for (std::size_t index = 0; index < pages.size(); ++index) {
        auto loaded = futures[index].get();
        if (!loaded) {
            reader->cancel();
            return std::unexpected("page " + std::to_string(pages[index].pageId) + ": " + loaded.error());
        }
        std::memcpy(result.bytes.data() + pages[index].logicalOffset, loaded->bytes.data(),
                    loaded->bytes.size());
        result.storedBytes += loaded->page.size;
        result.ioMilliseconds += loaded->ioMilliseconds;
        result.decodeMilliseconds += loaded->decodeMilliseconds;
    }
    return result;
}

std::expected<std::vector<std::byte>, std::string>
readPagedAsset(const std::filesystem::path& path, const CacheFile& cache, ChunkType type,
               std::uint64_t assetId, std::uint32_t workerCount) {
    auto loaded = readPagedAssetDetailed(path, cache, type, assetId, workerCount);
    if (!loaded) {
        return std::unexpected(std::move(loaded.error()));
    }
    return std::move(loaded->bytes);
}

} // namespace arsenal::assets
