#include "arsenal/asset_cache.hpp"

#include "platform/file_range_reader.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <unordered_map>

#include <blake3.h>
#include <meshoptimizer.h>

namespace arsenal::assets {
namespace {

class DigestState {
  public:
    DigestState() { blake3_hasher_init(&state_); }

    void update(std::span<const std::byte> bytes) {
        blake3_hasher_update(&state_, bytes.data(), bytes.size());
    }

    [[nodiscard]] Digest finish() const {
        Digest output{};
        blake3_hasher_finalize(&state_, reinterpret_cast<std::uint8_t*>(output.data()), output.size());
        return output;
    }

  private:
    blake3_hasher state_{};
};

[[nodiscard]] bool validHeader(const CacheHeader& header) {
    return header.magic == kCacheMagic && header.version == kCacheVersion && header.endian == kEndianMarker &&
           header.headerSize == sizeof(CacheHeader);
}

[[nodiscard]] std::uint64_t alignUp(std::uint64_t value, std::uint64_t alignment) {
    const std::uint64_t remainder = value % alignment;
    return remainder == 0 ? value : value + alignment - remainder;
}

[[nodiscard]] Digest tableDigest(std::span<const CacheChunk> chunks,
                                 std::span<const std::uint64_t> dependencies) {
    DigestState state;
    state.update(std::as_bytes(chunks));
    state.update(std::as_bytes(dependencies));
    return state.finish();
}

[[nodiscard]] bool knownCodec(PageCodec codec) {
    return codec == PageCodec::Raw || codec == PageCodec::MeshoptVertex ||
           codec == PageCodec::MeshoptIndex || codec == PageCodec::MeshoptIndexSequence;
}

[[nodiscard]] std::expected<std::vector<std::byte>, std::string>
decodePageBytes(const CacheChunk& page, std::span<const std::byte> stored) {
    if (page.uncompressedSize > std::numeric_limits<std::size_t>::max()) {
        return std::unexpected("decoded cache page exceeds the process address space");
    }
    if (page.codec == PageCodec::Raw) {
        if (page.uncompressedSize != stored.size()) {
            return std::unexpected("raw cache page has inconsistent sizes");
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
    }
    if (result != 0) {
        return std::unexpected("meshoptimizer rejected a compressed cache page");
    }
    return decoded;
}

[[nodiscard]] std::expected<void, std::string> replaceFile(const std::filesystem::path& temporary,
                                                           const std::filesystem::path& output) {
    const std::filesystem::path backup = output.string() + ".bak";
    std::error_code error;
    std::filesystem::remove(backup, error);
    error.clear();

    const bool hadOutput = std::filesystem::exists(output, error);
    if (error) {
        return std::unexpected("unable to inspect existing cache: " + error.message());
    }
    if (hadOutput) {
        std::filesystem::rename(output, backup, error);
        if (error) {
            return std::unexpected("unable to preserve existing cache: " + error.message());
        }
    }

    std::filesystem::rename(temporary, output, error);
    if (error) {
        if (hadOutput) {
            std::error_code restoreError;
            std::filesystem::rename(backup, output, restoreError);
        }
        return std::unexpected("unable to finalize cache: " + error.message());
    }
    if (hadOutput) {
        std::filesystem::remove(backup, error);
    }
    return {};
}

} // namespace

Digest digest(std::span<const std::byte> bytes) {
    DigestState state;
    state.update(bytes);
    return state.finish();
}

std::string digestString(const Digest& value) {
    std::ostringstream stream;
    stream << std::hex << std::setfill('0');
    for (const std::byte byte : value) {
        stream << std::setw(2) << static_cast<unsigned>(std::to_integer<std::uint8_t>(byte));
    }
    return stream.str();
}

std::expected<CacheFile, std::string> inspect(const std::filesystem::path& path) {
    auto reader = platform::FileRangeReader::open(path);
    if (!reader) {
        return std::unexpected(std::move(reader.error()));
    }

    CacheFile file;
    if (auto result = (*reader)->read(0, std::as_writable_bytes(std::span{&file.header, 1})); !result) {
        return std::unexpected("unable to read Arsenal cache header: " + result.error());
    }
    if (!validHeader(file.header)) {
        return std::unexpected("invalid or unsupported Arsenal cache version " +
                               std::to_string(file.header.version) + "; expected " +
                               std::to_string(kCacheVersion));
    }
    if (file.header.chunkCount > 1'000'000ULL) {
        return std::unexpected("cache page count is unreasonable");
    }

    const std::uint64_t fileSize = (*reader)->size();
    if (file.header.fileSize != fileSize) {
        return std::unexpected("cache file size does not match its manifest");
    }
    if (file.header.chunkTableOffset < sizeof(CacheHeader) ||
        file.header.chunkCount > (std::numeric_limits<std::uint64_t>::max() / sizeof(CacheChunk)) ||
        file.header.chunkTableOffset > fileSize ||
        file.header.chunkCount * sizeof(CacheChunk) > fileSize - file.header.chunkTableOffset) {
        return std::unexpected("cache page table lies outside the file");
    }
    file.chunks.resize(static_cast<std::size_t>(file.header.chunkCount));
    if (auto result = (*reader)->read(file.header.chunkTableOffset, std::as_writable_bytes(std::span{file.chunks}));
        !result) {
        return std::unexpected("cache page table is truncated: " + result.error());
    }
    if (file.header.dependencyCount > 4'000'000ULL ||
        file.header.dependencyCount > std::numeric_limits<std::size_t>::max() ||
        file.header.dependencyTableOffset > fileSize ||
        file.header.dependencyCount >
            (fileSize - file.header.dependencyTableOffset) / sizeof(std::uint64_t)) {
        return std::unexpected("cache dependency table lies outside the file");
    }
    file.dependencies.resize(static_cast<std::size_t>(file.header.dependencyCount));
    if (!file.dependencies.empty()) {
        if (auto result = (*reader)->read(file.header.dependencyTableOffset,
                                          std::as_writable_bytes(std::span{file.dependencies}));
            !result) {
            return std::unexpected("cache dependency table is truncated: " + result.error());
        }
    }
    if (tableDigest(file.chunks, file.dependencies) != file.header.contentHash) {
        return std::unexpected("cache manifest failed its BLAKE3 digest");
    }

    const std::uint64_t payloadStart =
        alignUp(file.header.dependencyTableOffset + file.header.dependencyCount * sizeof(std::uint64_t),
                kCachePageAlignment);
    std::set<std::uint64_t> pageIds;
    std::unordered_map<std::uint64_t, std::size_t> pageIndices;
    pageIndices.reserve(file.chunks.size());
    for (std::size_t pageIndex = 0; pageIndex < file.chunks.size(); ++pageIndex) {
        const CacheChunk& page = file.chunks[pageIndex];
        if (!knownCodec(page.codec) || page.offset < payloadStart ||
            page.offset % kCachePageAlignment != 0 || page.offset > fileSize ||
            page.size > fileSize - page.offset || page.size > kMaximumCachePageBytes ||
            page.uncompressedSize > kMaximumCachePageBytes || !pageIds.insert(page.pageId).second ||
            page.dependencyOffset > file.dependencies.size() ||
            page.dependencyCount > file.dependencies.size() - page.dependencyOffset) {
            return std::unexpected("cache page has invalid metadata, range, or alignment");
        }
        pageIndices.emplace(page.pageId, pageIndex);
    }
    std::vector<CacheChunk> ordered = file.chunks;
    std::ranges::sort(ordered, {}, &CacheChunk::offset);
    for (std::size_t index = 1; index < ordered.size(); ++index) {
        if (ordered[index - 1].size > ordered[index].offset - ordered[index - 1].offset) {
            return std::unexpected("cache pages overlap");
        }
    }
    if (findPage(file, file.header.manifestPageId) == nullptr) {
        return std::unexpected("cache manifest page id does not exist");
    }
    for (const CacheChunk& page : file.chunks) {
        const auto dependencies = std::span{file.dependencies}.subspan(
            static_cast<std::size_t>(page.dependencyOffset), page.dependencyCount);
        for (const std::uint64_t dependency : dependencies) {
            if (dependency == page.pageId || !pageIndices.contains(dependency)) {
                return std::unexpected("cache page has an invalid dependency");
            }
        }
    }
    std::vector<std::uint8_t> dependencyState(file.chunks.size());
    const std::function<bool(std::size_t)> hasDependencyCycle = [&](std::size_t pageIndex) {
        if (dependencyState[pageIndex] == 1) {
            return true;
        }
        if (dependencyState[pageIndex] == 2) {
            return false;
        }
        dependencyState[pageIndex] = 1;
        const CacheChunk& page = file.chunks[pageIndex];
        const auto dependencies = std::span{file.dependencies}.subspan(
            static_cast<std::size_t>(page.dependencyOffset), page.dependencyCount);
        for (const std::uint64_t dependency : dependencies) {
            if (hasDependencyCycle(pageIndices.at(dependency))) {
                return true;
            }
        }
        dependencyState[pageIndex] = 2;
        return false;
    };
    for (std::size_t pageIndex = 0; pageIndex < file.chunks.size(); ++pageIndex) {
        if (hasDependencyCycle(pageIndex)) {
            return std::unexpected("cache page dependency graph contains a cycle");
        }
    }
    return file;
}

std::expected<std::vector<std::byte>, std::string> readPage(const std::filesystem::path& path,
                                                           const CacheChunk& page) {
    auto reader = platform::FileRangeReader::open(path);
    if (!reader) {
        return std::unexpected(std::move(reader.error()));
    }
    std::vector<std::byte> stored(static_cast<std::size_t>(page.size));
    if (auto result = (*reader)->read(page.offset, stored); !result) {
        return std::unexpected(std::move(result.error()));
    }
    if (digest(stored) != page.hash) {
        return std::unexpected("cache page failed its BLAKE3 digest");
    }
    return decodePageBytes(page, stored);
}

const CacheChunk* findPage(const CacheFile& file, std::uint64_t pageId) {
    const auto found = std::ranges::find(file.chunks, pageId, &CacheChunk::pageId);
    return found == file.chunks.end() ? nullptr : &*found;
}

std::expected<void, std::string> write(const std::filesystem::path& output,
                                       std::span<const ChunkPayload> payloads, const Digest& sourceHash) {
    if (payloads.empty()) {
        return std::unexpected("a cache must contain at least one chunk");
    }

    std::vector<ChunkPayload> pages;
    for (const ChunkPayload& payload : payloads) {
        if (payload.bytes.size() <= kMaximumCachePageBytes) {
            pages.push_back(payload);
            continue;
        }
        if (payload.codec != PageCodec::Raw || !payload.dependencies.empty()) {
            return std::unexpected("oversized compressed or dependent payload must be paginated by its producer");
        }
        std::size_t consumed{};
        while (consumed < payload.bytes.size()) {
            const std::size_t count = std::min<std::size_t>(kMaximumCachePageBytes,
                                                            payload.bytes.size() - consumed);
            ChunkPayload page = payload;
            page.bytes = payload.bytes.subspan(consumed, count);
            page.logicalOffset = payload.logicalOffset + consumed;
            page.uncompressedSize = count;
            pages.push_back(page);
            consumed += count;
        }
    }

    CacheHeader header;
    header.sourceHash = sourceHash;
    header.chunkCount = pages.size();
    header.dependencyTableOffset =
        header.chunkTableOffset + header.chunkCount * static_cast<std::uint64_t>(sizeof(CacheChunk));

    std::vector<CacheChunk> chunks(pages.size());
    std::vector<std::uint64_t> dependencies;
    for (const ChunkPayload& payload : pages) {
        dependencies.insert(dependencies.end(), payload.dependencies.begin(), payload.dependencies.end());
    }
    header.dependencyCount = dependencies.size();
    std::uint64_t nextOffset =
        alignUp(header.dependencyTableOffset + header.dependencyCount * sizeof(std::uint64_t),
                kCachePageAlignment);
    for (std::size_t index = 0; index < pages.size(); ++index) {
        if (pages[index].bytes.size() > kMaximumCachePageBytes ||
            (pages[index].uncompressedSize != 0 &&
             pages[index].uncompressedSize > kMaximumCachePageBytes)) {
            return std::unexpected("cache payload exceeds the maximum page size");
        }
        chunks[index].type = pages[index].type;
        chunks[index].codec = pages[index].codec;
        chunks[index].flags = pages[index].flags;
        chunks[index].priority = pages[index].priority;
        chunks[index].pageId = index;
        chunks[index].assetId = pages[index].assetId;
        chunks[index].logicalOffset = pages[index].logicalOffset;
        chunks[index].offset = nextOffset;
        chunks[index].size = pages[index].bytes.size();
        chunks[index].uncompressedSize = pages[index].uncompressedSize == 0
                                             ? pages[index].bytes.size()
                                             : pages[index].uncompressedSize;
        chunks[index].dependencyOffset = index == 0
                                             ? 0
                                             : chunks[index - 1].dependencyOffset +
                                                   chunks[index - 1].dependencyCount;
        chunks[index].dependencyCount = static_cast<std::uint32_t>(pages[index].dependencies.size());
        chunks[index].hash = digest(pages[index].bytes);
        chunks[index].codecParameter0 = pages[index].codecParameter0;
        chunks[index].codecParameter1 = pages[index].codecParameter1;
        nextOffset = alignUp(nextOffset + chunks[index].size, kCachePageAlignment);
    }
    header.manifestPageId = 0;
    if (const auto manifest = std::ranges::find(chunks, ChunkType::Scene, &CacheChunk::type);
        manifest != chunks.end()) {
        header.manifestPageId = manifest->pageId;
    }
    header.fileSize = chunks.back().offset + chunks.back().size;
    header.contentHash = tableDigest(chunks, dependencies);

    if (const auto parent = output.parent_path(); !parent.empty()) {
        std::error_code error;
        std::filesystem::create_directories(parent, error);
        if (error) {
            return std::unexpected("unable to create output directory: " + error.message());
        }
    }

    const std::filesystem::path temporary = output.string() + ".tmp";
    std::error_code removeError;
    std::filesystem::remove(temporary, removeError);
    std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
    if (!stream) {
        return std::unexpected("unable to create cache: " + temporary.string());
    }
    stream.write(reinterpret_cast<const char*>(&header), sizeof(header));
    stream.write(reinterpret_cast<const char*>(chunks.data()),
                 static_cast<std::streamsize>(chunks.size() * sizeof(CacheChunk)));
    stream.write(reinterpret_cast<const char*>(dependencies.data()),
                 static_cast<std::streamsize>(dependencies.size() * sizeof(std::uint64_t)));
    for (std::size_t index = 0; index < pages.size(); ++index) {
        stream.seekp(static_cast<std::streamoff>(chunks[index].offset));
        stream.write(reinterpret_cast<const char*>(pages[index].bytes.data()),
                     static_cast<std::streamsize>(pages[index].bytes.size()));
    }
    stream.close();
    if (!stream) {
        return std::unexpected("failed while writing cache");
    }
    return replaceFile(temporary, output);
}

std::expected<void, std::string> writeSingleChunk(const std::filesystem::path& output, ChunkType type,
                                                  std::span<const std::byte> payload,
                                                  const Digest& sourceHash) {
    const ChunkPayload chunk{type, 0, payload};
    return write(output, std::span{&chunk, 1}, sourceHash);
}

} // namespace arsenal::assets
