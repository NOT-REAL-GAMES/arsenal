#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

namespace arsenal::platform {

class FileRangeReader {
  public:
    ~FileRangeReader();
    FileRangeReader(FileRangeReader&&) noexcept;
    FileRangeReader& operator=(FileRangeReader&&) noexcept;
    FileRangeReader(const FileRangeReader&) = delete;
    FileRangeReader& operator=(const FileRangeReader&) = delete;

    [[nodiscard]] static std::expected<std::unique_ptr<FileRangeReader>, std::string>
    open(const std::filesystem::path& path);
    [[nodiscard]] std::expected<void, std::string> read(std::uint64_t offset,
                                                       std::span<std::byte> destination) const;
    [[nodiscard]] std::uint64_t size() const;

  private:
    FileRangeReader() = default;

#ifdef _WIN32
    void* handle_{reinterpret_cast<void*>(static_cast<std::intptr_t>(-1))};
#else
    int descriptor_{-1};
#endif
    std::uint64_t size_{};
};

} // namespace arsenal::platform
