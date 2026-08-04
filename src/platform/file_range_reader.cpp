#include "platform/file_range_reader.hpp"

#include <algorithm>
#include <limits>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace arsenal::platform {
namespace {

#ifdef _WIN32
[[nodiscard]] std::string windowsError(std::string_view operation, DWORD code = GetLastError()) {
    return std::string(operation) + " failed with Win32 error " + std::to_string(code);
}
#endif

} // namespace

FileRangeReader::~FileRangeReader() {
#ifdef _WIN32
    if (handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(handle_));
    }
#else
    if (descriptor_ >= 0) {
        close(descriptor_);
    }
#endif
}

FileRangeReader::FileRangeReader(FileRangeReader&& other) noexcept
    : size_(other.size_) {
#ifdef _WIN32
    handle_ = other.handle_;
    other.handle_ = INVALID_HANDLE_VALUE;
#else
    descriptor_ = other.descriptor_;
    other.descriptor_ = -1;
#endif
    other.size_ = 0;
}

FileRangeReader& FileRangeReader::operator=(FileRangeReader&& other) noexcept {
    if (this != &other) {
        this->~FileRangeReader();
        new (this) FileRangeReader(std::move(other));
    }
    return *this;
}

std::expected<std::unique_ptr<FileRangeReader>, std::string>
FileRangeReader::open(const std::filesystem::path& path) {
    auto result = std::unique_ptr<FileRangeReader>(new FileRangeReader());
#ifdef _WIN32
    result->handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN,
                                  nullptr);
    if (result->handle_ == INVALID_HANDLE_VALUE) {
        return std::unexpected(windowsError("opening " + path.string()));
    }
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(static_cast<HANDLE>(result->handle_), &size) || size.QuadPart < 0) {
        return std::unexpected(windowsError("querying " + path.string()));
    }
    result->size_ = static_cast<std::uint64_t>(size.QuadPart);
#else
    result->descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (result->descriptor_ < 0) {
        return std::unexpected("opening " + path.string() + " failed: " + std::strerror(errno));
    }
    struct stat status {};
    if (fstat(result->descriptor_, &status) != 0 || status.st_size < 0) {
        return std::unexpected("querying " + path.string() + " failed: " + std::strerror(errno));
    }
    result->size_ = static_cast<std::uint64_t>(status.st_size);
#endif
    return result;
}

std::expected<void, std::string> FileRangeReader::read(std::uint64_t offset,
                                                      std::span<std::byte> destination) const {
    if (offset > size_ || destination.size() > size_ - offset) {
        return std::unexpected("file read range lies outside the file");
    }
    std::size_t completed{};
    while (completed < destination.size()) {
#ifdef _WIN32
        const std::size_t remaining = destination.size() - completed;
        const DWORD request = static_cast<DWORD>(std::min<std::size_t>(remaining, MAXDWORD));
        const std::uint64_t position = offset + completed;
        OVERLAPPED operation{};
        operation.Offset = static_cast<DWORD>(position);
        operation.OffsetHigh = static_cast<DWORD>(position >> 32U);
        operation.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (operation.hEvent == nullptr) {
            return std::unexpected(windowsError("creating overlapped read event"));
        }
        DWORD transferred{};
        BOOL succeeded = ReadFile(static_cast<HANDLE>(handle_), destination.data() + completed, request,
                                  nullptr, &operation);
        if (!succeeded && GetLastError() == ERROR_IO_PENDING) {
            succeeded = GetOverlappedResult(static_cast<HANDLE>(handle_), &operation, &transferred, TRUE);
        } else if (succeeded) {
            succeeded = GetOverlappedResult(static_cast<HANDLE>(handle_), &operation, &transferred, TRUE);
        }
        const DWORD error = succeeded ? ERROR_SUCCESS : GetLastError();
        CloseHandle(operation.hEvent);
        if (!succeeded) {
            return std::unexpected(windowsError("reading file range", error));
        }
        if (transferred == 0) {
            return std::unexpected("file range read reached the end of the file");
        }
        completed += transferred;
#else
        const ssize_t transferred = pread(descriptor_, destination.data() + completed,
                                          destination.size() - completed,
                                          static_cast<off_t>(offset + completed));
        if (transferred < 0 && errno == EINTR) {
            continue;
        }
        if (transferred < 0) {
            return std::unexpected("reading file range failed: " + std::string(std::strerror(errno)));
        }
        if (transferred == 0) {
            return std::unexpected("file range read reached the end of the file");
        }
        completed += static_cast<std::size_t>(transferred);
#endif
    }
    return {};
}

std::uint64_t FileRangeReader::size() const { return size_; }

} // namespace arsenal::platform
