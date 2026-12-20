// reader.h - unbuffered overlapped file reads through one completion port (S15 2.5: 10-14 GB/s with 4 MiB blocks
// and 4 or more requests in flight; 3-8 GB/s one at a time). Unbuffered means the Windows file cache is bypassed:
// offsets, sizes and buffer addresses must be multiples of 4096, and a second load reads the disk again.
// On Linux (reader_linux.cpp) the same queue is O_DIRECT files and a pool of threads that pread, with two ways
// back where direct I/O is refused; how() says which way the bytes came.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::load {

class ReadQueue {
public:
    // Opens every file (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED) on one completion port. `max_requests`
    // requests may be in flight; each is named by a tag in [0, max_requests).
#ifdef _WIN32
    static Result<std::unique_ptr<ReadQueue>> open(std::span<const std::filesystem::path> files, uint32_t max_requests);
#else
    // Linux: O_DIRECT. `direct` false takes the way of a file system that refuses it from the start (through the
    // page cache, each block dropped after its read): for the test of that way and for measurements.
    static Result<std::unique_ptr<ReadQueue>> open(std::span<const std::filesystem::path> files, uint32_t max_requests,
                                                   bool direct = true);
#endif
    ~ReadQueue();   // cancels and drains whatever is still in flight
    ReadQueue(const ReadQueue&) = delete;
    ReadQueue& operator=(const ReadQueue&) = delete;

    // Starts a read of `bytes` at `offset` of file `file` into `buffer` (all multiples of 4096). A read past the end
    // of the file completes with fewer bytes.
    Result<void> submit(uint32_t file, uint64_t offset, uint32_t bytes, void* buffer, uint32_t tag);

    struct Done {
        uint32_t tag;
        uint32_t bytes;   // bytes read
        uint32_t error;   // Win32 error code, 0 if the read succeeded
                          // (Linux: the errno)
    };
    // Waits for at least one completion and returns how many were written to `out` (up to its size).
    Result<size_t> wait(std::span<Done> out);

    uint32_t in_flight() const noexcept { return in_flight_; }

#ifndef _WIN32
    // Which way the bytes came so far, for the load report: "O_DIRECT", or what stood in for it and why.
    std::string how() const;
#endif

private:
    ReadQueue() = default;
#ifdef _WIN32
    void* port_ = nullptr;
    std::vector<void*> handles_;
    struct Request;
    std::unique_ptr<Request[]> requests_;
    uint32_t max_requests_ = 0;
    uint32_t in_flight_ = 0;
#else
    struct State;   // files, reader threads and the two lists between them and the caller (reader_linux.cpp)
    std::unique_ptr<State> state_;
    uint32_t in_flight_ = 0;
#endif
};

}  // namespace fp4::load
