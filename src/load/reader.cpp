// reader.cpp - the completion-port read queue.
#include "src/load/reader.h"

#include <windows.h>

namespace fp4::load {

struct ReadQueue::Request {
    OVERLAPPED ov{};   // first member: the completion packet's OVERLAPPED* is the Request*
    uint32_t tag = 0;
    bool busy = false;
};

Result<std::unique_ptr<ReadQueue>> ReadQueue::open(std::span<const std::filesystem::path> files, uint32_t max_requests) {
    std::unique_ptr<ReadQueue> q(new ReadQueue());
    q->port_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    if (!q->port_) return fail("CreateIoCompletionPort failed ({})", GetLastError());
    for (size_t i = 0; i < files.size(); ++i) {
        HANDLE h = CreateFileW(files[i].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return fail("cannot open {} unbuffered ({})", files[i].string(), GetLastError());
        q->handles_.push_back(h);
        if (!CreateIoCompletionPort(h, q->port_, i, 0))
            return fail("cannot attach {} to the completion port ({})", files[i].string(), GetLastError());
    }
    q->max_requests_ = max_requests;
    q->requests_ = std::make_unique<Request[]>(max_requests);
    for (uint32_t i = 0; i < max_requests; ++i) q->requests_[i].tag = i;
    return q;
}

ReadQueue::~ReadQueue() {
    for (void* h : handles_) CancelIoEx(h, nullptr);
    // Every request still in flight posts a packet (completed or cancelled); its OVERLAPPED must live until then.
    while (in_flight_ > 0) {
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        OVERLAPPED* ov = nullptr;
        if (!GetQueuedCompletionStatus(port_, &bytes, &key, &ov, 5000) && !ov) break;
        --in_flight_;
    }
    for (void* h : handles_) CloseHandle(h);
    if (port_) CloseHandle(port_);
}

Result<void> ReadQueue::submit(uint32_t file, uint64_t offset, uint32_t bytes, void* buffer, uint32_t tag) {
    if (tag >= max_requests_ || requests_[tag].busy) return fail("read tag {} is not free", tag);
    if ((offset | bytes | reinterpret_cast<uintptr_t>(buffer)) & 4095)
        return fail("unbuffered read not aligned to 4096 (offset {}, {} bytes)", offset, bytes);
    Request& r = requests_[tag];
    r.ov = OVERLAPPED{};
    r.ov.Offset = static_cast<DWORD>(offset);
    r.ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    if (!ReadFile(handles_[file], buffer, bytes, nullptr, &r.ov)) {
        const DWORD e = GetLastError();
        // A read that starts at or past the end of the file fails at once; nothing is queued.
        if (e != ERROR_IO_PENDING) return fail("ReadFile at {} failed ({})", offset, e);
    }
    r.busy = true;
    ++in_flight_;
    return {};
}

Result<size_t> ReadQueue::wait(std::span<Done> out) {
    OVERLAPPED_ENTRY entries[64];
    const ULONG want = static_cast<ULONG>(out.size() < 64 ? out.size() : 64);
    ULONG got = 0;
    if (!GetQueuedCompletionStatusEx(port_, entries, want, &got, INFINITE, FALSE))
        return fail("GetQueuedCompletionStatusEx failed ({})", GetLastError());
    for (ULONG i = 0; i < got; ++i) {
        auto* r = reinterpret_cast<Request*>(entries[i].lpOverlapped);
        DWORD bytes = 0;
        uint32_t error = 0;
        if (!GetOverlappedResult(handles_[entries[i].lpCompletionKey], &r->ov, &bytes, FALSE)) {
            error = GetLastError();
            if (error == ERROR_HANDLE_EOF) error = 0;
        }
        r->busy = false;
        --in_flight_;
        out[i] = Done{r->tag, static_cast<uint32_t>(bytes), error};
    }
    return static_cast<size_t>(got);
}

}  // namespace fp4::load
