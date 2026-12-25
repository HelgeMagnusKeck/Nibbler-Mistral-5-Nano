// hold.cpp - see hold.h.
#include "src/nano/hold.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <csignal>
#include <cstring>
#include <format>
#include <utility>

#ifdef __linux__
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace fp4::nano::hold {

namespace {

template <class... A>
std::unexpected<Error> fail(std::format_string<A...> f, A&&... a) {
    return std::unexpected(Error{std::format(f, std::forward<A>(a)...)});
}

#ifdef __linux__
Result<void> cu(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return {};
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    return fail("hold: {}: {}", what, s ? s : "?");
}
struct Fd {
    int fd = -1;
    ~Fd() {
        if (fd >= 0) ::close(fd);
    }
};
struct Hello {
    unsigned long long magic = 0x3130444c4f484e4eull, bytes = 0, key = 0;   // then the key's characters
};
Result<sockaddr_un> address(const std::string& path) {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (path.empty() || path.size() >= sizeof a.sun_path) return fail("hold: socket path {}", path);
    std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
    return a;
}
bool recv_all(int fd, void* p, size_t n) {
    for (auto* c = static_cast<char*>(p); n;) {
        const ssize_t k = ::recv(fd, c, n, 0);
        if (k <= 0) return false;
        c += k, n -= static_cast<size_t>(k);
    }
    return true;
}
volatile std::sig_atomic_t g_stop = 0;
#endif

}  // namespace

#ifdef __linux__

Block::~Block() {
    if (base_) {
        const auto p = reinterpret_cast<CUdeviceptr>(base_);
        cuMemUnmap(p, bytes_);
        cuMemAddressFree(p, bytes_);
    }
    if (handle_) cuMemRelease(handle_);
}

Result<void> Block::map() {
    CUdeviceptr p = 0;
    if (auto r = cu(cuMemAddressReserve(&p, bytes_, 0, 0, 0), "address range"); !r) return r;
    if (auto r = cu(cuMemMap(p, bytes_, 0, handle_, 0), "map"); !r) {
        cuMemAddressFree(p, bytes_);
        return r;
    }
    base_ = reinterpret_cast<void*>(p);
    int dev = 0;
    cudaGetDevice(&dev);
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return cu(cuMemSetAccess(p, bytes_, &d, 1), "access");
}

Result<std::unique_ptr<Block>> Block::create(size_t bytes, std::string key) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaSetDevice(dev) != cudaSuccess) return fail("hold: no device");
    std::unique_ptr<Block> b(new Block());
    b->key_ = std::move(key);
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    size_t g = 0;
    if (auto r = cu(cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity"); !r) return std::unexpected(r.error());
    b->bytes_ = (bytes + g - 1) / g * g;
    if (auto r = cu(cuMemCreate(&b->handle_, b->bytes_, &p, 0), "allocation"); !r) return std::unexpected(r.error());
    if (auto r = b->map(); !r) return std::unexpected(r.error());
    return b;
}

Result<std::unique_ptr<Block>> Block::attach(const std::string& socket) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaSetDevice(dev) != cudaSuccess) return fail("hold: no device");
    auto a = address(socket);
    if (!a) return std::unexpected(a.error());
    Fd s{::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0)};
    if (s.fd < 0 || ::connect(s.fd, reinterpret_cast<const sockaddr*>(&*a), sizeof *a) != 0)
        return fail("hold: nobody holds weights at {} ({})", socket, std::strerror(errno));
    Hello h;
    iovec io{&h, sizeof h};
    alignas(cmsghdr) char ctl[CMSG_SPACE(sizeof(int))] = {};
    msghdr m{};
    m.msg_iov = &io, m.msg_iovlen = 1, m.msg_control = ctl, m.msg_controllen = sizeof ctl;
    Fd mem;
    if (::recvmsg(s.fd, &m, MSG_WAITALL | MSG_CMSG_CLOEXEC) != sizeof h || h.magic != Hello{}.magic || h.key > 65536) return fail("hold: {} answers something else", socket);
    for (cmsghdr* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c))
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) std::memcpy(&mem.fd, CMSG_DATA(c), sizeof(int));
    std::unique_ptr<Block> b(new Block());
    b->bytes_ = h.bytes;
    b->key_.resize(h.key);
    if (mem.fd < 0 || !recv_all(s.fd, b->key_.data(), h.key)) return fail("hold: {}: no memory came", socket);
    if (auto r = cu(cuMemImportFromShareableHandle(&b->handle_, reinterpret_cast<void*>(static_cast<intptr_t>(mem.fd)), CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR), "import"); !r)
        return std::unexpected(r.error());
    if (auto r = b->map(); !r) return std::unexpected(r.error());
    return b;
}

Result<void> Block::serve(const std::string& socket) const {
    auto a = address(socket);
    if (!a) return std::unexpected(a.error());
    Fd mem;
    if (auto r = cu(cuMemExportToShareableHandle(&mem.fd, handle_, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0), "export"); !r) return r;
    Fd s{::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0)};
    ::unlink(socket.c_str());
    const mode_t old = ::umask(0177);   // the owner only
    const bool ok = s.fd >= 0 && ::bind(s.fd, reinterpret_cast<const sockaddr*>(&*a), sizeof *a) == 0 && ::listen(s.fd, 8) == 0;
    ::umask(old);
    if (!ok) return fail("hold: cannot listen at {} ({})", socket, std::strerror(errno));
    struct sigaction sa{};
    sa.sa_handler = [](int) { g_stop = 1; };
    ::sigaction(SIGTERM, &sa, nullptr);
    ::sigaction(SIGINT, &sa, nullptr);
    while (!g_stop) {
        Fd c{::accept4(s.fd, nullptr, nullptr, SOCK_CLOEXEC)};
        if (c.fd < 0) continue;
        Hello h;
        h.bytes = bytes_, h.key = key_.size();
        iovec io[2] = {{&h, sizeof h}, {const_cast<char*>(key_.data()), key_.size()}};
        alignas(cmsghdr) char ctl[CMSG_SPACE(sizeof(int))] = {};
        msghdr m{};
        m.msg_iov = io, m.msg_iovlen = 2, m.msg_control = ctl, m.msg_controllen = sizeof ctl;
        cmsghdr* cm = CMSG_FIRSTHDR(&m);
        cm->cmsg_level = SOL_SOCKET, cm->cmsg_type = SCM_RIGHTS, cm->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(cm), &mem.fd, sizeof(int));
        ::sendmsg(c.fd, &m, MSG_NOSIGNAL);
    }
    ::unlink(socket.c_str());
    return {};
}

#else

Block::~Block() = default;
Result<void> Block::map() { return {}; }
Result<std::unique_ptr<Block>> Block::create(size_t, std::string) { return fail("hold: Linux only"); }
Result<std::unique_ptr<Block>> Block::attach(const std::string&) { return fail("hold: Linux only"); }
Result<void> Block::serve(const std::string&) const { return fail("hold: Linux only"); }

#endif

}  // namespace fp4::nano::hold
