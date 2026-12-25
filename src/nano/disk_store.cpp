// disk_store.cpp - the disk store's file format and I/O (disk_store.h): headers, sums, unbuffered reads through the
// loader's queue and unbuffered writes, both through the engine's staging buffer; the private folder and files.
#include "src/nano/disk_store.h"

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#include <sddl.h>
#else
#include <arm_acle.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <new>
#include <system_error>

#include "src/load/reader.h"

namespace fp4::nano {
namespace {

constexpr char kMagic[8] = {'N', 'N', 'K', 'V', 'D', 'I', 'S', 'K'};
constexpr size_t kAlign = 4096;
constexpr size_t kFixed = 36;                  // magic, version, header bytes, file bytes, header sum, used
constexpr uint64_t kHeaderMax = 256ull << 20;  // more is not a header of ours
constexpr uint32_t kInFlight = 16;             // reads in flight (src/load/reader.h: 10-14 GB/s with 4 or more)
constexpr size_t kRead = 4u << 20;             // bytes per read

size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

// The CRC instructions whatever -mcpu the build was given (both machines' cores have them); on the loop too, so GCC
// inlines the helper into it.
#ifdef _WIN32
#define FP4_CRC_TARGET
#else
#define FP4_CRC_TARGET __attribute__((target("+crc")))
#endif
FP4_CRC_TARGET inline uint32_t crc8(uint32_t c, uint64_t v) { return __crc32cd(c, v); }

// ------------------------------------------------------------------------------------------------ header bytes

class Out {
public:
    void u32(uint32_t v) { put(&v, 4); }
    void i32(int32_t v) { put(&v, 4); }
    void u64(uint64_t v) { put(&v, 8); }
    void str(std::string_view s) {
        u32(static_cast<uint32_t>(s.size()));
        put(s.data(), s.size());
    }
    void put(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        bytes.insert(bytes.end(), b, b + n);
    }
    std::vector<uint8_t> bytes;
};

class In {
public:
    In(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    bool u32(uint32_t* v) { return get(v, 4); }
    bool i32(int32_t* v) { return get(v, 4); }
    bool u64(uint64_t* v) { return get(v, 8); }
    bool str(std::string* s, size_t max) {
        uint32_t n = 0;
        if (!u32(&n) || n > max || n > n_ - at_) return false;
        s->assign(reinterpret_cast<const char*>(p_ + at_), n);
        at_ += n;
        return true;
    }
    bool get(void* v, size_t n) {
        if (n > n_ - at_) return false;
        std::memcpy(v, p_ + at_, n);
        at_ += n;
        return true;
    }

private:
    const uint8_t* p_;
    size_t n_, at_ = 0;
};

// ------------------------------------------------------------------------------------------------ files

#ifdef _WIN32
// A security descriptor with a protected DACL that lets the current user alone in (files, and the folder and what
// is made in it): conversations are what users wrote, so other accounts of the machine must not read them.
class PrivateSa {
public:
    PrivateSa() {
        HANDLE tok = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) return;
        DWORD n = 0;
        GetTokenInformation(tok, TokenUser, nullptr, 0, &n);
        std::vector<uint8_t> buf(n);
        LPWSTR sid = nullptr;
        if (n && GetTokenInformation(tok, TokenUser, buf.data(), n, &n) &&
            ConvertSidToStringSidW(reinterpret_cast<TOKEN_USER*>(buf.data())->User.Sid, &sid)) {
            const std::wstring sddl = std::wstring(L"D:P(A;OICI;FA;;;") + sid + L")";
            LocalFree(sid);
            if (ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &sd_, nullptr))
                sa_ = SECURITY_ATTRIBUTES{sizeof(SECURITY_ATTRIBUTES), sd_, FALSE};
        }
        CloseHandle(tok);
    }
    ~PrivateSa() {
        if (sd_) LocalFree(sd_);
    }
    SECURITY_ATTRIBUTES* get() { return sd_ ? &sa_ : nullptr; }

private:
    PSECURITY_DESCRIPTOR sd_ = nullptr;
    SECURITY_ATTRIBUTES sa_{};
};

PrivateSa& private_sa() {
    static PrivateSa sa;
    return sa;
}

bool make_private_dir(const std::filesystem::path& dir, std::string* error) {
    std::error_code ec;
    if (std::filesystem::is_directory(dir, ec)) return true;   // the user's own folder: its permissions stay
    if (dir.has_parent_path()) std::filesystem::create_directories(dir.parent_path(), ec);
    SECURITY_ATTRIBUTES* sa = private_sa().get();
    if (!sa) {
        *error = "cannot make a security descriptor for the current user";
        return false;
    }
    if (!CreateDirectoryW(dir.c_str(), sa) && GetLastError() != ERROR_ALREADY_EXISTS) {
        *error = std::format("cannot create {} ({})", dir.string(), GetLastError());
        return false;
    }
    return true;
}

// Unbuffered writes (the Windows file cache would hold gigabytes of dirty pages the lazy writer then flushes).
class OutFile {
public:
    ~OutFile() { close(); }
    bool open(const std::filesystem::path& p, std::string* error) {
        SECURITY_ATTRIBUTES* sa = private_sa().get();
        if (!sa) {
            *error = "cannot make a security descriptor for the current user";
            return false;
        }
        h_ = CreateFileW(p.c_str(), GENERIC_WRITE, 0, sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING,
                         nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            h_ = nullptr;
            *error = std::format("cannot create {} ({})", p.string(), GetLastError());
            return false;
        }
        return true;
    }
    bool write(uint64_t off, const void* p, size_t n, std::string* error) {
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD done = 0;
        if (!WriteFile(h_, p, static_cast<DWORD>(n), &done, &ov) || done != n) {
            *error = std::format("write of {} bytes at {} failed ({})", n, off, GetLastError());
            return false;
        }
        return true;
    }
    bool finish(std::string*) { return true; }
    void close() {
        if (h_) CloseHandle(h_), h_ = nullptr;
    }

private:
    HANDLE h_ = nullptr;
};

bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to, std::string* error) {
    if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING)) return true;
    *error = std::format("cannot rename {} ({})", from.string(), GetLastError());
    return false;
}

std::FILE* open_read(const std::filesystem::path& p) { return _wfopen(p.c_str(), L"rb"); }
bool seek(std::FILE* f, uint64_t off) { return _fseeki64(f, static_cast<long long>(off), SEEK_SET) == 0; }
#else
bool make_private_dir(const std::filesystem::path& dir, std::string* error) {
    std::error_code ec;
    if (std::filesystem::is_directory(dir, ec)) return true;   // the user's own folder: its permissions stay
    if (dir.has_parent_path()) std::filesystem::create_directories(dir.parent_path(), ec);
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
        *error = std::format("cannot create {} ({})", dir.string(), std::strerror(errno));
        return false;
    }
    return true;
}

// O_DIRECT where the file system and the memory allow it (the DGX Spark's page cache comes out of the GPU's memory);
// else through the page cache, synced and dropped from it at the end. Mode 0600: the user alone.
class OutFile {
public:
    ~OutFile() { close(); }
    bool open(const std::filesystem::path& p, std::string* error) {
        fd_ = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_DIRECT, 0600);
        if (fd_ < 0 && errno == EINVAL) {
            fd_ = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
            direct_ = false;
        }
        if (fd_ < 0) {
            *error = std::format("cannot create {} ({})", p.string(), std::strerror(errno));
            return false;
        }
        return true;
    }
    bool write(uint64_t off, const void* p, size_t n, std::string* error) {
        const auto* b = static_cast<const uint8_t*>(p);
        while (n > 0) {
            const ssize_t got = ::pwrite(fd_, b, n, static_cast<off_t>(off));
            if (got < 0 && errno == EINTR) continue;
            if (got < 0 && direct_ && (errno == EINVAL || errno == EFAULT)) {   // pinned memory or the file system
                const int flags = ::fcntl(fd_, F_GETFL);
                if (flags >= 0) ::fcntl(fd_, F_SETFL, flags & ~O_DIRECT);
                direct_ = false;
                continue;
            }
            if (got <= 0) {
                *error = std::format("write of {} bytes at {} failed ({})", n, off, std::strerror(errno));
                return false;
            }
            b += got, off += static_cast<uint64_t>(got), n -= static_cast<size_t>(got);
        }
        return true;
    }
    bool finish(std::string* error) {
        if (direct_) return true;
        if (::fdatasync(fd_) != 0) {
            *error = std::format("fdatasync failed ({})", std::strerror(errno));
            return false;
        }
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        return true;
    }
    void close() {
        if (fd_ >= 0) ::close(fd_), fd_ = -1;
    }

private:
    int fd_ = -1;
    bool direct_ = true;
};

bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to, std::string* error) {
    if (::rename(from.c_str(), to.c_str()) == 0) return true;
    *error = std::format("cannot rename {} ({})", from.string(), std::strerror(errno));
    return false;
}

std::FILE* open_read(const std::filesystem::path& p) { return std::fopen(p.c_str(), "rb"); }
bool seek(std::FILE* f, uint64_t off) { return ::fseeko(f, static_cast<off_t>(off), SEEK_SET) == 0; }
#endif

// A file's name when it is plain ASCII, as every name of ours, else empty: path::string() throws on Windows for a name
// the code page cannot hold, and the folder may hold anything of the user's.
std::string plain_name(const std::filesystem::path& p) {
    const std::filesystem::path f = p.filename();
    std::string s;
    for (const auto c : f.native()) {
        if (c <= 0 || c > 126) return {};
        s.push_back(static_cast<char>(c));
    }
    return s;
}

void delete_file(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

// The sum of a buffer of any length (zero-padded to 32 bytes).
uint64_t sum_any(const uint8_t* p, size_t n) {
    const size_t body = n & ~size_t{31};
    uint64_t h = body ? disk_sum(p, body) : 0;
    if (body < n) {
        uint8_t tail[32]{};
        std::memcpy(tail, p + body, n - body);
        h ^= disk_sum(tail, 32) * 0x9E3779B97F4A7C15ull;
    }
    return h ^ n;
}

// The header's aligned buffer (unbuffered I/O).
struct Aligned {
    explicit Aligned(size_t n) : p(static_cast<uint8_t*>(::operator new(n, std::align_val_t{kAlign}, std::nothrow))) {
        if (p) std::memset(p, 0, n);
    }
    ~Aligned() { ::operator delete(p, std::align_val_t{kAlign}); }
    Aligned(const Aligned&) = delete;
    Aligned& operator=(const Aligned&) = delete;
    uint8_t* p;
};

}  // namespace

FP4_CRC_TARGET uint64_t disk_sum(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    uint32_t c0 = ~0u, c1 = ~0u, c2 = ~0u, c3 = ~0u;
    for (size_t i = 0; i + 32 <= n; i += 32) {
        uint64_t w[4];
        std::memcpy(w, b + i, 32);
        c0 = crc8(c0, w[0]), c1 = crc8(c1, w[1]), c2 = crc8(c2, w[2]), c3 = crc8(c3, w[3]);
    }
    const uint64_t lo = (static_cast<uint64_t>(c0) << 32) | c1, hi = (static_cast<uint64_t>(c2) << 32) | c3;
    return lo ^ (hi * 0x9E3779B97F4A7C15ull) ^ n;
}

std::string file_identity(const std::filesystem::path& p) {
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(p, ec);
    std::FILE* f = ec ? nullptr : open_read(p);
    uint64_t h = 0;
    if (f) {
        std::vector<uint8_t> buf;
        auto take = [&](uint64_t off, size_t n) {
            buf.assign(n, 0);
            if (n && seek(f, off) && std::fread(buf.data(), 1, n, f) == n) h = h * 31 + sum_any(buf.data(), n);
            else h = h * 31 + 1;
        };
        if (p.extension() == ".safetensors") {
            uint64_t hn = 0;
            if (size >= 8 && std::fread(&hn, 8, 1, f) == 1 && hn <= size - 8 && hn < (512ull << 20)) {
                take(8, static_cast<size_t>(hn));
                const uint64_t data = 8 + hn, sample = 64 << 10;
                if (size > data + sample)
                    for (int k = 0; k < 4; ++k) take(data + (size - data - sample) / 3 * static_cast<uint64_t>(k), sample);
            }
        } else {
            take(0, static_cast<size_t>(std::min<uint64_t>(size, 1 << 20)));
        }
        std::fclose(f);
    }
    return std::format("{} {} {:016x}; ", p.filename().string(), ec ? 0 : size, h);
}

std::string model_identity(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        const std::filesystem::path& p = e.path();
        if (e.is_regular_file(ec) && (p.extension() == ".safetensors" || p.filename() == "params.json" || p.filename() == "tekken.json"))
            files.push_back(p);
    }
    std::sort(files.begin(), files.end());
    std::string out;
    for (const auto& p : files) out += file_identity(p);
    return out;
}

std::string disk_name(std::string_view salt, std::span<const int32_t> tokens) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
    };
    mix(salt.data(), salt.size());
    const uint8_t sep = 0xff;
    mix(&sep, 1);
    mix(tokens.data(), tokens.size() * 4);
    return std::format("{:016x}{}", h, kDiskExt);
}

// ------------------------------------------------------------------------------------------------ the store
//
// A file: the header (kFixed bytes: magic, version u32, header bytes u32, file bytes u64, sum u64 of the header from
// byte 32 on, used bytes u32; then the fields below, zeros to a whole 4 KiB), the blocks, the states. Every offset
// follows from the counts.

uint64_t DiskStore::file_bytes(size_t tokens, size_t salt, size_t states) const {
    const size_t blocks = (tokens + kDiskRows - 1) / kDiskRows;
    const size_t head = kFixed + 4 + fingerprint_.size() + 16 + 4 + salt + 4 + 8 + 4 + tokens * 4 + blocks * 8 + 4 + states * 16;
    return align_up(head) + static_cast<uint64_t>(blocks) * layout_.block + static_cast<uint64_t>(states) * layout_.state;
}

uint64_t DiskStore::piece_at(const DiskConv& c, size_t piece) const {
    const size_t b = std::min(piece, c.blocks());
    return c.head + static_cast<uint64_t>(b) * layout_.block + static_cast<uint64_t>(piece - b) * layout_.state;
}

std::unique_ptr<DiskStore> DiskStore::open(const std::filesystem::path& dir, std::string fingerprint, const DiskLayout& layout,
                                           uint64_t cap, std::string* error) {
    std::unique_ptr<DiskStore> s(new DiskStore());
    s->dir_ = dir;
    s->fingerprint_ = std::move(fingerprint);
    s->layout_ = layout;
    s->cap_ = cap;
    if (layout.block == 0 || layout.block % kAlign || layout.state == 0 || layout.state % kAlign) {
        *error = "the pieces are not whole 4 KiB pages";
        return nullptr;
    }
    if (!make_private_dir(dir, error)) return nullptr;
    std::error_code ec;
    std::vector<std::filesystem::path> files;
    int dropped = 0, leftovers = 0;
    std::string why_first;
    const std::string tmp = std::string(kDiskExt) + ".tmp";
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        const std::string name = plain_name(e.path());
        if (name.ends_with(tmp)) {   // a write the last stop did not finish
            delete_file(e.path());
            ++leftovers;
        } else if (name.ends_with(kDiskExt)) {
            files.push_back(e.path());
        }
    }
    if (ec) {
        *error = std::format("cannot list {}: {}", dir.string(), ec.message());
        return nullptr;
    }
    for (const auto& p : files) {
        DiskConv c;
        std::string why;
        if (!s->read_header(p, &c, &why)) {
            delete_file(p);
            ++dropped;
            if (why_first.empty()) why_first = p.filename().string() + ": " + why;
            continue;
        }
        c.name = p.filename().string();
        s->convs_.push_back(std::move(c));
    }
    std::sort(s->convs_.begin(), s->convs_.end(), [](const DiskConv& a, const DiskConv& b) { return a.stamp > b.stamp; });
    uint64_t total = 0;
    for (const DiskConv& c : s->convs_) total += c.bytes;
    s->note_ = std::format("{} conversations ({:.2f} GB)", s->convs_.size(), static_cast<double>(total) / 1e9);
    if (dropped) s->note_ += std::format(", {} files deleted (first: {})", dropped, why_first);
    if (leftovers) s->note_ += std::format(", {} unfinished writes deleted", leftovers);
    return s;
}

bool DiskStore::read_header(const std::filesystem::path& p, DiskConv* c, std::string* why) const {
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(p, ec);
    if (ec || size < kAlign) return *why = "short", false;
    std::FILE* f = open_read(p);
    if (!f) return *why = "cannot be opened", false;
    std::vector<uint8_t> h(kAlign);
    bool ok = std::fread(h.data(), 1, kAlign, f) == kAlign;
    if (!ok) *why = "short header";
    uint32_t version = 0, head = 0, used = 0;
    uint64_t bytes = 0, sum = 0;
    if (ok) {
        std::memcpy(&version, h.data() + 8, 4), std::memcpy(&head, h.data() + 12, 4);
        std::memcpy(&bytes, h.data() + 16, 8), std::memcpy(&sum, h.data() + 24, 8), std::memcpy(&used, h.data() + 32, 4);
        ok = std::memcmp(h.data(), kMagic, 8) == 0;
        if (!ok) *why = "not a stored conversation";
    }
    if (ok && version != kDiskVersion) ok = false, *why = std::format("format {} (this server writes {})", version, kDiskVersion);
    if (ok && (head < kAlign || head % kAlign || head > kHeaderMax || used > head || used < kFixed)) ok = false, *why = "damaged header";
    if (ok && bytes != size) ok = false, *why = std::format("{} bytes, the header says {}", size, bytes);
    if (ok && head > kAlign) {
        h.resize(head);
        ok = std::fread(h.data() + kAlign, 1, head - kAlign, f) == head - kAlign;
        if (!ok) *why = "short header";
    }
    std::fclose(f);
    if (!ok) return false;
    if (disk_sum(h.data() + 32, head - 32) != sum) return *why = "damaged header (sum)", false;
    In in(h.data() + kFixed, used - kFixed);
    std::string fp;
    uint64_t block = 0, state = 0;
    if (!in.str(&fp, head) || fp != fingerprint_) return *why = "made by another model, side file, option or version", false;
    if (!in.u64(&block) || !in.u64(&state) || block != layout_.block || state != layout_.state) return *why = "another layout", false;
    uint32_t n = 0, ns = 0;
    int32_t prompt = 0;
    if (!in.str(&c->salt, head) || !in.i32(&prompt) || !in.u64(&c->stamp) || !in.u32(&n) || n < 1 || n > head / 4)
        return *why = "damaged header", false;
    c->prompt = prompt;
    c->tokens.resize(n);
    if (!in.get(c->tokens.data(), static_cast<size_t>(n) * 4)) return *why = "damaged header", false;
    c->block_sums.resize(c->blocks());
    if (!in.get(c->block_sums.data(), c->block_sums.size() * 8) || !in.u32(&ns) || ns < 1 || ns > 64) return *why = "damaged header", false;
    c->states.resize(ns);
    int last = 0;
    for (DiskState& s : c->states) {
        if (!in.i32(&s.pos) || !in.i32(&s.kind) || !in.u64(&s.sum)) return *why = "damaged header", false;
        const bool live = s.kind == kDiskLive;
        if (s.pos < std::max(last, 1) || s.pos > static_cast<int>(n) || (live && (&s != &c->states.back() || s.pos != static_cast<int>(n))))
            return *why = "damaged header (states)", false;
        last = s.pos;
    }
    c->head = head;
    c->bytes = size;
    if (piece_at(*c, c->blocks() + ns) != size) return *why = "damaged header (size)", false;
    return true;
}

bool DiskStore::read(size_t ci, std::span<const size_t> pieces, std::span<uint8_t> stage, const DiskMover& to, std::string* error) {
    const DiskConv& c = convs_[ci];
    const std::filesystem::path path = dir_ / c.name;
    auto q = load::ReadQueue::open(std::span<const std::filesystem::path>(&path, 1), kInFlight);
    if (!q) return *error = q.error().message, false;
    struct Req {
        uint64_t off;
        uint32_t bytes;
        uint8_t* at;
    };
    std::vector<Req> reqs;
    std::vector<uint32_t> free_tags;
    for (uint32_t t = kInFlight; t-- > 0;) free_tags.push_back(t);
    uint32_t want[kInFlight]{};
    load::ReadQueue::Done got[kInFlight];
    for (size_t i = 0; i < pieces.size();) {
        // as many pieces as the stage holds: all of them read at once, then their sums, then moved on
        reqs.clear();
        size_t j = i, used = 0;
        for (; j < pieces.size() && used + piece_bytes(c, pieces[j]) <= stage.size(); ++j) {
            const size_t n = piece_bytes(c, pieces[j]);
            for (size_t o = 0; o < n; o += kRead)
                reqs.push_back({piece_at(c, pieces[j]) + o, static_cast<uint32_t>(std::min(kRead, n - o)), stage.data() + used + o});
            used += n;
        }
        if (j == i) return *error = "disk store: the staging buffer is smaller than a piece", false;
        for (size_t next = 0, done = 0; done < reqs.size();) {
            while (next < reqs.size() && !free_tags.empty()) {
                const uint32_t t = free_tags.back();
                const Req& r = reqs[next];
                if (auto s = (*q)->submit(0, r.off, r.bytes, r.at, t); !s) return *error = s.error().message, false;
                free_tags.pop_back();
                want[t] = r.bytes;
                ++next;
            }
            auto w = (*q)->wait(got);
            if (!w) return *error = w.error().message, false;
            for (size_t k = 0; k < *w; ++k) {
                free_tags.push_back(got[k].tag);
                ++done;
                if (got[k].error || got[k].bytes != want[got[k].tag])
                    return *error = std::format("{}: a read gave {} of {} bytes (error {})", c.name, got[k].bytes, want[got[k].tag], got[k].error), false;
            }
        }
        used = 0;
        for (size_t k = i; k < j; ++k) {
            const size_t p = pieces[k], n = piece_bytes(c, p), b = c.blocks();
            if (disk_sum(stage.data() + used, n) != (p < b ? c.block_sums[p] : c.states[p - b].sum)) {
                std::string ignored;
                (void)to.wait(&ignored);   // moves already started read the stage
                return *error = std::format("{}: the piece at {} is damaged (sum)", c.name, piece_at(c, p)), false;
            }
            if (!to.move(p, stage.data() + used, error)) {
                std::string ignored;
                (void)to.wait(&ignored);
                return false;
            }
            used += n;
        }
        if (!to.wait(error)) return false;
        i = j;
    }
    return true;
}

bool DiskStore::write(DiskConv& c, std::span<uint8_t> stage, const DiskMover& from, std::string* error) {
    const size_t pieces = c.blocks() + c.states.size();
    c.block_sums.assign(c.blocks(), 0);
    c.bytes = file_bytes(c.tokens.size(), c.salt.size(), c.states.size());
    c.head = c.bytes - c.blocks() * layout_.block - c.states.size() * layout_.state;
    const std::filesystem::path final_path = dir_ / c.name, tmp = dir_ / (c.name + ".tmp");
    OutFile f;
    if (!f.open(tmp, error)) return false;
    const auto body = [&] {
        for (size_t i = 0; i < pieces;) {   // as many pieces as the stage holds go as one write
            size_t j = i, used = 0;
            for (; j < pieces && used + piece_bytes(c, j) <= stage.size(); ++j) {
                if (!from.move(j, stage.data() + used, error)) {
                    std::string ignored;
                    (void)from.wait(&ignored);
                    return false;
                }
                used += piece_bytes(c, j);
            }
            if (!from.wait(error)) return false;
            if (j == i) return *error = "disk store: the staging buffer is smaller than a piece", false;
            size_t at = 0;
            for (size_t k = i; k < j; ++k) {
                const uint64_t sum = disk_sum(stage.data() + at, piece_bytes(c, k));
                if (k < c.blocks()) c.block_sums[k] = sum;
                else c.states[k - c.blocks()].sum = sum;
                at += piece_bytes(c, k);
            }
            if (!f.write(piece_at(c, i), stage.data(), used, error)) return false;
            i = j;
        }
        // the header last: it holds the sums
        Out o;
        o.str(fingerprint_);
        o.u64(layout_.block), o.u64(layout_.state);
        o.str(c.salt);
        o.i32(c.prompt);
        o.u64(c.stamp);
        o.u32(static_cast<uint32_t>(c.tokens.size()));
        o.put(c.tokens.data(), c.tokens.size() * 4);
        o.put(c.block_sums.data(), c.block_sums.size() * 8);
        o.u32(static_cast<uint32_t>(c.states.size()));
        for (const DiskState& s : c.states) o.i32(s.pos), o.i32(s.kind), o.u64(s.sum);
        if (kFixed + o.bytes.size() > c.head || c.head > kHeaderMax) return *error = "disk store: the header does not fit its room", false;
        Aligned h(static_cast<size_t>(c.head));
        if (!h.p) return *error = "disk store: no memory for the header", false;
        std::memcpy(h.p, kMagic, 8);
        const uint32_t version = kDiskVersion, head32 = static_cast<uint32_t>(c.head), used32 = static_cast<uint32_t>(kFixed + o.bytes.size());
        std::memcpy(h.p + 8, &version, 4), std::memcpy(h.p + 12, &head32, 4), std::memcpy(h.p + 16, &c.bytes, 8);
        std::memcpy(h.p + 32, &used32, 4);
        std::memcpy(h.p + kFixed, o.bytes.data(), o.bytes.size());
        const uint64_t hsum = disk_sum(h.p + 32, static_cast<size_t>(c.head) - 32);
        std::memcpy(h.p + 24, &hsum, 8);
        return f.write(0, h.p, static_cast<size_t>(c.head), error) && f.finish(error);
    };
    const bool ok = body();
    f.close();
    if (!ok || !replace_file(tmp, final_path, error)) {
        delete_file(tmp);
        return false;
    }
    return true;
}

void DiskStore::remove(size_t c) {
    if (c >= convs_.size()) return;
    delete_file(dir_ / convs_[c].name);
    convs_.erase(convs_.begin() + static_cast<std::ptrdiff_t>(c));
}

uint64_t DiskStore::newest_stamp() const {
    uint64_t s = 0;
    for (const DiskConv& c : convs_) s = std::max(s, c.stamp);
    return s;
}

}  // namespace fp4::nano
