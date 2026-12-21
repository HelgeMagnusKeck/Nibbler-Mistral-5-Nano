// ngram_ssd.cpp - the host side of --ngram-ssd (see ngram_ssd.h and src/engine/README "N-gram table on the SSD").
#include "src/engine/ngram_ssd.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "src/model/model.h"

namespace fp4::engine {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int kPageShift = 12, kPageBytes = 4096, kRowBytes = 128, kHeads = 16;
constexpr int kStageRow = kHeads * kRowBytes;   // 2048: one token's 16 rows in the staging buffer
constexpr int kReaders = 32;                    // reader threads (reads in flight at once)
constexpr int kMaxPagesPerRow = 2 * kHeads;     // a row may straddle two pages
constexpr size_t kMaxBatch = 16384;             // rows per batch at most: the largest prompt chunk (core.h kChunkBuckets)

uint64_t page_key(int file, uint64_t page) { return (static_cast<uint64_t>(file) << 48) | page; }

// page_key -> cache slot: open addressing with linear probing over a fixed table of at least twice the slots (so at
// most half full), sized once at open. Erasing shifts the entries behind back into the gap, so no tombstones pile up.
// No allocation after init: prepare() runs on the launch thread every round.
class PageTable {
public:
    static constexpr uint64_t kEmpty = ~0ull;   // never a page_key (file indices are small)

    void init(size_t entries) {
        const size_t cap = std::bit_ceil(std::max<size_t>(16, 2 * entries));
        keys_.assign(cap, kEmpty);
        vals_.assign(cap, -1);
        mask_ = cap - 1;
    }
    int find(uint64_t key) const {
        for (size_t i = home(key);; i = (i + 1) & mask_) {
            if (keys_[i] == key) return vals_[i];
            if (keys_[i] == kEmpty) return -1;
        }
    }
    void insert(uint64_t key, int val) {   // key not present
        size_t i = home(key);
        while (keys_[i] != kEmpty) i = (i + 1) & mask_;
        keys_[i] = key, vals_[i] = val;
    }
    void erase(uint64_t key) {
        size_t i = home(key);
        while (keys_[i] != key) {
            if (keys_[i] == kEmpty) return;
            i = (i + 1) & mask_;
        }
        // Backward shift: an entry may move into the gap at i when its home is not in (i, j] (cyclically).
        for (size_t j = (i + 1) & mask_; keys_[j] != kEmpty; j = (j + 1) & mask_) {
            const size_t h = home(keys_[j]);
            if (((j - h) & mask_) >= ((j - i) & mask_)) {
                keys_[i] = keys_[j], vals_[i] = vals_[j];
                i = j;
            }
        }
        keys_[i] = kEmpty, vals_[i] = -1;
    }

private:
    size_t home(uint64_t k) const {   // a 64-bit mix (murmur3's finalizer): page numbers are dense
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdull;
        k ^= k >> 33;
        return static_cast<size_t>(k) & mask_;
    }
    std::vector<uint64_t> keys_;
    std::vector<int> vals_;
    size_t mask_ = 0;
};

// One reader's handle on a checkpoint file, opened for unbuffered reads: the pages land in the cache's own buffers and
// the system's file cache keeps no second copy (on the DGX Spark that copy would come out of the GPU's memory).
#ifdef _WIN32
using File = HANDLE;
const File kNoFile = INVALID_HANDLE_VALUE;
File open_unbuffered(const std::filesystem::path& p, uint32_t* err) {
    File h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == kNoFile) *err = GetLastError();
    return h;
}
void close_file(File h) { CloseHandle(h); }
// 0, or the error of a read that failed or came back short
uint32_t read_page(File h, uint64_t off, uint8_t* dst) {
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(off);
    ov.OffsetHigh = static_cast<DWORD>(off >> 32);
    DWORD got = 0;
    if (ReadFile(h, dst, kPageBytes, &got, &ov) && got == kPageBytes) return 0;
    const DWORD e = GetLastError();
    return e ? e : 0xFFFFFFFFu;
}
uint8_t* alloc_pages(size_t bytes) { return static_cast<uint8_t*>(_aligned_malloc(bytes, kPageBytes)); }
void free_pages(uint8_t* p) { _aligned_free(p); }
#else
using File = int;
const File kNoFile = -1;
File open_unbuffered(const std::filesystem::path& p, uint32_t* err) {
    // O_DIRECT, or (a file system that refuses it) through the file cache with random-access advice
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd < 0 && errno == EINVAL) {
        fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    }
    if (fd < 0) *err = static_cast<uint32_t>(errno);
    return fd;
}
void close_file(File fd) { ::close(fd); }
uint32_t read_page(File fd, uint64_t off, uint8_t* dst) {
    size_t got = 0;
    while (got < kPageBytes) {
        const ssize_t r = ::pread(fd, dst + got, kPageBytes - got, static_cast<off_t>(off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return r < 0 ? static_cast<uint32_t>(errno) : 0xFFFFFFFFu;
        got += static_cast<size_t>(r);
    }
    return 0;
}
uint8_t* alloc_pages(size_t bytes) { return static_cast<uint8_t*>(std::aligned_alloc(kPageBytes, bytes)); }
void free_pages(uint8_t* p) { std::free(p); }
#endif

}  // namespace

// The 16 row numbers of one token (spec 06 4.1): heads 0-7 hash (id, prev1), heads 8-15 (id, prev1, prev2), where
// prev2 is EOS when prev1 is EOS. Same arithmetic as the device hash in src/kern/ple/ple.cu.
void ngram_rows(const ple::Consts& c, int32_t id, int32_t prev1, int32_t prev2, uint64_t g[16]) {
    const uint64_t x0 = static_cast<uint32_t>(id), c1 = static_cast<uint32_t>(prev1);
    const uint64_t c2 = prev1 == ple::kEos ? static_cast<uint64_t>(ple::kEos) : static_cast<uint32_t>(prev2);
    const uint64_t mixed2 = (x0 * c.m[0]) ^ (c1 * c.m[1]);
    const uint64_t mixed3 = mixed2 ^ (c2 * c.m[2]);
    for (int h = 0; h < 8; ++h) g[h] = mixed2 % c.P[h] + c.O[h];
    for (int h = 8; h < 16; ++h) g[h] = mixed3 % c.P[h] + c.O[h];
}

struct NgramSsd::Impl {
    ple::Consts c{};
    int shards = 0;
    uint64_t rows_per_shard = 0;
    std::vector<int> shard_file;        // file index per shard
    std::vector<uint64_t> shard_base;   // absolute file offset of the shard's row 0
    std::vector<std::filesystem::path> paths;
    std::vector<int> qfile_of;          // the index's file -> file index here (-1: holds no shard)

    // The page cache: one 4 KiB slot per page, clock replacement. A slot used by the batch being assembled
    // (epoch == the batch's) is never a victim, so a batch never evicts its own pages.
    struct Slot {
        uint64_t key = ~0ull;   // page_key, ~0: empty
        uint32_t epoch = 0;
        bool clock = false;
    };
    std::vector<Slot> slots;
    uint8_t* bufs = nullptr;   // [slots][4096], 4 KiB aligned (unbuffered reads land here directly)
    size_t hand = 0;
    uint32_t epoch = 0;
    PageTable where;   // page_key -> slot
    int batch = 1;     // rows per batch in prepare(): small enough that their pages always fit the cache

    // One batch's copies out of the cache into the staging buffer (both pages of a row that spans two); sized at open
    struct Part {
        int slot, in_page, dst, len;
    };
    std::vector<Part> parts;

    // The readers: unbuffered synchronous reads from a pool of threads, each with its own handles (Windows
    // serializes synchronous I/O on one file object; one thread issuing overlapped reads reached ~25K reads/s
    // here, the SSD gives ~260K/s with 32+ reads at once). The calling thread reads too. Every batch goes through
    // them: a decode round's ~130 misses took a median 1.7 ms this way against 2.7-3.4 ms as overlapped reads from the
    // calling thread alone (2026-12-21, 17 ms between calls, 150 calls each). The threads and their handles start with
    // the first batch that has misses (start_pool).
    struct Miss {
        int slot, file;
        uint64_t page;
    };
    std::vector<Miss> misses;
    std::vector<std::vector<File>> handles;   // [reader][file]; the last reader is the calling thread (opened at
                                              // open(), the others by start_pool)
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable wake, finished;
    uint64_t gen = 0;
    size_t left = 0;   // readers that finished the current generation (the batch waits for all of them)
    bool stop = false;
    std::atomic<size_t> next{0}, done{0};
    std::atomic<uint32_t> error{0};

    NgramSsdTotals t{};

    ~Impl() {
        {
            std::lock_guard lock(mu);
            stop = true;
        }
        wake.notify_all();
        for (std::thread& th : threads) th.join();
        for (auto& hs : handles)
            for (File h : hs) close_file(h);
        if (bufs) free_pages(bufs);
    }

    // Reads misses[next++] until none are left.
    void read_misses(size_t reader) {
        const size_t n = misses.size();
        for (size_t k; (k = next.fetch_add(1)) < n;) {
            const Miss& m = misses[k];
            if (const uint32_t e = read_page(handles[reader][static_cast<size_t>(m.file)], m.page << kPageShift,
                                             bufs + static_cast<size_t>(m.slot) * kPageBytes)) {
                uint32_t none = 0;
                error.compare_exchange_strong(none, e);
            }
            done.fetch_add(1);
        }
    }

    void worker(size_t reader) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock lock(mu);
                wake.wait(lock, [&] { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
            }
            read_misses(reader);
            {
                std::lock_guard lock(mu);
                ++left;
            }
            finished.notify_all();
        }
    }

    // The reader threads, with their own handles: once, before the first batch they read.
    Result<void> start_pool() {
        if (!threads.empty()) return {};
        for (size_t r = 0; r < kReaders; ++r) {
            for (const auto& p : paths) {
                uint32_t err = 0;
                const File h = open_unbuffered(p, &err);
                if (h == kNoFile) return fail("ngram-ssd: cannot open {} unbuffered ({})", p.string(), err);
                handles[r].push_back(h);
            }
        }
        for (size_t r = 0; r < kReaders; ++r) threads.emplace_back([this, r] { worker(r); });
        return {};
    }


    // Reads every miss of the batch and returns when all have landed.
    Result<void> read_all() {
        if (misses.empty()) return {};
        FP4_TRY(start_pool());
        next = 0, done = 0, error = 0;
        {
            std::lock_guard lock(mu);
            left = 0;
            ++gen;
        }
        wake.notify_all();
        read_misses(handles.size() - 1);
        {   // every reader has left this generation before the list changes again
            std::unique_lock lock(mu);
            finished.wait(lock, [&] { return left == threads.size(); });
        }
        if (done.load() != misses.size()) return fail("ngram-ssd: {} of {} page reads done", done.load(), misses.size());
        if (const uint32_t e = error.load()) return fail("ngram-ssd: a table page read failed ({})", e);
        return {};
    }

    // A slot for a new page: empty, or not referenced lately and not used by this batch.
    int victim() {
        const size_t n = slots.size();
        for (size_t i = 0; i < 2 * n + 1; ++i) {
            const size_t at = hand;
            hand = hand + 1 == n ? 0 : hand + 1;
            Slot& s = slots[at];
            if (s.key == ~0ull) return static_cast<int>(at);
            if (s.epoch == epoch) continue;
            if (s.clock) {
                s.clock = false;
                continue;
            }
            return static_cast<int>(at);
        }
        return -1;
    }

    // The page's slot: a hit, or a new slot whose read is added to the batch's misses.
    Result<int> want(int file, uint64_t page, NgramSsdTotals& d) {
        ++d.last_requested;
        const uint64_t key = page_key(file, page);
        if (const int at = where.find(key); at >= 0) {
            Slot& s = slots[static_cast<size_t>(at)];
            s.epoch = epoch;
            s.clock = true;
            ++d.last_hit;
            return at;
        }
        const int v = victim();
        if (v < 0) return fail("ngram-ssd: the page cache is too small for one batch");
        Slot& s = slots[static_cast<size_t>(v)];
        if (s.key != ~0ull) where.erase(s.key);
        s = Slot{key, epoch, true};
        where.insert(key, v);
        misses.push_back({v, file, page});   // within the capacity reserved at open
        ++d.last_reads;
        return v;
    }
};

NgramSsd::~NgramSsd() = default;

int NgramSsd::pages() const { return static_cast<int>(impl_->slots.size()); }

void NgramSsd::totals(NgramSsdTotals* out) const { *out = impl_->t; }

Result<std::unique_ptr<NgramSsd>> NgramSsd::open(const model::TensorIndex& idx, const model::TextConfig& cfg,
                                                const ple::Consts& c, int cache_mib) {
    if (cache_mib < 64 || cache_mib > 65536) return fail("--ngram-cache-mib must be 64..65536, not {}", cache_mib);
    std::unique_ptr<NgramSsd> s(new NgramSsd());
    s->impl_ = std::make_unique<Impl>();
    Impl& m = *s->impl_;
    m.c = c;
    m.shards = cfg.split_ngram_parts;
    if (m.shards <= 0) return fail("ngram-ssd: the config has no n-gram shards");
    // The shard tensors by the number in their name (joined in numeric order, spec 06 3).
    std::vector<const model::TensorInfo*> shard(static_cast<size_t>(m.shards), nullptr);
    const std::string pre = std::format("model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.shard_", cfg.ple_layer);
    for (const model::TensorInfo& t : idx.tensors()) {
        if (t.name.size() <= pre.size() + 7 || t.name.compare(0, pre.size(), pre) != 0 ||
            t.name.compare(t.name.size() - 7, 7, ".weight") != 0)
            continue;
        const std::string num = t.name.substr(pre.size(), t.name.size() - pre.size() - 7);
        if (num.empty() || num.size() > 4 || !std::all_of(num.begin(), num.end(), [](char ch) { return ch >= '0' && ch <= '9'; }))
            return fail("ngram-ssd: unexpected tensor {}", t.name);
        const int k = std::stoi(num);
        if (k >= m.shards || shard[static_cast<size_t>(k)]) return fail("ngram-ssd: unexpected tensor {}", t.name);
        shard[static_cast<size_t>(k)] = &t;
    }
    for (int k = 0; k < m.shards; ++k) {
        const model::TensorInfo* t = shard[static_cast<size_t>(k)];
        if (!t) return fail("ngram-ssd: shard {} missing", k);
        if (t->dtype != model::DType::f8_e4m3 || t->bytes % kRowBytes || t->bytes != shard[0]->bytes)
            return fail("ngram-ssd: shard {} is {} {} (E4M3, all shards the same size)", k, model::dtype_name(t->dtype), t->shape_text());
    }
    m.rows_per_shard = shard[0]->bytes / kRowBytes;
    if (m.rows_per_shard * static_cast<uint64_t>(m.shards) != ple::kTableRows)
        return fail("ngram-ssd: {} rows, the kernels expect {}", m.rows_per_shard * m.shards, ple::kTableRows);
    std::vector<int> qfile(idx.files().size(), -1);
    m.shard_file.resize(static_cast<size_t>(m.shards));
    m.shard_base.resize(static_cast<size_t>(m.shards));
    for (int k = 0; k < m.shards; ++k) {
        const model::TensorInfo* t = shard[static_cast<size_t>(k)];
        if (qfile[t->file] < 0) {
            qfile[t->file] = static_cast<int>(m.paths.size());
            m.paths.push_back(idx.files()[t->file]);
        }
        m.shard_file[static_cast<size_t>(k)] = qfile[t->file];
        m.shard_base[static_cast<size_t>(k)] = t->offset;
    }
    m.qfile_of = qfile;
    m.handles.resize(kReaders + 1);   // the calling thread's now (the files open unbuffered or the start fails), the
                                      // readers' with the first large batch
    for (const auto& p : m.paths) {
        uint32_t err = 0;
        const File h = open_unbuffered(p, &err);
        if (h == kNoFile) return fail("ngram-ssd: cannot open {} unbuffered ({})", p.string(), err);
        m.handles[kReaders].push_back(h);
    }
    const size_t nslots = static_cast<size_t>(cache_mib) * (1u << 20) / kPageBytes;
    m.slots.assign(nslots, Impl::Slot{});
    m.where.init(nslots);
    // Batches small enough that their pages always fit the cache next to the reads in flight; a batch needs at most
    // kMaxPagesPerRow pages and copies per row, so parts and misses never grow after this.
    // No call brings more rows than a prompt chunk (kMaxBatch), so a large cache does not grow the reserves below.
    m.batch = static_cast<int>(std::clamp<size_t>(nslots / kMaxPagesPerRow / 2, 1, kMaxBatch));
    m.parts.reserve(static_cast<size_t>(m.batch) * kMaxPagesPerRow);
    m.misses.reserve(static_cast<size_t>(m.batch) * kMaxPagesPerRow);
    m.bufs = alloc_pages(nslots * kPageBytes);
    if (!m.bufs) return fail("ngram-ssd: cannot allocate {} MiB of page cache", cache_mib);
    // Commit the cache now: a fresh page faults on its first read (~1 s per GiB here), which would land on the first prompt.
    std::memset(m.bufs, 0, nslots * kPageBytes);
    return s;
}

Result<void> NgramSsd::prepare(const ple::Row* rows, int n, uint8_t* staging) {
    Impl& m = *impl_;
    if (n < 0) return fail("ngram-ssd: {} rows", n);
    NgramSsdTotals d{};
    const auto t0 = Clock::now();
    const int batch = m.batch;
    std::vector<Impl::Part>& parts = m.parts;
    uint64_t g[kHeads];
    for (int j0 = 0; j0 < n; j0 += batch) {
        const int j1 = std::min(n, j0 + batch);
        ++m.epoch;
        parts.clear();
        m.misses.clear();
        // 1. Every page the batch needs: hits are marked, misses listed.
        for (int j = j0; j < j1; ++j) {
            ngram_rows(m.c, rows[j].id, rows[j].prev1, rows[j].prev2, g);
            for (int h = 0; h < kHeads; ++h) {
                const uint64_t sh = g[h] / m.rows_per_shard;
                if (sh >= static_cast<uint64_t>(m.shards)) return fail("ngram-ssd: row {} out of range", g[h]);
                const uint64_t off = m.shard_base[sh] + (g[h] % m.rows_per_shard) * kRowBytes;
                const int qf = m.shard_file[sh];
                const int in = static_cast<int>(off & (kPageBytes - 1));
                const int first = std::min(kRowBytes, kPageBytes - in);
                const int dst = j * kStageRow + h * kRowBytes;
                auto s0 = m.want(qf, off >> kPageShift, d);
                if (!s0) return std::unexpected(s0.error());
                parts.push_back({*s0, in, dst, first});
                if (first < kRowBytes) {
                    auto s1 = m.want(qf, (off >> kPageShift) + 1, d);
                    if (!s1) return std::unexpected(s1.error());
                    parts.push_back({*s1, 0, dst + first, kRowBytes - first});
                }
            }
        }
        // 2. Read the misses: layer 1 never runs without its rows.
        if (auto r = m.read_all(); !r) {
            for (const Impl::Miss& x : m.misses) {   // their slots hold no page
                m.where.erase(m.slots[static_cast<size_t>(x.slot)].key);
                m.slots[static_cast<size_t>(x.slot)] = Impl::Slot{};
            }
            m.misses.clear();
            return std::unexpected(r.error());
        }
        m.misses.clear();
        // 3. Assemble the batch's rows.
        for (const Impl::Part& p : parts)
            std::memcpy(staging + p.dst, m.bufs + static_cast<size_t>(p.slot) * kPageBytes + p.in_page, static_cast<size_t>(p.len));
    }
    d.last_wait_us = static_cast<uint64_t>(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    m.t.pages_requested += d.last_requested;
    m.t.pages_hit += d.last_hit;
    m.t.ssd_reads += d.last_reads;
    m.t.wait_us += d.last_wait_us;
    m.t.last_requested = d.last_requested;
    m.t.last_hit = d.last_hit;
    m.t.last_reads = d.last_reads;
    m.t.last_wait_us = d.last_wait_us;
    return {};
}

}  // namespace fp4::engine
