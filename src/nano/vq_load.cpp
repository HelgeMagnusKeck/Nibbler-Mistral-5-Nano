// vq_load.cpp - see vq_load.h.
#include "src/nano/vq_load.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>
#include <memory>

#include "src/nano/dims.h"

namespace fp4::nano::vq {

namespace {

static_assert(Placement::kExpertsAll == kExperts, "the pointer tables hold every expert");

constexpr uint64_t kAlign = 256;          // region offsets
constexpr uint64_t kSector = 4096;        // O_DIRECT
constexpr uint64_t kChunk = 64ull << 20;  // one read
constexpr int kRing = 3;                  // pinned buffers in flight

uint64_t up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

}  // namespace

Result<Placement> place(const std::filesystem::path& dir, const std::vector<int>& parts, bool residual,
                        const std::vector<std::vector<char>>* hot) {
    Placement p;
    p.book.assign(parts.size(), Placement::kNone);
    p.rbook.assign(parts.size(), Placement::kNone);
    p.mats.assign(parts.size() * kExperts * 4, Placement::kNone);
    if (hot && hot->size() != parts.size()) return fail("hot expert masks: {} layers, expected {}", hot->size(), parts.size());
    for (size_t li = 0; li < parts.size(); ++li) {
        const int layer = parts[li];
        const auto path = dir / (layer < 0 ? std::string("mtp-00-experts.gguf") : std::format("layer-{:02}-experts.gguf", layer));
        auto f = read(path);
        if (!f) return std::unexpected(f.error());
        auto L = layout(*f, kExperts, kLatent, kExpertHidden);
        if (!L) return std::unexpected(L.error());
        if ((layer < 0) != L->mtp || (layer >= 0 && L->layer != layer))
            return fail("{} holds layer {}{}, expected {}", path.string(), L->layer, L->mtp ? " (MTP)" : "", layer);
        const uint32_t fi = static_cast<uint32_t>(p.paths.size());
        p.paths.push_back(path);
        p.versions.push_back(L->version);
        std::vector<Placement::Run> runs;
        auto put = [&](const Tensor* t, uint64_t& off) {
            off = p.bytes;
            runs.push_back({fi, t->offset, t->bytes, p.bytes});
            p.bytes = up(p.bytes + t->bytes, kAlign);
        };
        put(L->book, p.book[li]);
        const bool v2 = L->version == 2 && residual;
        bool any_res = false;
        for (int e = 0; e < kExperts; ++e) {
            uint64_t* m = &p.mats[(li * kExperts + static_cast<size_t>(e)) * 4];
            put(L->w1[static_cast<size_t>(e)], m[0]);
            put(L->w2[static_cast<size_t>(e)], m[1]);
            if (v2 && (!hot || (*hot)[li][static_cast<size_t>(e)])) {
                const uint64_t b0 = p.bytes;
                put(L->w1r[static_cast<size_t>(e)], m[2]);
                put(L->w2r[static_cast<size_t>(e)], m[3]);
                p.residual_bytes += p.bytes - b0;
                ++p.residual_experts;
                any_res = true;
            }
        }
        if (any_res) {
            const uint64_t b0 = p.bytes;
            put(L->rbook, p.rbook[li]);
            p.residual_bytes += p.bytes - b0;
        }
        std::sort(runs.begin(), runs.end(), [](const Placement::Run& a, const Placement::Run& b) { return a.src < b.src; });
        p.runs.insert(p.runs.end(), runs.begin(), runs.end());
    }
    return p;
}

namespace {
Result<void> read_parts(const Placement& p, uint8_t* region, cudaStream_t s, Loaded& out);

// w2 of the layers without residuals: from tile order to by-vector order, in place; what already is in it stays.
Result<void> order_w2(const Placement& p, uint8_t* region, cudaStream_t s) {
    void* scratch = nullptr;
    struct Free {
        void*& p;
        ~Free() { if (p) cudaFree(p); }
    } free_scratch{scratch};
    auto w2 = [&](size_t li, int e) { return region + p.mats[(li * kExperts + static_cast<size_t>(e)) * 4 + 1]; };
    auto done = [&](size_t li, int e) {
        uint32_t m = 0;
        return cudaMemcpy(&m, w2(li, e) + k::kVqByVectorAt, 4, cudaMemcpyDeviceToHost) == cudaSuccess && m == k::kVqByVectorMark;
    };
    for (size_t li = 0; li < p.layers(); ++li) {
        if (p.rbook[li] != Placement::kNone || done(li, kExperts - 1)) continue;   // the experts go in order: the last one says all
        if (!scratch && cudaMalloc(&scratch, k::kVqTileScratch) != cudaSuccess) return fail("hVQ load: no scratch");
        for (int e = 0; e < kExperts; ++e)
            if (!done(li, e) && k::vq_by_vector(w2(li, e), true, static_cast<uint8_t*>(scratch), s) != cudaSuccess)
                return fail("hVQ load: ordering w2 of layer {} expert {} failed", li, e);
        if (cudaStreamSynchronize(s) != cudaSuccess) return fail("hVQ load: ordering w2 failed");
    }
    return {};
}

// The dead rows of a layer's w1 matrices out of the way (vq_moe.h vq_pack_w1), in place; a held region may be packed already.
// live: the layer's table on the device. Returns the share of dead rows; 0: the layer has all but none and stays as it is.
Result<double> pack_w1(const Placement& p, size_t li, uint8_t* region, uint8_t* live, void*& scratch, cudaStream_t s) {
    std::vector<uint8_t> head(128 + 2 * static_cast<size_t>(kExpertHidden));
    std::vector<uint16_t> bits(static_cast<size_t>(kExperts) * k::kVqRowGroups), gains(kExpertHidden);
    std::vector<char> packed(kExperts);
    std::vector<std::vector<uint16_t>> zeroed(kExperts);
    auto w1 = [&](int e) { return region + p.mats[(li * kExperts + static_cast<size_t>(e)) * 4]; };
    int64_t dead = 0;
    bool any_packed = false;
    for (int e = 0; e < kExperts; ++e) {
        if (cudaMemcpy(head.data(), w1(e), head.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("hVQ load: the gains of layer {}", li);
        uint32_t mark = 0;
        std::memcpy(&mark, head.data() + k::kVqPackedAt, 4);
        if (mark != 0 && mark != k::kVqPackedMark) return fail("hVQ load: layer {} expert {}: an unknown mark {:x}", li, e, mark);
        std::memcpy(gains.data(), head.data() + 128, gains.size() * 2);
        packed[static_cast<size_t>(e)] = mark != 0, any_packed = any_packed || mark != 0;
        dead += k::vq_live(gains.data(), mark != 0, bits.data() + static_cast<size_t>(e) * k::kVqRowGroups);
        zeroed[static_cast<size_t>(e)] = gains;
    }
    const double share = static_cast<double>(dead) / (static_cast<double>(kExperts) * kExpertHidden);
    if (share < 0.01 && !any_packed) return 0.0;
    if (!scratch && cudaMalloc(&scratch, k::kVqTileScratch) != cudaSuccess) return fail("hVQ load: no scratch");
    if (cudaMemcpy(live, bits.data(), bits.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) return fail("hVQ load: the living rows of layer {}", li);
    for (int e = 0; e < kExperts; ++e) {
        if (packed[static_cast<size_t>(e)]) continue;
        const uint32_t mark = k::kVqPackedMark;
        if (k::vq_pack_w1(w1(e), reinterpret_cast<const uint16_t*>(live) + static_cast<size_t>(e) * k::kVqRowGroups, static_cast<uint8_t*>(scratch), s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess ||
            cudaMemcpy(w1(e) + 128, zeroed[static_cast<size_t>(e)].data(), gains.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(w1(e) + k::kVqPackedAt, &mark, 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("hVQ load: packing w1 of layer {} expert {} failed", li, e);
    }
    return share;
}
}  // namespace

Result<Loaded> load(const Placement& p, uint8_t* region, const uint8_t** tables, cudaStream_t s, bool held) {
    const auto t0 = std::chrono::steady_clock::now();
    Loaded out;
    if (!held) FP4_TRY(read_parts(p, region, s, out));
    FP4_TRY(order_w2(p, region, s));   // a held region may come from before this order
    if (!tables) return out;

    // pointer tables
    const size_t L = p.layers();
    std::vector<const uint8_t*> host(L * kExperts * 4, nullptr);
    for (size_t i = 0; i < host.size(); ++i)
        if (p.mats[i] != Placement::kNone) host[i] = region + p.mats[i];
    if (cudaMemcpy(tables, host.data(), host.size() * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("hVQ load: the pointer tables");
    out.layers.resize(L);
    void* scratch = nullptr;
    struct Free {
        void*& p;
        ~Free() { if (p) cudaFree(p); }
    } free_scratch{scratch};
    // NIBBLER_NANO_VQ_PACK=0: a region that is not packed yet stays so (A B)
    const char* pe = std::getenv("NIBBLER_NANO_VQ_PACK");
    const bool pack = !(pe && pe[0] == '0');
    for (size_t li = 0; li < L; ++li) {
        out.layers[li].book = region + p.book[li];
        out.layers[li].rbook = p.rbook[li] == Placement::kNone ? nullptr : region + p.rbook[li];
        out.layers[li].mats = tables + li * kExperts * 4;
        out.layers[li].tiled = true;
        out.layers[li].byvec = p.rbook[li] == Placement::kNone;
        if (out.layers[li].byvec && pack) {
            uint8_t* live = reinterpret_cast<uint8_t*>(tables) + p.pointer_bytes() + li * Placement::kLiveBytes;
            auto d = pack_w1(p, li, region, live, scratch, s);
            if (!d) return std::unexpected(d.error());
            if (*d > 0) out.layers[li].live = reinterpret_cast<const uint16_t*>(live);
            out.dead += *d / static_cast<double>(L);
        }
    }
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

namespace {

Result<void> read_parts(const Placement& p, uint8_t* region, cudaStream_t s, Loaded& out) {
    // the ring: pinned, page aligned (O_DIRECT), one event per buffer
    struct Ring {
        uint8_t* buf[kRing] = {};
        cudaEvent_t ev[kRing] = {};
        ~Ring() {
            for (int i = 0; i < kRing; ++i) {
                if (ev[i]) cudaEventDestroy(ev[i]);
                if (buf[i]) cudaFreeHost(buf[i]);
            }
        }
    } ring;
    for (int i = 0; i < kRing; ++i) {
        if (cudaHostAlloc(reinterpret_cast<void**>(&ring.buf[i]), kChunk, cudaHostAllocDefault) != cudaSuccess)
            return fail("hVQ load: no pinned buffer of {} MiB", kChunk >> 20);
        if (cudaEventCreateWithFlags(&ring.ev[i], cudaEventDisableTiming) != cudaSuccess) return fail("hVQ load: no event");
    }
    int slot = 0;
    size_t r = 0;
    while (r < p.runs.size()) {
        const uint32_t fi = p.runs[r].file;
        size_t r_end = r;
        while (r_end < p.runs.size() && p.runs[r_end].file == fi) ++r_end;
        const std::string path = p.paths[fi].string();
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        const bool direct = fd >= 0;
        if (!direct) fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return fail("cannot open {}", path);
        struct Fd {
            int fd;
            ~Fd() { ::close(fd); }
        } guard{fd};
        // chunks of the file that hold a run, in order
        size_t cur = r;
        uint64_t pos = p.runs[r].src / kSector * kSector;
        while (cur < r_end) {
            if (pos + kChunk <= p.runs[cur].src) pos = p.runs[cur].src / kSector * kSector;   // skip a gap of whole chunks
            cudaEventSynchronize(ring.ev[slot]);   // the buffer's previous copies are done
            uint8_t* b = ring.buf[slot];
            uint64_t got = 0;
            while (got < kChunk) {
                const ssize_t n = ::pread(fd, b + got, kChunk - got, static_cast<off_t>(pos + got));
                if (n < 0) return fail("read {} at {}: {}", path, pos + got, std::strerror(errno));
                if (n == 0) break;
                got += static_cast<uint64_t>(n);
                if (direct && got % kSector) break;   // the file's end
            }
            out.read_bytes += got;
            const uint64_t end = pos + got;
            // copy every run's part inside [pos, end)
            for (size_t i = cur; i < r_end && p.runs[i].src < end; ++i) {
                const Placement::Run& u = p.runs[i];
                const uint64_t a = std::max(u.src, pos), z = std::min(u.src + u.bytes, end);
                if (a >= z) continue;
                if (cudaMemcpyAsync(region + u.dst + (a - u.src), b + (a - pos), z - a, cudaMemcpyHostToDevice, s) != cudaSuccess)
                    return fail("hVQ load: copy of {} failed", path);
            }
            if (cudaEventRecord(ring.ev[slot], s) != cudaSuccess) return fail("hVQ load: event");
            while (cur < r_end && p.runs[cur].src + p.runs[cur].bytes <= end) ++cur;
            if (got < kChunk && cur < r_end) return fail("{} ends at {}, a tensor needs {}", path, end, p.runs[cur].src + p.runs[cur].bytes);
            if (!direct) ::posix_fadvise(fd, static_cast<off_t>(pos), static_cast<off_t>(got), POSIX_FADV_DONTNEED);
            pos = end;
            slot = (slot + 1) % kRing;
        }
        r = r_end;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) return fail("hVQ load: the copies failed");

    // every matrix in place to the order the kernels read (vq_moe.h vq_tile: same bytes, same bits, faster reads)
    {
        void* scratch = nullptr;
        if (cudaMalloc(&scratch, k::kVqTileScratch) != cudaSuccess) return fail("hVQ load: no tiling scratch");
        struct Free {
            void* p;
            ~Free() { cudaFree(p); }
        } free_scratch{scratch};
        auto at = [&](uint64_t off) { return off == Placement::kNone ? nullptr : region + off; };
        for (size_t li = 0; li < p.layers(); ++li)
            for (int e = 0; e < kExperts; ++e) {
                const uint64_t* m = &p.mats[(li * kExperts + static_cast<size_t>(e)) * 4];
                if (k::vq_tile(true, at(m[0]), at(m[2]), static_cast<uint8_t*>(scratch), s) != cudaSuccess ||
                    k::vq_tile(false, at(m[1]), at(m[3]), static_cast<uint8_t*>(scratch), s) != cudaSuccess)
                    return fail("hVQ load: tiling layer {} expert {} failed", li, e);
            }
        if (cudaStreamSynchronize(s) != cudaSuccess) return fail("hVQ load: tiling failed");
    }
    return {};
}

}  // namespace

}  // namespace fp4::nano::vq
