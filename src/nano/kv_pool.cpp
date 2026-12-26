// kv_pool.cpp - KvPool (kv_pool.h): the caches' reserved addresses and the physical chunks mapped under them, through
// the driver's virtual memory calls, which the runtime hands out (cudaGetDriverEntryPointByVersion): nothing more is
// linked. The chunks are created once at start, so the pool holds its memory from the start as the fixed caches did;
// only where they lie changes while the server runs.
#include "src/nano/kv_pool.h"

#include <cuda.h>

#include <algorithm>
#include <numeric>
#include <type_traits>

#include "src/gpu/gpu.h"

namespace fp4::nano {

namespace {

struct Driver {
    decltype(&::cuMemCreate) create = nullptr;
    decltype(&::cuMemAddressReserve) reserve = nullptr;
    decltype(&::cuMemMap) map = nullptr;
    decltype(&::cuMemSetAccess) access = nullptr;
    decltype(&::cuMemGetAllocationGranularity) gran = nullptr;
    decltype(&::cuMemUnmap) unmap = nullptr;
    decltype(&::cuMemRelease) release = nullptr;
    decltype(&::cuMemAddressFree) addr_free = nullptr;
    decltype(&::cuDeviceGetAttribute) attr = nullptr;
    bool ok = false;
};

const Driver& driver() {
    static const Driver d = [] {
        Driver v;
        auto get = [](const char* name, auto& fn) {
            void* p = nullptr;
            cudaDriverEntryPointQueryResult q{};
            if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p)
                fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
            return fn != nullptr;
        };
        v.ok = get("cuMemCreate", v.create) && get("cuMemAddressReserve", v.reserve) && get("cuMemMap", v.map) &&
               get("cuMemSetAccess", v.access) && get("cuMemGetAllocationGranularity", v.gran) && get("cuMemUnmap", v.unmap) &&
               get("cuMemRelease", v.release) && get("cuMemAddressFree", v.addr_free) && get("cuDeviceGetAttribute", v.attr);
        return v;
    }();
    return d;
}

CUmemAllocationProp device_prop() {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0, (void)cudaGetLastError();
    p.location.id = dev;
    return p;
}

std::unexpected<Error> drv_fail(const char* call, CUresult r) {
    return fail("KV pool: {}: {} (driver code {})", call, r == CUDA_ERROR_OUT_OF_MEMORY ? "out of memory" : "failed", static_cast<int>(r));
}

// [c0, c1) of the bytes [b0, b1)
void chunk_span(size_t b0, size_t b1, size_t& c0, size_t& c1) {
    c0 = b0 / KvPool::kChunk;
    c1 = b1 > b0 ? (b1 + KvPool::kChunk - 1) / KvPool::kChunk : c0;
}

size_t place_byte(const KvPool::Layout& L, int a, int layer, int place) {
    return (static_cast<size_t>(layer) * static_cast<size_t>(L.places) + static_cast<size_t>(place)) * static_cast<size_t>(L.stride) *
           L.row_bytes[static_cast<size_t>(a)];
}

// every place's rows of cache a start on a chunk
bool on_chunks(const KvPool::Layout& L, int a) { return static_cast<size_t>(L.stride) * L.row_bytes[static_cast<size_t>(a)] % KvPool::kChunk == 0; }

// distinct chunks under `positions` rows of `place` in every cache and layer (one place's layers can share a chunk
// where a layer's rows of all places are less than a chunk: the indexer scales of a short context)
size_t place_chunks(const KvPool::Layout& L, int place, int positions) {
    if (positions <= 0) return 0;
    size_t n = 0;
    for (int a = 0; a < KvPool::kArrays; ++a) {
        size_t next = 0;   // the layers come in ascending order of address: chunks below `next` are counted
        for (int l = 0; l < L.layers; ++l) {
            const size_t b0 = place_byte(L, a, l, place), rb = L.row_bytes[static_cast<size_t>(a)];
            size_t c0, c1;
            chunk_span(b0, b0 + static_cast<size_t>(positions) * rb, c0, c1);
            c0 = std::max(c0, next);
            if (c1 > c0) n += c1 - c0, next = c1;
        }
    }
    return n;
}

}  // namespace

int KvPool::shared_stride(const Layout& L) {
    size_t unit = 1;   // rows after which a cache's rows fall on a chunk border again
    for (int a = 0; a < 2; ++a) unit = std::lcm(unit, kChunk / std::gcd(kChunk, L.row_bytes[static_cast<size_t>(a)]));
    return static_cast<int>((static_cast<size_t>(L.context) + unit - 1) / unit * unit);
}

size_t KvPool::chunks_for(const Layout& L, int positions) {
    size_t most = 0;
    for (int s = 0; s < L.places; ++s) most = std::max(most, place_chunks(L, s, positions));
    return most;
}

int KvPool::capacity(const Layout& L, size_t chunks) {
    int lo = 0, hi = L.context;   // the most rows every place can hold alone
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (chunks_for(L, mid) <= chunks) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

size_t KvPool::shared_bytes(int a, int rows) const {
    if (rows < 2 || !on_chunks(L_, a)) return 0;
    return (static_cast<size_t>(rows) - 1) * L_.row_bytes[static_cast<size_t>(a)] / kChunk * kChunk;
}

void KvPool::range(int a, int layer, int place, int positions, size_t& c0, size_t& c1) const {
    const size_t b0 = place_byte(L_, a, layer, place);
    chunk_span(b0, b0 + static_cast<size_t>(std::max(0, positions)) * L_.row_bytes[static_cast<size_t>(a)], c0, c1);
}

Result<std::unique_ptr<KvPool>> KvPool::create(const Layout& L, size_t chunks, cudaStream_t s) {
    const Driver& d = driver();
    if (!d.ok) return fail("KV pool: the CUDA driver has no virtual memory management calls");
    if (L.layers < 1 || L.places < 1 || L.context < 1 || L.stride < L.context)
        return fail("KV pool: {} layers, {} places, context {}, {} rows apart", L.layers, L.places, L.context, L.stride);
    const CUmemAllocationProp prop = device_prop();
    int vmm = 0;
    if (CUresult r = d.attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, prop.location.id); r != CUDA_SUCCESS)
        return drv_fail("cuDeviceGetAttribute", r);
    if (!vmm) return fail("KV pool: the GPU's driver has no virtual memory management");
    size_t g = 0;
    if (CUresult r = d.gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM); r != CUDA_SUCCESS) return drv_fail("cuMemGetAllocationGranularity", r);
    if (g == 0 || kChunk % g) return fail("KV pool: the device's granularity of {} bytes does not divide the pool's {}-byte chunks", g, kChunk);
    std::unique_ptr<KvPool> p(new KvPool());
    p->L_ = L;
    p->s_ = s;
    p->ext_.assign(static_cast<size_t>(L.places), 0);
    for (int a = 0; a < kArrays; ++a) {
        const size_t bytes = place_byte(L, a, L.layers, 0);   // [layers][places][stride] rows
        const size_t n = (bytes + kChunk - 1) / kChunk;
        CUdeviceptr va = 0;
        if (CUresult r = d.reserve(&va, n * kChunk, kChunk, 0, 0); r != CUDA_SUCCESS) return drv_fail("cuMemAddressReserve", r);
        p->va_[static_cast<size_t>(a)] = va;
        p->va_bytes_[static_cast<size_t>(a)] = n * kChunk;
        p->ref_[static_cast<size_t>(a)].assign(n, 0);
        p->at_[static_cast<size_t>(a)].assign(n, -1);
    }
    p->handles_.reserve(chunks);
    for (size_t c = 0; c < chunks; ++c) {
        CUmemGenericAllocationHandle h = 0;
        if (CUresult r = d.create(&h, kChunk, &prop, 0); r != CUDA_SUCCESS) return drv_fail("cuMemCreate", r);
        p->handles_.push_back(h);
        gpu::note_held(static_cast<int64_t>(kChunk), 0);   // GET /health's "memory" counts the pool
    }
    p->zeroed_.assign(chunks, 0);
    p->uses_.assign(chunks, 0);
    p->free_.resize(chunks);
    // handed out from the back: the lowest chunks first
    for (size_t c = 0; c < chunks; ++c) p->free_[c] = static_cast<int32_t>(chunks - 1 - c);
    return p;
}

KvPool::~KvPool() {
    const Driver& d = driver();
    for (int a = 0; a < kArrays; ++a) {
        for (size_t c = 0; c < at_[static_cast<size_t>(a)].size(); ++c)
            if (at_[static_cast<size_t>(a)][c] >= 0) (void)d.unmap(va_[static_cast<size_t>(a)] + c * kChunk, kChunk);
        if (va_[static_cast<size_t>(a)]) (void)d.addr_free(va_[static_cast<size_t>(a)], va_bytes_[static_cast<size_t>(a)]);
    }
    for (unsigned long long h : handles_) {
        (void)d.release(h);
        gpu::note_held(-static_cast<int64_t>(kChunk), 0);
    }
}

int32_t KvPool::from_chunk(int a, int layer, int place, size_t c, From from) const {
    if (from.place < 0) return -1;
    const size_t k = c - place_byte(L_, a, layer, place) / kChunk;   // the same chunk of the source's rows
    return k < shared_bytes(a, from.rows) / kChunk ? at_[static_cast<size_t>(a)][place_byte(L_, a, layer, from.place) / kChunk + k] : -1;
}

size_t KvPool::grow_chunks(int place, int positions, From from) const {
    const int e0 = ext_[static_cast<size_t>(place)], e1 = std::min(positions, L_.context);
    if (e1 <= e0) return 0;
    size_t n = 0;
    for (int a = 0; a < kArrays; ++a) {
        size_t last = SIZE_MAX;   // a chunk two layers of this place share is counted once
        for (int l = 0; l < L_.layers; ++l) {
            size_t c0, o1, n1;
            range(a, l, place, e0, c0, o1);
            range(a, l, place, e1, c0, n1);
            for (size_t c = std::max(o1, c0); c < n1; ++c)
                if (ref_[static_cast<size_t>(a)][c] == 0 && c != last && from_chunk(a, l, place, c, from) < 0) ++n, last = c;
        }
    }
    return n;
}

size_t KvPool::shared_chunks() const {
    size_t n = 0;
    for (const uint32_t u : uses_) n += u > 1 ? u - 1 : 0;
    return n;
}

size_t KvPool::gain(std::span<const int> places) const {
    std::vector<uint32_t> uses = uses_;
    size_t n = 0;
    for (int a = 0; a < kArrays; ++a) {
        std::vector<uint32_t> ref = ref_[static_cast<size_t>(a)];
        for (const int p : places)
            for (int l = 0; l < L_.layers; ++l) {
                size_t c0, c1;
                range(a, l, p, ext_[static_cast<size_t>(p)], c0, c1);
                for (size_t c = c0; c < c1; ++c)
                    if (--ref[c] == 0 && --uses[static_cast<size_t>(at_[static_cast<size_t>(a)][c])] == 0) ++n;
            }
    }
    return n;
}

// A place's shared chunks are its first ones (a fork shares a beginning), so the chunk the row falls into tells.
bool KvPool::own_from(int place, int row) const {
    if (row >= ext_[static_cast<size_t>(place)]) return true;
    for (int a = 0; a < kArrays; ++a) {
        if (!on_chunks(L_, a)) continue;
        for (int l = 0; l < L_.layers; ++l) {
            const size_t c = (place_byte(L_, a, l, place) + static_cast<size_t>(row) * L_.row_bytes[static_cast<size_t>(a)]) / kChunk;
            if (uses_[static_cast<size_t>(at_[static_cast<size_t>(a)][c])] > 1) return false;
        }
    }
    return true;
}

size_t KvPool::same_bytes(int a, int layer, int src, int dst) const {
    if (!on_chunks(L_, a)) return 0;
    size_t s0, s1, d0, d1, k = 0;
    range(a, layer, src, ext_[static_cast<size_t>(src)], s0, s1);
    range(a, layer, dst, ext_[static_cast<size_t>(dst)], d0, d1);
    const std::vector<int32_t>& at = at_[static_cast<size_t>(a)];
    while (s0 + k < s1 && d0 + k < d1 && at[s0 + k] == at[d0 + k]) ++k;
    return k * kChunk;
}

bool KvPool::same_shared(int src, int dst) const {
    for (int a = 0; a < kArrays; ++a) {
        if (!on_chunks(L_, a)) continue;
        for (int l = 0; l < L_.layers; ++l) {
            size_t d0, d1;
            range(a, l, dst, ext_[static_cast<size_t>(dst)], d0, d1);
            const size_t c = d0 + same_bytes(a, l, src, dst) / kChunk;
            if (c < d1 && uses_[static_cast<size_t>(at_[static_cast<size_t>(a)][c])] > 1) return false;
        }
    }
    return true;
}

Result<void> KvPool::map_run(int a, size_t c0, size_t n) {
    const Driver& d = driver();
    const CUdeviceptr va = va_[static_cast<size_t>(a)] + c0 * kChunk;
    for (size_t k = 0; k < n; ++k) {
        const int32_t h = at_[static_cast<size_t>(a)][c0 + k];
        if (CUresult r = d.map(va + k * kChunk, kChunk, 0, handles_[static_cast<size_t>(h)], 0); r != CUDA_SUCCESS) {
            for (size_t j = 0; j < k; ++j) (void)d.unmap(va + j * kChunk, kChunk);
            return drv_fail("cuMemMap", r);
        }
    }
    const CUmemAllocationProp prop = device_prop();
    CUmemAccessDesc acc{};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (CUresult r = d.access(va, n * kChunk, &acc, 1); r != CUDA_SUCCESS) {
        for (size_t j = 0; j < n; ++j) (void)d.unmap(va + j * kChunk, kChunk);
        return drv_fail("cuMemSetAccess", r);
    }
    return {};
}

void KvPool::give_back(int a, size_t c) {
    int32_t& h = at_[static_cast<size_t>(a)][c];
    if (--uses_[static_cast<size_t>(h)] == 0) free_.push_back(h);
    h = -1;
}

void KvPool::unmap_one(int a, size_t c) {
    if (at_[static_cast<size_t>(a)][c] < 0) return;
    (void)driver().unmap(va_[static_cast<size_t>(a)] + c * kChunk, kChunk);
    give_back(a, c);
}

Result<bool> KvPool::grow(int place, int positions, From from) {
    if (place < 0 || place >= L_.places) return fail("KV pool: place {} of {}", place, L_.places);
    const int e0 = ext_[static_cast<size_t>(place)], e1 = std::min(positions, L_.context);
    if (from.place >= 0 && (from.place >= L_.places || from.place == place || e0 > 0 || from.rows < 1 || from.rows > e1 ||
                            from.rows > ext_[static_cast<size_t>(from.place)]))
        return fail("KV pool: {} rows of place {} ({} with memory) as the beginning of place {} ({}), {} rows in all", from.rows, from.place,
                    from.place < L_.places ? ext_[static_cast<size_t>(from.place)] : 0, place, e0, e1);
    if (e1 <= e0) return true;
    // the rows' new chunks; one that gets its first rows here is mapped: the source's chunk (h), or one of the free ones
    struct New {
        int a;
        size_t c;
        int32_t h;
    };
    std::vector<New> fresh;
    size_t need = 0;
    auto refs = [&](int delta) {
        for (int a = 0; a < kArrays; ++a)
            for (int l = 0; l < L_.layers; ++l) {
                size_t c0, o1, n1;
                range(a, l, place, e0, c0, o1);
                range(a, l, place, e1, c0, n1);
                for (size_t c = std::max(o1, c0); c < n1; ++c) {
                    uint32_t& r = ref_[static_cast<size_t>(a)][c];
                    if (delta > 0 && r++ == 0) fresh.push_back({a, c, from_chunk(a, l, place, c, from)}), need += fresh.back().h < 0;
                    if (delta < 0) --r;
                }
            }
    };
    refs(+1);
    if (need > free_.size()) {
        refs(-1);
        return false;
    }
    std::sort(fresh.begin(), fresh.end(), [](const New& x, const New& y) { return x.a != y.a ? x.a < y.a : x.c < y.c; });
    for (New& f : fresh) {
        if (f.h < 0) f.h = free_.back(), free_.pop_back();
        at_[static_cast<size_t>(f.a)][f.c] = f.h;
        ++uses_[static_cast<size_t>(f.h)];
    }
    // runs of consecutive chunks of one cache: their maps, one access call each, their first zeroing
    size_t done = 0;
    for (size_t i = 0; i < fresh.size();) {
        size_t j = i + 1;
        while (j < fresh.size() && fresh[j].a == fresh[i].a && fresh[j].c == fresh[j - 1].c + 1) ++j;
        if (auto r = map_run(fresh[i].a, fresh[i].c, j - i); !r) {
            for (size_t k = 0; k < done; ++k) unmap_one(fresh[k].a, fresh[k].c);
            for (size_t k = done; k < fresh.size(); ++k) give_back(fresh[k].a, fresh[k].c);
            refs(-1);
            return std::unexpected(r.error());
        }
        done = j;
        i = j;
    }
    ext_[static_cast<size_t>(place)] = e1;   // mapped and counted (a failed zeroing below leaves the pool consistent)
    // a chunk never written reads as zeros, as the fixed caches did after the arena's first write; one written before
    // holds an earlier conversation's rows, as a fixed region did past its slot's position (a fork's shared ones its
    // source's, which it is there to read; no kernel reads a row past
    // the positions of its pass: kern/dsa clamps its key reads to the last query position)
    auto unwritten = [&](size_t k) { return !zeroed_[static_cast<size_t>(at_[static_cast<size_t>(fresh[k].a)][fresh[k].c])]; };
    for (size_t i = 0; i < fresh.size();) {
        if (!unwritten(i)) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < fresh.size() && fresh[j].a == fresh[i].a && fresh[j].c == fresh[i].c + (j - i) && unwritten(j)) ++j;
        if (cudaError_t e = cudaMemsetAsync(base(fresh[i].a) + fresh[i].c * kChunk, 0, (j - i) * kChunk, s_); e != cudaSuccess)
            return std::unexpected(gpu::check(e, "KV pool: zeroing new chunks").error());
        for (size_t k = i; k < j; ++k) zeroed_[static_cast<size_t>(at_[static_cast<size_t>(fresh[k].a)][fresh[k].c])] = 1;
        i = j;
    }
    return true;
}

Result<void> KvPool::shrink(int place, int positions) {
    if (place < 0 || place >= L_.places) return fail("KV pool: place {} of {}", place, L_.places);
    const int e0 = ext_[static_cast<size_t>(place)], e1 = std::max(0, positions);
    if (e1 >= e0) return {};
    for (int a = 0; a < kArrays; ++a)
        for (int l = 0; l < L_.layers; ++l) {
            size_t c0, o1, n1;
            range(a, l, place, e0, c0, o1);
            range(a, l, place, e1, c0, n1);
            for (size_t c = std::max(n1, c0); c < o1; ++c)
                if (--ref_[static_cast<size_t>(a)][c] == 0) unmap_one(a, c);
        }
    ext_[static_cast<size_t>(place)] = e1;
    return {};
}

}  // namespace fp4::nano
