// kvpool.cu - what a KV pool shared by all slots would cost the attention kernels (Nano levers 20 / 33): reads of the
// indexer keys and gathers of K|V rows through a page table against contiguous per-slot rows, and the alternative
// that keeps the kernels as they are - per-slot address ranges reserved once and backed on demand (CUDA virtual memory
// management): whether a range that large can be reserved, what a map and an unmap cost, how fast mapped memory reads,
// and (lever 31, part "alias") the same chunk at two addresses, which conversations that begin the same share.
// Driver calls through the runtime's entry points, as the engine would make them. Run through tools\gpu.ps1.
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <type_traits>
#include <vector>

#include "lab/common/lab.h"

namespace {

// ---------------------------------------------------------------- the driver's virtual memory calls
struct Vmm {
    decltype(&::cuMemCreate) create = nullptr;
    decltype(&::cuMemAddressReserve) reserve = nullptr;
    decltype(&::cuMemMap) map = nullptr;
    decltype(&::cuMemSetAccess) access = nullptr;
    decltype(&::cuMemGetAllocationGranularity) gran = nullptr;
    decltype(&::cuMemUnmap) unmap = nullptr;
    decltype(&::cuMemRelease) release = nullptr;
    decltype(&::cuMemAddressFree) addr_free = nullptr;
    bool ok = false;
    Vmm() {
        auto get = [](const char* name, auto& fn) {
            void* p = nullptr;
            cudaDriverEntryPointQueryResult q{};
            if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p)
                fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
            return fn != nullptr;
        };
        ok = get("cuMemCreate", create) && get("cuMemAddressReserve", reserve) && get("cuMemMap", map) &&
             get("cuMemSetAccess", access) && get("cuMemGetAllocationGranularity", gran) && get("cuMemUnmap", unmap) &&
             get("cuMemRelease", release) && get("cuMemAddressFree", addr_free);
    }
};

CUmemAllocationProp dev_prop() {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = 0;
    return p;
}

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A reserved range mapped chunk by chunk (each chunk its own physical allocation, as an on-demand pool would map it).
struct Range {
    CUdeviceptr va = 0;
    size_t bytes = 0, chunk = 0;
    std::vector<CUmemGenericAllocationHandle> h;
};

bool map_chunk(const Vmm& v, Range& r, size_t c) {
    const CUmemAllocationProp prop = dev_prop();
    CUmemGenericAllocationHandle h = 0;
    if (v.create(&h, r.chunk, &prop, 0) != CUDA_SUCCESS) return false;
    const CUdeviceptr at = r.va + c * r.chunk;
    if (v.map(at, r.chunk, 0, h, 0) != CUDA_SUCCESS) {
        v.release(h);
        return false;
    }
    CUmemAccessDesc a{};
    a.location = prop.location;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (v.access(at, r.chunk, &a, 1) != CUDA_SUCCESS) {
        v.unmap(at, r.chunk);
        v.release(h);
        return false;
    }
    r.h[c] = h;
    return true;
}

void unmap_chunk(const Vmm& v, Range& r, size_t c) {
    if (!r.h[c]) return;
    v.unmap(r.va + c * r.chunk, r.chunk);
    v.release(r.h[c]);
    r.h[c] = 0;
}

// ---------------------------------------------------------------- kernels
// Token t of slot s, word w (4 bytes): the value every layout holds there, so all reads must give the same sums.
__host__ __device__ inline uint32_t val(uint32_t s, uint32_t t, uint32_t w) {
    uint32_t x = s * 0x9E3779B1u ^ t * 0x85EBCA77u ^ w * 0xC2B2AE3Du;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    return x ^ (x >> 12);
}

// Where token t of slot s lies: contiguous (slot x C + t) or through the table (page of P tokens).
template <bool PAGED>
__device__ inline size_t row_of(const int32_t* table, int pages_per_slot, int P, int C, int s, int t) {
    if constexpr (PAGED) return (size_t)table[s * pages_per_slot + t / P] * P + (size_t)(t % P);
    else return (size_t)s * C + (size_t)t;
}

// Fills rows of `rb` bytes for slots x C tokens in the layout.
template <bool PAGED>
__global__ void fill(uint32_t* d, const int32_t* table, int pages_per_slot, int P, int C, int slots, int rb) {
    const int words = rb / 4;
    const size_t n = (size_t)slots * C * words;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int w = (int)(i % words);
        const size_t st = i / words;
        const int t = (int)(st % C), s = (int)(st / C);
        d[row_of<PAGED>(table, pages_per_slot, P, C, s, t) * words + w] = val(s, t, w);
    }
}

// The decode score kernel's read: every key of tokens 0 .. len - 1 of a slot, rows of 128 bytes, in tiles of 128
// keys (16 KB) as its bulk copies take them; the CTA's tiles strided over the grid's y. One page lookup per tile (or
// per 64 keys when the pages are smaller). Sum of words, so nothing is skipped.
template <bool PAGED>
__global__ void __launch_bounds__(256) stream_keys(const uint4* __restrict__ d, const int32_t* __restrict__ table, int pages_per_slot,
                                                   int P, int C, int len, unsigned long long* out) {
    const int s = blockIdx.x;
    uint32_t acc = 0;
    constexpr int kTile = 128, kU4 = 128 / 16;   // keys per tile, uint4 per key
    for (int t0 = blockIdx.y * kTile; t0 < len; t0 += gridDim.y * kTile) {
        // 256 threads x 4 uint4 = 1,024 uint4 = 128 keys
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int e = threadIdx.x + 256 * k, key = t0 + e / kU4;
            if (key >= len) break;
            const size_t row = row_of<PAGED>(table, pages_per_slot, P, C, s, key);
            const uint4 x = __ldcs(d + row * kU4 + e % kU4);
            acc += x.x + x.y + x.z + x.w;
        }
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, (unsigned long long)acc);
}

// The attention's read: per query row its 2,048 selected keys, whole K|V rows of `rb` bytes (528: kv8), a warp per
// key. sel [rows][2048] positions in the row's slot.
template <bool PAGED>
__global__ void __launch_bounds__(256) gather_rows(const uint32_t* __restrict__ d, const int32_t* __restrict__ table, int pages_per_slot,
                                                   int P, int C, const int32_t* __restrict__ sel, const int32_t* __restrict__ slot_of,
                                                   int rb, unsigned long long* out) {
    const int r = blockIdx.x, s = slot_of[r], lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int words = rb / 4;
    uint32_t acc = 0;
    for (int k = blockIdx.y * 8 + warp; k < 2048; k += gridDim.y * 8) {
        const int t = sel[r * 2048 + k];
        const size_t row = row_of<PAGED>(table, pages_per_slot, P, C, s, t);
        const uint32_t* p = d + row * words;
        for (int w = lane; w < words; w += 32) acc += __ldcs(p + w);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (lane == 0) atomicAdd(out, (unsigned long long)acc);
}

// ---------------------------------------------------------------- the page part
struct Layout {
    int P = 0, pages_per_slot = 0;
    int32_t* table = nullptr;   // device
};

// A random placement of every slot's pages in a pool of exactly slots x C tokens
Layout make_table(int slots, int C, int P, std::mt19937& rng) {
    Layout L;
    L.P = P;
    L.pages_per_slot = C / P;
    std::vector<int32_t> t(static_cast<size_t>(slots) * L.pages_per_slot);
    for (size_t i = 0; i < t.size(); ++i) t[i] = static_cast<int32_t>(i);
    std::shuffle(t.begin(), t.end(), rng);
    CK(cudaMalloc(&L.table, t.size() * 4));
    CK(cudaMemcpy(L.table, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    return L;
}

int page_part() {
    std::mt19937 rng(7);
    constexpr int kSlots = 8, kC = 524288;   // 8 slots x 512K tokens: 512 MiB of 128-byte keys, 2.2 GB of 528-byte rows
    constexpr int kKeyB = 128, kRowB = 528;
    unsigned long long* out = nullptr;
    CK(cudaMalloc(&out, 8));
    unsigned* scratch = nullptr;
    CK(cudaMalloc(&scratch, 64));
    int bad = 0;

    // --- indexer keys, the score kernel's stream
    const size_t keyb = static_cast<size_t>(kSlots) * kC * kKeyB;
    void* kd = nullptr;
    CK(cudaMalloc(&kd, keyb));
    lab::raw_read(kd, keyb, scratch);
    // the expected sum on the CPU for one slot length
    const int len = kC;   // every key of every slot (decode at 512K context)
    unsigned long long want = 0;
    for (int s = 0; s < kSlots; ++s)
        for (int t = 0; t < len; ++t)
            for (int w = 0; w < kKeyB / 4; ++w) want += val(s, t, w);
    // the kernel sums per thread in 32 bits and then adds: compare modulo 2^32 per thread is not the same, so compare
    // contiguous against paged and both against the CPU's sum modulo 2^32 of the whole
    auto run_keys = [&](bool paged, Layout L, const char* name) {
        if (paged) fill<true><<<1024, 256>>>((uint32_t*)kd, L.table, L.pages_per_slot, L.P, kC, kSlots, kKeyB);
        else fill<false><<<1024, 256>>>((uint32_t*)kd, nullptr, 0, 1, kC, kSlots, kKeyB);
        CK(cudaGetLastError());
        CK(cudaMemset(out, 0, 8));
        const dim3 grid(kSlots, 48);
        if (paged) stream_keys<true><<<grid, 256>>>((const uint4*)kd, L.table, L.pages_per_slot, L.P, kC, len, out);
        else stream_keys<false><<<grid, 256>>>((const uint4*)kd, nullptr, 0, 1, kC, len, out);
        CK(cudaDeviceSynchronize());
        unsigned long long got = 0;
        CK(cudaMemcpy(&got, out, 8, cudaMemcpyDeviceToHost));
        if (static_cast<uint32_t>(got) != static_cast<uint32_t>(want)) {
            std::printf("WRONG %s: sum %llx, CPU %llx (mod 2^32)\n", name, got, want);
            ++bad;
        }
        const lab::Timing t = lab::time_gpu([&] {
            if (paged) stream_keys<true><<<grid, 256>>>((const uint4*)kd, L.table, L.pages_per_slot, L.P, kC, len, out);
            else stream_keys<false><<<grid, 256>>>((const uint4*)kd, nullptr, 0, 1, kC, len, out);
        });
        lab::report(name, static_cast<double>(keyb), t);
    };
    run_keys(false, Layout{}, "keys contiguous per slot");
    for (int P : {64, 256, 2048}) {
        Layout L = make_table(kSlots, kC, P, rng);
        char name[64];
        std::snprintf(name, sizeof name, "keys paged, %d-token pages", P);
        run_keys(true, L, name);
        CK(cudaFree(L.table));
    }
    CK(cudaFree(kd));

    // --- K|V rows, the attention's gather: 64 query rows (8 slots x a window of 8), 2,048 keys each
    const size_t rowb = static_cast<size_t>(kSlots) * kC * kRowB;
    void* rd = nullptr;
    CK(cudaMalloc(&rd, rowb));
    constexpr int kRows = 64;
    std::vector<int32_t> sel(static_cast<size_t>(kRows) * 2048), slot_of(kRows);
    for (int r = 0; r < kRows; ++r) {
        slot_of[static_cast<size_t>(r)] = r % kSlots;
        std::vector<int32_t> p(2048);
        std::uniform_int_distribution<int32_t> u(0, kC - 1);
        for (auto& x : p) x = u(rng);
        std::sort(p.begin(), p.end());   // the selection is in ascending position order
        std::copy(p.begin(), p.end(), sel.begin() + static_cast<ptrdiff_t>(r) * 2048);
    }
    int32_t *dsel = nullptr, *dslot = nullptr;
    CK(cudaMalloc(&dsel, sel.size() * 4));
    CK(cudaMalloc(&dslot, slot_of.size() * 4));
    CK(cudaMemcpy(dsel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dslot, slot_of.data(), slot_of.size() * 4, cudaMemcpyHostToDevice));
    unsigned long long gwant = 0;
    for (int r = 0; r < kRows; ++r)
        for (int k = 0; k < 2048; ++k)
            for (int w = 0; w < kRowB / 4; ++w)
                gwant += val(static_cast<uint32_t>(slot_of[static_cast<size_t>(r)]), static_cast<uint32_t>(sel[static_cast<size_t>(r) * 2048 + k]), w);
    const double gbytes = static_cast<double>(kRows) * 2048 * kRowB;
    auto run_rows = [&](bool paged, Layout L, const char* name) {
        if (paged) fill<true><<<1024, 256>>>((uint32_t*)rd, L.table, L.pages_per_slot, L.P, kC, kSlots, kRowB);
        else fill<false><<<1024, 256>>>((uint32_t*)rd, nullptr, 0, 1, kC, kSlots, kRowB);
        CK(cudaGetLastError());
        CK(cudaMemset(out, 0, 8));
        const dim3 grid(kRows, 16);
        auto go = [&] {
            if (paged) gather_rows<true><<<grid, 256>>>((const uint32_t*)rd, L.table, L.pages_per_slot, L.P, kC, dsel, dslot, kRowB, out);
            else gather_rows<false><<<grid, 256>>>((const uint32_t*)rd, nullptr, 0, 1, kC, dsel, dslot, kRowB, out);
        };
        go();
        CK(cudaDeviceSynchronize());
        unsigned long long got = 0;
        CK(cudaMemcpy(&got, out, 8, cudaMemcpyDeviceToHost));
        if (static_cast<uint32_t>(got) != static_cast<uint32_t>(gwant)) {
            std::printf("WRONG %s: sum %llx, CPU %llx (mod 2^32)\n", name, got, gwant);
            ++bad;
        }
        lab::report(name, gbytes, lab::time_gpu(go, 20));
    };
    run_rows(false, Layout{}, "kv8 rows gathered, contiguous");
    for (int P : {64, 256}) {
        Layout L = make_table(kSlots, kC, P, rng);
        char name[64];
        std::snprintf(name, sizeof name, "kv8 rows gathered, %d-token pages", P);
        run_rows(true, L, name);
        CK(cudaFree(L.table));
    }
    CK(cudaFree(rd));
    CK(cudaFree(dsel));
    CK(cudaFree(dslot));
    CK(cudaFree(out));
    CK(cudaFree(scratch));
    return bad;
}

// ---------------------------------------------------------------- the VMM part
int vmm_part(double reserve_gib) {
    Vmm v;
    if (!v.ok) {
        std::printf("WRONG: no virtual memory management entry points\n");
        return 1;
    }
    const CUmemAllocationProp prop = dev_prop();
    size_t g = 0;
    if (v.gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return 1;
    std::printf("granularity %zu KiB\n", g >> 10);
    int bad = 0;
    // a reservation the size a pool of 16 slots x 1M tokens would ask for (kv8 + indexer keys: about 100 GB)
    {
        CUdeviceptr va = 0;
        const size_t bytes = static_cast<size_t>(reserve_gib * 1073741824.0) / g * g;
        const double t0 = now_us();
        const CUresult r = v.reserve(&va, bytes, 0, 0, 0);
        const double t1 = now_us();
        std::printf("RESULT reserve %.0f GiB of addresses: %s in %.1f us\n", reserve_gib, r == CUDA_SUCCESS ? "ok" : "FAILED", t1 - t0);
        if (r == CUDA_SUCCESS) {
            // map one chunk at its far end, write it, read it back
            Range R{va, bytes, g, std::vector<CUmemGenericAllocationHandle>(bytes / g, 0)};
            const size_t c = bytes / g - 1;
            if (!map_chunk(v, R, c)) {
                std::printf("WRONG: map at the end of the reservation failed\n");
                ++bad;
            } else {
                CK(cudaMemset(reinterpret_cast<void*>(va + c * g), 0x5A, g));
                uint8_t b = 0;
                CK(cudaMemcpy(&b, reinterpret_cast<void*>(va + c * g + g - 1), 1, cudaMemcpyDeviceToHost));
                if (b != 0x5A) std::printf("WRONG: the far chunk read %02x\n", b), ++bad;
                unmap_chunk(v, R, c);
            }
            v.addr_free(va, bytes);
        } else {
            ++bad;
        }
    }
    unsigned* scratch = nullptr;
    CK(cudaMalloc(&scratch, 64));
    // map 1 GiB in chunks of 2 and 8 MiB: host time per map, the first write, the read speed, the unmap
    for (size_t chunk : {g, 4 * g}) {
        const size_t bytes = size_t{1} << 30;
        Range R;
        R.bytes = bytes, R.chunk = chunk;
        R.h.assign(bytes / chunk, 0);
        if (v.reserve(&R.va, bytes, 0, 0, 0) != CUDA_SUCCESS) return bad + 1;
        std::vector<double> mt;
        for (size_t c = 0; c < R.h.size(); ++c) {
            const double t0 = now_us();
            if (!map_chunk(v, R, c)) {
                std::printf("WRONG: map %zu failed\n", c);
                return bad + 1;
            }
            mt.push_back(now_us() - t0);
        }
        std::sort(mt.begin(), mt.end());
        std::printf("RESULT map of a %zu MiB chunk (create + map + access): median %.1f us, best %.1f, worst %.1f (%zu chunks)\n",
                    chunk >> 20, mt[mt.size() / 2], mt.front(), mt.back(), mt.size());
        const lab::Timing z = lab::time_gpu([&] { CK(cudaMemsetAsync(reinterpret_cast<void*>(R.va), 0, bytes)); }, 1);
        lab::report(chunk == g ? "first write of 1 GiB, 2 MiB chunks" : "first write of 1 GiB, 8 MiB chunks", static_cast<double>(bytes), z);
        lab::raw_read(reinterpret_cast<void*>(R.va), bytes, scratch);
        std::vector<double> ut;
        for (size_t c = 0; c < R.h.size(); ++c) {
            const double t0 = now_us();
            unmap_chunk(v, R, c);
            ut.push_back(now_us() - t0);
        }
        std::sort(ut.begin(), ut.end());
        std::printf("RESULT unmap + release of a %zu MiB chunk: median %.1f us, best %.1f, worst %.1f\n", chunk >> 20,
                    ut[ut.size() / 2], ut.front(), ut.back());
        v.addr_free(R.va, bytes);
    }
    // the same 1 GiB from cudaMalloc, for the ceiling of this session
    void* d = nullptr;
    CK(cudaMalloc(&d, size_t{1} << 30));
    CK(cudaMemset(d, 0, size_t{1} << 30));
    std::printf("cudaMalloc, the same size:\n");
    lab::raw_read(d, size_t{1} << 30, scratch);
    CK(cudaFree(d));
    CK(cudaFree(scratch));
    return bad;
}

// ---------------------------------------------------------------- one chunk at two addresses (lever 31)
// What a prefix shared by several conversations needs: the same physical chunk mapped under two ranges, written through
// one, read through the other after the write ended (stream order); the bytes stay when one of the two is unmapped;
// what the maps cost against copies of the same bytes, an unmap of a whole run in one call against chunk by chunk, and
// the read speed through the second address.
int alias_part(double reserve_gib) {
    Vmm v;
    if (!v.ok) return std::printf("WRONG: no virtual memory management entry points\n"), 1;
    const CUmemAllocationProp prop = dev_prop();
    size_t g = 0;
    if (v.gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return 1;
    int bad = 0;
    for (double gib : {reserve_gib, 4 * reserve_gib}) {
        CUdeviceptr va = 0;
        const size_t bytes = static_cast<size_t>(gib * 1073741824.0) / g * g;
        const double t0 = now_us();
        const CUresult r = v.reserve(&va, bytes, g, 0, 0);
        const double t1 = now_us();
        std::printf("RESULT reserve %.0f GiB of addresses: %s in %.1f us\n", gib, r == CUDA_SUCCESS ? "ok" : "FAILED", t1 - t0);
        if (r == CUDA_SUCCESS) v.addr_free(va, bytes);
    }
    constexpr size_t kN = 256;   // chunks: 512 MiB
    CUdeviceptr a = 0, b = 0;
    if (v.reserve(&a, kN * g, g, 0, 0) != CUDA_SUCCESS || v.reserve(&b, kN * g, g, 0, 0) != CUDA_SUCCESS) return 1;
    std::vector<CUmemGenericAllocationHandle> h(kN, 0);
    for (auto& x : h)
        if (v.create(&x, g, &prop, 0) != CUDA_SUCCESS) return std::printf("WRONG: create\n"), 1;
    CUmemAccessDesc acc{};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // chunks first .. first + n - 1 of a range onto the handles, one access call for the run (KvPool::map_run)
    auto map_run = [&](CUdeviceptr base, size_t n) {
        for (size_t c = 0; c < n; ++c)
            if (v.map(base + c * g, g, 0, h[c], 0) != CUDA_SUCCESS) return false;
        return v.access(base, n * g, &acc, 1) == CUDA_SUCCESS;
    };
    unsigned* scratch = nullptr;
    CK(cudaMalloc(&scratch, 64));
    double t = now_us();
    if (!map_run(a, kN)) return std::printf("WRONG: the first map\n"), 1;
    std::printf("RESULT map of %zu existing chunks, one access call: %.1f us a chunk\n", kN, (now_us() - t) / kN);
    t = now_us();
    if (!map_run(b, kN)) return std::printf("WRONG: the same chunks at a second address: refused\n"), 1;
    std::printf("RESULT the same chunks at a second address: %.1f us a chunk\n", (now_us() - t) / kN);
    // written through a, read through b; then through b, read through a
    auto host = std::vector<uint8_t>(g);
    auto reads = [&](CUdeviceptr base, uint8_t want, const char* what) {
        for (size_t c : {size_t{0}, kN / 2, kN - 1}) {
            CK(cudaMemcpyAsync(host.data(), reinterpret_cast<void*>(base + c * g), g, cudaMemcpyDeviceToHost, nullptr));
            CK(cudaStreamSynchronize(nullptr));
            for (uint8_t x : host)
                if (x != want) return std::printf("WRONG: %s: chunk %zu reads %02x, not %02x\n", what, c, x, want), void(++bad);
        }
        std::printf("ok     %s\n", what);
    };
    CK(cudaMemsetAsync(reinterpret_cast<void*>(a), 0x31, kN * g, nullptr));
    reads(b, 0x31, "written at the first address, read at the second");
    CK(cudaMemsetAsync(reinterpret_cast<void*>(b), 0x5C, kN * g, nullptr));
    reads(a, 0x5C, "written at the second address, read at the first");
    std::printf("read at the first, then at the second address:\n");
    lab::raw_read(reinterpret_cast<void*>(a), kN * g, scratch);
    lab::raw_read(reinterpret_cast<void*>(b), kN * g, scratch);
    // a run in one unmap call, then chunk by chunk
    CK(cudaDeviceSynchronize());
    t = now_us();
    const CUresult whole = v.unmap(b, kN * g);
    std::printf("RESULT unmap of the run of %zu chunks in one call: %s, %.1f us a chunk\n", kN, whole == CUDA_SUCCESS ? "ok" : "REFUSED",
                (now_us() - t) / kN);
    if (whole != CUDA_SUCCESS) (void)cudaGetLastError();
    reads(a, 0x5C, "the first address after the second was unmapped");
    if (whole == CUDA_SUCCESS && !map_run(b, kN)) return std::printf("WRONG: mapping again\n"), 1;
    t = now_us();
    for (size_t c = 0; c < kN; ++c)
        if (v.unmap(b + c * g, g) != CUDA_SUCCESS) ++bad;
    std::printf("RESULT unmap chunk by chunk, no release: %.1f us a chunk\n", (now_us() - t) / kN);
    // runs of 4 and 32 chunks (a conversation's rows in one layer)
    for (size_t run : {size_t{4}, size_t{32}}) {
        if (!map_run(b, kN)) return 1;
        t = now_us();
        for (size_t c = 0; c < kN; c += run)
            if (v.unmap(b + c * g, run * g) != CUDA_SUCCESS) ++bad;
        std::printf("RESULT unmap in runs of %zu chunks: %.1f us a chunk\n", run, (now_us() - t) / kN);
    }
    // the copy the maps stand against: the same bytes, device to device
    void* d = nullptr;
    CK(cudaMalloc(&d, kN * g));
    lab::report("copy of 512 MiB, device to device", static_cast<double>(kN * g),
                lab::time_gpu([&] { CK(cudaMemcpyAsync(d, reinterpret_cast<void*>(a), kN * g, cudaMemcpyDeviceToDevice, nullptr)); }, 5));
    CK(cudaFree(d));
    v.unmap(a, kN * g);
    for (auto x : h) v.release(x);
    v.addr_free(a, kN * g);
    v.addr_free(b, kN * g);
    CK(cudaFree(scratch));
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    const char* what = argc > 1 ? argv[1] : "all";
    const double gib = argc > 2 ? std::atof(argv[2]) : 160.0;
    CK(cudaFree(nullptr));
    int bad = 0;
    if (std::strcmp(what, "page") == 0 || std::strcmp(what, "all") == 0) bad += page_part();
    if (std::strcmp(what, "vmm") == 0 || std::strcmp(what, "all") == 0) bad += vmm_part(gib);
    if (std::strcmp(what, "alias") == 0 || std::strcmp(what, "all") == 0) bad += alias_part(gib);
    std::printf("%s\n", bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}
