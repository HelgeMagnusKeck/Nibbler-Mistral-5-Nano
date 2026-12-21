// place.cuh - CTA placement under PDL and the L2 prefetch before the PDL wait (src/nano README "CTA placement under
// PDL"). A kernel launched with programmatic dependent launch starts while the kernel before it still holds SMs, so the
// CTAs of a small grid pile onto the SMs that are free (measured: sparse w2's 80 CTAs on 17-24 SMs, up to 5 on one).
// smem() pads such a launch's dynamic shared memory so that at most ceil(grid / 48) of its CTAs fit on one SM; the
// others wait for an SM of their own. Only where a CTA runs changes, never what it computes. Host code only.
#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <mutex>
#include <vector>

namespace fp4::kern::place {

constexpr int kSMs = 48;

// Sparse w2 and its parts sum (src/nano moe_sparse.cu): grids of at most sparse() x 48 CTAs are spread; 0 = off.
// NIBBLER_PLACE_SPARSE (read once, default 2); set_sparse() for A B runs (a graph keeps the launches it captured).
// Spreading every product's small grid this way, or by named barriers, was slower (README).
int& sparse_ref();   // prod.cu
inline int sparse() { return sparse_ref(); }
inline void set_sparse(int w) { sparse_ref() = w; }
// L2 prefetch per warp before the PDL wait, bytes (prodcore::run, k8core::run: Dense, Dense8; prefetch_for()). 0 = off.
// NIBBLER_PREFETCH (read once, default 32768); set_prefetch() for A B runs.
int& prefetch_ref();   // prod.cu
inline int prefetch() { return prefetch_ref(); }
inline void set_prefetch(int b) { prefetch_ref() = b; }
// Only products of at most prefetch_rows() rows (their ncap) prefetch: from 8 rows on the prefetch made a decode step
// slower (8 rows -1 to -2.6 %, 16-32 rows -4 to -5 % without it), at 1-6 rows faster (src/nano README "Prefetch only
// up to 7 rows"). NIBBLER_PREFETCH_ROWS (read once, default 7; 32 = every product); set_prefetch_rows() for
// A B runs.
int& prefetch_rows_ref();   // prod.cu
inline int prefetch_rows() { return prefetch_rows_ref(); }
inline void set_prefetch_rows(int r) { prefetch_rows_ref() = r; }
inline int prefetch_for(int rows) { return rows <= prefetch_rows_ref() ? prefetch_ref() : 0; }

struct Entry {
    const void* f;
    int block, smem, k, out;
};

// The dynamic shared memory of a launch of `f` (block threads, smem bytes of its own) that lets at most k CTAs of it
// share an SM (smem itself when no more fit anyway, or when the queries fail). query = false: only what an earlier
// call found (smem itself if none did), for launches inside a stream capture, where cudaFuncSetAttribute would end
// the capture (warm() runs the queries before).
inline int smem_for(const void* f, int block, int smem, int k, bool query = true) {
    static std::mutex mu;
    static std::vector<Entry> cache;
    std::lock_guard<std::mutex> lock(mu);
    for (const Entry& e : cache)
        if (e.f == f && e.block == block && e.smem == smem && e.k == k) return e.out;
    if (!query) return smem;
    int out = smem, occ = 0, dev = 0, per_sm = 0, optin = 0, reserved = 0;
    bool failed = true;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, block, smem) == cudaSuccess &&
        cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev) == cudaSuccess)
        failed = false;
    if (!failed && occ > k) {
        // k + 1 CTAs must not fit: (k + 1) (s + reserved) > per_sm; then step up until the occupancy query agrees
        // (static shared memory counts too, and a total above 48 KB needs the attribute, which is only ever raised:
        // a launch of another k may use the larger size)
        int s = (per_sm / (k + 1) - reserved + 128) & ~127;
        if (s < smem) s = smem;
        bool ok = false;
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, f) != cudaSuccess) failed = true;
        for (int have = fa.maxDynamicSharedSizeBytes; !failed && s <= optin; s += 128) {
            int o = 0;
            bool bad = false;
            if (s > have) {
                bad = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, s) != cudaSuccess;
                have = s;
            }
            if (bad || cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, f, block, s) != cudaSuccess) {
                failed = true;
                break;
            }
            if (o <= k) {
                ok = o >= 1;
                break;
            }
        }
        if (ok) out = s;
    }
    if (failed) cudaGetLastError();   // a failed query leaves no error behind for the launch
    cache.push_back({f, block, smem, k, out});
    return out;
}

// smem for a launch of `grid` CTAs on stream s: padded when the grid has at most w x 48 CTAs (w > 0).
template <class K>
int smem(K kernel, int grid, int block, int smem_own, int w, cudaStream_t s) {
    if (w <= 0 || grid > w * kSMs) return smem_own;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const bool query = cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone;
    return smem_for(reinterpret_cast<const void*>(kernel), block, smem_own, (grid + kSMs - 1) / kSMs, query);
}

// The queries of smem() for k = 1 .. w CTAs per SM, outside any capture (at load).
template <class K>
void warm(K kernel, int block, int smem_own, int w) {
    for (int k = 1; k <= w; ++k) smem_for(reinterpret_cast<const void*>(kernel), block, smem_own, k);
}

}  // namespace fp4::kern::place
