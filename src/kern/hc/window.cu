// window.cu - the hyper-connection read for windows of 1..32 rows (design A10 buckets), with the bits of the M1
// kernel (common.cuh). 48 CTAs (one per SM) of 16 warps, one grid barrier:
//   phase 0  slices: CTA b owns octets [o0, o1) of every row: fold, R' back to R, xg = bf16(R' gain) to the
//            workspace, sums of squares and injection partials                                      -> grid barrier
//   phase 1  down product: CTA = 16-row tile T x K segment s, warp = chain (as the M1 kernel), B operand = the xg
//            rows from L2; warp tree; z partials
//   phase 2  every CTA: the four scales of every row; lo = bf16(silu(z / 4)) for this CTA's share of the (row, k)
//            pairs; CTA j: row j's injection weights
//   phase 3  up product (warp = quad) on all lo rows; mixed
// After the barrier the CTAs hand z and lo on as tagged words (one 64-bit store holds the value and the launch's
// tag, so a reader that sees the tag sees the value): a gpu-scope fence waits until every bulk copy the SM has in
// flight has landed, 3-10 us per grid barrier while the weights stream (README "Window kernel"). The one barrier
// left comes early, while the W_down rows are still on their way, and costs nothing.
// Thread kPump streams the weights by TMA with a bounded number of pieces in flight and pumps inside every wait (with
// the whole 8.5 MB requested at once, every activation load queued behind it for ~15 us; a separate producer warp
// would cap the registers at 96).
#include "src/kern/hc/common.cuh"

namespace fp4::hc::detail {
namespace {

constexpr int kWin = kMaxWindow;
constexpr int kMaxQuads = 11;                             // up quads per CTA: 10 or 11
constexpr int kRegion = kMaxQuads * 16 * kRank * 2;       // 90,112 B: W_down tile (<= 88,064), reduction, W_up tiles,
                                                          // then lo rows 16..31
constexpr int kLoRows = 16;                               // lo rows 0..15 in their own buffer, gathered early
constexpr int kSmLo = kRegion;                            // [16][256] bf16
constexpr int kSmScale = kSmLo + kLoRows * kRank * 2;     // [32][4] f32 rsqrt(ms + eps)
constexpr int kSmSent = kSmScale + kWin * 16;             // 16 sentinel slots of 16 B
constexpr int kSmBar = kSmSent + 16 * 16;                 // mbarriers:
constexpr int kBarDown = 0;                               //   16, one per W_down row
constexpr int kBarSent = 16;                              //   16, one per W_up piece (its prefetch's sentinel)
constexpr int kBarUp = 32;                                //   the W_up tiles in shared memory
constexpr int kBarCta = 33;                               //   CTA barrier that the pump thread waits on pumping
constexpr int kNumBars = 34;
constexpr int kSmEpoch = kSmBar + kNumBars * 8;           // int: grid barrier passed (the pump thread watches it)
constexpr int kSmem = kSmEpoch + 16;
static_assert(kSmem <= 101376, "shared memory per CTA");
static_assert(16 * kSegMax * 2 <= kRegion, "W_down tile");
static_assert((kWin - kLoRows) * kRank * 2 <= kRegion, "lo rows");
static_assert(16 * kMaxQuads * 256 <= kRegion - 4 * 1024 && (kWin - kLoRows) * kRank * 2 <= kRegion - 4 * 1024,
              "E4: the tree's level-1 buffer lies above the W_up tiles and the lo rows");
static_assert(15 * 4 * 1024 <= kRegion, "tree buffers");

constexpr int kInflight = 4;   // weight pieces (~5.5 KB) in flight per SM (README "Window kernel": 2 3 4 6 8 tried)
constexpr int kItems = 32;     // 16 W_down rows, then 16 W_up pieces
constexpr int kPump = 15 * 32; // the thread that streams the weights (warp 15: no phase 0 rows)
constexpr int kP0Warps = 15;   // warps of phase 0

// Workspace (bytes). The barrier word at 0 is shared with the M1 kernel (never concurrent on one workspace); the
// tagged words lie after the M1 kernel's data (< 64 KB), so no word it writes ever carries a valid tag. A tagged
// word: value in the low 32 bits, the launch's tag (window launches so far + 1) in the high 32.
constexpr size_t kWwGen = 64;                                       // u32: window launches completed
constexpr size_t kWwPsq = 65536;                                    // [32 rows][48 slices] sums of squares
constexpr size_t kWwU = kWwPsq + (size_t)kWin * kCtas * 4;          // [32][48][4] injection partials
constexpr size_t kWwXg = kWwU + (size_t)kWin * kCtas * 16;          // [32][8192] bf16(R' gain)
constexpr size_t kWwZ = kWwXg + (size_t)kWin * kWidth * 2;          // [6 (segment, piece)][32][256] tagged down partials
constexpr size_t kWwLo = kWwZ + (size_t)6 * kWin * kRank * 8;       // [32][128] tagged pairs of BF16 lo values
constexpr size_t kWwTimer = kWwLo + (size_t)kWin * (kRank / 2) * 8;   // [48 CTAs][16] u64 phase stamps (HC_WIN_TIMER)
constexpr size_t kWwBytes = kWwTimer + (size_t)kCtas * 16 * 8;

// Phase timer (build with -DHC_WIN_TIMER): thread 0 of every CTA stores %globaltimer at fixed points.
#ifdef HC_WIN_TIMER
#define WT(i)                                                                                         \
    do {                                                                                              \
        if (tid == 0) {                                                                               \
            uint64_t t_;                                                                              \
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");                          \
            reinterpret_cast<uint64_t*>(ws + kWwTimer)[b * 16 + (i)] = t_;                            \
        }                                                                                             \
    } while (0)
#else
#define WT(i) \
    do {      \
    } while (0)
#endif

__device__ __forceinline__ void tag_store(uint64_t* p, uint32_t v, uint32_t tag) {
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(((uint64_t)tag << 32) | v) : "memory");
}
__device__ __forceinline__ uint64_t tag_load(const uint64_t* p) {
    uint64_t w;
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(p) : "memory");
    return w;
}
// Loads N tagged words, again until all carry the tag (the writers are other CTAs of this launch, all resident).
template <int N>
__device__ __forceinline__ void tag_wait(uint32_t (&v)[N], const uint64_t* const (&p)[N], uint32_t tag) {
    for (;;) {
        uint64_t w[N];
#pragma unroll
        for (int i = 0; i < N; ++i) w[i] = tag_load(p[i]);
        bool ok = true;
#pragma unroll
        for (int i = 0; i < N; ++i) ok &= (uint32_t)(w[i] >> 32) == tag, v[i] = (uint32_t)w[i];
        if (ok) return;
        __nanosleep(100);
    }
}


// Phase 0 with the octet's weights loaded once per kernel (before the PDL wait) instead of once per row: the raw
// injection words (BF16: 8 values per stream; E4: 8 codes and the exponent byte), decoded per row exactly as inject8.
template <bool E4>
__device__ __forceinline__ void inject_load(const uint16_t* inject, int fi, uint4 (&r)[4]) {
    if constexpr (E4) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(inject);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 cv = __ldg(reinterpret_cast<const uint2*>(p + (size_t)c * kWidth + fi));
            r[c] = make_uint4(cv.x, cv.y, __ldg(p + kE4Inj + ((size_t)c * kWidth + fi) / 32), 0);
        }
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) r[c] = __ldg(reinterpret_cast<const uint4*>(inject + (size_t)c * kWidth + fi));
    }
}
// octet() (common.cuh) on preloaded weights: the same operations in the same order.
template <bool E4>
__device__ __forceinline__ Octet octet_pre(const float (&x)[8], const uint4& gv, const uint4 (&ir)[4], bool inject) {
    Octet o;
    const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
    for (int i = 0; i < 8; i += 2)
        o.xg[i >> 1] = pack_x<E4>(__fmul_rn(x[i], gain(gw[i >> 1] & 0xFFFFu)), __fmul_rn(x[i + 1], gain(gw[i >> 1] >> 16)));
    o.ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o.ss = __fmaf_rn(x[i], x[i], o.ss);
#pragma unroll
    for (int c = 0; c < 4; ++c) o.u[c] = 0.f;
    if (inject) {
        float w[4][8];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if constexpr (E4) {
                const uint32_t sc = e4_scale2(ir[c].z);
                const uint32_t h[4] = {e4_pair(ir[c].x, sc), e4_pair(ir[c].x >> 16, sc), e4_pair(ir[c].y, sc), e4_pair(ir[c].y >> 16, sc)};
#pragma unroll
                for (int i = 0; i < 8; ++i) w[c][i] = (i & 1) ? x_hi<true>(h[i >> 1]) : x_lo<true>(h[i >> 1]);
            } else {
                const uint32_t h[4] = {ir[c].x, ir[c].y, ir[c].z, ir[c].w};
#pragma unroll
                for (int i = 0; i < 8; ++i) w[c][i] = (i & 1) ? bf_hi(h[i >> 1]) : bf_lo(h[i >> 1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xgv = (i & 1) ? x_hi<E4>(o.xg[i >> 1]) : x_lo<E4>(o.xg[i >> 1]);
#pragma unroll
            for (int c = 0; c < 4; ++c) o.u[c] = __fmaf_rn(w[c][i], xgv, o.u[c]);
        }
    }
    return o;
}

// An L2 load the compiler keeps where it is written (asm volatile): issued early, its latency hidden by the waits
// after it, instead of sunk to its use.
__device__ __forceinline__ float ldcg_early(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

template <int NG, bool E4>
__global__ void __launch_bounds__(kThreads, 1) window_kernel(const Read a, const int ncap) {
    extern __shared__ __align__(128) uint8_t sm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int b = blockIdx.x;
    uint8_t* ws = static_cast<uint8_t*>(a.work);
    unsigned* gbar = reinterpret_cast<unsigned*>(ws);
    uint32_t* gen = reinterpret_cast<uint32_t*>(ws + kWwGen);
    float* psq = reinterpret_cast<float*>(ws + kWwPsq);
    float* upart = reinterpret_cast<float*>(ws + kWwU);
    uint16_t* xg = reinterpret_cast<uint16_t*>(ws + kWwXg);
    uint64_t* zp = reinterpret_cast<uint64_t*>(ws + kWwZ);
    uint64_t* lo = reinterpret_cast<uint64_t*>(ws + kWwLo);
    float* s_sh = reinterpret_cast<float*>(sm + kSmScale);
    uint64_t* bars = reinterpret_cast<uint64_t*>(sm + kSmBar);
    volatile int* epoch = reinterpret_cast<volatile int*>(sm + kSmEpoch);
    const bool inj = a.m.inject != nullptr;

    pdl_trigger();
    WT(0);
    const int T = b / kSegs, s = b % kSegs, c0 = seg_begin(s), c1 = seg_begin(s + 1);
    const int o0 = slice_begin(b), o1 = slice_begin(b + 1);
    const int q0 = quad_begin(b), nq = quad_begin(b + 1) - q0;
    constexpr int kB = E4 ? 1 : 2;           // bytes per weight
    const uint8_t* down8 = reinterpret_cast<const uint8_t*>(a.m.down);
    const uint8_t* up8 = reinterpret_cast<const uint8_t*>(a.m.up);
    const int seg_bytes = (c1 - c0) * 64 * kB;   // one W_down row of the segment
    const int piece = nq * 256 * kB;             // a quarter of one stream's W_up rows of this CTA
    // ---- The weight stream (thread kPump): items 0..15 are the W_down rows (TMA into the region), 16..31 the W_up pieces
    // (L2 prefetch, then a 16-byte TMA load of the piece's last bytes whose completion says the piece is in L2);
    // kInflight items are in flight. Once the down product has released the region, each W_up piece goes there by
    // TMA as soon as its prefetch has landed (an L2 hit, so no long queue forms).
    auto up_src = [&](int p) {   // piece p = (stream p / 4, quarter p % 4)
        return up8 + ((size_t)(p >> 2) * kHidden + 4 * q0) * kRank * kB + (size_t)(p & 3) * piece;
    };
    auto issue = [&](int k) {
        if (k < 16) {
            mbar_expect_tx(&bars[kBarDown + k], seg_bytes);
            tma_load(sm + k * seg_bytes, down8 + ((size_t)(16 * T + k) * kWidth + 64 * c0) * kB, seg_bytes, &bars[kBarDown + k]);
        } else {
            const int p = k - 16;
            prefetch_l2(up_src(p), piece);
            mbar_expect_tx(&bars[kBarSent + p], 16);
            tma_load(sm + kSmSent + 16 * p, up_src(p) + piece - 16, 16, &bars[kBarSent + p]);
        }
    };
    int issued = 0, done = 0, up = 0;
    bool region = false;
    auto pump = [&]() {   // thread kPump only
        while (done < kItems && mbar_test(&bars[done], 0)) {   // items complete in issue order (bars 0..31)
            ++done;
#ifdef HC_WIN_TIMER
            if (done == 16 || done == 32) {
                uint64_t t_;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");
                reinterpret_cast<uint64_t*>(ws + kWwTimer)[b * 16 + (done == 16 ? 13 : 14)] = t_;
            }
#endif
            if (issued < kItems) issue(issued++);
        }
        while (region && up < 16 && up < done - 16) {
            tma_load(sm + up * piece, up_src(up), piece, &bars[kBarUp]);   // stream up / 4 at 4 pieces each
            ++up;
        }
    };
    // CTA barrier on an mbarrier (one arrival per warp, release / acquire at CTA scope): the pump thread keeps the
    // stream going while it waits, where __syncthreads would stall it for as long as the slowest warp works.
    uint32_t cta_phase = 0;
    auto cta_sync = [&]() {
        __syncwarp();
        if (lane == 0) mbar_arrive(&bars[kBarCta]);
        if (tid == kPump)
            while (!mbar_test(&bars[kBarCta], cta_phase)) pump();
        else
            mbar_wait(&bars[kBarCta], cta_phase);
        __syncwarp();
        cta_phase ^= 1;
    };
    // The grid barrier (the device.cuh scheme): the pump thread pumps while thread 0 waits. The release fence waits
    // for every bulk copy in flight on this SM; the acquire side needs none (the acquire load and the CTA barrier
    // after it order this CTA's later reads).
    auto gsync = [&]() {
        cta_sync();
        if (tid == 0) {
            const unsigned inc = b == 0 ? 0x80000000u - (kCtas - 1) : 1u;
            __threadfence();
            WT(12);
            const unsigned old = atomicAdd(gbar, inc);
            unsigned now;
            do {
                asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(now) : "l"(gbar) : "memory");
            } while (((old ^ now) & 0x80000000u) == 0);
            *epoch = 1;
        } else if (tid == kPump) {
            while (*epoch != 1) pump();
        }
        __syncthreads();
    };
    if (tid == 0) {
        for (int i = 0; i < kNumBars; ++i) mbar_init(&bars[i], i == kBarCta ? kWarps : 1);
        *epoch = 0;
    }
    // The small weights of phases 0 and 3 into L2: this CTA's norm and injection slices, the gains of its quads.
    if (tid >= 64 && tid < 68) prefetch_l2(a.m.norm + (size_t)(tid - 64) * kHidden + (4 * q0 & ~7), nq * 8 + 16);
    if (tid == 68) prefetch_l2(a.m.norm + 8 * o0, (o1 - o0) * 16);
    if (inj && tid >= 72 && tid < 76) prefetch_inject<E4>(a.m.inject, tid - 72, o0, o1);
    // E4: the exponent bytes of this lane's weights (static: before the wait), W_down rows g and g + 8 of chunks
    // c0 + warp + 16 m, and the two W_up rows of the quad (8 bytes each).
    uint32_t we[3][2] = {{0, 0}, {0, 0}, {0, 0}};
    uint2 eu[2] = {make_uint2(0, 0), make_uint2(0, 0)};
    if constexpr (E4) {
        const uint8_t* e0 = down8 + kE4Mat + (size_t)(16 * T + g) * (kWidth / 32) + (t >> 1);
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const int c = c0 + warp + kWarps * m;
            if (c < c1) we[m][0] = __ldg(e0 + 2 * c), we[m][1] = __ldg(e0 + 8 * (kWidth / 32) + 2 * c);
        }
        if (warp < nq) {
            const size_t row = (size_t)(g >> 2) * kHidden + 4 * (q0 + warp) + (g & 3);
            eu[0] = __ldg(reinterpret_cast<const uint2*>(up8 + kE4Mat + row * (kRank / 32)));
            eu[1] = __ldg(reinterpret_cast<const uint2*>(up8 + kE4Mat + (row + 2 * (size_t)kHidden) * (kRank / 32)));
        }
    }
    // Phase 0's static weights of this lane's octet (norm gains, injection codes): the same for every row.
    const int p0_fi = 8 * (o0 + lane);
    const bool p0_lane = lane < o1 - o0;
    uint4 p0_g = make_uint4(0, 0, 0, 0);
    uint4 p0_inj[4] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    if (warp < kP0Warps && p0_lane) {
        p0_g = __ldg(reinterpret_cast<const uint4*>(a.m.norm + p0_fi));
        if (inj) inject_load<E4>(a.m.inject, p0_fi, p0_inj);
    }
    __syncthreads();
    if (tid == kPump)
        for (; issued < kInflight; ++issued) issue(issued);

    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), ncap);
    if (W == 0) {   // every CTA reads the same W, nobody waits for anybody; the issued loads must land first
        if (tid == kPump)
            for (int k = 0; k < issued; ++k) mbar_wait(&bars[k], 0);
        return;
    }
    // The launch's tag: CTA 0 counts the launch at its very end, after every CTA has read the count (it has seen
    // every CTA's lo, which carries the tag); the next launch reads it after its PDL wait.
    const uint32_t tag = *reinterpret_cast<const volatile uint32_t*>(gen) + 1;
    WT(1);

    // ---- Phase 0: this CTA's slice of every row (warp j < 15: rows j, j + 15, j + 30; warp 15 holds the pump thread,
    // which keeps the weight stream going meanwhile). Each warp loads all its rows' streams first, then computes. ----
    if (warp < kP0Warps) {
        constexpr int kPer = (kWin + kP0Warps - 1) / kP0Warps;   // 3
        float4 xa[kPer], xb[kPer];
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int j = warp + kP0Warps * i;
            xa[i] = xb[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < W && p0_lane) xa[i] = source4(a, j, p0_fi), xb[i] = source4(a, j, p0_fi + 4);
        }
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int j = warp + kP0Warps * i;
            if (j >= W) break;
            float ss = 0.f, u[4] = {0.f, 0.f, 0.f, 0.f};
            if (p0_lane) {
                if (a.src != Source::kStreams) {
                    float4* rp = reinterpret_cast<float4*>(a.R + (size_t)j * kWidth + p0_fi);
                    rp[0] = xa[i], rp[1] = xb[i];
                }
                const float x[8] = {xa[i].x, xa[i].y, xa[i].z, xa[i].w, xb[i].x, xb[i].y, xb[i].z, xb[i].w};
                const Octet o = octet_pre<E4>(x, p0_g, p0_inj, inj);
                *reinterpret_cast<uint4*>(xg + (size_t)j * kWidth + p0_fi) = make_uint4(o.xg[0], o.xg[1], o.xg[2], o.xg[3]);
                ss = o.ss;
#pragma unroll
                for (int c = 0; c < 4; ++c) u[c] = o.u[c];
            }
            ss = warp_sum(ss);
            if (lane == 0) psq[j * kCtas + b] = ss;
            if (inj)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float v = warp_sum(u[c]);
                    if (lane == 0) upart[(j * kCtas + b) * 4 + c] = v;
                }
        }
    }
    WT(2);
    gsync();
    WT(3);
    // The four scales of every row: the 12 slice partials of a stream in slice order (every CTA, for its lo share
    // and its mixed values).
    // Warps 12..15 compute them: they have at most 2 down chunks, warps 0..10 have 3.
    if (tid >= kThreads - 128 && tid - (kThreads - 128) < 4 * W) {
        const int i = tid - (kThreads - 128), j = i >> 2, sc = i & 3;
        float p[kStreamCtas];
        const float4* src = reinterpret_cast<const float4*>(psq + j * kCtas + kStreamCtas * sc);
#pragma unroll
        for (int i = 0; i < kStreamCtas / 4; ++i) {
            const float4 v = __ldcg(src + i);
            p[4 * i] = v.x, p[4 * i + 1] = v.y, p[4 * i + 2] = v.z, p[4 * i + 3] = v.w;
        }
        s_sh[i] = stream_scale(p);
    }

    // ---- Phase 1: down product, warp = chain c0 + warp + 16 m, columns = rows in groups of 8. -----------------------
    if (tid == kPump)
        while (done < 16) pump();
    else
        for (int r = 0; r < 16; ++r) mbar_wait(&bars[kBarDown + r], 0);
    WT(4);
    const int ng_live = (W + 7) >> 3;
    float acc[NG][2][4];
#pragma unroll
    for (int n = 0; n < NG; ++n)
#pragma unroll
        for (int p = 0; p < 2; ++p) acc[n][p][0] = acc[n][p][1] = acc[n][p][2] = acc[n][p][3] = 0.f;
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        const int c = c0 + warp + kWarps * m;
        if (c < c1) {
            const uint8_t* wrow = sm + g * seg_bytes + (64 * (c - c0) + 16 * t) * kB;
            uint4 a0, a1, b0, b1;
            if constexpr (E4) {
                e4_dec16(*reinterpret_cast<const uint4*>(wrow), we[m][0], a0, a1);
                e4_dec16(*reinterpret_cast<const uint4*>(wrow + 8 * seg_bytes), we[m][1], b0, b1);
            } else {
                a0 = *reinterpret_cast<const uint4*>(wrow), a1 = *reinterpret_cast<const uint4*>(wrow + 16);
                b0 = *reinterpret_cast<const uint4*>(wrow + 8 * seg_bytes);
                b1 = *reinterpret_cast<const uint4*>(wrow + 8 * seg_bytes + 16);
            }
            uint4 xv[NG][2];
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                xv[n][0] = xv[n][1] = make_uint4(0, 0, 0, 0);
                if (n < ng_live && 8 * n + g < W) {
                    const uint16_t* xp = xg + (size_t)(8 * n + g) * kWidth + 64 * c + 16 * t;
                    xv[n][0] = __ldcg(reinterpret_cast<const uint4*>(xp));
                    xv[n][1] = __ldcg(reinterpret_cast<const uint4*>(xp + 8));
                }
            }
            const int p = (c >> 5) == (c0 >> 5) ? 0 : 1;
            if (tid == kPump) pump();
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                if (n < ng_live) {
                    const uint32_t xw[8] = {xv[n][0].x, xv[n][0].y, xv[n][0].z, xv[n][0].w,
                                            xv[n][1].x, xv[n][1].y, xv[n][1].z, xv[n][1].w};
                    if (p == 0) mma_chunk_x<E4>(acc[n][0], a0, a1, b0, b1, xw);
                    else mma_chunk_x<E4>(acc[n][1], a0, a1, b0, b1, xw);
                }
            }
        }
    }
    WT(5);
    cta_sync();   // the W_down tile is consumed: the region holds the warp tree now
    {
        // Warp partials in the fixed tree of the M1 kernel: (w + w8), then + (w4 ..), + (w2 ..), + (w1 ..). Each level
        // has its own buffer at the region's end ([h warps][NG][2 pieces][32 lanes], level 1 last), so one CTA barrier
        // per level suffices; level 1's buffer lies above the W_up tiles and the lo rows that take the region next.
        float4* red = reinterpret_cast<float4*>(sm + kRegion);
        for (int h = kWarps / 2; h >= 1; h >>= 1) {
            float4* rh = red - (2 * h - 1) * NG * 2 * 32;
            if (warp >= h && warp < 2 * h)
#pragma unroll
                for (int n = 0; n < NG; ++n)
#pragma unroll
                    for (int p = 0; p < 2; ++p)
                        rh[(((warp - h) * NG + n) * 2 + p) * 32 + lane] =
                            make_float4(acc[n][p][0], acc[n][p][1], acc[n][p][2], acc[n][p][3]);
            cta_sync();
            if (warp < h)
#pragma unroll
                for (int n = 0; n < NG; ++n)
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const float4 o = rh[((warp * NG + n) * 2 + p) * 32 + lane];
                        acc[n][p][0] = __fadd_rn(acc[n][p][0], o.x), acc[n][p][1] = __fadd_rn(acc[n][p][1], o.y);
                        acc[n][p][2] = __fadd_rn(acc[n][p][2], o.z), acc[n][p][3] = __fadd_rn(acc[n][p][3], o.w);
                    }
        }
        if constexpr (!E4) cta_sync();   // BF16: the W_up tiles fill the whole region
    }
    if (tid == kPump) {   // the region may take the W_up tiles
        fence_async_shared();
        mbar_expect_tx(&bars[kBarUp], 16 * piece);
        region = true;
        pump();
    }
    WT(6);
    if (warp == 0) {
        const int r = 16 * T + g;
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint64_t* zs = zp + (size_t)(s * 2 + p) * kWin * kRank;
                const int j = 8 * n + 2 * t;
                if (j < W) {
                    tag_store(zs + j * kRank + r, __float_as_uint(acc[n][p][0]), tag);
                    tag_store(zs + j * kRank + r + 8, __float_as_uint(acc[n][p][2]), tag);
                }
                if (j + 1 < W) {
                    tag_store(zs + (j + 1) * kRank + r, __float_as_uint(acc[n][p][1]), tag);
                    tag_store(zs + (j + 1) * kRank + r + 8, __float_as_uint(acc[n][p][3]), tag);
                }
            }
    }

    // ---- Phase 2: lo for this CTA's share of the (row, k pair)s; row b's injection weights. ------------------------
    {
        const int P = W * (kRank / 2), p0 = (P * b) / kCtas, p1 = (P * (b + 1)) / kCtas;
        for (int pr = p0 + tid; pr < p1; pr += kThreads) {
            const int j = pr / (kRank / 2), k = 2 * (pr % (kRank / 2));
            const uint64_t* zj = zp + (size_t)j * kRank + k;
            constexpr size_t kQ = (size_t)kWin * kRank;
            const uint64_t* const ptr[12] = {zj,          zj + 1,          zj + kQ,     zj + kQ + 1,
                                             zj + 2 * kQ, zj + 2 * kQ + 1, zj + 3 * kQ, zj + 3 * kQ + 1,
                                             zj + 4 * kQ, zj + 4 * kQ + 1, zj + 5 * kQ, zj + 5 * kQ + 1};
            uint32_t v[12];
            tag_wait(v, ptr, tag);
            float z0[6], z1[6];
#pragma unroll
            for (int q = 0; q < 6; ++q) z0[q] = __uint_as_float(v[2 * q]), z1[q] = __uint_as_float(v[2 * q + 1]);
            const uint32_t pair = (uint32_t)lo_value<E4>(z0, s_sh + j * 4) | ((uint32_t)lo_value<E4>(z1, s_sh + j * 4) << 16);
            tag_store(lo + pr, pair, tag);
        }
    }
    WT(7);
    if (inj && b < W && tid < 4) {
        float part[4][kStreamCtas];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int i = 0; i < kStreamCtas; ++i) part[c][i] = ldcg(upart + (b * kCtas + kStreamCtas * c + i) * 4 + tid);
        a.w_out[b * 4 + tid] = inject_weight(part, s_sh + b * 4);
    }

    // ---- Phase 3: up product, warp = quad q0 + warp; tile row r = 4 c + e. --------------------------------------------
    // lo rows from their tagged words (the last CTAs may still be writing them): rows 0..15 into their own buffer
    // while the W_up tiles arrive, rows 16..31 into the region once the tiles are in registers.
    auto gather_lo = [&](uint32_t* dst, int j0, int nrows) {
        constexpr int kPer = kLoRows * (kRank / 2) / kThreads;   // 4
        const int P = nrows * (kRank / 2);
        const uint64_t* ptr[kPer];
#pragma unroll
        for (int i = 0; i < kPer; ++i) ptr[i] = lo + j0 * (kRank / 2) + min(tid + kThreads * i, P - 1);
        uint32_t v[kPer];
        tag_wait(v, ptr, tag);
#pragma unroll
        for (int i = 0; i < kPer; ++i)
            if (tid + kThreads * i < P) dst[tid + kThreads * i] = v[i];
    };
    const bool act = warp < nq;
    const int mc = g >> 2, md = 4 * (q0 + warp) + (g & 3);
    float rlo[NG][2], rhi[NG][2];   // the streams R' of this lane's values, from L2 (written before the barrier)
#pragma unroll
    for (int n = 0; n < NG; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int j = 8 * n + 2 * t + h;
            rlo[n][h] = rhi[n][h] = 0.f;
            if (act && j < W) {
                rlo[n][h] = ldcg_early(a.R + (size_t)j * kWidth + mc * kHidden + md);
                rhi[n][h] = ldcg_early(a.R + (size_t)j * kWidth + (mc + 2) * kHidden + md);
            }
        }
    gather_lo(reinterpret_cast<uint32_t*>(sm + kSmLo), 0, min(W, kLoRows));
    WT(8);
    uint4 wu[4][4];
    float glo = 0.f, ghi = 0.f;
    if (tid == kPump)
        while (!mbar_test(&bars[kBarUp], 0)) pump();
    if (act) {
        mbar_wait(&bars[kBarUp], 0);
        WT(9);
        const uint8_t* r0 = sm + ((mc * nq + warp) * 4 + (g & 3)) * 256 * kB + 16 * kB * t;
        const uint8_t* r8 = r0 + 2 * 4 * piece;   // stream mc + 2
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if constexpr (E4) {
                const int eb = 8 * (2 * c + (t >> 1));   // exponent byte 2 c + t / 2 of the row
                e4_dec16(*reinterpret_cast<const uint4*>(r0 + 64 * c), (uint32_t)(((uint64_t)eu[0].y << 32 | eu[0].x) >> eb) & 0xFFu,
                         wu[c][0], wu[c][1]);
                e4_dec16(*reinterpret_cast<const uint4*>(r8 + 64 * c), (uint32_t)(((uint64_t)eu[1].y << 32 | eu[1].x) >> eb) & 0xFFu,
                         wu[c][2], wu[c][3]);
            } else {
                wu[c][0] = *reinterpret_cast<const uint4*>(r0 + 128 * c), wu[c][1] = *reinterpret_cast<const uint4*>(r0 + 128 * c + 16);
                wu[c][2] = *reinterpret_cast<const uint4*>(r8 + 128 * c), wu[c][3] = *reinterpret_cast<const uint4*>(r8 + 128 * c + 16);
            }
        }
        glo = gain(__ldg(a.m.norm + mc * kHidden + md)), ghi = gain(__ldg(a.m.norm + (mc + 2) * kHidden + md));
    }
    if (W > kLoRows) {
        cta_sync();   // the W_up tiles are in registers: the region takes lo rows 16..31
        gather_lo(reinterpret_cast<uint32_t*>(sm), kLoRows, W - kLoRows);
    }
    cta_sync();
    WT(10);
    if (act) {
        // The column groups' mma chains side by side (chunk outer, group inner: each group's own order unchanged).
        float d4n[NG][4];
#pragma unroll
        for (int n = 0; n < NG; ++n) d4n[n][0] = d4n[n][1] = d4n[n][2] = d4n[n][3] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                if (n >= ng_live) continue;
                const int jr = 8 * n + g;
                uint32_t xw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (jr < W) {
                    const uint16_t* lp = reinterpret_cast<const uint16_t*>(jr < kLoRows ? sm + kSmLo : sm) + (jr % kLoRows) * kRank +
                                         64 * c + 16 * t;
                    const uint4 l0 = *reinterpret_cast<const uint4*>(lp), l1 = *reinterpret_cast<const uint4*>(lp + 8);
                    xw[0] = l0.x, xw[1] = l0.y, xw[2] = l0.z, xw[3] = l0.w, xw[4] = l1.x, xw[5] = l1.y, xw[6] = l1.z, xw[7] = l1.w;
                }
                mma_chunk_x<E4>(d4n[n], wu[c][0], wu[c][1], wu[c][2], wu[c][3], xw);
            }
        WT(15);
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            if (n >= ng_live) break;
            const float* d4 = d4n[n];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = 8 * n + 2 * t + h;
                float part = 0.f;
                if (j < W) part = mixed_half(d4[h], d4[2 + h], rlo[n][h], rhi[n][h], s_sh[j * 4 + mc], s_sh[j * 4 + mc + 2], glo, ghi);
                const float other = __shfl_xor_sync(0xffffffffu, part, 16);
                // Lanes g and g + 4 hold the value of d = md: g < 4 store it as f32; g >= 4 (with 16-bit rows asked
                // for, as read_chunk) round it and store the pairs (d, d + 1) with the neighbour lane g ^ 1: even g
                // bf16, odd g f16.
                const float v = mixed_join(part, other);
                const float nb = __shfl_xor_sync(0xffffffffu, v, 4);
                if (j < W) {
                    const size_t o = (size_t)j * kHidden + md;
                    if (g < 4) {
                        a.mixed[o] = v;
                    } else {
                        const bool even = (g & 1) == 0;   // even g: d = md is the pair's low half
                        const float lo = even ? v : nb, hi = even ? nb : v;
                        uint16_t* x16 = even ? a.mixed_bf16 : a.mixed_f16;
                        if (x16)
                            *reinterpret_cast<uint32_t*>(x16 + (o & ~(size_t)1)) = even ? pack_x<false>(lo, hi) : pack_x<true>(lo, hi);
                    }
                }
            }
        }
    }
    WT(11);
    if (b == 0 && tid == 0) *reinterpret_cast<volatile uint32_t*>(gen) = tag;
}

}  // namespace

size_t window_workspace_bytes() { return kWwBytes; }
size_t window_timer_offset() { return kWwTimer; }

cudaError_t setup_window() {
    cudaError_t e;
    if ((e = check_resident(window_kernel<1, false>, kThreads, kSmem, kCtas)) != cudaSuccess) return e;
    if ((e = check_resident(window_kernel<2, false>, kThreads, kSmem, kCtas)) != cudaSuccess) return e;
    if ((e = check_resident(window_kernel<3, false>, kThreads, kSmem, kCtas)) != cudaSuccess) return e;
    if ((e = check_resident(window_kernel<4, false>, kThreads, kSmem, kCtas)) != cudaSuccess) return e;
    if ((e = check_resident(window_kernel<1, true>, kThreads, kSmem, kCtas)) != cudaSuccess) return e;
    if ((e = check_resident(window_kernel<2, true>, kThreads, kSmem, kCtas)) != cudaSuccess) return e;
    if ((e = check_resident(window_kernel<3, true>, kThreads, kSmem, kCtas)) != cudaSuccess) return e;
    return check_resident(window_kernel<4, true>, kThreads, kSmem, kCtas);
}

}  // namespace fp4::hc::detail

namespace fp4::hc {

cudaError_t read_window(const Read& r, int ncap, cudaStream_t stream, bool pdl) {
    using namespace detail;
    if (ncap < 1 || ncap > kMaxWindow) return cudaErrorInvalidValue;
    // Up to 8 rows the M1 kernel is as fast or faster (README "Window kernel": 30 vs 35 us at 1 row, equal at 8); it
    // writes no 16-bit rows, so a read that asks for them runs the window kernel at any ncap.
    if (ncap <= kMaxRows && !r.mixed_bf16 && !r.mixed_f16) return read_m1(r, stream, pdl);
    return window_kernel_launch(r, ncap, stream, pdl);
}

cudaError_t window_kernel_launch(const Read& r, int ncap, cudaStream_t stream, bool pdl) {
    using namespace detail;
    if (ncap < 1 || ncap > kMaxWindow) return cudaErrorInvalidValue;
    if (r.m.fmt == WFmt::kE4m3)
        switch ((ncap + 7) >> 3) {
            case 1: return launch(window_kernel<1, true>, dim3(kCtas), kThreads, kSmem, stream, pdl, r, ncap);
            case 2: return launch(window_kernel<2, true>, dim3(kCtas), kThreads, kSmem, stream, pdl, r, ncap);
            case 3: return launch(window_kernel<3, true>, dim3(kCtas), kThreads, kSmem, stream, pdl, r, ncap);
            default: return launch(window_kernel<4, true>, dim3(kCtas), kThreads, kSmem, stream, pdl, r, ncap);
        }
    switch ((ncap + 7) >> 3) {
        case 1: return launch(window_kernel<1, false>, dim3(kCtas), kThreads, kSmem, stream, pdl, r, ncap);
        case 2: return launch(window_kernel<2, false>, dim3(kCtas), kThreads, kSmem, stream, pdl, r, ncap);
        case 3: return launch(window_kernel<3, false>, dim3(kCtas), kThreads, kSmem, stream, pdl, r, ncap);
        default: return launch(window_kernel<4, false>, dim3(kCtas), kThreads, kSmem, stream, pdl, r, ncap);
    }
}

}  // namespace fp4::hc
