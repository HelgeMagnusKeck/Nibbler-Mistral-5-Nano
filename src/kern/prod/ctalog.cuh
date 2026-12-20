// ctalog.cuh - the device side of ctalog.h: FP4_CTA_MARK(tag) at the top of a kernel (or of a loop every thread of
// it runs) records the CTA's SM and times into the log of this translation unit; FP4_CTALOG_SETTER(name, unit)
// defines that unit's setter. Without FP4_CTALOG both cost nothing (the setter only says the build has no log).
#pragma once

#include "src/kern/prod/ctalog.h"

#ifdef FP4_CTALOG
namespace {

struct CtaLog {
    fp4::ctalog::Rec* rec;
    unsigned* n;
    unsigned cap, unit;
};
__device__ CtaLog g_ctalog;   // one per translation unit (anonymous namespace), set by its setter

__device__ __forceinline__ unsigned long long cta_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

struct CtaMark {
    fp4::ctalog::Rec* r = nullptr;
    __device__ explicit CtaMark(unsigned tag) {
        if (threadIdx.x != 0 || !g_ctalog.rec) return;
        const unsigned i = atomicAdd(g_ctalog.n, 1u);
        if (i >= g_ctalog.cap) return;
        r = g_ctalog.rec + i;
        unsigned sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        r->tu = g_ctalog.unit, r->sm = sm, r->block = blockIdx.x, r->grid = gridDim.x, r->threads = blockDim.x;
        r->tag = tag, r->t0 = cta_now(), r->tw = 0, r->t1 = 0;
    }
    __device__ void waited() {
        if (r) r->tw = cta_now();
    }
    __device__ ~CtaMark() {
        if (r) r->t1 = cta_now();
    }
};

}  // namespace
#define FP4_CTA_MARK(tag) CtaMark fp4_cta_mark_(tag)
#define FP4_CTA_WAITED() fp4_cta_mark_.waited()
#define FP4_CTALOG_SETTER(name, unit_)                                                \
    cudaError_t name(fp4::ctalog::Rec* rec, unsigned* n, unsigned cap) {             \
        const CtaLog l{rec, n, cap, unit_};                                         \
        return cudaMemcpyToSymbol(g_ctalog, &l, sizeof l);                            \
    }
#else
#define FP4_CTA_MARK(tag) ((void)0)
#define FP4_CTA_WAITED() ((void)0)
#define FP4_CTALOG_SETTER(name, unit_) \
    cudaError_t name(fp4::ctalog::Rec*, unsigned*, unsigned) { return cudaErrorNotSupported; }
#endif
