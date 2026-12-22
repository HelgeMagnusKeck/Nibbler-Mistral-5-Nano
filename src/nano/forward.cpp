// forward.cpp - the Nano forward pass (forward.h): block order of docs/nano/01 4.4, every product a kern/prod call
// over the chunk's rows (row r of a product has the same bits whatever the row count, so prompt and decode agree),
// the GDP core from kern/gdp; the experts are chosen and grouped on the device (prompt chunks: moe_prompt.h, option
// moe_host: on the host; decode steps: moe_decode.h, each expert read once per step), decode steps in a graph.
// The MTP draft head (option mtp) is one more single-stream block run the same way, with its own KV cache.
#include "src/nano/forward.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#ifndef _WIN32
#include "src/gpu/gpu.h"
#endif
#include "src/kern/gdp/gdp.h"
#include "src/kern/prod/prod.h"
#include "src/nano/a8.h"
#include "src/nano/dims.h"
#include "src/nano/kernels.h"
#include "src/nano/moe_decode.h"
#include "src/nano/moe_mk.h"
#include "src/nano/moe_sparse.h"

namespace fp4::nano {

namespace {

constexpr size_t kAlign = 256;
constexpr size_t align_up(size_t x) { return (x + kAlign - 1) & ~(kAlign - 1); }

constexpr int kIdxLd = 768;    // fidx_ row: indexer key product [0, 128), head weights [128, 132), queries [256, 768)
constexpr int kIdxW = 128, kIdxQ = 256;
constexpr size_t kScoreBudget = size_t{256} << 20;   // kern/dsa prompt scores [rows][context] f32: rows per launch

struct Sizes {
    size_t R, vision_splices, x, fproj, bmid, f3072, fz, wts, flat, lat16, fh, a16, fy, rn, logits, gdp, tab;
    size_t work = 0;                                 // one region for fproj | bmid, a16 and the MTP's mcat, mx (create())
    size_t kv, ikc, iks, fidx, dsc;                  // kern/dsa caches (all attention layers) and work memory
    size_t mh = 0, mcat = 0, m3072 = 0;              // the MTP head's
    size_t hot = 0, hot_ids = 0;                     // its hot head rows (BF16 or K8 codes + scales), their ids
    size_t snap = 0;                                 // conversation cache snapshots
    size_t pids = 0, grp = 0;                        // prompt MoE: router ids, the grouping by expert
    size_t q8 = 0, xs8 = 0;                          // prompt_a8: int8 activation rows, their scales
    size_t a4q = 0, a4u = 0;                         // prompt_t4x2: A4 rows, their units
    size_t hs = 0;                                   // head_screen: its work memory (screen_parts, each aligned)
    size_t gsave = 0;                                // copy: GDP inputs of a wide step's rows
    size_t parts = 0;                                // moe_sparse: decode w2 chain parts
    size_t shd = 0;                                  // decode's shared expert on its own graph branch: its rows
    int piece = 64;                                  // rows per kern/dsa prompt launch
    size_t total() const {
        return align_up(R) + align_up(vision_splices) + 3 * align_up(x) + align_up(work) + 2 * align_up(f3072) + align_up(fz) + align_up(wts) +
               align_up(flat) + align_up(lat16) + align_up(fh) + align_up(fy) + align_up(rn) + align_up(logits) +
               align_up(gdp) + align_up(tab) + align_up(kv) + align_up(ikc) + align_up(iks) + align_up(fidx) + align_up(dsc) + align_up(mh) +
               3 * align_up(m3072) + align_up(hot) + align_up(hot_ids) + align_up(snap) + align_up(pids) + align_up(grp) +
               align_up(q8) + align_up(xs8) + align_up(a4q) + align_up(a4u) + hs + align_up(gsave) + align_up(parts) +
               3 * align_up(shd);
    }
};

// head_screen's device work memory for D decode rows and batches of C ids: f16 rows, X, seeds (and their first pass),
// their gathered K8 rows (codes, scales) and exact values, survivors' lists (screen_cap entries per row), counts, the
// rescoring's gathered rows and values.
int screen_cap(int C) { return std::min(kVocab, 4 * C); }
struct ScreenParts {
    size_t x16, xn, seeds, seedc, sw, ss, seedz, list, count, gw, gs, z;
    size_t total() const {
        return align_up(x16) + align_up(xn) + align_up(seeds) + align_up(seedc) + align_up(sw) + align_up(ss) + align_up(seedz) +
               align_up(list) + align_up(count) + align_up(gw) + align_up(gs) + align_up(z);
    }
};
ScreenParts screen_parts(size_t D, size_t C) {
    const size_t SR = D * kScreenSeedRows, L = static_cast<size_t>(screen_cap(static_cast<int>(C)));
    return {D * kDim * 2, D * 4, SR * 4, k::screen_seed_scratch(static_cast<int>(D)), SR * kDim, SR * 4, D * SR * 4, D * L * 4, D * 4,
            C * kDim, C * 4, C * 4};
}

// prompt_a8: the widest input quantized by kern/prod's pass (DSA wo, the shared w2 without fusion); the w2 rows of
// act_lin (up to 12,288) go to bmid_. Group scales for the widest row of any of them.
constexpr int kA8Ld = 4096;
// prompt_moe4: x's A4 rows and units fit lat16_'s f16 rows, h's A4 rows a16_'s
static_assert(k::kA4X + 4 <= kLatent * 2 && k::kA4H <= kExpertHidden * 2);
// prompt_t4x2: the widest input of lin()'s NVFP4 products (DSA wo, shared w2 rows outside act_lin); a w2's A4 rows
// (up to 12,288 values) go to bmid_'s bf16 rows
constexpr int kA4Ld = kern::a4_row_bytes(4096);
static_assert(kern::a4_row_bytes(kDenseHidden) <= kDenseHidden * 2 && kern::a4_row_bytes(kExpertHidden) <= kExpertHidden * 2);

int attn_layers(const ForwardOptions& o) { return kDsaLayers + (o.mtp > 0 ? 1 : 0); }

dsa::KvFmt kv_fmt_of(const ForwardOptions& o) { return o.kv8 ? dsa::KvFmt::fp8 : dsa::KvFmt::bf16; }

int hot_of(const ForwardOptions& o) { return o.mtp > 0 && o.mtp_hot > 0 ? std::min(kVocab, (o.mtp_hot + 15) / 16 * 16) : 0; }

// tests/nano/hot_out.py: ids ranked by count in the model's own answers, then tests/nano/hot_vocab.py's ranking (this
// repo's public text)
constexpr int32_t kHotVocab[] = {
#include "src/nano/hot_vocab.inc"
};

int banks_of(const ForwardOptions& o) { return o.mtp + 1; }
int wmax_of(const ForwardOptions& o) { return std::max(o.mtp, o.copy) + 1; }
int drows_of(const ForwardOptions& o) { return o.slots * wmax_of(o); }
int rows_of(const ForwardOptions& o) { return std::max(o.max_chunk, drows_of(o)); }

Sizes sizes(const ForwardOptions& o) {
    const size_t C = static_cast<size_t>(rows_of(o)), P = C * kExpertsPerToken, S = static_cast<size_t>(o.slots);
    const size_t B = static_cast<size_t>(banks_of(o)), D = static_cast<size_t>(drows_of(o)), P1 = static_cast<size_t>(wmax_of(o));
    Sizes z;
    z.R = C * kStreams * kDim * 2;
    z.vision_splices = static_cast<size_t>(o.max_chunk) * sizeof(k::VisionSplice);
    z.x = C * kDim * 2;
    z.fproj = C * static_cast<size_t>(std::max({kGdpIn, kDenseHidden, kDsaIn, kExpertHidden})) * 4;
    z.bmid = C * static_cast<size_t>(std::max({kGdpGate, kHeads * kHeadDim, kDenseHidden, kExpertHidden})) * 2;
    z.f3072 = C * kDim * 4;
    z.fz = C * kExperts * 4;
    z.wts = C * kExpertsPerToken * 4;
    z.flat = C * kLatent * 4;
    z.lat16 = (o.moe_host ? P : C) * kLatent * 2;
    z.fh = o.moe_host ? P * kExpertHidden * 4 : 0;
    z.a16 = P * kExpertHidden * 2;
    // y by pair: prompt chunks bf16 [rows x 10][768], decode steps f32 [drows x 10][768], moe_host f32 by slot
    z.fy = o.moe_host ? P * kLatent * 4 : std::max(P * kLatent * 2, D * kExpertsPerToken * kLatent * 4);
    z.parts = o.moe_sparse ? D * kExpertsPerToken * 8 * kLatent * 4 : 0;
    z.pids = P * 4;
    z.grp = k::moe_group_bytes(static_cast<int>(P));
    z.rn = C * kLatent * 2;
    z.logits = std::max(static_cast<size_t>(o.max_logit_rows), D) * kVocab * 4;
    const size_t rows_kv = static_cast<size_t>(attn_layers(o)) * S * static_cast<size_t>(o.max_context);
    z.kv = rows_kv * dsa::kv_row_bytes(kv_fmt_of(o));
    z.ikc = rows_kv * dsa::kIdxRow;
    z.iks = rows_kv * 4;
    z.fidx = C * kIdxLd * 4;
    // kern/dsa prompt launches of `piece` rows: their scores [piece][context] within the budget, at least the 64 rows
    // of a decode launch, at most a chunk
    const size_t fit = kScoreBudget / (4 * static_cast<size_t>(o.max_context));
    z.piece = static_cast<int>(std::clamp<size_t>(fit / 32 * 32, 64, std::max<size_t>(64, C)));
    z.dsc = dsa::scratch_bytes(z.piece, o.max_context);
    z.gdp = static_cast<size_t>(kGdpLayers) * S * B * gdp::kStateBytes;
    z.tab = (D * kExpertsPerToken + std::max<size_t>(32, D) * kExpertsPerToken) * 4;
    if (o.mtp > 0) {
        z.mh = S * P1 * kDim * 2;
        z.mcat = C * 2 * kDim * 2;
        z.m3072 = C * kDim * 2;
        const size_t H = static_cast<size_t>(hot_of(o));
        z.hot = H * kDim * 2;   // BF16; a K8 head's rows take H (K + 4) bytes, less
        z.hot_ids = H * 4;
    }
    z.snap = S * static_cast<size_t>(std::max(0, o.snapshots)) * Forward::snapshot_bytes(o);
    if (o.prompt_a8 > 0) {
        z.q8 = C * kA8Ld;
        z.xs8 = C * (o.prompt_a8 == 2 ? kDenseHidden / 32 : 1) * 4;
    }
    if (o.prompt_t4x2) {
        z.a4q = C * kA4Ld;
        z.a4u = C * 4;
    }
    z.work = std::max({align_up(z.fproj) + align_up(z.bmid), align_up(z.a16), align_up(C * kDsaIn * 4) + align_up(z.m3072)});
    if (o.head_screen > 0) z.hs = screen_parts(D, static_cast<size_t>((o.head_screen + 15) / 16 * 16)).total();
    if (o.copy > 0) z.gsave = static_cast<size_t>(kGdpLayers) * D * kGdpIn * 2;
    z.shd = D * kExpertHidden * 4;   // the largest of its three buffers (f16 x rows, f32 w1 rows, f16 w2 rows)
    return z;
}

k::Read3 r3(const ReadW& r) { return {r.a[0], r.a[1], r.a[2], r.norm}; }
k::Write3 w3(const WriteW& w) { return {w.g[0], w.g[1], w.g[2], w.k[0], w.k[1], w.k[2]}; }

// NIBBLER_NANO_PROF=<file>: the GPU time of every step of the prompt chunks (an event after every checked launch: the
// time since the previous one goes to this one's label), totals by label written to the file after every chunk. For
// measurements only: the events cost a little. Off: one test per check. NIBBLER_NANO_PROF_MIN=<rows>: chunks of fewer
// rows are left out of the totals (per-call means of full chunks only).
struct Prof {
    std::string path;
    std::vector<cudaEvent_t> ev;
    std::vector<const char*> lab;
    std::vector<char> mtp;
    int k = 0;
    bool on = false, in_mtp = false;
    int chunks = 0;
    int min_rows = 0;
    long long rows = 0;
    std::map<std::string, std::pair<double, long long>> tot;
};
Prof* g_prof = nullptr;
cudaStream_t prof_stream = nullptr;

void prof_mark(const char* what) {
    Prof* p = g_prof;
    if (!p || !p->on || p->k >= static_cast<int>(p->ev.size())) return;
    cudaEventRecord(p->ev[static_cast<size_t>(p->k)], prof_stream);
    p->lab[static_cast<size_t>(p->k)] = what;
    p->mtp[static_cast<size_t>(p->k)] = p->in_mtp ? 1 : 0;
    ++p->k;
}

Result<void> cu(cudaError_t e, const char* what) {
    if (g_prof) prof_mark(what);
    return gpu::check(e, what);
}

}  // namespace

size_t Forward::device_bytes(const ForwardOptions& o) { return sizes(o).total() + 65 * kAlign; }

size_t Forward::snapshot_bytes(const ForwardOptions& o) {
    return align_up(static_cast<size_t>(kGdpLayers) * gdp::kStateBytes + (o.mtp > 0 ? static_cast<size_t>(kDim) * 2 : 0));
}

size_t Forward::cache_bytes_per_token(const ForwardOptions& o) {
    return static_cast<size_t>(attn_layers(o)) * (dsa::kv_row_bytes(kv_fmt_of(o)) + dsa::kIdxRow + 4);
}

Result<std::unique_ptr<Forward>> Forward::create(const Weights& w, gpu::Arena& arena, const ForwardOptions& o, cudaStream_t s) {
    if (o.max_chunk < 1 || o.max_logit_rows < 1 || o.max_context < 1 || o.max_context > (1 << 21) || o.slots < 1 || o.slots > 32 ||
        o.mtp < 0 || o.mtp > 3 || o.mtp_hot < 0 || o.mtp_hot > kVocab || o.snapshots < 0 || o.snapshots > 8 || o.prompt_a8 < 0 ||
        o.prompt_a8 > 2 || o.copy < 0 || o.copy > 63)
        return fail("forward options: chunk {}, logit rows {}, context {} (1 .. 2^21), slots {} (1..32), mtp {} (0..3), mtp_hot {} (0 .. {}), "
                    "snapshots {} (0..8), prompt_a8 {} (0..2), copy {} (0..63)",
                    o.max_chunk, o.max_logit_rows, o.max_context, o.slots, o.mtp, o.mtp_hot, kVocab, o.snapshots, o.prompt_a8, o.copy);
    if (o.mtp > 0 && !w.has_mtp()) return fail("MTP drafts need the weights loaded with the MTP head (PlanOptions::mtp)");
    if (o.head_screen < 0 || o.head_screen > kVocab || (o.head_screen > 0 && !w.has_screen()))
        return fail("head_screen {}: 0 .. {}, and the weights loaded with the head screen (PlanOptions::head_screen)", o.head_screen, kVocab);
    if (o.moe_sparse != w.w2_units() || (o.moe_sparse && o.moe_host))
        return fail("moe_sparse needs the weights loaded with it (PlanOptions::moe_sparse) and not moe_host");
    std::unique_ptr<Forward> f(new Forward());
    f->w_ = &w;
    f->o_ = o;
    f->banks_ = banks_of(o);
    f->wmax_ = wmax_of(o);
    f->drows_ = drows_of(o);
    f->o_.max_logit_rows = std::max(o.max_logit_rows, f->drows_);
    f->s_ = s;
    f->rows_ = rows_of(o);
    if (const char* pp = std::getenv("NIBBLER_NANO_PROF"); pp && *pp && !g_prof) {
        static Prof prof;
        prof.path = pp;
        if (const char* mr = std::getenv("NIBBLER_NANO_PROF_MIN")) prof.min_rows = std::atoi(mr);
        prof.ev.resize(4096);
        prof.lab.resize(prof.ev.size());
        prof.mtp.resize(prof.ev.size());
        for (auto& e : prof.ev)
            if (cudaEventCreate(&e) != cudaSuccess) return fail("NIBBLER_NANO_PROF: cudaEventCreate");
        g_prof = &prof;
        prof_stream = s;
    }
    if (const char* v = std::getenv("NIBBLER_NANO_W2A4"); v && *v == '0') f->w2a4 = false;   // A B runs of one server binary
    if (const char* v = std::getenv("NIBBLER_NANO_W1WIDE"); v && *v == '0') f->w1wide = false;
    if (const char* v = std::getenv("NIBBLER_NANO_QFUSE"); v && *v == '0') f->qfuse = false;
    const size_t S = static_cast<size_t>(o.slots), D = static_cast<size_t>(f->drows_);
    f->pos_.assign(S, 0);
    f->bank_.assign(S, 0);
    f->wrow_.assign(S, -1);
    f->wwin_.assign(S, 0);
    f->wbank_.assign(S, 0);
    f->mpos_.assign(S, 0);
    f->pend_.assign(S, 0);
    f->ptok_.assign(S * static_cast<size_t>(f->wmax_), 0);
    f->o_.head_screen = (o.head_screen + 15) / 16 * 16;
    f->margin_.assign(S, -1.f);
    f->mgraphs_.assign((D + 1) * 2, nullptr);
    const Sizes z = sizes(o);
    auto dev = [&](size_t bytes, const char* tag) -> Result<void*> {
        auto span = arena.device(align_up(bytes), kAlign, tag);
        if (!span) return std::unexpected(span.error());
        return span->ptr;
    };
#define FP4_DEV_RAW(var, bytes, tag)                         \
    do {                                                     \
        auto p_ = dev(bytes, tag);                           \
        if (!p_) return std::unexpected(p_.error());         \
        var = *p_;                                           \
    } while (0)
#define FP4_DEV(field, type, bytes, tag)                     \
    do {                                                     \
        auto p_ = dev(bytes, tag);                           \
        if (!p_) return std::unexpected(p_.error());         \
        f->field = static_cast<type>(*p_);                   \
    } while (0)
    FP4_DEV(R_, uint16_t*, z.R, "forward: streams");
    FP4_DEV(vision_splices_, k::VisionSplice*, z.vision_splices, "forward: vision splice rows");
    FP4_DEV(xa_, uint16_t*, z.x, "forward: reads");
    FP4_DEV(xs_, uint16_t*, z.x, "forward: reads");
    FP4_DEV(xf_, uint16_t*, z.x, "forward: reads");
    // Work memory that scales with the chunk, shared by buffers never live at the same time (one stream, in order):
    // the input products fproj_ (bmid_ behind them) belong to a mixer or an FFN's dense / shared half; the routed
    // experts' hidden a16_ lives only inside routed() / routed_decode(), after the mixer's write and before the shared
    // half; the MTP head's [e ; hn] rows (mcat_) live only up to its input product, its x (mx_, behind the attention
    // input product's rows) up to its residual norm, before its routed experts. The shared half's output goes to fout_,
    // which the mixer's write (the MTP head: its residual norm) has read by then. About 145 KB less per chunk row.
    {
        void* wk = nullptr;
        FP4_DEV_RAW(wk, z.work, "forward: products and expert rows");
        auto* b = static_cast<uint8_t*>(wk);
        f->fproj_ = reinterpret_cast<float*>(b);
        f->bmid_ = reinterpret_cast<uint16_t*>(b + align_up(z.fproj));
        f->a16_ = reinterpret_cast<uint16_t*>(b);
        if (o.mtp > 0) {
            f->mcat_ = reinterpret_cast<uint16_t*>(b);
            f->mx_ = reinterpret_cast<uint16_t*>(b + align_up(static_cast<size_t>(f->rows_) * kDsaIn * 4));
        }
    }
    FP4_DEV(fout_, float*, z.f3072, "forward: products");
    f->fsh_ = f->fout_;
    FP4_DEV(froute_, float*, z.f3072, "forward: products");
    FP4_DEV(fz_, float*, z.fz, "forward: moe");
    FP4_DEV(wts_, float*, z.wts, "forward: moe");
    FP4_DEV(flat_, float*, z.flat, "forward: moe");
    FP4_DEV(lat16_, uint16_t*, z.lat16, "forward: moe");
    if (z.fh > 0) FP4_DEV(fh_, float*, z.fh, "forward: moe");
    FP4_DEV(fy_, float*, z.fy, "forward: moe");
    if (z.parts) FP4_DEV(fparts_, float*, z.parts, "forward: moe_sparse parts");
    if (z.parts) k::experts_w2_place_warm();
    FP4_DEV(sx16_, uint16_t*, z.shd, "forward: decode shared expert");
    FP4_DEV(sh32_, float*, z.shd, "forward: decode shared expert");
    FP4_DEV(sm16_, uint16_t*, z.shd, "forward: decode shared expert");
    // NIBBLER_NANO_FORK=0 (read at create): decode passes in one chain, for A B runs of one binary
    if (const char* e = std::getenv("NIBBLER_NANO_FORK"); !(e && e[0] == '0')) {
        FP4_TRY(cu(cudaStreamCreateWithFlags(&f->s2_, cudaStreamNonBlocking), "forward: second stream"));
        FP4_TRY(cu(cudaEventCreateWithFlags(&f->ev_fork_, cudaEventDisableTiming), "forward: fork event"));
        FP4_TRY(cu(cudaEventCreateWithFlags(&f->ev_join_, cudaEventDisableTiming), "forward: join event"));
    }
    FP4_DEV(pids_, int32_t*, z.pids, "forward: moe");
    {
        void* g = nullptr;
        FP4_DEV_RAW(g, z.grp, "forward: moe grouping");
        f->grp_ = k::moe_group(g, static_cast<int>(static_cast<size_t>(f->rows_) * kExpertsPerToken));
    }
    FP4_DEV(rn_, uint16_t*, z.rn, "forward: moe");
    if (z.q8 > 0) {
        FP4_DEV(q8_, int8_t*, z.q8, "forward: int8 activation rows");
        FP4_DEV(xs8_, float*, z.xs8, "forward: int8 activation rows");
    }
    if (z.a4q > 0) {
        FP4_DEV(a4q_, uint8_t*, z.a4q, "forward: A4 activation rows");
        FP4_DEV(a4u_, float*, z.a4u, "forward: A4 activation rows");
    }
    FP4_DEV(logits_, float*, z.logits, "forward: logits");
    FP4_DEV(kv_, uint8_t*, z.kv, "forward: KV cache");
    FP4_DEV(ikc_, uint8_t*, z.ikc, "forward: indexer key cache");
    FP4_DEV(iks_, float*, z.iks, "forward: indexer key cache");
    FP4_DEV(fidx_, float*, z.fidx, "forward: indexer products");
    {
        void* dsc = nullptr;
        FP4_DEV_RAW(dsc, z.dsc, "forward: attention work memory");
        // hist and counters start at zero (dsa.h). Every start-up write is on s, the stream that reads it: a plain
        // cudaMemset / cudaMemcpy runs on the legacy stream, which s (non-blocking) does not wait for (README
        // "Start-up writes behind the engine's back")
        FP4_TRY(cu(cudaMemsetAsync(dsc, 0, z.dsc, s), "attention work memory"));
        f->sc_ = dsa::carve(dsc, z.piece, o.max_context);
        f->dsa_piece_ = z.piece;
    }
    FP4_DEV(gdp_state_, float*, z.gdp, "forward: GDP state");
    if (z.gsave > 0) FP4_DEV(gsave_, uint16_t*, z.gsave, "forward: GDP inputs of copy windows");
    if (z.snap > 0) FP4_DEV(snap_, uint8_t*, z.snap, "forward: conversation cache snapshots");
    f->snap_pos_.assign(S * static_cast<size_t>(o.snapshots), -1);
    FP4_DEV(drids_, int32_t*, z.tab, "forward: decode tables");
    FP4_DEV(mksync_, unsigned*, 4 * k::kMkCounters, "forward: persistent MoE block counters");
    FP4_TRY(cu(cudaMemsetAsync(f->mksync_, 0, 4 * k::kMkCounters, s), "persistent MoE block counters"));
    if (o.mtp > 0) {
        FP4_DEV(mh_, uint16_t*, z.mh, "forward: MTP rows");
        // the trunk's reads xs_ and xf_ are free while the head runs (after a chunk or a step, before the next)
        f->ma_ = f->xs_;
        f->mr_ = f->xf_;
        FP4_DEV(mres_, uint16_t*, z.m3072, "forward: MTP rows");
        FP4_DEV(mf_, uint16_t*, z.m3072, "forward: MTP rows");
        FP4_DEV(mout_, uint16_t*, z.m3072, "forward: MTP rows");
    }
    if (const int H = hot_of(o); H > 0) {
        if (!w.has_head()) return fail("mtp_hot needs the output head");
        // the hot list, then ascending ids (the specials first), up to H distinct
        std::vector<uint8_t> in(kVocab, 0);
        auto add = [&](int32_t id) {
            if (static_cast<int>(f->hot_ids_.size()) < H && id >= 0 && id < kVocab && !in[static_cast<size_t>(id)])
                in[static_cast<size_t>(id)] = 1, f->hot_ids_.push_back(id);
        };
        // NIBBLER_NANO_HOT_ORDER=<file>: int32 ids, most wanted first, in place of hot_vocab.inc (A B runs of one binary)
        std::vector<int32_t> order;
        if (const char* e = std::getenv("NIBBLER_NANO_HOT_ORDER"); e && *e) {
            FILE* fh = std::fopen(e, "rb");
            if (!fh) return fail("NIBBLER_NANO_HOT_ORDER: cannot open {}", e);
            for (int32_t x; std::fread(&x, 4, 1, fh) == 1;) order.push_back(x);
            std::fclose(fh);
            if (order.empty()) return fail("NIBBLER_NANO_HOT_ORDER: no ids in {}", e);
        }
        if (order.empty()) order.assign(std::begin(kHotVocab), std::end(kHotVocab));
        for (int32_t id : order) add(id);
        for (int32_t id = 0; id < kVocab; ++id) add(id);
        void *hw = nullptr, *hid = nullptr;
        FP4_DEV_RAW(hw, z.hot, "forward: MTP hot head rows (draft-only copy)");
        FP4_DEV_RAW(hid, z.hot_ids, "forward: MTP hot ids");
        // on s: the gather below reads them on s right away (hot_ids_ lives as long as the Forward)
        FP4_TRY(cu(cudaMemcpyAsync(hid, f->hot_ids_.data(), z.hot_ids, cudaMemcpyHostToDevice, s), "hot ids"));
        const Linear& head = w.head;
        auto* rows = static_cast<const int32_t*>(hid);
        if (head.is8()) {
            auto* codes = static_cast<uint8_t*>(hw);
            auto* scale = reinterpret_cast<float*>(codes + static_cast<size_t>(H) * kDim);
            FP4_TRY(cu(k::gather_rows8(head.k8, rows, H, codes, scale, s), "hot head rows"));
            f->hot_.k8 = kern::K8Matrix{H, kDim, head.k8.chains, codes, scale};   // the head's K-plan: the same bits per row
        } else {
            FP4_TRY(cu(k::gather_rows16(static_cast<const uint16_t*>(head.bf.w), kDim, rows, H, static_cast<uint16_t*>(hw), s), "hot head rows"));
            f->hot_.bf = head.bf;
            f->hot_.bf.M = H;
            f->hot_.bf.w = hw;
        }
        FP4_TRY(cu(cudaStreamSynchronize(s), "hot head rows"));
    }
#undef FP4_DEV
#undef FP4_DEV_RAW
    f->dseq_ = f->drids_ + D * kExpertsPerToken;
    {
        std::vector<int32_t> seq(std::max<size_t>(32, D) * kExpertsPerToken);
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = static_cast<int32_t>(i);
        FP4_TRY(cu(cudaMemcpyAsync(f->dseq_, seq.data(), seq.size() * 4, cudaMemcpyHostToDevice, s), "decode tables"));
        FP4_TRY(cu(cudaStreamSynchronize(s), "decode tables"));   // before seq goes
    }
    const size_t C = static_cast<size_t>(f->rows_);
    const size_t mapped = 4 * (C + C * kExpertsPerToken * 3 + 4 + static_cast<size_t>(f->o_.max_logit_rows) + 4 * D + 5 * S + 6 * C) + 4096;
#ifdef _WIN32
    auto m = arena.mapped(mapped, "forward: tables");
    if (!m) return std::unexpected(m.error());
    auto* base = static_cast<int32_t*>(m->host);
#else
    auto m = f->pinned(mapped, "forward: tables");
    if (!m) return std::unexpected(m.error());
    auto* base = static_cast<int32_t*>(*m);
#endif
    f->ids_ = base;
    f->rids_ = f->ids_ + C;
    f->pair_row_ = f->rids_ + C * kExpertsPerToken;
    f->slot_ = f->pair_row_ + C * kExpertsPerToken;
    f->seq_ = f->slot_ + C * kExpertsPerToken;
    f->amax_ = f->seq_ + 4;
    f->dpos_ = f->amax_ + f->o_.max_logit_rows;
    f->drow_ = reinterpret_cast<dsa::Row*>(f->dpos_ + D);
    f->dstate_ = f->dpos_ + 3 * D;
    f->wseq_ = f->dstate_ + S;
    f->wout_ = f->wseq_ + 4 * S;
    f->mids_ = f->wout_ + D;
    f->mhsrc_ = f->mids_ + C;
    f->mrow_ = reinterpret_cast<dsa::Row*>(f->mhsrc_ + C);
    f->prow_ = reinterpret_cast<dsa::Row*>(f->mhsrc_ + 3 * C);
    if (f->o_.head_screen > 0) {
        const ScreenParts hp = screen_parts(D, static_cast<size_t>(f->o_.head_screen));
        auto take = [&](size_t bytes, auto*& out) -> Result<void> {
            auto p = dev(bytes, "forward: head screen");
            if (!p) return std::unexpected(p.error());
            out = static_cast<std::remove_reference_t<decltype(out)>>(*p);
            return {};
        };
        FP4_TRY(take(hp.x16, f->hx16_));
        FP4_TRY(take(hp.xn, f->hxn_));
        FP4_TRY(take(hp.seeds, f->hseeds_));
        FP4_TRY(take(hp.seedc, f->hseedc_));
        f->hcap_ = screen_cap(f->o_.head_screen);
        FP4_TRY(take(hp.sw, f->hsw_));
        FP4_TRY(take(hp.ss, f->hss_));
        FP4_TRY(take(hp.seedz, f->hseedz_));
        FP4_TRY(take(hp.list, f->hlist_));
        FP4_TRY(take(hp.count, f->hcount_));
        FP4_TRY(take(hp.gw, f->hgw_));
        FP4_TRY(take(hp.gs, f->hgs_));
        FP4_TRY(take(hp.z, f->hz_));
#ifdef _WIN32
        auto hm = arena.mapped(8 * D + 256, "forward: head screen tables");
        if (!hm) return std::unexpected(hm.error());
        f->hmargin_ = static_cast<float*>(hm->host);
#else
        auto hm = f->pinned(8 * D + 256, "forward: head screen tables");
        if (!hm) return std::unexpected(hm.error());
        f->hmargin_ = static_cast<float*>(*hm);
#endif
        f->hcnt_ = reinterpret_cast<int32_t*>(f->hmargin_ + D);
    }
    for (int sl = 0; sl < o.slots; ++sl) FP4_TRY(f->reset(sl));
    // moe_mk covers the router in BF16, latent down and up in K8, the shared expert in K8 or NVFP4 (both halves alike),
    // grouped or sparse experts, and K-plans whose chains split into the loads it uses
    {
        bool ok = k::moe_mk_grid() >= 8 && !w.moe.empty();
        for (const MoeW& mw : w.moe) {
            const auto s8 = [](const kern::K8Matrix& x) { return x.chains >= 1 && x.chains <= 8 && (x.K / 64 / x.chains) % 2 == 0; };
            const auto s4 = [](const kern::ProdMatrix& x) { return x.chains >= 1 && x.chains <= 8 && (x.K / 64 / x.chains) % 4 == 0; };
            ok = ok && !mw.gate.is8() && !mw.gate.is4() && mw.gate.bf.chains >= 1 && mw.gate.bf.chains <= 8 &&
                 (mw.gate.bf.K / 64 / mw.gate.bf.chains) % 2 == 0 && mw.down.is8() && mw.up.is8() && s8(mw.down.k8) && s8(mw.up.k8) &&
                 ((mw.sh_w1.is8() && mw.sh_w2.is8() && s8(mw.sh_w1.k8) && s8(mw.sh_w2.k8)) ||
                  (mw.sh_w1.is4() && mw.sh_w2.is4() && s4(mw.sh_w1.bf) && s4(mw.sh_w2.bf))) &&
                 (kLatent / 64 / mw.w1_chains) % 4 == 0 && (kExpertHidden / 64 / mw.w2_chains) % 4 == 0;
        }
        f->mk_ok_ = ok;
        if (const char* v = std::getenv("NIBBLER_NANO_MK"); v && *v) f->mk = *v == '1';
    }
    // Whatever the start still has queued on the legacy stream (moe_mk_grid's NIBBLER_NANO_MK_SPIN symbol copy, and
    // any write added later) lands before the first pass or graph capture: the engine's streams do not wait for it
    FP4_TRY(cu(cudaDeviceSynchronize(), "start"));
    return f;
}

Forward::~Forward() {
    for (auto& [key, g] : graphs_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : mgraphs_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaEvent_t e : evpool_) cudaEventDestroy(e);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (s2_) cudaStreamDestroy(s2_);
#ifndef _WIN32
    for (const auto& [ptr, bytes] : pinned_) cudaFreeHost(ptr), gpu::note_held(0, -static_cast<int64_t>(bytes));
#endif
}

#ifndef _WIN32
Result<void*> Forward::pinned(size_t bytes, const char* what) {
    void* p = nullptr;
    FP4_TRY(cu(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable), what));
    pinned_.emplace_back(p, bytes);
    gpu::note_held(0, static_cast<int64_t>(bytes));
    return p;
}
#endif

void Forward::mark(const char* part) {
    if (!marking_) return;
    if (marks_.size() >= evpool_.size()) return;   // the pool is made before the capture
    cudaEvent_t e = evpool_[marks_.size()];
    // an event node of the graph (a plain record inside a capture only orders streams)
    if (cudaEventRecordWithFlags(e, s_, cudaEventRecordExternal) == cudaSuccess) marks_.emplace_back(part, e);
}

std::vector<std::pair<const char*, float>> Forward::part_times() const {
    std::vector<std::pair<const char*, float>> out;
    for (size_t i = 1; i < marks_.size(); ++i) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, marks_[i - 1].second, marks_[i].second) != cudaSuccess) ms = -1000.f;
        const char* name = marks_[i].first;
        auto it = std::find_if(out.begin(), out.end(), [&](const auto& p) { return std::strcmp(p.first, name) == 0; });
        if (it == out.end()) out.emplace_back(name, ms);
        else it->second += ms;
    }
    return out;
}

void Forward::drop_graphs() {
    for (auto& [key, g] : graphs_)
        if (g) cudaGraphExecDestroy(g);
    graphs_.clear();
    for (cudaGraphExec_t& g : mgraphs_)
        if (g) cudaGraphExecDestroy(g), g = nullptr;
}

void Forward::graph_form() {
    if (graph_grouped_ == moe_grouped) return;
    drop_graphs();
    graph_grouped_ = moe_grouped;
}

Result<void> Forward::reset(int slot) {
    if (slot < 0 || slot >= o_.slots) return fail("slot {} of {}", slot, o_.slots);
    // bank 0 of the slot's states in every GDP layer: rows of a [32][slots x banks][state] array
    const size_t B = static_cast<size_t>(banks_);
    FP4_TRY(cu(cudaMemset2DAsync(gdp_state_ + static_cast<size_t>(slot) * B * gdp::kStateFloats, static_cast<size_t>(o_.slots) * B * gdp::kStateBytes,
                                 0, gdp::kStateBytes, kGdpLayers, s_),
               "GDP state reset"));
    FP4_TRY(cu(cudaStreamSynchronize(s_), "reset"));
    const size_t i = static_cast<size_t>(slot);
    pos_[i] = 0, bank_[i] = 0, wrow_[i] = -1, mpos_[i] = 0, pend_[i] = 0;
    logit_rows_ = 0;
    return {};
}

Result<void> Forward::snapshot(int slot, int k) {
    if (slot < 0 || slot >= o_.slots || k < 0 || k >= o_.snapshots) return fail("snapshot {} of slot {} ({} slots, {} snapshots)", k, slot, o_.slots, o_.snapshots);
    const size_t si = static_cast<size_t>(slot), base = si * static_cast<size_t>(wmax_);   // the slot's MTP rows
    if (wrow_[si] >= 0) return fail("slot {}: accept() the windowed step before a snapshot", slot);
    if (pos_[si] < 1) return fail("slot {}: nothing to keep in a snapshot", slot);
    uint8_t* dst = snap_ + (si * static_cast<size_t>(o_.snapshots) + static_cast<size_t>(k)) * snapshot_bytes(o_);
    if (o_.mtp > 0) {
        const int p = pend_[si];
        if (p < 1 || mpos_[si] + p != pos_[si]) return fail("slot {}: {} MTP rows pending at {} for position {}", slot, p, mpos_[si], pos_[si]);
        if (p > 1) {   // the head's cache complete below pos - 1: the pending rows but the last through the head (their tokens are known)
            const int q = p - 1;
            for (int r = 0; r < q; ++r) {
                mhsrc_[r] = static_cast<int32_t>(base) + r;
                mids_[r] = ptok_[base + static_cast<size_t>(r)];
                mrow(r, slot, mpos_[si] + r);
            }
            FP4_TRY(mtp_pass(q, false, mout_, false, mpos_[si] + q > kTopK));
            FP4_TRY(cu(cudaMemcpyAsync(mh_ + base * kDim, mh_ + (base + static_cast<size_t>(q)) * kDim, kDim * 2ull, cudaMemcpyDeviceToDevice, s_),
                       "MTP pending row"));
            mpos_[si] += q;
            pend_[si] = 1;
        }
        FP4_TRY(cu(cudaMemcpyAsync(dst + static_cast<size_t>(kGdpLayers) * gdp::kStateBytes, mh_ + base * kDim, kDim * 2ull, cudaMemcpyDeviceToDevice, s_),
                   "snapshot h"));
    }
    const size_t pitch = static_cast<size_t>(o_.slots) * static_cast<size_t>(banks_) * gdp::kStateBytes;
    FP4_TRY(cu(cudaMemcpy2DAsync(dst, gdp::kStateBytes, gdp_state_ + static_cast<size_t>(gstate(slot)) * gdp::kStateFloats, pitch, gdp::kStateBytes,
                                 kGdpLayers, cudaMemcpyDeviceToDevice, s_),
               "snapshot"));
    FP4_TRY(cu(cudaStreamSynchronize(s_), "snapshot"));
    snap_pos_[si * static_cast<size_t>(o_.snapshots) + static_cast<size_t>(k)] = pos_[si];
    return {};
}

Result<void> Forward::restore(int slot, int k) {
    if (slot < 0 || slot >= o_.slots || k < 0 || k >= o_.snapshots) return fail("restore {} of slot {} ({} slots, {} snapshots)", k, slot, o_.slots, o_.snapshots);
    const size_t si = static_cast<size_t>(slot), base = si * static_cast<size_t>(banks_), mbase = si * static_cast<size_t>(wmax_);
    const int p = snap_pos(slot, k);
    if (p < 1) return fail("slot {}: snapshot {} is empty", slot, k);
    const uint8_t* src = snap_ + (si * static_cast<size_t>(o_.snapshots) + static_cast<size_t>(k)) * snapshot_bytes(o_);
    const size_t pitch = static_cast<size_t>(o_.slots) * static_cast<size_t>(banks_) * gdp::kStateBytes;
    FP4_TRY(cu(cudaMemcpy2DAsync(gdp_state_ + base * gdp::kStateFloats, pitch, src, gdp::kStateBytes, gdp::kStateBytes, kGdpLayers,
                                 cudaMemcpyDeviceToDevice, s_),
               "restore"));
    if (o_.mtp > 0)
        FP4_TRY(cu(cudaMemcpyAsync(mh_ + mbase * kDim, src + static_cast<size_t>(kGdpLayers) * gdp::kStateBytes, kDim * 2ull, cudaMemcpyDeviceToDevice, s_),
                   "restore h"));
    FP4_TRY(cu(cudaStreamSynchronize(s_), "restore"));
    pos_[si] = p, bank_[si] = 0, wrow_[si] = -1, logit_rows_ = 0;
    mpos_[si] = p - 1, pend_[si] = o_.mtp > 0 ? 1 : 0;
    return {};
}

Result<void> Forward::run(int slot, std::span<const int32_t> ids, int logit_rows, std::span<const VisionRows> media) {
    const int n = static_cast<int>(ids.size());
    if (n == 0) return {};
    if (slot < 0 || slot >= o_.slots) return fail("slot {} of {}", slot, o_.slots);
    if (w_->first_block() > 0 && !media.empty()) return fail("vision embeddings require a model slice that starts at block 0");
    int64_t previous_end = -1;
    for (size_t i = 0; i < media.size(); ++i) {
        const VisionRows& image = media[i];
        if (image.cell < 0 || image.gh < 1 || image.gw < 1 || image.rows == nullptr)
            return fail("image {} has an invalid cell, grid, or embedding pointer", i);
        const int64_t row_stride = int64_t{image.gw} + 1;
        const int64_t end = int64_t{image.cell} + int64_t{image.gh - 1} * row_stride + image.gw;
        if (image.cell <= previous_end || end >= o_.max_context)
            return fail("image {} overlaps another image or extends past the context", i);
        previous_end = end;
    }
    if (n == 1 && media.empty()) return step(std::span<const int>(&slot, 1), ids);
    if (wrow_[static_cast<size_t>(slot)] >= 0) return fail("slot {}: accept() the windowed step first", slot);
    const int p = pos_[static_cast<size_t>(slot)];
    if (p + n > o_.max_context) return fail("context of {} tokens is more than the {} this Forward holds", p + n, o_.max_context);
    logit_rows = std::clamp(logit_rows, 0, std::min(n, o_.max_logit_rows));   // 0: no head (a prompt's chunks before its last)
    lfill_ = 0;
    for (int done = 0; done < n;) {
        const int c = std::min(o_.max_chunk, n - done);
        const int left = n - done - c;   // rows after this chunk
        const int lr = std::max(0, logit_rows - left);   // kept rows inside this chunk
        FP4_TRY(chunk(slot, ids.data() + done, c, std::min(lr, c), media));
        done += c;
    }
    logit_rows_ = logit_rows;
    return {};
}

Result<void> Forward::argmax(std::span<int32_t> out) {
    const int n = std::min<int>(static_cast<int>(out.size()), logit_rows_);
    FP4_TRY(cu(k::argmax(logits_, kVocab, n, kVocab, amax_, s_), "argmax"));
    FP4_TRY(cu(cudaStreamSynchronize(s_), "argmax"));
    std::memcpy(out.data(), amax_, static_cast<size_t>(n) * 4);
    return {};
}

// head_screen (head_screen.h), the part inside the step's graph: f16 rows and X, the screen's y into the logits rows,
// the 4 best screened ids per row rescored exactly (gathered K8 rows from the mapped head, the head's K-plan: the bits of
// the full head) for L, then every id that the bound cannot put below L - margin into the row's list.
Result<void> Forward::screen_pass(int n) {
    const Weights& W = *w_;
    cudaStream_t s = s_;
    const int SR = n * kScreenSeedRows;
    FP4_TRY(cu(k::screen_prep(xa_, n, hx16_, hxn_, hcount_, s), "head screen rows"));
    FP4_TRY(cu(kern::prod_rows(W.screen.m, kern::XFmt::x16, hx16_, kDim, logits_, kVocab, n, nullptr, s), "head screen"));
    FP4_TRY(cu(k::screen_seeds(logits_, kVocab, n, hseedc_, hseeds_, s), "head screen seeds"));
    FP4_TRY(cu(k::gather_rows8(W.head.k8, hseeds_, SR, hsw_, hss_, s), "head screen seed rows"));
    const kern::K8Matrix sm{SR, kDim, W.head.k8.chains, hsw_, hss_};
    FP4_TRY(cu(kern::prod8_rows(sm, xa_, kDim, hseedz_, SR, n, nullptr, s, true, nullptr), "head screen seeds' values"));
    FP4_TRY(cu(k::screen_collect(logits_, kVocab, n, W.screen.bound, hxn_, hseedz_, SR, hmargin_, hlist_, hcap_, hcount_, s),
               "head screen survivors"));
    FP4_TRY(cu(k::screen_finish(n, hlist_, hcap_, hcount_, hcnt_, s), "head screen counts"));
    return {};
}

// After the step's sync: every row's survivors rescored with the K8 product on their gathered rows (in batches of
// head_screen rows, a row split over batches as needed) and scattered into its logits row. A row with more survivors
// than its list holds (or none: a non-finite row), or a step with more than 8 batches, reads the full head for all
// rows (one read; from host memory that is 6 ms, about what gathering 150,000 rows costs).
Result<void> Forward::screen_finish(int n) {
    const Weights& W = *w_;
    const int C = o_.head_screen;
    ++sstats_.steps;
    sstats_.rows += n;
    bool over = false;
    long long total = 0;
    for (int r = 0; r < n; ++r) {
        const int c = hcnt_[r];
        sstats_.most = std::max(sstats_.most, c);
        if (c < 1 || c > hcap_) over = true, ++sstats_.over_rows;
        else total += c;
    }
    if (over || total > 8ll * C) {
        ++sstats_.fallback_steps;
        sstats_.fallback_rows += n;
        FP4_TRY(cu(linear(W.head, xa_, kDim, logits_, kVocab, n, s_), "head (screen fallback)"));
        return cu(cudaStreamSynchronize(s_), "head (screen fallback)");
    }
    k::ScreenSegs g;
    int fill = 0;
    auto flush = [&]() -> Result<void> {
        if (g.n == 0) return {};
        FP4_TRY(cu(k::screen_gather(W.head.k8, hlist_, hcap_, g, hgw_, hgs_, s_), "head screen rescoring rows"));
        for (int i = 0; i < g.n; ++i) {
            const int m16 = (g.cnt[i] + 15) / 16 * 16;
            const kern::K8Matrix m{m16, kDim, W.head.k8.chains, hgw_ + static_cast<size_t>(g.off[i]) * kDim, hgs_ + g.off[i]};
            FP4_TRY(cu(kern::prod8(m, kern::XFmt::x16, xa_ + static_cast<size_t>(g.row[i]) * kDim, kDim, hz_ + g.off[i], m16, 1, nullptr, s_),
                       "head screen rescoring"));
        }
        FP4_TRY(cu(k::screen_scatter(hz_, hlist_, hcap_, g, logits_, kVocab, s_), "head screen scatter"));
        g.n = 0, fill = 0;
        return {};
    };
    for (int r = 0; r < n; ++r) {
        const int c = hcnt_[r];
        sstats_.rescored += c;
        for (int lo = 0; lo < c;) {   // pieces of the row's list that fit the batch (lo stays a multiple of 16)
            if (g.n == 128 || fill == C) FP4_TRY(flush());
            const int piece = std::min(c - lo, C - fill);
            g.row[g.n] = r, g.cnt[g.n] = piece, g.off[g.n] = fill, g.lo[g.n] = lo;
            ++g.n;
            fill += (piece + 15) / 16 * 16;
            lo += piece;
        }
    }
    FP4_TRY(flush());
    return cu(cudaStreamSynchronize(s_), "head screen rescoring");
}

// NIBBLER_NANO_PROF: the chunk's event times to the totals, the totals to the file.
void Forward::prof_flush(int n) {
    Prof& p = *g_prof;
    p.on = false;
    if (cudaStreamSynchronize(s_) != cudaSuccess) return;
    if (n < p.min_rows) return;
    for (int i = 1; i < p.k; ++i) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, p.ev[static_cast<size_t>(i - 1)], p.ev[static_cast<size_t>(i)]) != cudaSuccess) continue;
        auto& t = p.tot[std::string(p.mtp[static_cast<size_t>(i)] ? "mtp: " : "") + p.lab[static_cast<size_t>(i)]];
        t.first += ms, t.second += 1;
    }
    ++p.chunks, p.rows += n;
    std::vector<std::pair<std::string, std::pair<double, long long>>> v(p.tot.begin(), p.tot.end());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
    double all = 0;
    for (const auto& x : v) all += x.second.first;
    std::FILE* f = std::fopen(p.path.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "chunks %d, rows %lld, GPU time %.1f ms (%.0f rows/s)\n", p.chunks, p.rows, all, all > 0 ? p.rows / (all / 1e3) : 0.0);
    for (const auto& x : v)
        std::fprintf(f, "%9.2f ms %5.1f %%  %7lld  %s\n", x.second.first, 100.0 * x.second.first / all, x.second.second, x.first.c_str());
    std::fclose(f);
}

// Rows of this chunk: positions pos_ .. pos_ + n - 1. Logits for its last `logit_rows` rows go to the first rows of
// logits_ that the chunks of one run() have not filled yet (a run longer than one chunk keeps rows of the last ones).
Result<void> Forward::chunk(int slot, const int32_t* ids, int n, int logit_rows, std::span<const VisionRows> media) {
    // ids_ is read by the embedding kernel; the stream is idle here (the previous chunk ended with a sync)
    std::memcpy(ids_, ids, static_cast<size_t>(n) * 4);
    std::vector<k::VisionSplice> splices;
    if (!media.empty()) {
        const int64_t begin = pos_[static_cast<size_t>(slot)];
        const int64_t end = begin + n;
        for (const VisionRows& image : media)
            for (int32_t y = 0; y < image.gh; ++y)
                for (int32_t x = 0; x < image.gw; ++x) {
                    const int64_t token = int64_t{image.cell} + int64_t{y} * (int64_t{image.gw} + 1) + x;
                    if (token < begin || token >= end) continue;
                    const size_t row = static_cast<size_t>(y) * image.gw + x;
                    splices.push_back({static_cast<int32_t>(token - begin), image.rows + row * kDim});
                }
        if (splices.size() > static_cast<size_t>(n)) return fail("image splice rows exceed the prompt chunk");
        if (!splices.empty())
            FP4_TRY(cu(cudaMemcpyAsync(vision_splices_, splices.data(), splices.size() * sizeof(k::VisionSplice),
                                       cudaMemcpyHostToDevice, s_), "copy vision splice rows"));
    }
    if (w_->first_block() > 0) {
        if (!input_streams) return fail("a model slice that starts after block 0 needs input_streams");
        FP4_TRY(cu(cudaMemcpyAsync(R_, input_streams, static_cast<size_t>(n) * kStreams * kDim * 2, cudaMemcpyHostToDevice, s_), "input streams"));
    }
    if (g_prof) {
        g_prof->on = true, g_prof->k = 0, g_prof->in_mtp = false;
        prof_mark("(chunk start)");
    }
    FP4_TRY(pass(n, logit_rows, false, slot, 1, 0, static_cast<int>(splices.size())));
    FP4_TRY(cu(cudaStreamSynchronize(s_), "forward chunk"));
    pos_[static_cast<size_t>(slot)] += n;
    if (g_prof) g_prof->in_mtp = true;
    if (o_.mtp > 0) FP4_TRY(mtp_chunk(slot, n, ids));
    if (g_prof) prof_flush(n);
    return {};
}

// `window` tokens per slot: the launches of a chunk of n rows, but nothing the host must compute between them, so the
// whole step is one graph per (window, slots). The rows' ids, positions, slots and GDP state indices are mapped
// tables, written before the launch. window 1: the GDP state is updated in place; window > 1: row j of a slot leaves
// its state in bank (bank + 1 + j) mod banks for j < banks, so accept() can keep any of those rows' (rows past the banks:
// their GDP inputs are kept and accept() replays them).
Result<void> Forward::step(std::span<const int> slots, std::span<const int32_t> ids, int window) {
    if (slots.empty() || slots.size() > 32) return fail("a decode step of {} slots", slots.size());
    int w[32];
    for (size_t i = 0; i < slots.size(); ++i) w[i] = window;
    return step(slots, ids, std::span<const int>(w, slots.size()));
}

Result<void> Forward::step(std::span<const int> slots, std::span<const int32_t> ids, std::span<const int> windows) {
    const int ns = static_cast<int>(slots.size());
    if (ns < 1 || ns > o_.slots || windows.size() != slots.size()) return fail("a decode step of {} slots ({} windows, {} slots)", ns, windows.size(), o_.slots);
    int n = 0;
    bool windowed = false, wide = false;
    for (int i = 0; i < ns; ++i) {
        const int W = windows[static_cast<size_t>(i)];
        if (W < 1 || W > wmax_) return fail("a window of {} rows (1 .. {})", W, wmax_);
        n += W;
        windowed = windowed || W > 1;
        wide = wide || W > banks_;
    }
    if (ids.size() != static_cast<size_t>(n)) return fail("a decode step of {} rows with {} ids", n, ids.size());
    for (int i = 0, r0 = 0; i < ns; r0 += windows[static_cast<size_t>(i)], ++i) {
        const int sl = slots[static_cast<size_t>(i)], W = windows[static_cast<size_t>(i)];
        if (sl < 0 || sl >= o_.slots) return fail("slot {} of {}", sl, o_.slots);
        for (int q = 0; q < i; ++q)
            if (slots[static_cast<size_t>(q)] == sl) return fail("slot {} twice in one step", sl);
        const size_t si = static_cast<size_t>(sl);
        if (wrow_[si] >= 0) return fail("slot {}: accept() the windowed step first", sl);
        if (pos_[si] + W > o_.max_context)
            return fail("context of {} tokens is more than the {} this Forward holds", pos_[si] + W, o_.max_context);
        for (int j = 0; j < W; ++j) {
            const int r = r0 + j;
            ids_[r] = ids[static_cast<size_t>(r)];
            dpos_[r] = pos_[si] + j;
            drow_[r] = dsa::Row{sl * o_.max_context, pos_[si] + j};
            // row j's state to bank (bank + 1 + j) mod banks; rows past the banks store none (accept() replays them)
            if (windowed) wout_[r] = j < banks_ ? sl * banks_ + (bank_[si] + 1 + j) % banks_ : -1;
        }
        if (!windowed) dstate_[i] = gstate(sl);
        else wseq_[4 * i] = r0, wseq_[4 * i + 1] = W, wseq_[4 * i + 2] = gstate(sl), wseq_[4 * i + 3] = 0;
    }
    lfill_ = 0;
    // head_screen: only when every row of the step has a margin (one product for all rows either way)
    screened_ = o_.head_screen > 0 && w_->has_head();
    for (int i = 0; i < ns && screened_; ++i) screened_ = margin_[static_cast<size_t>(slots[static_cast<size_t>(i)])] >= 0.f;
    if (screened_)
        for (int i = 0, r = 0; i < ns; ++i)
            for (int j = 0; j < windows[static_cast<size_t>(i)]; ++j, ++r) hmargin_[r] = margin_[static_cast<size_t>(slots[static_cast<size_t>(i)])];
    if (w_->first_block() > 0) {
        if (!input_streams) return fail("a model slice that starts after block 0 needs input_streams");
        FP4_TRY(cu(cudaMemcpyAsync(R_, input_streams, static_cast<size_t>(n) * kStreams * kDim * 2, cudaMemcpyHostToDevice, s_), "input streams"));
    }
    const bool probed = probe.streams || probe.output || probe.hidden || probe.router || probe.input || probe.expert_h;
    graph_form();
    wide_ = wide;
    struct WideScope {
        bool& on;
        ~WideScope() { on = false; }
    } wide_scope{wide_};
    const int wflag = windowed ? 2 : 1;   // pass() only asks whether the GDP layers run windows
    if (profile && !probed) {
        // a graph of this step alone, with its event nodes (the timing of the cached graphs without them)
        marks_.clear();
        while (evpool_.size() < 512) {
            cudaEvent_t e = nullptr;
            FP4_TRY(cu(cudaEventCreate(&e), "profile events"));
            evpool_.push_back(e);
        }
        marking_ = true;
        FP4_TRY(cu(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "graph capture"));
        mark("begin");
        const Result<void> r = pass(n, n, true, 0, wflag, ns);
        marking_ = false;
        cudaGraph_t g = nullptr;
        const cudaError_t e = cudaStreamEndCapture(s_, &g);
        if (!r) {
            if (g) cudaGraphDestroy(g);
            return r;
        }
        FP4_TRY(cu(e, "graph capture end"));
        cudaGraphExec_t ge = nullptr;
        const cudaError_t ei = cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        FP4_TRY(cu(ei, "graph instantiate"));
        const cudaError_t el = cudaGraphLaunch(ge, s_);
        const cudaError_t es = cudaStreamSynchronize(s_);
        cudaGraphExecDestroy(ge);
        FP4_TRY(cu(el, "decode graph"));
        FP4_TRY(cu(es, "decode step"));
    } else if (graphs && !probed) {
        // the graph depends on the row count, the slot count and the GDP form; the tables say the rest
        const uint64_t key = (static_cast<uint64_t>(n) << 16) | (static_cast<uint64_t>(ns) << 8) | (mk ? 8u : 0u) | (windowed ? 4u : 0u) |
                             (wide ? 2u : 0u) | (screened_ ? 1u : 0u) | (static_cast<uint64_t>(ablate) << 40) |
                             (static_cast<uint64_t>(graph_tag & 15u) << 60);
        cudaGraphExec_t* slot_g = nullptr;
        for (auto& [k, g] : graphs_)
            if (k == key) slot_g = &g;
        if (!slot_g) {
            const auto t0 = std::chrono::steady_clock::now();
            FP4_TRY(cu(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "graph capture"));
            const Result<void> r = pass(n, n, true, 0, wflag, ns);
            cudaGraph_t g = nullptr;
            const cudaError_t e = cudaStreamEndCapture(s_, &g);
            if (!r) {
                if (g) cudaGraphDestroy(g);
                return r;
            }
            FP4_TRY(cu(e, "graph capture end"));
            cudaGraphExec_t ge = nullptr;
            const cudaError_t ei = cudaGraphInstantiate(&ge, g, 0);
            cudaGraphDestroy(g);
            FP4_TRY(cu(ei, "graph instantiate"));
            ++gstats_.captures;
            gstats_.capture_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            graphs_.emplace_back(key, ge);
            slot_g = &graphs_.back().second;
        }
        FP4_TRY(cu(cudaGraphLaunch(*slot_g, s_), "decode graph"));
    } else {
        FP4_TRY(pass(n, n, true, 0, wflag, ns));
    }
    FP4_TRY(cu(cudaStreamSynchronize(s_), "decode step"));
    if (screened_) FP4_TRY(screen_finish(n));
    logit_rows_ = n;
    for (int i = 0, r0 = 0; i < ns; r0 += windows[static_cast<size_t>(i)], ++i) {
        const size_t si = static_cast<size_t>(slots[static_cast<size_t>(i)]);
        const int W = windows[static_cast<size_t>(i)];
        pos_[si] += W;
        if (!windowed) {
            if (o_.mtp > 0) FP4_TRY(mtp_pend(static_cast<int>(si), i, 1, &ids[static_cast<size_t>(i)]));
            continue;
        }
        wrow_[si] = r0;
        wwin_[si] = W;
        wbank_[si] = bank_[si];
    }
    if (windowed) wids_.assign(ids.begin(), ids.end());
    return {};
}

Result<void> Forward::accept(int slot, int keep) {
    if (slot < 0 || slot >= o_.slots) return fail("slot {} of {}", slot, o_.slots);
    const size_t si = static_cast<size_t>(slot);
    if (wrow_[si] < 0) {
        if (keep == 1) return {};   // after a one-row step: nothing to undo
        return fail("slot {}: accept({}) without a windowed step", slot, keep);
    }
    const int W = wwin_[si];
    if (keep < 1 || keep > W) return fail("slot {}: keep {} of a window of {}", slot, keep, W);
    pos_[si] -= W - keep;
    const int row = wrow_[si];
    wrow_[si] = -1;
    if (keep <= banks_) {
        bank_[si] = (wbank_[si] + keep) % banks_;   // row keep - 1 stored its state there
    } else {
        bank_[si] = wbank_[si];   // row banks - 1 stored its state in bank (wbank + banks) mod banks
        FP4_TRY(gdp_replay(slot, row + banks_, keep - banks_));
    }
    if (o_.mtp > 0) FP4_TRY(mtp_pend(slot, row, keep, wids_.data() + row));
    return {};
}

// The GDP state of a slot on from its row banks - 1 through the kept rows past the banks: kern/gdp's prompt kernel over
// their saved inputs (the window's arithmetic: the state the window would have stored after the last of them). The
// output goes to bmid_, which nothing reads; the sync makes seq_ free again.
Result<void> Forward::gdp_replay(int slot, int row0, int n) {
    if (!gsave_ || n < 1 || row0 + n > drows_) return fail("slot {}: no GDP inputs kept for rows {} .. {}", slot, row0, row0 + n - 1);
    const Weights& W = *w_;
    const size_t S = static_cast<size_t>(o_.slots);
    seq_[0] = row0, seq_[1] = n, seq_[2] = gstate(slot), seq_[3] = 0;
    for (size_t bi = static_cast<size_t>(W.first_block()); bi < static_cast<size_t>(W.end_block()); ++bi) {
        const Block& b = W.config.blocks[bi];
        if (b.kind != Mixer::gdp) continue;
        const GdpW& g = W.gdp[static_cast<size_t>(b.gdp)];
        const uint16_t* x = gsave_ + static_cast<size_t>(b.gdp) * static_cast<size_t>(drows_) * kGdpIn;
        gdp::Layer L{};
        L.w = {g.q_conv, g.k_conv, g.v_conv, g.a_log, g.dt_bias, g.o_norm};
        L.in = gdp::Fmt::bf16;
        L.q = x, L.ld_q = kGdpIn;
        L.k = x + kGdpQ, L.ld_k = kGdpIn;
        L.v = x + kGdpQ + kGdpK, L.ld_v = kGdpIn;
        L.z = x + kGdpInZ, L.ld_z = kGdpIn;
        L.a = x + kGdpInA, L.ld_a = kGdpIn;
        L.b = x + kGdpInB, L.ld_b = kGdpIn;
        L.state_base = gdp_state_ + static_cast<size_t>(b.gdp) * S * static_cast<size_t>(banks_) * gdp::kStateFloats;
        L.state_stride = gdp::kStateFloats;
        L.out16 = bmid_, L.ld_out16 = kGdpGate;
        FP4_TRY(cu(gdp::prompt(L, reinterpret_cast<const gdp::Seq*>(seq_), 1, s_), "GDP replay"));
    }
    return cu(cudaStreamSynchronize(s_), "GDP replay");
}

// prompt_a8: one quantization pass per input (each K8 linear has an input of its own), then kern/prod's int8 tiles
// (32 rows or fewer: its 1..32-row loop; int32 sums, so every form gives a row the same bits).
// prompt_t4x2: an NVFP4 matrix's bf16 rows quantized into A4 rows, then kern/prod's kFP4x2 tiles (any row count: one
// form for every chunk, so a row's bits never depend on where the chunk was cut).
// qfuse: rows whose producer already wrote their A4 / int8 rows (a4_src_, q8_src_) skip the quantization pass.
cudaError_t Forward::lin(const Linear& m, const uint16_t* x16, int ldx, float* y, int ldy, int n, cudaStream_t s) {
    if (t4_ && m.is4()) {
        const int K = m.bf.K;
        if (K > 4096) return cudaErrorInvalidValue;
        const bool ready = x16 == a4_src_ && ldx == kDim && K == kDim;
        a4_src_ = nullptr;
        if (!ready) {
            const cudaError_t e = kern::prod_a4_quantize(false, x16, ldx, K, a4q_, kA4Ld, a4u_, n, nullptr, s);
            if (g_prof) prof_mark("(A4 row quantization)");
            if (e != cudaSuccess) return e;
        }
        return kern::prod_a4_rows(m.bf, a4q_, kA4Ld, a4u_, y, ldy, n, nullptr, s);
    }
    if ((ablate & 32) && m.is4()) return kern::prod_rows(m.bf, kern::XFmt::x16, m.h16, m.bf.K, y, ldy, n, nullptr, s);   // timing only
    if ((ablate & 64) && m.is4())   // timing only: the f16 rounding twice
        if (const cudaError_t e = kern::prod_round_rows_bh(kern::XFmt::x16, x16, ldx, m.h16, m.bf.K, m.bf.K, n, nullptr, s); e != cudaSuccess) return e;
    if (!a8_ || !m.is8()) return linear(m, x16, ldx, y, ldy, n, s);
    const int K = m.k8.K;
    if (K > kA8Ld) return cudaErrorInvalidValue;
    if (o_.prompt_a8 == 2) {
        const bool ready = x16 == q8_src_ && ldx == K;
        q8_src_ = nullptr;
        if (!ready) {
            const cudaError_t e = kern::prod8g_quantize(kern::XFmt::x16, x16, ldx, K, q8_, K, xs8_, n, nullptr, s);
            if (g_prof) prof_mark("(int8 row quantization)");
            if (e != cudaSuccess) return e;
        }
        return kern::prod8g_rows(m.k8, q8_, K, xs8_, y, ldy, n, nullptr, s);
    }
    q8_src_ = nullptr;
    const cudaError_t e = kern::prod8a8_quantize(kern::XFmt::x16, x16, ldx, K, q8_, K, xs8_, n, nullptr, s);
    return e != cudaSuccess ? e : kern::prod8a8_rows(m.k8, q8_, K, xs8_, y, ldy, n, nullptr, s);
}

// prompt_a8 with a K8 w2: the activation writes the w2 rows as int8 codes and scales into bmid_ (no bf16 rows);
// a8_fused false (tests): bf16 rows, then lin()'s quantization, the same codes (the 4,096-wide shared expert only).
cudaError_t Forward::act_lin(const Linear& w2, const float* h, int cols, float* y, int n, cudaStream_t s, int in_kind, int in_layer) {
    if (a8_ && w2.is8() && (a8_fused || cols > kA8Ld)) {
        const bool groups = o_.prompt_a8 == 2;
        auto* q = reinterpret_cast<int8_t*>(bmid_);
        q8_src_ = nullptr;   // xs8_ rewritten
        const cudaError_t e = k::sqrelu_a8(h, cols, n, cols, q, cols, xs8_, groups, s);
        if (g_prof) prof_mark("(sqrelu + int8 quantization)");
        if (e != cudaSuccess) return e;
        return groups ? kern::prod8g_rows(w2.k8, q, cols, xs8_, y, kDim, n, nullptr, s)
                      : kern::prod8a8_rows(w2.k8, q, cols, xs8_, y, kDim, n, nullptr, s);
    }
    if (t4_ && w2.is4()) {   // prompt_t4x2: the activation quantizes its f32 values into A4 rows in bmid_
        auto* q = reinterpret_cast<uint8_t*>(bmid_);
        const int ld = (kern::a4_row_bytes(cols) + 15) & ~15;
        a4_src_ = nullptr;   // a4u_ rewritten
        const cudaError_t e = k::sqrelu_a4(h, cols, n, cols, q, ld, a4u_, s);
        if (g_prof) prof_mark("(sqrelu + A4 quantization)");
        return e != cudaSuccess ? e : kern::prod_a4_rows(w2.bf, q, ld, a4u_, y, kDim, n, nullptr, s);
    }
    // an NVFP4 w2 (trunk4) reads f16 rows: the activation writes them (f16 of the same bf16 value)
    const cudaError_t e = k::sqrelu(h, cols, n, cols, bmid_, cols, w2.is4(), s);
    if (ablate & 4096) k::sqrelu(h, cols, n, cols, bmid_, cols, w2.is4(), s);   // timing only: twice
    if (g_prof) prof_mark("(sqrelu)");
    if (e != cudaSuccess) return e;
    if (w2.is4()) return linear(w2, bmid_, cols, y, kDim, n, s, true);
    if (probe.input && in_kind >= 0) probe.input(in_kind, in_layer, n, bmid_, cols, cols);   // bf16 rows here
    return lin(w2, bmid_, cols, y, kDim, n, s);
}

void Forward::probe_moe_input(int kind, int moe, int n, const uint16_t* x, int ld, int K) {
    if (!probe.input || moe < 0) return;
    for (const Block& b : w_->config.blocks)
        if (b.ffn == Ffn::moe && b.moe == moe) return probe.input(kind, b.ffn_tensors, n, x, ld, K);
}

Result<void> Forward::pass(int n, int logit_rows, bool decode, int slot, int window, int nseq, int vision_splices) {
    const Weights& W = *w_;
    const Config& c = W.config;
    cudaStream_t s = s_;
    // prompt_a8: the block linears of a prompt chunk on int8 rows (lin, act_lin); never a decode step's or the MTP head's
    struct A8Scope {
        bool& on;
        ~A8Scope() { on = false; }
    } a8_scope{a8_};
    a8_ = !decode && o_.prompt_a8 > 0;
    struct T4Scope {
        bool& on;
        ~T4Scope() { on = false; }
    } t4_scope{t4_};
    t4_ = !decode && o_.prompt_t4x2 && t4x2;
    a4_src_ = nullptr, q8_src_ = nullptr;
    // probes and prompt kernels: positions p0 .. p0 + n - 1 of `slot` (decode: the first row's, for probes only)
    const int p0 = decode ? dpos_[0] : pos_[static_cast<size_t>(slot)];
    const size_t S = static_cast<size_t>(o_.slots);
    // decode: the shared expert beside the routed branch, the indexer products beside the attention input product, on
    // a second stream (graph branches); not while a probe reads buffers or the profile marks parts in one chain
    const bool probed = probe.streams || probe.output || probe.hidden || probe.router || probe.input || probe.expert_h;
    fork_ = decode && s2_ && !probed && !marking_;
    struct ForkScope {
        bool& on;
        ~ForkScope() { on = false; }
    } fork_scope{fork_};
    // decode steps of up to 8 rows: each MoE FFN block as one persistent kernel (moe_mk.h)
    const bool mkp = decode && mk && mk_ok_ && !probed && !marking_ && ablate == 0 && n <= k::kMkRows && (moe_grouped || o_.moe_sparse);
    if (!decode)
        for (int r = 0; r < n; ++r) prow_[r] = dsa::Row{slot * o_.max_context, p0 + r};   // the stream is idle here
    auto probe_streams = [&](int sublayer) -> Result<void> {
        if (!probe.streams) return {};
        FP4_TRY(cu(cudaStreamSynchronize(s), "probe"));
        probe.streams(sublayer, p0, n, R_);
        return {};
    };
    auto probe_output = [&](int sublayer, const float* u1, const float* u2) -> Result<void> {
        if (!probe.output) return {};
        FP4_TRY(cu(cudaStreamSynchronize(s), "probe"));
        probe.output(sublayer, p0, n, u1, u2);
        return {};
    };
    if (W.first_block() == 0) {
        FP4_TRY(cu(k::embed(W.embed, ids_, n, R_, s), "embed"));
        if (!decode && vision_splices > 0)
            FP4_TRY(cu(k::splice_vision(R_, vision_splices_, vision_splices, s), "splice vision embeddings"));
        mark("embed");
        FP4_TRY(probe_streams(-1));
    }
    // Every write also does the reads that come next (k::write_read: from the streams it made, not read back): the
    // FFN read, and the reads that open the next block (mixer, + shortcut before an MoE) or the final read.
    const size_t end = static_cast<size_t>(W.end_block());
    auto opening_reads = [&](size_t bj, k::ReadTo* q) -> int {   // of block bj (end: the final read, if any)
        if (bj >= end) {
            if (!W.has_head()) return 0;
            q[0] = {r3(W.final_read), xa_};
            return 1;
        }
        q[0] = {r3(W.blocks[bj].mix_read), xa_};
        if (c.blocks[bj].ffn != Ffn::moe) return 1;
        q[1] = {r3(W.blocks[bj].short_read), xs_};
        return 2;
    };
    auto probe_input = [&](int kind, int layer, const uint16_t* x, int K) {   // calibration statistics (forward.h Probe::input)
        if (probe.input) probe.input(kind, layer, n, x, K, K);
    };
    // qfuse (lever 29): the A4 rows of a read's first output, written by the read, when an NVFP4 product of lin() reads
    // it: block bj's mixer input (ffn false) or its FFN's w1 (true). The bf16 rows only where another kernel reads them
    // too (the DSA indexer) or a probe looks.
    k::A4To a4to{};
    auto a4_read = [&](size_t bj, bool ffn) -> const k::A4To* {
        if (!t4_ || !qfuse || bj >= end) return nullptr;
        const Block& bb = c.blocks[bj];
        const Linear* m = nullptr;
        bool keep16 = probed;
        if (ffn) {
            if (bb.ffn == Ffn::dense) m = &W.dense[static_cast<size_t>(bb.dense)].w1;
            else if (bb.ffn == Ffn::moe) m = &W.moe[static_cast<size_t>(bb.moe)].sh_w1;
        } else if (bb.kind == Mixer::gdp) {
            m = &W.gdp[static_cast<size_t>(bb.gdp)].in;
        } else {
            m = &W.dsa[static_cast<size_t>(bb.dsa)].in;
            keep16 = true;
        }
        if (!m || !m->is4() || m->bf.K != kDim) return nullptr;
        a4to = k::A4To{a4q_, kA4Ld, a4u_, keep16};
        return &a4to;
    };
    auto a4_done = [&](const k::A4To* a4, const uint16_t* out) {
        if (a4) a4_src_ = out;
    };
    bool opened = false;   // the last write did the opening reads of this block
    for (size_t bi = static_cast<size_t>(W.first_block()); bi < end; ++bi) {
        const Block& b = c.blocks[bi];
        const BlockW& bw = W.blocks[bi];
        k::ReadTo q[2]{};
        if (!opened && !(ablate & 4)) {
            const k::A4To* a4 = a4_read(bi, false);
            FP4_TRY(cu(k::reads(R_, n, q, opening_reads(bi, q), s, a4), "mixer and shortcut reads"));
            a4_done(a4, q[0].out);
        }
        mark("reads, writes");
        opened = false;
        if (b.kind == Mixer::gdp) {
            const GdpW& g = W.gdp[static_cast<size_t>(b.gdp)];
            probe_input(kInGdp, b.mixer, xa_, kDim);
            FP4_TRY(cu(lin(g.in, xa_, kDim, fproj_, kGdpIn, n, s), "GDP input product"));
            if (decode && (ablate & 65536)) FP4_TRY(cu(lin(g.in, xa_, kDim, fproj_, kGdpIn, n, s), "GDP input product"));   // timing only
            mark("gdp in");
            gdp::Layer L{};
            L.w = {g.q_conv, g.k_conv, g.v_conv, g.a_log, g.dt_bias, g.o_norm};
            L.in = gdp::Fmt::f32;
            L.q = fproj_, L.ld_q = kGdpIn;
            L.k = fproj_ + kGdpQ, L.ld_k = kGdpIn;
            L.v = fproj_ + kGdpQ + kGdpK, L.ld_v = kGdpIn;
            L.z = fproj_ + kGdpInZ, L.ld_z = kGdpIn;
            L.a = fproj_ + kGdpInA, L.ld_a = kGdpIn;
            L.b = fproj_ + kGdpInB, L.ld_b = kGdpIn;
            L.state_base = gdp_state_ + static_cast<size_t>(b.gdp) * S * static_cast<size_t>(banks_) * gdp::kStateFloats;
            L.state_stride = gdp::kStateFloats;
            L.out16 = bmid_, L.ld_out16 = kGdpGate;
            // decode: the state is loaded before the PDL wait (the row tables are host-written before the graph launch,
            // and only this layer's own kernel writes its state, once per step); NIBBLER_NANO_GDP_EARLY=0: after it, for A B runs
            static const bool early_on = [] { const char* e = std::getenv("NIBBLER_NANO_GDP_EARLY"); return !(e && e[0] == '0'); }();
            L.early = decode && early_on;
            if (decode && window == 1) {
                FP4_TRY(cu(gdp::decode(L, dstate_, n, s), "GDP core"));
            } else if (decode) {
                if (wide_)   // copy: the inputs of rows past the banks, for accept()'s replay (bf16: the bits the core reads)
                    FP4_TRY(cu(k::round_bf16(fproj_, static_cast<size_t>(n) * kGdpIn,
                                             gsave_ + static_cast<size_t>(b.gdp) * static_cast<size_t>(drows_) * kGdpIn, s),
                               "GDP inputs kept"));
                FP4_TRY(cu(gdp::window(L, reinterpret_cast<const gdp::Seq*>(wseq_), nseq, wout_, s), "GDP core"));
            } else {
                seq_[0] = 0, seq_[1] = n, seq_[2] = gstate(slot), seq_[3] = 0;
                FP4_TRY(cu(gdp::prompt(L, reinterpret_cast<const gdp::Seq*>(seq_), 1, s), "GDP core"));
            }
            mark("gdp core");
            probe_input(kInGdpWo, b.mixer, bmid_, kGdpGate);
            FP4_TRY(cu(lin(g.wo, bmid_, kGdpGate, fout_, kDim, n, s), "GDP wo"));
            mark("gdp wo");
        } else {
            // the FFN read xf_ is free during the mixer: the indexer's LayerNorm goes there
            const bool need_q = decode || p0 + n > kTopK;
            probe_input(kInDsa, b.mixer, xa_, kDim);
            FP4_TRY(attend(W.dsa[static_cast<size_t>(b.dsa)], b.dsa, n, decode, xa_, xf_, decode ? drow_ : prow_, need_q));
            probe_input(kInDsaWo, b.mixer, bmid_, kHeads * kHeadDim);
            FP4_TRY(cu(lin(W.dsa[static_cast<size_t>(b.dsa)].wo, bmid_, kHeads * kHeadDim, fout_, kDim, n, s), "DSA wo"));
            mark("dsa wo");
        }
        FP4_TRY(probe_output(b.mixer, fout_, nullptr));
        // the FFN read (xf_: the MoE's routed branch reads xs_, so it may come this early), else the next opening reads
        int nq = 1;
        const k::A4To* a4 = nullptr;
        if (b.ffn != Ffn::none) q[0] = {r3(bw.ffn_read), xf_}, a4 = a4_read(bi, true);
        else nq = opening_reads(bi + 1, q), opened = true, a4 = a4_read(bi + 1, false);
        if (!(ablate & 4)) {
            FP4_TRY(cu(k::write_read(R_, n, fout_, kDim, nullptr, 0, w3(bw.mix_write), q, nq, s, a4), "mixer write"));
            a4_done(a4, q[0].out);
        }
        if (ablate & 8192) FP4_TRY(cu(k::reads(R_, n, q, nq, s), "reads again"));   // timing only
        mark("reads, writes");
        FP4_TRY(probe_streams(b.mixer));
        if (b.ffn == Ffn::dense) {
            const DenseW& d = W.dense[static_cast<size_t>(b.dense)];
            probe_input(kInDenseW1, b.ffn_tensors, xf_, kDim);
            FP4_TRY(cu(lin(d.w1, xf_, kDim, fproj_, kDenseHidden, n, s), "dense w1"));
            mark("dense w1");
            FP4_TRY(cu(act_lin(d.w2, fproj_, kDenseHidden, fout_, n, s, kInDenseW2, b.ffn_tensors), "dense act, w2"));
            mark("dense w2");
            FP4_TRY(probe_output(b.ffn_sublayer, fout_, nullptr));
            nq = opening_reads(bi + 1, q), opened = true, a4 = a4_read(bi + 1, false);
            if (!(ablate & 4)) {
                FP4_TRY(cu(k::write_read(R_, n, fout_, kDim, nullptr, 0, w3(bw.ffn_write), q, nq, s, a4), "FFN write"));
                a4_done(a4, q[0].out);
            }
            if (ablate & 8192) FP4_TRY(cu(k::reads(R_, n, q, nq, s), "reads again"));   // timing only
            mark("reads, writes");
            FP4_TRY(probe_streams(b.ffn_sublayer));
        } else if (b.ffn == Ffn::moe && mkp) {
            nq = opening_reads(bi + 1, q), opened = true;
            FP4_TRY(moe_mk_block(W.moe[static_cast<size_t>(b.moe)], n, w3(bw.ffn_write), q, nq));
        } else if (b.ffn == Ffn::moe) {
            const MoeW& m = W.moe[static_cast<size_t>(b.moe)];
            probe_input(kInLatDown, b.ffn_tensors, xs_, kDim);
            if (fork_) {
                // the shared expert on the second stream, the routed branch on this one; they share no buffer
                FP4_TRY(cu(cudaEventRecord(ev_fork_, s), "fork"));
                FP4_TRY(cu(cudaStreamWaitEvent(s2_, ev_fork_), "fork"));
                FP4_TRY(shared_decode(m, n, s2_));
                FP4_TRY(routed_decode(b.moe, m, n, p0, xs_, froute_));
                FP4_TRY(cu(cudaEventRecord(ev_join_, s2_), "join"));
                FP4_TRY(cu(cudaStreamWaitEvent(s, ev_join_), "join"));
            } else {
                if (decode) FP4_TRY(routed_decode(b.moe, m, n, p0, xs_, froute_));
                else FP4_TRY(routed(b.moe, m, n, p0, xs_, froute_));
                probe_input(kInShW1, b.ffn_tensors, xf_, kDim);
                FP4_TRY(cu(lin(m.sh_w1, xf_, kDim, fproj_, kExpertHidden, n, s), "shared w1"));
                mark("shared w1");
                FP4_TRY(cu(act_lin(m.sh_w2, fproj_, kExpertHidden, fsh_, n, s, kInShW2, b.ffn_tensors), "shared act, w2"));
                mark("shared w2");
            }
            if (decode && (ablate & 16384)) FP4_TRY(routed_decode(b.moe, m, n, p0, xs_, froute_));   // timing only: twice
            if (decode && (ablate & 32768)) {
                FP4_TRY(cu(lin(m.sh_w1, xf_, kDim, fproj_, kExpertHidden, n, s), "shared w1"));
                FP4_TRY(cu(act_lin(m.sh_w2, fproj_, kExpertHidden, fsh_, n, s), "shared act, w2"));
            }
            FP4_TRY(probe_output(b.ffn_sublayer, froute_, fsh_));
            nq = opening_reads(bi + 1, q), opened = true, a4 = a4_read(bi + 1, false);
            if (!(ablate & 4)) {
                FP4_TRY(cu(k::write_read(R_, n, froute_, kDim, fsh_, kDim, w3(bw.ffn_write), q, nq, s, a4), "FFN write"));
                a4_done(a4, q[0].out);
            }
            if (ablate & 8192) FP4_TRY(cu(k::reads(R_, n, q, nq, s), "reads again"));   // timing only
            mark("reads, writes");
            FP4_TRY(probe_streams(b.ffn_sublayer));
        }
    }
    if (!W.has_head()) return {};   // a slice of the model for a test: no head
    if (!opened) FP4_TRY(cu(k::read(R_, n, r3(W.final_read), xa_, s), "final read"));   // no block ran
    mark("reads, writes");
    if (probe.hidden) {
        FP4_TRY(cu(cudaStreamSynchronize(s), "probe"));
        probe.hidden(p0, n, xa_);
    }
    if (decode && screened_) {   // head_screen: every row of the step (logit_rows == n, lfill_ 0)
        FP4_TRY(screen_pass(n));
        mark("head (screen)");
        lfill_ += n;
    } else if (logit_rows > 0) {
        // logits rows already kept by earlier chunks of this run() stay in front
        FP4_TRY(cu(linear(W.head, xa_ + static_cast<size_t>(n - logit_rows) * kDim, kDim,
                                   logits_ + static_cast<size_t>(lfill_) * kVocab, kVocab, logit_rows, s),
                   "head"));
        mark("head");
        lfill_ += logit_rows;
    }
    return {};
}

// The routed branch of one MoE block (04 4.1-4.2) for n prompt rows whose shortcut reads are xs; result f32 [n][3072].
// Router, choice and grouping by expert on the device, then every expert's w1 (with the activation) and w2 as tiles
// over its pairs (moe_prompt.h; y by pair): no host sync. Every value has the bits of routed_decode for its row.
Result<void> Forward::routed(int moe, const MoeW& m, int n, int p0, const uint16_t* xs, float* out) {
    cudaStream_t s = s_;
    const int P = n * kExpertsPerToken;
    FP4_TRY(cu(linear(m.gate, xs, kDim, fz_, kExperts, n, s), "router product"));
    FP4_TRY(cu(k::route(fz_, n, m.bias, o_.moe_host ? rids_ : pids_, wts_, s), "route"));
    // K8 also with prompt_a8: quantizing xs (3,072 wide) costs what the int8 tiles save on this small matrix (768 rows;
    // nsys, 4,094 rows: 316 us against 178 + 141 us)
    FP4_TRY(cu(linear(m.down, xs, kDim, flat_, kLatent, n, s), "latent down"));
    if (o_.moe_host) return routed_host(moe, m, n, p0, out);
    if (probe.router && moe >= 0) {
        std::vector<int32_t> ids(static_cast<size_t>(P));
        std::vector<float> wts(static_cast<size_t>(P));
        FP4_TRY(cu(cudaStreamSynchronize(s), "probe"));
        FP4_TRY(cu(cudaMemcpy(ids.data(), pids_, ids.size() * 4, cudaMemcpyDeviceToHost), "router ids"));
        FP4_TRY(cu(cudaMemcpy(wts.data(), wts_, wts.size() * 4, cudaMemcpyDeviceToHost), "router weights"));
        probe.router(moe, p0, n, ids.data(), wts.data());
    }
    FP4_TRY(cu(k::moe_group_build(pids_, P, grp_, s), "expert grouping"));
    const k::ExpertSet set{m.codes, m.scales, m.scale2, m.w1_chains, m.w2_chains};
    uint16_t* y16 = reinterpret_cast<uint16_t*>(fy_);   // y as bf16 by pair: the value the combine reads
    // qfuse (lever 29): with prompt_a8 2 the combine also writes latent up's int8 rows (lin() then skips its pass)
    auto combine = [&]() -> Result<void> {
        if (a8_ && qfuse && o_.prompt_a8 == 2 && m.up.is8() && m.up.k8.K == kLatent) {
            FP4_TRY(cu(k::moe_combine16_g32(y16, wts_, n, m.lnorm, rn_, q8_, xs8_, s), "latent combine"));
            q8_src_ = rn_;
            return {};
        }
        return cu(k::moe_combine16(y16, wts_, n, m.lnorm, rn_, s), "latent combine");
    };
    if (o_.moe_sparse) {   // w1 as tensor-core tiles, w2 as tiles over the unit-major layout
        const int tiles = std::min(P, kExperts + P / k::kGroupCols);
        if (o_.prompt_moe4 && moe4 && moe >= 0) {   // w1 on A4 rows of x (as prompt_moe4)
            auto* xq = reinterpret_cast<uint8_t*>(lat16_);
            auto* xu = reinterpret_cast<float*>(xq + static_cast<size_t>(rows_) * k::kA4X);
            FP4_TRY(cu(k::experts_a4_x(flat_, n, xq, xu, s), "latent A4 rows"));
            if (w2a4) {   // h as A4 rows (the fused A4 kernel's), w2 on FP4 tensor cores
                auto* hq = reinterpret_cast<uint8_t*>(a16_);
                // NIBBLER_NANO_SHADOW_FUSED=1, timing only (with NIBBLER_NANO_PROF): the fused A4 kernel of the layout
                // without moe_sparse on the same grouping first, so both forms run at the same clock. Its w1 writes the
                // same hq; its w2 reads the unit-major bytes as fragment order (the same bytes and instructions, wrong
                // values) into y16, which the products below overwrite.
                static const bool shadow = [] {
                    const char* v = std::getenv("NIBBLER_NANO_SHADOW_FUSED");
                    return v && *v == '1';
                }();
                if (shadow) FP4_TRY(cu(k::experts_grouped_fused_a4(set, grp_, xq, xu, hq, y16, s), "(shadow) experts fused (A4)"));
                FP4_TRY(cu(k::experts_w1_grouped_a4q(set, grp_, xq, xu, hq, s, w1wide), "experts w1 (A4, A4 h)"));
                FP4_TRY(cu(k::experts_w2_units_a4(set, grp_, tiles, hq, y16, s), "experts w2 (units, A4)"));
            } else {   // h f16 by slot
                FP4_TRY(cu(k::experts_w1_grouped_a4(set, grp_, xq, xu, a16_, s), "experts w1 (A4)"));
                FP4_TRY(cu(k::experts_w2_units16(set, grp_, tiles, a16_, y16, s), "experts w2 (units)"));
            }
        } else {
            FP4_TRY(cu(k::gather_f16(flat_, kLatent, kLatent, nullptr, n, lat16_, s), "latent rounding"));
            FP4_TRY(cu(k::experts_w1_grouped(set, grp_, lat16_, a16_, s), "experts w1"));
            FP4_TRY(cu(k::experts_w2_units16(set, grp_, tiles, a16_, y16, s), "experts w2 (units)"));
        }
        FP4_TRY(combine());
        probe_moe_input(kInLatUp, moe, n, rn_, kLatent, kLatent);
        FP4_TRY(cu(lin(m.up, rn_, kLatent, out, kDim, n, s), "latent up"));
        return {};
    }
    if (o_.prompt_moe4 && moe4 && moe >= 0) {
        // the A4 rows of x and their units in lat16_ ([rows] x 1,536 bytes hold [rows] x (864 + 4)), h's in a16_
        auto* xq = reinterpret_cast<uint8_t*>(lat16_);
        auto* xu = reinterpret_cast<float*>(xq + static_cast<size_t>(rows_) * k::kA4X);
        FP4_TRY(cu(k::experts_a4_x(flat_, n, xq, xu, s), "latent A4 rows"));
        FP4_TRY(cu(k::experts_grouped_fused_a4(set, grp_, xq, xu, reinterpret_cast<uint8_t*>(a16_), y16, s), "experts (A4)"));
        FP4_TRY(combine());
        FP4_TRY(cu(lin(m.up, rn_, kLatent, out, kDim, n, s), "latent up"));
        return {};
    }
    FP4_TRY(cu(k::gather_f16(flat_, kLatent, kLatent, nullptr, n, lat16_, s), "latent rounding"));
    if (moe_fused) {
        FP4_TRY(cu(k::experts_grouped_fused(set, grp_, lat16_, a16_, y16, s), "experts"));
    } else {
        FP4_TRY(cu(k::experts_w1_grouped(set, grp_, lat16_, a16_, s), "experts w1"));
        FP4_TRY(cu(k::experts_w2_grouped(set, grp_, a16_, y16, s), "experts w2"));
    }
    FP4_TRY(combine());
    probe_moe_input(kInLatUp, moe, n, rn_, kLatent, kLatent);
    FP4_TRY(cu(lin(m.up, rn_, kLatent, out, kDim, n, s), "latent up"));
    return {};
}

// Option moe_host, after the router: the choice to the host (a sync), pairs (row, k) sorted there by expert, then row,
// so each expert's rows are one contiguous run of the pair buffers; two prod_rows launches per expert in use.
Result<void> Forward::routed_host(int moe, const MoeW& m, int n, int p0, float* out) {
    cudaStream_t s = s_;
    FP4_TRY(cu(cudaStreamSynchronize(s), "route"));
    if (probe.router && moe >= 0) {
        std::vector<float> wts(static_cast<size_t>(n) * kExpertsPerToken);
        FP4_TRY(cu(cudaMemcpy(wts.data(), wts_, wts.size() * 4, cudaMemcpyDeviceToHost), "router weights"));
        probe.router(moe, p0, n, rids_, wts.data());
    }
    const int P = n * kExpertsPerToken;
    int count[kExperts + 1] = {};
    for (int i = 0; i < P; ++i) {
        const int e = rids_[i];
        if (e < 0 || e >= kExperts) return fail("router chose expert {}", e);
        ++count[e + 1];
    }
    for (int e = 0; e < kExperts; ++e) count[e + 1] += count[e];
    int fill[kExperts];
    std::memcpy(fill, count, sizeof fill);
    for (int i = 0; i < P; ++i) {
        const int p = fill[rids_[i]]++;
        pair_row_[p] = i / kExpertsPerToken;
        slot_[i] = p;
    }
    FP4_TRY(cu(k::gather_f16(flat_, kLatent, kLatent, pair_row_, P, lat16_, s), "latent gather"));
    for (int e = 0; e < kExperts; ++e) {
        const int r0 = count[e], rows = count[e + 1] - r0;
        if (!rows) continue;
        FP4_TRY(cu(kern::prod_rows(m.w1(e), kern::XFmt::x16, lat16_ + static_cast<size_t>(r0) * kLatent, kLatent,
                                   fh_ + static_cast<size_t>(r0) * kExpertHidden, kExpertHidden, rows, nullptr, s),
                   "expert w1"));
    }
    FP4_TRY(cu(k::sqrelu(fh_, kExpertHidden, P, kExpertHidden, a16_, kExpertHidden, true, s), "expert act"));
    for (int e = 0; e < kExperts; ++e) {
        const int r0 = count[e], rows = count[e + 1] - r0;
        if (!rows) continue;
        FP4_TRY(cu(kern::prod_rows(m.w2(e), kern::XFmt::x16, a16_ + static_cast<size_t>(r0) * kExpertHidden, kExpertHidden,
                                   fy_ + static_cast<size_t>(r0) * kLatent, kLatent, rows, nullptr, s),
                   "expert w2"));
    }
    FP4_TRY(cu(k::moe_combine(fy_, slot_, wts_, n, m.lnorm, rn_, s), "latent combine"));
    probe_moe_input(kInLatUp, moe, n, rn_, kLatent, kLatent);
    FP4_TRY(cu(lin(m.up, rn_, kLatent, out, kDim, n, s), "latent up"));
    return {};
}

// The routed branch of n decode rows: router, choice and weights on the device, the n x 10 (row, rank) pairs grouped
// by expert (moe_group_build on drids_, one CTA), then w1 (with the activation) and w2 in one launch each, every
// expert's weights read once for all the rows that chose it (moe_grouped false: once per pair, the ids read from
// drids_). Each pair's product is that expert's alone, so every row has the bits of routed() for it, beside any
// other rows.
// The shared expert of a decode pass on stream ss (fork_): lin() and act_lin()'s decode products on buffers of its own
// (the f16 rows of xf_ for an NVFP4 w1, w1's f32 rows, the activation's rows), so it may run beside the routed branch,
// whose work memory overlaps fproj_ and bmid_. The same kernels on the same values: the same bits.
Result<void> Forward::shared_decode(const MoeW& m, int n, cudaStream_t ss) {
    if (m.sh_w1.is4()) {
        FP4_TRY(cu(kern::prod_round_rows_bh(kern::XFmt::x16, xf_, kDim, sx16_, kDim, kDim, n, nullptr, ss), "shared w1 rows"));
        FP4_TRY(cu(kern::prod_rows(m.sh_w1.bf, kern::XFmt::x16, sx16_, kDim, sh32_, kExpertHidden, n, nullptr, ss), "shared w1"));
    } else {
        FP4_TRY(cu(linear(m.sh_w1, xf_, kDim, sh32_, kExpertHidden, n, ss), "shared w1"));
    }
    FP4_TRY(cu(k::sqrelu(sh32_, kExpertHidden, n, kExpertHidden, sm16_, kExpertHidden, m.sh_w2.is4(), ss), "shared act"));
    return cu(linear(m.sh_w2, sm16_, kExpertHidden, fsh_, kDim, n, ss, m.sh_w2.is4()), "shared w2");
}

// The MoE FFN block of a decode step as one launch (moe_mk.h): the buffers of the graph path (the f16 latent rows,
// the experts' h and parts, the combine's rows) and the shared expert's activation rows (sm16_); flat_ holds the
// combine's rounded sums. Then the write with the reads q[0 .. nq).
Result<void> Forward::moe_mk_block(const MoeW& m, int n, const k::Write3& w, const k::ReadTo* q, int nq) {
    k::MkArgs a;
    a.n = n;
    a.xs = xs_, a.xf = xf_;
    a.gate = m.gate.bf, a.bias = m.bias, a.fz = fz_, a.ids = drids_, a.wts = wts_;
    a.down = m.down.k8, a.up = m.up.k8;
    a.lat16 = lat16_, a.xc = flat_, a.rn = rn_, a.froute = froute_;
    a.sh4 = m.sh_w1.is4();
    if (a.sh4) a.sh1_4 = m.sh_w1.bf, a.sh2_4 = m.sh_w2.bf;
    else a.sh1_8 = m.sh_w1.k8, a.sh2_8 = m.sh_w2.k8;
    a.sm16 = sm16_, a.fsh = fsh_;
    a.set = k::ExpertSet{m.codes, m.scales, m.scale2, m.w1_chains, m.w2_chains};
    a.grp = grp_;
    a.a16 = a16_;
    a.sparse = o_.moe_sparse, a.parts = fparts_, a.fy = fy_;
    a.lnorm = m.lnorm;
    a.R = R_, a.w = w;
    if (nq > 0) a.q0 = q[0];
    if (nq > 1) a.q1 = q[1];
    a.nq = nq;
    a.sync = mksync_;
    return cu(k::moe_mk(a, s_, true), "MoE block (persistent)");
}

Result<void> Forward::routed_decode(int moe, const MoeW& m, int n, int p0, const uint16_t* xs, float* out) {
    cudaStream_t s = s_;
    const int P = n * kExpertsPerToken;
    if (!(ablate & 8)) {
        FP4_TRY(cu(linear(m.gate, xs, kDim, fz_, kExperts, n, s), "router product"));
        FP4_TRY(cu(k::route(fz_, n, m.bias, drids_, wts_, s), "route"));
        if (ablate & 128) FP4_TRY(cu(k::route(fz_, n, m.bias, drids_, wts_, s), "route"));
    }
    mark("moe router");
    FP4_TRY(cu(linear(m.down, xs, kDim, flat_, kLatent, n, s), "latent down"));
    mark("moe latent down");
    if (probe.router && moe >= 0) {
        std::vector<int32_t> ids(static_cast<size_t>(P));
        std::vector<float> wts(static_cast<size_t>(P));
        FP4_TRY(cu(cudaStreamSynchronize(s), "probe"));
        FP4_TRY(cu(cudaMemcpy(ids.data(), drids_, ids.size() * 4, cudaMemcpyDeviceToHost), "router ids"));
        FP4_TRY(cu(cudaMemcpy(wts.data(), wts_, wts.size() * 4, cudaMemcpyDeviceToHost), "router weights"));
        probe.router(moe, p0, n, ids.data(), wts.data());
    }
    if (!(ablate & 2)) FP4_TRY(cu(k::gather_f16(flat_, kLatent, kLatent, dseq_, n, lat16_, s), "latent rounding"));
    if (ablate & 512) FP4_TRY(cu(k::gather_f16(flat_, kLatent, kLatent, dseq_, n, lat16_, s), "latent rounding"));
    const k::ExpertSet set{m.codes, m.scales, m.scale2, m.w1_chains, m.w2_chains};
    if (moe_grouped || o_.moe_sparse) {
        if (!(ablate & 2)) FP4_TRY(cu(k::moe_group_build(drids_, P, grp_, s), "expert grouping"));
        if (ablate & 256) FP4_TRY(cu(k::moe_group_build(drids_, P, grp_, s), "expert grouping"));
        mark("moe rounding, grouping");
        if (!(ablate & 1)) FP4_TRY(cu(k::experts_w1_dec(set, grp_, P, lat16_, a16_, s), "experts w1"));
        if (ablate & 131072) FP4_TRY(cu(k::experts_w1_dec(set, grp_, P, lat16_, a16_, s), "experts w1"));   // timing only
        mark("moe experts w1");
        if (probe.expert_h && moe >= 0) {
            FP4_TRY(cu(cudaStreamSynchronize(s), "probe"));
            probe.expert_h(moe, P, a16_);
        }
        if (ablate & 1) {
        } else if (o_.moe_sparse) {
            FP4_TRY(cu(k::experts_w2_sparse_parts(set, grp_, P, a16_, fparts_, s), "experts w2 (sparse)"));
            if (ablate & 262144) FP4_TRY(cu(k::experts_w2_sparse_parts(set, grp_, P, a16_, fparts_, s), "experts w2 (sparse)"));
            if (!(ablate & 16)) FP4_TRY(cu(k::experts_w2_parts_sum(fparts_, fy_, P, s), "experts w2 parts"));
            if (ablate & 1024) FP4_TRY(cu(k::experts_w2_parts_sum(fparts_, fy_, P, s), "experts w2 parts"));
        } else {
            FP4_TRY(cu(k::experts_w2_dec(set, grp_, P, a16_, fy_, s), "experts w2"));
        }
        mark("moe experts w2");
    } else {
        FP4_TRY(cu(k::experts_w1(set, drids_, P, lat16_, a16_, s), "experts w1"));
        FP4_TRY(cu(k::experts_w2(set, drids_, P, a16_, fy_, s), "experts w2"));
    }
    if (!(ablate & 16)) FP4_TRY(cu(k::moe_combine(fy_, dseq_, wts_, n, m.lnorm, rn_, s), "latent combine"));
    if (ablate & 2048) FP4_TRY(cu(k::moe_combine(fy_, dseq_, wts_, n, m.lnorm, rn_, s), "latent combine"));
    mark("moe combine");
    probe_moe_input(kInLatUp, moe, n, rn_, kLatent, kLatent);
    FP4_TRY(cu(linear(m.up, rn_, kLatent, out, kDim, n, s), "latent up"));
    mark("moe latent up");
    return {};
}

// kern/dsa launches take at most 64 rows (decode) or the scratch's rows (prompt): longer passes go in pieces, each
// with its rows' slice of every buffer and of the row table (the pieces run in order: a later piece's rows find the
// earlier ones' keys in the caches).
Result<void> Forward::attend(const DsaW& d, int layer, int n, bool decode, const uint16_t* x, uint16_t* xn, const dsa::Row* rows, bool need_q) {
    cudaStream_t s = s_;
    // fork_: the indexer products (fidx_, xn) on the second stream beside the input product (fproj_, the NVFP4 scratch)
    cudaStream_t si = fork_ ? s2_ : s;
    if (fork_) {
        FP4_TRY(cu(cudaEventRecord(ev_fork_, s), "fork"));
        FP4_TRY(cu(cudaStreamWaitEvent(s2_, ev_fork_), "fork"));
    }
    FP4_TRY(cu(lin(d.in, x, kDim, fproj_, kDsaIn, n, s), "attention input product"));
    mark("dsa in");
    FP4_TRY(cu(linear(d.idx_in, x, kDim, fidx_, kIdxLd, n, si), "indexer key product"));
    if (need_q) {
        FP4_TRY(cu(dsa::index_norm(x, kDim, d.idx_qn_w, d.idx_qn_b, xn, kDim, n, si), "indexer norm"));
        FP4_TRY(cu(linear(d.idx_q, xn, kDim, fidx_ + kIdxQ, kIdxLd, n, si), "indexer query product"));
    }
    if (fork_) {
        FP4_TRY(cu(cudaEventRecord(ev_join_, s2_), "join"));
        FP4_TRY(cu(cudaStreamWaitEvent(s, ev_join_), "join"));
    }
    mark("dsa indexer products");
    const size_t region = static_cast<size_t>(layer) * static_cast<size_t>(o_.slots) * static_cast<size_t>(o_.max_context);
    dsa::Layer L{};
    L.in = dsa::Fmt::f32;
    L.k_norm_w = d.idx_kn_w, L.k_norm_b = d.idx_kn_b;
    L.kv_fmt = kv_fmt_of(o_);
    L.kv = kv_ + region * dsa::kv_row_bytes(L.kv_fmt);
    L.ikc = ikc_ + region * dsa::kIdxRow;
    L.iks = iks_ + region;
    L.sc = sc_;
    const int piece = decode ? std::min(dsa::kSplitRows, dsa_piece_) : dsa_piece_;
    for (int r0 = 0; r0 < n; r0 += piece) {
        const int m = std::min(piece, n - r0);
        const float* q = fproj_ + static_cast<size_t>(r0) * kDsaIn;
        const float* ix = fidx_ + static_cast<size_t>(r0) * kIdxLd;
        L.q = q, L.ld_q = kDsaIn;
        L.k = q + kHeads * kHeadDim, L.ld_k = kDsaIn;
        L.v = q + kHeads * kHeadDim + kHeadDim, L.ld_v = kDsaIn;
        L.ik = ix, L.ld_ik = kIdxLd;
        L.iw = ix + kIdxW, L.ld_iw = kIdxLd;
        L.iq = ix + kIdxQ, L.ld_iq = kIdxLd;
        L.out16 = bmid_ + static_cast<size_t>(r0) * kHeads * kHeadDim, L.ld_out16 = kHeads * kHeadDim;
        if (decode) FP4_TRY(cu(dsa::decode(L, rows + r0, m, o_.max_context, s), "attention"));
        else FP4_TRY(cu(dsa::prompt(L, rows + r0, m, o_.max_context, s), "attention"));
    }
    mark("dsa attention");
    return {};
}

// ------------------------------------------------------------------------------------------------ MTP head

// 07 section 4: e = RMSNorm(embedding), hn = RMSNorm(h), x = mtp_linear [e ; hn]; attention on RMSNorm(x) with the
// head's own cache; res = att + x; u = routed(RMSNorm(x)) + shared(RMSNorm(res)); out = RMSNorm(u + res); logits =
// the trunk's head on out. BF16 between the steps, as the trunk.
Result<void> Forward::mtp_pass(int n, bool decode, const uint16_t* c2, bool head, bool need_q) {
    const Weights& W = *w_;
    const MtpW& M = W.mtp;
    cudaStream_t s = s_;
    k::NormRows e{};
    e.c = W.embed, e.ldc = kDim, e.c_rows = mids_, e.w1 = M.norm_e, e.o1 = mcat_, e.ld1 = 2 * kDim;
    FP4_TRY(cu(k::norm_rows(e, n, s), "MTP embedding norm"));
    k::NormRows h{};
    h.c = mh_, h.ldc = kDim, h.c_rows = mhsrc_, h.c2 = c2, h.w1 = M.norm_h, h.o1 = mcat_ + kDim, h.ld1 = 2 * kDim;
    FP4_TRY(cu(k::norm_rows(h, n, s), "MTP hidden norm"));
    FP4_TRY(cu(linear(M.proj, mcat_, 2 * kDim, fout_, kDim, n, s), "MTP input product"));
    k::NormRows x{};
    x.a = fout_, x.lda = kDim, x.sum = mx_, x.lds = kDim, x.w1 = M.attn_norm, x.o1 = ma_, x.ld1 = kDim, x.w2 = M.short_norm, x.o2 = mr_,
    x.ld2 = kDim;
    FP4_TRY(cu(k::norm_rows(x, n, s), "MTP block input norms"));
    FP4_TRY(attend(M.attn, kDsaLayers, n, decode, ma_, mf_, mrow_, need_q));   // mf_ is written only after it
    FP4_TRY(cu(linear(M.attn.wo, bmid_, kHeads * kHeadDim, fout_, kDim, n, s), "MTP attention wo"));
    k::NormRows r{};
    r.a = fout_, r.lda = kDim, r.c = mx_, r.ldc = kDim, r.sum = mres_, r.lds = kDim, r.w1 = M.ffn_norm, r.o1 = mf_, r.ld1 = kDim;
    FP4_TRY(cu(k::norm_rows(r, n, s), "MTP residual"));
    if (decode) FP4_TRY(routed_decode(-1, M.moe, n, 0, mr_, froute_));
    else FP4_TRY(routed(-1, M.moe, n, 0, mr_, froute_));
    FP4_TRY(cu(linear(M.moe.sh_w1, mf_, kDim, fproj_, kExpertHidden, n, s), "MTP shared w1"));
    FP4_TRY(cu(k::sqrelu(fproj_, kExpertHidden, n, kExpertHidden, bmid_, kExpertHidden, M.moe.sh_w2.is4(), s), "MTP shared act"));
    FP4_TRY(cu(linear(M.moe.sh_w2, bmid_, kExpertHidden, fsh_, kDim, n, s, M.moe.sh_w2.is4()), "MTP shared w2"));
    k::NormRows o{};
    o.a = froute_, o.lda = kDim, o.b = fsh_, o.ldb = kDim, o.c = mres_, o.ldc = kDim, o.w1 = M.out_norm, o.o1 = mout_, o.ld1 = kDim;
    FP4_TRY(cu(k::norm_rows(o, n, s), "MTP output norm"));
    if (!head) return {};
    if (!hot_ids_.empty()) {   // argmax over the hot ids: an index into hot_ids_ (draft() maps it)
        const int H = static_cast<int>(hot_ids_.size());
        FP4_TRY(cu(linear(hot_, mout_, kDim, logits_, H, n, s), "MTP hot head"));
        FP4_TRY(cu(k::argmax(logits_, H, n, H, amax_, s), "MTP argmax"));
        return {};
    }
    if (hx16_ && n <= drows_) {   // head_screen: the screen's argmax (a draft only changes the speed; the K8 head is in host memory)
        FP4_TRY(cu(k::screen_prep(mout_, n, hx16_, hxn_, hcount_, s), "MTP head screen rows"));
        FP4_TRY(cu(kern::prod_rows(W.screen.m, kern::XFmt::x16, hx16_, kDim, logits_, kVocab, n, nullptr, s), "MTP head screen"));
    } else {
        FP4_TRY(cu(linear(W.head, mout_, kDim, logits_, kVocab, n, s), "MTP head"));
    }
    FP4_TRY(cu(k::argmax(logits_, kVocab, n, kVocab, amax_, s), "MTP argmax"));
    return {};
}

Result<void> Forward::mtp_pend(int slot, int xrow, int n, const int32_t* toks) {
    const size_t si = static_cast<size_t>(slot), base = si * static_cast<size_t>(wmax_);
    if (n > wmax_) return fail("slot {}: {} MTP rows to keep, more than {}", slot, n, wmax_);
    if (pend_[si] + n > wmax_) {
        // steps without draft() between them: the pending rows' tokens are all known now, so through the head first
        const int q = pend_[si];
        for (int k = 0; k < q; ++k) {
            mhsrc_[k] = static_cast<int32_t>(base) + k;
            mids_[k] = k + 1 < q ? ptok_[base + static_cast<size_t>(k)] : toks[0];
            mrow(k, slot, mpos_[si] + k);
        }
        FP4_TRY(mtp_pass(q, false, mout_, false, mpos_[si] + q > kTopK));
        FP4_TRY(cu(cudaStreamSynchronize(s_), "MTP flush"));
        mpos_[si] += q;
        pend_[si] = 0;
    }
    const int p = pend_[si];
    if (p > 0) ptok_[base + static_cast<size_t>(p - 1)] = toks[0];
    for (int j = 0; j + 1 < n; ++j) ptok_[base + static_cast<size_t>(p + j)] = toks[j + 1];
    FP4_TRY(cu(cudaMemcpyAsync(mh_ + (base + static_cast<size_t>(p)) * kDim, xa_ + static_cast<size_t>(xrow) * kDim,
                               static_cast<size_t>(n) * kDim * 2, cudaMemcpyDeviceToDevice, s_),
               "MTP pending rows"));
    pend_[si] = p + n;
    return {};
}

Result<void> Forward::mtp_chunk(int slot, int n, const int32_t* ids) {
    const size_t si = static_cast<size_t>(slot), base = si * static_cast<size_t>(wmax_);
    const int p = pend_[si], total = p + n - 1;
    for (int k0 = 0; k0 < total; k0 += rows_) {
        const int m = std::min(rows_, total - k0);
        for (int r = 0; r < m; ++r) {
            const int k = k0 + r;
            if (k < p) {
                mhsrc_[r] = static_cast<int32_t>(base) + k;
                mids_[r] = k + 1 < p ? ptok_[base + static_cast<size_t>(k)] : ids[0];
            } else {
                mhsrc_[r] = -1 - (k - p);
                mids_[r] = ids[k - p + 1];
            }
            mrow(r, slot, mpos_[si] + k);
        }
        FP4_TRY(mtp_pass(m, false, xa_, false, mpos_[si] + k0 + m > kTopK));
        FP4_TRY(cu(cudaStreamSynchronize(s_), "MTP chunk"));   // the tables are rewritten for the next piece
    }
    mpos_[si] += total;
    pend_[si] = 0;
    return mtp_pend(slot, n - 1, 1, ids + (n - 1));
}

Result<void> Forward::draft(std::span<const int> slots, std::span<const int32_t> next, int depth, std::span<int32_t> out) {
    const int ns = static_cast<int>(slots.size());
    if (o_.mtp <= 0) return fail("draft() needs the mtp option");
    if (ns < 1 || ns > o_.slots || next.size() != slots.size() || depth < 0 || depth > o_.mtp || out.size() < static_cast<size_t>(ns * depth))
        return fail("draft of depth {} for {} slots ({} next, room for {}; mtp {})", depth, ns, next.size(), out.size(), o_.mtp);
    // the head's argmax as a token (mtp_hot: an index into the hot ids)
    auto token = [&](int32_t a) { return hot_ids_.empty() ? a : hot_ids_[static_cast<size_t>(a)]; };
    // the head's pass in decode form, one graph per row count
    graph_form();
    auto run = [&](int n, bool head) -> Result<void> {
        if (graphs) {
            cudaGraphExec_t& g = mgraphs_[static_cast<size_t>(n) * 2 + (head ? 1 : 0)];
            if (!g) {
                const auto t0 = std::chrono::steady_clock::now();
                FP4_TRY(cu(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "MTP graph capture"));
                const Result<void> r = mtp_pass(n, true, mout_, head);
                cudaGraph_t cg = nullptr;
                const cudaError_t e = cudaStreamEndCapture(s_, &cg);
                if (!r) {
                    if (cg) cudaGraphDestroy(cg);
                    return r;
                }
                FP4_TRY(cu(e, "MTP graph capture end"));
                const cudaError_t ei = cudaGraphInstantiate(&g, cg, 0);
                cudaGraphDestroy(cg);
                if (ei != cudaSuccess) g = nullptr;
                FP4_TRY(cu(ei, "MTP graph instantiate"));
                ++gstats_.captures;
                gstats_.capture_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            FP4_TRY(cu(cudaGraphLaunch(g, s_), "MTP graph"));
        } else {
            FP4_TRY(mtp_pass(n, true, mout_, head));
        }
        return cu(cudaStreamSynchronize(s_), "MTP pass");
    };
    // 1. Every slot's pending rows; the last one (position pos - 1, with the token not fed yet) gives draft 0.
    int n = 0;
    int last[32];
    for (int i = 0; i < ns; ++i) {
        const int sl = slots[static_cast<size_t>(i)];
        if (sl < 0 || sl >= o_.slots) return fail("slot {} of {}", sl, o_.slots);
        const size_t si = static_cast<size_t>(sl), base = si * static_cast<size_t>(wmax_);
        const int p = pend_[si];
        if (wrow_[si] >= 0) return fail("slot {}: accept() the windowed step first", sl);
        if (p < 1 || mpos_[si] + p != pos_[si]) return fail("slot {}: {} MTP rows pending at {} for position {}", sl, p, mpos_[si], pos_[si]);
        if (pos_[si] + depth - 1 > o_.max_context) return fail("slot {}: drafts past the context", sl);
        for (int j = 0; j < p; ++j, ++n) {
            mids_[n] = j + 1 < p ? ptok_[base + static_cast<size_t>(j)] : next[static_cast<size_t>(i)];
            mhsrc_[n] = static_cast<int32_t>(base) + j;
            mrow(n, sl, mpos_[si] + j);
        }
        last[i] = n - 1;
    }
    FP4_TRY(run(n, depth > 0));
    for (int i = 0; i < ns; ++i) {
        const size_t si = static_cast<size_t>(slots[static_cast<size_t>(i)]);
        mpos_[si] += pend_[si];
        pend_[si] = 0;
        if (depth > 0) out[static_cast<size_t>(i * depth)] = token(amax_[last[i]]);
    }
    // 2. Deeper drafts: the head on its own output and the drafted token, one row per slot (cache entries at pos ..,
    // overwritten from the trunk's rows once accepted).
    for (int k = 1; k < depth; ++k) {
        for (int i = 0; i < ns; ++i) {
            const int sl = slots[static_cast<size_t>(i)];
            mids_[i] = out[static_cast<size_t>(i * depth + k - 1)];
            mhsrc_[i] = -1 - last[i];
            mrow(i, sl, mpos_[static_cast<size_t>(sl)] + k - 1);
            last[i] = i;
        }
        FP4_TRY(run(ns, true));
        for (int i = 0; i < ns; ++i) out[static_cast<size_t>(i * depth + k)] = token(amax_[i]);
    }
    return {};
}

}  // namespace fp4::nano
