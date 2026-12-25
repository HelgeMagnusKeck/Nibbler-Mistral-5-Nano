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
#include "src/nano/profile.h"
#include "src/nano/vq_moe.h"
#include "src/nano/mx8ref.h"
#include "src/text/tokenizer.h"

namespace fp4::nano {

namespace {

constexpr size_t kAlign = 256;
constexpr size_t align_up(size_t x) { return (x + kAlign - 1) & ~(kAlign - 1); }

// fidx_ row: indexer key product [0, 128), head weights [128, 128 + kIdxHeads), queries [256, 256 + 128 kIdxHeads)
// (Nano 768, Flash 1,280 floats).
constexpr int kIdxW = 128, kIdxQ = 256;
constexpr int kIdxLd = kIdxQ + kIdxHeads * kIdxDim;
static_assert(kIdxW + kIdxHeads <= kIdxQ);
constexpr size_t kScoreBudget = size_t{256} << 20;   // kern/dsa prompt scores [rows][context] f32: rows per launch

struct Sizes {
    size_t R, x, fproj, bmid, f3072, fz, wts, flat, lat16, fh, a16, fy, rn, logits, gdp, tab;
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
    size_t da16 = 0;                                 // decode's expert rows when the work region has no room (create())
    size_t endx = 0, endh = 0;                       // keep_end: the kept GDP input rows, the kept head input rows
    int piece = 64;                                  // rows per kern/dsa prompt launch
    size_t total() const {
        return align_up(R) + 3 * align_up(x) + align_up(work) + 2 * align_up(f3072) + align_up(fz) + align_up(wts) +
               align_up(flat) + align_up(lat16) + align_up(fh) + align_up(fy) + align_up(rn) + align_up(logits) +
               align_up(gdp) + align_up(tab) + align_up(kv) + align_up(ikc) + align_up(iks) + align_up(fidx) + align_up(dsc) + align_up(mh) +
               3 * align_up(m3072) + align_up(hot) + align_up(hot_ids) + align_up(snap) + align_up(pids) + align_up(grp) +
               align_up(q8) + align_up(xs8) + align_up(a4q) + align_up(a4u) + hs + align_up(gsave) + align_up(parts) +
               3 * align_up(shd) + align_up(da16) + align_up(endx) + align_up(endh);
    }
};

// head_screen's device work memory for D decode rows and batches of C ids: f16 rows, X, seeds (and their first pass),
// their gathered K8 rows (codes, scales) and exact values, survivors' lists (screen_cap entries per row), counts, the
// rescoring's gathered rows and values.
int screen_cap(int C) { return std::min(kVocab, 4 * C); }
struct ScreenParts {
    size_t x16, xn, seeds, seedc, sw, ss, seedz, list, count, gw, gs, z, xr, hist, cut;
    size_t total() const {
        return align_up(x16) + align_up(xn) + align_up(seeds) + align_up(seedc) + align_up(sw) + align_up(ss) + align_up(seedz) +
               align_up(list) + align_up(count) + align_up(gw) + align_up(gs) + align_up(z) + align_up(xr) + align_up(hist) + align_up(cut);
    }
};
ScreenParts screen_parts(size_t D, size_t C) {
    const size_t SR = D * kScreenSeedRows, L = static_cast<size_t>(screen_cap(static_cast<int>(C)));
    return {D * kDim * 2, D * 4, SR * 4, k::screen_seed_scratch(static_cast<int>(D)), SR * kDim, SR * 4, D * SR * 4, D * L * 4, D * 4,
            C * kDim, C * 4, C * 4, D * (kDim / 2 + kReducedPad) * 4, D * kReducedBins * 4, D * 4};
}

// prompt_a8: the widest input quantized by kern/prod's pass (DSA wo, the shared w2 without fusion); the w2 rows of
// act_lin (up to 12,288) go to bmid_. Group scales for the widest row of any of them.
constexpr int kA8Ld = 4096;
// prompt_moe4: x's A4 rows and units fit lat16_'s f16 rows, h's A4 rows a16_'s
static_assert(k::kA4X + 4 <= kLatent * 2 && k::kA4H <= kExpertHidden * 2);
// prompt_t4x2: the widest input of lin()'s NVFP4 products (DSA wo, shared w2 rows outside act_lin); a w2's A4 rows
// (dense, shared) go to bmid_'s bf16 rows
constexpr int kA4In = std::max({kDim, kGdpGate, kHeads * kHeadDim, kExpertHidden}), kA4Ld = (kern::a4_row_bytes(kA4In) + 15) & ~15;
static_assert(kern::a4_row_bytes(kDenseHidden) <= kDenseHidden * 2 && kern::a4_row_bytes(kExpertHidden) <= kExpertHidden * 2);

int attn_layers(const ForwardOptions& o) { return kDsaLayers + (o.mtp > 0 ? 1 : 0); }

dsa::KvFmt kv_fmt_of(const ForwardOptions& o) { return o.kv8 ? dsa::KvFmt::fp8 : dsa::KvFmt::bf16; }

int hot_of(const ForwardOptions& o) { return o.mtp > 0 && o.mtp_hot > 0 ? std::min(kVocab, (o.mtp_hot + 15) / 16 * 16) : 0; }

// tests/nano/hot_out.py: the control ids, then ids ranked by count in the model's own answers, then
// tests/nano/hot_vocab.py's ranking (this repo's public text)
constexpr int32_t kHotVocab[] = {
#if FP4_FLASH && __has_include("src/nano/hot_vocab_flash.inc")   // a list of one's own; the two models share the tokenizer
#include "src/nano/hot_vocab_flash.inc"
#else
#include "src/nano/hot_vocab.inc"
#endif
};

int banks_of(const ForwardOptions& o) { return o.mtp + 1; }
int wmax_of(const ForwardOptions& o) { return std::max(o.mtp, o.copy) + 1; }
int drows_of(const ForwardOptions& o) {
    const int all = o.slots * wmax_of(o);
    return o.step_rows > 0 ? std::clamp(o.step_rows, std::max(o.slots, wmax_of(o)), all) : all;
}
int rows_of(const ForwardOptions& o) { return std::max(o.max_chunk, drows_of(o)); }
// fproj_'s widest row (f32): a decode step's rows use the region's first drows of them
constexpr size_t kProjRow = static_cast<size_t>(std::max({kGdpIn, kDenseHidden, kDsaIn, kExpertHidden})) * 4;
size_t da16_bytes(const ForwardOptions& o) { return static_cast<size_t>(drows_of(o)) * kExpertsPerToken * kExpertHidden * 2; }
// decode's expert rows fit between fproj_'s first drows rows and bmid_
bool da16_in_work(const ForwardOptions& o) {
    return align_up(static_cast<size_t>(drows_of(o)) * kProjRow) + align_up(da16_bytes(o)) <= align_up(static_cast<size_t>(rows_of(o)) * kProjRow);
}

// Lever 57b: while a prompt chunk's routed branch runs its experts beside the mixer's tail (forward.h prompt_side),
// fproj_ holds only the shared expert's w1 rows [rows][4096] f32; the expert rows (A4, [rows x 10][kA4H]) and latent
// up's int8 rows ([rows][768], scales [rows][24]) go behind them, inside fproj_'s rows (the alignments add less than
// 3 kAlign bytes in all).
size_t pside_hq(int rows) { return align_up(static_cast<size_t>(rows) * kExpertHidden * 4); }
size_t pside_uq(int rows) { return pside_hq(rows) + align_up(static_cast<size_t>(rows) * kExpertsPerToken * k::kA4H); }
size_t pside_uxs(int rows) { return pside_uq(rows) + align_up(static_cast<size_t>(rows) * kLatent); }
static_assert(static_cast<size_t>(kExpertHidden * 4 + kExpertsPerToken * k::kA4H + kLatent + kLatent / 32 * 4) + 3 * kAlign <= kProjRow);

Sizes sizes(const ForwardOptions& o) {
    const size_t C = static_cast<size_t>(rows_of(o)), P = C * kExpertsPerToken, S = static_cast<size_t>(o.slots);
    const size_t B = static_cast<size_t>(banks_of(o)), D = static_cast<size_t>(drows_of(o)), P1 = static_cast<size_t>(wmax_of(o));
    Sizes z;
    z.R = C * kStreams * kDim * 2;
    z.x = C * kDim * 2;
    z.fproj = C * kProjRow;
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
    // kv_pool: the caches lie in the pool's own memory, not in the arena
    const size_t rows_kv = o.kv_pool ? 0 : static_cast<size_t>(attn_layers(o)) * S * static_cast<size_t>(o.max_context);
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
    z.tab = (D * kExpertsPerToken + std::max<size_t>(32, D) * kExpertsPerToken + 16) * 4;   // + route_group's ticket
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
    // copy windows' GDP inputs, or the lazy commit's staged rows (gdp_lazy; kern/gdp's rows fit kGdpIn's)
    static_assert(kGdpIn >= gdp::kStageRow && kGdpIn * 2 % 16 == 0);
    if (wmax_of(o) > 1) z.gsave = static_cast<size_t>(kGdpLayers) * D * kGdpIn * 2;
    z.shd = D * kExpertHidden * 4;   // the largest of its three buffers (f16 x rows, f32 w1 rows, f16 w2 rows)
    z.da16 = da16_in_work(o) ? 0 : da16_bytes(o);
    if (o.keep_end) {
        z.endx = S * kGdpLayers * Forward::kEndRows * kGdpIn * 2;
        z.endh = S * kDim * 2;
    }
    return z;
}

// Rows r0 .. r0 + rows - 1 of a block linear as a matrix of their own (the k | v rows of a fused DSA input), with the
// whole matrix's K-plan (chains): every output keeps the bits it has in the whole product, as the MTP hot head rows
// gathered with the head's K-plan do. Each format stores whole 16-row tiles one after the other (K8 and NVFP4 fragment
// order, BF16 row-major), so the view is an offset. false: rows not on tile borders.
bool row_view(const Linear& m, int r0, int rows, Linear& out) {
    if (r0 % 16 || rows % 16 || r0 < 0 || rows < 16 || r0 + rows > m.rows()) return false;
    out = m;
    const size_t R0 = static_cast<size_t>(r0);
    if (m.is8()) {
        out.k8.M = rows, out.k8.w = m.k8.w + R0 * static_cast<size_t>(m.k8.K), out.k8.scale = m.k8.scale + R0;
    } else if (m.is4()) {
        const size_t K = static_cast<size_t>(m.bf.K);
        out.bf.M = rows;
        out.bf.w = static_cast<const uint8_t*>(m.bf.w) + R0 * K / 2;
        out.bf.s = static_cast<const uint8_t*>(m.bf.s) + R0 * K / 16;
    } else {
        out.bf.M = rows, out.bf.w = static_cast<const uint16_t*>(m.bf.w) + R0 * static_cast<size_t>(m.bf.K);
    }
    return true;
}

k::Read3 r3(const ReadW& r) { return {r.a[0], r.a[1], r.a[2], r.norm}; }
k::Write3 w3(const WriteW& w) { return {w.g[0], w.g[1], w.g[2], w.k[0], w.k[1], w.k[2]}; }

// NIBBLER_NANO_PROF=<file>: the GPU time of every step of the prompt chunks (an event after every checked launch: the
// time since the previous one goes to this one's label), totals by label written to the file after every chunk. For
// measurements only: the events cost a little. Off: one test per check. NIBBLER_NANO_PROF_MIN=<rows>: chunks of fewer
// rows are left out of the totals (per-call means of full chunks only). NIBBLER_NANO_PROF_SKIP=<k>: the first k chunks
// that count are left out too (a process's cold start: clocks, first launches). NIBBLER_NANO_PROF_ROWS=1: totals per
// chunk size (labels "<rows> <label>"), so chunks of two sizes in one process give each label's fixed and per-row part.
struct Prof {
    std::string path;
    std::vector<cudaEvent_t> ev;
    std::vector<const char*> lab;
    std::vector<char> mtp;
    int k = 0;
    bool on = false, in_mtp = false;
    int chunks = 0;
    int min_rows = 0;
    int skip = 0;
    bool by_rows = false;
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

// NIBBLER_NANO_PROF: a prompt launch of kern/dsa records its own marks from the profile's events, so its parts get
// labels of their own (the marks break PDL overlap between its kernels: profiles only). The marks dsa::prompt records:
// append, then with selection (ctx_cap > 2,048) pass 1 + threshold, pass 2, cuts + further passes, then attend (and
// the merge when split). Launches on sc_ (the score budget's pieces: short passes, or Forward::dsa_big false) are
// labelled apart from those on psc_, so one process can time both forms.
dsa::Marks* prof_dsa_marks(dsa::Marks& m) {
    Prof* p = g_prof;
    if (!p || !p->on || p->k + 6 > static_cast<int>(p->ev.size())) return nullptr;
    m.n = 6;
    for (int i = 0; i < 6; ++i) m.ev[i] = p->ev[static_cast<size_t>(p->k + i)];
    return &m;
}
void prof_dsa_done(bool select, bool split, bool small, bool a4) {
    Prof* p = g_prof;
    static const char* const big[6] = {"dsa append", "dsa pass 1 + threshold", "dsa pass 2", "dsa cuts + further passes",
                                       "dsa attend", "dsa merge"};
    static const char* const sml[6] = {"dsa append (sc_)", "dsa pass 1 + threshold (sc_)", "dsa pass 2 (sc_)",
                                       "dsa cuts + further passes (sc_)", "dsa attend (sc_)", "dsa merge (sc_)"};
    const char* const* t = small ? sml : big;
    const char* lab[6];
    int n = 0;
    lab[n++] = t[0];
    if (select) lab[n++] = t[1], lab[n++] = t[2], lab[n++] = t[3];
    lab[n++] = !a4 ? t[4] : small ? "dsa attend (sc_, + A4 rows)" : "dsa attend (+ A4 rows)";   // lever 47's form apart
    if (split) lab[n++] = t[5];
    for (int i = 0; i < n; ++i) {
        p->lab[static_cast<size_t>(p->k)] = lab[i];
        p->mtp[static_cast<size_t>(p->k)] = p->in_mtp ? 1 : 0;
        ++p->k;
    }
}

}  // namespace

size_t Forward::device_bytes(const ForwardOptions& o) { return sizes(o).total() + 65 * kAlign; }

size_t Forward::snapshot_bytes(const ForwardOptions& o) {
    return align_up(static_cast<size_t>(kGdpLayers) * gdp::kStateBytes + (o.mtp > 0 ? static_cast<size_t>(kDim) * 2 : 0));
}

size_t Forward::cache_bytes_per_token(const ForwardOptions& o) {
    return static_cast<size_t>(attn_layers(o)) * (dsa::kv_row_bytes(kv_fmt_of(o)) + dsa::kIdxRow + 4);
}

KvPool::Layout Forward::kv_layout(const ForwardOptions& o) {
    KvPool::Layout L;
    L.row_bytes = {dsa::kv_row_bytes(kv_fmt_of(o)), dsa::kIdxRow, 4};
    L.layers = attn_layers(o);
    L.slots = o.slots;
    L.context = o.max_context;
    return L;
}

Result<std::unique_ptr<Forward>> Forward::create(const Weights& w, gpu::Arena& arena, const ForwardOptions& o, cudaStream_t s) {
    if (o.max_chunk < 1 || o.max_logit_rows < 1 || o.max_context < 1 || o.max_context > (1 << 21) || o.slots < 1 || o.slots > 32 ||
        o.mtp < 0 || o.mtp > kMaxMtp || o.mtp_hot < 0 || o.mtp_hot > kVocab || o.snapshots < 0 || o.snapshots > 8 || o.prompt_a8 < 0 ||
        o.prompt_a8 > 2 || o.copy < 0 || o.copy > 127 || o.step_rows < 0)
        return fail("forward options: chunk {}, logit rows {}, context {} (1 .. 2^21), slots {} (1..32), mtp {} (0..{}), mtp_hot {} (0 .. {}), "
                    "snapshots {} (0..8), prompt_a8 {} (0..2), copy {} (0..127), step rows {}",
                    o.max_chunk, o.max_logit_rows, o.max_context, o.slots, o.mtp, kMaxMtp, o.mtp_hot, kVocab, o.snapshots, o.prompt_a8, o.copy,
                    o.step_rows);
    if (o.mtp > 0 && !w.has_mtp()) return fail("MTP drafts need the weights loaded with the MTP head (PlanOptions::mtp)");
    if (o.head_screen < 0 || o.head_screen > kVocab || (o.head_screen > 0 && !w.has_screen()))
        return fail("head_screen {}: 0 .. {}, and the weights loaded with the head screen (PlanOptions::head_screen)", o.head_screen, kVocab);
    if (o.moe_sparse != w.w2_units() || (o.moe_sparse && o.moe_host))
        return fail("moe_sparse needs the weights loaded with it (PlanOptions::moe_sparse) and not moe_host");
    // Flash's experts are hVQ (vq_moe.h): the NVFP4 expert forms have no counterpart
    if (o.prompt_moe8 && !profile::kFlash) return fail("prompt_moe8 is for hVQ experts (Flash)");
    if (profile::kFlash && (o.moe_host || o.moe_sparse || o.prompt_moe4))
        return fail("Flash runs its hVQ experts without moe_host, moe_sparse and prompt_moe4");
    if (profile::kFlash && o.prompt_a8) return fail("prompt_a8 is for Nano (kern/prod's int8 pass does not take Flash's widths)");
    // ref_mx8 rounds the experts' inputs in routed()'s plain path only
    if (w.ref_mx8() && (o.prompt_a8 || o.prompt_moe4 || o.prompt_t4x2 || o.moe_sparse || o.moe_host))
        return fail("ref_mx8 (a reference stage) runs without prompt_a8, prompt_moe4, prompt_t4x2, moe_sparse and moe_host");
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
        if (const char* sk = std::getenv("NIBBLER_NANO_PROF_SKIP")) prof.skip = std::atoi(sk);
        if (const char* br = std::getenv("NIBBLER_NANO_PROF_ROWS")) prof.by_rows = *br == '1';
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
    if (const char* v = std::getenv("NIBBLER_NANO_W1DEFER"); v && *v == '0') f->w1defer = false;
    if (const char* v = std::getenv("NIBBLER_NANO_QFUSE"); v && *v == '0') f->qfuse = false;
    if (const char* v = std::getenv("NIBBLER_NANO_QCORE4"); v && *v == '0') f->qcore4 = false;
    if (const char* v = std::getenv("NIBBLER_NANO_DEAD_END"); v && *v == '0') f->dead_end = false;
    if (const char* v = std::getenv("NIBBLER_NANO_GDP_LAZY"); v && *v == '0') f->gdp_lazy = false;
    const size_t S = static_cast<size_t>(o.slots), D = static_cast<size_t>(f->drows_);
    f->pos_.assign(S, 0);
    f->bank_.assign(S, 0);
    f->wrow_.assign(S, -1);
    f->wwin_.assign(S, 0);
    f->wbank_.assign(S, 0);
    f->gpend_.assign(S, 0);
    f->wlazy_.assign(S, 0);
    f->srows_ = f->drows_ / o.slots;
    f->mpos_.assign(S, 0);
    f->pend_.assign(S, 0);
    f->ptok_.assign(S * static_cast<size_t>(f->wmax_), 0);
    f->o_.head_screen = (o.head_screen + 15) / 16 * 16;
    f->margin_.assign(S, -1.f);
    f->mgraphs_.assign((D + 1) * (static_cast<size_t>(o.slots) + 2), nullptr);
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
    FP4_DEV(xa_, uint16_t*, z.x, "forward: reads");
    FP4_DEV(xs_, uint16_t*, z.x, "forward: reads");
    FP4_DEV(xf_, uint16_t*, z.x, "forward: reads");
    // Work memory that scales with the chunk, shared by buffers never live at the same time (one stream, in order):
    // the input products fproj_ (bmid_ behind them) belong to a mixer or an FFN's dense / shared half; the routed
    // experts' hidden a16_ lives only inside routed() of a prompt chunk, after the shared half (whose output then waits
    // in fout_), and inside moe_mk's block; beside the mixer's tail (lever 57b, prompt_side) a prompt chunk's expert rows
    // sit behind the shared expert's w1 rows instead (pside_hq); a decode step's (da16_) lives beside its mixer (lever 57), so it sits
    // behind fproj_'s first drows rows, the most a decode step's products write; the MTP head's [e ; hn] rows (mcat_) live only up to its input product, its x (mx_, behind the attention
    // input product's rows) up to its residual norm, before its routed experts. The shared half's output goes to fout_,
    // which the mixer's write (the MTP head: its residual norm) has read by then. About 145 KB less per chunk row.
    {
        void* wk = nullptr;
        FP4_DEV_RAW(wk, z.work, "forward: products and expert rows");
        auto* b = static_cast<uint8_t*>(wk);
        f->fproj_ = reinterpret_cast<float*>(b);
        f->bmid_ = reinterpret_cast<uint16_t*>(b + align_up(z.fproj));
        f->a16_ = reinterpret_cast<uint16_t*>(b);
        // a decode step's products use fproj_'s first drows rows only, so its expert rows may follow them (lever 57)
        if (z.da16 == 0) f->da16_ = reinterpret_cast<uint16_t*>(b + align_up(static_cast<size_t>(f->drows_) * kProjRow));
        if (o.mtp > 0) {
            f->mcat_ = reinterpret_cast<uint16_t*>(b);
            f->mx_ = reinterpret_cast<uint16_t*>(b + align_up(static_cast<size_t>(f->rows_) * kDsaIn * 4));
        }
        // Lever 26: while an attention layer of a prompt pass runs, fproj_ holds only its q | k | v rows (and the MTP
        // head's x behind them): the rest of its region, sized for the GDP input product, is dead (written again only
        // after the layer's wo). kern/dsa's prompt launches take their scratch there (carve_prompt: it need not start
        // zeroed), as many rows as fit, so a chunk goes in a few launches instead of the score budget's (512 rows at a
        // 128K context: 16 launches, each with its pass 1, six selection rounds and tails). No memory of its own.
        const size_t used = align_up(static_cast<size_t>(f->rows_) * kDsaIn * 4) + align_up(z.m3072);
        const size_t room = align_up(z.fproj) > used ? align_up(z.fproj) - used : 0;
        int pr = std::min(f->rows_, static_cast<int>(room / std::max<size_t>(1, dsa::prompt_scratch_bytes(1, o.max_context))));
        pr = pr / 32 * 32;
        while (pr > 0 && dsa::prompt_scratch_bytes(pr, o.max_context) > room) pr -= 32;
        if (pr > z.piece) {
            f->psc_ = dsa::carve_prompt(b + used, pr, o.max_context);
            f->dsa_ppiece_ = pr;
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
    if (z.da16 > 0) FP4_DEV(da16_, uint16_t*, z.da16, "forward: decode expert rows");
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
        FP4_TRY(cu(cudaStreamCreateWithFlags(&f->s3_, cudaStreamNonBlocking), "forward: routed branch stream"));
        FP4_TRY(cu(cudaEventCreateWithFlags(&f->ev_sfork_, cudaEventDisableTiming), "forward: routed fork event"));
        FP4_TRY(cu(cudaEventCreateWithFlags(&f->ev_sjoin_, cudaEventDisableTiming), "forward: routed join event"));
        FP4_TRY(cu(cudaEventCreateWithFlags(&f->ev_smix_, cudaEventDisableTiming), "forward: mixer core event"));
    }
    if (const char* e = std::getenv("NIBBLER_NANO_SIDE"); e && e[0] == '0') f->routed_side = false;   // A B runs of one binary
    if (const char* e = std::getenv("NIBBLER_NANO_PSIDE"); e && e[0] == '0') f->prompt_side = false;
    // lever 57: an NVFP4 router or latent matrix would round its rows into the f16 scratch the mixer's NVFP4 products use
    f->side_ok_ = true;
    for (const MoeW& mw : w.moe) f->side_ok_ = f->side_ok_ && !mw.gate.is4() && !mw.down.is4() && !mw.up.is4();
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
    if (o.kv_pool) {
        auto pool = KvPool::create(kv_layout(o), o.kv_pool_bytes / KvPool::kChunk, s);
        if (!pool) return std::unexpected(pool.error());
        f->pool_ = std::move(*pool);
        f->kv_ = f->pool_->base(0);
        f->ikc_ = f->pool_->base(1);
        f->iks_ = reinterpret_cast<float*>(f->pool_->base(2));
    } else {
        FP4_DEV(kv_, uint8_t*, z.kv, "forward: KV cache");
        FP4_DEV(ikc_, uint8_t*, z.ikc, "forward: indexer key cache");
        FP4_DEV(iks_, float*, z.iks, "forward: indexer key cache");
    }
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
    if (z.gsave > 0) FP4_DEV(gsave_, uint16_t*, z.gsave, "forward: GDP rows of windows (copy, lazy commit)");
    if (z.snap > 0) FP4_DEV(snap_, uint8_t*, z.snap, "forward: conversation cache snapshots");
    f->snap_pos_.assign(S * static_cast<size_t>(o.snapshots), -1);
    f->snap_gen_.assign(S * static_cast<size_t>(o.snapshots), 0);
    if (o.keep_end) {
        FP4_DEV(endx_, uint16_t*, z.endx, "forward: kept end rows (exact repeats)");
        FP4_DEV(endh_, uint16_t*, z.endh, "forward: kept end rows (exact repeats)");
        f->end_at_.assign(S, -1);
        f->end_rows_.assign(S, -1);
    }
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
        f->hot_dids_ = static_cast<int32_t*>(hid);
        if (head.is8()) {
            auto* codes = static_cast<uint8_t*>(hw);
            auto* scale = reinterpret_cast<float*>(codes + static_cast<size_t>(H) * kDim);
            FP4_TRY(cu(k::gather_rows8(head.k8, rows, H, codes, scale, s), "hot head rows"));
            f->hot_.k8 = kern::K8Matrix{H, kDim, head.k8.chains, codes, scale};   // the head's K-plan: the same bits per row
            f->hot_w8_ = codes, f->hot_s8_ = scale;
            if (w.screen.reduced()) {
                const size_t at = align_up(static_cast<size_t>(H) * (kDim + 4));   // the BF16 rows' room holds both
                static_assert(kDim * 2 >= kDim + 4 + kDim / 2 * 9 / 16 + 256);
                FP4_TRY(cu(head_reduced_rows(w.screen, rows, H, static_cast<uint8_t*>(hw) + at, f->hotr_, s), "hot head screen rows"));
            }
        } else {
            FP4_TRY(cu(k::gather_rows16(static_cast<const uint16_t*>(head.bf.w), kDim, rows, H, static_cast<uint16_t*>(hw), s), "hot head rows"));
            f->hot_.bf = head.bf;
            f->hot_.bf.M = H;
            f->hot_.bf.w = hw;
            f->hot_w16_ = static_cast<uint16_t*>(hw);
        }
        FP4_TRY(cu(cudaStreamSynchronize(s), "hot head rows"));
        // the ring replaces the ranking's tail: its last ids are the rarest it holds (README "Ids the slots meet")
        int ring = o.mtp_hot_extra;
        if (const char* e = std::getenv("NIBBLER_NANO_HOT_EXTRA"); e && *e) ring = std::atoi(e);
        ring = std::clamp((ring + 15) / 16 * 16, 0, H / 2 / 16 * 16);
        if (f->hotr_.w) ring = 0;   // the reduced screen's rows (hotr_) are made here once: ids put in later would miss there
        f->hot_ring_n_ = ring;
        f->hot_ring0_ = f->hot_ring_at_ = H - ring;
        f->hot_in_ = std::move(in);
        f->hot_dirty_.assign(static_cast<size_t>(ring / 16), 0);
        f->hot_tail_.assign(f->hot_ids_.begin() + (H - ring), f->hot_ids_.end());
        if (ring > 0) {
            // the flush's source (4 KB at 1,024 rows): pinned, so that the copy is queued without waiting for the stream
#ifdef _WIN32
            auto pm = arena.mapped(static_cast<size_t>(ring) * 4, "forward: MTP hot ring ids");
            if (!pm) return std::unexpected(pm.error());
            f->hot_pin_ = static_cast<int32_t*>(pm->host);
#else
            auto pm = f->pinned(static_cast<size_t>(ring) * 4, "forward: MTP hot ring ids");
            if (!pm) return std::unexpected(pm.error());
            f->hot_pin_ = static_cast<int32_t*>(*pm);
#endif
            FP4_TRY(cu(cudaEventCreateWithFlags(&f->ev_hot_, cudaEventDisableTiming), "forward: hot ring event"));
        }
    }
    if (const char* e = std::getenv("NIBBLER_NANO_W2_TRIM"); e && *e) f->w2_trim = static_cast<float>(std::atof(e));
    if (const char* e = std::getenv("NIBBLER_NANO_DRAFT_ADAPTER"); e && *e && o.mtp > 0) FP4_TRY(f->load_adapter(e));
#undef FP4_DEV
#undef FP4_DEV_RAW
    f->dseq_ = f->drids_ + D * kExpertsPerToken;
    {
        std::vector<int32_t> seq(std::max<size_t>(32, D) * kExpertsPerToken);
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = static_cast<int32_t>(i);
        FP4_TRY(cu(cudaMemcpyAsync(f->dseq_, seq.data(), seq.size() * 4, cudaMemcpyHostToDevice, s), "decode tables"));
        f->rticket_ = f->dseq_ + seq.size();
        FP4_TRY(cu(cudaMemsetAsync(f->rticket_, 0, 16 * 4, s), "route ticket"));
        FP4_TRY(cu(cudaStreamSynchronize(s), "decode tables"));   // before seq goes
    }
    if (const char* v = std::getenv("NIBBLER_NANO_FUSE"); v && *v) f->fuse = std::atoi(v);   // A B runs of one binary
    f->graph_fuse_ = f->fuse;
    const size_t C = static_cast<size_t>(f->rows_);
    // gdp::Seq per piece of a prompt chunk's GDP cores (run_snap), per launch and slot for a packed chunk (run_packed)
    const size_t kSeqInts = 4 * (kSnapsInChunk + 1) * S;
    const size_t mapped = 4 * (C + C * kExpertsPerToken * 3 + kSeqInts + 2 * static_cast<size_t>(f->o_.max_logit_rows) + 4 * D + 5 * S + 6 * C + 12 * S) + 4096;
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
    f->amax_ = f->seq_ + kSeqInts;
    f->dpos_ = f->amax_ + f->o_.max_logit_rows;
    f->drow_ = reinterpret_cast<dsa::Row*>(f->dpos_ + D);
    f->dstate_ = f->dpos_ + 3 * D;
    f->wseq_ = f->dstate_ + S;
    f->wout_ = f->wseq_ + 4 * S;
    f->mids_ = f->wout_ + D;
    f->mhsrc_ = f->mids_ + C;
    f->mrow_ = reinterpret_cast<dsa::Row*>(f->mhsrc_ + C);
    f->prow_ = reinterpret_cast<dsa::Row*>(f->mhsrc_ + 3 * C);
    f->aprob_ = reinterpret_cast<float*>(f->mhsrc_ + 5 * C);
    f->wpend_ = reinterpret_cast<int32_t*>(f->aprob_ + f->o_.max_logit_rows);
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
        FP4_TRY(take(hp.xr, f->hxr_));
        FP4_TRY(take(hp.hist, f->hhist_));
        FP4_TRY(take(hp.cut, f->hcut_));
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
                 (kLatent / 64 / mw.w1_chains) % 4 == 0 && (kExpertHidden / 64 / mw.w2_chains) % 4 == 0 &&
                 !mw.ctab;   // experts_host: moe_mk addresses experts by slot only
        }
        f->mk_ok_ = ok && !profile::kFlash;   // moe_mk's block holds NVFP4 experts
        if (const char* v = std::getenv("NIBBLER_NANO_MK"); v && *v) f->mk = *v == '1';
    }
    // Whatever the start still has queued on the legacy stream (moe_mk_grid's NIBBLER_NANO_MK_SPIN symbol copy, and
    // any write added later) lands before the first pass or graph capture: the engine's streams do not wait for it
    FP4_TRY(cu(cudaDeviceSynchronize(), "start"));
    return f;
}

Forward::~Forward() {
    if (pool_) (void)cudaStreamSynchronize(s_);   // the pool's chunks are unmapped when it goes (after this body)
    if (mrows_) cudaFree(mrows_);
    for (auto& [key, g] : graphs_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : mgraphs_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaEvent_t e : evpool_) cudaEventDestroy(e);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (ev_hot_) cudaEventDestroy(ev_hot_);
    if (s2_) cudaStreamDestroy(s2_);
    if (ev_sfork_) cudaEventDestroy(ev_sfork_);
    if (ev_sjoin_) cudaEventDestroy(ev_sjoin_);
    if (ev_smix_) cudaEventDestroy(ev_smix_);
    if (s3_) cudaStreamDestroy(s3_);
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
    if (graph_grouped_ != moe_grouped) {
        drop_graphs();
        graph_grouped_ = moe_grouped;
        graph_fuse_ = fuse;
    } else if (graph_fuse_ != fuse) {   // the step graphs have fuse in their key; the MTP graphs do not
        for (cudaGraphExec_t& g : mgraphs_)
            if (g) cudaGraphExecDestroy(g), g = nullptr;
        graph_fuse_ = fuse;
    }
}

Result<bool> Forward::kv_grow(int slot, int positions) {
    if (slot < 0 || slot >= o_.slots) return fail("slot {} of {}", slot, o_.slots);
    if (!pool_) return positions <= o_.max_context;
    return pool_->grow(slot, std::min(positions, o_.max_context));
}

Result<void> Forward::kv_shrink(int slot, int positions) {
    if (slot < 0 || slot >= o_.slots) return fail("slot {} of {}", slot, o_.slots);
    if (!pool_ || positions >= pool_->extent(slot)) return {};
    if (positions < pos_[static_cast<size_t>(slot)]) return fail("slot {}: cache memory down to {} rows below its position {}", slot, positions, pos_[static_cast<size_t>(slot)]);
    // a prompt chunk's work may still run (only a chunk with logit rows ends in a sync); the forks join s_ before the
    // pass ends, but their streams are waited for too
    FP4_TRY(cu(cudaStreamSynchronize(s_), "KV pool: waiting before an unmap"));
    if (s2_) FP4_TRY(cu(cudaStreamSynchronize(s2_), "KV pool: waiting before an unmap"));
    if (s3_) FP4_TRY(cu(cudaStreamSynchronize(s3_), "KV pool: waiting before an unmap"));
    return pool_->shrink(slot, positions);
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
    pos_[i] = 0, bank_[i] = 0, wrow_[i] = -1, mpos_[i] = 0, pend_[i] = 0, gpend_[i] = 0;
    logit_rows_ = 0;
    return {};
}

Result<void> Forward::snapshot(int slot, int k) {
    if (slot < 0 || slot >= o_.slots || k < 0 || k >= o_.snapshots) return fail("snapshot {} of slot {} ({} slots, {} snapshots)", k, slot, o_.slots, o_.snapshots);
    const size_t si = static_cast<size_t>(slot), base = si * static_cast<size_t>(wmax_);   // the slot's MTP rows
    if (wrow_[si] >= 0) return fail("slot {}: accept() the windowed step before a snapshot", slot);
    if (pos_[si] < 1) return fail("slot {}: nothing to keep in a snapshot", slot);
    ++snap_gen_[si * static_cast<size_t>(o_.snapshots) + static_cast<size_t>(k)];   // the entry is rewritten from here on
    FP4_TRY(gdp_flush(slot));   // the copy reads the state: the slot's pending rows in first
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
    pos_[si] = p, bank_[si] = 0, wrow_[si] = -1, gpend_[si] = 0, logit_rows_ = 0;
    mpos_[si] = p - 1, pend_[si] = o_.mtp > 0 ? 1 : 0;
    return {};
}

Result<void> Forward::copy_rows(int src, int dst, int n) {
    if (src < 0 || src >= o_.slots || dst < 0 || dst >= o_.slots || src == dst || n < 1 || n > o_.max_context)
        return fail("copy of {} cache rows from slot {} to slot {} ({} slots, context {})", n, src, dst, o_.slots, o_.max_context);
    if (n > kv_room(src) || n > kv_room(dst))
        return fail("copy of {} cache rows from slot {} ({} with memory) to slot {} ({})", n, src, kv_room(src), dst, kv_room(dst));
    // A windowed step left in dst (its request ended with an error before accept()) is dropped: the copy seeds the slot
    // anew, and the restore that follows sets its position, bank and MTP rows. Refusing it made the next request that
    // got the slot with a copy fail too.
    wrow_[static_cast<size_t>(dst)] = -1;
    // per layer the slots' rows lie one after the other (slot x max_context + position): three plain copies a layer
    const size_t kvb = dsa::kv_row_bytes(kv_fmt_of(o_)), ctx = static_cast<size_t>(o_.max_context), N = static_cast<size_t>(n);
    for (int layer = 0; layer < attn_layers(o_); ++layer) {
        const size_t region = static_cast<size_t>(layer) * static_cast<size_t>(o_.slots) * ctx;
        const size_t rs = region + static_cast<size_t>(src) * ctx, rd = region + static_cast<size_t>(dst) * ctx;
        FP4_TRY(cu(cudaMemcpyAsync(kv_ + rd * kvb, kv_ + rs * kvb, N * kvb, cudaMemcpyDeviceToDevice, s_), "copy of KV rows"));
        FP4_TRY(cu(cudaMemcpyAsync(ikc_ + rd * dsa::kIdxRow, ikc_ + rs * dsa::kIdxRow, N * dsa::kIdxRow, cudaMemcpyDeviceToDevice, s_),
                   "copy of indexer key rows"));
        FP4_TRY(cu(cudaMemcpyAsync(iks_ + rd, iks_ + rs, N * 4, cudaMemcpyDeviceToDevice, s_), "copy of indexer key scales"));
    }
    return {};
}

Result<void> Forward::copy_snap(int src, int ks, int dst, int kd) {
    if (src < 0 || src >= o_.slots || dst < 0 || dst >= o_.slots || ks < 0 || ks >= o_.snapshots || kd < 0 || kd >= o_.snapshots ||
        (src == dst && ks == kd))
        return fail("copy of snapshot {} of slot {} to {} of slot {} ({} slots, {} snapshots)", ks, src, kd, dst, o_.slots, o_.snapshots);
    const int p = snap_pos(src, ks);
    if (p < 1) return fail("slot {}: snapshot {} is empty", src, ks);
    drop_snap(dst, kd);
    FP4_TRY(cu(cudaMemcpyAsync(snap_entry(dst, kd), snap_entry(src, ks), snapshot_bytes(o_), cudaMemcpyDeviceToDevice, s_), "copy of a snapshot"));
    snap_pos_[static_cast<size_t>(dst * o_.snapshots + kd)] = p;
    return {};
}

// Exact repeats: the state the keep_end run left, from the snapshot at its last 2 rows and their kept GDP inputs. The
// replay is gdp_replay's launch on the kept rows: the GDP core's arithmetic of those rows, which gives the state the
// bits of the run (kern/gdp: a state's bits do not depend on where its rows are cut, f32 and bf16 rows read alike);
// the attention caches and the MTP head's cache below the end are the run's own (the caller's guarantee).
Result<void> Forward::end_restore(int slot, int k) {
    if (slot < 0 || slot >= o_.slots || k < 0 || k >= o_.snapshots || !endx_) return fail("kept end of slot {} from snapshot {}", slot, k);
    const size_t si = static_cast<size_t>(slot);
    const int q = end_rows_[si], T = end_at_[si];
    if (q < 1 || T != q + kEndRows || snap_pos(slot, k) != q)
        return fail("slot {}: no kept end from snapshot {} (rows at {}, end {}, snapshot at {})", slot, k, q, T, snap_pos(slot, k));
    FP4_TRY(restore(slot, k));   // position q, bank 0, with mtp the head's pending row of q - 1; the stream is idle again
    const Weights& W = *w_;
    const size_t S = static_cast<size_t>(o_.slots);
    seq_[0] = 0, seq_[1] = kEndRows, seq_[2] = gstate(slot), seq_[3] = 0;
    for (size_t bi = static_cast<size_t>(W.first_block()); bi < static_cast<size_t>(W.end_block()); ++bi) {
        const Block& b = W.config.blocks[bi];
        if (b.kind != Mixer::gdp) continue;
        const GdpW& g = W.gdp[static_cast<size_t>(b.gdp)];
        const uint16_t* x = end_x(slot, b.gdp);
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
        L.out16 = bmid_, L.ld_out16 = kGdpGate;   // read by nothing
        FP4_TRY(cu(gdp::prompt(L, reinterpret_cast<const gdp::Seq*>(seq_), 1, s_), "kept end: GDP rows"));
    }
    if (o_.mtp > 0)   // the head's pending row: the run's last row, whose token comes with the next pass
        FP4_TRY(cu(cudaMemcpyAsync(mh_ + si * static_cast<size_t>(wmax_) * kDim, endh_ + si * kDim, kDim * 2ull, cudaMemcpyDeviceToDevice, s_),
                   "kept end: MTP row"));
    FP4_TRY(cu(cudaStreamSynchronize(s_), "kept end"));   // seq_ is free again
    pos_[si] = T, mpos_[si] = T - 1, pend_[si] = o_.mtp > 0 ? 1 : 0;
    return {};
}

Result<void> Forward::end_head(int slot) {
    if (slot < 0 || slot >= o_.slots || !endh_ || end_at_[static_cast<size_t>(slot)] < 1 || !w_->has_head())
        return fail("slot {}: no kept end row for the head", slot);
    FP4_TRY(cu(linear(w_->head, endh_ + static_cast<size_t>(slot) * kDim, kDim, logits_, kVocab, 1, s_), "head (kept end row)"));
    FP4_TRY(cu(cudaStreamSynchronize(s_), "head (kept end row)"));   // the engine reads the row on another stream
    logit_rows_ = 1;
    return {};
}

Result<void> Forward::run(int slot, std::span<const int32_t> ids, int logit_rows) { return run_rows(slot, ids, logit_rows, {}, false); }

Result<void> Forward::run_snap(int slot, std::span<const int32_t> ids, int logit_rows, std::span<const SnapAt> at, bool keep_end) {
    for (size_t x = 0; x < at.size(); ++x) {
        const SnapAt& a = at[x];
        bool bad = a.k < 0 || a.k >= o_.snapshots || a.at < 1 || a.at >= static_cast<int>(ids.size()) || (x > 0 && a.at <= at[x - 1].at);
        for (size_t y = 0; y < x; ++y) bad = bad || at[y].k == a.k;
        if (bad) return fail("snapshot {} after {} of {} rows ({} snapshots per slot; ascending rows, distinct entries)", a.k, a.at, ids.size(), o_.snapshots);
    }
    // the points inside each of run_rows' chunks, before anything runs (a refusal leaves the slot as it was)
    const int n = static_cast<int>(ids.size());
    size_t x = 0;
    for (int done = 0; done < n;) {
        const int c = std::min(o_.max_chunk, n - done);
        int in = 0;
        for (; x < at.size() && at[x].at < done + c; ++x) ++in;
        if (in > kSnapsInChunk) return fail("{} snapshots inside one chunk of {} rows (at most {})", in, c, kSnapsInChunk);
        done += c;
        for (; x < at.size() && at[x].at == done; ++x) {}   // on the boundary: a snapshot() after the chunk
    }
    return run_rows(slot, ids, logit_rows, at, true, keep_end);
}

Result<void> Forward::run_rows(int slot, std::span<const int32_t> ids, int logit_rows, std::span<const SnapAt> at, bool prompt_form,
                               bool keep_end) {
    const int n = static_cast<int>(ids.size());
    if (n == 0) return {};
    if (slot < 0 || slot >= o_.slots) return fail("slot {} of {}", slot, o_.slots);
    if (n == 1 && !prompt_form && !(media_rows && media_rows[0]) && ids[0] < kVocab) return step(std::span<const int>(&slot, 1), ids);
    if (wrow_[static_cast<size_t>(slot)] >= 0) return fail("slot {}: accept() the windowed step first", slot);
    const int p = pos_[static_cast<size_t>(slot)];
    if (p + n > o_.max_context) return fail("context of {} tokens is more than the {} this Forward holds", p + n, o_.max_context);
    if (p + n > kv_room(slot)) return fail("slot {}: rows up to {} without cache memory (it has {})", slot, p + n, kv_room(slot));
    FP4_TRY(gdp_flush(slot));   // prompt chunks read and write the GDP state in place
    logit_rows = std::clamp(logit_rows, 0, std::min(n, o_.max_logit_rows));   // 0: no head (a prompt's chunks before its last)
    // the entries' old content is overwritten from the first chunk on: empty until their chunk succeeded
    for (const SnapAt& a : at) drop_snap(slot, a.k);
    lfill_ = 0;
    size_t next = 0;   // the first point not taken yet (points on an earlier boundary were taken after its chunk)
    for (int done = 0; done < n;) {
        const int c = std::min(o_.max_chunk, n - done);
        const int left = n - done - c;   // rows after this chunk
        const int lr = std::max(0, logit_rows - left);   // kept rows inside this chunk
        std::array<SnapIn, kSnapsInChunk> in{};
        int nin = 0;
        for (; next < at.size() && at[next].at < done + c; ++next)   // at most kSnapsInChunk (run_snap checked)
            in[static_cast<size_t>(nin++)] = SnapIn{snap_entry(slot, at[next].k), at[next].at - done};
        FP4_TRY(chunk(slot, ids.data() + done, c, std::min(lr, c), media_rows ? media_rows + done : nullptr,
                      std::span<const SnapIn>(in.data(), static_cast<size_t>(nin)), keep_end && left == 0));
        done += c;
        for (; next < at.size() && at[next].at == done && done < n; ++next) {   // on a boundary of the run's chunks
            FP4_TRY(snapshot(slot, at[next].k));
            drop_snap(slot, at[next].k);   // its position only once the whole run succeeded
        }
    }
    for (const SnapAt& a : at) snap_pos_[static_cast<size_t>(slot * o_.snapshots + a.k)] = p + a.at;
    logit_rows_ = logit_rows;
    return {};
}

// Lever 78: run_snap of several slots in one chunk (forward.h run_packed). What differs from chunk() is only where a
// slot's rows sit: its piece's row tables (ids, cache rows, GDP sequences) and, after the pass, its positions, the
// head's rows, the snapshots' h and the MTP head's rows, each at the piece's own rows.
Result<void> Forward::run_packed(std::span<const Piece> pieces) {
    const int P = static_cast<int>(pieces.size());
    if (P == 0) return {};
    if (P > o_.slots) return fail("{} packed pieces, {} slots", P, o_.slots);
    if (media_rows || input_streams || w_->first_block() > 0)
        return fail("packed prompt pieces: no pictures, the whole model (pictures and slices go through run_snap)");
    if (probe.streams || probe.output || probe.hidden || probe.router || probe.input || probe.expert_h)
        return fail("packed prompt pieces: no probe (a probe looks at one slot's rows)");
    int total = 0, lr_total = 0;
    for (int x = 0; x < P; ++x) {
        const Piece& q = pieces[static_cast<size_t>(x)];
        const int n = static_cast<int>(q.ids.size());
        if (q.slot < 0 || q.slot >= o_.slots || n < 1) return fail("packed piece {}: slot {} of {}, {} rows", x, q.slot, o_.slots, n);
        for (int y = 0; y < x; ++y)
            if (pieces[static_cast<size_t>(y)].slot == q.slot) return fail("packed pieces {} and {}: the same slot {}", y, x, q.slot);
        const size_t si = static_cast<size_t>(q.slot);
        if (wrow_[si] >= 0) return fail("slot {}: accept() the windowed step first", q.slot);
        if (pos_[si] + n > o_.max_context)
            return fail("context of {} tokens is more than the {} this Forward holds", pos_[si] + n, o_.max_context);
        if (q.logit_rows < 0 || q.logit_rows > n) return fail("packed piece {}: {} logit rows of {}", x, q.logit_rows, n);
        if (q.at.size() > static_cast<size_t>(kSnapsInChunk))
            return fail("{} snapshots inside one chunk of {} rows (at most {})", q.at.size(), n, kSnapsInChunk);
        for (size_t a = 0; a < q.at.size(); ++a) {   // run_snap's checks
            const SnapAt& s = q.at[a];
            bool bad = s.k < 0 || s.k >= o_.snapshots || s.at < 1 || s.at >= n || (a > 0 && s.at <= q.at[a - 1].at);
            for (size_t b = 0; b < a; ++b) bad = bad || q.at[b].k == s.k;
            if (bad) return fail("snapshot {} after {} of {} rows ({} snapshots per slot; ascending rows, distinct entries)", s.k, s.at, n, o_.snapshots);
        }
        total += n, lr_total += q.logit_rows;
    }
    if (total > o_.max_chunk) return fail("{} packed rows, chunks of {}", total, o_.max_chunk);
    if (lr_total > o_.max_logit_rows) return fail("{} packed logit rows, at most {}", lr_total, o_.max_logit_rows);
    for (const Piece& q : pieces) FP4_TRY(gdp_flush(q.slot));   // prompt chunks read and write the GDP state in place
    // the tables (the stream is idle: every pass ends with a sync); the entries' old content and the kept ends are
    // overwritten from here on, so they count as none until the chunk succeeded
    pk_.assign(static_cast<size_t>(P), PackPart{});
    pk_ids_.resize(static_cast<size_t>(total));
    pk_cuts_ = 0, pk_end_ = 0;
    for (int x = 0, row = 0; x < P; ++x) {
        const Piece& q = pieces[static_cast<size_t>(x)];
        PackPart& part = pk_[static_cast<size_t>(x)];
        const int n = static_cast<int>(q.ids.size()), p = pos_[static_cast<size_t>(q.slot)];
        part.slot = q.slot, part.row0 = row, part.n = n, part.lr = q.logit_rows;
        part.keep = q.keep_end && endx_ && q.logit_rows > 0;
        part.nsnap = static_cast<int>(q.at.size());
        for (const SnapAt& a : q.at) drop_snap(q.slot, a.k);
        for (int a = 0; a < part.nsnap; ++a)
            part.snaps[static_cast<size_t>(a)] = SnapIn{snap_entry(q.slot, q.at[static_cast<size_t>(a)].k), q.at[static_cast<size_t>(a)].at};
        if (part.keep) end_at_[static_cast<size_t>(q.slot)] = end_rows_[static_cast<size_t>(q.slot)] = -1;
        for (int r = 0; r < n; ++r) {   // picture keys are [IMG] for every reader of ids (chunk())
            const int32_t t = q.ids[static_cast<size_t>(r)];
            pk_ids_[static_cast<size_t>(row + r)] = t >= kVocab || t < 0 ? text::tekken::kImg : t;
            prow_[row + r] = dsa::Row{q.slot * o_.max_context, p + r};
        }
        pk_cuts_ = std::max(pk_cuts_, part.nsnap);
        pk_end_ = std::max(pk_end_, p + n);
        row += n;
    }
    std::memcpy(ids_, pk_ids_.data(), static_cast<size_t>(total) * 4);
    // the GDP cores' sequences: launch x runs each piece's rows between its points x - 1 and x (nothing past its last)
    for (int x = 0; x <= pk_cuts_; ++x)
        for (int y = 0; y < P; ++y) {
            const PackPart& q = pk_[static_cast<size_t>(y)];
            const int a = x == 0 ? 0 : x <= q.nsnap ? q.snaps[static_cast<size_t>(x - 1)].rows : q.n;
            const int b = x < q.nsnap ? q.snaps[static_cast<size_t>(x)].rows : q.n;
            int32_t* sq = seq_ + 4 * (P * x + y);
            sq[0] = q.row0 + a, sq[1] = b - a, sq[2] = gstate(q.slot), sq[3] = 0;
        }
    struct PackScope {
        Forward& f;
        ~PackScope() { f.pk_.clear(); }
    } pack_scope{*this};
    if (g_prof) {
        g_prof->on = true, g_prof->k = 0, g_prof->in_mtp = false;
        prof_mark("(chunk start)");
    }
    lfill_ = 0;
    FP4_TRY(pass(total, lr_total, false, -1));
    // each snapshot's trunk h: its row's final read (chunk())
    if (o_.mtp > 0)
        for (const PackPart& q : pk_)
            for (int a = 0; a < q.nsnap; ++a) {
                const SnapIn& in = q.snaps[static_cast<size_t>(a)];
                FP4_TRY(cu(cudaMemcpyAsync(in.dst + static_cast<size_t>(kGdpLayers) * gdp::kStateBytes,
                                           xa_ + static_cast<size_t>(q.row0 + in.rows - 1) * kDim, kDim * 2ull, cudaMemcpyDeviceToDevice, s_),
                           "snapshot h inside the chunk"));
            }
    FP4_TRY(cu(cudaStreamSynchronize(s_), "forward chunk (packed)"));
    for (const PackPart& q : pk_) pos_[static_cast<size_t>(q.slot)] += q.n;
    if (g_prof) g_prof->in_mtp = true;
    if (o_.mtp > 0) FP4_TRY(mtp_packed());
    for (int x = 0; x < P; ++x) {   // after the head's rows, as chunk(): a failed MTP pass leaves none of it
        const PackPart& q = pk_[static_cast<size_t>(x)];
        const size_t si = static_cast<size_t>(q.slot);
        if (q.keep) end_at_[si] = pos_[si], end_rows_[si] = q.n >= kEndRows ? pos_[si] - kEndRows : -1;
        for (const SnapAt& a : pieces[static_cast<size_t>(x)].at)
            snap_pos_[static_cast<size_t>(q.slot * o_.snapshots + a.k)] = pos_[si] - q.n + a.at;
    }
    if (g_prof) prof_flush(total);
    logit_rows_ = lr_total;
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
    const bool red = W.screen.reduced();
    const int ldr = W.screen.bx.M;
    if (red) {   // x' = Bx x and w0 . x, then the d-wide screen on x' rounded to f16
        FP4_TRY(cu(k::reduced_seed_prep(n, hhist_, hcount_, s), "head screen rows"));
        FP4_TRY(cu(kern::prod_rows(W.screen.bx, kern::XFmt::x16, xa_, kDim, hxr_, ldr, n, nullptr, s), "head screen basis"));
        FP4_TRY(cu(kern::prod_rows(W.screen.m, kern::XFmt::f32, hxr_, ldr, logits_, kVocab, n, nullptr, s, true, hx16_), "head screen (reduced)"));
    } else {
        FP4_TRY(cu(k::screen_prep(xa_, n, hx16_, hxn_, hcount_, s), "head screen rows"));
        FP4_TRY(cu(k::screen_product(W.screen, hx16_, n, logits_, kVocab, s), "head screen"));
    }
    FP4_TRY(cu(k::screen_seeds(logits_, kVocab, n, hseedc_, hseeds_, s), "head screen seeds"));
    FP4_TRY(cu(k::gather_rows8(W.head.k8, hseeds_, SR, hsw_, hss_, s), "head screen seed rows"));
    const kern::K8Matrix sm{SR, kDim, W.head.k8.chains, hsw_, hss_};
    // without PDL: the product's weights are the rows just gathered, which a PDL product would start streaming before its
    // wait (head_screen.h screen_rescore)
    FP4_TRY(cu(kern::prod8_rows(sm, xa_, kDim, hseedz_, SR, n, nullptr, s, false, nullptr), "head screen seeds' values"));
    if (red) {
        FP4_TRY(cu(k::reduced_pick(logits_, kVocab, n, hseeds_, hseedz_, SR, hmargin_, hxr_, ldr, hhist_, hxn_, hcut_, hlist_, hcap_, hcount_, s),
                   "head screen ranks"));
    } else {
        FP4_TRY(cu(k::screen_collect(logits_, kVocab, n, W.screen.bound, hxn_, hseedz_, SR, hmargin_, hlist_, hcap_, hcount_, s),
               "head screen survivors"));
    }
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
    sstats_.rescored += total;
    FP4_TRY(cu(k::screen_rescore(W.head.k8, hlist_, hcap_, hcnt_, n, C, xa_, kDim, hgw_, hgs_, hz_, logits_, kVocab, s_),
               "head screen rescoring"));
    return cu(cudaStreamSynchronize(s_), "head screen rescoring");
}

// NIBBLER_NANO_PROF: the chunk's event times to the totals, the totals to the file.
void Forward::prof_flush(int n) {
    Prof& p = *g_prof;
    p.on = false;
    if (cudaStreamSynchronize(s_) != cudaSuccess) return;
    if (n < p.min_rows) return;
    if (p.skip > 0) {
        --p.skip;
        return;
    }
    const std::string size = p.by_rows ? std::to_string(n) + " " : std::string();
    for (int i = 1; i < p.k; ++i) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, p.ev[static_cast<size_t>(i - 1)], p.ev[static_cast<size_t>(i)]) != cudaSuccess) continue;
        auto& t = p.tot[size + (p.mtp[static_cast<size_t>(i)] ? "mtp: " : "") + p.lab[static_cast<size_t>(i)]];
        t.first += ms, t.second += 1;
    }
    if (p.by_rows) {   // the chunk's whole GPU time under its size
        float ms = 0;
        if (p.k > 1 && cudaEventElapsedTime(&ms, p.ev[0], p.ev[static_cast<size_t>(p.k - 1)]) == cudaSuccess) {
            auto& t = p.tot[size + "(chunk, all)"];
            t.first += ms, t.second += 1;
        }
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
Result<void> Forward::chunk(int slot, const int32_t* ids, int n, int logit_rows, const uint16_t* const* media, std::span<const SnapIn> snaps,
                            bool keep_end) {
    // Picture keys (ids >= kVocab) are [IMG] for every reader of ids; their rows replace the embedding (pass()).
    media_chunk_ = false;
    bool keys = false;
    for (int r = 0; r < n && !keys; ++r) keys = ids[r] >= kVocab || ids[r] < 0;
    if (keys || media) {
        clean_ids_.assign(ids, ids + n);
        for (int32_t& t : clean_ids_)
            if (t >= kVocab || t < 0) t = text::tekken::kImg;
        if (media) {
            mrows_host_.assign(static_cast<size_t>(n), 0);
            for (int r = 0; r < n; ++r) {
                mrows_host_[static_cast<size_t>(r)] = reinterpret_cast<uint64_t>(media[r]);
                media_chunk_ = media_chunk_ || media[r] != nullptr;
            }
            if (media_chunk_) {
                if (!mrows_) FP4_TRY(cu(cudaMalloc(&mrows_, static_cast<size_t>(o_.max_chunk) * 8), "picture row table"));
                FP4_TRY(cu(cudaMemcpyAsync(mrows_, mrows_host_.data(), static_cast<size_t>(n) * 8, cudaMemcpyHostToDevice, s_),
                           "picture row table"));
            }
        }
        ids = clean_ids_.data();
    }
    // ids_ is read by the embedding kernel; the stream is idle here (the previous chunk ended with a sync)
    std::memcpy(ids_, ids, static_cast<size_t>(n) * 4);
    if (w_->first_block() > 0) {
        if (!input_streams) return fail("a model slice that starts after block 0 needs input_streams");
        FP4_TRY(cu(cudaMemcpyAsync(R_, input_streams, static_cast<size_t>(n) * kStreams * kDim * 2, cudaMemcpyHostToDevice, s_), "input streams"));
    }
    if (g_prof) {
        g_prof->on = true, g_prof->k = 0, g_prof->in_mtp = false;
        prof_mark("(chunk start)");
    }
    if (snaps.size() > static_cast<size_t>(kSnapsInChunk)) return fail("{} snapshots inside one chunk (at most {})", snaps.size(), kSnapsInChunk);
    for (size_t x = 0; x < snaps.size(); ++x)
        if (!snaps[x].dst || snaps[x].rows < 1 || snaps[x].rows >= n || (x > 0 && snaps[x].rows <= snaps[x - 1].rows))
            return fail("a snapshot after {} of the chunk's {} rows", snaps[x].rows, n);
    // keep_end: the kept rows are overwritten from here on, so they count as none until the chunk succeeded
    const bool keeping = keep_end && endx_ && logit_rows > 0;
    if (keeping) end_at_[static_cast<size_t>(slot)] = end_rows_[static_cast<size_t>(slot)] = -1;
    {
        struct SnapScope {
            Forward& f;
            ~SnapScope() { f.snap_n_ = 0, f.end_slot_ = -1; }
        } snap_scope{*this};
        for (const SnapIn& q : snaps) snap_in_[static_cast<size_t>(snap_n_++)] = q;
        end_slot_ = keeping ? slot : -1;
        FP4_TRY(pass(n, logit_rows, false, slot));
    }
    // each snapshot's trunk h: row rows - 1's final read (the h the head's cache entry of that position needs), before
    // anything overwrites xa_ (stream order; mtp_chunk only reads it)
    if (o_.mtp > 0)
        for (const SnapIn& q : snaps)
            FP4_TRY(cu(cudaMemcpyAsync(q.dst + static_cast<size_t>(kGdpLayers) * gdp::kStateBytes, xa_ + static_cast<size_t>(q.rows - 1) * kDim,
                                       kDim * 2ull, cudaMemcpyDeviceToDevice, s_),
                       "snapshot h inside the chunk"));
    FP4_TRY(cu(cudaStreamSynchronize(s_), "forward chunk"));
    pos_[static_cast<size_t>(slot)] += n;
    if (g_prof) g_prof->in_mtp = true;
    if (o_.mtp > 0) FP4_TRY(mtp_chunk(slot, n, ids));
    if (keeping) {   // after the head's rows: a failed mtp_chunk leaves none kept
        const int p = pos_[static_cast<size_t>(slot)];
        end_at_[static_cast<size_t>(slot)] = p;
        end_rows_[static_cast<size_t>(slot)] = n >= kEndRows ? p - kEndRows : -1;
    }
    if (g_prof) prof_flush(n);
    return {};
}

// `window` tokens per slot: the launches of a chunk of n rows, but nothing the host must compute between them, so the
// whole step is one graph per (window, slots). The rows' ids, positions, slots and GDP state indices are mapped
// tables, written before the launch. window 1: the GDP state is updated in place; window > 1: lazy (gdp_lazy) the
// rows are staged and accept() leaves the kept ones pending for the slot's next pass; eager row j of a slot leaves its
// state in bank (bank + 1 + j) mod banks for j < banks, so accept() can keep any of those rows' (rows past the banks:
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
    if (n > drows_) return fail("a decode step of {} rows (at most {})", n, drows_);
    // lazy commit (gdp_lazy): a slot stages its window's rows in its own srows_ rows of gsave_ (a wider window, lever
    // 15's wide copy, makes the step eager). An eager wide step keeps inputs in gsave_ by launch row, over staged rows
    // still pending: those are stored first.
    bool lazy = gsave_ && gdp_lazy;
    for (int i = 0; i < ns && lazy; ++i) lazy = windows[static_cast<size_t>(i)] <= srows_;
    if (!lazy && wide) FP4_TRY(gdp_flush(-1));
    if (lazy) wide = false;   // a lazy window stages its rows itself: no inputs kept, no replay at the accept
    gdp::Pend* const pend = reinterpret_cast<gdp::Pend*>(wpend_);
    for (int i = 0, r0 = 0; i < ns; r0 += windows[static_cast<size_t>(i)], ++i) {
        const int sl = slots[static_cast<size_t>(i)], W = windows[static_cast<size_t>(i)];
        if (sl < 0 || sl >= o_.slots) return fail("slot {} of {}", sl, o_.slots);
        for (int q = 0; q < i; ++q)
            if (slots[static_cast<size_t>(q)] == sl) return fail("slot {} twice in one step", sl);
        const size_t si = static_cast<size_t>(sl);
        if (wrow_[si] >= 0) return fail("slot {}: accept() the windowed step first", sl);
        if (pos_[si] + W > o_.max_context)
            return fail("context of {} tokens is more than the {} this Forward holds", pos_[si] + W, o_.max_context);
        if (pos_[si] + W > kv_room(sl)) return fail("slot {}: rows up to {} without cache memory (it has {})", sl, pos_[si] + W, kv_room(sl));
        // the slot's pending rows (an earlier lazy window's kept rows) are replayed first, lazy or not; a lazy window of
        // 2+ rows stages its rows over them and commits the replayed ones (its own rows may be refused)
        const int P = gsave_ ? gpend_[si] : 0;
        pend[i] = gdp::Pend{sl * srows_, P, -1, 0};
        if (windowed && lazy && W > 1) pend[i].put = sl * srows_, pend[i].flags = P > 0 ? gdp::kPendStore : 0;
        for (int j = 0; j < W; ++j) {
            const int r = r0 + j;
            ids_[r] = ids[static_cast<size_t>(r)];
            dpos_[r] = pos_[si] + j;
            drow_[r] = dsa::Row{sl * o_.max_context, pos_[si] + j};
            if (!windowed) continue;
            if (!lazy) {
                // row j's state to bank (bank + 1 + j) mod banks; rows past the banks store none (accept() replays them).
                // ablate bit 19 (timing only, lever 28's bound): only the window's last banked row stores its state
                const bool store = j < banks_ && !((ablate & 524288) && j + 1 < std::min(W, banks_));
                wout_[r] = store ? sl * banks_ + (bank_[si] + 1 + j) % banks_ : -1;
            } else {
                // lazy: none, but a 1-row window (beside longer ones) stores its row's state as the eager form does
                wout_[r] = W == 1 ? sl * banks_ + (bank_[si] + 1) % banks_ : -1;
            }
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
        while (evpool_.size() < 2048) {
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
        const uint64_t key = (static_cast<uint64_t>(n) << 16) | (static_cast<uint64_t>(ns) << 8) | (routed_side ? 16u : 0u) | (mk ? 8u : 0u) |
                             (windowed ? 4u : 0u) | (wide ? 2u : 0u) | (screened_ ? 1u : 0u) | (static_cast<uint64_t>(fuse & 255) << 32) |
                             (static_cast<uint64_t>(ablate) << 40) |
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
        if (timer[0]) FP4_TRY(cu(cudaEventRecord(timer[0], s_), "step timer"));
        FP4_TRY(cu(cudaGraphLaunch(*slot_g, s_), "decode graph"));
        if (timer[1]) FP4_TRY(cu(cudaEventRecord(timer[1], s_), "step timer"));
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
        gpend_[si] = 0;   // replayed by this step: in the state (decode, eager window), in the bank (lazy) or with its rows
        if (!windowed) {
            if (o_.mtp > 0) FP4_TRY(mtp_pend(static_cast<int>(si), i, 1, &ids[static_cast<size_t>(i)]));
            continue;
        }
        wrow_[si] = r0;
        wwin_[si] = W;
        wbank_[si] = bank_[si];
        wlazy_[si] = lazy ? 1 : 0;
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
    if (wlazy_[si]) {
        if (W == 1) {
            bank_[si] = (wbank_[si] + 1) % banks_;   // a 1-row window stored its state there
        } else {
            bank_[si] = wbank_[si];   // the state before the window (its replayed rows committed); the kept rows pending
            gpend_[si] = keep;
        }
    } else if (keep <= banks_) {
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

// kern/gdp's window launch with no rows of its own: the slots' pending rows replayed from their staged rows and the
// state stored in place (kPendStore), a sequence per slot. Its Seq and Pend tables sit behind the steps' entries; the
// sync frees them again.
Result<void> Forward::gdp_flush(int slot) {
    const size_t S = static_cast<size_t>(o_.slots);
    int32_t* const fseq = wpend_ + 4 * S;
    int32_t* const fpend = fseq + 4 * S;
    int nseq = 0;
    for (int sl = slot < 0 ? 0 : slot; sl < (slot < 0 ? o_.slots : slot + 1); ++sl) {
        const int P = gpend_[static_cast<size_t>(sl)];
        if (P <= 0) continue;
        if (!gsave_) return fail("slot {}: {} GDP rows pending without staged rows", sl, P);
        int32_t* const q = fseq + 4 * nseq;
        int32_t* const e = fpend + 4 * nseq;
        q[0] = 0, q[1] = 0, q[2] = gstate(sl), q[3] = 0;
        e[0] = sl * srows_, e[1] = P, e[2] = -1, e[3] = gdp::kPendStore;
        ++nseq;
    }
    if (nseq == 0) return {};
    const Weights& W = *w_;
    for (size_t bi = static_cast<size_t>(W.first_block()); bi < static_cast<size_t>(W.end_block()); ++bi) {
        const Block& b = W.config.blocks[bi];
        if (b.kind != Mixer::gdp) continue;
        const GdpW& g = W.gdp[static_cast<size_t>(b.gdp)];
        uint16_t* const x = gsave_ + static_cast<size_t>(b.gdp) * static_cast<size_t>(drows_) * kGdpIn;
        gdp::Layer L{};
        L.w = {g.q_conv, g.k_conv, g.v_conv, g.a_log, g.dt_bias, g.o_norm};
        L.in = gdp::Fmt::bf16;   // no rows of its own: the projection rows are never read
        L.q = L.k = L.v = L.z = L.a = L.b = x;
        L.ld_q = L.ld_k = L.ld_v = L.ld_z = L.ld_a = L.ld_b = kGdpIn;
        L.state_base = gdp_state_ + static_cast<size_t>(b.gdp) * S * static_cast<size_t>(banks_) * gdp::kStateFloats;
        L.state_stride = gdp::kStateFloats;
        L.stage = x, L.ld_stage = kGdpIn;
        L.pend = reinterpret_cast<const gdp::Pend*>(fpend);
        FP4_TRY(cu(gdp::window(L, reinterpret_cast<const gdp::Seq*>(fseq), nseq, wout_, s_, false), "GDP flush"));
    }
    FP4_TRY(cu(cudaStreamSynchronize(s_), "GDP flush"));
    for (int sl = slot < 0 ? 0 : slot; sl < (slot < 0 ? o_.slots : slot + 1); ++sl) gpend_[static_cast<size_t>(sl)] = 0;
    return {};
}

// prompt_a8: one quantization pass per input (each K8 linear has an input of its own), then kern/prod's int8 tiles
// (32 rows or fewer: its 1..32-row loop; int32 sums, so every form gives a row the same bits).
// prompt_t4x2: an NVFP4 matrix's bf16 rows quantized into A4 rows, then kern/prod's kFP4x2 tiles (any row count: one
// form for every chunk, so a row's bits never depend on where the chunk was cut).
// qfuse: rows whose producer already wrote their A4 / int8 rows (a4_src_, q8_src_) skip the quantization pass (A4 rows
// of K values: the reads' 3,072, the attention's 4,096).
cudaError_t Forward::lin(const Linear& m, const uint16_t* x16, int ldx, float* y, int ldy, int n, cudaStream_t s) {
    if (t4_ && m.is4()) {
        const int K = m.bf.K;
        if (K > kA4In) return cudaErrorInvalidValue;
        const bool ready = x16 == a4_src_ && ldx == K;
        a4_src_ = nullptr;
        if (!ready) {
            const cudaError_t e = kern::prod_a4_quantize(false, x16, ldx, K, a4q_, kA4Ld, a4u_, n, nullptr, s);
            // the profile tells DSA wo's pass (the only 4,096-wide one in a prompt chunk) from GDP wo's
            if (g_prof) prof_mark(K == kHeads * kHeadDim ? "(A4 row quantization, DSA wo)" : "(A4 row quantization)");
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

Result<void> Forward::pass(int n, int logit_rows, bool decode, int slot, int window, int nseq) {
    const Weights& W = *w_;
    const Config& c = W.config;
    // the decode experts (routed_decode, moe_mk) take no MXFP8 rows: the reference stage reads prompt rows only
    if (decode && W.ref_mx8()) return fail("ref_mx8 (a reference stage) runs prompt rows only, no decode steps");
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
    k::rw_cluster_rows((fuse & 4) ? -1 : 0);   // read by every launch below (a graph keeps what it captured)
    // probes and prompt kernels: positions p0 .. p0 + n - 1 of `slot` (decode: the first row's, for probes only; a packed
    // chunk, lever 78: its rows' own positions are in prow_ and seq_, and run_packed takes no probe)
    const bool packed = !decode && !pk_.empty();
    const int p0 = decode ? dpos_[0] : packed ? 0 : pos_[static_cast<size_t>(slot)];
    const int prompt_end = packed ? pk_end_ : p0 + n;   // the largest position + 1 of a prompt row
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
    // lever 57: each MoE block's routed branch on s3_ from the block's start, beside the mixer
    struct SideScope {
        bool& on;
        ~SideScope() { on = false; }
    } side_scope{side_};
    side_ = fork_ && routed_side && side_ok() && !mkp;
    // lever 57b: a prompt chunk's routed branch on s3_ too, in the App's form (routed_beside); not under the profile,
    // whose events on s_ would give the branch's kernels the main stream's labels
    const bool pside = !decode && prompt_side && side_ok() && !probed && !g_prof && a8_ && qfuse && o_.prompt_a8 == 2 && o_.prompt_moe4 &&
                       moe4 && o_.moe_sparse && w2a4 && !o_.moe_host;
    if (!decode && !packed)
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
        if (!decode && media_chunk_) FP4_TRY(cu(k::media_rows(mrows_, n, R_, s), "picture rows"));
        mark("embed");
        FP4_TRY(probe_streams(-1));
    }
    // Every write also does the reads that come next (k::write_read: from the streams it made, not read back): the
    // FFN read, and the reads that open the next block (mixer, + shortcut before an MoE) or the final read.
    const size_t end = static_cast<size_t>(W.end_block());
    // Lever 66, the dead end (forward.h dead_end): in a prompt chunk only the head reads the last block's output, and
    // only for the kept logit rows t0 .. n - 1 (none in a chunk before the prompt's last; the next chunk starts from the
    // embedding). The last block's mixer still runs its state part for every row (the GDP core's state, DSA's caches),
    // then the kept rows move to the front and the rest of the block, the final read and the head run on them alone.
    // Not with MTP (its head's cache entry of every row reads that row's final h), probes (they look at every row),
    // more kept rows than dropped ones (the move would overlap) or a packed chunk (its kept rows end each piece).
    const int kept = logit_rows, t0 = n - logit_rows;
    const bool dead = !decode && !packed && dead_end && W.has_head() && o_.mtp == 0 && !probed && kept < n && t0 >= kept;
    const size_t RS = static_cast<size_t>(kStreams) * kDim;
    // the kept rows to rows 0 .. kept - 1: the streams, the mixer's output (rows of ld values; null: attend() wrote it
    // there) and an MoE block's shortcut read (its routed branch's input)
    auto compact = [&](const Block& bb, int ld) -> Result<void> {
        const size_t K = static_cast<size_t>(kept), T = static_cast<size_t>(t0);
        FP4_TRY(cu(cudaMemcpyAsync(R_, R_ + T * RS, K * RS * 2, cudaMemcpyDeviceToDevice, s), "dead end: kept rows"));
        if (ld > 0)
            FP4_TRY(cu(cudaMemcpyAsync(bmid_, bmid_ + T * static_cast<size_t>(ld), K * static_cast<size_t>(ld) * 2, cudaMemcpyDeviceToDevice, s),
                       "dead end: kept rows"));
        if (bb.ffn == Ffn::moe)
            FP4_TRY(cu(cudaMemcpyAsync(xs_, xs_ + T * kDim, K * kDim * 2, cudaMemcpyDeviceToDevice, s), "dead end: kept rows"));
        n = kept;
        return {};
    };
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
    // too (the DSA indexer) or a probe looks. Lever 67: the same for prompt_a8 2's int8 group rows when that product
    // is K8 (the App's settings, no trunk4): the read writes q8_ / xs8_.
    struct Codes {
        const k::A4To* a4 = nullptr;
        const k::Q8To* q8 = nullptr;
    };
    k::A4To a4to{};
    k::Q8To q8to{};
    auto a4_read = [&](size_t bj, bool ffn) -> Codes {
        if (!qfuse || bj >= end || !(t4_ || (a8_ && o_.prompt_a8 == 2))) return {};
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
        if (!m) return {};
        if (t4_ && m->is4() && m->bf.K == kDim) {
            a4to = k::A4To{a4q_, kA4Ld, a4u_, keep16};
            return {&a4to, nullptr};
        }
        if (qread8 && a8_ && o_.prompt_a8 == 2 && m->is8() && m->k8.K == kDim) {   // lin()'s codes: ldq = K, scales [n][K / 32]
            q8to = k::Q8To{q8_, kDim, xs8_, keep16};
            return {nullptr, &q8to};
        }
        return {};
    };
    auto a4_done = [&](const Codes& cd, const uint16_t* out) {
        if (cd.a4) a4_src_ = out;
        if (cd.q8) q8_src_ = out;
    };
    // qcore8: a mixer's wo is K8 under prompt_a8 2 with lin()'s layout (ldq = K, scales [n][K / 32]), so its producer
    // (the GDP core, the attention) writes the codes
    auto wo_codes = [&](const Linear& wo, int K) {
        return qfuse && qcore8 && a8_ && o_.prompt_a8 == 2 && wo.is8() && wo.k8.K == K;
    };
    // qcore4 (lever 47): DSA wo NVFP4 under prompt_t4x2, so the attention writes its A4 rows in lin()'s layout (kA4Ld,
    // a4u_)
    auto wo_codes4 = [&](const Linear& wo, int K) { return qfuse && qcore4 && t4_ && wo.is4() && wo.bf.K == K; };
    bool opened = false;   // the last write did the opening reads of this block
    for (size_t bi = static_cast<size_t>(W.first_block()); bi < end; ++bi) {
        const Block& b = c.blocks[bi];
        const BlockW& bw = W.blocks[bi];
        const bool cut = dead && bi + 1 == end;   // the dead end after this block's mixer core
        k::ReadTo q[2]{};
        if (!opened && !(ablate & 4)) {
            const Codes cd = a4_read(bi, false);
            FP4_TRY(cu(k::reads(R_, n, q, opening_reads(bi, q), s, cd.a4, cd.q8), "mixer and shortcut reads"));
            a4_done(cd, q[0].out);
        }
        mark("reads, writes");
        opened = false;
        // lever 57: the routed branch reads only the shortcut read xs_, written by now (04 section 5), and no buffer the
        // mixer or the shared expert touches (its expert rows in da16_, outside fproj_'s rows); the FFN write joins it
        const bool side = side_ && b.ffn == Ffn::moe;
        if (side) {
            FP4_TRY(cu(cudaEventRecord(ev_sfork_, s), "routed fork"));
            FP4_TRY(cu(cudaStreamWaitEvent(s3_, ev_sfork_), "routed fork"));
            FP4_TRY(routed_decode(b.moe, W.moe[static_cast<size_t>(b.moe)], n, p0, xs_, froute_, s3_));
            FP4_TRY(cu(cudaEventRecord(ev_sjoin_, s3_), "routed join"));
        }
        // lever 57b: a prompt chunk's routed branch in two parts on s3_. Its front reads only xs_ and its own buffers, so
        // it starts here, beside the mixer; its experts need their rows in fproj_, which the mixer's input product and
        // core read, so they start at the core's end (mixer_done), beside wo, the mixer write and the shared expert. Not
        // in the dead end's block, whose compaction moves xs_.
        const MoeW* pm = b.ffn == Ffn::moe ? &W.moe[static_cast<size_t>(b.moe)] : nullptr;
        const bool pbeside = pside && pm && !cut && pm->up.is8() && pm->up.k8.K == kLatent;
        if (pbeside) {
            FP4_TRY(cu(cudaEventRecord(ev_sfork_, s), "routed fork"));
            FP4_TRY(cu(cudaStreamWaitEvent(s3_, ev_sfork_), "routed fork"));
            FP4_TRY(routed_beside(*pm, n, xs_, froute_, s3_, true));
        }
        auto mixer_done = [&]() -> Result<void> {
            if (!pbeside) return {};
            FP4_TRY(cu(cudaEventRecord(ev_smix_, s), "mixer core done"));
            FP4_TRY(cu(cudaStreamWaitEvent(s3_, ev_smix_), "mixer core done"));
            FP4_TRY(routed_beside(*pm, n, xs_, froute_, s3_, false));
            return cu(cudaEventRecord(ev_sjoin_, s3_), "routed join");
        };
        if (b.kind == Mixer::gdp) {
            const GdpW& g = W.gdp[static_cast<size_t>(b.gdp)];
            probe_input(kInGdp, b.mixer, xa_, kDim);
            FP4_TRY(cu(lin(g.in, xa_, kDim, fproj_, kGdpIn, n, s), "GDP input product"));
            if (decode && (ablate & 65536)) FP4_TRY(cu(lin(g.in, xa_, kDim, fproj_, kGdpIn, n, s), "GDP input product"));   // timing only
            // keep_end: the inputs of the chunk's last 2 rows as the core reads them (bf16; f32 rows are rounded when read),
            // before the core and anything that takes fproj_'s rows after it (the dead end, lever 57b's experts)
            if (!decode && end_slot_ >= 0 && n >= kEndRows)
                FP4_TRY(cu(k::round_bf16(fproj_ + static_cast<size_t>(n - kEndRows) * kGdpIn, static_cast<size_t>(kEndRows) * kGdpIn,
                                         end_x(end_slot_, b.gdp), s),
                           "kept end rows"));
            if (packed)   // each piece's own last 2 rows
                for (const PackPart& pq : pk_)
                    if (pq.keep && pq.n >= kEndRows)
                        FP4_TRY(cu(k::round_bf16(fproj_ + static_cast<size_t>(pq.row0 + pq.n - kEndRows) * kGdpIn,
                                                 static_cast<size_t>(kEndRows) * kGdpIn, end_x(pq.slot, b.gdp), s),
                                   "kept end rows"));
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
            // qcore8 (lever 47's int8 twin): the gated norm writes GDP wo's int8 group rows (lin() then skips its pass),
            // the bf16 rows only for a probe
            // (not in the dead end's block: its kept rows move after the core, which needs the bf16 rows)
            const bool wo8 = !decode && !cut && wo_codes(g.wo, kGdpGate);
            if (wo8) {
                L.q8 = q8_, L.ld_q8 = kGdpGate, L.xs8 = xs8_;
                if (!probed) L.out16 = nullptr;
            }
            const char* const core_label = wo8 ? "GDP core (+ int8 rows)" : "GDP core";   // the profile tells the forms apart
            // decode: the state is loaded before the PDL wait (the row tables are host-written before the graph launch,
            // and only this layer's own kernel writes its state, once per step); NIBBLER_NANO_GDP_EARLY=0: after it, for A B runs
            static const bool early_on = [] { const char* e = std::getenv("NIBBLER_NANO_GDP_EARLY"); return !(e && e[0] == '0'); }();
            L.early = decode && early_on;
            if (decode && gsave_) {   // the lazy commit (gdp_lazy): pending rows replayed, a lazy window's rows staged
                L.stage = gsave_ + static_cast<size_t>(b.gdp) * static_cast<size_t>(drows_) * kGdpIn;
                L.ld_stage = kGdpIn;
                L.pend = reinterpret_cast<const gdp::Pend*>(wpend_);
            }
            if (decode && window == 1) {
                FP4_TRY(cu(gdp::decode(L, dstate_, n, s), "GDP core"));
            } else if (decode) {
                if (wide_)   // copy: the inputs of rows past the banks, for accept()'s replay (bf16: the bits the core reads)
                    FP4_TRY(cu(k::round_bf16(fproj_, static_cast<size_t>(n) * kGdpIn,
                                             gsave_ + static_cast<size_t>(b.gdp) * static_cast<size_t>(drows_) * kGdpIn, s),
                               "GDP inputs kept"));
                FP4_TRY(cu(gdp::window(L, reinterpret_cast<const gdp::Seq*>(wseq_), nseq, wout_, s), "GDP core"));
            } else if (packed) {
                // lever 78: a sequence per piece, side by side in one launch, each on its own state (kern/gdp: several
                // sequences per launch, each with the bits it has alone); a piece's in-chunk points cut only its own
                // sequence, launch x running every piece's x-th part (seq_ [x][piece], written by run_packed), and its
                // state after the part goes to the snapshot as run_snap's pieces do
                const int P = static_cast<int>(pk_.size());
                for (int x = 0; x <= pk_cuts_; ++x) {
                    FP4_TRY(cu(gdp::prompt(L, reinterpret_cast<const gdp::Seq*>(seq_ + 4 * P * x), P, s), core_label));
                    for (const PackPart& pq : pk_)
                        if (x < pq.nsnap)
                            FP4_TRY(cu(cudaMemcpyAsync(pq.snaps[static_cast<size_t>(x)].dst + static_cast<size_t>(b.gdp) * gdp::kStateBytes,
                                                       L.state_base + static_cast<size_t>(gstate(pq.slot)) * gdp::kStateFloats, gdp::kStateBytes,
                                                       cudaMemcpyDeviceToDevice, s),
                                       "snapshot inside the chunk"));
                }
            } else if (snap_n_ > 0) {
                // run_snap: the rows in pieces cut at the snapshots' rows, each piece's end state into its snapshot, the
                // next piece from it (the same values in seq_ for every layer of the chunk: launches still in flight
                // read the ones they were given)
                for (int x = 0, r0 = 0; x <= snap_n_; ++x) {
                    const int r1 = x < snap_n_ ? snap_in_[static_cast<size_t>(x)].rows : n;
                    int32_t* sq = seq_ + 4 * x;
                    sq[0] = r0, sq[1] = r1 - r0, sq[2] = gstate(slot), sq[3] = 0;
                    r0 = r1;
                }
                for (int x = 0; x <= snap_n_; ++x) {
                    FP4_TRY(cu(gdp::prompt(L, reinterpret_cast<const gdp::Seq*>(seq_ + 4 * x), 1, s), core_label));
                    if (x < snap_n_)
                        FP4_TRY(cu(cudaMemcpyAsync(snap_in_[static_cast<size_t>(x)].dst + static_cast<size_t>(b.gdp) * gdp::kStateBytes,
                                                   L.state_base + static_cast<size_t>(gstate(slot)) * gdp::kStateFloats, gdp::kStateBytes,
                                                   cudaMemcpyDeviceToDevice, s),
                                   "snapshot inside the chunk"));
                }
            } else {
                seq_[0] = 0, seq_[1] = n, seq_[2] = gstate(slot), seq_[3] = 0;
                FP4_TRY(cu(gdp::prompt(L, reinterpret_cast<const gdp::Seq*>(seq_), 1, s), core_label));
            }
            mark("gdp core");
            FP4_TRY(mixer_done());
            if (cut) {   // every row's state is in place; wo and what follows only for the kept rows
                if (kept == 0) break;
                FP4_TRY(compact(b, kGdpGate));
            }
            if (wo8) q8_src_ = bmid_;
            probe_input(kInGdpWo, b.mixer, bmid_, kGdpGate);
            FP4_TRY(cu(lin(g.wo, bmid_, kGdpGate, fout_, kDim, n, s), "GDP wo"));
            mark("gdp wo");
        } else {
            // the FFN read xf_ is free during the mixer: the indexer's LayerNorm goes there
            const bool need_q = decode || prompt_end > kTopK;
            probe_input(kInDsa, b.mixer, xa_, kDim);
            const Linear& wo = W.dsa[static_cast<size_t>(b.dsa)].wo;
            const bool wo8 = !decode && wo_codes(wo, kHeads * kHeadDim);
            const bool wo4 = !decode && wo_codes4(wo, kHeads * kHeadDim);
            const k::Q8To wq{q8_, kHeads * kHeadDim, xs8_, probed};
            const k::A4To w4{a4q_, kA4Ld, a4u_, probed};
            bool wrote4 = false;
            // the dead end: every row's caches, the attention (out at bmid_ row 0 on, its int8 / A4 rows too) only for
            // the kept rows
            FP4_TRY(attend(W.dsa[static_cast<size_t>(b.dsa)], b.dsa, n, decode, xa_, xf_, decode ? drow_ : prow_, need_q, cut ? t0 : 0,
                           wo8 ? &wq : nullptr, wo4 ? &w4 : nullptr, &wrote4));
            FP4_TRY(mixer_done());
            if (cut) {
                if (kept == 0) break;
                FP4_TRY(compact(b, 0));
            }
            if (wo8) q8_src_ = bmid_;
            if (wrote4) a4_src_ = bmid_;
            probe_input(kInDsaWo, b.mixer, bmid_, kHeads * kHeadDim);
            FP4_TRY(cu(lin(W.dsa[static_cast<size_t>(b.dsa)].wo, bmid_, kHeads * kHeadDim, fout_, kDim, n, s), "DSA wo"));
            mark("dsa wo");
        }
        FP4_TRY(probe_output(b.mixer, fout_, nullptr));
        // the FFN read (xf_: the MoE's routed branch reads xs_, so it may come this early), else the next opening reads
        int nq = 1;
        Codes a4{};
        if (b.ffn != Ffn::none) q[0] = {r3(bw.ffn_read), xf_}, a4 = a4_read(bi, true);
        else nq = opening_reads(bi + 1, q), opened = true, a4 = a4_read(bi + 1, false);
        if (!(ablate & 4)) {
            FP4_TRY(cu(k::write_read(R_, n, fout_, kDim, nullptr, 0, w3(bw.mix_write), q, nq, s, a4.a4, a4.q8), "mixer write"));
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
                FP4_TRY(cu(k::write_read(R_, n, fout_, kDim, nullptr, 0, w3(bw.ffn_write), q, nq, s, a4.a4, a4.q8), "FFN write"));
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
            if (side) {
                // the routed branch is on s3_ since the block's start: the shared expert here, then the join
                FP4_TRY(shared_decode(m, n, s));
                FP4_TRY(cu(cudaStreamWaitEvent(s, ev_sjoin_), "routed join"));
            } else if (fork_) {
                // the shared expert on the second stream, the routed branch on this one; they share no buffer
                FP4_TRY(cu(cudaEventRecord(ev_fork_, s), "fork"));
                FP4_TRY(cu(cudaStreamWaitEvent(s2_, ev_fork_), "fork"));
                FP4_TRY(shared_decode(m, n, s2_));
                FP4_TRY(routed_decode(b.moe, m, n, p0, xs_, froute_, s));
                FP4_TRY(cu(cudaEventRecord(ev_join_, s2_), "join"));
                FP4_TRY(cu(cudaStreamWaitEvent(s, ev_join_), "join"));
            } else {
                auto shared = [&]() -> Result<void> {
                    probe_input(kInShW1, b.ffn_tensors, xf_, kDim);
                    FP4_TRY(cu(lin(m.sh_w1, xf_, kDim, fproj_, kExpertHidden, n, s), "shared w1"));
                    mark("shared w1");
                    FP4_TRY(cu(act_lin(m.sh_w2, fproj_, kExpertHidden, fsh_, n, s, kInShW2, b.ffn_tensors), "shared act, w2"));
                    mark("shared w2");
                    return {};
                };
                // a prompt chunk runs the shared half first: with prompt_t4x2 and qfuse its w1 takes the A4 rows the
                // FFN read wrote (no bf16 rows: keep16 false), which the routed branch's latent up (an NVFP4 lin()
                // under trunk4) overwrites in a4q_ - after it, w1 quantized stale xf_ rows (other bits per chunk
                // history, found by nano_snap_test). The halves share no live buffer (a16_ lives inside routed()
                // only, the shared output is fsh_), so the order changes no other bits.
                if (decode) {
                    FP4_TRY(routed_decode(b.moe, m, n, p0, xs_, froute_, s));
                    FP4_TRY(shared());
                } else if (pbeside) {   // the routed branch is on s3_ (lever 57b)
                    FP4_TRY(shared());
                    FP4_TRY(cu(cudaStreamWaitEvent(s, ev_sjoin_), "routed join"));
                } else {
                    FP4_TRY(shared());
                    FP4_TRY(routed(b.moe, m, n, p0, xs_, froute_));
                }
            }
            if (decode && (ablate & 16384)) FP4_TRY(routed_decode(b.moe, m, n, p0, xs_, froute_, s));   // timing only: twice
            if (decode && (ablate & 32768)) {
                FP4_TRY(cu(lin(m.sh_w1, xf_, kDim, fproj_, kExpertHidden, n, s), "shared w1"));
                FP4_TRY(cu(act_lin(m.sh_w2, fproj_, kExpertHidden, fsh_, n, s), "shared act, w2"));
            }
            FP4_TRY(probe_output(b.ffn_sublayer, froute_, fsh_));
            nq = opening_reads(bi + 1, q), opened = true, a4 = a4_read(bi + 1, false);
            if (!(ablate & 4)) {
                FP4_TRY(cu(k::write_read(R_, n, froute_, kDim, fsh_, kDim, w3(bw.ffn_write), q, nq, s, a4.a4, a4.q8), "FFN write"));
                a4_done(a4, q[0].out);
            }
            if (ablate & 8192) FP4_TRY(cu(k::reads(R_, n, q, nq, s), "reads again"));   // timing only
            mark("reads, writes");
            FP4_TRY(probe_streams(b.ffn_sublayer));
        }
    }
    if (!W.has_head()) return {};   // a slice of the model for a test: no head
    if (dead && kept == 0) return {};   // the dead end left nothing to read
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
        const uint16_t* hx = xa_ + static_cast<size_t>(n - logit_rows) * kDim;
        if (packed) {   // lever 78: each piece's kept rows, one after the other in xf_ (free now), so the head reads its weights once
            int g = 0;
            for (const PackPart& q : pk_) {
                if (q.lr <= 0) continue;
                FP4_TRY(cu(cudaMemcpyAsync(xf_ + static_cast<size_t>(g) * kDim, xa_ + static_cast<size_t>(q.row0 + q.n - q.lr) * kDim,
                                           static_cast<size_t>(q.lr) * kDim * 2, cudaMemcpyDeviceToDevice, s),
                           "packed head rows"));
                g += q.lr;
            }
            hx = xf_;
            for (const PackPart& q : pk_)   // keep_end: each piece's last row's head input
                if (q.keep && q.lr > 0)
                    FP4_TRY(cu(cudaMemcpyAsync(endh_ + static_cast<size_t>(q.slot) * kDim, xa_ + static_cast<size_t>(q.row0 + q.n - 1) * kDim,
                                               kDim * 2ull, cudaMemcpyDeviceToDevice, s),
                               "kept end row"));
        }
        // logits rows already kept by earlier chunks of this run() stay in front
        FP4_TRY(cu(linear(W.head, hx, kDim, logits_ + static_cast<size_t>(lfill_) * kVocab, kVocab, logit_rows, s), "head"));
        if (!decode && end_slot_ >= 0)   // keep_end: the last row's head input (end_head's)
            FP4_TRY(cu(cudaMemcpyAsync(endh_ + static_cast<size_t>(end_slot_) * kDim, xa_ + static_cast<size_t>(n - 1) * kDim, kDim * 2ull,
                                       cudaMemcpyDeviceToDevice, s),
                       "kept end row"));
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
    const k::ExpertSet set{m.codes, m.scales, m.scale2, m.w1_chains, m.w2_chains, m.s2, m.esc, nullptr, m.ctab};
    uint16_t* y16 = reinterpret_cast<uint16_t*>(fy_);   // y as bf16 by pair: the value the combine reads
    if constexpr (profile::kFlash) {   // hVQ experts: decode's kernels, y as bf16 (the bits of routed_decode)
        const size_t pairs = static_cast<size_t>(rows_) * kExpertsPerToken;   // what the f16 buffers hold
        // whatever the number of rows: a read resumed from a snapshot (2 rows, engine.cpp kTailRest) must have a whole read's bits
        if (o_.prompt_moe8 && k::vq_has8(m.vq) && k::vq_pack8_bytes(P, 1) <= pairs * 2) {
            // x's rows and their units in lat16_, packed in y's place (w2 writes y after w1 has read x), h packed in a16_
            auto* xq = reinterpret_cast<uint8_t*>(lat16_);
            auto* xu = reinterpret_cast<float*>(xq + static_cast<size_t>(rows_) * kLatent);
            auto *xp = reinterpret_cast<uint8_t*>(y16), *h8 = reinterpret_cast<uint8_t*>(a16_);
            FP4_TRY(cu(k::vq_x8(flat_, grp_, P, xq, xu, xp, s), "latent E4M3 rows"));
            FP4_TRY(cu(k::vq_w1_8(m.vq, grp_, P, xp, xu, h8, s), "experts w1 (hVQ, FP8)"));
            FP4_TRY(cu(k::vq_w2_8(m.vq, grp_, P, h8, y16, s), "experts w2 (hVQ, FP8)"));
        } else {
            FP4_TRY(cu(k::gather_f16(flat_, kLatent, kLatent, nullptr, n, lat16_, s), "latent rounding"));
            FP4_TRY(cu(k::vq_w1(m.vq, grp_, P, lat16_, a16_, s), "experts w1 (hVQ)"));
            FP4_TRY(cu(k::vq_w2_16(m.vq, grp_, P, a16_, y16, s, w2_trim), "experts w2 (hVQ)"));
        }
        FP4_TRY(cu(k::moe_combine16(y16, wts_, n, m.lnorm, rn_, s), "latent combine"));
        probe_moe_input(kInLatUp, moe, n, rn_, kLatent, kLatent);
        FP4_TRY(cu(lin(m.up, rn_, kLatent, out, kDim, n, s), "latent up"));
        return {};
    }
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
                const int w1form = w1wide ? (w1defer ? k::kW1Defer : k::kW1Wide) : k::kW1Narrow;
                FP4_TRY(cu(k::experts_w1_grouped_a4q(set, grp_, xq, xu, hq, s, w1form),
                           w1form == k::kW1Defer ? "experts w1 (A4, A4 h)" : w1form == k::kW1Wide ? "experts w1 (A4, A4 h, tile_out at job end)"
                                                                                                : "experts w1 (A4, A4 h, 128 x 32)"));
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
    if (w_->ref_mx8()) {   // the reference stage: x and h as MXFP8 values (the release's W4A8 experts), in place
        FP4_TRY(cu(mx8_rows(true, lat16_, kLatent, lat16_, kLatent, kLatent, n, s), "latent as MXFP8 (ref_mx8)"));
        FP4_TRY(cu(k::experts_w1_grouped(set, grp_, lat16_, a16_, s), "experts w1"));
        FP4_TRY(cu(mx8_rows(true, a16_, kExpertHidden, a16_, kExpertHidden, kExpertHidden, P, s), "expert h as MXFP8 (ref_mx8)"));
        FP4_TRY(cu(k::experts_w2_grouped(set, grp_, a16_, y16, s), "experts w2"));
    } else if (moe_fused) {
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

// Lever 57b: routed()'s App form (prompt_moe4 + moe_sparse + w2a4, the combine writing latent up's int8 rows) on stream
// s beside the mixer and the shared expert, which use a16_ (fproj_'s start) and q8_ / xs8_ meanwhile. The back part
// runs once the mixer core is done: the expert rows and latent up's int8 rows then go behind the shared expert's w1
// rows in fproj_ (pside_hq ..). The same kernels on the same values: the same bits.
Result<void> Forward::routed_beside(const MoeW& m, int n, const uint16_t* xs, float* out, cudaStream_t s, bool front) {
    const int P = n * kExpertsPerToken;
    auto* xq = reinterpret_cast<uint8_t*>(lat16_);
    auto* xu = reinterpret_cast<float*>(xq + static_cast<size_t>(rows_) * k::kA4X);
    if (front) {
        FP4_TRY(cu(linear(m.gate, xs, kDim, fz_, kExperts, n, s), "router product"));
        FP4_TRY(cu(k::route(fz_, n, m.bias, pids_, wts_, s), "route"));
        FP4_TRY(cu(linear(m.down, xs, kDim, flat_, kLatent, n, s), "latent down"));
        FP4_TRY(cu(k::moe_group_build(pids_, P, grp_, s), "expert grouping"));
        return cu(k::experts_a4_x(flat_, n, xq, xu, s), "latent A4 rows");
    }
    auto* fb = reinterpret_cast<uint8_t*>(fproj_);
    uint8_t* hq = fb + pside_hq(rows_);
    auto* uq = reinterpret_cast<int8_t*>(fb + pside_uq(rows_));
    auto* uxs = reinterpret_cast<float*>(fb + pside_uxs(rows_));
    const k::ExpertSet set{m.codes, m.scales, m.scale2, m.w1_chains, m.w2_chains, m.s2, m.esc, nullptr, m.ctab};
    const int w1form = w1wide ? (w1defer ? k::kW1Defer : k::kW1Wide) : k::kW1Narrow;
    FP4_TRY(cu(k::experts_w1_grouped_a4q(set, grp_, xq, xu, hq, s, w1form), "experts w1 (A4, A4 h)"));
    const int tiles = std::min(P, kExperts + P / k::kGroupCols);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(fy_);
    FP4_TRY(cu(k::experts_w2_units_a4(set, grp_, tiles, hq, y16, s), "experts w2 (units, A4)"));
    FP4_TRY(cu(k::moe_combine16_g32(y16, wts_, n, m.lnorm, rn_, uq, uxs, s), "latent combine"));
    return cu(kern::prod8g_rows(m.up.k8, uq, kLatent, uxs, out, kDim, n, nullptr, s), "latent up");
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
    a.set = k::ExpertSet{m.codes, m.scales, m.scale2, m.w1_chains, m.w2_chains, m.s2, m.esc};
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

Result<void> Forward::routed_decode(int moe, const MoeW& m, int n, int p0, const uint16_t* xs, float* out, cudaStream_t s) {
    uint16_t* const a16 = da16_;
    const int P = n * kExpertsPerToken;
    // lever 1: latent down first, then the router product, then its choice, the grouping and the latent rounding in one
    // launch (k::route_group); the same values as route, latent down, rounding and grouping one by one
    const bool grouped = moe_grouped || o_.moe_sparse, rg = grouped && (fuse & 1);
    if (rg) {
        FP4_TRY(cu(linear(m.down, xs, kDim, flat_, kLatent, n, s), "latent down"));
        mark("moe latent down");
        if (!(ablate & 8)) {
            FP4_TRY(cu(linear(m.gate, xs, kDim, fz_, kExperts, n, s), "router product"));
            const bool lr = !(ablate & 2);   // timing only: without the rounding
            FP4_TRY(cu(k::route_group(fz_, n, m.bias, drids_, wts_, grp_, rticket_, s, lr ? flat_ : nullptr, lat16_), "route, grouping, rounding"));
            if (ablate & 128) FP4_TRY(cu(k::route_group(fz_, n, m.bias, drids_, wts_, grp_, rticket_, s, lr ? flat_ : nullptr, lat16_), "route, grouping, rounding"));
        }
        mark("moe router");
    } else {
        if (!(ablate & 8)) {
            FP4_TRY(cu(linear(m.gate, xs, kDim, fz_, kExperts, n, s), "router product"));
            FP4_TRY(cu(k::route(fz_, n, m.bias, drids_, wts_, s), "route"));
            if (ablate & 128) FP4_TRY(cu(k::route(fz_, n, m.bias, drids_, wts_, s), "route"));
        }
        mark("moe router");
        FP4_TRY(cu(linear(m.down, xs, kDim, flat_, kLatent, n, s), "latent down"));
        mark("moe latent down");
    }
    if (probe.router && moe >= 0) {
        std::vector<int32_t> ids(static_cast<size_t>(P));
        std::vector<float> wts(static_cast<size_t>(P));
        FP4_TRY(cu(cudaStreamSynchronize(s), "probe"));
        FP4_TRY(cu(cudaMemcpy(ids.data(), drids_, ids.size() * 4, cudaMemcpyDeviceToHost), "router ids"));
        FP4_TRY(cu(cudaMemcpy(wts.data(), wts_, wts.size() * 4, cudaMemcpyDeviceToHost), "router weights"));
        probe.router(moe, p0, n, ids.data(), wts.data());
    }
    if (!rg && !(ablate & 2)) FP4_TRY(cu(k::gather_f16(flat_, kLatent, kLatent, dseq_, n, lat16_, s), "latent rounding"));
    if (!rg && (ablate & 512)) FP4_TRY(cu(k::gather_f16(flat_, kLatent, kLatent, dseq_, n, lat16_, s), "latent rounding"));
    const k::ExpertSet set{m.codes, m.scales, m.scale2, m.w1_chains, m.w2_chains, m.s2, m.esc,
                           o_.moe_sparse && !(ablate & 1048576) ? m.alive : nullptr, m.ctab};
    if (grouped) {
        if (!rg && !(ablate & 2)) FP4_TRY(cu(k::moe_group_build(drids_, P, grp_, s), "expert grouping"));
        if (!rg && (ablate & 256)) FP4_TRY(cu(k::moe_group_build(drids_, P, grp_, s), "expert grouping"));
        mark("moe rounding, grouping");
        if constexpr (profile::kFlash) {   // hVQ experts (vq_moe.h), grouped by expert
            FP4_TRY(cu(k::vq_w1(m.vq, grp_, P, lat16_, a16, s), "experts w1 (hVQ)"));
        } else {
            if (!(ablate & 1)) FP4_TRY(cu(k::experts_w1_dec(set, grp_, P, lat16_, a16, s), "experts w1"));
            if (ablate & 131072) FP4_TRY(cu(k::experts_w1_dec(set, grp_, P, lat16_, a16, s), "experts w1"));   // timing only
        }
        mark("moe experts w1");
        if (probe.expert_h && moe >= 0) {
            FP4_TRY(cu(cudaStreamSynchronize(s), "probe"));
            probe.expert_h(moe, P, a16);
        }
        if constexpr (profile::kFlash) {
            FP4_TRY(cu(k::vq_w2(m.vq, grp_, P, a16, fy_, s, w2_trim), "experts w2 (hVQ)"));
        } else if (ablate & 1) {
        } else if (o_.moe_sparse) {
            FP4_TRY(cu(k::experts_w2_sparse_parts(set, grp_, P, a16, fparts_, s), "experts w2 (sparse)"));
            if (ablate & 262144) FP4_TRY(cu(k::experts_w2_sparse_parts(set, grp_, P, a16, fparts_, s), "experts w2 (sparse)"));
            if (fuse & 2) {   // lever 3: the parts' sum inside the combine
                mark("moe experts w2");
                if (!(ablate & 16)) FP4_TRY(cu(k::moe_combine_parts(fparts_, wts_, n, m.lnorm, rn_, s), "latent combine (parts)"));
                if (ablate & 2048) FP4_TRY(cu(k::moe_combine_parts(fparts_, wts_, n, m.lnorm, rn_, s), "latent combine (parts)"));
                mark("moe combine");
                probe_moe_input(kInLatUp, moe, n, rn_, kLatent, kLatent);
                FP4_TRY(cu(linear(m.up, rn_, kLatent, out, kDim, n, s), "latent up"));
                mark("moe latent up");
                return {};
            }
            if (!(ablate & 16)) FP4_TRY(cu(k::experts_w2_parts_sum(fparts_, fy_, P, s), "experts w2 parts"));
            if (ablate & 1024) FP4_TRY(cu(k::experts_w2_parts_sum(fparts_, fy_, P, s), "experts w2 parts"));
        } else {
            FP4_TRY(cu(k::experts_w2_dec(set, grp_, P, a16, fy_, s), "experts w2"));
        }
        mark("moe experts w2");
    } else {
        FP4_TRY(cu(k::experts_w1(set, drids_, P, lat16_, a16, s), "experts w1"));
        FP4_TRY(cu(k::experts_w2(set, drids_, P, a16, fy_, s), "experts w2"));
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
Result<void> Forward::attend(const DsaW& d, int layer, int n, bool decode, const uint16_t* x, uint16_t* xn, const dsa::Row* rows, bool need_q,
                             int t0, const k::Q8To* q8, const k::A4To* a4, bool* a4_done) {
    cudaStream_t s = s_;
    if (a4_done) *a4_done = false;
    t0 = std::clamp(t0, 0, n);   // decode: the draft head's pending rows (mtp_pass keep); the trunk's rows all attend
    // fork_: the indexer products (fidx_, xn) on the second stream beside the input product (fproj_, the NVFP4 scratch)
    cudaStream_t si = fork_ ? s2_ : s;
    if (fork_) {
        FP4_TRY(cu(cudaEventRecord(ev_fork_, s), "fork"));
        FP4_TRY(cu(cudaStreamWaitEvent(s2_, ev_fork_), "fork"));
    }
    // caches only: the k | v rows of the fused input product (wq's 4,096 rows are 8/9 of it), in their columns of fproj_
    Linear kv{};
    if (t0 >= n && row_view(d.in, kHeads * kHeadDim, 2 * kHeadDim, kv))
        FP4_TRY(cu(lin(kv, x, kDim, fproj_ + kHeads * kHeadDim, kDsaIn, n, s), "attention input product (k, v)"));
    else
        FP4_TRY(cu(lin(d.in, x, kDim, fproj_, kDsaIn, n, s), "attention input product"));
    mark("dsa in");
    FP4_TRY(cu(linear(d.idx_in, x, kDim, fidx_, kIdxLd, n, si), "indexer key product"));
    if (need_q && t0 < n) {   // queries of the rows that attend
        const size_t T = static_cast<size_t>(t0);
        FP4_TRY(cu(dsa::index_norm(x + T * kDim, kDim, d.idx_qn_w, d.idx_qn_b, xn + T * kDim, kDim, n - t0, si), "indexer norm"));
        FP4_TRY(cu(linear(d.idx_q, xn + T * kDim, kDim, fidx_ + T * kIdxLd + kIdxQ, kIdxLd, n - t0, si), "indexer query product"));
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
    if (t0 > 0) {   // rows 0 .. t0 - 1: K, V and the indexer key into the caches, one launch, no queries (dsa.h append)
        L.q = nullptr;
        L.k = fproj_ + kHeads * kHeadDim, L.ld_k = kDsaIn;
        L.v = fproj_ + kHeads * kHeadDim + kHeadDim, L.ld_v = kDsaIn;
        L.ik = fidx_, L.ld_ik = kIdxLd;
        L.iq = nullptr, L.iw = nullptr;
        FP4_TRY(cu(dsa::append(L, rows, t0, s), "attention (caches only)"));
    }
    int piece = decode ? std::min(dsa::kSplitRows, dsa_piece_) : dsa_piece_;
    if (const int na = n - t0; !decode && dsa_ppiece_ > 0 && dsa_big && na > dsa_piece_) {
        // the dead tail of the work region (create()): launches of up to dsa_ppiece_ rows, the attending rows cut evenly
        L.sc = psc_;
        const int np = (na + dsa_ppiece_ - 1) / dsa_ppiece_;
        piece = std::min(dsa_ppiece_, ((na + np - 1) / np + 31) / 32 * 32);
    }
    // kern/dsa's prompt launches take the rows of one sequence (its pass 1 reads a tile's keys once for 32 rows): a
    // packed chunk's pieces (lever 78) get launches of their own, each with the bits it has alone (the plan depends
    // only on the row's list)
    const auto launch_rows = [&](int r0) {
        int m = std::min(piece, n - r0);
        if (!decode)
            for (int r = r0 + 1; r < r0 + m; ++r)
                if (rows[r].base != rows[r0].base) {
                    m = r - r0;
                    break;
                }
        return m;
    };
    // a4 (qcore4): only where every launch runs one CTA per row (a split launch, few rows, cannot see its row's other
    // heads) and a CTA holds all of the row (not Flash: dsa::kRowCodes); else none writes them and lin() quantizes the
    // bf16 rows
    bool a4ok = dsa::kRowCodes && a4 && !decode && !q8;
    for (int r0 = t0, m = 0; a4ok && r0 < n; r0 += m) {
        m = launch_rows(r0);
        a4ok = !dsa::prompt_split(m, L.sc);
    }
    for (int r0 = t0, m = 0; r0 < n; r0 += m) {
        m = launch_rows(r0);
        const float* q = fproj_ + static_cast<size_t>(r0) * kDsaIn;
        const float* ix = fidx_ + static_cast<size_t>(r0) * kIdxLd;
        L.q = q, L.ld_q = kDsaIn;
        L.k = q + kHeads * kHeadDim, L.ld_k = kDsaIn;
        L.v = q + kHeads * kHeadDim + kHeadDim, L.ld_v = kDsaIn;
        L.ik = ix, L.ld_ik = kIdxLd;
        L.iw = ix + kIdxW, L.ld_iw = kIdxLd;
        L.iq = ix + kIdxQ, L.ld_iq = kIdxLd;
        L.out16 = bmid_ + static_cast<size_t>(r0 - t0) * kHeads * kHeadDim, L.ld_out16 = kHeads * kHeadDim;
        if (q8) {   // rows as out16's: from row 0 on for the rows that attend
            if (!q8->keep16) L.out16 = nullptr;
            L.q8 = q8->q + static_cast<size_t>(r0 - t0) * static_cast<size_t>(q8->ldq), L.ld_q8 = q8->ldq;
            L.xs8 = q8->s + static_cast<size_t>(r0 - t0) * (kHeads * kHeadDim / 32);
        }
        if (a4ok) {   // the same rows
            if (!a4->keep16) L.out16 = nullptr;
            L.a4 = a4->q + static_cast<size_t>(r0 - t0) * static_cast<size_t>(a4->ldq), L.ld_a4 = a4->ldq;
            L.a4u = a4->u + (r0 - t0);
        }
        dsa::Marks dm;
        L.marks = !decode && g_prof ? prof_dsa_marks(dm) : nullptr;
        if (decode) FP4_TRY(cu(dsa::decode(L, rows + r0, m, o_.max_context, s), "attention"));
        else {
            // Prompt passes run eagerly and their row tables are host-mapped, written by the host before the pass
            // (pass, mtp_chunk, mtp_pend, snapshot), so the launch's ctx_cap can be its rows' largest position + 1
            // instead of the whole context: the score passes then size their grids by the keys there are, and a
            // launch whose rows see at most 6,144 keys runs one selection round instead of six. No bits change
            // (kern/dsa: the plan depends only on the row's list). Measured (kern_dsa_tests pspeed): a 3,000-token
            // prompt at a 131,072 context 2.58-2.63 -> 2.48-2.50 ms per layer (-4.5 %, the selection rounds); 8,192-row
            // chunks at 32K / 64K no change (what pays there is the launch size, psc_ above).
            int cap = o_.max_context;
            if (dsa_cap) {
                int hi = -1;
                for (int r = r0; r < r0 + m; ++r) hi = std::max(hi, rows[r].pos);
                if (hi >= 0) cap = std::min(cap, hi + 1);
            }
            const cudaError_t e = dsa::prompt(L, rows + r0, m, cap, s);
            if (L.marks) prof_dsa_done(cap > dsa::kTopK, dsa::prompt_split(m, L.sc), L.sc.zeroed, a4ok);
            FP4_TRY(cu(e, q8 ? "attention (+ int8 rows)" : a4ok ? "attention (+ A4 rows)" : "attention"));
        }
    }
    mark("dsa attention");
    if (a4_done) *a4_done = a4ok;
    return {};
}

// ------------------------------------------------------------------------------------------------ MTP head

// 07 section 4: e = RMSNorm(embedding), hn = RMSNorm(h), x = mtp_linear [e ; hn]; attention on RMSNorm(x) with the
// head's own cache; res = att + x; u = routed(RMSNorm(x)) + shared(RMSNorm(res)) (Flash: routed(RMSNorm(res)) too); out = RMSNorm(u + res); logits =
// the trunk's head on out. BF16 between the steps, as the trunk.
// keep (decode): only the last `keep` rows are drafted from; the ones before them write their K, V and indexer key into the head's
// cache and nothing else is computed for them. The outputs are then rows 0 .. keep - 1. -1: every row.
Result<void> Forward::mtp_pass(int n, bool decode, const uint16_t* c2, bool head, bool need_q, int keep) {
    const Weights& W = *w_;
    const MtpW& M = W.mtp;
    cudaStream_t s = s_;
    k::NormRows e{};
    e.c = W.embed, e.ldc = kDim, e.c_rows = mids_, e.w1 = M.norm_e, e.o1 = mcat_, e.ld1 = 2 * kDim;
    FP4_TRY(cu(k::norm_rows(e, n, s), "MTP embedding norm"));
    k::NormRows h{};
    h.c = mh_, h.ldc = kDim, h.c_rows = mhsrc_, h.c2 = c2, h.w1 = M.norm_h, h.o1 = mcat_ + kDim, h.ld1 = 2 * kDim;
    const bool adapt = head && ad_.R > 0 && n <= ad_.rows;
    const int t0 = decode && keep >= 0 && keep < n && !adapt ? n - keep : 0;
    const size_t T = static_cast<size_t>(t0) * kDim;
    if (adapt) h.w2 = ad_.ones, h.o2 = ad_.cat + kDim, h.ld2 = 2 * kDim;
    FP4_TRY(cu(k::norm_rows(h, n, s), "MTP hidden norm"));
    FP4_TRY(cu(linear(M.proj, mcat_, 2 * kDim, fout_, kDim, n, s), "MTP input product"));
    static const bool dumping = std::getenv("NIBBLER_NANO_MTP_DUMP") != nullptr;   // the dump needs every row's output
    if (!decode && !head && dead_end && !dumping) {
        // the dead end (forward.h dead_end): rows over prompt rows (or pending rows whose tokens are known) only fill the
        // head's cache; the attention output, wo, the residual, the experts and the output norm are what a draft reads
        // (draft() runs its rows itself, with the head). So the attention norm alone, then K, V and the indexer key.
        k::NormRows a{};
        a.a = fout_, a.lda = kDim, a.w1 = M.attn_norm, a.o1 = ma_, a.ld1 = kDim;
        FP4_TRY(cu(k::norm_rows(a, n, s), "MTP attention norm"));
        return attend(M.attn, kDsaLayers, n, false, ma_, mf_, mrow_, false, n);
    }
    k::NormRows x{};
    x.a = fout_, x.lda = kDim, x.sum = mx_, x.lds = kDim, x.w1 = M.attn_norm, x.o1 = ma_, x.ld1 = kDim;
    if constexpr (profile::kMtpShortcut) x.w2 = M.short_norm, x.o2 = mr_, x.ld2 = kDim;
    FP4_TRY(cu(k::norm_rows(x, n, s), "MTP block input norms"));
    FP4_TRY(attend(M.attn, kDsaLayers, n, decode, ma_, mf_, mrow_, need_q, t0));   // mf_ is written only after it
    n -= t0;
    FP4_TRY(cu(linear(M.attn.wo, bmid_, kHeads * kHeadDim, fout_, kDim, n, s), "MTP attention wo"));
    k::NormRows r{};
    r.a = fout_, r.lda = kDim, r.c = mx_ + T, r.ldc = kDim, r.sum = mres_, r.lds = kDim, r.w1 = M.ffn_norm, r.o1 = mf_, r.ld1 = kDim;
    FP4_TRY(cu(k::norm_rows(r, n, s), "MTP residual"));
    // The routed branch's input: shortcut_moe_pre_norm(x) (Nano), or ffn_norm(x + attention) as the shared expert's
    // (Flash: no shortcut in the MTP block, profile.h).
    const uint16_t* rin = profile::kMtpShortcut ? mr_ + T : mf_;
    if (decode) FP4_TRY(routed_decode(-1, M.moe, n, 0, rin, froute_, s));
    else FP4_TRY(routed(-1, M.moe, n, 0, rin, froute_));
    FP4_TRY(cu(linear(M.moe.sh_w1, mf_, kDim, fproj_, kExpertHidden, n, s), "MTP shared w1"));
    FP4_TRY(cu(k::sqrelu(fproj_, kExpertHidden, n, kExpertHidden, bmid_, kExpertHidden, M.moe.sh_w2.is4(), s), "MTP shared act"));
    FP4_TRY(cu(linear(M.moe.sh_w2, bmid_, kExpertHidden, fsh_, kDim, n, s, M.moe.sh_w2.is4()), "MTP shared w2"));
    k::NormRows o{};
    o.a = froute_, o.lda = kDim, o.b = fsh_, o.ldb = kDim, o.c = mres_, o.ldc = kDim, o.w1 = M.out_norm, o.o1 = mout_, o.ld1 = kDim;
    FP4_TRY(cu(k::norm_rows(o, n, s), "MTP output norm"));
    if (!head) return {};
    const uint16_t* mo = mout_;   // what the output head reads
    if (adapt) {
        k::NormRows m{};
        m.c = mout_, m.ldc = kDim, m.w1 = ad_.ones, m.o1 = ad_.cat, m.ld1 = 2 * kDim;
        FP4_TRY(cu(k::norm_rows(m, n, s), "draft adapter norm"));
        FP4_TRY(cu(kern::prod_rows(ad_.A, kern::XFmt::x16, ad_.cat, 2 * kDim, ad_.y, 2 * ad_.R, n, nullptr, s), "draft adapter in"));
        FP4_TRY(cu(k::adapter_gate(ad_.y, 2 * ad_.R, ad_.bias, ad_.R, n, ad_.z, ad_.R, s), "draft adapter gate"));
        FP4_TRY(cu(kern::prod_rows(ad_.B, kern::XFmt::x16, ad_.z, ad_.R, ad_.d, kDim, n, nullptr, s), "draft adapter out"));
        FP4_TRY(cu(k::adapter_add(mout_, ad_.d, kDim, n, ad_.out, s), "draft adapter sum"));
        mo = ad_.out;
    }
    if (!hot_ids_.empty()) {   // argmax over the hot ids: an index into hot_ids_ (draft() maps it)
        const int H = static_cast<int>(hot_ids_.size());
        if (hotr_.w && n <= drows_ && n * k::kReducedDraft <= o_.head_screen && n <= 128) {   // the reduced screen, its best rescored
            constexpr int C = k::kReducedDraft;
            const int ldr = W.screen.bx.M;
            FP4_TRY(cu(kern::prod_rows(W.screen.bx, kern::XFmt::x16, mo, kDim, hxr_, ldr, n, nullptr, s), "MTP head basis"));
            FP4_TRY(cu(kern::prod_rows(hotr_, kern::XFmt::f32, hxr_, ldr, logits_, H, n, nullptr, s, true, hx16_), "MTP hot head (reduced)"));
            FP4_TRY(cu(k::reduced_draft_pick(logits_, H, H, n, hxr_, ldr, C, hlist_, s), "MTP hot head ranks"));
            FP4_TRY(cu(k::gather_rows8(hot_.k8, hlist_, n * C, hgw_, hgs_, s), "MTP hot head rows"));
            k::ScreenSegs g;
            for (int i = 0; i < n; ++i) {
                const size_t at = static_cast<size_t>(i) * C;
                const kern::K8Matrix m{C, kDim, hot_.k8.chains, hgw_ + at * kDim, hgs_ + at};
                FP4_TRY(cu(kern::prod8(m, kern::XFmt::x16, mo + static_cast<size_t>(i) * kDim, kDim, hz_ + at, C, 1, nullptr, s, i > 0),   // the first waits for the gather
                           "MTP hot head rescoring"));
                g.row[i] = i, g.cnt[i] = C, g.off[i] = i * C, g.lo[i] = 0;
            }
            g.n = n;
            FP4_TRY(cu(k::screen_scatter(hz_, hlist_, C, g, logits_, H, s), "MTP hot head scatter"));
        } else {
            FP4_TRY(cu(linear(hot_, mo, kDim, logits_, H, n, s), "MTP hot head"));
        }
        FP4_TRY(cu(o_.mtp_prob ? k::argmax_p(logits_, H, n, H, amax_, aprob_, s) : k::argmax(logits_, H, n, H, amax_, s), "MTP argmax"));
        return {};
    }
    if (hx16_ && n <= drows_ && !W.screen.reduced()) {   // head_screen: the screen's argmax (a draft only changes the speed; the K8 head is in host memory)
        FP4_TRY(cu(k::screen_prep(mo, n, hx16_, hxn_, hcount_, s), "MTP head screen rows"));
        FP4_TRY(cu(k::screen_product(W.screen, hx16_, n, logits_, kVocab, s), "MTP head screen"));
    } else {
        FP4_TRY(cu(linear(W.head, mo, kDim, logits_, kVocab, n, s), "MTP head"));
    }
    FP4_TRY(cu(o_.mtp_prob ? k::argmax_p(logits_, kVocab, n, kVocab, amax_, aprob_, s) : k::argmax(logits_, kVocab, n, kVocab, amax_, s), "MTP argmax"));
    return {};
}

Result<void> Forward::load_adapter(const char* file) {
    FILE* f = std::fopen(file, "rb");
    if (!f) return fail("draft adapter: cannot open {}", file);
    struct Close { FILE* f; ~Close() { std::fclose(f); } } close{f};
    int32_t head[4] = {};   // "DAD1", hidden width, R, 0
    if (std::fread(head, 4, 4, f) != 4 || head[0] != 0x31444144 || head[1] != kDim || head[2] < 64 || head[2] > 2048 || head[2] % 64) return fail("draft adapter: {} is none of this model", file);
    const size_t R = static_cast<size_t>(head[2]), D = kDim, n = static_cast<size_t>(std::min(drows_, 128));
    const size_t part[] = {2 * R * 2 * D * 2, D * R * 2, 2 * R * 4, D * 2, n * 2 * D * 2, n * R * 2, n * D * 2, n * 2 * R * 4, n * D * 4};
    size_t at[10] = {};
    for (int i = 0; i < 9; ++i) at[i + 1] = align_up(at[i] + part[i]);
    std::vector<uint8_t> host(at[3] + part[3]);
    for (int i = 0; i < 3; ++i)
        if (std::fread(host.data() + at[i], 1, part[i], f) != part[i]) return fail("draft adapter: {} is short", file);
    for (size_t i = 0; i < D; ++i) reinterpret_cast<uint16_t*>(host.data() + at[3])[i] = 0x3F80;   // bf16 1
    uint8_t* p = nullptr;   // lives as long as the process
    FP4_TRY(cu(cudaMalloc(&p, at[9]), "draft adapter memory"));
    FP4_TRY(cu(cudaMemcpy(p, host.data(), host.size(), cudaMemcpyHostToDevice), "draft adapter weights"));
    ad_.A.M = 2 * static_cast<int>(R), ad_.A.K = 2 * kDim, ad_.A.chains = 4, ad_.A.w = p;
    ad_.B.M = kDim, ad_.B.K = static_cast<int>(R), ad_.B.chains = 1, ad_.B.w = p + at[1];
    ad_.bias = reinterpret_cast<const float*>(p + at[2]), ad_.ones = reinterpret_cast<uint16_t*>(p + at[3]);
    ad_.cat = reinterpret_cast<uint16_t*>(p + at[4]), ad_.z = reinterpret_cast<uint16_t*>(p + at[5]), ad_.out = reinterpret_cast<uint16_t*>(p + at[6]);
    ad_.y = reinterpret_cast<float*>(p + at[7]), ad_.d = reinterpret_cast<float*>(p + at[8]);
    ad_.rows = static_cast<int>(n), ad_.R = static_cast<int>(R);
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

// NIBBLER_NANO_MTP_DUMP_DEEP=<file>: the head's outputs further down a draft chain over the text's own tokens, as draft() makes
// them (decode form, h: the head's own output one row before). Chains of depth 2 .. 5 start at every 4th row; per row int32 the
// main dump's row at that position, int32 depth, bf16 [kDim] output. A pass takes chains far apart, and their rows' cache entries
// are written again from the trunk's h behind it, so that a chain reads what it would read in decode.
Result<void> Forward::mtp_dump_deep(int slot, int f, int m, int k0, int p, const int32_t* ids) {
    static std::FILE* const file = std::getenv("NIBBLER_NANO_MTP_DUMP_DEEP") ? std::fopen(std::getenv("NIBBLER_NANO_MTP_DUMP_DEEP"), "ab") : nullptr;
    constexpr int kDepth = 5, kStride = 4;
    const size_t si = static_cast<size_t>(slot);
    const int starts = (m - f - kDepth) / kStride;   // chain c starts at row f + c * kStride
    if (!file || starts < 1) return {};
    std::vector<uint16_t> first(static_cast<size_t>(m) * kDim), o(static_cast<size_t>(drows_) * kDim);
    FP4_TRY(cu(cudaMemcpy(first.data(), mout_, first.size() * 2, cudaMemcpyDeviceToHost), "MTP deep dump"));
    const int passes = (starts + drows_ - 1) / drows_;
    auto pass = [&](int lane, int d, bool trunk) -> Result<int> {   // row d of every chain of the lane
        int n = 0;
        for (int c = lane; c < starts; c += passes, ++n) {
            const int k = k0 + f + c * kStride + d - 1;
            mids_[n] = ids[k - p + 1];
            mhsrc_[n] = trunk ? -1 - (k - p) : -1 - n;
            mrow(n, slot, mpos_[si] + k);
        }
        FP4_TRY(mtp_pass(n, true, trunk ? xa_ : mout_, false));
        FP4_TRY(cu(cudaStreamSynchronize(s_), "MTP deep dump pass"));
        return n;
    };
    for (int lane = 0; lane < passes; ++lane) {
        int n = 0;
        for (int c = lane; c < starts; c += passes, ++n)
            std::copy_n(first.data() + static_cast<size_t>(f + c * kStride) * kDim, kDim, o.data() + static_cast<size_t>(n) * kDim);
        FP4_TRY(cu(cudaMemcpy(mout_, o.data(), static_cast<size_t>(n) * kDim * 2, cudaMemcpyHostToDevice), "MTP deep dump"));
        for (int d = 2; d <= kDepth; ++d) {
            const auto r = pass(lane, d, false);
            if (!r) return std::unexpected(r.error());
            FP4_TRY(cu(cudaMemcpy(o.data(), mout_, static_cast<size_t>(n) * kDim * 2, cudaMemcpyDeviceToHost), "MTP deep dump"));
            for (int i = 0; i < n; ++i) {
                const int32_t at[2] = {static_cast<int32_t>(dumped_ + (lane + i * passes) * kStride + d - 1), d};
                std::fwrite(at, 4, 2, file);
                std::fwrite(o.data() + static_cast<size_t>(i) * kDim, 2, kDim, file);
            }
        }
        for (int d = 2; d <= kDepth; ++d) {
            const auto r = pass(lane, d, true);
            if (!r) return std::unexpected(r.error());
        }
    }
    std::fflush(file);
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
        // NIBBLER_NANO_MTP_DUMP=<file> (training data for the drafts): per prompt row int32 position, int32 the token after it, the
        // trunk's h and the MTP head's output there (bf16 [kDim] each, both as the output head reads them)
        static std::FILE* const dump = std::getenv("NIBBLER_NANO_MTP_DUMP") ? std::fopen(std::getenv("NIBBLER_NANO_MTP_DUMP"), "ab") : nullptr;
        if (dump) {
            std::vector<uint16_t> h(static_cast<size_t>(m) * kDim), o(h.size());
            const int f = std::max(0, p - k0);   // rows of earlier chunks: h is not in xa_
            if (m > f) {
                FP4_TRY(cu(cudaMemcpy(h.data(), xa_ + static_cast<size_t>(k0 + f - p) * kDim, static_cast<size_t>(m - f) * kDim * 2, cudaMemcpyDeviceToHost), "MTP dump"));
                FP4_TRY(cu(cudaMemcpy(o.data(), mout_ + static_cast<size_t>(f) * kDim, static_cast<size_t>(m - f) * kDim * 2, cudaMemcpyDeviceToHost), "MTP dump"));
            }
            for (int r = f; r < m; ++r) {
                const int32_t at[2] = {static_cast<int32_t>(mpos_[si]) + k0 + r, ids[k0 + r - p + 1]};
                std::fwrite(at, 4, 2, dump);
                std::fwrite(h.data() + static_cast<size_t>(r - f) * kDim, 2, kDim, dump);
                std::fwrite(o.data() + static_cast<size_t>(r - f) * kDim, 2, kDim, dump);
            }
            std::fflush(dump);
            FP4_TRY(mtp_dump_deep(slot, f, m, k0, p, ids));
            dumped_ += std::max(0, m - f);
        }
    }
    mpos_[si] += total;
    pend_[si] = 0;
    return mtp_pend(slot, n - 1, 1, ids + (n - 1));
}

// mtp_chunk of every piece of a packed chunk (lever 78), their rows side by side in passes of up to rows_ rows: a head
// row's cache entry comes from its own token and h alone (the products row by row, kern/dsa's appends per row, its
// prompt launches per piece in attend()), so the grouping of the rows changes no bits.
Result<void> Forward::mtp_packed() {
    int m = 0, end = 0;
    auto flush = [&]() -> Result<void> {
        if (m == 0) return {};
        FP4_TRY(mtp_pass(m, false, xa_, false, end > kTopK));
        FP4_TRY(cu(cudaStreamSynchronize(s_), "MTP chunk (packed)"));   // the tables are rewritten for the next pass
        m = 0, end = 0;
        return {};
    };
    for (const PackPart& q : pk_) {
        const size_t si = static_cast<size_t>(q.slot), base = si * static_cast<size_t>(wmax_);
        const int p = pend_[si], total = p + q.n - 1;
        const int32_t* ids = pk_ids_.data() + q.row0;
        for (int k = 0; k < total; ++k) {
            if (m == rows_) FP4_TRY(flush());
            if (k < p) {
                mhsrc_[m] = static_cast<int32_t>(base) + k;
                mids_[m] = k + 1 < p ? ptok_[base + static_cast<size_t>(k)] : ids[0];
            } else {
                mhsrc_[m] = -1 - (q.row0 + k - p);
                mids_[m] = ids[k - p + 1];
            }
            mrow(m, q.slot, mpos_[si] + k);
            end = std::max(end, mpos_[si] + k + 1);
            ++m;
        }
    }
    FP4_TRY(flush());
    for (const PackPart& q : pk_) {
        const size_t si = static_cast<size_t>(q.slot);
        mpos_[si] += pend_[si] + q.n - 1;
        pend_[si] = 0;
        FP4_TRY(mtp_pend(q.slot, q.row0 + q.n - 1, 1, pk_ids_.data() + q.row0 + q.n - 1));
    }
    return {};
}

// ------------------------------------------------------------------------------------------------ hot id ring

void Forward::hot_put(int32_t id) {
    const int r = hot_ring_at_;
    hot_in_[static_cast<size_t>(hot_ids_[static_cast<size_t>(r)])] = 0;
    hot_ids_[static_cast<size_t>(r)] = id;
    hot_in_[static_cast<size_t>(id)] = 1;
    hot_dirty_[static_cast<size_t>((r - hot_ring0_) / 16)] = 1;
    hot_dirty_any_ = true;
    hot_ring_at_ = r + 1 < hot_ring0_ + hot_ring_n_ ? r + 1 : hot_ring0_;
    ++hstats_.noted;
}

void Forward::hot_note(std::span<const int32_t> ids) {
    if (hot_ring_n_ == 0) return;
    // the last ring / 2 distinct ids outside the set, from the end back (marked 2 while collected), then put in from the
    // oldest so that the nearest the end stay longest
    const size_t cap = static_cast<size_t>(hot_ring_n_ / 2);
    std::vector<int32_t> pick;
    for (size_t k = ids.size(); k-- > 0 && pick.size() < cap;) {
        const int32_t id = ids[k];
        if (id < 0 || id >= kVocab || hot_in_[static_cast<size_t>(id)]) continue;
        hot_in_[static_cast<size_t>(id)] = 2;
        pick.push_back(id);
    }
    for (size_t k = pick.size(); k-- > 0;) {
        hot_in_[static_cast<size_t>(pick[k])] = 0;
        hot_put(pick[k]);
    }
}

void Forward::hot_reset() {
    if (hot_ring_n_ == 0) return;
    for (int r = hot_ring0_; r < hot_ring0_ + hot_ring_n_; ++r) hot_in_[static_cast<size_t>(hot_ids_[static_cast<size_t>(r)])] = 0;
    for (int r = hot_ring0_; r < hot_ring0_ + hot_ring_n_; ++r) {
        const int32_t id = hot_tail_[static_cast<size_t>(r - hot_ring0_)];
        hot_ids_[static_cast<size_t>(r)] = id;
        hot_in_[static_cast<size_t>(id)] = 1;
    }
    std::fill(hot_dirty_.begin(), hot_dirty_.end(), uint8_t{1});
    hot_dirty_any_ = true;
    hot_ring_at_ = hot_ring0_;
}

Result<void> Forward::hot_flush() {
    if (!hot_dirty_any_) return {};
    const size_t r0 = static_cast<size_t>(hot_ring0_);
    // the ring's ids (4 KB at 1,024 rows) in one copy, then one gather per run of dirty groups: the ring fills in order,
    // so the rows put in since the last draft are one run, two where it wrapped. The source is pinned (a pageable one
    // can hold the host until the stream reaches the copy). Its last copy is done long before: every flush is followed
    // by a draft pass that ends in a stream sync, so the event wait returns at once; it keeps the buffer safe if that
    // sync ever goes.
    const size_t bytes = static_cast<size_t>(hot_ring_n_) * 4;
    FP4_TRY(cu(cudaEventSynchronize(ev_hot_), "hot ring ids"));
    std::memcpy(hot_pin_, hot_ids_.data() + r0, bytes);
    FP4_TRY(cu(cudaMemcpyAsync(hot_dids_ + r0, hot_pin_, bytes, cudaMemcpyHostToDevice, s_), "hot ring ids"));
    FP4_TRY(cu(cudaEventRecord(ev_hot_, s_), "hot ring ids"));
    const int G = hot_ring_n_ / 16;
    for (int g = 0; g < G;) {
        if (!hot_dirty_[static_cast<size_t>(g)]) {
            ++g;
            continue;
        }
        int e = g;
        while (e < G && hot_dirty_[static_cast<size_t>(e)]) hot_dirty_[static_cast<size_t>(e++)] = 0;
        const size_t row = r0 + static_cast<size_t>(g) * 16;
        const int n = (e - g) * 16;
        if (hot_w8_) FP4_TRY(cu(k::gather_rows8(w_->head.k8, hot_dids_ + row, n, hot_w8_ + row * kDim, hot_s8_ + row, s_), "hot ring rows"));
        else FP4_TRY(cu(k::gather_rows16(static_cast<const uint16_t*>(w_->head.bf.w), kDim, hot_dids_ + row, n, hot_w16_ + row * kDim, s_), "hot ring rows"));
        hstats_.rows += n;
        g = e;
    }
    hot_dirty_any_ = false;
    ++hstats_.flushes;
    return {};
}

Result<bool> Forward::hot_check() {
    if (hot_ring_n_ == 0) return true;
    FP4_TRY(hot_flush());
    const size_t n = static_cast<size_t>(hot_ring_n_), r0 = static_cast<size_t>(hot_ring0_);
    const size_t row_bytes = hot_w8_ ? static_cast<size_t>(kDim) : static_cast<size_t>(kDim) * 2;
    const size_t bytes = n * row_bytes + (hot_w8_ ? n * 4 : 0);
    void* tmp = nullptr;
    FP4_TRY(cu(cudaMalloc(&tmp, bytes), "hot check"));
    auto* t8 = static_cast<uint8_t*>(tmp);
    cudaError_t e = hot_w8_ ? k::gather_rows8(w_->head.k8, hot_dids_ + r0, static_cast<int>(n), t8, reinterpret_cast<float*>(t8 + n * row_bytes), s_)
                            : k::gather_rows16(static_cast<const uint16_t*>(w_->head.bf.w), kDim, hot_dids_ + r0, static_cast<int>(n),
                                               static_cast<uint16_t*>(tmp), s_);
    std::vector<uint8_t> want(bytes), have(bytes);
    std::vector<int32_t> ids(n);
    if (e == cudaSuccess) e = cudaMemcpyAsync(want.data(), tmp, bytes, cudaMemcpyDeviceToHost, s_);
    const uint8_t* rows = hot_w8_ ? hot_w8_ + r0 * row_bytes : reinterpret_cast<const uint8_t*>(hot_w16_ + r0 * kDim);
    if (e == cudaSuccess) e = cudaMemcpyAsync(have.data(), rows, n * row_bytes, cudaMemcpyDeviceToHost, s_);
    if (e == cudaSuccess && hot_w8_) e = cudaMemcpyAsync(have.data() + n * row_bytes, hot_s8_ + r0, n * 4, cudaMemcpyDeviceToHost, s_);
    if (e == cudaSuccess) e = cudaMemcpyAsync(ids.data(), hot_dids_ + r0, n * 4, cudaMemcpyDeviceToHost, s_);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s_);
    cudaFree(tmp);
    FP4_TRY(cu(e, "hot check"));
    return want == have && std::equal(ids.begin(), ids.end(), hot_ids_.begin() + static_cast<std::ptrdiff_t>(r0));
}

Result<void> Forward::draft(std::span<const int> slots, std::span<const int32_t> next, int depth, std::span<int32_t> out, std::span<float> prob,
                            const std::function<bool(int, int, float)>& more, std::span<int> made,
                            const std::function<int(int, int, const float*, int, float*)>& pick) {
    const int ns = static_cast<int>(slots.size());
    if (o_.mtp <= 0) return fail("draft() needs the mtp option");
    if (ns < 1 || ns > o_.slots || next.size() != slots.size() || depth < 0 || depth > o_.mtp || out.size() < static_cast<size_t>(ns * depth) ||
        (!prob.empty() && prob.size() < static_cast<size_t>(ns * depth)) || (!made.empty() && made.size() < static_cast<size_t>(ns)))
        return fail("draft of depth {} for {} slots ({} next, room for {}, {} probabilities, {} counts; mtp {})", depth, ns, next.size(), out.size(),
                    prob.size(), made.size(), o_.mtp);
    const bool probs = o_.mtp_prob && !prob.empty();
    // the head's argmax as a token (mtp_hot: an index into the hot ids)
    auto token = [&](int32_t a) { return hot_ids_.empty() ? a : hot_ids_[static_cast<size_t>(a)]; };
    // the head's pass in decode form, one graph per row count
    graph_form();
    // (and per count of kept rows, 1 .. slots, when that is not all of them)
    static const bool all_rows = std::getenv("NIBBLER_NANO_MTP_ALL_ROWS") != nullptr;   // as before keep: for comparisons
    auto run = [&](int n, bool head, int keep) -> Result<void> {
        if (all_rows || !head || keep >= n) keep = -1;
        if (graphs) {
            cudaGraphExec_t& g = mgraphs_[static_cast<size_t>(n) * (static_cast<size_t>(o_.slots) + 2) + (!head ? 0 : keep < 0 ? 1 : static_cast<size_t>(keep) + 1)];
            if (!g) {
                const auto t0 = std::chrono::steady_clock::now();
                FP4_TRY(cu(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "MTP graph capture"));
                const Result<void> r = mtp_pass(n, true, mout_, head, true, keep);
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
            FP4_TRY(mtp_pass(n, true, mout_, head, true, keep));
        }
        return cu(cudaStreamSynchronize(s_), "MTP pass");
    };
    // A step's rows are capped at step_rows, not slots x the widest window (lever 15), so the slots' pending rows can
    // be more than a pass holds (a wide window kept, then a slot that joined): the oldest rows of the slots with the
    // most go through the head first, as mtp_pend's flush does (their tokens are all known), the last row of each stays
    for (;;) {
        int total = 0, big = -1;
        for (int i = 0; i < ns; ++i) {
            const int sl = slots[static_cast<size_t>(i)];
            if (sl < 0 || sl >= o_.slots) return fail("slot {} of {}", sl, o_.slots);
            total += pend_[static_cast<size_t>(sl)];
            if (big < 0 || pend_[static_cast<size_t>(sl)] > pend_[static_cast<size_t>(big)]) big = sl;
        }
        if (total <= drows_ || big < 0 || pend_[static_cast<size_t>(big)] < 2) break;
        const size_t si = static_cast<size_t>(big), base = si * static_cast<size_t>(wmax_);
        const int q = pend_[si] - 1;
        for (int k = 0; k < q; ++k) {
            mhsrc_[k] = static_cast<int32_t>(base) + k;
            mids_[k] = ptok_[base + static_cast<size_t>(k)];
            mrow(k, big, mpos_[si] + k);
        }
        FP4_TRY(mtp_pass(q, false, mout_, false, mpos_[si] + q > kTopK));
        FP4_TRY(cu(cudaMemcpyAsync(mh_ + base * kDim, mh_ + (base + static_cast<size_t>(q)) * kDim, kDim * 2, cudaMemcpyDeviceToDevice, s_),
                   "MTP pending row"));
        FP4_TRY(cu(cudaStreamSynchronize(s_), "MTP flush"));
        mpos_[si] += q;
        pend_[si] = 1;
    }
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
        if (pos_[si] + depth - 1 > kv_room(sl)) return fail("slot {}: drafts past its cache memory ({} rows)", sl, kv_room(sl));
        for (int j = 0; j + 1 < p; ++j, ++n) {   // the rows before every slot's last one come first (mtp_pass keep)
            mids_[n] = ptok_[base + static_cast<size_t>(j)];
            mhsrc_[n] = static_cast<int32_t>(base) + j;
            mrow(n, sl, mpos_[si] + j);
        }
    }
    const int before = n;
    for (int i = 0; i < ns; ++i, ++n) {
        const size_t si = static_cast<size_t>(slots[static_cast<size_t>(i)]);
        mids_[n] = next[static_cast<size_t>(i)];
        mhsrc_[n] = static_cast<int32_t>(si * static_cast<size_t>(wmax_)) + pend_[si] - 1;
        mrow(n, slots[static_cast<size_t>(i)], mpos_[si] + pend_[si] - 1);
        last[i] = (all_rows || ad_.R > 0 || depth == 0 ? before : 0) + i;   // its row in the outputs
    }
    // a token the drafts could not give (outside the set: the trunk chose it) goes into the ring, so that its next use
    // can be drafted; the rows reach the device before the pass reads them (stream order)
    if (hot_ring_n_ > 0) {
        for (int32_t t : next)
            if (t >= 0 && t < kVocab && !hot_in_[static_cast<size_t>(t)]) hot_put(t);
        FP4_TRY(hot_flush());
    }
    FP4_TRY(run(n, depth > 0, ad_.R > 0 ? n : ns));
    // the slots that get a deeper draft (all of them without `more`), in slot order: rows 0 .. nact - 1 of the next pass
    int act[32], nact = 0;
    // draft k of slots[i] from row r of the last pass: its token, probability, count
    auto took = [&](int i, int k, int r) {
        const size_t o = static_cast<size_t>(i * depth + k);
        out[o] = token(amax_[r]);
        if (pick) {
            const int cols = hot_ids_.empty() ? kVocab : static_cast<int>(hot_ids_.size());
            const int c = pick(i, k, logits_ + static_cast<size_t>(r) * static_cast<size_t>(cols), cols, &aprob_[r]);
            if (c >= 0 && c < cols) out[o] = token(c);
        }
        if (probs) prob[o] = o_.mtp_prob ? aprob_[r] : 1.f;
        if (!made.empty()) made[static_cast<size_t>(i)] = k + 1;
    };
    // then whether it goes on: `more` sees every slot's draft k of the pass (the caller may weigh them together)
    auto goes_on = [&](int i, int k, int r) {
        if (k + 1 < depth && (!more || more(i, k, o_.mtp_prob ? aprob_[r] : 1.f))) act[nact++] = i;
    };
    for (int i = 0; i < ns; ++i) {
        const size_t si = static_cast<size_t>(slots[static_cast<size_t>(i)]);
        mpos_[si] += pend_[si];
        pend_[si] = 0;
        if (!made.empty()) made[static_cast<size_t>(i)] = 0;
        if (depth > 0) took(i, 0, last[i]);
    }
    for (int i = 0; i < ns && depth > 0; ++i) goes_on(i, 0, last[i]);
    // 2. Deeper drafts: the head on its own output and the drafted token, one row per slot that goes on (cache entries
    // at pos .., overwritten from the trunk's rows once accepted).
    for (int k = 1; k < depth && nact > 0; ++k) {
        const int m = nact;
        int rows[32];
        for (int r = 0; r < m; ++r) {
            const int i = act[r], sl = slots[static_cast<size_t>(i)];
            mids_[r] = out[static_cast<size_t>(i * depth + k - 1)];
            mhsrc_[r] = -1 - last[i];
            mrow(r, sl, mpos_[static_cast<size_t>(sl)] + k - 1);
            last[i] = r;
            rows[r] = i;
        }
        FP4_TRY(run(m, true, m));
        nact = 0;
        for (int r = 0; r < m; ++r) took(rows[r], k, r);
        for (int r = 0; r < m; ++r) goes_on(rows[r], k, r);
    }
    return {};
}

}  // namespace fp4::nano
