// draft_tests.cu - kern_draft_tests: the drafter's kernels (src/kern/draft) on the real drafter weights, the target's
// lm_head and embedding, against tools/ref/drafter_ref.py in engine mode (fixture data/draft_cases.bin, made from
// real target taps of tests/golden/basalt/chat/03_code_python by `drafter_ref.py fixture`).
//   kern_draft_tests [all|check|wide|speed|speed4]   (wide: only the 8/16-slot identity checks; speed4: only the
//   NVFP4 drafter with the screen)
//   kern_draft_tests rows|rowspeed   draft_prod_rows (rows.cu) on random NVFP4 matrices of the drafter's shapes: bits vs
//   prod() and speed vs prod_rows (rowspeed: speed only); needs no model files
//   kern_draft_tests hotsel   the hot selection against a CPU sort, and its speed; needs no model files
//   kern_draft_tests dump <file>   round outputs of fixed cases for every drafter form, to compare two builds' bits
#include "src/model/devdirs.h"
#include "src/kern/draft/draft.h"
#include "tests/kern/fixture.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace fp4;
using namespace fp4::kern;
using fix::Checks;

namespace {

const std::string kDrafterPath = ::fp4::model::dev_drafter_dir() + "/model.safetensors";
const char* kDrafterFile = kDrafterPath.c_str();

struct DTensor {
    uint64_t bytes = 0, offset = 0;
};
std::map<std::string, DTensor> drafter_index() {
    std::map<std::string, DTensor> idx;
    FILE* f = std::fopen(FP4_REPO_DIR "/docs/spec/tensors-drafter.tsv", "rb");
    if (!f) return idx;
    char line[1024];
    while (std::fgets(line, sizeof line, f)) {
        char* cols[6];
        int n = 0;
        for (char* p = line; n < 6;) {
            cols[n++] = p;
            char* tab = std::strchr(p, '\t');
            if (!tab) break;
            *tab = 0;
            p = tab + 1;
        }
        if (n < 6 || std::strcmp(cols[0], "name") == 0) continue;
        idx[cols[0]] = DTensor{std::strtoull(cols[3], nullptr, 10), std::strtoull(cols[5], nullptr, 10)};
    }
    std::fclose(f);
    return idx;
}

bool read_file(const char* path, uint64_t off, uint64_t bytes, void* dst) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
#ifdef _MSC_VER
    bool ok = _fseeki64(f, (long long)off, SEEK_SET) == 0 && std::fread(dst, 1, bytes, f) == bytes;
#else   // glibc: fseeko with its 64-bit off_t
    bool ok = fseeko(f, (off_t)off, SEEK_SET) == 0 && std::fread(dst, 1, bytes, f) == bytes;
#endif
    std::fclose(f);
    return ok;
}

struct Loaded {
    DraftWeights w{};
    uint8_t* dev = nullptr;     // drafter from fc to the end (device)
    uint8_t* sel = nullptr;     // codebooks (mapped host)
    uint16_t* hp = nullptr;     // hidden_projection (device)
    uint16_t* lm = nullptr;     // lm_head (device)
    uint16_t* emb = nullptr;    // embedding (mapped host)
};

bool load(Loaded& L) {
    auto idx = drafter_index();
    if (idx.empty()) return false;
    const uint64_t dev0 = idx["fc.weight"].offset, end = idx["norm.weight"].offset + idx["norm.weight"].bytes;
    const uint64_t sel0 = idx["candidate_selector.predecessor_codebook"].offset;
    const uint64_t sel1 = idx["candidate_selector.successor_codebook"].offset + idx["candidate_selector.successor_codebook"].bytes;
    std::vector<uint8_t> buf(end - dev0);
    if (!read_file(kDrafterFile, dev0, buf.size(), buf.data())) return false;
    CK(cudaMalloc(&L.dev, buf.size()));
    CK(cudaMemcpy(L.dev, buf.data(), buf.size(), cudaMemcpyHostToDevice));
    CK(cudaHostAlloc(&L.sel, sel1 - sel0, cudaHostAllocMapped));
    if (!read_file(kDrafterFile, sel0, sel1 - sel0, L.sel)) return false;
    const DTensor hpt = idx["candidate_selector.hidden_projection.weight"];
    std::vector<uint8_t> hb(hpt.bytes);
    if (!read_file(kDrafterFile, hpt.offset, hpt.bytes, hb.data())) return false;
    CK(cudaMalloc(&L.hp, hb.size()));
    CK(cudaMemcpy(L.hp, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    auto D = [&](const std::string& n) -> const uint16_t* {
        auto it = idx.find(n);
        if (it == idx.end()) {
            std::fprintf(stderr, "no drafter tensor %s\n", n.c_str());
            std::exit(1);
        }
        return reinterpret_cast<const uint16_t*>(L.dev + (it->second.offset - dev0));
    };
    auto S = [&](const std::string& n) -> const uint16_t* {
        uint16_t* dp = nullptr;
        CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dp), L.sel + (idx[n].offset - sel0), 0));
        return dp;
    };
    L.w.fc = D("fc.weight");
    L.w.hidden_norm = D("hidden_norm.weight");
    for (int l = 0; l < kDraftLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& y = L.w.layer[l];
        y.input_norm = D(p + "input_layernorm.weight");
        y.attn_conv_base = D(p + "attention_conv.base_kernel");
        y.attn_conv_proj = D(p + "attention_conv.kernel_projection.weight");
        y.q_proj = D(p + "self_attn.q_proj.weight");
        y.k_proj = D(p + "self_attn.k_proj.weight");
        y.v_proj = D(p + "self_attn.v_proj.weight");
        y.q_norm = D(p + "self_attn.q_norm.weight");
        y.k_norm = D(p + "self_attn.k_norm.weight");
        y.o_proj = D(p + "self_attn.o_proj.weight");
        y.post_norm = D(p + "post_attention_layernorm.weight");
        y.mlp_conv_base = D(p + "mlp_conv.base_kernel");
        y.mlp_conv_proj = D(p + "mlp_conv.kernel_projection.weight");
        y.gate_proj = D(p + "mlp.gate_proj.weight");
        y.up_proj = D(p + "mlp.up_proj.weight");
        y.down_proj = D(p + "mlp.down_proj.weight");
    }
    L.w.norm = D("norm.weight");
    L.w.hidden_proj = L.hp;
    L.w.pred_codebook = S("candidate_selector.predecessor_codebook");
    L.w.succ_codebook = S("candidate_selector.successor_codebook");
    {
        auto lm = fix::read_tensor("lm_head.weight");
        CK(cudaMalloc(&L.lm, lm.size()));
        CK(cudaMemcpy(L.lm, lm.data(), lm.size(), cudaMemcpyHostToDevice));
        L.w.lm_head = L.lm;
    }
    {
        fix::TensorLoc loc;
        if (!fix::find_tensor("model.language_model.embed_tokens.weight", loc)) return false;
        CK(cudaHostAlloc(&L.emb, loc.bytes, cudaHostAllocMapped));
        if (!fix::read_range(loc.file, loc.offset, loc.bytes, L.emb)) return false;
        uint16_t* dp = nullptr;
        CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dp), L.emb, 0));
        L.w.embed = dp;
    }
    // The weights came through cudaMemcpy from pageable memory: it may return before the bytes are in device memory,
    // and the kernels' stream (non-blocking) does not wait for the default stream. So wait here, once.
    CK(cudaDeviceSynchronize());
    return true;
}

float bfv(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Relative RMS difference of n values.
double rel_rms(const float* got, const float* want, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - want[i];
        num += d * d;
        den += double(want[i]) * want[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

struct Gpu {
    DraftModel m;
    DraftRings rings;
    void* scratch = nullptr;
    // Non-blocking: not ordered with the default stream, where plain cudaMemcpy and cudaMemset run. Everything a
    // kernel on st reads is therefore written on st too (cudaMemcpyAsync / cudaMemsetAsync), and st is synchronized
    // before the host buffer of such a copy changes or goes away.
    cudaStream_t st = nullptr;
    // small device tables
    DraftSlot* slots = nullptr;
    DraftCommitRow* crows = nullptr;
    int* ring_end = nullptr;
    int* n_live = nullptr;
    float* taps = nullptr;      // [32][10240]
    DraftOut out{};
};

void commit_rows(Gpu& G, const float* taps_host, int ldt_host, const int* pos, int ring, int n, const int* ring_end_host,
                 int group) {
    // n rows in groups of `group`: taps of row i are taps_host + i * ldt_host
    for (int i0 = 0; i0 < n; i0 += group) {
        const int k = std::min(group, n - i0);
        std::vector<DraftCommitRow> rows(k);
        for (int i = 0; i < k; ++i) rows[i] = {ring, pos[i0 + i]};
        CK(cudaMemcpyAsync(G.crows, rows.data(), k * sizeof(DraftCommitRow), cudaMemcpyHostToDevice, G.st));
        for (int i = 0; i < k; ++i)
            CK(cudaMemcpyAsync(G.taps + size_t(i) * kDraftTapWidth, taps_host + size_t(i0 + i) * ldt_host,
                               kDraftTapWidth * 4, cudaMemcpyHostToDevice, G.st));
        if (ring_end_host) CK(cudaMemcpyAsync(G.ring_end, ring_end_host, 4 * G.rings.count, cudaMemcpyHostToDevice, G.st));
        CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, k, nullptr, ring_end_host ? G.ring_end : nullptr,
                        G.scratch, G.st));
        CK(cudaStreamSynchronize(G.st));
    }
}

struct RoundResult {
    std::vector<float> h, un, g, path, q;
    std::vector<int> cand, drafts;
};
RoundResult run_round(Gpu& G, const std::vector<DraftSlot>& sl, int ncap = 0, int live = -1) {
    if (ncap == 0) ncap = int(sl.size());
    CK(cudaMemcpyAsync(G.slots, sl.data(), sl.size() * sizeof(DraftSlot), cudaMemcpyHostToDevice, G.st));
    if (live >= 0) CK(cudaMemcpyAsync(G.n_live, &live, 4, cudaMemcpyHostToDevice, G.st));
    CK(draft_round(G.m, G.rings, G.slots, ncap, live >= 0 ? G.n_live : nullptr, G.out, G.scratch, G.st));
    CK(cudaStreamSynchronize(G.st));
    const int n = live >= 0 ? live : ncap;
    const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
    RoundResult r;
    r.h = fix::to_host(d.h, size_t(n) * 8 * kDraftHidden);
    r.cand = fix::to_host(d.cand, size_t(n) * 7 * 16);
    r.un = fix::to_host(d.un, size_t(n) * 7 * 16);
    r.g = fix::to_host(d.g, size_t(n) * 7 * 256);
    r.path = fix::to_host(d.path, size_t(n) * 7 * 16);
    r.drafts = fix::to_host(G.out.drafts, size_t(n) * 7);
    r.q = fix::to_host(G.out.q, size_t(n) * 7);
    return r;
}

bool same_bits(const RoundResult& a, size_t sa, const RoundResult& b, size_t sb) {
    auto eqf = [](const std::vector<float>& x, size_t ox, const std::vector<float>& y, size_t oy, size_t n) {
        return std::memcmp(x.data() + ox * n, y.data() + oy * n, n * 4) == 0;
    };
    auto eqi = [](const std::vector<int>& x, size_t ox, const std::vector<int>& y, size_t oy, size_t n) {
        return std::memcmp(x.data() + ox * n, y.data() + oy * n, n * 4) == 0;
    };
    return eqf(a.h, sa, b.h, sb, 8 * 2048) && eqi(a.cand, sa, b.cand, sb, 112) && eqf(a.un, sa, b.un, sb, 112) &&
           eqf(a.g, sa, b.g, sb, 7 * 256) && eqf(a.path, sa, b.path, sb, 112) && eqi(a.drafts, sa, b.drafts, sb, 7) &&
           eqf(a.q, sa, b.q, sb, 7);
}

// Compares a round's slot s with the reference case `pre` slot j. Bound on h: the tensor-core products truncate
// (about 1e-5 of sum |p| per product) and five multiplicative layers amplify that to the size of a rounding change:
// on the real cases the GPU is 0.3-0.8 % of h from the engine-mode reference, while the reference's own engine and
// exact modes are 0.56-0.69 % apart. `bound` is 2e-2 for real taps; made-up context amplifies 10-30x more (spec 4.10).
void compare_case(Checks& ck, const fix::Fixture& fx, const std::string& pre, int j, const RoundResult& r, int s,
                  double bound) {
    const float* h = fx.get(pre + "_h").as<float>() + size_t(j) * 8 * 2048;
    double worst = 0;
    for (int i = 0; i < 8; ++i) worst = std::max(worst, rel_rms(r.h.data() + (size_t(s) * 8 + i) * 2048, h + i * 2048, 2048));
    ck.check(worst < bound, "%s[%d]: h rows 0..7 rel. RMS diff to the reference, largest %.2e (bound %.0e)", pre.c_str(), j,
             worst, bound);
    const int* cand = fx.get(pre + "_cand").as<int>() + size_t(j) * 112;
    const float* un = fx.get(pre + "_un").as<float>() + size_t(j) * 112;
    // Candidate sets may differ only at the border: an id in one list and not in the other must lie within `tol` of
    // the other list's 16th value. Values of common ids within tol of each other.
    const double tol = 50 * bound;
    int same_lists = 0, same_sets = 0, border_bad = 0;
    double unerr = 0;
    for (int e = 0; e < 7; ++e) {
        const int* a = r.cand.data() + (size_t(s) * 7 + e) * 16;
        const float* av = r.un.data() + (size_t(s) * 7 + e) * 16;
        const int* b = cand + e * 16;
        const float* bv = un + e * 16;
        same_lists += std::memcmp(a, b, 64) == 0;
        int common = 0;
        for (int c = 0; c < 16; ++c) {
            const int* fb = std::find(b, b + 16, a[c]);
            if (fb != b + 16) {
                ++common;
                unerr = std::max(unerr, double(std::fabs(av[c] - bv[fb - b])));
            } else if (av[c] > bv[15] + tol) {
                ++border_bad;
            }
            if (std::find(a, a + 16, b[c]) == a + 16 && bv[c] > av[15] + tol) ++border_bad;
        }
        same_sets += common == 16;
    }
    const float* g = fx.get(pre + "_g").as<float>() + size_t(j) * 7 * 256;
    const double gerr = rel_rms(r.g.data() + size_t(s) * 7 * 256, g, 7 * 256);
    ck.check(border_bad == 0 && unerr < tol && gerr < bound,
             "%s[%d]: candidates: same list %d/7, same set %d/7, others only at the border (%d not); head values of common "
             "ids max |diff| %.1e (bound %.1e); g rel. %.1e", pre.c_str(), j, same_lists, same_sets, border_bad, unerr, tol,
             gerr);
    const int* dr = fx.get(pre + "_drafts").as<int>() + size_t(j) * 7;
    const float* path = fx.get(pre + "_path").as<float>() + size_t(j) * 112;
    // drafts equal up to the first slot where the reference's best and second-best path scores are closer than the
    // engine/reference difference can explain
    int agree = 0;
    bool explained = true;
    for (int e = 0; e < 7; ++e) {
        if (r.drafts[size_t(s) * 7 + e] == dr[e]) {
            ++agree;
            continue;
        }
        float b1 = -1e30f, b2 = -1e30f;
        for (int c = 0; c < 16; ++c) {
            const float v = path[e * 16 + c];
            if (v > b1) b2 = b1, b1 = v;
            else if (v > b2) b2 = v;
        }
        explained = b1 - b2 < tol;   // the reference's best and second-best path scores are a near tie
        break;
    }
    std::string got, want;
    for (int e = 0; e < 7; ++e) got += std::to_string(r.drafts[size_t(s) * 7 + e]) + " ", want += std::to_string(dr[e]) + " ";
    ck.check(agree == 7 || explained, "%s[%d]: drafts %s(reference %s): %d/7 equal%s", pre.c_str(), j, got.c_str(),
             want.c_str(), agree, agree == 7 ? "" : ", first difference at a near tie");
}

int run_checks(Gpu& G, const fix::Fixture& fx, Checks& ck) {
    // RoPE table
    {
        const float* th = fx.get("theta").as<float>();
        ck.check(std::memcmp(th, G.m.theta, 256) == 0, "RoPE theta table equals the reference's (64 values, bits)");
    }
    const auto& taps = fx.get("taps");
    const int T = int(taps.dims[0]);
    const float* tp = taps.as<float>();
    const int* ids = fx.get("ids").as<int>();
    std::vector<int> pos(4096);
    for (int i = 0; i < 4096; ++i) pos[i] = i;

    // ---- commit, real taps: ring 0, groups of 32
    CK(draft_rings_clear(G.rings, -1, G.st));
    commit_rows(G, tp, kDraftTapWidth, pos.data(), 0, T, nullptr, 32);
    {
        std::vector<uint16_t> kv = fix::to_host(G.rings.kv, kDraftRingKvBytes / 2);
        std::vector<int> tag = fix::to_host(G.rings.tag, kDraftRingCells);
        const uint16_t* K = fx.get("K").as<uint16_t>();
        const uint16_t* Vv = fx.get("V").as<uint16_t>();
        // A cell may differ from the reference by one BF16 step of the larger of the two values (a rounding boundary
        // between the truncating f32 product and the float64 one), or, for values near zero, by the product's own
        // error: 1e-3 of the head's RMS.
        size_t exact = 0, total = 0, near = 0, bad = 0;
        double worst = 0;
        int tags_ok = 0;
        for (int t = 0; t < T; ++t) {
            tags_ok += tag[t] == t;
            for (int l = 0; l < 5; ++l)
                for (int kvi = 0; kvi < 2; ++kvi)
                    for (int g = 0; g < 2; ++g) {
                        const uint16_t* gr = kv.data() + (size_t(l) * kDraftRingCells + t) * 512 + kvi * 256 + g * 128;
                        const uint16_t* wr = (kvi ? Vv : K) + (size_t(t) * 5 + l) * 256 + g * 128;
                        double ss = 0;
                        for (int e = 0; e < 128; ++e) ss += double(bfv(wr[e])) * bfv(wr[e]);
                        const double rms = std::sqrt(ss / 128);
                        for (int e = 0; e < 128; ++e) {
                            ++total;
                            if (gr[e] == wr[e]) {
                                ++exact;
                                continue;
                            }
                            const double gv = bfv(gr[e]), wv = bfv(wr[e]), d = std::fabs(gv - wv);
                            const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(gv), std::fabs(wv))) - 7);
                            worst = std::max(worst, d / rms);
                            if (d <= step * 1.0000001) ++near;
                            else if (d <= 1e-3 * rms) ++near;
                            else ++bad;
                        }
                    }
        }
        ck.check(tags_ok == T, "commit of %d real positions (groups of 32): tags %d/%d", T, tags_ok, T);
        ck.check(bad == 0,
                 "ring cells against the reference (BF16): %zu of %zu bit-equal, %zu one BF16 step or < 1e-3 of the head "
                 "RMS apart, %zu further; largest diff %.1e of the head RMS",
                 exact, total, near, bad, worst);
        const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
        const int last0 = (T - 1) / 32 * 32;
        auto c = fix::to_host(d.commit_c, size_t(T - last0) * 2048);
        const float* cw = fx.get("c").as<float>() + size_t(last0) * 2048;
        ck.check(rel_rms(c.data(), cw, c.size()) < 1e-4, "commit c (after hidden_norm) of positions %d..%d: rel. RMS %.1e",
                 last0, T - 1, rel_rms(c.data(), cw, c.size()));
    }
    // ---- commit groupings give the same cells: ring 1 with groups of 1, 5 and 32 against ring 0
    {
        std::vector<int> part(T);
        for (int i = 0; i < T; ++i) part[i] = i;
        commit_rows(G, tp, kDraftTapWidth, part.data(), 1, 37, nullptr, 1);
        commit_rows(G, tp + size_t(37) * kDraftTapWidth, kDraftTapWidth, part.data() + 37, 1, 50, nullptr, 5);
        commit_rows(G, tp + size_t(87) * kDraftTapWidth, kDraftTapWidth, part.data() + 87, 1, T - 87, nullptr, 32);
        std::vector<uint16_t> kv = fix::to_host(G.rings.kv, 2 * kDraftRingKvBytes / 2);
        size_t diff = 0;
        for (int l = 0; l < 5; ++l)
            diff += std::memcmp(kv.data() + size_t(l) * kDraftRingCells * 512,
                                kv.data() + kDraftRingKvBytes / 2 + size_t(l) * kDraftRingCells * 512, size_t(T) * 1024) != 0;
        ck.check(diff == 0, "commit in groups of 1, 5, 32 gives the same cells as groups of 32: %zu layers differ", diff);
    }
    // ---- keep rule: positions 200..207 into ring 3 with ring_end 203: only 200..202 are written
    {
        std::vector<int> ends = {1 << 30, 1 << 30, 1 << 30, 203};
        std::vector<int> p8 = {200, 201, 202, 203, 204, 205, 206, 207};
        commit_rows(G, tp, kDraftTapWidth, p8.data(), 3, 8, ends.data(), 8);
        std::vector<int> tag = fix::to_host(G.rings.tag + 3 * kDraftRingCells, kDraftRingCells);
        bool ok = true;
        for (int t = 200; t < 208; ++t) ok &= tag[t] == (t < 203 ? t : -1);
        ck.check(ok, "commit with ring_end = 203 writes positions 200..202 and leaves 203..207 untouched");
        CK(draft_rings_clear(G.rings, 3, G.st));
    }

    // ---- block, real taps: 4 slots at p = 63, 64, 100, 157 in one pass, ring 0
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, ranc[j], rpos[j], 0};
    const RoundResult R4 = run_round(G, real);
    {
        const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
        auto a1 = fix::to_host(d.l0_a1, size_t(32) * 2048);
        auto q = fix::to_host(d.l0_q, size_t(32) * 2048);
        auto att = fix::to_host(d.l0_att, size_t(32) * 2048);
        ck.check(rel_rms(a1.data(), fx.get("real_l0_a1").as<float>(), a1.size()) < 1e-4 &&
                     rel_rms(q.data(), fx.get("real_l0_Q").as<float>(), q.size()) < 1e-4 &&
                     rel_rms(att.data(), fx.get("real_l0_att").as<float>(), att.size()) < 1e-4,
                 "layer 0 of the 4 real blocks: a' %.1e, Q %.1e, att %.1e (rel. RMS)",
                 rel_rms(a1.data(), fx.get("real_l0_a1").as<float>(), a1.size()),
                 rel_rms(q.data(), fx.get("real_l0_Q").as<float>(), q.size()),
                 rel_rms(att.data(), fx.get("real_l0_att").as<float>(), att.size()));
    }
    for (int j = 0; j < 4; ++j) compare_case(ck, fx, "real", j, R4, j, 2e-2);
    {
        int keep = 0, all = 0;
        for (int j = 0; j < 4; ++j) {
            const int p = rpos[j];
            for (int e = 0; e < 7 && p + 1 + e < T + 1; ++e) {
                ++all;
                if (R4.drafts[j * 7 + e] != ids[p + 1 + e]) break;
                ++keep;
            }
        }
        std::printf("info: real blocks: %d leading drafts equal the reply's next tokens (of %d slots looked at)\n", keep, all);
    }
    // ---- slots batched equal each alone; n_live
    {
        int same = 0;
        for (int j = 0; j < 4; ++j) {
            const RoundResult r1 = run_round(G, {real[j]});
            same += same_bits(r1, 0, R4, j);
        }
        std::vector<DraftSlot> rev = {real[3], real[1], real[2], real[0]};
        const RoundResult Rr = run_round(G, rev);
        const bool perm = same_bits(Rr, 0, R4, 3) && same_bits(Rr, 3, R4, 0) && same_bits(Rr, 1, R4, 1);
        const RoundResult Rl = run_round(G, real, 4, 2);
        const bool lv = same_bits(Rl, 0, R4, 0) && same_bits(Rl, 1, R4, 1);
        ck.check(same == 4 && perm && lv,
                 "bit identity: each slot alone equals its row in the 4-slot pass (%d/4), permuted slots %s, n_live 2 of 4 %s",
                 same, perm ? "equal" : "DIFFER", lv ? "equal" : "DIFFER");
    }
    // ---- long context: positions 0..2299 (taps cycled), ring 2 wraps; blocks at 2300 with lo 0 and lo 2200
    {
        const int TW = 2300;
        std::vector<float> tw(size_t(32) * kDraftTapWidth);
        for (int i0 = 0; i0 < TW; i0 += 32) {
            const int k = std::min(32, TW - i0);
            for (int i = 0; i < k; ++i)
                std::memcpy(tw.data() + size_t(i) * kDraftTapWidth, tp + size_t((i0 + i) % T) * kDraftTapWidth, kDraftTapWidth * 4);
            commit_rows(G, tw.data(), kDraftTapWidth, pos.data() + i0, 2, k, nullptr, 32);
        }
        const int* wp = fx.get("wrap_pos").as<int>();
        const int* wa = fx.get("wrap_anchor").as<int>();
        const int* wl = fx.get("wrap_lo").as<int>();
        std::vector<DraftSlot> ws = {{2, wa[0], wp[0], wl[0]}, {2, wa[1], wp[1], wl[1]}};
        const RoundResult RW = run_round(G, ws);
        compare_case(ck, fx, "wrap", 0, RW, 0, 2e-2);
        compare_case(ck, fx, "wrap", 1, RW, 1, 2e-2);
    }
    // ---- spec 08 4.11's made-up context, ring 3
    {
        const float* st = fx.get("s411_taps").as<float>();
        commit_rows(G, st, kDraftTapWidth, pos.data(), 3, 3, nullptr, 3);
        const RoundResult RS = run_round(G, {{3, 9419, 3, 0}});
        compare_case(ck, fx, "s411", 0, RS, 0, 1e-1);
    }
    // ---- a captured graph (commit of 8 rows + round of 4 slots) equals plain launches
    {
        std::vector<int> ends = {1 << 30, 1 << 30, 1 << 30, 1 << 30};
        CK(cudaMemcpyAsync(G.ring_end, ends.data(), 16, cudaMemcpyHostToDevice, G.st));
        std::vector<DraftCommitRow> rows(8);
        for (int i = 0; i < 8; ++i) rows[i] = {3, 100 + i};
        CK(cudaMemcpyAsync(G.crows, rows.data(), sizeof(DraftCommitRow) * 8, cudaMemcpyHostToDevice, G.st));
        CK(cudaMemcpyAsync(G.taps, tp + size_t(100) * kDraftTapWidth, size_t(8) * kDraftTapWidth * 4, cudaMemcpyHostToDevice,
                           G.st));
        std::vector<DraftSlot> gs = {real[0], real[1], {3, 77, 108, 100}, real[3]};
        CK(cudaMemcpyAsync(G.slots, gs.data(), sizeof(DraftSlot) * 4, cudaMemcpyHostToDevice, G.st));
        auto body = [&] {
            CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, 8, nullptr, G.ring_end, G.scratch, G.st));
            CK(draft_round(G.m, G.rings, G.slots, 4, nullptr, G.out, G.scratch, G.st));
        };
        CK(draft_rings_clear(G.rings, 3, G.st));
        CK(cudaMemsetAsync(G.rings.kv + 3 * kDraftRingKvBytes / 2, 0, kDraftRingKvBytes, G.st));
        body();
        CK(cudaStreamSynchronize(G.st));
        const RoundResult plain = run_round(G, gs);
        auto kv_plain = fix::to_host(G.rings.kv + 3 * kDraftRingKvBytes / 2, kDraftRingKvBytes / 2);
        CK(draft_rings_clear(G.rings, 3, G.st));
        CK(cudaMemsetAsync(G.rings.kv + 3 * kDraftRingKvBytes / 2, 0, kDraftRingKvBytes, G.st));
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(G.st, cudaStreamCaptureModeGlobal));
        body();
        CK(cudaStreamEndCapture(G.st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        CK(cudaGraphLaunch(ge, G.st));
        CK(cudaStreamSynchronize(G.st));
        RoundResult viag;
        {
            const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
            viag.h = fix::to_host(d.h, size_t(4) * 8 * 2048);
            viag.cand = fix::to_host(d.cand, 4 * 112);
            viag.un = fix::to_host(d.un, 4 * 112);
            viag.g = fix::to_host(d.g, 4 * 7 * 256);
            viag.path = fix::to_host(d.path, 4 * 112);
            viag.drafts = fix::to_host(G.out.drafts, 28);
            viag.q = fix::to_host(G.out.q, 28);
        }
        auto kv_graph = fix::to_host(G.rings.kv + 3 * kDraftRingKvBytes / 2, kDraftRingKvBytes / 2);
        bool eq = kv_plain == kv_graph;
        for (int j = 0; j < 4; ++j) eq &= same_bits(viag, j, plain, j);
        ck.check(eq, "graph (commit 8 rows + round of 4 slots, PDL) equals plain launches: ring cells and every output");
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
    }
    return 0;
}

// The candidate screen (draft_screen_build): on the 4 real blocks (ring 0 from run_checks) the screened candidates
// against the full head's: the full head's best candidate kept in every row, its 16 found mostly, drafts equal; and
// bit identity of each slot alone against the 4-slot pass.
void run_screen_checks(Gpu& G, const fix::Fixture& fx, Checks& ck, const DraftModel& ms) {
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, ranc[j], rpos[j], 0};
    const DraftModel full = G.m;
    const RoundResult F = run_round(G, real);
    G.m = ms;
    const RoundResult S = run_round(G, real);
    int found = 0, top1 = 0, same_list = 0, drafts = 0;
    double verr = 0;
    for (int r = 0; r < 28; ++r) {
        const int* a = F.cand.data() + r * 16;
        const int* b = S.cand.data() + r * 16;
        top1 += a[0] == b[0];
        same_list += std::memcmp(a, b, 64) == 0;
        for (int c = 0; c < 16; ++c) {
            const int* f = std::find(b, b + 16, a[c]);
            if (f == b + 16) continue;
            ++found;
            verr = std::max(verr, double(std::fabs(F.un[r * 16 + c] - S.un[r * 16 + (f - b)])));
        }
    }
    for (int i = 0; i < 28; ++i) drafts += F.drafts[i] == S.drafts[i];
    ck.check(top1 == 28 && found >= 28 * 15 && drafts == 28,
             "screen on 4 real blocks: best candidate equal %d/28 rows, the full head's 16 found %d/%d, same list %d/28, "
             "values of common ids max |diff| %.1e; drafts equal %d/28",
             top1, found, 28 * 16, same_list, verr, drafts);
    int same = 0;
    for (int j = 0; j < 4; ++j) same += same_bits(run_round(G, {real[j]}), 0, S, j);
    ck.check(same == 4, "screen: each slot alone equals its row in the 4-slot pass (%d/4)", same);
    G.m = full;
}

// The tensor-core attention (DraftModel::tc_attn) with the BF16 matrices: layer 0's attention output and h of the 4
// real blocks against the reference, the drafts against the f32 attention's; bit identity across slot groupings.
void run_tc_checks(Gpu& G, const fix::Fixture& fx, Checks& ck) {
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, ranc[j], rpos[j], 0};
    const RoundResult F = run_round(G, real);
    const DraftModel keep = G.m;
    G.m.tc_attn = true;
    const RoundResult R = run_round(G, real);
    const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
    auto att = fix::to_host(d.l0_att, size_t(32) * 2048);
    const double ae = rel_rms(att.data(), fx.get("real_l0_att").as<float>(), att.size());
    double worst = 0;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 8; ++i)
            worst = std::max(worst, rel_rms(R.h.data() + (size_t(j) * 8 + i) * 2048,
                                            fx.get("real_h").as<float>() + (size_t(j) * 8 + i) * 2048, 2048));
    int drafts = 0;
    for (int i = 0; i < 28; ++i) drafts += R.drafts[i] == F.drafts[i];
    ck.check(ae < 5e-3 && worst < 5e-2 && drafts >= 26,
             "tensor-core attention, 4 real blocks: layer 0 att rel. RMS %.1e (bound 5e-3), h largest %.1e (bound 5e-2), "
             "drafts equal to the f32 attention's %d/28", ae, worst, drafts);
    int same = 0;
    for (int j = 0; j < 4; ++j) same += same_bits(run_round(G, {real[j]}), 0, R, j);
    ck.check(same == 4, "tensor-core attention: each slot alone equals its row in the 4-slot pass (%d/4)", same);
    G.m = keep;
}

// The drafter's matrices in NVFP4 (draft_compress, in place, after every BF16 check): on the 4 real blocks the h rows
// against the reference (rel. RMS), the drafts against the BF16 drafter's, and bit identity across slot groupings.
void run_fp4_checks(Gpu& G, const fix::Fixture& fx, Checks& ck, const RoundResult& bf) {
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, ranc[j], rpos[j], 0};
    const RoundResult R = run_round(G, real);
    double worst = 0;
    std::printf("info: NVFP4 h rel. RMS per block row 0..7:");
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 8; ++i) {
            const double e = rel_rms(R.h.data() + (size_t(j) * 8 + i) * 2048,
                                     fx.get("real_h").as<float>() + (size_t(j) * 8 + i) * 2048, 2048);
            std::printf("%s%.3f", i ? " " : " | ", e);
            worst = std::max(worst, e);
        }
    std::printf("\n");
    int drafts = 0;
    for (int i = 0; i < 28; ++i) drafts += R.drafts[i] == bf.drafts[i];
    ck.check(worst < 0.35 && drafts >= 24,
             "NVFP4 drafter on 4 real blocks: h rel. RMS to the reference, largest %.2e (bound 0.35); drafts equal to the "
             "BF16 drafter's %d/28", worst, drafts);
    int same = 0;
    for (int j = 0; j < 4; ++j) same += same_bits(run_round(G, {real[j]}), 0, R, j);
    ck.check(same == 4, "NVFP4 drafter: each slot alone equals its row in the 4-slot pass (%d/4)", same);

    // The engine's f16 taps (each f32 tap rounded to nearest): the NVFP4 fc rounds its input to f16 at the mma, so
    // the commit writes the same cells as with f32 taps. Real taps, ring 1 with f32 in groups of 32, ring 2 with f16
    // in groups of 1..32 (the fc product through draft_prod_rows).
    const auto& taps = fx.get("taps");
    const int T = int(taps.dims[0]);
    const float* tp = taps.as<float>();
    std::vector<int> pos(T);
    for (int i = 0; i < T; ++i) pos[i] = i;
    CK(draft_rings_clear(G.rings, 1, G.st));
    CK(draft_rings_clear(G.rings, 2, G.st));
    commit_rows(G, tp, kDraftTapWidth, pos.data(), 1, T, nullptr, 32);
    uint16_t* t16 = reinterpret_cast<uint16_t*>(G.taps);   // 32 f16 rows fit in the f32 tap buffer
    for (int i0 = 0, g = 0; i0 < T; ++g) {
        static const int gs[] = {7, 8, 9, 16, 24, 1, 2, 4, 8, 32};   // NT 1..4 of draft_prod_rows
        const int k = std::min(gs[g % 10], T - i0);
        std::vector<DraftCommitRow> rows(k);
        std::vector<uint16_t> h(size_t(k) * kDraftTapWidth);
        for (int i = 0; i < k; ++i) {
            rows[i] = {2, pos[i0 + i]};
            for (int e = 0; e < kDraftTapWidth; ++e)
                h[size_t(i) * kDraftTapWidth + e] = __half_as_ushort(__float2half_rn(tp[size_t(i0 + i) * kDraftTapWidth + e]));
        }
        // on G.st: a cudaMemcpy from pageable memory may return before its DMA lands, unordered with G.st's kernels
        CK(cudaMemcpyAsync(G.crows, rows.data(), k * sizeof(DraftCommitRow), cudaMemcpyHostToDevice, G.st));
        CK(cudaMemcpyAsync(t16, h.data(), h.size() * 2, cudaMemcpyHostToDevice, G.st));
        CK(draft_commit(G.m, G.rings, t16, kDraftTapWidth, G.crows, k, nullptr, nullptr, G.scratch, G.st));
        CK(cudaStreamSynchronize(G.st));
        i0 += k;
    }
    const std::vector<uint16_t> kv = fix::to_host(G.rings.kv, 3 * kDraftRingKvBytes / 2);
    const std::vector<int> tag = fix::to_host(G.rings.tag, 3 * kDraftRingCells);
    size_t diff = 0;
    for (int l = 0; l < 5; ++l)
        diff += std::memcmp(kv.data() + kDraftRingKvBytes / 2 + size_t(l) * kDraftRingCells * 512,
                            kv.data() + kDraftRingKvBytes + size_t(l) * kDraftRingCells * 512, size_t(T) * 1024) != 0;
    const bool tags = std::memcmp(tag.data() + kDraftRingCells, tag.data() + 2 * kDraftRingCells, T * 4) == 0;
    ck.check(diff == 0 && tags, "NVFP4 commit of %d real positions with f16 taps (groups of 1..32) = f32 taps: %zu "
             "layers differ, tags %s", T, diff, tags ? "equal" : "differ");
}

// Passes of 8 and 16 slots (above 4 the products run as prod_rows tiles and the head selection in groups of 32 rows):
// every slot alone equals its row in the wide pass, an 8-slot pass equals the first 8 rows of the 16-slot one, a
// 5-slot pass (slots 3..7) its rows, and a 16-slot pass with n_live 11 the first 11. Slots on ring 0 (the real taps
// of run_checks): the 4 real positions, then other anchors 3, 6 and 9 positions earlier.
void run_wide_checks(Gpu& G, const fix::Fixture& fx, Checks& ck, const char* what) {
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> sl(kDraftMaxSlots);
    for (int j = 0; j < kDraftMaxSlots; ++j) sl[j] = {0, ranc[j % 4] + j / 4, rpos[j % 4] - 3 * (j / 4), 0};
    const RoundResult W16 = run_round(G, sl);
    int alone = 0;
    for (int j = 0; j < kDraftMaxSlots; ++j) alone += same_bits(run_round(G, {sl[j]}), 0, W16, j);
    const RoundResult W8 = run_round(G, std::vector<DraftSlot>(sl.begin(), sl.begin() + 8));
    int eight = 0;
    for (int j = 0; j < 8; ++j) eight += same_bits(W8, j, W16, j);
    const RoundResult L11 = run_round(G, sl, kDraftMaxSlots, 11);
    int live = 0;
    for (int j = 0; j < 11; ++j) live += same_bits(L11, j, W16, j);
    const RoundResult W5 = run_round(G, std::vector<DraftSlot>(sl.begin() + 3, sl.begin() + 8));
    int five = 0;
    for (int j = 0; j < 5; ++j) five += same_bits(W5, j, W16, j + 3);
    ck.check(alone == kDraftMaxSlots && eight == 8 && live == 11 && five == 5,
             "%s: bit identity of wide passes: each slot alone = its row in the 16-slot pass %d/16, 8-slot pass %d/8, "
             "5 slots (3..7) %d/5, n_live 11 of 16 %d/11", what, alone, eight, five, live);
}

void run_speed(Gpu& G) {
    // Ring 3 full of context (2047 positions) so attention reads its worst case; ring 0 keeps the real cells.
    std::vector<DraftCommitRow> rows(32);
    std::vector<float> taps(size_t(32) * kDraftTapWidth, 0.01f);
    CK(cudaMemcpyAsync(G.taps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice, G.st));
    for (int i0 = 0; i0 < 2100; i0 += 32) {
        for (int i = 0; i < 32; ++i) rows[i] = {3, i0 + i};
        CK(cudaMemcpyAsync(G.crows, rows.data(), sizeof(DraftCommitRow) * 32, cudaMemcpyHostToDevice, G.st));
        CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, 32, nullptr, nullptr, G.scratch, G.st));
        CK(cudaStreamSynchronize(G.st));   // rows is filled again for the next commit
    }
    for (int i = 0; i < 32; ++i) rows[i] = {3, 2100 + i};
    CK(cudaMemcpyAsync(G.crows, rows.data(), sizeof(DraftCommitRow) * 32, cudaMemcpyHostToDevice, G.st));
    CK(cudaStreamSynchronize(G.st));
    const double gbs = 280e9;
    const double b_block = 5.0 * 98607616 + 4096 + 8192, b_walk = 1017118720.0 + 1048576 + 107008;
    const double b_commit = 41943040.0 + 4096 + 10485760 + 1280;
    struct Case {
        const char* name;
        int slots;
        int what;   // 0 block, 1 walk (head + selector), 2 round, 3 commit, 4 commit + round, 5 commit + round in calls of 4
        double bytes;
    } cases[] = {
        {"block, 1 slot", 1, 0, b_block},           {"block, 4 slots", 4, 0, b_block},
        {"candidates + walk, 1 slot", 1, 1, b_walk}, {"candidates + walk, 4 slots", 4, 1, b_walk},
        {"commit, 8 rows", 8, 3, b_commit},          {"commit, 32 rows", 32, 3, b_commit},
        {"round (block + walk), 1 slot", 1, 2, b_block + b_walk},
        {"commit 8 + round, 1 slot", 1, 4, b_block + b_walk + b_commit},
        {"commit 32 + round, 4 slots", 4, 4, b_block + b_walk + b_commit},
        {"block, 8 slots", 8, 0, b_block},           {"candidates + walk, 8 slots", 8, 1, b_walk},
        {"commit 32 + round, 8 slots", 8, 4, b_block + b_walk + b_commit},
        {"  the same as 2 calls of 4 slots", 8, 5, 2 * (b_block + b_walk) + b_commit},
        {"block, 16 slots", 16, 0, b_block},         {"candidates + walk, 16 slots", 16, 1, b_walk},
        {"commit 32 + round, 16 slots", 16, 4, b_block + b_walk + b_commit},
        {"  the same as 4 calls of 4 slots", 16, 5, 4 * (b_block + b_walk) + b_commit},
    };
    std::vector<DraftSlot> sl(kDraftMaxSlots);
    for (int j = 0; j < kDraftMaxSlots; ++j) sl[j] = {3, 1000 + j, 2100, 0};
    CK(cudaMemcpyAsync(G.slots, sl.data(), sizeof(DraftSlot) * kDraftMaxSlots, cudaMemcpyHostToDevice, G.st));
    CK(cudaStreamSynchronize(G.st));
    std::printf("speed (graph of 5 calls; ring full: 2,047 context positions per row; byte model at 280 GB/s)\n");
    for (const Case& c : cases) {
        const int reps = 5;
        auto body = [&] {
            for (int r = 0; r < reps; ++r) {
                if (c.what == 5) {
                    CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, 32, nullptr, nullptr, G.scratch, G.st));
                    for (int s0 = 0; s0 < c.slots; s0 += 4) {
                        DraftOut o{G.out.drafts + s0 * 7, G.out.q + s0 * 7};
                        CK(draft_round(G.m, G.rings, G.slots + s0, 4, nullptr, o, G.scratch, G.st));
                    }
                    continue;
                }
                if (c.what == 3 || c.what == 4)
                    CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, c.what == 3 ? c.slots : (c.slots == 1 ? 8 : 32),
                                    nullptr, nullptr, G.scratch, G.st));
                if (c.what == 0 || c.what == 2 || c.what == 4)
                    CK(draft_block(G.m, G.rings, G.slots, c.what == 3 ? 1 : c.slots, nullptr, G.scratch, G.st));
                if (c.what == 1 || c.what == 2 || c.what == 4) CK(draft_walk(G.m, G.slots, c.slots, G.out, G.scratch, G.st));
            }
        };
        if (c.what == 1) {   // the walk reads h and counts made by a block
            CK(draft_block(G.m, G.rings, G.slots, c.slots, nullptr, G.scratch, G.st));
            CK(cudaStreamSynchronize(G.st));
        }
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(G.st, cudaStreamCaptureModeGlobal));
        body();
        CK(cudaStreamEndCapture(G.st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        size_t nodes = 0;
        CK(cudaGraphGetNodes(gr, nullptr, &nodes));
        auto [best, med] = fix::time_ms([&] { CK(cudaGraphLaunch(ge, G.st)); }, 7, G.st);
        const double us = med * 1000 / reps, model = c.bytes / gbs * 1e6;
        std::printf("  %-32s %8.1f us per call (best %8.1f), byte model %7.1f us (%5.1f MB): %3.0f %%, %zu kernels\n", c.name,
                    us, best * 1000 / reps, model, c.bytes / 1e6, 100 * model / us, nodes / reps);
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
    }
}

// ---------------------------------------------------------------------------------- many-row products (rows.cu)
__global__ void fill_nvfp4(uint8_t* codes, size_t nc, uint8_t* scales, size_t ns, uint32_t seed) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < nc + ns; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t h = uint32_t(i) * 2654435761u ^ seed;
        h ^= h >> 15, h *= 2246822519u, h ^= h >> 13, h *= 3266489917u, h ^= h >> 16;
        if (i < nc) codes[i] = uint8_t(h);
        else scales[i - nc] = uint8_t(0x28 + h % 32);   // finite E4M3 scales, 2^-4 .. 2^0
    }
}

// The drafter's NVFP4 shapes (fc, layer products, screen) with random codes: draft_prod_rows == prod() per row (in
// 32-row calls) bit for bit at 9..128 rows, with n_live, inside a PDL graph twice (the counters return to zero);
// then its time against prod_rows (prod() up to 32 rows, the tiles above).
void run_rows(Checks& ck, bool speed_only) {
    struct Shape {
        const char* name;
        int M, K;
    } shapes[] = {{"kp 512x2048", 512, 2048},       {"qkv 2560x2048", 2560, 2048}, {"o 2048x2048", 2048, 2048},
                  {"gate|up 12288x2048", 12288, 2048}, {"down 2048x6144", 2048, 6144}, {"fc 2048x10240", 2048, 10240},
                  {"screen 248320x2048", 248320, 2048}};
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int Rmax = kDraftRowsMax;
    uint16_t* x;
    float *y, *yr, *part;
    int *ctr, *nl;
    const size_t ymax = size_t(Rmax) * 248320;
    CK(cudaMalloc(&x, size_t(Rmax) * 10240 * 2));
    CK(cudaMalloc(&y, ymax * 4));
    CK(cudaMalloc(&yr, ymax * 4));
    CK(cudaMalloc(&ctr, 4096 * 4));
    CK(cudaMemset(ctr, 0, 4096 * 4));
    CK(cudaMalloc(&nl, 4));
    {
        std::vector<uint16_t> hx(size_t(Rmax) * 10240);
        uint32_t s = 12345;
        for (auto& v : hx) {
            s = s * 1664525u + 1013904223u;
            v = __half_as_ushort(__float2half_rn((int(s >> 9) % 2001 - 1000) / 700.0f));
        }
        CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());   // a pageable copy may land after cudaMemcpy returns; st does not wait for it
    }
    for (const Shape& sh : shapes) {
        ProdMatrix m{};
        m.fmt = WFmt::nvfp4, m.M = sh.M, m.K = sh.K, m.chains = prod_chains(WFmt::nvfp4, sh.M, sh.K), m.scale2 = 0.0123f;
        const size_t nc = size_t(sh.M) * sh.K / 2, ns = size_t(sh.M) * sh.K / 16;
        uint8_t* w;
        CK(cudaMalloc(&w, nc + ns));
        fill_nvfp4<<<48 * 16, 256, 0, st>>>(w, nc, w + nc, ns, uint32_t(sh.M * 7 + sh.K));
        m.w = w, m.s = w + nc;
        const size_t pb = draft_rows_part_bytes(m, Rmax);
        CK(cudaMalloc(&part, pb ? pb : 16));
        const int ld = sh.K;
        if (!speed_only) {
            int bad = 0, cases = 0;
            for (int R : {7, 8, 9, 14, 16, 21, 32, 40, 56, 64, 100, 128}) {
                if (sh.M > 100000 && R != 7 && R != 14 && R != 21 && R != 56 && R != 128) continue;   // screen: 5 counts
                for (int r0 = 0; r0 < R; r0 += 32)
                    CK(prod(m, XFmt::x16, x + size_t(r0) * ld, ld, yr + size_t(r0) * sh.M, sh.M, std::min(32, R - r0), nullptr, st));
                CK(cudaMemsetAsync(y, 0xFF, size_t(R) * sh.M * 4, st));
                CK(draft_prod_rows(m, x, ld, y, sh.M, R, nullptr, part, ctr, st));
                CK(cudaStreamSynchronize(st));
                const auto a = fix::to_host(y, size_t(R) * sh.M), b = fix::to_host(yr, size_t(R) * sh.M);
                bad += std::memcmp(a.data(), b.data(), a.size() * 4) != 0;
                ++cases;
            }
            // n_live 13 of 64 in a PDL graph launched twice; rows 13.. untouched
            const int live = 13;
            CK(cudaMemcpyAsync(nl, &live, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(y, 0xFF, size_t(64) * sh.M * 4, st));
            CK(cudaStreamSynchronize(st));
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            CK(draft_prod_rows(m, x, ld, y, sh.M, 64, nl, part, ctr, st));
            CK(draft_prod_rows(m, x, ld, y, sh.M, 64, nl, part, ctr, st));
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            for (int r0 = 0; r0 < live; r0 += 32)
                CK(prod(m, XFmt::x16, x + size_t(r0) * ld, ld, yr + size_t(r0) * sh.M, sh.M, std::min(32, live - r0), nullptr, st));
            CK(cudaStreamSynchronize(st));
            const auto a = fix::to_host(y, size_t(64) * sh.M), b = fix::to_host(yr, size_t(live) * sh.M);
            int untouched = 0;
            for (size_t i = size_t(live) * sh.M; i < a.size(); ++i) untouched += reinterpret_cast<const uint32_t*>(a.data())[i] == 0xFFFFFFFFu;
            const bool nl_ok = std::memcmp(a.data(), b.data(), b.size() * 4) == 0 && untouched == (64 - live) * sh.M;
            std::vector<int> hc(4096);
            CK(cudaMemcpy(hc.data(), ctr, 4096 * 4, cudaMemcpyDeviceToHost));
            int nz = 0;
            for (int v : hc) nz += v != 0;
            ck.check(bad == 0 && nl_ok && nz == 0,
                     "rows %s (C %d): draft_prod_rows == prod() per row in %d of %d row counts (7..128); n_live 13 of 64 "
                     "in a PDL graph %s; counters back to 0: %s",
                     sh.name, m.chains, cases - bad, cases, nl_ok ? "equal, rows 13.. untouched" : "DIFFER", nz ? "no" : "yes");
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(gr));
        }
        // speed: a graph of 8 calls each, median of 7
        const double bytes = double(nc + ns);
        std::printf("  %-20s C %d  %6.2f MB:", sh.name, m.chains, bytes / 1e6);
        for (int R : {7, 8, 14, 16, 21, 24, 32, 48, 56, 64, 112, 128}) {
            double us[2];
            for (int which = 0; which < 2; ++which) {
                cudaGraph_t gr;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int r = 0; r < 8; ++r) {
                    if (which == 0) CK(prod_rows(m, XFmt::x16, x, ld, yr, sh.M, R, nullptr, st));
                    else CK(draft_prod_rows(m, x, ld, y, sh.M, R, nullptr, part, ctr, st));
                }
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                const auto [best, med] = fix::time_ms([&] { CK(cudaGraphLaunch(ge, st)); }, 7, st);
                us[which] = med * 1000 / 8;
                (void)best;
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(gr));
            }
            std::printf("  %d: %.1f/%.1f", R, us[0], us[1]);
        }
        std::printf(" us (prod_rows / draft_prod_rows); byte model at 280 GB/s %.1f us\n", bytes / 280e9 * 1e6);
        CK(cudaFree(part));
        CK(cudaFree(w));
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
    CK(cudaFree(yr));
    CK(cudaFree(ctr));
    CK(cudaFree(nl));
    CK(cudaStreamDestroy(st));
}

// ---------------------------------------------------------------------------------- hot selection (draft_hot_select)
// Random rows with many ties (values on a coarse grid, +0 and -0, rows of one value) at every T the engine can use
// (1,024 .. 247,936, all three register sizes) against a CPU sort by (value desc, row asc; -0 below +0), id lists equal
// in order; then its time at 7 / 28 / 112 rows of 131,072 (median of graphs of 8 calls).
void run_hotsel(Checks& ck) {
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int Tmax = 247936, Rmax = 112;
    float* z;
    int *sid, *hot, *nr;
    CK(cudaMalloc(&z, size_t(Rmax) * Tmax * 4));
    CK(cudaMalloc(&sid, Rmax * kDraftScreenK * 4));
    CK(cudaMalloc(&hot, Tmax * 4));
    CK(cudaMalloc(&nr, 4));
    std::vector<int> hh(Tmax);
    for (int i = 0; i < Tmax; ++i) hh[i] = 3 * i + 7;
    // on st, as everything draft_hot_select reads or writes: st does not wait for the default stream (see Gpu::st)
    CK(cudaMemcpyAsync(hot, hh.data(), Tmax * 4, cudaMemcpyHostToDevice, st));
    auto key = [](float f) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        return b & 0x80000000u ? ~b : b | 0x80000000u;
    };
    uint32_t s = 777;
    auto rnd = [&] { return s = s * 1664525u + 1013904223u; };
    int bad = 0, cases = 0, ordered = 0;
    for (int T : {1024, 1152, 65536, 98304, 131072, 131200, 247936}) {
        const int R = T > 131072 ? 9 : 21;
        std::vector<float> hz(size_t(R) * T);
        for (int r = 0; r < R; ++r) {
            float* zr = hz.data() + size_t(r) * T;
            for (int i = 0; i < T; ++i) {
                const uint32_t u = rnd();
                switch (r % 7) {
                case 0: zr[i] = (int(u >> 8) % 200001 - 100000) * 1e-4f; break;                  // mostly distinct
                case 1: zr[i] = float(int(u >> 8) % 41 - 20) * 0.5f; break;                      // coarse grid: many ties
                case 2: zr[i] = (u >> 30) == 0 ? 0.f : (u >> 30) == 1 ? -0.f : -1.f; break;      // +0 / -0 ties, thousands
                case 3: zr[i] = 2.5f; break;                                                     // one value
                case 4: zr[i] = (u >> 31) ? -0.f : -3.f; break;                                  // -0 the largest
                case 5: zr[i] = float(int(u >> 8) % 3); zr[i] = i % 977 == 0 ? 9.f : zr[i]; break;
                default: zr[i] = std::ldexp(float(int(u >> 12) % 1000), int(u % 40) - 20) * ((u >> 11) & 1 ? 1 : -1);
                }
            }
        }
        CK(cudaMemcpyAsync(z, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice, st));
        for (int live : {R, R - 2}) {
            CK(cudaMemcpyAsync(nr, &live, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(sid, 0xFF, Rmax * kDraftScreenK * 4, st));
            CK(draft_hot_select(z, T, R, nr, hot, sid, st));
            CK(cudaStreamSynchronize(st));
            std::vector<int> got = fix::to_host(sid, size_t(R) * kDraftScreenK);
            std::vector<int> idx(T);
            for (int r = 0; r < R; ++r) {
                ++cases;
                const float* zr = hz.data() + size_t(r) * T;
                for (int i = 0; i < T; ++i) idx[i] = i;
                std::partial_sort(idx.begin(), idx.begin() + kDraftScreenK, idx.end(), [&](int a, int b) {
                    const uint32_t ka = key(zr[a]), kb = key(zr[b]);
                    return ka > kb || (ka == kb && a < b);
                });
                std::vector<int> want(kDraftScreenK, -1), have(got.begin() + size_t(r) * kDraftScreenK,
                                                               got.begin() + size_t(r + 1) * kDraftScreenK);
                if (r < live)
                    for (int j = 0; j < kDraftScreenK; ++j) want[j] = hh[idx[j]];
                ordered += have == want;
                std::sort(want.begin(), want.end());
                std::sort(have.begin(), have.end());
                bad += have != want;
            }
        }
    }
    ck.check(bad == 0, "hot selection: %d of %d rows the same 32 ids as the CPU order (T 1,024 .. 247,936, ties, +-0, "
             "n_live; %d of them also in its order)", cases - bad, cases, ordered);
    std::printf("  hot selection speed, T 131,072:");
    for (int R : {7, 28, 112}) {
        CK(cudaMemcpyAsync(nr, &R, 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int r = 0; r < 8; ++r) CK(draft_hot_select(z, 131072, R, nr, hot, sid, st));
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        const auto [best, med] = fix::time_ms([&] { CK(cudaGraphLaunch(ge, st)); }, 7, st);
        std::printf("  %d rows %.1f us (best %.1f)", R, med * 1000 / 8, best * 1000 / 8);
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
    }
    std::printf("\n");
    CK(cudaFree(z));
    CK(cudaFree(sid));
    CK(cudaFree(hot));
    CK(cudaFree(nr));
    CK(cudaStreamDestroy(st));
}

// dump <file>: the round's outputs (h, candidates, head values, g, path, drafts, q) of fixed cases for every drafter
// form (16-bit with the screen, fast, fast with the hot vocabulary 131,072) into one file, to compare two builds bit
// for bit. Ring 0: the fixture's real taps (158 positions); ring 1: the same taps repeated to position 2,399 (window
// cut, ring wrap).
void run_dump(Gpu& G, const fix::Fixture& fx, const DraftModel& ms, const char* path) {
    const auto& taps = fx.get("taps");
    const int T = int(taps.dims[0]);
    const float* tp = taps.as<float>();
    std::vector<int> pos(2400);
    for (int i = 0; i < 2400; ++i) pos[i] = i;
    std::vector<float> rep(size_t(2400) * kDraftTapWidth);
    for (int i = 0; i < 2400; ++i) std::memcpy(rep.data() + size_t(i) * kDraftTapWidth, tp + size_t(i % T) * kDraftTapWidth, kDraftTapWidth * 4);
    CK(draft_rings_clear(G.rings, -1, G.st));
    commit_rows(G, tp, kDraftTapWidth, pos.data(), 0, T, nullptr, 32);
    commit_rows(G, rep.data(), kDraftTapWidth, pos.data(), 1, 2400, nullptr, 32);
    const int* anc = fx.get("real_anchor").as<int>();
    const int* rp = fx.get("real_pos").as<int>();
    std::vector<std::vector<DraftSlot>> sets = {
        {{0, anc[0], rp[0], 0}, {0, anc[1], rp[1], 0}, {0, anc[2], rp[2], 0}, {0, anc[3], rp[3], 0}},
        {{1, anc[0], 2392, 0}, {1, anc[1], 2200, 300}, {1, anc[2], 1500, 0}, {1, anc[3], 700, 650}},
        {{1, anc[1], 2392, 0}},
        {{0, anc[2], rp[2], 0}},
    };
    FILE* f = std::fopen(path, "wb");
    if (!f) std::exit(1);
    auto put = [&](const RoundResult& r) {
        auto wf = [&](const std::vector<float>& v) { std::fwrite(v.data(), 4, v.size(), f); };
        auto wi = [&](const std::vector<int>& v) { std::fwrite(v.data(), 4, v.size(), f); };
        wf(r.h), wi(r.cand), wf(r.un), wf(r.g), wf(r.path), wi(r.drafts), wf(r.q);
    };
    G.m = ms;
    for (const auto& sl : sets) put(run_round(G, sl));
    CK(draft_compress(G.m, G.scratch, G.st));
    for (const auto& sl : sets) put(run_round(G, sl));
    void* hbuf = nullptr;
    CK(cudaMalloc(&hbuf, draft_screen_bytes(131072)));
    DraftModel mh = G.m;
    CK(draft_screen_build(mh, hbuf, G.st, 131072));
    CK(cudaStreamSynchronize(G.st));
    G.m.screen = mh.screen, G.m.hot = mh.hot;
    for (const auto& sl : sets) put(run_round(G, sl));
    std::fclose(f);
    std::printf("dump written: %s\n", path);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "rows" || mode == "rowspeed") {
        Checks ck;
        run_rows(ck, mode == "rowspeed");
        std::printf("%s: %d checks, %d failed\n", ck.failed ? "FAIL" : "PASS", ck.run, ck.failed);
        return ck.failed ? 1 : 0;
    }
    if (mode == "hotsel") {
        Checks ck;
        run_hotsel(ck);
        std::printf("%s: %d checks, %d failed\n", ck.failed ? "FAIL" : "PASS", ck.run, ck.failed);
        return ck.failed ? 1 : 0;
    }
    fix::Fixture fx;
    if (!fx.load(FP4_REPO_DIR "/tests/kern/draft/data/draft_cases.bin")) {
        std::fprintf(stderr, "cannot read tests/kern/draft/data/draft_cases.bin (python -I -B tools/ref/drafter_ref.py fixture)\n");
        return 1;
    }
    Loaded L;
    if (!load(L)) {
        std::fprintf(stderr, "cannot load the drafter / lm_head / embedding\n");
        return 1;
    }
    Gpu G;
    G.m = draft_model(L.w);
    G.m.scratch_slots = kDraftMaxSlots;   // one scratch for passes of up to 16 slots
    G.rings.count = 4;
    CK(cudaMalloc(&G.rings.kv, kDraftRingKvBytes * 4));
    CK(cudaMalloc(&G.rings.tag, kDraftRingTagBytes * 4));
    CK(cudaMalloc(&G.scratch, draft_scratch_bytes(kDraftMaxSlots)));
    CK(cudaStreamCreateWithFlags(&G.st, cudaStreamNonBlocking));
    CK(cudaMalloc(&G.slots, sizeof(DraftSlot) * kDraftMaxSlots));
    CK(cudaMalloc(&G.crows, sizeof(DraftCommitRow) * kDraftMaxCommit));
    CK(cudaMalloc(&G.ring_end, 16));
    CK(cudaMalloc(&G.n_live, 4));
    CK(cudaMalloc(&G.taps, size_t(kDraftMaxCommit) * kDraftTapWidth * 4));
    CK(cudaMalloc(&G.out.drafts, 4 * 7 * kDraftMaxSlots));
    CK(cudaMalloc(&G.out.q, 4 * 7 * kDraftMaxSlots));
    CK(draft_rings_clear(G.rings, -1, G.st));
    CK(cudaMemsetAsync(G.rings.kv, 0, kDraftRingKvBytes * 4, G.st));   // on st: the commits that write kv run there
    std::printf("scratch %.1f MB, rings 4 x %.2f MB\n", draft_scratch_bytes(kDraftMaxSlots) / 1e6, (kDraftRingKvBytes + kDraftRingTagBytes) / 1e6);
    Checks ck;
    if (mode == "all" || mode == "check") run_checks(G, fx, ck);
    if (mode == "all" || mode == "check" || mode == "wide") run_wide_checks(G, fx, ck, "16-bit drafter");
    if (mode == "all" || mode == "speed") run_speed(G);
    // the candidate screen
    void* sbuf = nullptr;
    CK(cudaMalloc(&sbuf, draft_screen_bytes()));
    DraftModel ms = G.m;
    {
        const auto t0 = std::chrono::steady_clock::now();
        CK(draft_screen_build(ms, sbuf, G.st));
        CK(cudaStreamSynchronize(G.st));
        std::printf("screen: %.1f MB, built in %.0f ms, scale2 %.3e\n", draft_screen_bytes() / 1e6,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), ms.screen.scale2);
    }
    if (mode == "dump") {
        run_dump(G, fx, ms, argc > 2 ? argv[2] : "draft_dump.bin");
        return 0;
    }
    if (mode == "all" || mode == "check") run_screen_checks(G, fx, ck, ms);
    if (mode == "all" || mode == "check") run_tc_checks(G, fx, ck);
    G.m = ms;
    if (mode == "all" || mode == "check" || mode == "wide") run_wide_checks(G, fx, ck, "with the screen");
    if (mode == "all" || mode == "speed") {
        std::printf("with the candidate screen:\n");
        run_speed(G);
    }
    // the drafter's own matrices in NVFP4 (in place: the BF16 weights are gone afterwards)
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, fx.get("real_anchor").as<int>()[j], fx.get("real_pos").as<int>()[j], 0};
    RoundResult bf;
    if (mode == "all" || mode == "check") bf = run_round(G, real);   // ring 0 holds the real taps' cells (run_checks)
    CK(draft_compress(G.m, G.scratch, G.st));
    if (mode == "all" || mode == "check") run_fp4_checks(G, fx, ck, bf);
    if (mode == "all" || mode == "check" || mode == "wide") run_wide_checks(G, fx, ck, "fast drafter (screen, NVFP4, tensor-core attention)");
    if (mode == "all" || mode == "speed" || mode == "speed4" || mode == "hot") {
        std::printf("with the candidate screen and the NVFP4 drafter:\n");
        run_speed(G);
    }
    if (mode == "all" || mode == "hot") {   // hot vocabulary (README "Hot vocabulary"): kern_draft_tests hot [ids]
        const int hv = mode == "hot" && argc > 2 ? std::atoi(argv[2]) : 98304;
        const RoundResult full = run_round(G, real);
        void* hbuf = nullptr;
        CK(cudaMalloc(&hbuf, draft_screen_bytes(hv)));
        DraftModel mh = G.m;
        CK(draft_screen_build(mh, hbuf, G.st, hv));
        CK(cudaStreamSynchronize(G.st));
        std::vector<int> ids(size_t(mh.screen.M));
        CK(cudaMemcpy(ids.data(), mh.hot, ids.size() * 4, cudaMemcpyDeviceToHost));
        const DraftModel keep = G.m;
        G.m.screen = mh.screen, G.m.hot = mh.hot;
        const RoundResult hot = run_round(G, real);
        int cand_in = 0, cand_n = 0, same = 0, full_in = 0;
        for (size_t i = 0; i < hot.cand.size(); ++i, ++cand_n)
            cand_in += std::binary_search(ids.begin(), ids.end(), hot.cand[i]);
        for (size_t i = 0; i < full.drafts.size(); ++i) {
            same += hot.drafts[i] == full.drafts[i];
            full_in += std::binary_search(ids.begin(), ids.end(), full.drafts[i]);
        }
        ck.check(cand_in == cand_n && std::is_sorted(ids.begin(), ids.end()) &&
                     std::adjacent_find(ids.begin(), ids.end()) == ids.end() && ids.back() == kDraftAdded0 + kDraftAdded - 1,
                 "hot vocabulary %d rows: candidates in the hot set %d/%d, ids ascending and distinct; drafts equal to "
                 "the full screen's %d/%zu (full drafts in the set %d)", mh.screen.M, cand_in, cand_n, same,
                 full.drafts.size(), full_in);
        run_wide_checks(G, fx, ck, "hot vocabulary");
        if (mode == "hot") {
            std::printf("with the hot vocabulary (%d rows):\n", mh.screen.M);
            run_speed(G);
        }
        G.m = keep;
        CK(cudaFree(hbuf));
    }
    std::printf("%s: %d checks, %d failed\n", ck.failed ? "FAIL" : "PASS", ck.run, ck.failed);
    return ck.failed ? 1 : 0;
}
