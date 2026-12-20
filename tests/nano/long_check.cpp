// long_check.cpp - nano_long: long contexts through kern/dsa. A synthetic prompt of N tokens (the golden prompt
// repeated) on a model slice with a DSA layer (blocks 0..3 by default; block 3 is the first DSA block), fed once as
// prompt chunks and once as a prompt of N - K tokens then K decode steps (with probes, then through the decode
// graph): the streams after every sublayer must have the same bits at each of the last K positions. Positions past
// 2,048 take the indexer's top-2048, so this checks the sparse path, prompt against decode.
// Then the conversation cache's snapshot (forward.h): the state at N - K kept, the slot fed past it, put back, and the
// K decode steps again: the last position's streams as B's; the snapshot and restore times.
// --mtp N (with the head): greedy continuation of the long prompt without and with N drafts, the same tokens.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 180 build\nanoeng\bin\nano_long.exe [--blocks 4] [--n 6000] [--k 16]
//      [--chunk 512] [--mtp N] [--mtp-hot K] [--gen 24] [--trunk8 1] [--trunk4 1|groups] [--moe-host 1] [--moe-fused 0]
//      [--prompt-a8 1|2] [--a8-fused 0] [--trunk4-skip blocks] [--trunk4-file side file] [--prompt-moe4 1]
//      [--prompt-t4x2 1] [--speed R] [--speed-forms F,F,..] [--drift-form F] [--moe-sparse 1]
// --moe-host 1: prompt chunks' routed experts the old way (host sort, two launches per expert); --moe-fused 0: the
// grouped path as two launches (w1, w2) instead of one kernel. Every form must give the same bits.
// --prompt-a8 1|2 (with --trunk8; forward.h prompt_a8): prompt chunks on int8 activation rows, so A's last K rows no
// longer have the bits of B's decode steps: A against B reports the streams' relative L2 per sublayer and needs the
// same top-1 token at all K positions (with the head; a slice without it: the last sublayer within 10 %). C and D
// (decode steps after an int8 prompt) keep their same-bits checks. --a8-fused 0: the shared expert's w2 rows through
// bf16 and kern/prod's quantization instead of inside the activation (the same codes, so the same bits).
// --prompt-moe4 1 (forward.h prompt_moe4): prompt chunks' routed experts on two-term NVFP4 activation rows; like
// --prompt-a8, A against B then reports the drift instead of equal bits. --prompt-t4x2 1 (with --trunk4; forward.h
// prompt_t4x2): the prompt's NVFP4 block linears on two-term NVFP4 activation rows, the same kind of drift.
// --speed R: at the end, 4 R prompt reads of N - K tokens in this process, in the order A B B A, A with the prompt
// options above off (Forward::t4x2, moe4 false), B with those given on (the GPU's clock drifts between processes by
// more than the difference). --speed-forms F,F,..: one read per entry instead, F = 1 (t4x2) + 2 (moe4) + 4 (with
// --moe-sparse 1: h as A4 rows and w2 on them, Forward::w2a4; without 4 h f16) + 8 (with 4: w1 on Qwen's 128 x 32 tiles,
// Forward::w1wide false) + 16 (the quantization passes of lin() instead of the rows' producers writing the codes,
// Forward::qfuse false), e.g. 0,1,3,3,1,0; the mean per form.
// --drift-form F: sections A to D with that form (default: the options as given).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/json/json.h"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/generate.h"
#include "src/nano/weights.h"

using namespace fp4;

// The folder separator of the golden dump's paths.
#ifdef _WIN32
#define FP4_SEP "\\"
#else
#define FP4_SEP "/"
#endif

namespace {

std::string read_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::string s;
    char buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
    std::fclose(f);
    return s;
}

int run(int argc, char** argv) {
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");   // the golden data sits in the user's fp4-ref folder
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview",
                golden = std::string(home ? home : "C:") + "\\fp4-ref\\nano-golden\\capital-fr";
#else   // the same folders as WSL sees them
    const char* user = std::getenv("USER");   // WSL's user name is the Windows one on this machine
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview",
                golden = std::string("/mnt/c/Users/") + (user ? user : "") + "/fp4-ref/nano-golden/capital-fr";
#endif
    int blocks = 4, N = 6000, K = 16, chunk = 512, mtp = 0, mtp_hot = 0, gen = 24, trunk8 = 0, moe_host = 0, moe_fused = 1;
    int trunk4 = 0;   // weights.h parse_trunk4: 1 / all, or groups
    long long trunk4_skip = 0;   // weights.h parse_blocks
    std::string trunk4_file;
    int prompt_a8 = 0, a8_fused = 1, moe4 = 0, speed = 0, t4x2 = 0, moe_sparse = 0;
    std::vector<int> forms;   // --speed-forms
    int drift_form = -1;      // --drift-form
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--models") models = argv[++i];
        else if (a == "--golden") golden = argv[++i];
        else if (a == "--blocks") blocks = std::atoi(argv[++i]);
        else if (a == "--n") N = std::atoi(argv[++i]);
        else if (a == "--k") K = std::atoi(argv[++i]);
        else if (a == "--chunk") chunk = std::atoi(argv[++i]);
        else if (a == "--mtp") mtp = std::atoi(argv[++i]);
        else if (a == "--mtp-hot") mtp_hot = std::atoi(argv[++i]);
        else if (a == "--gen") gen = std::atoi(argv[++i]);
        else if (a == "--trunk8") trunk8 = std::atoi(argv[++i]);
        else if (a == "--trunk4") trunk4 = nano::parse_trunk4(argv[++i]);
        else if (a == "--trunk4-skip") trunk4_skip = nano::parse_blocks(argv[++i]);
        else if (a == "--trunk4-file") trunk4_file = argv[++i];
        else if (a == "--moe-host") moe_host = std::atoi(argv[++i]);
        else if (a == "--moe-fused") moe_fused = std::atoi(argv[++i]);
        else if (a == "--prompt-a8") prompt_a8 = std::atoi(argv[++i]);
        else if (a == "--a8-fused") a8_fused = std::atoi(argv[++i]);
        else if (a == "--prompt-moe4") moe4 = std::atoi(argv[++i]);
        else if (a == "--speed") speed = std::atoi(argv[++i]);
        else if (a == "--prompt-t4x2") t4x2 = std::atoi(argv[++i]);
        else if (a == "--moe-sparse") moe_sparse = std::atoi(argv[++i]);
        else if (a == "--drift-form") drift_form = std::atoi(argv[++i]);
        else if (a == "--speed-forms")
            for (const char* q = argv[++i]; *q;) {
                forms.push_back(std::atoi(q));
                while (*q && *q != ',') ++q;
                if (*q == ',') ++q;
            }
    }
    const bool a8 = prompt_a8 > 0 || moe4 != 0 || (t4x2 != 0 && trunk4 != 0);   // prompt rows without decode's bits
    if (K < 1 || K >= N) return std::printf("FAIL --k %d with --n %d\n", K, N), 1;
    if (trunk4 < 0) return std::printf("FAIL --trunk4: groups are gdp, dsa, dense, shared, latent, mtp (or 1 / all)\n"), 1;
    if (trunk4_skip < 0) return std::printf("FAIL --trunk4-skip: block numbers 0..39 and ranges joined by commas\n"), 1;
    const std::string itext = read_file(golden + FP4_SEP "ids.json");
    json::Document idj;
    if (itext.empty() || !idj.parse(itext)) return std::printf("FAIL cannot read %s\\ids.json\n", golden.c_str()), 1;
    std::vector<int32_t> base;
    for (const json::Value& v : idj.root()["ids"].items()) base.push_back(static_cast<int32_t>(v.as_int64()));
    if (base.empty()) return std::printf("FAIL no ids\n"), 1;
    std::vector<int32_t> ids(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) ids[static_cast<size_t>(i)] = base[static_cast<size_t>(i) % base.size()];

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    nano::PlanOptions po;
    po.end_block = blocks, po.head = mtp > 0 ? 1 : -1, po.mtp = mtp > 0, po.trunk8 = trunk8 != 0;
    po.trunk4 = static_cast<unsigned>(trunk4);
    po.trunk4_skip = static_cast<uint64_t>(trunk4_skip), po.trunk4_file = trunk4_file;
    po.moe_sparse = moe_sparse != 0;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = chunk;
    fo.max_logit_rows = a8 ? K : 1;   // prompt_a8: A's top-1 at each of the last K positions
    fo.prompt_a8 = prompt_a8;
    fo.prompt_moe4 = moe4 != 0;
    fo.prompt_t4x2 = t4x2 != 0 && trunk4 != 0;
    fo.max_context = N + gen + 8;
    fo.mtp = mtp;
    fo.mtp_hot = mtp_hot;
    fo.snapshots = 1;
    fo.moe_host = moe_host != 0;
    fo.moe_sparse = moe_sparse != 0;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    auto wr = nano::load(std::move(*plan), **arena, stream->get());
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    const nano::Weights& W = **wr;
    auto fr = nano::Forward::create(W, **arena, fo, stream->get());
    if (!fr) return std::printf("FAIL %s\n", fr.error().message.c_str()), 1;
    nano::Forward& F = **fr;
    F.moe_fused = moe_fused != 0;
    F.a8_fused = a8_fused != 0;
    if (drift_form >= 0) {
        F.t4x2 = (drift_form & 1) != 0;
        F.moe4 = (drift_form & 2) != 0;
        F.w2a4 = (drift_form & 4) != 0;
        F.qfuse = (drift_form & 16) == 0;
        std::printf("sections A to D: NVFP4 linears on %s rows, %s experts%s (--drift-form %d)\n", F.t4x2 && fo.prompt_t4x2 ? "A4" : "f16",
                    F.moe4 && fo.prompt_moe4 ? "A4" : "A16", F.moe4 && fo.prompt_moe4 && fo.moe_sparse ? F.w2a4 ? ", h A4" : ", h f16" : "",
                    drift_form);
    }
    std::printf("blocks 0..%d loaded in %.1f s; GPU arena %.2f GiB; context %d, caches %zu bytes per token; prompt %d tokens "
                "(%zu golden ids repeated), chunk %d; prompt experts %s%s; trunk8 %d, prompt_a8 %d%s%s\n",
                W.end_block() - 1, W.stats.total_s, (*arena)->device_used() / 1073741824.0, fo.max_context,
                nano::Forward::cache_bytes_per_token(fo), N, base.size(), chunk,
                moe_host ? "host-sorted" : moe_fused ? "grouped, one kernel" : "grouped, two launches",
                moe4 ? " on two-term FP4 rows (prompt_moe4)" : "", trunk8, prompt_a8,
                prompt_a8 > 0 ? prompt_a8 == 2 ? " (scale per 32 values)" : " (scale per row)" : "",
                fo.prompt_t4x2 ? "; NVFP4 linears on two-term FP4 rows (prompt_t4x2)" : "");
    if (a8 && a8_fused == 0) std::printf("  shared w2 rows: bf16, then kern/prod's quantization (--a8-fused 0)\n");

    using clk = std::chrono::steady_clock;
    const size_t RS = static_cast<size_t>(nano::kStreams) * nano::kDim;
    std::map<int, std::vector<uint16_t>> cap[2];   // per sublayer: streams of positions N-K .. N-1
    int form = 0;
    F.probe.streams = [&](int sub, int p0, int n, const uint16_t* R) {
        const int a = std::max(p0, N - K), b = std::min(p0 + n, N);
        if (sub < 0 || a >= b) return;
        std::vector<uint16_t>& v = cap[form][sub];
        if (v.empty()) v.assign(static_cast<size_t>(K) * RS, 0);
        cudaMemcpy(v.data() + static_cast<size_t>(a - (N - K)) * RS, R + static_cast<size_t>(a - p0) * RS,
                   static_cast<size_t>(b - a) * RS * 2, cudaMemcpyDeviceToHost);
    };
    // A: the whole prompt in chunks
    if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
    // prompt_a8 with the head: the top-1 token of each of the last K positions, A's from its prompt rows, B's per step
    const bool top1 = a8 && W.has_head();
    std::vector<int32_t> a_top(static_cast<size_t>(K), -1), b_top(static_cast<size_t>(K), -1);
    auto t0 = clk::now();
    if (auto r = F.run(ids, a8 ? K : 1); !r) return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
    const double a_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    if (top1)
        if (auto r = F.argmax(a_top); !r) return std::printf("FAIL argmax: %s\n", r.error().message.c_str()), 1;
    // B: N - K in chunks, then K decode steps
    form = 1;
    if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
    if (auto r = F.run(std::span<const int32_t>(ids.data(), static_cast<size_t>(N - K)), 1); !r)
        return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
    for (int i = N - K; i < N; ++i) {
        if (auto r = F.run(std::span<const int32_t>(&ids[static_cast<size_t>(i)], 1), 1); !r)
            return std::printf("FAIL decode step at %d: %s\n", i, r.error().message.c_str()), 1;
        if (top1)
            if (auto r = F.argmax(std::span<int32_t>(&b_top[static_cast<size_t>(i - (N - K))], 1)); !r)
                return std::printf("FAIL argmax: %s\n", r.error().message.c_str()), 1;
    }
    uint64_t digest = 1469598103934665603ull;   // of A's streams at the last K positions: to compare runs bit for bit
    for (const auto& [sub, va] : cap[0])
        for (size_t i = 0; i < va.size() * 2; ++i) digest = (digest ^ reinterpret_cast<const uint8_t*>(va.data())[i]) * 1099511628211ull;
    std::printf("A: prompt of %d tokens with probes %.0f ms (streams digest %016llx); B: prompt of %d, then %d decode steps (positions "
                "%d..%d)\n",
                N, a_ms, static_cast<unsigned long long>(digest), N - K, K, N - K, N - 1);
    bool ok = !cap[0].empty() && cap[0].size() == cap[1].size();
    int last_sub = -1;
    double last_rel = 0;
    auto bf = [](uint16_t b) {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return static_cast<double>(f);
    };
    for (const auto& [sub, va] : cap[0]) {
        const auto it = cap[1].find(sub);
        if (it == cap[1].end()) {
            ok = false;
            continue;
        }
        if (a8) {   // int8 prompt rows (A) against decode rows (B): how far apart, not whether equal
            double num = 0, den = 0;
            for (size_t i = 0; i < va.size(); ++i) {
                const double a = bf(va[i]), b = bf(it->second[i]);
                num += (a - b) * (a - b), den += b * b;
            }
            last_rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
            std::printf("  sublayer %2d %c: streams relative L2 %.2e over the last %d positions\n", sub, W.config.pattern[static_cast<size_t>(sub)],
                        last_rel, K);
            last_sub = std::max(last_sub, sub);
            continue;
        }
        int diff = 0, first = -1;
        for (int p = 0; p < K; ++p)
            if (std::memcmp(va.data() + static_cast<size_t>(p) * RS, it->second.data() + static_cast<size_t>(p) * RS, RS * 2) != 0) {
                ++diff;
                if (first < 0) first = N - K + p;
            }
        std::printf("  sublayer %2d %c: %s", sub, W.config.pattern[static_cast<size_t>(sub)], diff ? "" : "same bits at all positions\n");
        if (diff) std::printf("%d of %d positions DIFFER (first at %d)\n", diff, K, first), ok = false;
        last_sub = std::max(last_sub, sub);
    }
    if (!a8) {
        std::printf("prompt path vs decode steps (probes): %s\n", ok ? "same bits" : "DIFFER");
    } else if (top1) {
        int agree = 0;
        for (int p = 0; p < K; ++p) agree += a_top[static_cast<size_t>(p)] == b_top[static_cast<size_t>(p)];
        std::printf("int8 prompt path vs decode steps: last sublayer's streams %.2e apart; top-1 the same at %d of %d positions%s\n", last_rel,
                    agree, K, agree == K ? "" : " (DIFFER)");
        for (int p = 0; p < K; ++p)
            if (a_top[static_cast<size_t>(p)] != b_top[static_cast<size_t>(p)])
                std::printf("  position %d: prompt %d, decode %d\n", N - K + p, a_top[static_cast<size_t>(p)], b_top[static_cast<size_t>(p)]);
        ok = ok && agree == K;
    } else {
        std::printf("int8 prompt path vs decode steps: last sublayer's streams %.2e apart (bound 1e-1; no head here)\n", last_rel);
        ok = ok && last_rel < 0.1;
    }

    // C: as B through the decode graph, no probes; the last position's streams against B's
    F.probe = {};
    F.graphs = true;
    if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
    t0 = clk::now();
    if (auto r = F.run(std::span<const int32_t>(ids.data(), static_cast<size_t>(N - K)), 1); !r)
        return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
    const double c_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    std::vector<double> ms;
    for (int i = N - K; i < N; ++i) {
        const auto t1 = clk::now();
        if (auto r = F.run(std::span<const int32_t>(&ids[static_cast<size_t>(i)], 1), 1); !r)
            return std::printf("FAIL graph step at %d: %s\n", i, r.error().message.c_str()), 1;
        ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - t1).count());
    }
    std::vector<uint16_t> st(RS);
    cudaMemcpy(st.data(), F.streams(), RS * 2, cudaMemcpyDeviceToHost);
    const bool graph_same = last_sub >= 0 && std::memcmp(st.data(), cap[1][last_sub].data() + static_cast<size_t>(K - 1) * RS, RS * 2) == 0;
    std::sort(ms.begin(), ms.end());
    uint64_t c_digest = 1469598103934665603ull;   // C's last position: the prompt path without probes, run to run
    for (size_t i = 0; i < st.size() * 2; ++i) c_digest = (c_digest ^ reinterpret_cast<const uint8_t*>(st.data())[i]) * 1099511628211ull;
    std::printf("C: prompt of %d tokens %.0f ms (%.0f tok/s), decode graph step at ~%d median %.2f ms; last position %s B's (streams "
                "digest %016llx)\n", N - K, c_ms, (N - K) / c_ms * 1000.0, N, ms[ms.size() / 2], graph_same ? "same bits as" : "DIFFERS from",
                static_cast<unsigned long long>(c_digest));
    ok = ok && graph_same;

    // D: snapshot at N - K, the rest read as a prompt chunk, restore, the K steps again
    {
        if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
        if (auto r = F.run(std::span<const int32_t>(ids.data(), static_cast<size_t>(N - K)), 1); !r)
            return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
        std::vector<double> snap_ms, rest_ms;
        for (int t = 0; t < 5; ++t) {
            const auto t1 = clk::now();
            if (auto r = F.snapshot(0, 0); !r) return std::printf("FAIL snapshot: %s\n", r.error().message.c_str()), 1;
            snap_ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - t1).count());
        }
        if (auto r = F.run(std::span<const int32_t>(ids.data() + (N - K), static_cast<size_t>(K)), 1); !r)
            return std::printf("FAIL prompt rest: %s\n", r.error().message.c_str()), 1;
        for (int t = 0; t < 5; ++t) {
            const auto t1 = clk::now();
            if (auto r = F.restore(0, 0); !r) return std::printf("FAIL restore: %s\n", r.error().message.c_str()), 1;
            rest_ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - t1).count());
        }
        for (int i = N - K; i < N; ++i)
            if (auto r = F.run(std::span<const int32_t>(&ids[static_cast<size_t>(i)], 1), 1); !r)
                return std::printf("FAIL step after restore at %d: %s\n", i, r.error().message.c_str()), 1;
        cudaMemcpy(st.data(), F.streams(), RS * 2, cudaMemcpyDeviceToHost);
        const bool same = std::memcmp(st.data(), cap[1][last_sub].data() + static_cast<size_t>(K - 1) * RS, RS * 2) == 0;
        std::sort(snap_ms.begin(), snap_ms.end());
        std::sort(rest_ms.begin(), rest_ms.end());
        std::printf("D: snapshot at %d (%.1f MB) %.2f ms, restore %.2f ms (medians of 5, with a stream sync); %d steps after the restore: last "
                    "position %s B's\n",
                    N - K, nano::Forward::snapshot_bytes(fo) / 1e6, snap_ms[2], rest_ms[2], K, same ? "same bits as" : "DIFFERS from");
        ok = ok && same;
    }

    // E: prompt reads in this process, the prompt options off and on (A B B A), or the forms of --speed-forms
    const int on = (fo.prompt_t4x2 ? 1 : 0) | (moe4 ? 2 : 0);
    if (forms.empty() && speed > 0 && on)
        for (int r = 0; r < speed; ++r) forms.insert(forms.end(), {0, on, on, 0});
    if (!forms.empty()) {
        std::map<int, std::vector<double>> t;
        for (const int f : forms) {
            F.t4x2 = (f & 1) != 0;
            F.moe4 = (f & 2) != 0;
            F.w2a4 = (f & 4) != 0;
            F.w1wide = (f & 8) == 0;
            F.qfuse = (f & 16) == 0;
            if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
            const auto t1 = clk::now();
            if (auto r = F.run(std::span<const int32_t>(ids.data(), static_cast<size_t>(N - K)), 1); !r)
                return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
            t[f].push_back(std::chrono::duration<double, std::milli>(clk::now() - t1).count());
        }
        F.t4x2 = F.moe4 = F.w2a4 = F.w1wide = F.qfuse = true;
        std::map<int, double> mean;
        for (const auto& [f, v] : t) {
            double sum = 0;
            for (double x : v) sum += x;
            mean[f] = sum / static_cast<double>(v.size());
            std::string all;
            for (double x : v) all += std::format(" {:.0f}", (N - K) / x * 1000.0);
            std::printf("E: form %d (%s, %s experts%s%s), %zu reads of %d tokens: mean %.0f ms (%.0f tok/s); tok/s%s\n", f,
                        f & 1 ? "NVFP4 linears on A4 rows" : "NVFP4 linears on f16 rows", f & 2 ? "A4" : "A16",
                        (f & 2) && fo.moe_sparse ? (f & 4) ? (f & 8) ? ", h A4, w1 128 x 32" : ", h A4" : ", h f16" : "",
                        f & 16 ? ", quantization passes" : "", v.size(), N - K, mean[f],
                        (N - K) / mean[f] * 1000.0, all.c_str());
        }
        for (const auto& [f, m] : mean)
            if (f != mean.begin()->first)
                std::printf("E: form %d against form %d %+.1f %% tok/s\n", f, mean.begin()->first, (mean.begin()->second / m - 1.0) * 100.0);
    }

    if (mtp > 0) {
        nano::GenOptions go;
        go.n = gen;
        go.sp.temperature = 0.0f;
        go.stop = false;
        std::vector<int32_t> plain;
        for (int m : {0, mtp}) {
            go.mtp = m;
            nano::GenStats gs;
            auto g = nano::generate(F, 0, ids, go, &gs);
            if (!g) return std::printf("FAIL generate (mtp %d): %s\n", m, g.error().message.c_str()), 1;
            std::printf("generate after %d tokens, mtp %d: %zu tokens in %d rounds, %d of %d drafts kept\n", N, m, g->size(), gs.rounds,
                        gs.accepted, gs.drafted);
            if (m == 0) plain = *g;
            else if (*g != plain) std::printf("MTP tokens DIFFER from plain decoding\n"), ok = false;
        }
        if (ok) std::printf("MTP tokens are those of plain decoding\n");
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
