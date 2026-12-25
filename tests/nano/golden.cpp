// golden.cpp - nano_golden: runs the golden prompt of tools/nano/ref (golden.py's dump, manifest.json) through the GPU
// engine and compares block by block: the embedding, the three streams after every sublayer's write and what each
// sublayer wrote (relative L2 and max error over all positions), the router's expert sets, the final hidden, the
// top-1 token of every position's logits, then the greedy continuation. --blocks a:b loads only blocks [a, b) (N = 0:N)
// and feeds them the reference's streams from before block a: a slice that fits beside other GPU work, compared block
// by block without the error the earlier blocks add (the head is checked when b = 40, the continuation only for the
// whole model). Exit 0 if the agreement is within the bounds below.
// --mtp N: the MTP head too; the greedy continuation in speculative rounds of N drafts, and --timed generates N
// tokens greedy without and with drafts (the same tokens, or FAIL), per-round times. --head 1: the head after a
// truncated model (blocks 0..b-1; the head's checks are skipped, but --mtp and --timed run the whole token path).
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 180 build\nanoeng\bin\nano_golden.exe [--golden dir] [--blocks a:b] [--gen N] [--step 1] [--timed N]
//      [--trunk8 1] [--head8 1] [--trunk4 1|groups] [--t4-rtn 1] [--mtp N] [--mtp-hot K] [--head 1] [--prompt-a8 1|2]
//      [--head-screen C]
// --head-screen C (with --head8; head_screen.h): greedy decode rows through the 4-bit head screen, at most C ids
// rescored per row; the timed steps then print the screen's counts (the digest covers the screen's values too).
//      [--prompt-moe4 1] [--prompt-t4x2 1] [--moe-sparse 1]
// --moe-sparse 1 (forward.h moe_sparse; the App's form): the routed experts' w2 over the hidden units in use only.
// --expert-s2 1 (with --moe-sparse 1; weights.h expert_s2, lever 61): the experts' scales as 2-bit steps (the same bits).
// --trunk4: the block linears (1: all; or groups such as gdp,dsa,dense,shared,latent,mtp) as NVFP4 (weights.h);
// --t4-rtn 1: RTN block scales (no search). --trunk4-skip 0-2,38-39: those blocks left out of trunk4 (weights.h);
// --trunk4-file <side file>: calibrated NVFP4 values (tools/w4cal/nano_w4cal.py) for the matrices it holds.
// --prompt-a8 1|2 (with --trunk8; forward.h prompt_a8): the prompt's K8 block linears on int8 activation rows (1: a
// scale per row, 2: a power-of-two scale per 32 values); the greedy continuation's decode steps stay as they are.
// --prompt-moe4 1 (forward.h prompt_moe4): the prompt's routed experts on two-term FP4 activation rows.
// --prompt-t4x2 1 (with --trunk4; forward.h prompt_t4x2): the prompt's NVFP4 block linears on two-term FP4 activation rows.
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

// The folder separator of the golden dump's paths.
#ifdef _WIN32
#define FP4_SEP "\\"
#else
#define FP4_SEP "/"
#endif

namespace {

using namespace fp4;

std::string read_file(const std::string& path) {
    std::string text;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return text;
    char buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    std::fclose(f);
    return text;
}

template <class T>
std::vector<T> read_array(const std::string& path, size_t count) {
    std::vector<T> v(count);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    const size_t got = std::fread(v.data(), sizeof(T), count, f);
    std::fclose(f);
    if (got != count) v.clear();
    return v;
}

float bf16f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float rbf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return bf16f(static_cast<uint16_t>(u >> 16));
}

struct Err {
    double rel = 0, max_abs = 0, ref_max = 0;
};
Err compare(const float* got, const float* ref, size_t n) {
    double num = 0, den = 0;
    Err e;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d, den += static_cast<double>(ref[i]) * ref[i];
        e.max_abs = std::max(e.max_abs, std::fabs(d));
        e.ref_max = std::max(e.ref_max, std::fabs(static_cast<double>(ref[i])));
    }
    e.rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return e;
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
    int first_block = 0, end_block = nano::kBlocks, gen = -1;
    bool step = false;   // --step 1: the prompt one token per run() (the decode path: one row, cache and state carried)
    std::string dump_logits;
    int timed = 0, mtp = 0, mtp_hot = 0, head = -1, prompt_a8 = 0, head_screen = 0, prompt_moe4 = 0, prompt_t4x2 = 0, prompt_moe8 = 0, chunk = 64, sub_digest = 0;
    bool kv8 = false;
    nano::PlanOptions po;   // --trunk8 / --head8: the block linears / the head as K8       // --timed N: afterwards, without probes, the prompt once more and N decode steps, timed
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--models") models = argv[++i];
        else if (a == "--golden") golden = argv[++i];
        else if (a == "--blocks") {
            const std::string v = argv[++i];
            const size_t colon = v.find(':');
            if (colon == std::string::npos) end_block = std::atoi(v.c_str());
            else first_block = std::atoi(v.substr(0, colon).c_str()), end_block = std::atoi(v.substr(colon + 1).c_str());
        }
        else if (a == "--gen") gen = std::atoi(argv[++i]);
        else if (a == "--step") step = std::atoi(argv[++i]) != 0;
        else if (a == "--timed") timed = std::atoi(argv[++i]);
        else if (a == "--trunk8") po.trunk8 = std::atoi(argv[++i]) != 0;
        else if (a == "--head8") po.head8 = std::atoi(argv[++i]) != 0;
        else if (a == "--trunk4") {
            const int g = nano::parse_trunk4(argv[++i]);
            if (g < 0) return std::printf("FAIL --trunk4 %s: groups are gdp, dsa, dense, shared, latent, mtp (or 1 / all)\n", argv[i]), 1;
            po.trunk4 = static_cast<unsigned>(g);
        }
        else if (a == "--t4-rtn") po.t4_search = std::atoi(argv[++i]) == 0;
        else if (a == "--trunk4-skip") {
            const long long b = nano::parse_blocks(argv[++i]);
            if (b < 0) return std::printf("FAIL --trunk4-skip %s: block numbers 0..39 and ranges joined by commas\n", argv[i]), 1;
            po.trunk4_skip = static_cast<uint64_t>(b);
        }
        else if (a == "--trunk4-file") po.trunk4_file = argv[++i];
        else if (a == "--vq") po.vq_dir = argv[++i];   // Flash: the hVQ release's folder
        else if (a == "--vq-r13") po.vq_residual = std::atoi(argv[++i]) == 0;
        else if (a == "--kv8") kv8 = std::atoi(argv[++i]) != 0;
        else if (a == "--mtp") mtp = std::atoi(argv[++i]);
        else if (a == "--mtp-hot") mtp_hot = std::atoi(argv[++i]);
        else if (a == "--head") head = std::atoi(argv[++i]);
        else if (a == "--prompt-a8") prompt_a8 = std::atoi(argv[++i]);
        else if (a == "--head-screen") head_screen = std::atoi(argv[++i]);
        else if (a == "--prompt-moe4") prompt_moe4 = std::atoi(argv[++i]);
        else if (a == "--prompt-moe8") prompt_moe8 = std::atoi(argv[++i]);
        else if (a == "--chunk") chunk = std::atoi(argv[++i]);
        else if (a == "--dump-logits") dump_logits = argv[++i];   // f32 [rows][vocabulary]
        else if (a == "--sub-digest") sub_digest = std::atoi(argv[++i]);
        else if (a == "--prompt-t4x2") prompt_t4x2 = std::atoi(argv[++i]);
        else if (a == "--moe-sparse") po.moe_sparse = std::atoi(argv[++i]) != 0;
        else if (a == "--expert-s2") po.expert_s2 = std::atoi(argv[++i]) != 0;
    }
    const std::string mtext = read_file(golden + FP4_SEP "manifest.json"), itext = read_file(golden + FP4_SEP "ids.json");
    json::Document man, idj;
    if (mtext.empty() || !man.parse(mtext) || itext.empty() || !idj.parse(itext)) return std::printf("FAIL cannot read %s\\manifest.json / ids.json\n", golden.c_str()), 1;
    std::vector<int32_t> ids;
    for (const json::Value& v : idj.root()["ids"].items()) ids.push_back(static_cast<int32_t>(v.as_int64()));
    const int T = static_cast<int>(ids.size());
    const size_t D = nano::kDim;
    std::printf("golden %s: %d prompt ids, options bf16_act %d mx8 %d fp8_kv %d\n", golden.c_str(), T,
                man.root()["options"]["bf16_act"].as_bool(), man.root()["options"]["mx8"].as_bool(), man.root()["options"]["fp8_kv"].as_bool());
    const auto emb = read_array<float>(golden + FP4_SEP "embedding.f32", T * D);
    const auto streams = read_array<float>(golden + FP4_SEP "streams.f32", static_cast<size_t>(nano::kSublayers) * T * 3 * D);
    const auto outs = read_array<float>(golden + FP4_SEP "sublayer_out.f32", static_cast<size_t>(nano::kSublayers) * T * D);
    const auto hidden = read_array<float>(golden + FP4_SEP "final_hidden.f32", T * D);
    const auto top_ids = read_array<int32_t>(golden + FP4_SEP "logits_top20_ids.i32", T * 20ull);
    const auto top_vals = read_array<float>(golden + FP4_SEP "logits_top20_vals.f32", T * 20ull);
    const auto last = read_array<float>(golden + FP4_SEP "logits_last.f32", nano::kVocab);
    const auto rexp = read_array<int32_t>(golden + FP4_SEP "router_experts.i32", static_cast<size_t>(nano::kMoeLayers) * T * 10);
    const bool sub_dump = !streams.empty() && !outs.empty();   // a long prompt's dump may come without them
    if (emb.empty() || (!sub_dump && first_block > 0) || hidden.empty() || top_ids.empty() || last.empty() || rexp.empty())
        return std::printf("FAIL a dump file is missing or short\n"), 1;
    std::vector<int32_t> greedy;
    {
        const std::string g = read_file(golden + FP4_SEP "generated.json");
        json::Document gd;
        if (!g.empty() && gd.parse(g))
            for (const json::Value& v : gd.root()["greedy_ids"].items()) greedy.push_back(static_cast<int32_t>(v.as_int64()));
    }

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    po.first_block = first_block, po.end_block = end_block, po.head = head, po.mtp = mtp > 0;
    po.head_screen = head_screen > 0;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = chunk;
    fo.max_logit_rows = std::min(T, chunk);
    fo.mtp = mtp;
    fo.mtp_hot = mtp_hot;
    fo.prompt_a8 = prompt_a8;
    fo.head_screen = head_screen;
    fo.prompt_moe4 = prompt_moe4 != 0;
    fo.prompt_moe8 = prompt_moe8 != 0;
    fo.prompt_t4x2 = prompt_t4x2 != 0;
    fo.kv8 = kv8;
    fo.max_context = std::max(fo.max_context, T + std::max(gen, 0) + 2 * timed + 64);
    fo.moe_sparse = po.moe_sparse;
    nano::ForwardOptions fo_full = fo;   // --mtp-hot: a second Forward with the whole head's drafts, to compare
    fo_full.mtp_hot = 0;
    // and without the head screen: its MTP drafts would take the screen's 4-bit values, not the whole K8 head's
    fo_full.head_screen = 0;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo) +
                                    (mtp_hot > 0 ? nano::Forward::device_bytes(fo_full) : 0));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    auto wr = nano::load(std::move(*plan), **arena, stream->get());
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    const nano::Weights& W = **wr;
    std::printf("loaded blocks %d..%d of %d in %.1f s; GPU arena %.2f GiB; trunk8 %d, head8 %d, trunk4 %s%s, prompt_a8 %d, prompt_moe4 %d, "
                "prompt_t4x2 %d\n", W.first_block(),
                W.end_block() - 1, nano::kBlocks, W.stats.total_s, (*arena)->device_used() / 1073741824.0, po.trunk8, po.head8,
                nano::trunk4_text(po.trunk4).c_str(), po.trunk4 && !po.t4_search ? " (RTN scales)" : "", prompt_a8, prompt_moe4, prompt_t4x2);
    if (po.trunk4)
        std::printf("trunk4: %d NVFP4 matrices, blocks left out: %s; %d from the side file %s (%.2f GB in %.1f s), the rest rounded at load\n",
                    W.plan().n_q4, nano::blocks_text(po.trunk4_skip).c_str(), W.stats.t4_file_mats,
                    po.trunk4_file.empty() ? "(none)" : po.trunk4_file.string().c_str(), W.stats.t4_file_bytes / 1e9, W.stats.t4_file_s);
    auto fr = nano::Forward::create(W, **arena, fo, stream->get());
    if (!fr) return std::printf("FAIL %s\n", fr.error().message.c_str()), 1;
    nano::Forward& F = **fr;
    if (head_screen > 0) F.screen(0, 0.0f);   // greedy rows: margin 0

    // Probes: copy what the engine has into host arrays laid out as the dumps.
    const size_t subs_kept = sub_dump ? static_cast<size_t>(nano::kSublayers) : 0;
    std::vector<float> g_streams(subs_kept * T * 3 * D, NAN), g_outs(subs_kept * T * D, NAN), g_emb(T * D), g_hidden(T * D);
    std::vector<int32_t> g_rexp(static_cast<size_t>(nano::kMoeLayers) * T * 10, -1);
    std::vector<uint16_t> tmp(static_cast<size_t>(T) * 3 * D);
    std::vector<float> f1(static_cast<size_t>(T) * D), f2(static_cast<size_t>(T) * D);
    F.probe.streams = [&](int sub, int p0, int n, const uint16_t* R) {
        cudaMemcpy(tmp.data(), R, static_cast<size_t>(n) * 3 * D * 2, cudaMemcpyDeviceToHost);
        if (sub < 0) {
            for (int r = 0; r < n; ++r)
                for (size_t c = 0; c < D; ++c) g_emb[(p0 + r) * D + c] = bf16f(tmp[r * 3 * D + c]);
            return;
        }
        if (sub_digest) {   // --sub-digest 1: two runs' lines differ first where the engine is not repeatable
            uint64_t h = 1469598103934665603ull;
            for (size_t i = 0; i < static_cast<size_t>(n) * 3 * D; ++i) h = (h ^ tmp[i]) * 1099511628211ull;
            std::printf("sub %d %c rows %d..%d %016llx\n", sub, W.config.pattern[static_cast<size_t>(sub)], p0, p0 + n - 1, static_cast<unsigned long long>(h));
        }
        if (!sub_dump) return;
        for (size_t i = 0; i < static_cast<size_t>(n) * 3 * D; ++i) g_streams[(static_cast<size_t>(sub) * T + p0) * 3 * D + i] = bf16f(tmp[i]);
    };
    if (sub_dump) F.probe.output = [&](int sub, int p0, int n, const float* u1, const float* u2) {
        cudaMemcpy(f1.data(), u1, static_cast<size_t>(n) * D * 4, cudaMemcpyDeviceToHost);
        if (u2) cudaMemcpy(f2.data(), u2, static_cast<size_t>(n) * D * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < static_cast<size_t>(n) * D; ++i)
            g_outs[(static_cast<size_t>(sub) * T + p0) * D + i] = u2 ? rbf(f1[i]) + rbf(f2[i]) : rbf(f1[i]);
    };
    F.probe.hidden = [&](int p0, int n, const uint16_t* h) {
        cudaMemcpy(tmp.data(), h, static_cast<size_t>(n) * D * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < static_cast<size_t>(n) * D; ++i) g_hidden[p0 * D + i] = bf16f(tmp[i]);
    };
    F.probe.router = [&](int moe, int p0, int n, const int32_t* rid, const float*) {
        std::memcpy(&g_rexp[(static_cast<size_t>(moe) * T + p0) * 10], rid, static_cast<size_t>(n) * 40);
    };
    const int lrows = fo.max_logit_rows;
    std::vector<uint16_t> input;
    if (W.first_block() > 0) {   // the reference's streams after the sublayer before the slice's first mixer
        const int sub = W.config.blocks[static_cast<size_t>(W.first_block())].mixer - 1;
        input.resize(static_cast<size_t>(T) * 3 * D);
        for (size_t i = 0; i < input.size(); ++i) {
            const float v = streams[static_cast<size_t>(sub) * T * 3 * D + i];
            uint32_t u;
            std::memcpy(&u, &v, 4);
            input[i] = static_cast<uint16_t>(u >> 16);   // BF16 values widened: exact
        }
        F.input_streams = input.data();
    }
    std::vector<float> lg(static_cast<size_t>(lrows) * nano::kVocab);
    // --timed N: without probes, the prompt once more and N decode steps, once with the launches one by one and once
    // through the decode graph; wall time of run() per step, and a digest of the last step's streams and logits, which
    // must be equal in both forms.
    auto time_decode = [&]() -> int {
        if (timed <= 0) return 0;
        F.probe = {};
        using clk = std::chrono::steady_clock;
        uint64_t digest[2] = {};
        for (int form = 0; form < 2; ++form) {
            F.graphs = form == 1;
            if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
            if (!input.empty()) F.input_streams = input.data();
            const auto t0 = clk::now();
            if (auto r = F.run(ids, 1); !r) return std::printf("FAIL timed prompt: %s\n", r.error().message.c_str()), 1;
            const double prompt_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            if (!input.empty()) F.input_streams = input.data() + static_cast<size_t>(T - 1) * 3 * D;
            std::vector<double> ms;
            F.reset_screen_stats();
            for (int i = 0; i < timed; ++i) {
                const int32_t id = greedy.empty() ? ids.back() : greedy[static_cast<size_t>(i) % greedy.size()];
                const auto t1 = clk::now();
                if (auto r = F.run(std::span<const int32_t>(&id, 1), 1); !r) return std::printf("FAIL timed step: %s\n", r.error().message.c_str()), 1;
                ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - t1).count());
            }
            std::vector<uint16_t> st(3 * D);
            cudaMemcpy(st.data(), F.streams(), st.size() * 2, cudaMemcpyDeviceToHost);
            uint64_t h = 1469598103934665603ull;
            auto mix = [&](const void* q, size_t bytes) {
                for (size_t i = 0; i < bytes; ++i) h = (h ^ static_cast<const uint8_t*>(q)[i]) * 1099511628211ull;
            };
            mix(st.data(), st.size() * 2);
            if (W.has_head()) {
                std::vector<float> l(nano::kVocab);
                cudaMemcpy(l.data(), F.logits(), l.size() * 4, cudaMemcpyDeviceToHost);
                mix(l.data(), l.size() * 4);
            }
            digest[form] = h;
            std::sort(ms.begin(), ms.end());
            std::printf("timed blocks %d..%d, %s: prompt of %d tokens %.1f ms; decode step median %.2f ms, min %.2f, max %.2f (%d steps), digest %016llx\n",
                        W.first_block(), W.end_block() - 1, form ? "graph" : "launches", T, prompt_ms, ms[ms.size() / 2], ms.front(),
                        ms.back(), timed, static_cast<unsigned long long>(h));
            if (head_screen > 0) {
                const auto& ss = F.screen_stats();
                std::printf("  head screen: %lld steps; full head in %lld; %.1f ids rescored per row, the most %d\n", ss.steps,
                            ss.fallback_steps, ss.rows > ss.fallback_rows ? static_cast<double>(ss.rescored) / (ss.rows - ss.fallback_rows) : 0.0,
                            ss.most);
            }
        }
        std::printf("decode graph %s the launches one by one\n", digest[0] == digest[1] ? "gives the same bits as" : "DIFFERS from");
        if (digest[0] != digest[1]) return 1;
        if (mtp <= 0) return 0;
        // greedy, `timed` tokens without and with drafts: the same tokens; per-round times
        nano::GenOptions go;
        go.n = timed;
        go.sp.temperature = 0.0f;
        go.stop = false;
        // runs: without drafts, the head's drafts of depth 1 .. mtp, oracle drafts of depth mtp (generate.h)
        std::vector<int32_t> plain;
        bool same = true;
        auto median = [](std::vector<double> v) { return v.empty() ? 0.0 : (std::sort(v.begin(), v.end()), v[v.size() / 2]); };
        for (int k = 0; k <= mtp + 1; ++k) {
            const bool oracle = k == mtp + 1;
            go.mtp = oracle ? mtp : k;
            go.oracle = oracle ? std::span<const int32_t>(plain) : std::span<const int32_t>();
            nano::GenStats gs;
            auto g = nano::generate(F, 0, ids, go, &gs);
            if (!g) return std::printf("FAIL generate (mtp %d): %s\n", go.mtp, g.error().message.c_str()), 1;
            const size_t toks = g->size() - 1;
            std::printf("timed generate, mtp %d%s: %zu tokens after the first in %d rounds: round median %.2f ms (draft %.2f + verify %.2f); "
                        "%.2f tokens per round, %.2f ms per token; drafts kept %d of %d\n",
                        go.mtp, oracle ? " (oracle drafts)" : "", toks, gs.rounds, median(gs.round_ms), median(gs.draft_ms),
                        median(gs.verify_ms), static_cast<double>(toks) / gs.rounds, gs.decode_ms / static_cast<double>(toks), gs.accepted,
                        gs.drafted);
            if (k == 0) {
                plain = *g;
                continue;
            }
            const bool eq = *g == plain;
            if (!eq) {
                size_t i = 0;
                while (i < plain.size() && i < g->size() && plain[i] == (*g)[i]) ++i;
                std::printf("FAIL mtp %d%s: the tokens differ from those without drafts at token %zu\n", go.mtp, oracle ? " (oracle)" : "", i);
            }
            same = same && eq;
        }
        std::printf("mtp 1..%d and oracle drafts: the tokens %s those without drafts (%zu tokens)\n", mtp, same ? "equal" : "DIFFER from",
                    plain.size());
        if (!same) return 1;
        if (mtp_hot <= 0 || W.first_block() > 0) return 0;
        // --mtp-hot: drafts of depth 1 along the plain tokens, beside a Forward with the whole head: the hot logits must
        // have the bits of the whole head's at the hot ids, and the drafts agree where the whole head's choice is hot. The
        // hot ids are those of each draft (the ring, forward.h mtp_hot_extra, takes the plain tokens the drafts miss).
        auto f2 = nano::Forward::create(W, **arena, fo_full, stream->get());
        if (!f2) return std::printf("FAIL %s\n", f2.error().message.c_str()), 1;
        nano::Forward& G = **f2;
        const std::span<const int32_t> hot = F.hot_ids();   // the Forward's own ids: a ring row's id changes in place
        std::vector<float> lh(hot.size()), lf(nano::kVocab);
        int bad = 0, steps = 0, in_hot = 0, agree = 0;
        for (nano::Forward* X : {&F, &G}) {
            X->graphs = true;
            if (auto r = X->reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
            if (auto r = X->run(ids, 1); !r) return std::printf("FAIL hot prompt: %s\n", r.error().message.c_str()), 1;
        }
        const int sl = 0;
        for (size_t i = 0; i + 1 < plain.size(); ++i, ++steps) {
            int32_t dh = -1, df = -1;
            if (auto r = F.draft(std::span<const int>(&sl, 1), std::span<const int32_t>(&plain[i], 1), 1, std::span<int32_t>(&dh, 1)); !r)
                return std::printf("FAIL hot draft: %s\n", r.error().message.c_str()), 1;
            if (auto r = G.draft(std::span<const int>(&sl, 1), std::span<const int32_t>(&plain[i], 1), 1, std::span<int32_t>(&df, 1)); !r)
                return std::printf("FAIL draft: %s\n", r.error().message.c_str()), 1;
            cudaMemcpy(lh.data(), F.logits(), lh.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(lf.data(), G.logits(), lf.size() * 4, cudaMemcpyDeviceToHost);
            for (size_t j = 0; j < hot.size(); ++j) bad += std::memcmp(&lh[j], &lf[static_cast<size_t>(hot[j])], 4) != 0;
            if (std::find(hot.begin(), hot.end(), df) != hot.end()) ++in_hot, agree += df == dh;
            for (nano::Forward* X : {&F, &G})
                if (auto r = X->run(std::span<const int32_t>(&plain[i], 1), 1); !r) return std::printf("FAIL hot step: %s\n", r.error().message.c_str()), 1;
        }
        std::printf("mtp_hot %zu (ring %d, %lld ids put in): %d draft steps, hot logits %s the whole head's at the hot ids (%d values "
                    "differ); the whole head's draft was hot %d times, the hot draft equal %d times\n",
                    hot.size(), F.hot_ring(), F.hot_stats().noted, steps, bad ? "DIFFER from" : "have the bits of", bad, in_hot, agree);
        return bad == 0 && agree == in_hot ? 0 : 1;
    };
    if (!step) {
        if (auto r = F.run(ids, lrows); !r) return std::printf("FAIL run: %s\n", r.error().message.c_str()), 1;
        if (W.has_head()) cudaMemcpy(lg.data(), F.logits(), lg.size() * 4, cudaMemcpyDeviceToHost);
    } else {
        for (int p = 0; p < T; ++p) {
            if (!input.empty()) F.input_streams = input.data() + static_cast<size_t>(p) * 3 * D;
            if (auto r = F.run(std::span<const int32_t>(&ids[static_cast<size_t>(p)], 1), 1); !r)
                return std::printf("FAIL step %d: %s\n", p, r.error().message.c_str()), 1;
            const int row = p - (T - lrows);
            if (W.has_head() && row >= 0)
                cudaMemcpy(&lg[static_cast<size_t>(row) * nano::kVocab], F.logits(), nano::kVocab * 4ull, cudaMemcpyDeviceToHost);
        }
        std::printf("prompt fed one token per step (decode path)\n");
    }
    if (!dump_logits.empty())
        if (std::FILE* f = std::fopen(dump_logits.c_str(), "wb")) std::fwrite(lg.data(), 4, lg.size(), f), std::fclose(f);
    {   // a digest of what the engine produced, to compare the prompt and step forms bit for bit
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const void* p, size_t bytes) {
            for (size_t i = 0; i < bytes; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
        };
        mix(g_streams.data(), g_streams.size() * 4);
        if (W.has_head()) mix(lg.data(), lg.size() * 4);
        std::printf("digest of streams and logits: %016llx\n", static_cast<unsigned long long>(h));
    }
    F.probe = {};

    bool ok = true;
    if (W.first_block() == 0) {
        const Err ee = compare(g_emb.data(), emb.data(), T * D);
        std::printf("embedding: relative L2 %.2e\n", ee.rel);
        ok = ok && ee.rel == 0;
    }
    // Per sublayer: streams and output.
    std::printf("sublayer kind   streams relL2  max|d|/max|ref|   output relL2\n");
    const std::string pat = W.config.pattern;
    int last_sub = -1;
    for (int bi = W.first_block(); bi < W.end_block(); ++bi) {
        const nano::Block& b = W.config.blocks[static_cast<size_t>(bi)];
        for (int sub : {b.mixer, b.ffn_sublayer}) {
            if (sub < 0) continue;
            last_sub = sub;
            if (!sub_dump) continue;
            const Err es = compare(&g_streams[static_cast<size_t>(sub) * T * 3 * D], &streams[static_cast<size_t>(sub) * T * 3 * D], T * 3 * D);
            const Err eo = compare(&g_outs[static_cast<size_t>(sub) * T * D], &outs[static_cast<size_t>(sub) * T * D], T * D);
            std::printf("  %2d      %c     %.2e      %.2e          %.2e\n", sub, pat[static_cast<size_t>(sub)], es.rel,
                        es.max_abs / es.ref_max, eo.rel);
            if (!(es.rel < 0.05)) ok = false;
        }
    }
    // Router: share of (position, layer) whose expert set equals the reference's.
    {
        std::map<int, int> moe_mixer;
        int same = 0, total = 0, layers = 0;
        for (int bi = W.first_block(); bi < W.end_block(); ++bi) {
            const nano::Block& b = W.config.blocks[static_cast<size_t>(bi)];
            if (b.ffn != nano::Ffn::moe) continue;
            ++layers;
            int lsame = 0;
            for (int p = 0; p < T; ++p) {
                std::vector<int> a(&g_rexp[(static_cast<size_t>(b.moe) * T + p) * 10], &g_rexp[(static_cast<size_t>(b.moe) * T + p) * 10] + 10);
                std::vector<int> r(&rexp[(static_cast<size_t>(b.moe) * T + p) * 10], &rexp[(static_cast<size_t>(b.moe) * T + p) * 10] + 10);
                std::sort(a.begin(), a.end());
                std::sort(r.begin(), r.end());
                lsame += a == r;
            }
            same += lsame, total += T;
            if (lsame < T) std::printf("  router MoE %d (layer %d): %d of %d positions choose the same 10 experts\n", b.moe, b.mixer, lsame, T);
        }
        if (layers) std::printf("router: %d of %d (position, MoE layer) pairs choose the same expert set (%d layers)\n", same, total, layers);
    }
    // (a dump of a truncated model, tools/flash/golden.py: "sublayers" says where it ends, its head read what they gave)
    const json::Value subs = man.root()["sublayers"];
    const bool whole_dump = subs.is_number() ? subs.as_int64() == last_sub + 1 : W.end_block() == nano::kBlocks;
    if (!W.has_head() || !whole_dump) {   // a truncated model's head is not the reference's
        std::printf("streams compared through sublayer %d (blocks %d..%d)\n", last_sub, W.first_block(), W.end_block() - 1);
        if (time_decode()) return 1;
        std::printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    const Err eh = compare(g_hidden.data(), hidden.data(), T * D);
    std::printf("final hidden: relative L2 %.2e, max|d|/max|ref| %.2e\n", eh.rel, eh.max_abs / eh.ref_max);
    // Logits: top-1 per position, and the error on the reference's top-20 values.

    int agree = 0;
    double worst20 = 0, kl = 0;   // kl: over the reference's 20 tokens alone, both sides normalized on them
    for (int r = 0; r < lrows; ++r) {
        const int p = T - lrows + r;
        const float* l = &lg[static_cast<size_t>(r) * nano::kVocab];
        const int top = static_cast<int>(std::max_element(l, l + nano::kVocab) - l);
        agree += top == top_ids[static_cast<size_t>(p) * 20];
        for (int k = 0; k < 20; ++k)
            worst20 = std::max(worst20, std::fabs(static_cast<double>(l[top_ids[static_cast<size_t>(p) * 20 + k]]) - top_vals[static_cast<size_t>(p) * 20 + k]));
        double pr[20], qr[20], sp = 0, sq = 0;
        const float r0 = top_vals[static_cast<size_t>(p) * 20], g0 = l[top_ids[static_cast<size_t>(p) * 20]];
        for (int k = 0; k < 20; ++k) {
            sp += pr[k] = std::exp(static_cast<double>(top_vals[static_cast<size_t>(p) * 20 + k]) - r0);
            sq += qr[k] = std::exp(static_cast<double>(l[top_ids[static_cast<size_t>(p) * 20 + k]]) - g0);
        }
        for (int k = 0; k < 20; ++k) kl += pr[k] / sp * std::log(pr[k] / sp / std::max(qr[k] / sq, 1e-300));
        if (lrows <= 64 && top != top_ids[static_cast<size_t>(p) * 20])
            std::printf("  pos %d: top-1 %d (%.3f), reference %d (%.3f; ours %.3f)\n", p, top, l[top], top_ids[static_cast<size_t>(p) * 20],
                        top_vals[static_cast<size_t>(p) * 20], l[top_ids[static_cast<size_t>(p) * 20]]);
    }
    const Err el = compare(&lg[static_cast<size_t>(lrows - 1) * nano::kVocab], last.data(), nano::kVocab);
    std::printf("logits: top-1 agrees at %d of %d positions; max |d| on the reference's top-20 %.3f; last row relative L2 %.2e, max |d| %.3f\n",
                agree, lrows, worst20, el.rel, el.max_abs);
    std::printf("logits: mean KL over the reference's top-20 tokens (normalized on them) %.5f\n", kl / lrows);
    ok = ok && agree * 10 >= lrows * 9;
    // Greedy continuation (the whole model only).
    if (gen < 0) gen = static_cast<int>(greedy.size());
    if (!W.complete()) gen = 0;
    if (gen > 0) {
        nano::GenOptions go;
        go.n = gen;
        go.sp.temperature = 0.0f;
        go.mtp = mtp;
        nano::GenStats gs;
        auto g = nano::generate(F, 0, ids, go, &gs);
        if (!g) return std::printf("FAIL generate: %s\n", g.error().message.c_str()), 1;
        const std::vector<int32_t> out = *g;
        if (out.size() > 1)
            std::printf("greedy generate: %zu tokens after the first in %.1f ms (%.2f tok/s), %d rounds; mtp %d: drafts kept %d of %d\n",
                        out.size() - 1, gs.decode_ms, (out.size() - 1) * 1000.0 / gs.decode_ms, gs.rounds, mtp, gs.accepted, gs.drafted);
        size_t same = 0;
        while (same < out.size() && same < greedy.size() && out[same] == greedy[same]) ++same;
        std::printf("greedy: %zu tokens, the first %zu equal the reference's %zu\nids:", out.size(), same, greedy.size());
        for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : " ", out[i]);
        std::printf("\n");
    }
    if (time_decode()) return 1;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
